// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cyngs/core/config.hpp"
#include "cyngs/core/types.hpp"
#include "cynnl/core/network.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace cyngs {

// ---------------------------------------------------------------------------
// Hierarchical 3D Scaffold Anchor (runtime representation)
// ---------------------------------------------------------------------------
struct NgsAnchor {
    Vec3 position{0.0f, 0.0f, 0.0f};
    Vec3 baseScale{0.1f, 0.1f, 0.1f};
    float lodRadius = 0.25f;
    uint32_t lodLevel = 0u;
    // Full FP32 features during training/runtime; quantized to FP16[8] or INT8[16] on disk.
    std::array<float, kAnchorFeatureDimInt8> features{};
};

// One discrete LOD tier in the asset's continuous LOD hierarchy.
// LOD 0 = finest detail (e.g. 256 anchors), LOD L-1 = horizon (e.g. 16 anchors).
struct NgsLodLevel {
    uint32_t anchorOffset = 0u;
    uint32_t anchorCount = 0u;
    // Projected bounding-sphere diameter in pixels where this LOD is full-weight.
    // Smooth cross-fade happens between adjacent levels.
    float minScreenPixels = 0.0f;
    float maxScreenPixels = 1e6f;
    float opacityScale = 1.0f;
};

// Lightweight per-instance transform for massive instancing (1,000+ trees from one ~40 KB asset).
struct NgsInstance {
    Mat4 localToWorld = Mat4::identity();
    float lodBias = 0.0f;  // Positive pushes toward finer LOD; negative toward coarser LOD
    uint32_t assetId = 0u;
    uint32_t flags = 0u;
    uint32_t pad = 0u;
};

// Fully decoded 3D Gaussian ready for EWA projection, stochastic splatting, or 3DGRT ray queries.
struct NgsGaussian {
    Vec3 position{0.0f, 0.0f, 0.0f};
    Vec3 scale{0.05f, 0.05f, 0.05f};
    Quat rotation{0.0f, 0.0f, 0.0f, 1.0f};
    float opacity = 0.5f;

    // Relightable PBR attributes (or evaluated view-dependent RGB in albedo when BakedSH is active)
    Vec3 albedo{0.5f, 0.5f, 0.5f};
    Vec3 normal{0.0f, 1.0f, 0.0f};
    float roughness = 0.6f;
    float translucency = 0.0f;

    // Optional SH L1/L2 coefficients (valid when ShadingMode != RelightablePbr)
    std::array<Vec3, 9> shCoeffs{};
    uint32_t sourceAnchor = 0u;
    uint32_t sourceInstance = 0u;
};

// Complete Scaffold-GS PBR Impostor Asset (anchors + LOD levels + CyNNL 0.4.0 decoder).
struct NgsAsset {
    std::string name;
    NgsDecoderConfig decoderConfig{};
    Aabb localBounds{};
    float featureQuantScale = 1.0f; // Used when featureQuant == Int8x16
    std::vector<NgsLodLevel> lodLevels;
    std::vector<NgsAnchor> anchors;
    std::shared_ptr<cynnl::CpuNetwork> decoder;

    [[nodiscard]] bool valid() const noexcept {
        return decoder != nullptr && !anchors.empty() && !lodLevels.empty() && localBounds.valid();
    }
    [[nodiscard]] uint32_t totalAnchorCount() const noexcept {
        return static_cast<uint32_t>(anchors.size());
    }
    [[nodiscard]] uint32_t totalMaxGaussians() const noexcept {
        return totalAnchorCount() * decoderConfig.childrenPerAnchor;
    }
};

// ---------------------------------------------------------------------------
// Decoder Activation / Unpacking (exact match between C++ CPU and Slang GPU)
// ---------------------------------------------------------------------------
// Fills the CyNNL input vector for one (anchor, subGroup) query.
void packAnchorDecoderInput(const NgsAnchor& anchor,
                            const NgsDecoderConfig& cfg,
                            const Vec3& viewDirLocal,
                            float screenLodFactor,
                            uint32_t subGroup,
                            std::span<float> dstInput) noexcept;

// Unpacks one child Gaussian from raw MLP outputs (exact forward mapping).
void unpackChildGaussian(const NgsAnchor& anchor,
                         const NgsDecoderConfig& cfg,
                         std::span<const float> rawChildFloats,
                         const Vec3& viewDirLocal,
                         float lodFade,
                         NgsGaussian& outGaussian) noexcept;

// Backpropagates gradients from a decoded child Gaussian back to:
//   - rawChildGrad (same length as rawChildFloats, accumulated +=)
//   - anchorPosGrad (accumulated +=)
//   - anchorBaseScaleGrad (accumulated +=)
struct NgsGaussianGrad {
    Vec3 position{0.0f, 0.0f, 0.0f};
    Vec3 scale{0.0f, 0.0f, 0.0f};
    Quat rotation{0.0f, 0.0f, 0.0f, 0.0f};
    float opacity = 0.0f;
    Vec3 albedo{0.0f, 0.0f, 0.0f};
    Vec3 normal{0.0f, 0.0f, 0.0f};
    float roughness = 0.0f;
    float translucency = 0.0f;
};

void unpackChildGaussianBackward(const NgsAnchor& anchor,
                                 const NgsDecoderConfig& cfg,
                                 std::span<const float> rawChildFloats,
                                 float lodFade,
                                 const NgsGaussianGrad& dG,
                                 std::span<float> dRawChild,
                                 Vec3& dAnchorPos,
                                 Vec3& dAnchorBaseScale) noexcept;

// Evaluates SH L=1 or L=2 color at unit viewDir (for optional BakedSH mode).
[[nodiscard]] Vec3 evalSphericalHarmonics(std::span<const Vec3> coeffs,
                                          uint32_t degree,
                                          const Vec3& dir) noexcept;

// Transforms a decoded local-space Gaussian into world space by an instance matrix.
[[nodiscard]] NgsGaussian transformGaussian(const NgsGaussian& localG,
                                            const Mat4& localToWorld,
                                            uint32_t instanceId = 0u) noexcept;

// Continuous LOD weight selection for a given projected bounding-sphere diameter in pixels.
struct LodSelection {
    uint32_t primaryLod = 0u;
    uint32_t secondaryLod = 0u;
    float primaryWeight = 1.0f;
    float secondaryWeight = 0.0f;
    float screenLodFactor = 1.0f; // Normalized [0, 1] fed to the CyNNL decoder
};

[[nodiscard]] LodSelection selectContinuousLod(const NgsAsset& asset,
                                               float projectedDiameterPx,
                                               float lodBias = 0.0f) noexcept;

} // namespace cyngs
