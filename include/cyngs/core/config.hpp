// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cyngs/core/types.hpp"
#include "cynnl/core/config.hpp"

#include <cstdint>

namespace cyngs {

// Tiny (2x16) or Balanced (2x32) Scaffold-GS decoder preset built on CyNNL 0.4.0.
enum class NgsPreset : uint8_t {
    Tiny = 0,     // 2 hidden layers x 16 width (~3.7 KB FP16 weights)
    Balanced = 1  // 2 hidden layers x 32 width (~8.2 KB FP16 weights)
};

// Shading representation decoded per child Gaussian.
enum class ShadingMode : uint8_t {
    RelightablePbr = 0, // Albedo(3), Normal(3), Roughness(1), Translucency(1) -> fully dynamic lighting
    BakedShL1 = 1,      // Spherical Harmonics degree L=1 (4 coeffs x RGB = 12 floats)
    BakedShL2 = 2       // Spherical Harmonics degree L=2 (9 coeffs x RGB = 27 floats)
};

// Anchor latent feature storage quantization in .cyngs files.
enum class FeatureQuantMode : uint8_t {
    Fp16x8 = 0,  // 8 latent features stored as IEEE-754 binary16 (16 bytes/anchor)
    Int8x16 = 1  // 16 latent features quantized to int8 with per-asset scale (16 bytes/anchor)
};

// Real-time rendering path selector.
enum class RenderPath : uint8_t {
    SortedAlphaSplat = 0, // Path A: Frustum+LOD Cull -> CyNNL indirect -> GPU Radix Sort -> 16x16 Tile Raster
    StochasticSplat = 1,  // Path B: Zero-Sort Stochastic Splatting (IGN/Blue-Noise + hardware/atomic depth)
    RayQuery3DGRT = 2     // Path C: Analytical 3DGRT Ray-Ellipsoid Maximum Response (shadows & PT bounces)
};

// Fixed architectural dimensions of the Scaffold-GS PBR decoder.
inline constexpr uint32_t kAnchorFeatureDimFp16 = 8u;
inline constexpr uint32_t kAnchorFeatureDimInt8 = 16u;
inline constexpr uint32_t kDecoderInputDimFp16 = 13u; // feature[8] + viewDirLocal[3] + screenLodFactor[1] + subGroup[1]
inline constexpr uint32_t kDecoderInputDimInt8 = 21u; // feature[16] + viewDirLocal[3] + screenLodFactor[1] + subGroup[1]

// Per-child Gaussian output layout (raw MLP outputs before activation/packing):
//   RelightablePbr: offset(3), logScale(3), rotQuat(4), opacityLogit(1),
//                   albedoLogit(3), normalRaw(3), roughnessLogit(1), translucencyLogit(1) = 19 floats
//   BakedShL1:      offset(3), logScale(3), rotQuat(4), opacityLogit(1), shL1(12) = 23 floats
//   BakedShL2:      offset(3), logScale(3), rotQuat(4), opacityLogit(1), shL2(27) = 38 floats
inline constexpr uint32_t kChildFloatsPbr = 19u;
inline constexpr uint32_t kChildFloatsShL1 = 23u;
inline constexpr uint32_t kChildFloatsShL2 = 38u;

inline constexpr uint32_t kMaxLodLevels = 8u;

struct NgsDecoderConfig {
    NgsPreset preset = NgsPreset::Balanced;
    ShadingMode shading = ShadingMode::RelightablePbr;
    FeatureQuantMode featureQuant = FeatureQuantMode::Fp16x8;
    uint32_t childrenPerAnchor = 4u; // 4 or 8 (multiples of childrenPerEval)
    float mipFilterVarPx = 0.3f;     // Mip-Splatting 2D filter variance s_px^2
    float maxChildOffsetScale = 2.5f;// Max child offset relative to anchor baseScale
    float learningRate = 5e-3f;
    uint64_t seed = 42u;

    [[nodiscard]] uint32_t featureDim() const noexcept {
        return featureQuant == FeatureQuantMode::Int8x16 ? kAnchorFeatureDimInt8 : kAnchorFeatureDimFp16;
    }
    [[nodiscard]] uint32_t inputDim() const noexcept {
        return featureDim() + 5u; // + viewDirLocal(3) + screenLodFactor(1) + subGroup(1)
    }
    [[nodiscard]] uint32_t floatsPerChild() const noexcept {
        switch (shading) {
        case ShadingMode::RelightablePbr: return kChildFloatsPbr;
        case ShadingMode::BakedShL1:      return kChildFloatsShL1;
        case ShadingMode::BakedShL2:      return kChildFloatsShL2;
        }
        return kChildFloatsPbr;
    }
    [[nodiscard]] uint32_t childrenPerEval() const noexcept {
        // Guaranteed childrenPerEval * floatsPerChild <= 128 (CyNNL kMaxMlpOutputDim)
        if (shading == ShadingMode::BakedShL2) {
            return (childrenPerAnchor % 2u == 0u) ? 2u : 1u;
        }
        return (childrenPerAnchor >= 4u && childrenPerAnchor % 4u == 0u) ? 4u : childrenPerAnchor;
    }
    [[nodiscard]] uint32_t evalsPerAnchor() const noexcept {
        const uint32_t cpe = childrenPerEval();
        return cpe > 0u ? (childrenPerAnchor / cpe) : 1u;
    }
    [[nodiscard]] uint32_t mlpOutputDim() const noexcept {
        return childrenPerEval() * floatsPerChild();
    }
    [[nodiscard]] uint32_t hiddenWidth() const noexcept {
        return preset == NgsPreset::Tiny ? 16u : 32u;
    }
};

[[nodiscard]] Status validateDecoderConfig(const NgsDecoderConfig& cfg);
[[nodiscard]] cynnl::NetworkConfig buildDecoderNetworkConfig(const NgsDecoderConfig& cfg);

[[nodiscard]] constexpr const char* presetName(NgsPreset p) noexcept {
    return p == NgsPreset::Tiny ? "tiny" : "balanced";
}
[[nodiscard]] constexpr const char* shadingModeName(ShadingMode s) noexcept {
    switch (s) {
    case ShadingMode::RelightablePbr: return "pbr";
    case ShadingMode::BakedShL1:      return "sh-l1";
    case ShadingMode::BakedShL2:      return "sh-l2";
    }
    return "unknown";
}
[[nodiscard]] constexpr const char* renderPathName(RenderPath p) noexcept {
    switch (p) {
    case RenderPath::SortedAlphaSplat: return "sorted";
    case RenderPath::StochasticSplat:  return "stochastic";
    case RenderPath::RayQuery3DGRT:    return "3dgrt";
    }
    return "unknown";
}

} // namespace cyngs
