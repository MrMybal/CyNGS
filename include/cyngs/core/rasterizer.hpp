// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// CPU Differentiable EWA Gaussian Rasterizer, Stochastic Splatting CPU reference,
// Dynamic PBR Relighting, and Finite-Difference Gradient Verifier.

#pragma once

#include "cyngs/core/ewa.hpp"
#include "cyngs/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cyngs {

// Full PBR G-Buffer + Alpha/Depth produced by Mesh capture, SortedAlphaSplat, or StochasticSplat.
struct PbrFrameBuffer {
    uint32_t width = 0u;
    uint32_t height = 0u;
    std::vector<Vec3> albedo;        // [W*H] linear albedo RGB
    std::vector<Vec3> normal;        // [W*H] world-space normal (accumulated or unit)
    std::vector<float> roughness;    // [W*H] roughness in [0.04, 1]
    std::vector<float> translucency; // [W*H] foliage backlit translucency in [0, 1]
    std::vector<float> alpha;        // [W*H] silhouette opacity in [0, 1]
    std::vector<float> depth;        // [W*H] linear camera-space depth (+inf if empty)

    void resize(uint32_t w, uint32_t h) {
        width = w;
        height = h;
        const size_t n = static_cast<size_t>(w) * h;
        albedo.assign(n, Vec3{0.0f, 0.0f, 0.0f});
        normal.assign(n, Vec3{0.0f, 0.0f, 0.0f});
        roughness.assign(n, 0.0f);
        translucency.assign(n, 0.0f);
        alpha.assign(n, 0.0f);
        depth.assign(n, 1e9f);
    }

    [[nodiscard]] size_t pixelCount() const noexcept {
        return static_cast<size_t>(width) * height;
    }
};

struct RasterLossWeights {
    float albedoL1 = 1.0f;
    float albedoSsim = 0.25f;
    float normalL1 = 0.5f;
    float roughnessL1 = 0.25f;
    float translucencyL1 = 0.15f;
    float alphaL1 = 1.0f;
    float scaleReg = 0.01f;       // Anti-needle anisotropy & oversized scale regularization
    float maxAnisotropy = 6.0f;
};

struct RasterLossBreakdown {
    float total = 0.0f;
    double totalExact = 0.0; // Double-precision total loss for accurate finite-diff verification
    float albedoL1 = 0.0f;
    float albedoSsim = 0.0f;
    float normalL1 = 0.0f;
    float roughnessL1 = 0.0f;
    float translucencyL1 = 0.0f;
    float alphaL1 = 0.0f;
    float scaleReg = 0.0f;
};

// Path A CPU reference: EWA projection + Mip-Splatting + front-to-back alpha compositing
// with optional opaque scene depth buffer for Early-Z occlusion.
void rasterizeGaussiansSortedCpu(std::span<const NgsGaussian> gaussians,
                                 const Camera& cam,
                                 float mipFilterVarPx,
                                 PbrFrameBuffer& outFb,
                                 std::span<const float> opaqueSceneDepth = {});

// Differentiable Forward + Loss + Exact Analytical Backward pass.
// Computes per-Gaussian gradients in `outGrads` (sized to gaussians.size()) matching
// the exact scalar loss returned in `outLoss`.
void rasterizeGaussiansBackwardCpu(std::span<const NgsGaussian> gaussians,
                                   const Camera& cam,
                                   float mipFilterVarPx,
                                   const PbrFrameBuffer& target,
                                   const RasterLossWeights& weights,
                                   PbrFrameBuffer& outRendered,
                                   std::vector<NgsGaussianGrad>& outGrads,
                                   RasterLossBreakdown& outLoss);

// Path B CPU reference: Zero-Sort Stochastic Splatting using temporal IGN threshold + nearest depth.
void rasterizeGaussiansStochasticCpu(std::span<const NgsGaussian> gaussians,
                                     const Camera& cam,
                                     float mipFilterVarPx,
                                     uint32_t frameIndex,
                                     PbrFrameBuffer& outFb,
                                     std::span<const float> opaqueSceneDepth = {});

// Evaluates dynamic PBR relighting (Cook-Torrance GGX + Lambert + backlit foliage translucency
// + hemisphere sky ambient) on a PBR G-Buffer, producing linear HDR/LDR RGB image.
// Optional `shadowVisibility` [W*H] in [0, 1] modulates direct sun lighting (1 = lit, 0 = shadow).
void relightPbrBuffer(const PbrFrameBuffer& gbuf,
                      const Camera& cam,
                      const SunLight& light,
                      std::vector<Vec3>& outRgb,
                      std::span<const float> shadowVisibility = {});

// Finite-difference gradient check report for cyngs-tests-cpu.
struct GradCheckResult {
    bool passed = false;
    float maxRelErrorPos = 0.0f;
    float maxRelErrorScale = 0.0f;
    float maxRelErrorRot = 0.0f;
    float maxRelErrorOpacity = 0.0f;
    float maxRelErrorAlbedo = 0.0f;
    float maxRelErrorNormal = 0.0f;
    float maxRelErrorRoughness = 0.0f;
    float maxRelErrorTranslucency = 0.0f;
    float maxOverallRelError = 0.0f;
};

[[nodiscard]] GradCheckResult verifyRasterizerGradientsFiniteDiff(
    std::span<const NgsGaussian> gaussians,
    const Camera& cam,
    float mipFilterVarPx,
    const PbrFrameBuffer& target,
    const RasterLossWeights& weights,
    float eps = 1e-4f,
    float relTol = 2e-2f);

} // namespace cyngs
