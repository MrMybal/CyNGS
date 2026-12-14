// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// EWA 3D-to-2D Gaussian projection with Mip-Splatting anti-aliasing (sigma_eff = sqrt(sigma^2 + s_px^2))
// and exact analytical backward pass for differentiable baking.

#pragma once

#include "cyngs/core/asset.hpp"
#include "cyngs/core/types.hpp"

#include <cstdint>

namespace cyngs {

struct ProjectedGaussian {
    uint32_t gaussianIndex = 0u;
    Vec2 mean2D{0.0f, 0.0f};       // Screen-space center (pixels)
    float depth = 0.0f;            // Camera-space +Z depth
    float covRaw00 = 0.0f;         // Raw projected 2D covariance (before Mip-Splatting)
    float covRaw01 = 0.0f;
    float covRaw11 = 0.0f;
    float conic00 = 0.0f;          // Inverse of Sigma_2D_eff = Sigma_2D_raw + s_px^2 * I
    float conic01 = 0.0f;
    float conic11 = 0.0f;
    float opacityEff = 0.0f;       // Opacity * sqrt(det(Sigma_raw) / det(Sigma_eff))
    float mipCompensation = 1.0f;  // sqrt(det(Sigma_raw) / det(Sigma_eff))
    float radiusPx = 0.0f;         // 3-sigma bounding radius in pixels
    int32_t minX = 0;              // Clamped pixel bounding box [minX, maxX) x [minY, maxY)
    int32_t minY = 0;
    int32_t maxX = 0;
    int32_t maxY = 0;

    // Copied attributes for fast tile rasterization
    Vec3 albedo{0.5f, 0.5f, 0.5f};
    Vec3 normal{0.0f, 1.0f, 0.0f};
    float roughness = 0.6f;
    float translucency = 0.0f;
    bool visible = false;
};

struct ProjectedGaussianGrad {
    Vec2 dMean2D{0.0f, 0.0f};
    float dConic00 = 0.0f;
    float dConic01 = 0.0f;
    float dConic11 = 0.0f;
    float dOpacityEff = 0.0f;
    Vec3 dAlbedo{0.0f, 0.0f, 0.0f};
    Vec3 dNormal{0.0f, 0.0f, 0.0f};
    float dRoughness = 0.0f;
    float dTranslucency = 0.0f;
};

// Computes 3D covariance Sigma_3D = R * diag(s^2) * R^T (symmetric 3x3).
[[nodiscard]] Mat3 computeCovariance3D(const Vec3& scale, const Quat& rotation) noexcept;

// Projects one 3D Gaussian to 2D screen space using EWA Jacobian + Mip-Splatting filter s_px^2.
// Returns true if visible within camera frustum and depth range.
[[nodiscard]] bool projectGaussianEwa(const NgsGaussian& g,
                                      uint32_t gaussianIndex,
                                      const Camera& cam,
                                      float mipFilterVarPx,
                                      ProjectedGaussian& outProj) noexcept;

// Exact analytical backward pass of projectGaussianEwa: maps 2D screen-space gradients
// (dMean2D, dConic, dOpacityEff, PBR grads) back to 3D Gaussian gradients (dPos, dScale, dQuat, dOpacity, PBR).
// Accumulates (+=) into outGrad.
void projectGaussianEwaBackward(const NgsGaussian& g,
                                const ProjectedGaussian& proj,
                                const Camera& cam,
                                float mipFilterVarPx,
                                const ProjectedGaussianGrad& dProj,
                                NgsGaussianGrad& outGrad) noexcept;

} // namespace cyngs
