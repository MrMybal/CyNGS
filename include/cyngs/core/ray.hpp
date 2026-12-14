// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// Path C: 3DGRT Analytical Ray-Ellipsoid Maximum Response (cyngsEvalRayGaussian),
// tight ellipsoid AABB & icosahedron proxy mesh generators for BLAS/TLAS integration,
// and volumetric ray-Gaussian shadow / indirect bounce tracing.

#pragma once

#include "cyngs/core/asset.hpp"
#include "cyngs/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cyngs {

struct Ray {
    Vec3 origin{0.0f, 0.0f, 0.0f};
    Vec3 dir{0.0f, 0.0f, 1.0f}; // Unit direction
    float tMin = 1e-3f;
    float tMax = 1e6f;
};

struct RayGaussianEval {
    bool hit = false;
    float tMaxResponse = 0.0f; // Distance along ray of maximum 3D Gaussian density
    float mahalanobisSq = 0.0f;// Squared Mahalanobis distance at tMaxResponse
    float response = 0.0f;     // exp(-0.5 * mahalanobisSq)
    float alpha = 0.0f;        // opacity * response
};

struct RayTraceResult {
    bool hit = false;
    float transmittance = 1.0f; // Remaining transmittance after traversing Gaussians (0 = opaque shadow)
    float hitT = 1e9f;          // Weighted / closest effective hit distance
    Vec3 albedo{0.0f, 0.0f, 0.0f};
    Vec3 normal{0.0f, 1.0f, 0.0f};
    float roughness = 0.6f;
    float translucency = 0.0f;
};

// Analytical Ray-Ellipsoid Maximum Response (3DGRT formulation, exact CPU/GPU parity).
[[nodiscard]] RayGaussianEval evalRayGaussian(const Ray& ray,
                                              const NgsGaussian& g,
                                              float minAlphaThreshold = 1e-3f) noexcept;

// Computes the exact tight world-space AABB of an oriented 3D ellipsoid at `sigmaScale` stddevs.
[[nodiscard]] Aabb computeGaussianAabb(const NgsGaussian& g, float sigmaScale = 3.0f) noexcept;

// Generates per-Gaussian tight AABBs (suitable for Vulkan VK_GEOMETRY_TYPE_AABBS_KHR BLAS).
void generateGaussianAabbs(std::span<const NgsGaussian> gaussians,
                           std::vector<Aabb>& outAabbs,
                           float minAlphaCutoff = 1.0f / 255.0f);

// Oriented 12-vertex / 20-triangle icosahedron proxy mesh per Gaussian (for triangle BLAS).
struct ProxyMesh {
    std::vector<Vec3> positions;
    std::vector<uint32_t> indices;      // 3 * triangleCount
    std::vector<uint32_t> gaussianIds;  // 1 per triangle -> source Gaussian index
};

void generateIcosahedronProxies(std::span<const NgsGaussian> gaussians,
                                ProxyMesh& outMesh,
                                float minAlphaCutoff = 1.0f / 255.0f);

// Traces a volumetric 3DGRT ray (shadow or bounce) through a set of Gaussians.
// For shadow queries, set shadowOnly = true for fast transmittance evaluation.
[[nodiscard]] RayTraceResult traceRayGaussiansCpu(const Ray& ray,
                                                  std::span<const NgsGaussian> gaussians,
                                                  std::span<const Aabb> aabbs,
                                                  bool shadowOnly = false);

} // namespace cyngs
