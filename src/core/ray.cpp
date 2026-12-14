// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#include "cyngs/core/ray.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace cyngs {

namespace {

inline bool intersectRayAabb(const Ray& ray, const Aabb& box) noexcept {
    float t0 = ray.tMin;
    float t1 = ray.tMax;
    for (uint32_t k = 0; k < 3u; ++k) {
        const float d = ray.dir[k];
        if (std::abs(d) < 1e-12f) {
            if (ray.origin[k] < box.min[k] || ray.origin[k] > box.max[k]) return false;
        } else {
            const float invD = 1.0f / d;
            float ta = (box.min[k] - ray.origin[k]) * invD;
            float tb = (box.max[k] - ray.origin[k]) * invD;
            if (ta > tb) std::swap(ta, tb);
            t0 = std::max(t0, ta);
            t1 = std::min(t1, tb);
            if (t0 > t1) return false;
        }
    }
    return true;
}

} // namespace

RayGaussianEval evalRayGaussian(const Ray& ray,
                                const NgsGaussian& g,
                                float minAlphaThreshold) noexcept {
    RayGaussianEval out{};
    if (g.opacity <= minAlphaThreshold) return out;

    const Mat3 R = quatToMat3(g.rotation);
    const Vec3 invS{
        1.0f / std::max(1e-5f, g.scale.x),
        1.0f / std::max(1e-5f, g.scale.y),
        1.0f / std::max(1e-5f, g.scale.z)
    };

    // Transform ray into canonical unit-sphere Gaussian space: o_g = S^-1 R^T (o - mu), d_g = S^-1 R^T d
    const Vec3 oLocal = mulTranspose(R, ray.origin - g.position) * invS;
    const Vec3 dLocal = mulTranspose(R, ray.dir) * invS;

    const float denom = dot(dLocal, dLocal);
    if (denom <= 1e-20f) return out;

    // Exact analytical maximum-response distance along ray
    const float tMax = -dot(oLocal, dLocal) / denom;
    if (tMax < ray.tMin || tMax > ray.tMax) return out;

    const Vec3 pMax = oLocal + dLocal * tMax;
    const float mSq = dot(pMax, pMax);
    if (mSq > 18.0f) return out; // > ~4.2 sigma (exp(-9) ~ 1.2e-4)

    const float resp = std::exp(-0.5f * mSq);
    const float alpha = std::min(0.99f, g.opacity * resp);
    if (alpha < minAlphaThreshold) return out;

    out.hit = true;
    out.tMaxResponse = tMax;
    out.mahalanobisSq = mSq;
    out.response = resp;
    out.alpha = alpha;
    return out;
}

Aabb computeGaussianAabb(const NgsGaussian& g, float sigmaScale) noexcept {
    const Mat3 R = quatToMat3(g.rotation);
    const Vec3 s = g.scale * sigmaScale;
    // Exact tight AABB half-extents of ellipsoid M = R * diag(s): h_i = ||row_i(M)||_2
    Vec3 h{};
    for (uint32_t r = 0; r < 3u; ++r) {
        const float m0 = R(r, 0) * s.x;
        const float m1 = R(r, 1) * s.y;
        const float m2 = R(r, 2) * s.z;
        h[r] = std::sqrt(m0 * m0 + m1 * m1 + m2 * m2);
    }
    return {g.position - h, g.position + h};
}

void generateGaussianAabbs(std::span<const NgsGaussian> gaussians,
                           std::vector<Aabb>& outAabbs,
                           float minAlphaCutoff) {
    outAabbs.resize(gaussians.size());
    for (size_t i = 0; i < gaussians.size(); ++i) {
        const float op = std::max(gaussians[i].opacity, minAlphaCutoff);
        const float sigma = std::clamp(std::sqrt(2.0f * std::log(op / minAlphaCutoff)), 0.5f, 3.2f);
        outAabbs[i] = computeGaussianAabb(gaussians[i], sigma);
    }
}

void generateIcosahedronProxies(std::span<const NgsGaussian> gaussians,
                                ProxyMesh& outMesh,
                                float minAlphaCutoff) {
    // Unit icosahedron (12 vertices, 20 triangles) scaled by circumradius factor to strictly enclose unit sphere
    const float phi = 0.5f * (1.0f + std::sqrt(5.0f));
    // Inscribed sphere radius of regular icosahedron with edge a is r_in = phi^2 / (2*sqrt(3)) * a.
    // Normalizing vertices to unit sphere gives r_in ~ 0.794654, so scale by 1 / 0.794654 = 1.25841 to enclose unit sphere.
    const float encScale = 1.2584086f;
    const float invLen = encScale / std::sqrt(1.0f + phi * phi);
    const std::array<Vec3, 12> kBaseVerts = {{
        Vec3{-1.0f,  phi, 0.0f} * invLen, Vec3{ 1.0f,  phi, 0.0f} * invLen,
        Vec3{-1.0f, -phi, 0.0f} * invLen, Vec3{ 1.0f, -phi, 0.0f} * invLen,
        Vec3{ 0.0f, -1.0f,  phi} * invLen, Vec3{ 0.0f,  1.0f,  phi} * invLen,
        Vec3{ 0.0f, -1.0f, -phi} * invLen, Vec3{ 0.0f,  1.0f, -phi} * invLen,
        Vec3{  phi, 0.0f, -1.0f} * invLen, Vec3{  phi, 0.0f,  1.0f} * invLen,
        Vec3{ -phi, 0.0f, -1.0f} * invLen, Vec3{ -phi, 0.0f,  1.0f} * invLen
    }};
    static constexpr std::array<uint32_t, 60> kBaseIdx = {
        0,11,5,  0,5,1,  0,1,7,  0,7,10,  0,10,11,
        1,5,9,   5,11,4, 11,10,2, 10,7,6, 7,1,8,
        3,9,4,   3,4,2,  3,2,6,  3,6,8,   3,8,9,
        4,9,5,   2,4,11, 6,2,10, 8,6,7,   9,8,1
    };

    outMesh.positions.clear();
    outMesh.indices.clear();
    outMesh.gaussianIds.clear();
    outMesh.positions.reserve(gaussians.size() * 12u);
    outMesh.indices.reserve(gaussians.size() * 60u);
    outMesh.gaussianIds.reserve(gaussians.size() * 20u);

    for (uint32_t gi = 0; gi < static_cast<uint32_t>(gaussians.size()); ++gi) {
        const auto& g = gaussians[gi];
        if (g.opacity <= minAlphaCutoff) continue;
        const float sigma = std::clamp(std::sqrt(2.0f * std::log(g.opacity / minAlphaCutoff)), 0.5f, 3.2f);
        const Mat3 R = quatToMat3(g.rotation);
        const Vec3 s = g.scale * sigma;
        const uint32_t vBase = static_cast<uint32_t>(outMesh.positions.size());
        for (const Vec3& v : kBaseVerts) {
            outMesh.positions.push_back(g.position + mul(R, v * s));
        }
        for (uint32_t idx : kBaseIdx) {
            outMesh.indices.push_back(vBase + idx);
        }
        for (uint32_t t = 0; t < 20u; ++t) {
            outMesh.gaussianIds.push_back(gi);
        }
    }
}

RayTraceResult traceRayGaussiansCpu(const Ray& ray,
                                    std::span<const NgsGaussian> gaussians,
                                    std::span<const Aabb> aabbs,
                                    bool shadowOnly) {
    RayTraceResult res{};
    struct Hit {
        float t;
        float alpha;
        uint32_t idx;
    };
    std::vector<Hit> hits;
    const bool useAabbs = aabbs.size() == gaussians.size();

    for (uint32_t i = 0; i < static_cast<uint32_t>(gaussians.size()); ++i) {
        if (useAabbs && !intersectRayAabb(ray, aabbs[i])) continue;
        const auto ev = evalRayGaussian(ray, gaussians[i], 1e-3f);
        if (ev.hit) {
            hits.push_back({ev.tMaxResponse, ev.alpha, i});
        }
    }
    if (hits.empty()) return res;

    if (shadowOnly) {
        // Order-independent transmittance product T = prod(1 - alpha_i) for fast shadow rays!
        float T = 1.0f;
        float minT = 1e9f;
        for (const auto& h : hits) {
            T *= (1.0f - h.alpha);
            minT = std::min(minT, h.t);
            if (T < 0.01f) {
                T = 0.0f;
                break;
            }
        }
        res.hit = (T < 0.999f);
        res.transmittance = T;
        res.hitT = minT;
        return res;
    }

    std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.t < b.t; });
    float T = 1.0f;
    Vec3 accAlb{0.0f, 0.0f, 0.0f};
    Vec3 accNrm{0.0f, 0.0f, 0.0f};
    float accRgh = 0.0f;
    float accTrn = 0.0f;
    float accT = 0.0f;
    for (const auto& h : hits) {
        const float w = T * h.alpha;
        const auto& g = gaussians[h.idx];
        accAlb += g.albedo * w;
        accNrm += g.normal * w;
        accRgh += g.roughness * w;
        accTrn += g.translucency * w;
        accT += h.t * w;
        T *= (1.0f - h.alpha);
        if (T < 0.005f) break;
    }
    const float alpha = 1.0f - T;
    res.transmittance = T;
    if (alpha > 1e-4f) {
        res.hit = true;
        const float invA = 1.0f / alpha;
        res.hitT = accT * invA;
        res.albedo = accAlb * invA;
        res.normal = normalize(accNrm * invA, {0.0f, 1.0f, 0.0f});
        res.roughness = accRgh * invA;
        res.translucency = accTrn * invA;
    }
    return res;
}

} // namespace cyngs
