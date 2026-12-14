// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// Path C: 3DGRT Analytical Ray-Ellipsoid Maximum Response & Ray-Gaussian Traversal
// for Path Tracing shadow rays and indirect bounces (import cyngs_ray;).

module cyngs_ray;

import cyngs;

public struct NgsRayHit {
    public bool hit;
    public float tMaxResponse;
    public float mahalanobisSq;
    public float response;
    public float alpha;
};

// Exact analytical Ray-Ellipsoid Maximum Response (3DGRT formulation, exact CPU parity).
public NgsRayHit cyngsEvalRayGaussian(
    float3 rayOrigin,
    float3 rayDir,
    float tMin,
    float tMax,
    NgsGpuGaussian g,
    float minAlphaThreshold = 1e-3f)
{
    NgsRayHit res;
    res.hit = false;
    res.tMaxResponse = 0.0f;
    res.mahalanobisSq = 0.0f;
    res.response = 0.0f;
    res.alpha = 0.0f;

    float opacity = g.posOpacity.w;
    if (opacity <= minAlphaThreshold) return res;

    float3x3 R = cyngsQuatToMat3(g.rotQuat);
    float3 invS = 1.0f / max(float3(1e-5f), g.scaleRough.xyz);

    // Transform ray into Gaussian canonical unit-sphere space: R^T * v = mul(v, R) in row-major Slang!
    float3 relO = rayOrigin - g.posOpacity.xyz;
    float3 oLocal = mul(relO, R) * invS;
    float3 dLocal = mul(rayDir, R) * invS;

    float denom = dot(dLocal, dLocal);
    if (denom <= 1e-20f) return res;

    float tPeak = -dot(oLocal, dLocal) / denom;
    if (tPeak < tMin || tPeak > tMax) return res;

    float3 pPeak = oLocal + dLocal * tPeak;
    float mSq = dot(pPeak, pPeak);
    if (mSq > 18.0f) return res;

    float resp = exp(-0.5f * mSq);
    float alpha = min(CYNGS_MAX_ALPHA, opacity * resp);
    if (alpha < minAlphaThreshold) return res;

    res.hit = true;
    res.tMaxResponse = tPeak;
    res.mahalanobisSq = mSq;
    res.response = resp;
    res.alpha = alpha;
    return res;
}

// Fast slab ray-sphere test (for macro instance / anchor proxy culling).
public bool cyngsRaySphereHit(float3 ro, float3 rd, float tMin, float tMax, float3 center, float radius) {
    float3 oc = ro - center;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - radius * radius;
    if (c > 0.0f && b > 0.0f) return false;
    float disc = b * b - c;
    if (disc < 0.0f) return false;
    float sd = sqrt(disc);
    float t0 = -b - sd;
    float t1 = -b + sd;
    return (t1 >= tMin && t0 <= tMax);
}

// Fast tight ellipsoid AABB test.
public bool cyngsRayAabbHit(float3 ro, float3 invRd, float tMin, float tMax, float3 bMin, float3 bMax) {
    float3 t0 = (bMin - ro) * invRd;
    float3 t1 = (bMax - ro) * invRd;
    float3 tLo = min(t0, t1);
    float3 tHi = max(t0, t1);
    float enter = max(tMin, max(tLo.x, max(tLo.y, tLo.z)));
    float exitT = min(tMax, min(tHi.x, min(tHi.y, tHi.z)));
    return enter <= exitT;
}

public void cyngsGaussianAabb(NgsGpuGaussian g, float sigmaScale, out float3 outMin, out float3 outMax) {
    float3x3 R = cyngsQuatToMat3(g.rotQuat);
    float3 s = g.scaleRough.xyz * sigmaScale;
    float3 h = float3(
        length(float3(R[0][0] * s.x, R[0][1] * s.y, R[0][2] * s.z)),
        length(float3(R[1][0] * s.x, R[1][1] * s.y, R[1][2] * s.z)),
        length(float3(R[2][0] * s.x, R[2][1] * s.y, R[2][2] * s.z))
    );
    outMin = g.posOpacity.xyz - h;
    outMax = g.posOpacity.xyz + h;
}
