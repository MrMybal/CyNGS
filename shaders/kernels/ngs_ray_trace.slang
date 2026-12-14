// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// Path C: 3DGRT Analytical Ray-Gaussian Shadow Rays & Primary/Bounce Volumetric Tracing.

import cyngs;
import cyngs_ray;

struct RayTracePushConstants {
    uint width;
    uint height;
    uint maxGaussians;
    uint maxInstances;
};

[[vk::push_constant]] ConstantBuffer<RayTracePushConstants> pc;

[[vk::binding(0, 0)]] StructuredBuffer<NgsGpuCamera> gCamera;
[[vk::binding(1, 0)]] StructuredBuffer<NgsGpuSunLight> gLight;
[[vk::binding(2, 0)]] StructuredBuffer<uint> gCounters; // [0]=visEvals, [3]=visInstances
[[vk::binding(3, 0)]] StructuredBuffer<NgsGpuInstanceBound> gInstBounds;
[[vk::binding(4, 0)]] StructuredBuffer<NgsGpuGaussian> gGaussians;
[[vk::binding(5, 0)]] RWStructuredBuffer<float4> gAlbedoAlpha;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> gNormalRough;
[[vk::binding(7, 0)]] RWStructuredBuffer<float4> gDepthTrans;
[[vk::binding(8, 0)]] RWStructuredBuffer<float> gShadowVis;

// Shadow ray pass: evaluates analytical 3DGRT shadow transmittance T = prod(1 - alpha_i)
// using two-level instance sphere -> per-Gaussian ellipsoid culling!
[shader("compute")]
[numthreads(16, 16, 1)]
void rayTraceShadows(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    uint pix = tid.y * pc.width + tid.x;

    float4 albAlp = gAlbedoAlpha[pix];
    float4 depTrn = gDepthTrans[pix];
    if (albAlp.w <= 1e-3f || depTrn.x > 1e8f) {
        gShadowVis[pix] = 1.0f;
        return;
    }

    NgsGpuCamera cam = gCamera[0];
    NgsGpuSunLight light = gLight[0];
    float3 sunDir = cyngsSafeNormalize(light.dirIntensity.xyz, float3(0.0f, 1.0f, 0.0f));

    // Reconstruct world position from camera depth
    float3 camDir = float3((float(tid.x) + 0.5f - cam.cx) / cam.fx,
                           (float(tid.y) + 0.5f - cam.cy) / cam.fy,
                           1.0f);
    float3 camP = camDir * depTrn.x;
    float3 pMinusT = camP - float3(cam.viewRow0.w, cam.viewRow1.w, cam.viewRow2.w);
    float3 worldP = cam.viewRow0.xyz * pMinusT.x + cam.viewRow1.xyz * pMinusT.y + cam.viewRow2.xyz * pMinusT.z;

    float3 ro = worldP + sunDir * 0.12f;
    float3 rd = sunDir;
    float3 invRd = 1.0f / select(abs(rd) < 1e-6f, float3(1e-6f), rd);

    uint visInsts = min(gCounters[3], pc.maxInstances);
    float T = 1.0f;

    for (uint ii = 0u; ii < visInsts && T > 0.01f; ++ii) {
        NgsGpuInstanceBound ib = gInstBounds[ii];
        if (!cyngsRaySphereHit(ro, rd, 0.05f, 500.0f, ib.centerRadius.xyz, ib.centerRadius.w)) {
            continue;
        }
        uint gEnd = min(ib.gaussianStart + ib.gaussianCount, pc.maxGaussians);
        for (uint gi = ib.gaussianStart; gi < gEnd; ++gi) {
            NgsGpuGaussian g = gGaussians[gi];
            float3 bMin, bMax;
            cyngsGaussianAabb(g, 3.0f, bMin, bMax);
            if (!cyngsRayAabbHit(ro, invRd, 0.05f, 500.0f, bMin, bMax)) continue;
            NgsRayHit h = cyngsEvalRayGaussian(ro, rd, 0.05f, 500.0f, g, 1e-3f);
            if (h.hit) {
                T *= (1.0f - h.alpha);
                if (T < 0.01f) {
                    T = 0.0f;
                    break;
                }
            }
        }
    }

    gShadowVis[pix] = T;
}

// Primary/Bounce 3DGRT ray-Gaussian tracing (insertion-sorted top-K hits along ray).
static const uint MAX_RAY_HITS = 16u;

[shader("compute")]
[numthreads(8, 8, 1)]
void rayTracePrimary(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    uint pix = tid.y * pc.width + tid.x;

    NgsGpuCamera cam = gCamera[0];
    float3 ro = cam.camPosMip.xyz;
    float3 rd = cyngsCameraRayDirWorld(cam, float(tid.x) + 0.5f, float(tid.y) + 0.5f);
    float3 invRd = 1.0f / select(abs(rd) < 1e-6f, float3(1e-6f), rd);

    uint visInsts = min(gCounters[3], pc.maxInstances);
    float hitT[MAX_RAY_HITS];
    float hitA[MAX_RAY_HITS];
    uint hitIdx[MAX_RAY_HITS];
    [unroll]
    for (uint z = 0u; z < MAX_RAY_HITS; ++z) {
        hitT[z] = 1e30f;
        hitA[z] = 0.0f;
        hitIdx[z] = 0u;
    }
    uint hitCount = 0u;

    for (uint ii = 0u; ii < visInsts; ++ii) {
        NgsGpuInstanceBound ib = gInstBounds[ii];
        if (!cyngsRaySphereHit(ro, rd, cam.nearPlane, cam.farPlane, ib.centerRadius.xyz, ib.centerRadius.w)) {
            continue;
        }
        uint gEnd = min(ib.gaussianStart + ib.gaussianCount, pc.maxGaussians);
        for (uint gi = ib.gaussianStart; gi < gEnd; ++gi) {
            NgsGpuGaussian g = gGaussians[gi];
            float3 bMin, bMax;
            cyngsGaussianAabb(g, 3.0f, bMin, bMax);
            if (!cyngsRayAabbHit(ro, invRd, cam.nearPlane, cam.farPlane, bMin, bMax)) continue;
            NgsRayHit h = cyngsEvalRayGaussian(ro, rd, cam.nearPlane, cam.farPlane, g, 1e-3f);
            if (!h.hit) continue;

            // Keep closest MAX_RAY_HITS sorted front-to-back
            if (hitCount < MAX_RAY_HITS) {
                uint pos = hitCount;
                while (pos > 0u && hitT[pos - 1u] > h.tMaxResponse) {
                    hitT[pos] = hitT[pos - 1u];
                    hitA[pos] = hitA[pos - 1u];
                    hitIdx[pos] = hitIdx[pos - 1u];
                    pos--;
                }
                hitT[pos] = h.tMaxResponse;
                hitA[pos] = h.alpha;
                hitIdx[pos] = gi;
                hitCount++;
            } else if (h.tMaxResponse < hitT[MAX_RAY_HITS - 1u]) {
                uint pos = MAX_RAY_HITS - 1u;
                while (pos > 0u && hitT[pos - 1u] > h.tMaxResponse) {
                    hitT[pos] = hitT[pos - 1u];
                    hitA[pos] = hitA[pos - 1u];
                    hitIdx[pos] = hitIdx[pos - 1u];
                    pos--;
                }
                hitT[pos] = h.tMaxResponse;
                hitA[pos] = h.alpha;
                hitIdx[pos] = gi;
            }
        }
    }

    float T = 1.0f;
    float3 accAlb = float3(0.0f);
    float3 accNrm = float3(0.0f);
    float accRgh = 0.0f;
    float accTrn = 0.0f;
    float accZ = 0.0f;
    for (uint i = 0u; i < hitCount; ++i) {
        float w = T * hitA[i];
        NgsGpuGaussian g = gGaussians[hitIdx[i]];
        accAlb += g.albedoTrans.xyz * w;
        accNrm += g.normalInst.xyz * w;
        accRgh += g.scaleRough.w * w;
        accTrn += g.albedoTrans.w * w;
        accZ += hitT[i] * w;
        T *= (1.0f - hitA[i]);
        if (T < CYNGS_MIN_T) break;
    }

    float alpha = 1.0f - T;
    gAlbedoAlpha[pix] = float4(accAlb, alpha);
    gNormalRough[pix] = float4(accNrm, accRgh);
    gDepthTrans[pix] = float4((alpha > 1e-4f) ? (accZ / alpha) : 1e9f, accTrn, 0.0f, 0.0f);
}
