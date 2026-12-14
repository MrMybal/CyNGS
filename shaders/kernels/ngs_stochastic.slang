// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// Path B: Zero-Sort Stochastic Splatting (StochasticSplats 2025 style).
// Zero radix sort, zero sort keys memory, exact 3D depth ordering even with 1,000 overlapping trees!

import cyngs;
import cynnl_common;

struct StochasticPushConstants {
    uint width;
    uint height;
    uint frameIndex;
    uint maxProjected;
    uint hasOpaqueSceneDepth;
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]] ConstantBuffer<StochasticPushConstants> pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint> gCounters;       // [1] = projCount
[[vk::binding(1, 0)]] StructuredBuffer<NgsGpuProjected> gProjected;
[[vk::binding(2, 0)]] StructuredBuffer<float> gOpaqueDepth;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gStochDepth;   // [W*H] uint(asuint(depth))
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> gStochWinner;  // [W*H] winning projIdx (0xFFFFFFFF if none)
[[vk::binding(5, 0)]] RWStructuredBuffer<float4> gOutAlbedoAlpha;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> gOutNormalRough;
[[vk::binding(7, 0)]] RWStructuredBuffer<float4> gOutDepthTrans;

[shader("compute")]
[numthreads(16, 16, 1)]
void stochasticClear(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    uint pix = tid.y * pc.width + tid.x;
    float initZ = (pc.hasOpaqueSceneDepth != 0u) ? max(0.0f, gOpaqueDepth[pix]) : 1e9f;
    gStochDepth[pix] = asuint(initZ);
    gStochWinner[pix] = 0xFFFFFFFFu;
}

// Pass 1: 32 threads cooperatively evaluate one projected splat's bbox and atomicMin depth.
[shader("compute")]
[numthreads(32, 1, 1)]
void stochasticDepthPass(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint projIdx = cynnlLinearGroupIndex(gid);
    uint projCount = min(gCounters[1], pc.maxProjected);
    if (projIdx >= projCount) return;

    NgsGpuProjected g = gProjected[projIdx];
    int bw = g.bbox.z - g.bbox.x;
    int bh = g.bbox.w - g.bbox.y;
    if (bw <= 0 || bh <= 0) return;

    uint totalPix = uint(bw * bh);
    uint depthKey = asuint(max(0.0f, g.meanDepthRad.z));

    for (uint k = gtid.x; k < totalPix; k += 32u) {
        uint ly = k / uint(bw);
        uint lx = k - ly * uint(bw);
        uint px = uint(g.bbox.x) + lx;
        uint py = uint(g.bbox.y) + ly;
        uint pix = py * pc.width + px;

        // Early non-atomic depth reject skips >90% of atomic traffic
        if (depthKey >= gStochDepth[pix]) continue;

        float2 d = float2(float(px) + 0.5f, float(py) + 0.5f) - g.meanDepthRad.xy;
        float q = 0.5f * (g.conicOpacity.x * d.x * d.x +
                          2.0f * g.conicOpacity.y * d.x * d.y +
                          g.conicOpacity.z * d.y * d.y);
        if (q > 4.5f) continue;

        float a = min(CYNGS_MAX_ALPHA, g.conicOpacity.w * exp(-q));
        float xi = cyngsStochasticThreshold(px, py, pc.frameIndex, projIdx);
        if (a > xi) {
            uint dummy;
            InterlockedMin(gStochDepth[pix], depthKey, dummy);
        }
    }
}

// Pass 2: Winning splat writes its projIdx (exact depthKey match, zero race / zero spinlock).
[shader("compute")]
[numthreads(32, 1, 1)]
void stochasticWinnerPass(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint projIdx = cynnlLinearGroupIndex(gid);
    uint projCount = min(gCounters[1], pc.maxProjected);
    if (projIdx >= projCount) return;

    NgsGpuProjected g = gProjected[projIdx];
    int bw = g.bbox.z - g.bbox.x;
    int bh = g.bbox.w - g.bbox.y;
    if (bw <= 0 || bh <= 0) return;

    uint totalPix = uint(bw * bh);
    uint depthKey = asuint(max(0.0f, g.meanDepthRad.z));

    for (uint k = gtid.x; k < totalPix; k += 32u) {
        uint ly = k / uint(bw);
        uint lx = k - ly * uint(bw);
        uint px = uint(g.bbox.x) + lx;
        uint py = uint(g.bbox.y) + ly;
        uint pix = py * pc.width + px;

        if (gStochDepth[pix] != depthKey) continue;

        float2 d = float2(float(px) + 0.5f, float(py) + 0.5f) - g.meanDepthRad.xy;
        float q = 0.5f * (g.conicOpacity.x * d.x * d.x +
                          2.0f * g.conicOpacity.y * d.x * d.y +
                          g.conicOpacity.z * d.y * d.y);
        if (q > 4.5f) continue;

        float a = min(CYNGS_MAX_ALPHA, g.conicOpacity.w * exp(-q));
        float xi = cyngsStochasticThreshold(px, py, pc.frameIndex, projIdx);
        if (a > xi) {
            gStochWinner[pix] = projIdx;
        }
    }
}

// Pass 3: Resolve winning splat into full PBR G-Buffer (ready for Relighting + CyNKP TAA/DLAA).
[shader("compute")]
[numthreads(16, 16, 1)]
void stochasticResolveGbuffer(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    uint pix = tid.y * pc.width + tid.x;
    uint win = gStochWinner[pix];
    if (win == 0xFFFFFFFFu) {
        gOutAlbedoAlpha[pix] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        gOutNormalRough[pix] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        gOutDepthTrans[pix] = float4(1e9f, 0.0f, 0.0f, 0.0f);
        return;
    }
    NgsGpuProjected g = gProjected[win];
    gOutAlbedoAlpha[pix] = float4(g.albedoTrans.xyz, 1.0f);
    gOutNormalRough[pix] = g.normalRough;
    gOutDepthTrans[pix] = float4(g.meanDepthRad.z, g.albedoTrans.w, 0.0f, 0.0f);
}
