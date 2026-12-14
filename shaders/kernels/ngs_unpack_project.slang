// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

import cyngs;

struct UnpackPushConstants {
    uint maxVisibleAnchors;
    uint childrenPerEval;
    uint floatsPerChild;
    uint mlpOutputDim;
    uint shadingMode;
    float maxChildOffsetScale;
    uint emitSortKeys;       // 1 for Path A (SortedAlphaSplat), 0 for Path B/C
    uint maxTileSplatPairs;
    uint tilesX;
    uint tilesY;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]] ConstantBuffer<UnpackPushConstants> pc;

[[vk::binding(0, 0)]] StructuredBuffer<NgsGpuCamera> gCamera;
[[vk::binding(1, 0)]] StructuredBuffer<NgsGpuInstance> gInstances;
[[vk::binding(2, 0)]] StructuredBuffer<NgsGpuAnchor> gAnchors;
[[vk::binding(3, 0)]] StructuredBuffer<NgsVisibleAnchorMeta> gVisibleMeta;
[[vk::binding(4, 0)]] StructuredBuffer<float> gMlpOutputs;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> gCounters; // [0]=visEvals, [1]=projCount, [2]=sortPairCount
[[vk::binding(6, 0)]] RWStructuredBuffer<NgsGpuGaussian> gGaussians;
[[vk::binding(7, 0)]] RWStructuredBuffer<NgsGpuProjected> gProjected;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> gSortKeys;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> gSortVals;

uint encodeLogDepth16(float z, float nearZ, float farZ) {
    float zc = clamp(z, nearZ, farZ);
    float t = log2(zc / max(1e-5f, nearZ)) / max(1e-4f, log2(farZ / max(1e-5f, nearZ)));
    return uint(clamp(t * 65535.0f, 0.0f, 65535.0f));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void unpackAndProject(uint3 tid : SV_DispatchThreadID) {
    uint visEvals = min(gCounters[0], pc.maxVisibleAnchors);
    uint totalGaussians = visEvals * pc.childrenPerEval;
    uint gi = tid.x;
    if (gi >= totalGaussians) return;

    uint evalIdx = gi / pc.childrenPerEval;
    uint childIdx = gi % pc.childrenPerEval;

    NgsVisibleAnchorMeta meta = gVisibleMeta[evalIdx];
    NgsGpuAnchor anchor = gAnchors[meta.anchorIdx];
    NgsGpuInstance inst = gInstances[meta.instanceIdx];

    float raw[38];
    uint rawBase = evalIdx * pc.mlpOutputDim + childIdx * pc.floatsPerChild;
    for (uint k = 0u; k < pc.floatsPerChild; ++k) {
        raw[k] = gMlpOutputs[rawBase + k];
    }

    NgsGpuGaussian g = cyngsUnpackChildGaussian(
        anchor, raw, pc.shadingMode, pc.maxChildOffsetScale,
        meta.viewDirLocalPad.xyz, meta.lodFade, inst, meta.instanceIdx);
    gGaussians[gi] = g;

    NgsGpuCamera cam = gCamera[0];
    NgsGpuProjected proj;
    if (!cyngsProjectEwaMip(g, cam, proj)) {
        return;
    }

    uint projSlot = 0u;
    InterlockedAdd(gCounters[1], 1u, projSlot);
    uint maxProj = pc.maxVisibleAnchors * pc.childrenPerEval;
    if (projSlot >= maxProj) return;
    gProjected[projSlot] = proj;

    if (pc.emitSortKeys != 0u) {
        uint tx0 = uint(proj.bbox.x) >> 4u;
        uint tx1 = uint(proj.bbox.z - 1) >> 4u;
        uint ty0 = uint(proj.bbox.y) >> 4u;
        uint ty1 = uint(proj.bbox.w - 1) >> 4u;
        uint tileCount = (tx1 - tx0 + 1u) * (ty1 - ty0 + 1u);
        uint pairBase = 0u;
        InterlockedAdd(gCounters[2], tileCount, pairBase);
        if (pairBase >= pc.maxTileSplatPairs) return;

        uint depth16 = encodeLogDepth16(proj.meanDepthRad.z, cam.nearPlane, cam.farPlane);
        uint writeIdx = pairBase;
        for (uint ty = ty0; ty <= ty1; ++ty) {
            for (uint tx = tx0; tx <= tx1; ++tx) {
                if (writeIdx >= pc.maxTileSplatPairs) return;
                uint tileId = ty * pc.tilesX + tx;
                gSortKeys[writeIdx] = (tileId << 16u) | depth16;
                gSortVals[writeIdx] = projSlot;
                writeIdx++;
            }
        }
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void finalizeSortCounts(uint3 tid : SV_DispatchThreadID) {
    if (tid.x == 0u) {
        uint maxProj = pc.maxVisibleAnchors * pc.childrenPerEval;
        uint projCount = min(gCounters[1], maxProj);
        uint pairCount = min(gCounters[2], pc.maxTileSplatPairs);
        gCounters[1] = projCount;
        gCounters[2] = pairCount;

        // [4..6] Indirect dispatch for Path B StochasticSplat (projCount groups)
        uint sgx = min(projCount, 65535u);
        uint sgy = (projCount > 0u) ? ((projCount + sgx - 1u) / max(1u, sgx)) : 0u;
        gCounters[4] = sgx;
        gCounters[5] = sgy;
        gCounters[6] = (projCount > 0u) ? 1u : 0u;

        // [8..10] Indirect dispatch for Radix Sort & IdentifyTileRanges (ceil(pairCount / 256) groups)
        uint rGroups = (pairCount + 255u) / 256u;
        uint rgx = min(rGroups, 65535u);
        uint rgy = (rGroups > 0u) ? ((rGroups + rgx - 1u) / max(1u, rgx)) : 0u;
        gCounters[8] = rgx;
        gCounters[9] = rgy;
        gCounters[10] = (rGroups > 0u) ? 1u : 0u;

        // [12..14] Indirect dispatch for Radix Scan Blocks (ceil(rGroups * 16 / 256) groups)
        uint scanBlocks = (rGroups * 16u + 255u) / 256u;
        gCounters[12] = scanBlocks;
        gCounters[13] = (scanBlocks > 0u) ? 1u : 0u;
        gCounters[14] = (scanBlocks > 0u) ? 1u : 0u;
    }
}
