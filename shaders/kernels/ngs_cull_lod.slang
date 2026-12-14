// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

import cyngs;

struct CullPushConstants {
    uint instanceCount;
    uint totalAnchors;
    uint lodCount;
    uint featureDim;
    uint inputDim;
    uint evalsPerAnchor;
    uint maxVisibleAnchors;
    float aabbCenterX;
    float aabbCenterY;
    float aabbCenterZ;
    float aabbRadius;
    uint childrenPerAnchor;
};

[[vk::push_constant]] ConstantBuffer<CullPushConstants> pc;

[[vk::binding(0, 0)]] StructuredBuffer<NgsGpuCamera> gCamera;
[[vk::binding(1, 0)]] StructuredBuffer<NgsGpuInstance> gInstances;
[[vk::binding(2, 0)]] StructuredBuffer<NgsGpuAnchor> gAnchors;
[[vk::binding(3, 0)]] StructuredBuffer<NgsGpuLodLevel> gLods;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gDecoderInputs;
[[vk::binding(5, 0)]] RWStructuredBuffer<NgsVisibleAnchorMeta> gVisibleMeta;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> gCounters; // [0]=visibleEvals, [1]=projCount, [2]=sortPairCount, [3]=visibleInstCount
[[vk::binding(7, 0)]] RWStructuredBuffer<NgsGpuInstanceBound> gInstBounds;

bool isSphereInFrustum(NgsGpuCamera cam, float3 worldCenter, float radius, out float outCamZ) {
    float3 c = cyngsWorldToCamera(cam, worldCenter);
    outCamZ = c.z;
    if (c.z + radius < cam.nearPlane || c.z - radius > cam.farPlane) return false;
    float zTest = max(cam.nearPlane, c.z);
    float halfW = (cam.cx / cam.fx) * zTest;
    float halfH = (cam.cy / cam.fy) * zTest;
    float marginX = radius * sqrt(1.0f + (cam.cx / cam.fx) * (cam.cx / cam.fx)) * 1.05f;
    float marginY = radius * sqrt(1.0f + (cam.cy / cam.fy) * (cam.cy / cam.fy)) * 1.05f;
    if (abs(c.x) > halfW + marginX) return false;
    if (abs(c.y) > halfH + marginY) return false;
    return true;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void resetCounters(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < 16u) {
        gCounters[tid.x] = 0u;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cullAndBuildInputs(uint3 tid : SV_DispatchThreadID) {
    uint instIdx = tid.x;
    if (instIdx >= pc.instanceCount) return;

    NgsGpuCamera cam = gCamera[0];
    NgsGpuInstance inst = gInstances[instIdx];

    float3 c0 = float3(inst.row0.x, inst.row1.x, inst.row2.x);
    float3 c1 = float3(inst.row0.y, inst.row1.y, inst.row2.y);
    float3 c2 = float3(inst.row0.z, inst.row1.z, inst.row2.z);
    float instScale = max(1e-4f, max(length(c0), max(length(c1), length(c2))));

    float3 localCenter = float3(pc.aabbCenterX, pc.aabbCenterY, pc.aabbCenterZ);
    float3 worldCenter = cyngsTransformPoint(inst, localCenter);
    float worldRadius = pc.aabbRadius * instScale;

    float instCamZ = 0.0f;
    if (!isSphereInFrustum(cam, worldCenter, worldRadius, instCamZ)) {
        return;
    }

    // Continuous LOD selection (exact match with CpuNgsSession::selectContinuousLod)
    float projDiamPx = (2.0f * worldRadius * cam.fy) / max(cam.nearPlane, instCamZ);
    float effectivePx = max(0.5f, projDiamPx * pow(2.0f, inst.lodBias));
    float screenLodFactor = saturate(log2(effectivePx + 1.0f) / 10.0f);

    uint primaryLod = (pc.lodCount > 0u) ? (pc.lodCount - 1u) : 0u;
    uint secondaryLod = primaryLod;
    float primaryW = 1.0f;
    float secondaryW = 0.0f;

    for (uint l = 0u; l < pc.lodCount; ++l) {
        NgsGpuLodLevel lvl = gLods[l];
        if (effectivePx >= lvl.minScreenPixels || l + 1u == pc.lodCount) {
            primaryLod = l;
            primaryW = 1.0f;
            secondaryLod = l;
            secondaryW = 0.0f;
            if (l + 1u < pc.lodCount && lvl.minScreenPixels > 0.0f) {
                float fadeTop = lvl.minScreenPixels * 1.35f;
                float fadeBot = lvl.minScreenPixels * 0.85f;
                if (effectivePx < fadeTop && effectivePx > fadeBot) {
                    float t = (effectivePx - fadeBot) / (fadeTop - fadeBot);
                    primaryW = t;
                    secondaryLod = l + 1u;
                    secondaryW = 1.0f - t;
                }
            }
            break;
        }
    }

    float3 n0 = cyngsSafeNormalize(c0, float3(1.0f, 0.0f, 0.0f));
    float3 n1 = cyngsSafeNormalize(c1, float3(0.0f, 1.0f, 0.0f));
    float3 n2 = cyngsSafeNormalize(c2, float3(0.0f, 0.0f, 1.0f));
    float3x3 rInst = float3x3(
        n0.x, n1.x, n2.x,
        n0.y, n1.y, n2.y,
        n0.z, n1.z, n2.z
    );

    // Count how many active anchor evaluations this instance needs (1 atomic per instance!)
    uint bands[2] = { primaryLod, secondaryLod };
    float weights[2] = { primaryW, (secondaryLod != primaryLod) ? secondaryW : 0.0f };

    uint localVisAnchors = 0u;
    for (uint bi = 0u; bi < 2u; ++bi) {
        if (weights[bi] <= 1e-3f) continue;
        NgsGpuLodLevel lvl = gLods[bands[bi]];
        for (uint a = lvl.anchorOffset; a < lvl.anchorOffset + lvl.anchorCount; ++a) {
            NgsGpuAnchor anc = gAnchors[a];
            float3 aWorld = cyngsTransformPoint(inst, anc.posRadius.xyz);
            float aCamZ = 0.0f;
            if (isSphereInFrustum(cam, aWorld, anc.posRadius.w * instScale, aCamZ)) {
                localVisAnchors++;
            }
        }
    }
    if (localVisAnchors == 0u) return;

    uint totalEvals = localVisAnchors * pc.evalsPerAnchor;
    uint baseSlot = 0u;
    InterlockedAdd(gCounters[0], totalEvals, baseSlot);

    // Record macro bounding sphere for fast Path C 3DGRT shadow ray culling
    uint visInstSlot = 0u;
    InterlockedAdd(gCounters[3], 1u, visInstSlot);
    if (visInstSlot < pc.instanceCount && baseSlot < pc.maxVisibleAnchors) {
        uint clampedEvals = min(totalEvals, pc.maxVisibleAnchors - baseSlot);
        uint cpe = pc.childrenPerAnchor / max(1u, pc.evalsPerAnchor);
        NgsGpuInstanceBound ib;
        ib.centerRadius = float4(worldCenter, worldRadius * 1.15f);
        ib.gaussianStart = baseSlot * cpe;
        ib.gaussianCount = clampedEvals * cpe;
        ib.pad0 = instIdx;
        ib.pad1 = 0u;
        gInstBounds[visInstSlot] = ib;
    }

    uint writeSlot = baseSlot;
    for (uint bi = 0u; bi < 2u; ++bi) {
        if (weights[bi] <= 1e-3f) continue;
        NgsGpuLodLevel lvl = gLods[bands[bi]];
        float fade = weights[bi] * lvl.opacityScale;
        for (uint a = lvl.anchorOffset; a < lvl.anchorOffset + lvl.anchorCount; ++a) {
            NgsGpuAnchor anc = gAnchors[a];
            float3 aWorld = cyngsTransformPoint(inst, anc.posRadius.xyz);
            float aCamZ = 0.0f;
            if (!isSphereInFrustum(cam, aWorld, anc.posRadius.w * instScale, aCamZ)) {
                continue;
            }
            float3 vdWorld = cyngsSafeNormalize(cam.camPosMip.xyz - aWorld, float3(0.0f, 0.0f, 1.0f));
            float3 vdLocal = cyngsSafeNormalize(mul(vdWorld, rInst), float3(0.0f, 0.0f, 1.0f));

            for (uint sg = 0u; sg < pc.evalsPerAnchor; ++sg) {
                if (writeSlot >= pc.maxVisibleAnchors) return;
                uint inBase = writeSlot * pc.inputDim;
                for (uint f = 0u; f < pc.featureDim; ++f) {
                    gDecoderInputs[inBase + f] = anc.features[f];
                }
                gDecoderInputs[inBase + pc.featureDim + 0u] = vdLocal.x;
                gDecoderInputs[inBase + pc.featureDim + 1u] = vdLocal.y;
                gDecoderInputs[inBase + pc.featureDim + 2u] = vdLocal.z;
                gDecoderInputs[inBase + pc.featureDim + 3u] = screenLodFactor;
                gDecoderInputs[inBase + pc.featureDim + 4u] = (pc.evalsPerAnchor > 1u)
                    ? (float(sg) / float(pc.evalsPerAnchor - 1u)) * 2.0f - 1.0f
                    : 0.0f;

                NgsVisibleAnchorMeta meta;
                meta.instanceIdx = instIdx;
                meta.anchorIdx = a;
                meta.subGroup = sg;
                meta.lodFade = fade;
                meta.viewDirLocalPad = float4(vdLocal, screenLodFactor);
                gVisibleMeta[writeSlot] = meta;
                writeSlot++;
            }
        }
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void clampIndirectCount(uint3 tid : SV_DispatchThreadID) {
    if (tid.x == 0u) {
        gCounters[0] = min(gCounters[0], pc.maxVisibleAnchors);
        gCounters[3] = min(gCounters[3], pc.instanceCount);
    }
}
