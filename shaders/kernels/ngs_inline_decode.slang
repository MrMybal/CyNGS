// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// Inline CyNNL 0.4.0 Scaffold-GS Anchor Decode kernel (Bound Buffers path).

import cynnl;
import cyngs;

struct InlineDecodePushConstants {
    uint maxVisibleAnchors;
    uint featureDim;
    uint evalsPerAnchor;
    uint mlpOutputDim;
};

[[vk::push_constant]] ConstantBuffer<InlineDecodePushConstants> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlInlineEvalDesc> gEvalDesc;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gEncSlices;
[[vk::binding(2, 0)]] StructuredBuffer<CynnlGridLevelDesc> gGridLevels;
[[vk::binding(3, 0)]] ByteAddressBuffer gEncParamsFp16;
[[vk::binding(4, 0)]] StructuredBuffer<CynnlLayerDesc> gMlpLayers;
[[vk::binding(5, 0)]] ByteAddressBuffer gMlpFp16;
[[vk::binding(6, 0)]] StructuredBuffer<uint> gCounters;
[[vk::binding(7, 0)]] StructuredBuffer<NgsGpuAnchor> gAnchors;
[[vk::binding(8, 0)]] StructuredBuffer<NgsVisibleAnchorMeta> gVisibleMeta;
[[vk::binding(9, 0)]] RWStructuredBuffer<float> gMlpOutputs;

[shader("compute")]
[numthreads(64, 1, 1)]
void inlineDecodeBound(uint3 tid : SV_DispatchThreadID) {
    uint visEvals = min(gCounters[0], pc.maxVisibleAnchors);
    uint evalIdx = tid.x;
    if (evalIdx >= visEvals) return;

    CynnlInlineEvalDesc desc = gEvalDesc[0];
    NgsVisibleAnchorMeta meta = gVisibleMeta[evalIdx];
    NgsGpuAnchor anc = gAnchors[meta.anchorIdx];

    float inVec[CYNNL_MAX_HIDDEN];
    [unroll]
    for (uint i = 0u; i < 16u; ++i) {
        inVec[i] = (i < pc.featureDim) ? anc.features[i] : 0.0f;
    }
    inVec[pc.featureDim + 0u] = meta.viewDirLocalPad.x;
    inVec[pc.featureDim + 1u] = meta.viewDirLocalPad.y;
    inVec[pc.featureDim + 2u] = meta.viewDirLocalPad.z;
    inVec[pc.featureDim + 3u] = saturate(meta.viewDirLocalPad.w);
    inVec[pc.featureDim + 4u] = (pc.evalsPerAnchor > 1u)
        ? (float(meta.subGroup) / float(pc.evalsPerAnchor - 1u)) * 2.0f - 1.0f
        : 0.0f;

    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineFp16(desc, 0u, gEncSlices, gGridLevels, gEncParamsFp16, gMlpLayers, gMlpFp16, inVec, outVec);

    uint outBase = evalIdx * pc.mlpOutputDim;
    for (uint o = 0u; o < pc.mlpOutputDim; ++o) {
        gMlpOutputs[outBase + o] = outVec[o];
    }
}
