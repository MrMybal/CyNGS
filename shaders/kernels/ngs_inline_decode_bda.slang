// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// Inline CyNNL 0.4.0 Scaffold-GS Anchor Decode kernel (BDA CynnlInlineAddresses path).

import cynnl;
import cyngs;

struct InlineDecodePushConstants {
    uint maxVisibleAnchors;
    uint featureDim;
    uint evalsPerAnchor;
    uint mlpOutputDim;
};

[[vk::push_constant]] ConstantBuffer<InlineDecodePushConstants> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlInlineEvalDesc> gBdaDesc;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlInlineAddresses> gBdaAddrs;
[[vk::binding(2, 0)]] StructuredBuffer<uint> gBdaCounters;
[[vk::binding(3, 0)]] StructuredBuffer<NgsGpuAnchor> gBdaAnchors;
[[vk::binding(4, 0)]] StructuredBuffer<NgsVisibleAnchorMeta> gBdaMeta;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gBdaOutputs;

[shader("compute")]
[numthreads(64, 1, 1)]
void inlineDecodeBda(uint3 tid : SV_DispatchThreadID) {
    uint visEvals = min(gBdaCounters[0], pc.maxVisibleAnchors);
    uint evalIdx = tid.x;
    if (evalIdx >= visEvals) return;

    CynnlInlineEvalDesc desc = gBdaDesc[0];
    CynnlInlineAddresses addrs = gBdaAddrs[0];
    NgsVisibleAnchorMeta meta = gBdaMeta[evalIdx];
    NgsGpuAnchor anc = gBdaAnchors[meta.anchorIdx];

    float outVec[CYNNL_MAX_HIDDEN];
    cyngsEvalAnchorInline(desc, addrs, anc, pc.featureDim,
                          meta.viewDirLocalPad.xyz, meta.viewDirLocalPad.w,
                          meta.subGroup, pc.evalsPerAnchor, outVec);

    uint outBase = evalIdx * pc.mlpOutputDim;
    for (uint o = 0u; o < pc.mlpOutputDim; ++o) {
        gBdaOutputs[outBase + o] = outVec[o];
    }
}
