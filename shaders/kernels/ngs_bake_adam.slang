// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// GPU Baker: Exact Tiny-MLP Input Gradient (dL/dAnchorFeature) + GPU Adam Update + Bitonic Depth Sort.

import cynnl;
import cyngs;

struct BakeAdamPushConstants {
    uint anchorOffset;
    uint anchorCount;
    uint evalsPerAnchor;
    uint featureDim;
    uint inputDim;
    uint mlpOutputDim;
    float gradViewScale;
    float lrPos;
    float lrScale;
    float lrFeat;
    uint adamStep;
    float boundMinX;
    float boundMinY;
    float boundMinZ;
    float boundMaxX;
    float boundMaxY;
    float boundMaxZ;
    uint sortTotalG;
    uint sortPaddedN;
    uint sortStage;
    uint sortPass;
};

[[vk::push_constant]] ConstantBuffer<BakeAdamPushConstants> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlLayerDesc> gMlpLayers;
[[vk::binding(1, 0)]] StructuredBuffer<float> gMlpMasterParams;
[[vk::binding(2, 0)]] StructuredBuffer<float> gTrainIn;
[[vk::binding(3, 0)]] StructuredBuffer<float> gDLdOut;
[[vk::binding(4, 0)]] RWStructuredBuffer<NgsGpuAnchor> gAnchors;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> gAncPosGrad;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> gAncScaleGrad;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> gAdamM;
[[vk::binding(8, 0)]] RWStructuredBuffer<float> gAdamV;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> gSortIdx;
[[vk::binding(10, 0)]] RWStructuredBuffer<float> gSortDepth;

struct BakeProjHead {
    float4 meanDepthMip;
    float4 conicOpacity;
    float4 covRawPad;
    float4 albedoTrans;
    float4 normalRough;
    int4 bbox;
};
[[vk::binding(11, 0)]] StructuredBuffer<BakeProjHead> gBakeProjRo;

float siluDeriv(float x) {
    float s = cyngsSigmoid(x);
    return s * (1.0f + x * (1.0f - s));
}

void adamUpdateScalar(inout float param, float grad, uint idx, float lr, uint step) {
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float g = (isnan(grad) || isinf(grad)) ? 0.0f : clamp(grad, -10.0f, 10.0f);
    float m = b1 * gAdamM[idx] + (1.0f - b1) * g;
    float v = b2 * gAdamV[idx] + (1.0f - b2) * g * g;
    gAdamM[idx] = m;
    gAdamV[idx] = v;
    float bc1 = 1.0f - pow(b1, float(step));
    float bc2 = 1.0f - pow(b2, float(step));
    float stepSz = lr * sqrt(bc2) / max(1e-8f, bc1);
    param -= stepSz * m / (sqrt(v) + eps);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void bakeInitBitonicSort(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.sortPaddedN) return;
    if (i < pc.sortTotalG) {
        BakeProjHead bp = gBakeProjRo[i];
        gSortIdx[i] = i;
        gSortDepth[i] = (bp.covRawPad.w > 0.5f) ? bp.meanDepthMip.z : 1e30f;
    } else {
        gSortIdx[i] = 0xFFFFFFFFu;
        gSortDepth[i] = 1e30f;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void bakeBitonicSortStep(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.sortPaddedN) return;
    uint ixj = i ^ pc.sortPass;
    if (ixj > i && ixj < pc.sortPaddedN) {
        bool ascending = ((i & pc.sortStage) == 0u);
        float di = gSortDepth[i];
        float dj = gSortDepth[ixj];
        bool doSwap = ascending ? (di > dj) : (di < dj);
        if (doSwap) {
            gSortDepth[i] = dj;
            gSortDepth[ixj] = di;
            uint ki = gSortIdx[i];
            gSortIdx[i] = gSortIdx[ixj];
            gSortIdx[ixj] = ki;
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void bakeAnchorAdamStep(uint3 tid : SV_DispatchThreadID) {
    uint localA = tid.x;
    if (localA >= pc.anchorCount) return;
    uint anchorIdx = pc.anchorOffset + localA;

    float dFeat[16];
    for (uint f = 0u; f < 16u; ++f) dFeat[f] = 0.0f;

    CynnlLayerDesc l0 = gMlpLayers[0];
    CynnlLayerDesc l1 = gMlpLayers[1];
    CynnlLayerDesc l2 = gMlpLayers[2];
    uint H = l0.outDim;

    for (uint sg = 0u; sg < pc.evalsPerAnchor; ++sg) {
        uint sampleIdx = localA * pc.evalsPerAnchor + sg;
        float x0[32];
        uint inBase = sampleIdx * pc.inputDim;
        for (uint i = 0u; i < l0.inDim; ++i) {
            x0[i] = (i < pc.inputDim) ? gTrainIn[inBase + i] : 0.0f;
        }

        float z0[32], a0[32];
        for (uint o = 0u; o < H; ++o) {
            float sum = (l0.useBias != 0u) ? gMlpMasterParams[l0.biasOffset + o] : 0.0f;
            uint wRow = l0.weightOffset + o * l0.inDim;
            for (uint i = 0u; i < l0.inDim; ++i) sum += gMlpMasterParams[wRow + i] * x0[i];
            z0[o] = sum;
            a0[o] = sum * cyngsSigmoid(sum);
        }
        float z1[32];
        for (uint o = 0u; o < H; ++o) {
            float sum = (l1.useBias != 0u) ? gMlpMasterParams[l1.biasOffset + o] : 0.0f;
            uint wRow = l1.weightOffset + o * l1.inDim;
            for (uint i = 0u; i < H; ++i) sum += gMlpMasterParams[wRow + i] * a0[i];
            z1[o] = sum;
        }

        float dZ1[32];
        uint outBase = sampleIdx * pc.mlpOutputDim;
        for (uint i = 0u; i < H; ++i) {
            float acc = 0.0f;
            for (uint o = 0u; o < l2.outDim; ++o) {
                acc += gMlpMasterParams[l2.weightOffset + o * l2.inDim + i] * gDLdOut[outBase + o];
            }
            dZ1[i] = acc * siluDeriv(z1[i]);
        }

        float dZ0[32];
        for (uint i = 0u; i < H; ++i) {
            float acc = 0.0f;
            for (uint o = 0u; o < H; ++o) {
                acc += gMlpMasterParams[l1.weightOffset + o * l1.inDim + i] * dZ1[o];
            }
            dZ0[i] = acc * siluDeriv(z0[i]);
        }

        for (uint f = 0u; f < pc.featureDim; ++f) {
            float acc = 0.0f;
            for (uint o = 0u; o < H; ++o) {
                acc += gMlpMasterParams[l0.weightOffset + o * l0.inDim + f] * dZ0[o];
            }
            dFeat[f] += acc * pc.gradViewScale;
        }
    }

    NgsGpuAnchor anc = gAnchors[anchorIdx];
    uint stateBase = anchorIdx * 22u;

    float px = anc.posRadius.x, py = anc.posRadius.y, pz = anc.posRadius.z;
    adamUpdateScalar(px, asfloat(gAncPosGrad[anchorIdx * 3u + 0u]), stateBase + 0u, pc.lrPos, pc.adamStep);
    adamUpdateScalar(py, asfloat(gAncPosGrad[anchorIdx * 3u + 1u]), stateBase + 1u, pc.lrPos, pc.adamStep);
    adamUpdateScalar(pz, asfloat(gAncPosGrad[anchorIdx * 3u + 2u]), stateBase + 2u, pc.lrPos, pc.adamStep);
    anc.posRadius.x = clamp(px, pc.boundMinX, pc.boundMaxX);
    anc.posRadius.y = clamp(py, pc.boundMinY, pc.boundMaxY);
    anc.posRadius.z = clamp(pz, pc.boundMinZ, pc.boundMaxZ);

    float lsx = log(max(1e-3f, anc.baseScaleLod.x));
    float lsy = log(max(1e-3f, anc.baseScaleLod.y));
    float lsz = log(max(1e-3f, anc.baseScaleLod.z));
    adamUpdateScalar(lsx, asfloat(gAncScaleGrad[anchorIdx * 3u + 0u]), stateBase + 3u, pc.lrScale, pc.adamStep);
    adamUpdateScalar(lsy, asfloat(gAncScaleGrad[anchorIdx * 3u + 1u]), stateBase + 4u, pc.lrScale, pc.adamStep);
    adamUpdateScalar(lsz, asfloat(gAncScaleGrad[anchorIdx * 3u + 2u]), stateBase + 5u, pc.lrScale, pc.adamStep);
    anc.baseScaleLod.x = exp(clamp(lsx, -4.2f, 0.8f));
    anc.baseScaleLod.y = exp(clamp(lsy, -4.2f, 0.8f));
    anc.baseScaleLod.z = exp(clamp(lsz, -4.2f, 0.8f));

    for (uint f = 0u; f < pc.featureDim; ++f) {
        float fv = anc.features[f];
        adamUpdateScalar(fv, dFeat[f], stateBase + 6u + f, pc.lrFeat, pc.adamStep);
        anc.features[f] = clamp(fv, -6.0f, 6.0f);
    }

    gAnchors[anchorIdx] = anc;
    gAncPosGrad[anchorIdx * 3u + 0u] = 0u;
    gAncPosGrad[anchorIdx * 3u + 1u] = 0u;
    gAncPosGrad[anchorIdx * 3u + 2u] = 0u;
    gAncScaleGrad[anchorIdx * 3u + 0u] = 0u;
    gAncScaleGrad[anchorIdx * 3u + 1u] = 0u;
    gAncScaleGrad[anchorIdx * 3u + 2u] = 0u;
}
