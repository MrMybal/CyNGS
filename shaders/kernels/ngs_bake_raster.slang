// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// GPU Differentiable Baker Kernels (works with CyNNL 0.4.0 recordTrainForward / recordTrainBackward).
// Zero extensions beyond core Vulkan 1.2/1.3 (CAS float atomics for 100% vendor parity).

import cynnl_common;
import cyngs;

struct BakePushConstants {
    uint anchorOffset;
    uint anchorCount;
    uint evalsPerAnchor;
    uint childrenPerEval;
    uint floatsPerChild;
    uint featureDim;
    uint inputDim;
    uint mlpOutputDim;
    uint shadingMode;
    uint width;
    uint height;
    float screenLodFactor;
    float lodOpacityScale;
    float maxChildOffsetScale;
    float wAlbedo;
    float wNormal;
    float wRough;
    float wTrans;
    float wAlpha;
    float wScaleReg;
    float maxAnisotropy;
    float gradViewScale;
    float lrPos;
    float lrScale;
    float lrFeat;
    uint adamStep;
    uint numMlpLayers;
    uint hiddenWidth;
    float boundMinX;
    float boundMinY;
    float boundMinZ;
    float boundMaxX;
    float boundMaxY;
    float boundMaxZ;
};

[[vk::push_constant]] ConstantBuffer<BakePushConstants> pc;

// Projected Gaussian with extra raw covariance & mip factor needed for exact EWA backward
struct BakeProjected {
    float4 meanDepthMip;   // xy = mean2D, z = depth, w = mipComp
    float4 conicOpacity;   // xyz = conic(c00,c01,c11), w = opacityEff
    float4 covRawPad;      // xyz = covRaw(a,b,c), w = visible (1/0)
    float4 albedoTrans;    // rgb = albedo, w = translucency
    float4 normalRough;    // xyz = normal, w = roughness
    int4 bbox;             // minX, minY, maxX, maxY
};

// 14 floats per projected Gaussian for CAS atomic accumulation
static const uint PROJ_GRAD_FLOATS = 14u;

void atomicAddFloat(RWStructuredBuffer<uint> buf, uint idx, float val) {
    if (val == 0.0f || isnan(val) || isinf(val)) return;
    uint expected = buf[idx];
    for (uint iter = 0u; iter < 64u; ++iter) {
        uint desired = asuint(asfloat(expected) + val);
        uint prev = 0u;
        InterlockedCompareExchange(buf[idx], expected, desired, prev);
        if (prev == expected) break;
        expected = prev;
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Pack active LOD anchor inputs for CyNNL recordTrainForward
// ---------------------------------------------------------------------------
[[vk::binding(0, 0)]] StructuredBuffer<NgsGpuCamera> gCam;
[[vk::binding(1, 0)]] StructuredBuffer<NgsGpuAnchor> gAnchors;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gTrainInputs;

[shader("compute")]
[numthreads(64, 1, 1)]
void bakePackInputs(uint3 tid : SV_DispatchThreadID) {
    uint sampleIdx = tid.x;
    uint totalSamples = pc.anchorCount * pc.evalsPerAnchor;
    if (sampleIdx >= totalSamples) return;

    uint localA = sampleIdx / pc.evalsPerAnchor;
    uint sg = sampleIdx % pc.evalsPerAnchor;
    NgsGpuAnchor anc = gAnchors[pc.anchorOffset + localA];
    NgsGpuCamera cam = gCam[0];

    float3 vd = cyngsSafeNormalize(cam.camPosMip.xyz - anc.posRadius.xyz, float3(0.0f, 0.0f, 1.0f));
    uint base = sampleIdx * pc.inputDim;
    for (uint f = 0u; f < pc.featureDim; ++f) {
        gTrainInputs[base + f] = anc.features[f];
    }
    gTrainInputs[base + pc.featureDim + 0u] = vd.x;
    gTrainInputs[base + pc.featureDim + 1u] = vd.y;
    gTrainInputs[base + pc.featureDim + 2u] = vd.z;
    gTrainInputs[base + pc.featureDim + 3u] = saturate(pc.screenLodFactor);
    gTrainInputs[base + pc.featureDim + 4u] = (pc.evalsPerAnchor > 1u)
        ? (float(sg) / float(pc.evalsPerAnchor - 1u)) * 2.0f - 1.0f
        : 0.0f;
}

// ---------------------------------------------------------------------------
// Kernel 2: Unpack CyNNL trainOutputs -> BakeProjected + clear grad accumulators
// ---------------------------------------------------------------------------
[[vk::binding(3, 0)]] StructuredBuffer<float> gTrainOutputs;
[[vk::binding(4, 0)]] RWStructuredBuffer<NgsGpuGaussian> gGaussians;
[[vk::binding(5, 0)]] RWStructuredBuffer<BakeProjected> gBakeProj;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> gProjGradBits; // [totalGaussians * 14]
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> gLossAccum;    // [1] float bits

[shader("compute")]
[numthreads(64, 1, 1)]
void bakeUnpackProject(uint3 tid : SV_DispatchThreadID) {
    uint gi = tid.x;
    uint totalG = pc.anchorCount * pc.evalsPerAnchor * pc.childrenPerEval;
    if (gi == 0u) {
        gLossAccum[0] = 0u;
    }
    if (gi >= totalG) return;

    for (uint k = 0u; k < PROJ_GRAD_FLOATS; ++k) {
        gProjGradBits[gi * PROJ_GRAD_FLOATS + k] = 0u;
    }

    uint sampleIdx = gi / pc.childrenPerEval;
    uint childIdx = gi % pc.childrenPerEval;
    uint localA = sampleIdx / pc.evalsPerAnchor;
    NgsGpuAnchor anc = gAnchors[pc.anchorOffset + localA];
    NgsGpuCamera cam = gCam[0];

    float raw[38];
    uint rawBase = sampleIdx * pc.mlpOutputDim + childIdx * pc.floatsPerChild;
    for (uint k = 0u; k < pc.floatsPerChild; ++k) {
        raw[k] = gTrainOutputs[rawBase + k];
    }

    NgsGpuInstance idInst;
    idInst.row0 = float4(1, 0, 0, 0);
    idInst.row1 = float4(0, 1, 0, 0);
    idInst.row2 = float4(0, 0, 1, 0);
    idInst.lodBias = 0.0f; idInst.assetId = 0u; idInst.flags = 0u; idInst.pad = 0u;

    float3 vd = cyngsSafeNormalize(cam.camPosMip.xyz - anc.posRadius.xyz, float3(0.0f, 0.0f, 1.0f));
    NgsGpuGaussian g = cyngsUnpackChildGaussian(
        anc, raw, pc.shadingMode, pc.maxChildOffsetScale, vd, pc.lodOpacityScale, idInst, 0u);
    gGaussians[gi] = g;

    BakeProjected bp = (BakeProjected)0;
    float3 t = cyngsWorldToCamera(cam, g.posOpacity.xyz);
    if (g.posOpacity.w > 1e-4f && t.z > cam.nearPlane && t.z < cam.farPlane) {
        float invZ = 1.0f / t.z;
        float u = cam.fx * t.x * invZ + cam.cx;
        float v = cam.fy * t.y * invZ + cam.cy;
        float limX = 1.3f * (cam.cx / cam.fx) * t.z;
        float limY = 1.3f * (cam.cy / cam.fy) * t.z;
        float txC = clamp(t.x, -limX, limX);
        float tyC = clamp(t.y, -limY, limY);
        float invZ2 = invZ * invZ;
        float3 T0 = (cam.fx * invZ) * cam.viewRow0.xyz + (-cam.fx * txC * invZ2) * cam.viewRow2.xyz;
        float3 T1 = (cam.fy * invZ) * cam.viewRow1.xyz + (-cam.fy * tyC * invZ2) * cam.viewRow2.xyz;

        float3x3 R = cyngsQuatToMat3(g.rotQuat);
        float3 s = g.scaleRough.xyz;
        float3 m0 = float3(R[0][0] * s.x, R[0][1] * s.y, R[0][2] * s.z);
        float3 m1 = float3(R[1][0] * s.x, R[1][1] * s.y, R[1][2] * s.z);
        float3 m2 = float3(R[2][0] * s.x, R[2][1] * s.y, R[2][2] * s.z);
        float3 cov0 = float3(dot(m0, m0), dot(m0, m1), dot(m0, m2));
        float3 cov1 = float3(cov0.y,      dot(m1, m1), dot(m1, m2));
        float3 cov2 = float3(cov0.z,      cov1.z,      dot(m2, m2));
        float3 P0 = float3(dot(T0, cov0), dot(T0, cov1), dot(T0, cov2));
        float3 P1 = float3(dot(T1, cov0), dot(T1, cov1), dot(T1, cov2));

        float a = max(0.0f, dot(P0, T0));
        float b = dot(P0, T1);
        float c = max(0.0f, dot(P1, T1));
        float s2 = max(0.0f, cam.camPosMip.w);
        float aEff = a + s2;
        float cEff = c + s2;
        float detEff = aEff * cEff - b * b;
        if (detEff > 1e-12f) {
            float mipComp = (s2 > 0.0f) ? sqrt(saturate((max(0.0f, a * c - b * b) + CYNGS_DET_EPS) / detEff)) : 1.0f;
            float alphaEff = g.posOpacity.w * mipComp;
            if (alphaEff > 1e-4f) {
                float invDet = 1.0f / detEff;
                float mid = 0.5f * (aEff + cEff);
                float radius = ceil(3.5f * sqrt(max(0.0f, mid + sqrt(max(0.0f, mid * mid - detEff)))));
                int minX = max(0, int(floor(u - radius)));
                int maxX = min(int(cam.width), int(ceil(u + radius)));
                int minY = max(0, int(floor(v - radius)));
                int maxY = min(int(cam.height), int(ceil(v + radius)));
                if (minX < maxX && minY < maxY && radius <= float(max(cam.width, cam.height)) * 4.0f) {
                    bp.meanDepthMip = float4(u, v, t.z, mipComp);
                    bp.conicOpacity = float4(cEff * invDet, -b * invDet, aEff * invDet, alphaEff);
                    bp.covRawPad = float4(a, b, c, 1.0f);
                    bp.albedoTrans = g.albedoTrans;
                    bp.normalRough = float4(g.normalInst.xyz, g.scaleRough.w);
                    bp.bbox = int4(minX, minY, maxX, maxY);
                }
            }
        }
    }
    gBakeProj[gi] = bp;
}

// ---------------------------------------------------------------------------
// Kernel 3: Differentiable Per-Pixel Forward + Exact Back-to-Front Backward
// (Target resolution is 64..128px, <= 2048 Gaussians -> fast tile-free or depth-sorted per-pixel!)
// ---------------------------------------------------------------------------
[[vk::binding(8, 0)]] StructuredBuffer<float4> gTgtAlbedoAlpha;
[[vk::binding(9, 0)]] StructuredBuffer<float4> gTgtNormalRough;
[[vk::binding(10, 0)]] StructuredBuffer<float4> gTgtDepthTrans;
[[vk::binding(11, 0)]] StructuredBuffer<uint> gSortedIndices; // Front-to-back indices [0..totalG)

static const uint MAX_HIT_PER_PIX = 64u;

float smoothL1(float diff, out float dDiff) {
    const float eps = 1e-6f;
    float s = sqrt(diff * diff + eps);
    dDiff = diff / s;
    return s - sqrt(eps);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void bakeRasterForwardBackward(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    uint pix = tid.y * pc.width + tid.x;
    float2 pCoord = float2(float(tid.x) + 0.5f, float(tid.y) + 0.5f);

    uint totalG = pc.anchorCount * pc.evalsPerAnchor * pc.childrenPerEval;

    uint hitIdx[MAX_HIT_PER_PIX];
    float hitA[MAX_HIT_PER_PIX];
    float hitExpQ[MAX_HIT_PER_PIX];
    uint hitClamped[MAX_HIT_PER_PIX];
    uint hitCount = 0u;

    float T = 1.0f;
    float3 accAlb = float3(0.0f);
    float3 accNrm = float3(0.0f);
    float accRgh = 0.0f;
    float accTrn = 0.0f;

    for (uint si = 0u; si < totalG; ++si) {
        uint gi = gSortedIndices[si];
        BakeProjected g = gBakeProj[gi];
        if (g.covRawPad.w < 0.5f) continue;
        if (int(tid.x) < g.bbox.x || int(tid.x) >= g.bbox.z ||
            int(tid.y) < g.bbox.y || int(tid.y) >= g.bbox.w) continue;

        float2 d = pCoord - g.meanDepthMip.xy;
        float q = 0.5f * (g.conicOpacity.x * d.x * d.x +
                          2.0f * g.conicOpacity.y * d.x * d.y +
                          g.conicOpacity.z * d.y * d.y);
        if (q > 8.5f) continue;
        float expQ = exp(-q);
        float rawA = g.conicOpacity.w * expQ;
        bool cl = rawA >= CYNGS_MAX_ALPHA;
        float a = cl ? CYNGS_MAX_ALPHA : rawA;
        if (a < 1e-5f) continue;

        float w = T * a;
        accAlb += g.albedoTrans.xyz * w;
        accNrm += g.normalRough.xyz * w;
        accRgh += g.normalRough.w * w;
        accTrn += g.albedoTrans.w * w;
        T *= (1.0f - a);

        if (hitCount < MAX_HIT_PER_PIX) {
            hitIdx[hitCount] = gi;
            hitA[hitCount] = a;
            hitExpQ[hitCount] = expQ;
            hitClamped[hitCount] = cl ? 1u : 0u;
            hitCount++;
        }
        if (T < CYNGS_MIN_T || hitCount >= MAX_HIT_PER_PIX) break;
    }

    float alpha = 1.0f - T;
    float4 tgtAlbAlp = gTgtAlbedoAlpha[pix];
    float4 tgtNrmRgh = gTgtNormalRough[pix];
    float4 tgtDepTrn = gTgtDepthTrans[pix];

    float invPix = 1.0f / float(max(1u, pc.width * pc.height));
    float wA = pc.wAlbedo * invPix / 3.0f;
    float wN = pc.wNormal * invPix / 3.0f;
    float wR = pc.wRough * invPix;
    float wTr = pc.wTrans * invPix;
    float wAl = pc.wAlpha * invPix;

    float pixLoss = 0.0f;
    float3 dAlb, dNrm;
    float dRgh, dTrn, dAlp;
    float gTmp;

    pixLoss += wA * smoothL1(accAlb.x - tgtAlbAlp.x, gTmp); dAlb.x = wA * gTmp;
    pixLoss += wA * smoothL1(accAlb.y - tgtAlbAlp.y, gTmp); dAlb.y = wA * gTmp;
    pixLoss += wA * smoothL1(accAlb.z - tgtAlbAlp.z, gTmp); dAlb.z = wA * gTmp;

    pixLoss += wN * smoothL1(accNrm.x - tgtNrmRgh.x, gTmp); dNrm.x = wN * gTmp;
    pixLoss += wN * smoothL1(accNrm.y - tgtNrmRgh.y, gTmp); dNrm.y = wN * gTmp;
    pixLoss += wN * smoothL1(accNrm.z - tgtNrmRgh.z, gTmp); dNrm.z = wN * gTmp;

    pixLoss += wR * smoothL1(accRgh - tgtNrmRgh.w, gTmp);   dRgh = wR * gTmp;
    pixLoss += wTr * smoothL1(accTrn - tgtDepTrn.y, gTmp);  dTrn = wTr * gTmp;
    pixLoss += wAl * smoothL1(alpha - tgtAlbAlp.w, gTmp);   dAlp = wAl * gTmp;

    atomicAddFloat(gLossAccum, 0u, pixLoss);

    // Exact Back-to-Front gradient recursion
    float rAfter = (-dAlp) * T;
    for (uint rk = hitCount; rk > 0u; --rk) {
        uint k = rk - 1u;
        uint gi = hitIdx[k];
        float a = hitA[k];
        float expQ = hitExpQ[k];
        BakeProjected g = gBakeProj[gi];

        float oneMinusA = max(1e-6f, 1.0f - a);
        float tPrev = T / oneMinusA;
        float w = tPrev * a;

        uint base = gi * PROJ_GRAD_FLOATS;
        // 0..1: dMean2D, 2..4: dConic, 5: dOpacityEff, 6..8: dAlbedo, 9..11: dNormal, 12: dRough, 13: dTrans
        atomicAddFloat(gProjGradBits, base + 6u, dAlb.x * w);
        atomicAddFloat(gProjGradBits, base + 7u, dAlb.y * w);
        atomicAddFloat(gProjGradBits, base + 8u, dAlb.z * w);
        atomicAddFloat(gProjGradBits, base + 9u, dNrm.x * w);
        atomicAddFloat(gProjGradBits, base + 10u, dNrm.y * w);
        atomicAddFloat(gProjGradBits, base + 11u, dNrm.z * w);
        atomicAddFloat(gProjGradBits, base + 12u, dRgh * w);
        atomicAddFloat(gProjGradBits, base + 13u, dTrn * w);

        float vI = dot(dAlb, g.albedoTrans.xyz) + dot(dNrm, g.normalRough.xyz)
                 + dRgh * g.normalRough.w + dTrn * g.albedoTrans.w;
        float dLda = tPrev * vI - rAfter / oneMinusA;

        if (hitClamped[k] == 0u) {
            float2 d = pCoord - g.meanDepthMip.xy;
            float dLdq = -dLda * a;
            atomicAddFloat(gProjGradBits, base + 5u, dLda * expQ);
            atomicAddFloat(gProjGradBits, base + 0u, -dLdq * (g.conicOpacity.x * d.x + g.conicOpacity.y * d.y));
            atomicAddFloat(gProjGradBits, base + 1u, -dLdq * (g.conicOpacity.y * d.x + g.conicOpacity.z * d.y));
            atomicAddFloat(gProjGradBits, base + 2u, 0.5f * dLdq * d.x * d.x);
            atomicAddFloat(gProjGradBits, base + 3u, dLdq * d.x * d.y);
            atomicAddFloat(gProjGradBits, base + 4u, 0.5f * dLdq * d.y * d.y);
        }

        rAfter += w * vI;
        T = tPrev;
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: EWA Backward + Unpack Backward -> dLdOutput (for CyNNL recordTrainBackward!)
//           and per-anchor dPos / dScaleLog
// ---------------------------------------------------------------------------
[[vk::binding(12, 0)]] RWStructuredBuffer<float> gDLdOutput;      // [totalSamples * mlpOutputDim]
[[vk::binding(13, 0)]] RWStructuredBuffer<uint> gAnchorPosGrad;   // [totalAnchors * 3] float bits
[[vk::binding(14, 0)]] RWStructuredBuffer<uint> gAnchorScaleGrad; // [totalAnchors * 3] float bits

[shader("compute")]
[numthreads(64, 1, 1)]
void bakeEwaAndUnpackBackward(uint3 tid : SV_DispatchThreadID) {
    uint gi = tid.x;
    uint totalG = pc.anchorCount * pc.evalsPerAnchor * pc.childrenPerEval;
    if (gi >= totalG) return;

    uint sampleIdx = gi / pc.childrenPerEval;
    uint childIdx = gi % pc.childrenPerEval;
    uint localA = sampleIdx / pc.evalsPerAnchor;
    uint anchorIdx = pc.anchorOffset + localA;

    uint outBase = sampleIdx * pc.mlpOutputDim + childIdx * pc.floatsPerChild;
    for (uint k = 0u; k < pc.floatsPerChild; ++k) {
        gDLdOutput[outBase + k] = 0.0f;
    }

    BakeProjected bp = gBakeProj[gi];
    if (bp.covRawPad.w < 0.5f) return;

    NgsGpuGaussian g = gGaussians[gi];
    NgsGpuAnchor anc = gAnchors[anchorIdx];
    NgsGpuCamera cam = gCam[0];

    uint gb = gi * PROJ_GRAD_FLOATS;
    float2 dMean2D = float2(asfloat(gProjGradBits[gb + 0u]), asfloat(gProjGradBits[gb + 1u]));
    float dC00 = asfloat(gProjGradBits[gb + 2u]);
    float dC01 = asfloat(gProjGradBits[gb + 3u]);
    float dC11 = asfloat(gProjGradBits[gb + 4u]);
    float dOpEff = asfloat(gProjGradBits[gb + 5u]);
    float3 dAlb = float3(asfloat(gProjGradBits[gb + 6u]), asfloat(gProjGradBits[gb + 7u]), asfloat(gProjGradBits[gb + 8u]));
    float3 dNrm = float3(asfloat(gProjGradBits[gb + 9u]), asfloat(gProjGradBits[gb + 10u]), asfloat(gProjGradBits[gb + 11u]));
    float dRgh = asfloat(gProjGradBits[gb + 12u]);
    float dTrn = asfloat(gProjGradBits[gb + 13u]);

    // 1. EWA + Mip-Splatting Backward (exact mirror of src/core/ewa.cpp)
    float dOpacity = dOpEff * bp.meanDepthMip.w;
    float dMip = dOpEff * g.posOpacity.w;

    float c00 = bp.conicOpacity.x, c01 = bp.conicOpacity.y, c11 = bp.conicOpacity.z;
    float gc00 = dC00, gc01 = 0.5f * dC01, gc11 = dC11;
    float b00 = c00 * gc00 + c01 * gc01;
    float b01 = c00 * gc01 + c01 * gc11;
    float b10 = c01 * gc00 + c11 * gc01;
    float b11 = c01 * gc01 + c11 * gc11;

    float dA = -(b00 * c00 + b01 * c01);
    float dC = -(b10 * c01 + b11 * c11);
    float dB = -2.0f * (b00 * c01 + b01 * c11);

    float s2 = max(0.0f, cam.camPosMip.w);
    float a = bp.covRawPad.x, b = bp.covRawPad.y, c = bp.covRawPad.z;
    float aEff = a + s2, cEff = c + s2;
    float detEff = aEff * cEff - b * b;
    if (s2 > 0.0f && detEff > 1e-12f && bp.meanDepthMip.w > 1e-7f) {
        float detRawNoEps = a * c - b * b;
        float detRaw = max(0.0f, detRawNoEps) + CYNGS_DET_EPS;
        float coeffEff = -0.5f * dMip * bp.meanDepthMip.w / detEff;
        dA += coeffEff * cEff;
        dC += coeffEff * aEff;
        dB += coeffEff * (-2.0f * b);
        if (detRawNoEps > 0.0f) {
            float coeffRaw = 0.5f * dMip * bp.meanDepthMip.w / detRaw;
            dA += coeffRaw * c;
            dC += coeffRaw * a;
            dB += coeffRaw * (-2.0f * b);
        }
    }

    float gs00 = dA, gs01 = 0.5f * dB, gs11 = dC;
    float3 t = cyngsWorldToCamera(cam, g.posOpacity.xyz);
    float invZ = 1.0f / t.z;
    float invZ2 = invZ * invZ;
    float limX = 1.3f * (cam.cx / cam.fx) * t.z;
    float limY = 1.3f * (cam.cy / cam.fy) * t.z;
    bool clampX = (t.x < -limX || t.x > limX);
    bool clampY = (t.y < -limY || t.y > limY);
    float txC = clamp(t.x, -limX, limX);
    float tyC = clamp(t.y, -limY, limY);

    float3 T0 = (cam.fx * invZ) * cam.viewRow0.xyz + (-cam.fx * txC * invZ2) * cam.viewRow2.xyz;
    float3 T1 = (cam.fy * invZ) * cam.viewRow1.xyz + (-cam.fy * tyC * invZ2) * cam.viewRow2.xyz;

    float4 q = cyngsNormalizeQuat(g.rotQuat);
    float3x3 R = cyngsQuatToMat3(q);
    float3 s = g.scaleRough.xyz;
    float3x3 M = float3x3(
        R[0][0] * s.x, R[0][1] * s.y, R[0][2] * s.z,
        R[1][0] * s.x, R[1][1] * s.y, R[1][2] * s.z,
        R[2][0] * s.x, R[2][1] * s.y, R[2][2] * s.z
    );
    float3x3 cov3 = mul(M, transpose(M));

    float3 GTmp0 = gs00 * T0 + gs01 * T1;
    float3 GTmp1 = gs01 * T0 + gs11 * T1;
    float3x3 gCov3 = float3x3(
        T0.x * GTmp0 + T1.x * GTmp1,
        T0.y * GTmp0 + T1.y * GTmp1,
        T0.z * GTmp0 + T1.z * GTmp1
    );

    float3 gT0 = 2.0f * mul(GTmp0, cov3);
    float3 gT1 = 2.0f * mul(GTmp1, cov3);
    float gJ00 = dot(gT0, cam.viewRow0.xyz);
    float gJ02 = dot(gT0, cam.viewRow2.xyz);
    float gJ11 = dot(gT1, cam.viewRow1.xyz);
    float gJ12 = dot(gT1, cam.viewRow2.xyz);

    float invZ3 = invZ2 * invZ;
    float dTx = dMean2D.x * cam.fx * invZ;
    float dTy = dMean2D.y * cam.fy * invZ;
    float dTz = -dMean2D.x * cam.fx * t.x * invZ2 - dMean2D.y * cam.fy * t.y * invZ2
                -gJ00 * cam.fx * invZ2 - gJ11 * cam.fy * invZ2;
    if (!clampX) { dTx += gJ02 * (-cam.fx * invZ2); dTz += gJ02 * (2.0f * cam.fx * txC * invZ3); }
    else         { dTz += gJ02 * (cam.fx * txC * invZ3); }
    if (!clampY) { dTy += gJ12 * (-cam.fy * invZ2); dTz += gJ12 * (2.0f * cam.fy * tyC * invZ3); }
    else         { dTz += gJ12 * (cam.fy * tyC * invZ3); }

    float3 dPos = cam.viewRow0.xyz * dTx + cam.viewRow1.xyz * dTy + cam.viewRow2.xyz * dTz;

    float3x3 gM = mul(gCov3, M);
    float3 dScale = float3(
        2.0f * (gM[0][0] * R[0][0] + gM[1][0] * R[1][0] + gM[2][0] * R[2][0]),
        2.0f * (gM[0][1] * R[0][1] + gM[1][1] * R[1][1] + gM[2][1] * R[2][1]),
        2.0f * (gM[0][2] * R[0][2] + gM[1][2] * R[1][2] + gM[2][2] * R[2][2])
    );

    // Anti-needle scale anisotropy regularization
    if (pc.wScaleReg > 0.0f) {
        float regW = pc.wScaleReg / float(max(1u, totalG));
        float maxR = max(1.1f, pc.maxAnisotropy);
        float sArr[3] = { s.x, s.y, s.z };
        uint iMax = (s.x >= s.y && s.x >= s.z) ? 0u : ((s.y >= s.z) ? 1u : 2u);
        uint iMin = (s.x <= s.y && s.x <= s.z) ? 0u : ((s.y <= s.z) ? 1u : 2u);
        float sMax = max(1e-5f, sArr[iMax]);
        float sMin = max(1e-5f, sArr[iMin]);
        float ratio = sMax / sMin;
        if (ratio > maxR) {
            float diff = ratio - maxR;
            float dDiff = 2.0f * regW * diff;
            if (iMax == 0u) dScale.x += dDiff / sMin;
            else if (iMax == 1u) dScale.y += dDiff / sMin;
            else dScale.z += dDiff / sMin;
            if (iMin == 0u) dScale.x += -dDiff * sMax / (sMin * sMin);
            else if (iMin == 1u) dScale.y += -dDiff * sMax / (sMin * sMin);
            else dScale.z += -dDiff * sMax / (sMin * sMin);
        }
    }

    float3x3 gR = float3x3(
        2.0f * gM[0][0] * s.x, 2.0f * gM[0][1] * s.y, 2.0f * gM[0][2] * s.z,
        2.0f * gM[1][0] * s.x, 2.0f * gM[1][1] * s.y, 2.0f * gM[1][2] * s.z,
        2.0f * gM[2][0] * s.x, 2.0f * gM[2][1] * s.y, 2.0f * gM[2][2] * s.z
    );

    float qx = q.x, qy = q.y, qz = q.z, qw = q.w;
    float4 dQ = float4(
        2.0f * (gR[0][1]*qy + gR[0][2]*qz + gR[1][0]*qy - 2.0f*gR[1][1]*qx - gR[1][2]*qw + gR[2][0]*qz + gR[2][1]*qw - 2.0f*gR[2][2]*qx),
        2.0f * (-2.0f*gR[0][0]*qy + gR[0][1]*qx + gR[0][2]*qw + gR[1][0]*qx + gR[1][2]*qz - gR[2][0]*qw + gR[2][1]*qz - 2.0f*gR[2][2]*qy),
        2.0f * (-2.0f*gR[0][0]*qz - gR[0][1]*qw + gR[0][2]*qx + gR[1][0]*qw - 2.0f*gR[1][1]*qz + gR[1][2]*qy + gR[2][0]*qx + gR[2][1]*qy),
        2.0f * (-gR[0][1]*qz + gR[0][2]*qy + gR[1][0]*qz - gR[1][2]*qx - gR[2][0]*qy + gR[2][1]*qx)
    );

    // 2. Unpack Child Gaussian Backward -> dLdOutput + Anchor Pos/Scale grads
    float raw[38];
    for (uint k = 0u; k < pc.floatsPerChild; ++k) {
        raw[k] = gTrainOutputs[outBase + k];
    }

    float3 dAncPos = dPos;
    float3 dAncScale = float3(0.0f);
    float3 th = float3(tanh(raw[0]), tanh(raw[1]), tanh(raw[2]));
    float3 off = pc.maxChildOffsetScale * th;
    dAncScale += dPos * off;
    float3 dOffRaw = dPos * anc.baseScaleLod.xyz * pc.maxChildOffsetScale * (1.0f - th * th);
    gDLdOutput[outBase + 0u] = dOffRaw.x;
    gDLdOutput[outBase + 1u] = dOffRaw.y;
    gDLdOutput[outBase + 2u] = dOffRaw.z;

    float3 sRaw = float3(raw[3], raw[4], raw[5]);
    float3 sFac = float3(exp(clamp(sRaw.x, -3.5f, 1.25f)),
                         exp(clamp(sRaw.y, -3.5f, 1.25f)),
                         exp(clamp(sRaw.z, -3.5f, 1.25f)));
    dAncScale += dScale * sFac;
    gDLdOutput[outBase + 3u] = (sRaw.x > -3.5f && sRaw.x < 1.25f) ? (dScale.x * anc.baseScaleLod.x * sFac.x) : 0.0f;
    gDLdOutput[outBase + 4u] = (sRaw.y > -3.5f && sRaw.y < 1.25f) ? (dScale.y * anc.baseScaleLod.y * sFac.y) : 0.0f;
    gDLdOutput[outBase + 5u] = (sRaw.z > -3.5f && sRaw.z < 1.25f) ? (dScale.z * anc.baseScaleLod.z * sFac.z) : 0.0f;

    float4 qRaw = float4(raw[6], raw[7], raw[8], raw[9] + 1.0f);
    float qn2 = dot(qRaw, qRaw);
    if (qn2 > 1e-16f) {
        float invN = rsqrt(qn2);
        float4 u = qRaw * invN;
        float4 dQRaw = (dQ - dot(dQ, u) * u) * invN;
        gDLdOutput[outBase + 6u] = dQRaw.x;
        gDLdOutput[outBase + 7u] = dQRaw.y;
        gDLdOutput[outBase + 8u] = dQRaw.z;
        gDLdOutput[outBase + 9u] = dQRaw.w;
    }

    float sOp = cyngsSigmoid(raw[10] + 0.5f);
    gDLdOutput[outBase + 10u] = dOpacity * pc.lodOpacityScale * sOp * (1.0f - sOp);

    if (pc.shadingMode == CYNGS_SHADING_PBR) {
        float3 sA = float3(cyngsSigmoid(raw[11]), cyngsSigmoid(raw[12]), cyngsSigmoid(raw[13]));
        gDLdOutput[outBase + 11u] = dAlb.x * sA.x * (1.0f - sA.x);
        gDLdOutput[outBase + 12u] = dAlb.y * sA.y * (1.0f - sA.y);
        gDLdOutput[outBase + 13u] = dAlb.z * sA.z * (1.0f - sA.z);

        float3 nRaw = float3(raw[14], raw[15] + 0.25f, raw[16]);
        float nn2 = dot(nRaw, nRaw);
        if (nn2 > 1e-16f) {
            float invN = rsqrt(nn2);
            float3 u = nRaw * invN;
            float3 dNRaw = (dNrm - dot(dNrm, u) * u) * invN;
            gDLdOutput[outBase + 14u] = dNRaw.x;
            gDLdOutput[outBase + 15u] = dNRaw.y;
            gDLdOutput[outBase + 16u] = dNRaw.z;
        }

        float sR = cyngsSigmoid(raw[17]);
        gDLdOutput[outBase + 17u] = dRgh * 0.96f * sR * (1.0f - sR);
        float sT = cyngsSigmoid(raw[18] - 1.0f);
        gDLdOutput[outBase + 18u] = dTrn * sT * (1.0f - sT);
    }

    // Accumulate anchor pos & log-scale gradients
    atomicAddFloat(gAnchorPosGrad, anchorIdx * 3u + 0u, dAncPos.x * pc.gradViewScale);
    atomicAddFloat(gAnchorPosGrad, anchorIdx * 3u + 1u, dAncPos.y * pc.gradViewScale);
    atomicAddFloat(gAnchorPosGrad, anchorIdx * 3u + 2u, dAncPos.z * pc.gradViewScale);
    atomicAddFloat(gAnchorScaleGrad, anchorIdx * 3u + 0u, dAncScale.x * anc.baseScaleLod.x * pc.gradViewScale);
    atomicAddFloat(gAnchorScaleGrad, anchorIdx * 3u + 1u, dAncScale.y * anc.baseScaleLod.y * pc.gradViewScale);
    atomicAddFloat(gAnchorScaleGrad, anchorIdx * 3u + 2u, dAncScale.z * anc.baseScaleLod.z * pc.gradViewScale);
}
