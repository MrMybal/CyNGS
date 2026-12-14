// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// Public Slang module for CyNGS (Relightable PBR Scaffold-GS on CyNNL 0.4.0).
// Compiles with: -profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name.

module cyngs;

import cynnl;

public static const float CYNGS_PI = 3.14159265358979323846f;
public static const float CYNGS_INV_PI = 0.31830988618379067154f;
public static const float CYNGS_DET_EPS = 1e-8f;
public static const float CYNGS_MAX_ALPHA = 0.99f;
public static const float CYNGS_MIN_T = 0.002f;

public static const uint CYNGS_SHADING_PBR = 0u;
public static const uint CYNGS_SHADING_SH_L1 = 1u;
public static const uint CYNGS_SHADING_SH_L2 = 2u;

// ---------------------------------------------------------------------------
// Scalar-layout GPU POD structs (exact mirror of include/cyngs/vk/session.hpp)
// ---------------------------------------------------------------------------
public struct NgsGpuCamera {
    public uint width;
    public uint height;
    public float fx;
    public float fy;
    public float cx;
    public float cy;
    public float nearPlane;
    public float farPlane;
    public float4 viewRow0; // xyz = row0 of viewRot, w = viewTrans.x
    public float4 viewRow1; // xyz = row1 of viewRot, w = viewTrans.y
    public float4 viewRow2; // xyz = row2 of viewRot, w = viewTrans.z
    public float4 camPosMip; // xyz = world camPos, w = mipFilterVarPx
};

public struct NgsGpuAnchor {
    public float4 posRadius;    // xyz = local position, w = lodRadius
    public float4 baseScaleLod; // xyz = baseScale, w = float(lodLevel)
    public float features[16];  // up to 16 latent features
};

public struct NgsGpuLodLevel {
    public uint anchorOffset;
    public uint anchorCount;
    public float minScreenPixels;
    public float maxScreenPixels;
    public float opacityScale;
    public uint pad0;
    public uint pad1;
    public uint pad2;
};

public struct NgsGpuInstance {
    public float4 row0;
    public float4 row1;
    public float4 row2;
    public float lodBias;
    public uint assetId;
    public uint flags;
    public uint pad;
};

public struct NgsGpuGaussian {
    public float4 posOpacity;   // xyz = world pos, w = opacity
    public float4 scaleRough;   // xyz = world scale, w = roughness
    public float4 rotQuat;      // xyzw = unit quaternion
    public float4 albedoTrans;  // rgb = albedo, w = translucency
    public float4 normalInst;   // xyz = world normal, w = asfloat(instanceId)
};

public struct NgsGpuProjected {
    public float4 meanDepthRad; // xy = mean2D, z = depth, w = radiusPx
    public float4 conicOpacity; // xyz = conic(c00, c01, c11), w = opacityEff
    public float4 albedoTrans;  // rgb = albedo, w = translucency
    public float4 normalRough;  // xyz = normal, w = roughness
    public int4 bbox;           // minX, minY, maxX, maxY
};

public struct NgsGpuSunLight {
    public float4 dirIntensity;   // xyz = unit dir toward sun, w = sunIntensity
    public float4 sunColorAmb;    // rgb = sunColor, w = ambientIntensity
    public float4 skyColorShadow; // rgb = skyColor, w = enableShadows
    public float4 groundColorPad;
    public float4 bgTopPad;
    public float4 bgHorizPad;
};

public struct NgsGpuInstanceBound {
    public float4 centerRadius;
    public uint gaussianStart;
    public uint gaussianCount;
    public uint pad0;
    public uint pad1;
};

public struct NgsVisibleAnchorMeta {
    public uint instanceIdx;
    public uint anchorIdx;
    public uint subGroup;
    public float lodFade;
    public float4 viewDirLocalPad; // xyz = viewDirLocal, w = screenLodFactor
};

// ---------------------------------------------------------------------------
// Math & Activation Helpers
// ---------------------------------------------------------------------------
public float cyngsSigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + exp(-x));
    }
    float e = exp(x);
    return e / (1.0f + e);
}

public float4 cyngsNormalizeQuat(float4 q) {
    float n2 = dot(q, q);
    if (n2 <= 1e-20f) return float4(0.0f, 0.0f, 0.0f, 1.0f);
    return q * rsqrt(n2);
}

public float3 cyngsSafeNormalize(float3 v, float3 fallback) {
    float n2 = dot(v, v);
    if (n2 <= 1e-20f) return fallback;
    return v * rsqrt(n2);
}

public float3x3 cyngsQuatToMat3(float4 qIn) {
    float4 q = cyngsNormalizeQuat(qIn);
    float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    return float3x3(
        1.0f - 2.0f * (yy + zz), 2.0f * (xy - wz),        2.0f * (xz + wy),
        2.0f * (xy + wz),        1.0f - 2.0f * (xx + zz), 2.0f * (yz - wx),
        2.0f * (xz - wy),        2.0f * (yz + wx),        1.0f - 2.0f * (xx + yy)
    );
}

public float4 cyngsMat3ToQuat(float3x3 r) {
    float trace = r[0][0] + r[1][1] + r[2][2];
    float4 q;
    if (trace > 0.0f) {
        float s = 2.0f * sqrt(trace + 1.0f);
        q = float4((r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s, 0.25f * s);
    } else if (r[0][0] > r[1][1] && r[0][0] > r[2][2]) {
        float s = 2.0f * sqrt(1.0f + r[0][0] - r[1][1] - r[2][2]);
        q = float4(0.25f * s, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s, (r[2][1] - r[1][2]) / s);
    } else if (r[1][1] > r[2][2]) {
        float s = 2.0f * sqrt(1.0f + r[1][1] - r[0][0] - r[2][2]);
        q = float4((r[0][1] + r[1][0]) / s, 0.25f * s, (r[1][2] + r[2][1]) / s, (r[0][2] - r[2][0]) / s);
    } else {
        float s = 2.0f * sqrt(1.0f + r[2][2] - r[0][0] - r[1][1]);
        q = float4((r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, 0.25f * s, (r[1][0] - r[0][1]) / s);
    }
    return cyngsNormalizeQuat(q);
}

public float3 cyngsWorldToCamera(NgsGpuCamera cam, float3 p) {
    return float3(
        dot(cam.viewRow0.xyz, p) + cam.viewRow0.w,
        dot(cam.viewRow1.xyz, p) + cam.viewRow1.w,
        dot(cam.viewRow2.xyz, p) + cam.viewRow2.w
    );
}

public float3 cyngsCameraRayDirWorld(NgsGpuCamera cam, float px, float py) {
    float3 dirCam = normalize(float3((px - cam.cx) / cam.fx, (py - cam.cy) / cam.fy, 1.0f));
    float3 d = cam.viewRow0.xyz * dirCam.x + cam.viewRow1.xyz * dirCam.y + cam.viewRow2.xyz * dirCam.z;
    return normalize(d);
}

public float3 cyngsTransformPoint(NgsGpuInstance inst, float3 p) {
    return float3(
        dot(inst.row0.xyz, p) + inst.row0.w,
        dot(inst.row1.xyz, p) + inst.row1.w,
        dot(inst.row2.xyz, p) + inst.row2.w
    );
}

public float3 cyngsEvalSH(float3 c0, float3 c1, float3 c2, float3 c3, float3 dir) {
    const float kC0 = 0.28209479177387814f;
    const float kC1 = 0.4886025119029199f;
    float3 c = c0 * kC0 + c1 * (-kC1 * dir.y) + c2 * (kC1 * dir.z) + c3 * (-kC1 * dir.x) + float3(0.5f);
    return saturate(c);
}

// ---------------------------------------------------------------------------
// Unpack Child Gaussian from Raw CyNNL MLP Output + Instance Transform
// ---------------------------------------------------------------------------
public NgsGpuGaussian cyngsUnpackChildGaussian(
    NgsGpuAnchor anchor,
    float raw[38],
    uint shadingMode,
    float maxChildOffsetScale,
    float3 viewDirLocal,
    float lodFade,
    NgsGpuInstance inst,
    uint instanceIdx)
{
    float3 off = maxChildOffsetScale * float3(tanh(raw[0]), tanh(raw[1]), tanh(raw[2]));
    float3 localPos = anchor.posRadius.xyz + off * anchor.baseScaleLod.xyz;

    float3 sFac = float3(
        exp(clamp(raw[3], -3.5f, 1.25f)),
        exp(clamp(raw[4], -3.5f, 1.25f)),
        exp(clamp(raw[5], -3.5f, 1.25f))
    );
    float3 localScale = max(float3(1e-4f), anchor.baseScaleLod.xyz * sFac);
    float4 localQuat = cyngsNormalizeQuat(float4(raw[6], raw[7], raw[8], raw[9] + 1.0f));
    float opacity = saturate(cyngsSigmoid(raw[10] + 0.5f) * lodFade);

    float3 albedo;
    float3 localNormal;
    float roughness;
    float translucency;
    if (shadingMode == CYNGS_SHADING_PBR) {
        albedo = float3(cyngsSigmoid(raw[11]), cyngsSigmoid(raw[12]), cyngsSigmoid(raw[13]));
        localNormal = cyngsSafeNormalize(float3(raw[14], raw[15] + 0.25f, raw[16]), float3(0.0f, 1.0f, 0.0f));
        roughness = 0.04f + 0.96f * cyngsSigmoid(raw[17]);
        translucency = cyngsSigmoid(raw[18] - 1.0f);
    } else {
        float3 sh0 = float3(raw[11], raw[12], raw[13]);
        float3 sh1 = float3(raw[14], raw[15], raw[16]);
        float3 sh2 = float3(raw[17], raw[18], raw[19]);
        float3 sh3 = float3(raw[20], raw[21], raw[22]);
        albedo = cyngsEvalSH(sh0, sh1, sh2, sh3, viewDirLocal);
        localNormal = float3(0.0f, 1.0f, 0.0f);
        roughness = 1.0f;
        translucency = 0.0f;
    }

    // Transform local -> world via instance matrix
    float3 c0 = float3(inst.row0.x, inst.row1.x, inst.row2.x);
    float3 c1 = float3(inst.row0.y, inst.row1.y, inst.row2.y);
    float3 c2 = float3(inst.row0.z, inst.row1.z, inst.row2.z);
    float sx = max(1e-6f, length(c0));
    float sy = max(1e-6f, length(c1));
    float sz = max(1e-6f, length(c2));

    float3x3 rInst = float3x3(
        c0.x / sx, c1.x / sy, c2.x / sz,
        c0.y / sx, c1.y / sy, c2.y / sz,
        c0.z / sx, c1.z / sy, c2.z / sz
    );
    float3x3 rWorld = mul(rInst, cyngsQuatToMat3(localQuat));

    NgsGpuGaussian g;
    g.posOpacity = float4(cyngsTransformPoint(inst, localPos), opacity);
    g.scaleRough = float4(localScale * float3(sx, sy, sz), roughness);
    g.rotQuat = cyngsMat3ToQuat(rWorld);
    g.albedoTrans = float4(albedo, translucency);
    g.normalInst = float4(cyngsSafeNormalize(mul(rInst, localNormal), float3(0.0f, 1.0f, 0.0f)), asfloat(instanceIdx));
    return g;
}

// ---------------------------------------------------------------------------
// EWA 3D-to-2D Projection + Mip-Splatting Anti-Aliasing
// ---------------------------------------------------------------------------
public bool cyngsProjectEwaMip(NgsGpuGaussian g, NgsGpuCamera cam, out NgsGpuProjected outP) {
    outP = (NgsGpuProjected)0;
    if (g.posOpacity.w <= 1e-4f) return false;

    float3 t = cyngsWorldToCamera(cam, g.posOpacity.xyz);
    if (t.z <= cam.nearPlane || t.z >= cam.farPlane) return false;

    float invZ = 1.0f / t.z;
    float u = cam.fx * t.x * invZ + cam.cx;
    float v = cam.fy * t.y * invZ + cam.cy;

    float limX = 1.3f * (cam.cx / cam.fx) * t.z;
    float limY = 1.3f * (cam.cy / cam.fy) * t.z;
    float txC = clamp(t.x, -limX, limX);
    float tyC = clamp(t.y, -limY, limY);

    float invZ2 = invZ * invZ;
    float j00 = cam.fx * invZ;
    float j02 = -cam.fx * txC * invZ2;
    float j11 = cam.fy * invZ;
    float j12 = -cam.fy * tyC * invZ2;

    float3 T0 = j00 * cam.viewRow0.xyz + j02 * cam.viewRow2.xyz;
    float3 T1 = j11 * cam.viewRow1.xyz + j12 * cam.viewRow2.xyz;

    float3x3 R = cyngsQuatToMat3(g.rotQuat);
    float3 s = g.scaleRough.xyz;
    float3 m0 = float3(R[0][0] * s.x, R[0][1] * s.y, R[0][2] * s.z);
    float3 m1 = float3(R[1][0] * s.x, R[1][1] * s.y, R[1][2] * s.z);
    float3 m2 = float3(R[2][0] * s.x, R[2][1] * s.y, R[2][2] * s.z);

    // Sigma_3D = M * M^T
    float3 cov0 = float3(dot(m0, m0), dot(m0, m1), dot(m0, m2));
    float3 cov1 = float3(cov0.y,      dot(m1, m1), dot(m1, m2));
    float3 cov2 = float3(cov0.z,      cov1.z,      dot(m2, m2));

    float3 P0 = float3(dot(T0, cov0), dot(T0, cov1), dot(T0, cov2));
    float3 P1 = float3(dot(T1, cov0), dot(T1, cov1), dot(T1, cov2));

    float a = max(0.0f, dot(P0, T0));
    float b = dot(P0, T1);
    float c = max(0.0f, dot(P1, T1));

    // Mip-Splatting: Sigma_eff = Sigma_raw + s_px^2 * I
    float s2 = max(0.0f, cam.camPosMip.w);
    float aEff = a + s2;
    float cEff = c + s2;
    float detEff = aEff * cEff - b * b;
    if (!(detEff > 1e-12f)) return false;

    float mipComp = 1.0f;
    if (s2 > 0.0f) {
        float detRaw = max(0.0f, a * c - b * b) + CYNGS_DET_EPS;
        mipComp = sqrt(saturate(detRaw / detEff));
    }
    float alphaEff = g.posOpacity.w * mipComp;
    if (alphaEff <= 1e-4f) return false;

    float invDet = 1.0f / detEff;
    float conic00 =  cEff * invDet;
    float conic01 = -b    * invDet;
    float conic11 =  aEff * invDet;

    float mid = 0.5f * (aEff + cEff);
    float disc = sqrt(max(0.0f, mid * mid - detEff));
    float radius = ceil(3.0f * sqrt(max(0.0f, mid + disc)));
    if (radius <= 0.0f || radius > float(max(cam.width, cam.height)) * 4.0f) return false;

    int minX = max(0, int(floor(u - radius)));
    int maxX = min(int(cam.width), int(ceil(u + radius)));
    int minY = max(0, int(floor(v - radius)));
    int maxY = min(int(cam.height), int(ceil(v + radius)));
    if (minX >= maxX || minY >= maxY) return false;

    outP.meanDepthRad = float4(u, v, t.z, radius);
    outP.conicOpacity = float4(conic00, conic01, conic11, alphaEff);
    outP.albedoTrans = g.albedoTrans;
    outP.normalRough = float4(g.normalInst.xyz, g.scaleRough.w);
    outP.bbox = int4(minX, minY, maxX, maxY);
    return true;
}

// ---------------------------------------------------------------------------
// Dynamic PBR Relighting (Cook-Torrance GGX + Lambert + Foliage Translucency)
// ---------------------------------------------------------------------------
public float3 cyngsEvalPbrRelight(
    float4 albedoAlpha,
    float4 normalRough,
    float translucencyAccum,
    float3 rayDirWorld,
    NgsGpuSunLight light,
    float shadowVis)
{
    float skyT = saturate(rayDirWorld.y * 0.5f + 0.5f);
    float3 bg = lerp(light.bgHorizPad.xyz, light.bgTopPad.xyz, skyT);

    float alpha = saturate(albedoAlpha.w);
    if (alpha <= 1e-4f) return bg;

    float invA = 1.0f / alpha;
    float3 albedo = saturate(albedoAlpha.xyz * invA);
    float3 N = cyngsSafeNormalize(normalRough.xyz * invA, float3(0.0f, 1.0f, 0.0f));
    float rough = clamp(normalRough.w * invA, 0.04f, 1.0f);
    float trans = saturate(translucencyAccum * invA);

    float3 L = cyngsSafeNormalize(light.dirIntensity.xyz, float3(0.0f, 1.0f, 0.0f));
    float3 V = -rayDirWorld;
    float3 H = cyngsSafeNormalize(V + L, N);

    float NdotL = max(0.0f, dot(N, L));
    float NdotV = max(1e-4f, abs(dot(N, V)));
    float NdotH = max(0.0f, dot(N, H));
    float VdotH = max(0.0f, dot(V, H));

    float a2 = rough * rough * rough * rough;
    float denom = NdotH * NdotH * (a2 - 1.0f) + 1.0f;
    float D = a2 / max(1e-6f, CYNGS_PI * denom * denom);
    float k = (rough + 1.0f) * (rough + 1.0f) * 0.125f;
    float gv = NdotV / (NdotV * (1.0f - k) + k);
    float gl = NdotL / (NdotL * (1.0f - k) + k);
    float F = 0.04f + 0.96f * pow(1.0f - VdotH, 5.0f);
    float spec = (D * gv * gl * F) / max(1e-4f, 4.0f * NdotV * NdotL + 1e-4f);

    float vis = saturate(shadowVis);
    float sunI = light.dirIntensity.w;
    float3 sunCol = light.sunColorAmb.xyz;

    float3 diffuse = albedo * ((1.0f - F) * CYNGS_INV_PI);
    float3 direct = (diffuse + float3(spec)) * (NdotL * sunI * vis) * sunCol;

    if (trans > 1e-4f) {
        float backScatter = pow(saturate(dot(V, -L)), 3.0f);
        float wrapBack = max(0.0f, dot(-N, L) * 0.5f + 0.5f);
        direct += albedo * (trans * (0.25f * wrapBack + 0.85f * backScatter) * sunI * vis) * sunCol;
    }

    float hemi = saturate(N.y * 0.5f + 0.5f);
    float3 ambient = albedo * lerp(light.groundColorPad.xyz, light.skyColorShadow.xyz, hemi) * light.sunColorAmb.w;

    float3 shaded = direct + ambient;
    return shaded * alpha + bg * (1.0f - alpha);
}

// ---------------------------------------------------------------------------
// Inline CyNNL 0.4.0 Anchor Decode Helper (works with BDA CynnlInlineAddresses or CynnlInlineBuffers)
// ---------------------------------------------------------------------------
public void cyngsEvalAnchorInline<TNet : ICynnlInlineNetwork>(
    CynnlInlineEvalDesc desc,
    TNet net,
    NgsGpuAnchor anchor,
    uint featureDim,
    float3 viewDirLocal,
    float screenLodFactor,
    uint subGroup,
    uint evalsPerAnchor,
    out float outVec[CYNNL_MAX_HIDDEN])
{
    float inVec[CYNNL_MAX_HIDDEN];
    [unroll]
    for (uint i = 0u; i < 16u; ++i) {
        inVec[i] = (i < featureDim) ? anchor.features[i] : 0.0f;
    }
    inVec[featureDim + 0u] = viewDirLocal.x;
    inVec[featureDim + 1u] = viewDirLocal.y;
    inVec[featureDim + 2u] = viewDirLocal.z;
    inVec[featureDim + 3u] = saturate(screenLodFactor);
    inVec[featureDim + 4u] = (evalsPerAnchor > 1u)
        ? (float(subGroup) / float(evalsPerAnchor - 1u)) * 2.0f - 1.0f
        : 0.0f;
    cynnlEvalInline(desc, 0u, net, inVec, outVec);
}

// Temporal IGN + hash threshold for Zero-Sort Stochastic Splatting (Path B).
public float cyngsStochasticThreshold(uint px, uint py, uint frameIndex, uint splatId) {
    float fx = float(px) + 5.588238f * float((frameIndex * 17u + splatId * 31u) & 255u);
    float fy = float(py) + 5.588238f * float((frameIndex * 43u + splatId * 13u) & 255u);
    float ign = frac(52.9829189f * frac(0.06711056f * fx + 0.00583715f * fy));
    uint h = (px * 73856093u) ^ (py * 19349663u) ^ (splatId * 83492791u) ^ (frameIndex * 2654435761u);
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    float u = float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return frac(ign + u);
}
