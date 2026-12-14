// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// Dynamic PBR Relighting kernel (Cook-Torrance GGX + Lambert + Foliage Backlit Translucency + Sky).

import cyngs;

struct RelightPushConstants {
    uint width;
    uint height;
    uint useShadowBuffer;
    uint pad0;
};

[[vk::push_constant]] ConstantBuffer<RelightPushConstants> pc;

[[vk::binding(0, 0)]] StructuredBuffer<NgsGpuCamera> gCamera;
[[vk::binding(1, 0)]] StructuredBuffer<NgsGpuSunLight> gLight;
[[vk::binding(2, 0)]] StructuredBuffer<float4> gAlbedoAlpha;
[[vk::binding(3, 0)]] StructuredBuffer<float4> gNormalRough;
[[vk::binding(4, 0)]] StructuredBuffer<float4> gDepthTrans;
[[vk::binding(5, 0)]] StructuredBuffer<float> gShadowVis;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> gOutHdrRgb;

[shader("compute")]
[numthreads(16, 16, 1)]
void relightPbr(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    uint pix = tid.y * pc.width + tid.x;

    NgsGpuCamera cam = gCamera[0];
    NgsGpuSunLight light = gLight[0];
    float3 rayDir = cyngsCameraRayDirWorld(cam, float(tid.x) + 0.5f, float(tid.y) + 0.5f);

    float4 albAlp = gAlbedoAlpha[pix];
    float4 nrmRgh = gNormalRough[pix];
    float4 depTrn = gDepthTrans[pix];
    float shadowVis = (pc.useShadowBuffer != 0u) ? gShadowVis[pix] : 1.0f;

    float3 rgb = cyngsEvalPbrRelight(albAlp, nrmRgh, depTrn.y, rayDir, light, shadowVis);
    gOutHdrRgb[pix] = float4(rgb, albAlp.w);
}
