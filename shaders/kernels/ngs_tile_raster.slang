// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// Path A: 16x16 Groupshared Tile-Based Alpha-Blended PBR G-Buffer Rasterizer with Early-Z.

import cyngs;

struct TileRasterPushConstants {
    uint width;
    uint height;
    uint tilesX;
    uint hasOpaqueSceneDepth;
};

[[vk::push_constant]] ConstantBuffer<TileRasterPushConstants> pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint2> gTileRanges;
[[vk::binding(1, 0)]] StructuredBuffer<uint> gSortedVals;
[[vk::binding(2, 0)]] StructuredBuffer<NgsGpuProjected> gProjected;
[[vk::binding(3, 0)]] StructuredBuffer<float> gOpaqueDepth;
[[vk::binding(4, 0)]] RWStructuredBuffer<float4> gOutAlbedoAlpha;
[[vk::binding(5, 0)]] RWStructuredBuffer<float4> gOutNormalRough;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> gOutDepthTrans;

static const uint TILE_BATCH = 256u;
groupshared NgsGpuProjected sBatch[TILE_BATCH];

[shader("compute")]
[numthreads(16, 16, 1)]
void tileRasterSorted(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint px = gid.x * 16u + gtid.x;
    uint py = gid.y * 16u + gtid.y;
    uint localIdx = gtid.y * 16u + gtid.x;
    uint tileId = gid.y * pc.tilesX + gid.x;

    bool inBounds = (px < pc.width && py < pc.height);
    uint pix = py * pc.width + px;
    float sceneZ = (inBounds && pc.hasOpaqueSceneDepth != 0u) ? gOpaqueDepth[pix] : 1e9f;
    float2 pCoord = float2(float(px) + 0.5f, float(py) + 0.5f);

    uint2 range = gTileRanges[tileId];
    uint start = range.x;
    uint end = range.y;

    float T = 1.0f;
    float3 accAlbedo = float3(0.0f);
    float3 accNormal = float3(0.0f);
    float accRough = 0.0f;
    float accTrans = 0.0f;
    float accDepth = 0.0f;
    bool done = !inBounds;

    for (uint batchStart = start; batchStart < end; batchStart += TILE_BATCH) {
        uint batchCount = min(TILE_BATCH, end - batchStart);
        if (localIdx < batchCount) {
            uint projIdx = gSortedVals[batchStart + localIdx];
            sBatch[localIdx] = gProjected[projIdx];
        }
        GroupMemoryBarrierWithGroupSync();

        if (!done) {
            for (uint i = 0u; i < batchCount; ++i) {
                NgsGpuProjected g = sBatch[i];
                if (g.meanDepthRad.z >= sceneZ) {
                    done = true; // Early-Z against opaque terrain/scene depth!
                    break;
                }
                float2 d = pCoord - g.meanDepthRad.xy;
                float q = 0.5f * (g.conicOpacity.x * d.x * d.x +
                                  2.0f * g.conicOpacity.y * d.x * d.y +
                                  g.conicOpacity.z * d.y * d.y);
                if (q > 4.5f) continue;
                float a = min(CYNGS_MAX_ALPHA, g.conicOpacity.w * exp(-q));
                if (a < (1.0f / 255.0f)) continue;

                float w = T * a;
                accAlbedo += g.albedoTrans.xyz * w;
                accNormal += g.normalRough.xyz * w;
                accRough += g.normalRough.w * w;
                accTrans += g.albedoTrans.w * w;
                accDepth += g.meanDepthRad.z * w;
                T *= (1.0f - a);
                if (T < CYNGS_MIN_T) {
                    done = true;
                    break;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (inBounds) {
        float alpha = 1.0f - T;
        gOutAlbedoAlpha[pix] = float4(accAlbedo, alpha);
        gOutNormalRough[pix] = float4(accNormal, accRough);
        gOutDepthTrans[pix] = float4((alpha > 1e-4f) ? (accDepth / alpha) : 1e9f, accTrans, 0.0f, 0.0f);
    }
}
