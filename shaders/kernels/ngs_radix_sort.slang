// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// 100% vendor-agnostic stable GPU 4-bit LSD Radix Sort on 32-bit (tileId << 16 | depth16) keys.
// Works identically on NVIDIA (warp 32), AMD (wave 64), Intel, and Mesa Lavapipe.

import cynnl_common;

static const uint RADIX_BLOCK = 256u;
static const uint RADIX_BINS = 16u;

struct RadixPushConstants {
    uint maxElements;
    uint bitShift;
    uint numGroups;     // ceil(maxElements / 256)
    uint scanCount;     // 16 * numGroups
    uint totalTiles;
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]] ConstantBuffer<RadixPushConstants> pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint> gCounters;       // [2] = active sortPairCount
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gKeysIn;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gValsIn;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gKeysOut;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> gValsOut;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> gHistograms;   // [16 * numGroups] bin-major
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> gBlockSums;    // [ceil(scanCount / 256)]
[[vk::binding(7, 0)]] RWStructuredBuffer<uint2> gTileRanges;  // [totalTiles] -> (start, end)

groupshared uint sHist[RADIX_BINS];
groupshared uint sScan[RADIX_BLOCK];

// Pass 1: Per-workgroup 16-bin histogram (bin-major layout: histograms[bin * activeGroups + groupId])
[shader("compute")]
[numthreads(256, 1, 1)]
void radixHistogram(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint groupId = cynnlLinearGroupIndex(gid);
    uint count = min(gCounters[2], pc.maxElements);
    uint activeGroups = (count + RADIX_BLOCK - 1u) / RADIX_BLOCK;
    if (groupId >= activeGroups) return;

    uint tid = gtid.x;
    if (tid < RADIX_BINS) {
        sHist[tid] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint idx = groupId * RADIX_BLOCK + tid;
    if (idx < count) {
        uint digit = (gKeysIn[idx] >> pc.bitShift) & 0xFu;
        InterlockedAdd(sHist[digit], 1u);
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid < RADIX_BINS) {
        gHistograms[tid * activeGroups + groupId] = sHist[tid];
    }
}

// Pass 2a: Blelloch exclusive scan over 256-element blocks of gHistograms
[shader("compute")]
[numthreads(256, 1, 1)]
void radixScanBlocks(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint count = min(gCounters[2], pc.maxElements);
    uint activeGroups = (count + RADIX_BLOCK - 1u) / RADIX_BLOCK;
    uint totalHist = activeGroups * RADIX_BINS;
    uint blockId = gid.x;
    uint tid = gtid.x;
    uint idx = blockId * RADIX_BLOCK + tid;
    if (blockId * RADIX_BLOCK >= totalHist) return;

    uint val = (idx < totalHist) ? gHistograms[idx] : 0u;
    sScan[tid] = val;
    GroupMemoryBarrierWithGroupSync();

    // Up-sweep
    for (uint offset = 1u; offset < RADIX_BLOCK; offset <<= 1u) {
        uint temp = (tid >= offset) ? sScan[tid - offset] : 0u;
        GroupMemoryBarrierWithGroupSync();
        sScan[tid] += temp;
        GroupMemoryBarrierWithGroupSync();
    }

    // Convert inclusive -> exclusive
    uint excl = (tid > 0u) ? sScan[tid - 1u] : 0u;
    if (idx < totalHist) {
        gHistograms[idx] = excl;
    }
    if (tid == RADIX_BLOCK - 1u) {
        gBlockSums[blockId] = sScan[RADIX_BLOCK - 1u];
    }
}

// Pass 2b: Single-workgroup exclusive scan of gBlockSums (supports up to 256*256 = 65536 blocks = 16M keys!)
[shader("compute")]
[numthreads(256, 1, 1)]
void radixScanBlockSums(uint3 gtid : SV_GroupThreadID) {
    uint count = min(gCounters[2], pc.maxElements);
    uint activeGroups = (count + RADIX_BLOCK - 1u) / RADIX_BLOCK;
    uint totalHist = activeGroups * RADIX_BINS;
    uint numBlocks = (totalHist + RADIX_BLOCK - 1u) / RADIX_BLOCK;
    if (numBlocks == 0u) return;

    uint tid = gtid.x;
    uint running = 0u;
    for (uint base = 0u; base < numBlocks; base += RADIX_BLOCK) {
        uint idx = base + tid;
        uint val = (idx < numBlocks) ? gBlockSums[idx] : 0u;
        sScan[tid] = val;
        GroupMemoryBarrierWithGroupSync();

        for (uint offset = 1u; offset < RADIX_BLOCK; offset <<= 1u) {
            uint temp = (tid >= offset) ? sScan[tid - offset] : 0u;
            GroupMemoryBarrierWithGroupSync();
            sScan[tid] += temp;
            GroupMemoryBarrierWithGroupSync();
        }

        uint excl = ((tid > 0u) ? sScan[tid - 1u] : 0u) + running;
        if (idx < numBlocks) {
            gBlockSums[idx] = excl;
        }
        running += sScan[RADIX_BLOCK - 1u];
        GroupMemoryBarrierWithGroupSync();
    }
}

// Pass 2c: Add scanned block offsets back into gHistograms
[shader("compute")]
[numthreads(256, 1, 1)]
void radixAddBlockOffsets(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint count = min(gCounters[2], pc.maxElements);
    uint activeGroups = (count + RADIX_BLOCK - 1u) / RADIX_BLOCK;
    uint totalHist = activeGroups * RADIX_BINS;
    uint blockId = gid.x;
    uint idx = blockId * RADIX_BLOCK + gtid.x;
    if (idx < totalHist && blockId > 0u) {
        gHistograms[idx] += gBlockSums[blockId];
    }
}

// Pass 3: Stable 256-thread scatter using packed 2x16-bit Blelloch prefix rank (8 iterations for 16 bins)
[shader("compute")]
[numthreads(256, 1, 1)]
void radixScatter(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint groupId = cynnlLinearGroupIndex(gid);
    uint count = min(gCounters[2], pc.maxElements);
    uint activeGroups = (count + RADIX_BLOCK - 1u) / RADIX_BLOCK;
    if (groupId >= activeGroups) return;

    uint tid = gtid.x;
    if (tid < RADIX_BINS) {
        sHist[tid] = gHistograms[tid * activeGroups + groupId];
    }
    GroupMemoryBarrierWithGroupSync();

    uint idx = groupId * RADIX_BLOCK + tid;
    bool valid = idx < count;
    uint key = valid ? gKeysIn[idx] : 0xFFFFFFFFu;
    uint val = valid ? gValsIn[idx] : 0u;
    uint digit = valid ? ((key >> pc.bitShift) & 0xFu) : 16u;

    uint localRank = 0u;
    // Pack 2 bins (b0, b1) into low/high 16 bits of uint -> only 8 shared scans!
    for (uint pair = 0u; pair < 8u; ++pair) {
        uint b0 = pair * 2u;
        uint b1 = b0 + 1u;
        uint packed = ((digit == b0) ? 1u : 0u) | ((digit == b1) ? (1u << 16u) : 0u);
        sScan[tid] = packed;
        GroupMemoryBarrierWithGroupSync();

        for (uint offset = 1u; offset < RADIX_BLOCK; offset <<= 1u) {
            uint temp = (tid >= offset) ? sScan[tid - offset] : 0u;
            GroupMemoryBarrierWithGroupSync();
            sScan[tid] += temp;
            GroupMemoryBarrierWithGroupSync();
        }

        uint excl = (tid > 0u) ? sScan[tid - 1u] : 0u;
        if (digit == b0) localRank = excl & 0xFFFFu;
        else if (digit == b1) localRank = excl >> 16u;
        GroupMemoryBarrierWithGroupSync();
    }

    if (valid) {
        uint dst = sHist[digit] + localRank;
        gKeysOut[dst] = key;
        gValsOut[dst] = val;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void clearTileRanges(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < pc.totalTiles) {
        gTileRanges[tid.x] = uint2(0u, 0u);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void identifyTileRanges(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint count = min(gCounters[2], pc.maxElements);
    uint idx = cynnlLinearGroupIndex(gid) * RADIX_BLOCK + gtid.x;
    if (idx >= count) return;

    uint curTile = gKeysIn[idx] >> 16u;
    if (curTile >= pc.totalTiles) return;

    if (idx == 0u) {
        gTileRanges[curTile].x = 0u;
    } else {
        uint prevTile = gKeysIn[idx - 1u] >> 16u;
        if (curTile != prevTile) {
            gTileRanges[curTile].x = idx;
            if (prevTile < pc.totalTiles) {
                gTileRanges[prevTile].y = idx;
            }
        }
    }
    if (idx + 1u == count) {
        gTileRanges[curTile].y = count;
    }
}
