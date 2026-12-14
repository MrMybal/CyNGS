// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// .cyngs binary format (v1, little-endian, IEEE 802.3 CRC32 protected, zero Vulkan).
//
// Layout:
//   [0..64)                    CyngsFileHeader (magic "CYNGS\0\r\n", version, CRC32)
//   [64..64 + N*32)            Section table (N x CyngsSectionEntry)
//   64-byte aligned sections:
//     META : Asset metadata, NgsDecoderConfig, local AABB, asset name
//     LODS : Array of NgsLodLevel records
//     ANCR : Compact packed anchors (36 bytes/anchor: float pos[3] + half scale[3] + half rad + half/int8 features)
//     CNNL : Embedded CyNNL 0.4.0 serialized decoder (.cynnl FP16 weights, CRC32 verified)

#pragma once

#include "cyngs/core/asset.hpp"
#include "cyngs/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cyngs {

inline constexpr uint32_t kCyngsFormatVersion = 1u;
inline constexpr uint64_t kCyngsSectionAlignment = 64ull;
inline constexpr uint64_t kCyngsMaxFileSize = 512ull << 20; // 512 MiB sanity cap

struct CyngsFileHeader {
    char magic[8];           // "CYNGS\0\r\n"
    uint32_t formatVersion;  // 1
    uint32_t flags;          // bit 0: hasFp32Weights, bit 1: int8AnchorFeatures
    uint32_t sectionCount;
    uint32_t headerSize;     // 64
    uint64_t totalFileSize;
    uint32_t payloadCrc32;   // CRC32 over bytes [headerSize .. totalFileSize)
    uint32_t headerCrc32;    // CRC32 over bytes [0 .. 36)
    uint8_t reserved[24];
};
static_assert(sizeof(CyngsFileHeader) == 64, "CyngsFileHeader must be 64 bytes");

struct CyngsSectionEntry {
    char tag[4];             // FourCC: META, LODS, ANCR, CNNL
    uint32_t flags;
    uint64_t offset;         // 64-byte aligned offset from file start
    uint64_t byteSize;
    uint32_t crc32;
    uint32_t reserved;
};
static_assert(sizeof(CyngsSectionEntry) == 32, "CyngsSectionEntry must be 32 bytes");

struct CyngsSaveOptions {
    bool embedFp32DecoderWeights = false; // false = ultra-compact FP16 weights (20-100 KB/tree)
};

[[nodiscard]] Result<std::vector<uint8_t>> serializeAsset(const NgsAsset& asset,
                                                          const CyngsSaveOptions& opts = {});
[[nodiscard]] Result<NgsAsset> deserializeAsset(std::span<const uint8_t> bytes);

[[nodiscard]] Status saveAssetToFile(const NgsAsset& asset,
                                     const std::filesystem::path& path,
                                     const CyngsSaveOptions& opts = {});
[[nodiscard]] Result<NgsAsset> loadAssetFromFile(const std::filesystem::path& path);

} // namespace cyngs
