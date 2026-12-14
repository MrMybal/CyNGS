// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#include "cyngs/core/serializer.hpp"
#include "cynnl/core/serializer.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>

namespace cyngs {

namespace {

static_assert(std::endian::native == std::endian::little,
              "CyNGS .cyngs serialization requires a little-endian host");

constexpr char kCyngsMagic[8] = {'C', 'Y', 'N', 'G', 'S', '\0', '\r', '\n'};
constexpr uint32_t kFlagHasFp32Weights = 1u << 0;
constexpr uint32_t kFlagInt8Features   = 1u << 1;

// Packed on-disk anchor layout (36 bytes per anchor).
#pragma pack(push, 1)
struct DiskAnchorRecord {
    float pos[3];             // 12 B
    uint16_t baseScaleHalf[3];// 6 B
    uint16_t lodRadiusHalf;   // 2 B
    uint8_t featuresRaw[16];  // 16 B (either uint16_t[8] FP16 or int8_t[16] INT8)
};
#pragma pack(pop)
static_assert(sizeof(DiskAnchorRecord) == 36, "DiskAnchorRecord must be 36 bytes");

struct DiskMetaHeader {
    uint32_t preset;
    uint32_t shading;
    uint32_t featureQuant;
    uint32_t childrenPerAnchor;
    float mipFilterVarPx;
    float maxChildOffsetScale;
    float featureQuantScale;
    uint32_t totalAnchors;
    uint32_t lodCount;
    float aabbMin[3];
    float aabbMax[3];
    uint32_t nameBytes;
    uint32_t reserved;
};
static_assert(sizeof(DiskMetaHeader) == 68, "DiskMetaHeader size check");

struct DiskLodRecord {
    uint32_t anchorOffset;
    uint32_t anchorCount;
    float minScreenPixels;
    float maxScreenPixels;
    float opacityScale;
    uint32_t reserved;
};
static_assert(sizeof(DiskLodRecord) == 24, "DiskLodRecord size check");

template <typename T>
void appendPod(std::vector<uint8_t>& buf, const T& v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + sizeof(T));
}

template <typename T>
bool readPod(std::span<const uint8_t> buf, size_t offset, T& out) noexcept {
    if (offset + sizeof(T) > buf.size()) return false;
    std::memcpy(&out, buf.data() + offset, sizeof(T));
    return true;
}

} // namespace

Result<std::vector<uint8_t>> serializeAsset(const NgsAsset& asset, const CyngsSaveOptions& opts) {
    if (!asset.valid()) {
        return Status::error(StatusCode::InvalidArgument, "Cannot serialize invalid NgsAsset");
    }
    if (auto s = validateDecoderConfig(asset.decoderConfig); !s.ok()) {
        return s;
    }

    // 1. Serialize CyNNL 0.4.0 decoder
    cynnl::SaveFlags cnnlFlags = cynnl::SaveFlags::Fp16Weights | cynnl::SaveFlags::EmaWeights;
    if (opts.embedFp32DecoderWeights) {
        cnnlFlags = cnnlFlags | cynnl::SaveFlags::Fp32Weights;
    }
    auto cnnlRes = cynnl::serializeNetwork(*asset.decoder, cnnlFlags);
    if (!cnnlRes.ok()) {
        return cnnlRes.status();
    }
    const std::vector<uint8_t>& cnnlBytes = cnnlRes.value();

    // 2. Build META section
    float featScale = asset.featureQuantScale;
    if (asset.decoderConfig.featureQuant == FeatureQuantMode::Int8x16) {
        float maxAbs = 1e-4f;
        for (const auto& a : asset.anchors) {
            for (uint32_t i = 0; i < kAnchorFeatureDimInt8; ++i) {
                maxAbs = std::max(maxAbs, std::abs(a.features[i]));
            }
        }
        featScale = maxAbs / 127.0f;
    }

    std::vector<uint8_t> metaSec;
    DiskMetaHeader mh{};
    mh.preset = static_cast<uint32_t>(asset.decoderConfig.preset);
    mh.shading = static_cast<uint32_t>(asset.decoderConfig.shading);
    mh.featureQuant = static_cast<uint32_t>(asset.decoderConfig.featureQuant);
    mh.childrenPerAnchor = asset.decoderConfig.childrenPerAnchor;
    mh.mipFilterVarPx = asset.decoderConfig.mipFilterVarPx;
    mh.maxChildOffsetScale = asset.decoderConfig.maxChildOffsetScale;
    mh.featureQuantScale = featScale;
    mh.totalAnchors = static_cast<uint32_t>(asset.anchors.size());
    mh.lodCount = static_cast<uint32_t>(asset.lodLevels.size());
    mh.aabbMin[0] = asset.localBounds.min.x;
    mh.aabbMin[1] = asset.localBounds.min.y;
    mh.aabbMin[2] = asset.localBounds.min.z;
    mh.aabbMax[0] = asset.localBounds.max.x;
    mh.aabbMax[1] = asset.localBounds.max.y;
    mh.aabbMax[2] = asset.localBounds.max.z;
    mh.nameBytes = static_cast<uint32_t>(asset.name.size());
    appendPod(metaSec, mh);
    metaSec.insert(metaSec.end(), asset.name.begin(), asset.name.end());

    // 3. Build LODS section
    std::vector<uint8_t> lodsSec;
    lodsSec.reserve(asset.lodLevels.size() * sizeof(DiskLodRecord));
    for (const auto& l : asset.lodLevels) {
        DiskLodRecord r{};
        r.anchorOffset = l.anchorOffset;
        r.anchorCount = l.anchorCount;
        r.minScreenPixels = l.minScreenPixels;
        r.maxScreenPixels = l.maxScreenPixels;
        r.opacityScale = l.opacityScale;
        appendPod(lodsSec, r);
    }

    // 4. Build ANCR section
    std::vector<uint8_t> ancrSec;
    ancrSec.reserve(asset.anchors.size() * sizeof(DiskAnchorRecord));
    for (const auto& a : asset.anchors) {
        DiskAnchorRecord r{};
        r.pos[0] = a.position.x;
        r.pos[1] = a.position.y;
        r.pos[2] = a.position.z;
        r.baseScaleHalf[0] = cynnl::floatToHalfBits(a.baseScale.x);
        r.baseScaleHalf[1] = cynnl::floatToHalfBits(a.baseScale.y);
        r.baseScaleHalf[2] = cynnl::floatToHalfBits(a.baseScale.z);
        r.lodRadiusHalf = cynnl::floatToHalfBits(a.lodRadius);
        if (asset.decoderConfig.featureQuant == FeatureQuantMode::Int8x16) {
            const float inv = (featScale > 1e-12f) ? (1.0f / featScale) : 1.0f;
            for (uint32_t i = 0; i < kAnchorFeatureDimInt8; ++i) {
                const int q = std::clamp(static_cast<int>(std::lround(a.features[i] * inv)), -127, 127);
                r.featuresRaw[i] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        } else {
            uint16_t h[8]{};
            for (uint32_t i = 0; i < kAnchorFeatureDimFp16; ++i) {
                h[i] = cynnl::floatToHalfBits(a.features[i]);
            }
            std::memcpy(r.featuresRaw, h, sizeof(h));
        }
        appendPod(ancrSec, r);
    }

    // 5. Assemble aligned file image
    struct SecInfo {
        char tag[4];
        const std::vector<uint8_t>* data;
    };
    const SecInfo secs[4] = {
        {{'M', 'E', 'T', 'A'}, &metaSec},
        {{'L', 'O', 'D', 'S'}, &lodsSec},
        {{'A', 'N', 'C', 'R'}, &ancrSec},
        {{'C', 'N', 'N', 'L'}, &cnnlBytes}
    };

    const uint64_t tableEnd = sizeof(CyngsFileHeader) + 4ull * sizeof(CyngsSectionEntry);
    uint64_t cursor = cynnl::alignUp64(tableEnd, kCyngsSectionAlignment);

    CyngsSectionEntry entries[4]{};
    for (uint32_t i = 0; i < 4u; ++i) {
        std::memcpy(entries[i].tag, secs[i].tag, 4);
        entries[i].flags = 0u;
        entries[i].offset = cursor;
        entries[i].byteSize = secs[i].data->size();
        entries[i].crc32 = cynnl::crc32(*secs[i].data);
        entries[i].reserved = 0u;
        cursor = cynnl::alignUp64(cursor + entries[i].byteSize, kCyngsSectionAlignment);
    }

    std::vector<uint8_t> out(static_cast<size_t>(cursor), 0u);
    std::memcpy(out.data() + sizeof(CyngsFileHeader), entries, sizeof(entries));
    for (uint32_t i = 0; i < 4u; ++i) {
        if (!secs[i].data->empty()) {
            std::memcpy(out.data() + entries[i].offset, secs[i].data->data(), secs[i].data->size());
        }
    }

    CyngsFileHeader hdr{};
    std::memcpy(hdr.magic, kCyngsMagic, 8);
    hdr.formatVersion = kCyngsFormatVersion;
    hdr.flags = (opts.embedFp32DecoderWeights ? kFlagHasFp32Weights : 0u) |
                (asset.decoderConfig.featureQuant == FeatureQuantMode::Int8x16 ? kFlagInt8Features : 0u);
    hdr.sectionCount = 4u;
    hdr.headerSize = sizeof(CyngsFileHeader);
    hdr.totalFileSize = out.size();
    hdr.payloadCrc32 = cynnl::crc32(std::span<const uint8_t>(out.data() + hdr.headerSize,
                                                             out.size() - hdr.headerSize));
    hdr.headerCrc32 = cynnl::crc32(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&hdr), 36u));
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    return out;
}

Result<NgsAsset> deserializeAsset(std::span<const uint8_t> bytes) {
    if (bytes.size() < sizeof(CyngsFileHeader) || bytes.size() > kCyngsMaxFileSize) {
        return Status::error(StatusCode::InvalidFormat, "Invalid .cyngs file size");
    }

    CyngsFileHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, kCyngsMagic, 8) != 0) {
        return Status::error(StatusCode::InvalidFormat, "Invalid .cyngs magic header");
    }
    if (hdr.formatVersion != kCyngsFormatVersion) {
        return Status::error(StatusCode::InvalidFormat, "Unsupported .cyngs format version");
    }
    if (hdr.headerSize != sizeof(CyngsFileHeader) || hdr.totalFileSize != bytes.size()) {
        return Status::error(StatusCode::InvalidFormat, ".cyngs header size / totalFileSize mismatch");
    }
    const uint32_t expectedHdrCrc = cynnl::crc32(bytes.subspan(0u, 36u));
    if (expectedHdrCrc != hdr.headerCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, ".cyngs header CRC32 mismatch");
    }
    const uint32_t expectedPayloadCrc = cynnl::crc32(bytes.subspan(hdr.headerSize));
    if (expectedPayloadCrc != hdr.payloadCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, ".cyngs payload CRC32 mismatch");
    }
    if (hdr.sectionCount != 4u) {
        return Status::error(StatusCode::InvalidFormat, ".cyngs expected 4 sections (META/LODS/ANCR/CNNL)");
    }

    const uint64_t tableEnd = sizeof(CyngsFileHeader) + static_cast<uint64_t>(hdr.sectionCount) * sizeof(CyngsSectionEntry);
    if (tableEnd > bytes.size()) {
        return Status::error(StatusCode::InvalidFormat, ".cyngs section table out of bounds");
    }

    std::span<const uint8_t> metaBytes, lodsBytes, ancrBytes, cnnlBytes;
    for (uint32_t i = 0; i < hdr.sectionCount; ++i) {
        CyngsSectionEntry e{};
        readPod(bytes, sizeof(CyngsFileHeader) + static_cast<size_t>(i) * sizeof(CyngsSectionEntry), e);
        if (e.offset < tableEnd || e.offset + e.byteSize > bytes.size() || (e.offset % kCyngsSectionAlignment) != 0ull) {
            return Status::error(StatusCode::InvalidFormat, ".cyngs section bounds/alignment error");
        }
        auto secSpan = bytes.subspan(static_cast<size_t>(e.offset), static_cast<size_t>(e.byteSize));
        if (cynnl::crc32(secSpan) != e.crc32) {
            return Status::error(StatusCode::ChecksumMismatch, ".cyngs section CRC32 mismatch");
        }
        if (std::memcmp(e.tag, "META", 4) == 0) metaBytes = secSpan;
        else if (std::memcmp(e.tag, "LODS", 4) == 0) lodsBytes = secSpan;
        else if (std::memcmp(e.tag, "ANCR", 4) == 0) ancrBytes = secSpan;
        else if (std::memcmp(e.tag, "CNNL", 4) == 0) cnnlBytes = secSpan;
        else return Status::error(StatusCode::InvalidFormat, "Unknown .cyngs section tag");
    }

    if (metaBytes.size() < sizeof(DiskMetaHeader)) {
        return Status::error(StatusCode::InvalidFormat, ".cyngs META section truncated");
    }
    DiskMetaHeader mh{};
    readPod(metaBytes, 0u, mh);
    if (sizeof(DiskMetaHeader) + mh.nameBytes > metaBytes.size()) {
        return Status::error(StatusCode::InvalidFormat, ".cyngs META name out of bounds");
    }

    NgsAsset asset{};
    asset.name.assign(reinterpret_cast<const char*>(metaBytes.data() + sizeof(DiskMetaHeader)), mh.nameBytes);
    asset.decoderConfig.preset = static_cast<NgsPreset>(mh.preset);
    asset.decoderConfig.shading = static_cast<ShadingMode>(mh.shading);
    asset.decoderConfig.featureQuant = static_cast<FeatureQuantMode>(mh.featureQuant);
    asset.decoderConfig.childrenPerAnchor = mh.childrenPerAnchor;
    asset.decoderConfig.mipFilterVarPx = mh.mipFilterVarPx;
    asset.decoderConfig.maxChildOffsetScale = mh.maxChildOffsetScale;
    asset.featureQuantScale = mh.featureQuantScale;
    asset.localBounds.min = {mh.aabbMin[0], mh.aabbMin[1], mh.aabbMin[2]};
    asset.localBounds.max = {mh.aabbMax[0], mh.aabbMax[1], mh.aabbMax[2]};
    if (auto s = validateDecoderConfig(asset.decoderConfig); !s.ok()) {
        return s;
    }

    if (lodsBytes.size() != static_cast<size_t>(mh.lodCount) * sizeof(DiskLodRecord)) {
        return Status::error(StatusCode::InvalidFormat, ".cyngs LODS size mismatch");
    }
    asset.lodLevels.resize(mh.lodCount);
    for (uint32_t i = 0; i < mh.lodCount; ++i) {
        DiskLodRecord r{};
        readPod(lodsBytes, i * sizeof(DiskLodRecord), r);
        if (static_cast<uint64_t>(r.anchorOffset) + r.anchorCount > mh.totalAnchors) {
            return Status::error(StatusCode::InvalidFormat, ".cyngs LOD anchor range out of bounds");
        }
        asset.lodLevels[i] = {r.anchorOffset, r.anchorCount, r.minScreenPixels, r.maxScreenPixels, r.opacityScale};
    }

    if (ancrBytes.size() != static_cast<size_t>(mh.totalAnchors) * sizeof(DiskAnchorRecord)) {
        return Status::error(StatusCode::InvalidFormat, ".cyngs ANCR size mismatch");
    }
    asset.anchors.resize(mh.totalAnchors);
    for (uint32_t i = 0; i < mh.totalAnchors; ++i) {
        DiskAnchorRecord r{};
        readPod(ancrBytes, i * sizeof(DiskAnchorRecord), r);
        auto& a = asset.anchors[i];
        a.position = {r.pos[0], r.pos[1], r.pos[2]};
        a.baseScale = {cynnl::halfBitsToFloat(r.baseScaleHalf[0]),
                       cynnl::halfBitsToFloat(r.baseScaleHalf[1]),
                       cynnl::halfBitsToFloat(r.baseScaleHalf[2])};
        a.lodRadius = cynnl::halfBitsToFloat(r.lodRadiusHalf);
        a.features.fill(0.0f);
        if (asset.decoderConfig.featureQuant == FeatureQuantMode::Int8x16) {
            for (uint32_t k = 0; k < kAnchorFeatureDimInt8; ++k) {
                a.features[k] = static_cast<float>(static_cast<int8_t>(r.featuresRaw[k])) * asset.featureQuantScale;
            }
        } else {
            uint16_t h[8]{};
            std::memcpy(h, r.featuresRaw, sizeof(h));
            for (uint32_t k = 0; k < kAnchorFeatureDimFp16; ++k) {
                a.features[k] = cynnl::halfBitsToFloat(h[k]);
            }
        }
    }
    // Reconstruct per-anchor lodLevel from LOD ranges
    for (uint32_t l = 0; l < static_cast<uint32_t>(asset.lodLevels.size()); ++l) {
        const auto& lvl = asset.lodLevels[l];
        for (uint32_t idx = lvl.anchorOffset; idx < lvl.anchorOffset + lvl.anchorCount; ++idx) {
            asset.anchors[idx].lodLevel = l;
        }
    }

    auto netRes = cynnl::deserializeNetwork(cnnlBytes);
    if (!netRes.ok()) {
        return netRes.status();
    }
    asset.decoder = std::make_shared<cynnl::CpuNetwork>(std::move(netRes.value()));
    return asset;
}

Status saveAssetToFile(const NgsAsset& asset,
                       const std::filesystem::path& path,
                       const CyngsSaveOptions& opts) {
    auto bytesRes = serializeAsset(asset, opts);
    if (!bytesRes.ok()) {
        return bytesRes.status();
    }
    const auto& data = bytesRes.value();
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            return Status::error(StatusCode::IoError, "Failed to open temporary .cyngs file for write");
        }
        f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        if (!f) {
            return Status::error(StatusCode::IoError, "Failed to write .cyngs payload");
        }
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        ec.clear();
        std::filesystem::rename(tmp, path, ec);
        if (ec) {
            return Status::error(StatusCode::IoError, "Failed to finalize .cyngs file rename");
        }
    }
    return Status::success();
}

Result<NgsAsset> loadAssetFromFile(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        return Status::error(StatusCode::IoError, "Failed to open .cyngs file: " + path.string());
    }
    const auto size = f.tellg();
    if (size <= 0 || static_cast<uint64_t>(size) > kCyngsMaxFileSize) {
        return Status::error(StatusCode::InvalidFormat, "Invalid .cyngs file size on disk");
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    f.seekg(0, std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(bytes.data()), size)) {
        return Status::error(StatusCode::IoError, "Failed to read .cyngs file");
    }
    return deserializeAsset(bytes);
}

} // namespace cyngs
