// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#include "cyngs/vk/session.hpp"
#include "cynnl/vk/compute_kernel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace cyngs::vk {

namespace {

using cynnl::vk::BindingHint;
using cynnl::vk::BufferSlice;
using cynnl::vk::ComputeKernel;
using cynnl::vk::ComputeKernelDesc;
using cynnl::vk::DescriptorArena;
using cynnl::vk::DescriptorArenaDesc;
using cynnl::vk::GpuBuffer;
using cynnl::vk::InlineBinding;
using cynnl::vk::InlineEvalDescBuffer;
using cynnl::vk::InlineInferAddresses;
using cynnl::vk::InlineInferBindings;
using cynnl::vk::StagingRange;
using cynnl::vk::VkContext;
using cynnl::vk::VkNetwork;
using cynnl::vk::VkNetworkCreateInfo;
using cynnl::vk::VkTimestampProfiler;

struct CullPushConstants {
    uint32_t instanceCount;
    uint32_t totalAnchors;
    uint32_t lodCount;
    uint32_t featureDim;
    uint32_t inputDim;
    uint32_t evalsPerAnchor;
    uint32_t maxVisibleAnchors;
    float aabbCenterX;
    float aabbCenterY;
    float aabbCenterZ;
    float aabbRadius;
    uint32_t childrenPerAnchor;
};

struct UnpackPushConstants {
    uint32_t maxVisibleAnchors;
    uint32_t childrenPerEval;
    uint32_t floatsPerChild;
    uint32_t mlpOutputDim;
    uint32_t shadingMode;
    float maxChildOffsetScale;
    uint32_t emitSortKeys;
    uint32_t maxTileSplatPairs;
    uint32_t tilesX;
    uint32_t tilesY;
    uint32_t pad0;
    uint32_t pad1;
};

struct RadixPushConstants {
    uint32_t maxElements;
    uint32_t bitShift;
    uint32_t numGroups;
    uint32_t scanCount;
    uint32_t totalTiles;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct TileRasterPushConstants {
    uint32_t width;
    uint32_t height;
    uint32_t tilesX;
    uint32_t hasOpaqueSceneDepth;
};

struct StochasticPushConstants {
    uint32_t width;
    uint32_t height;
    uint32_t frameIndex;
    uint32_t maxProjected;
    uint32_t hasOpaqueSceneDepth;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct RelightPushConstants {
    uint32_t width;
    uint32_t height;
    uint32_t useShadowBuffer;
    uint32_t pad0;
};

struct RayTracePushConstants {
    uint32_t width;
    uint32_t height;
    uint32_t maxGaussians;
    uint32_t maxInstances;
};

struct InlineDecodePushConstants {
    uint32_t maxVisibleAnchors;
    uint32_t featureDim;
    uint32_t evalsPerAnchor;
    uint32_t mlpOutputDim;
};

std::span<const uint32_t> resolveSpirv(const VkContext& ctx,
                                       const cynnl::vk::IShaderBinarySource* overrideSource,
                                       std::string_view name) {
    if (overrideSource) {
        auto s = overrideSource->spirv(name);
        if (!s.empty()) return s;
    }
    if (ctx.shaderSource()) {
        auto s = ctx.shaderSource()->spirv(name);
        if (!s.empty()) return s;
    }
    return embeddedSpirv(name);
}

Result<ComputeKernel> createKernel(const VkContext& ctx,
                                   const cynnl::vk::IShaderBinarySource* overrideSource,
                                   VkPipelineCache cache,
                                   std::string_view progName,
                                   uint32_t bufferCount,
                                   uint32_t pushBytes) {
    const auto* info = findSpirvProgram(progName);
    if (!info) {
        return Status::error(StatusCode::InvalidArgument, "Unknown CyNGS shader program: " + std::string(progName));
    }
    auto spv = resolveSpirv(ctx, overrideSource, progName);
    if (spv.empty()) {
        return Status::error(StatusCode::InvalidFormat,
                             "Missing SPIR-V for " + std::string(progName) +
                             " (if CYNGS_EMBED_SPIRV=OFF, supply SpirvLibrary via VkNgsCreateInfo::shaderSource)");
    }
    ComputeKernelDesc desc{};
    desc.spirv = spv;
    desc.entryPoint = info->entryPoint;
    desc.storageBufferCount = bufferCount;
    desc.pushConstantBytes = pushBytes;
    desc.pipelineCache = cache;
    return ComputeKernel::create(ctx, desc);
}

std::vector<GpuAnchor> packAnchors(const NgsAsset& asset) {
    std::vector<GpuAnchor> out(asset.anchors.size());
    for (size_t i = 0; i < asset.anchors.size(); ++i) {
        const auto& a = asset.anchors[i];
        auto& g = out[i];
        g.posRadius[0] = a.position.x;
        g.posRadius[1] = a.position.y;
        g.posRadius[2] = a.position.z;
        g.posRadius[3] = a.lodRadius;
        g.baseScaleLod[0] = a.baseScale.x;
        g.baseScaleLod[1] = a.baseScale.y;
        g.baseScaleLod[2] = a.baseScale.z;
        g.baseScaleLod[3] = static_cast<float>(a.lodLevel);
        for (uint32_t f = 0; f < kAnchorFeatureDimInt8; ++f) {
            g.features[f] = a.features[f];
        }
    }
    return out;
}

std::vector<GpuLodLevel> packLods(const NgsAsset& asset) {
    std::vector<GpuLodLevel> out(asset.lodLevels.size());
    for (size_t i = 0; i < asset.lodLevels.size(); ++i) {
        const auto& l = asset.lodLevels[i];
        out[i] = {l.anchorOffset, l.anchorCount, l.minScreenPixels, l.maxScreenPixels, l.opacityScale, {0, 0, 0}};
    }
    return out;
}

} // namespace

GpuCamera packGpuCamera(const Camera& cam, float mipFilterVarPx) noexcept {
    GpuCamera g{};
    g.width = cam.width;
    g.height = cam.height;
    g.fx = cam.fx;
    g.fy = cam.fy;
    g.cx = cam.cx;
    g.cy = cam.cy;
    g.nearPlane = cam.nearPlane;
    g.farPlane = cam.farPlane;
    for (uint32_t r = 0; r < 3u; ++r) {
        g.viewRot[r * 4u + 0u] = cam.viewRot(r, 0);
        g.viewRot[r * 4u + 1u] = cam.viewRot(r, 1);
        g.viewRot[r * 4u + 2u] = cam.viewRot(r, 2);
        g.viewRot[r * 4u + 3u] = cam.viewTrans[r];
    }
    g.camPos[0] = cam.position.x;
    g.camPos[1] = cam.position.y;
    g.camPos[2] = cam.position.z;
    g.camPos[3] = mipFilterVarPx;
    return g;
}

GpuSunLight packGpuSunLight(const SunLight& light, bool enableShadows) noexcept {
    GpuSunLight g{};
    const Vec3 d = normalize(light.direction, {0.0f, 1.0f, 0.0f});
    g.dirIntensity[0] = d.x; g.dirIntensity[1] = d.y; g.dirIntensity[2] = d.z; g.dirIntensity[3] = light.sunIntensity;
    g.sunColorAmb[0] = light.sunColor.x; g.sunColorAmb[1] = light.sunColor.y; g.sunColorAmb[2] = light.sunColor.z;
    g.sunColorAmb[3] = light.ambientIntensity;
    g.skyColorPad[0] = light.skyColor.x; g.skyColorPad[1] = light.skyColor.y; g.skyColorPad[2] = light.skyColor.z;
    g.skyColorPad[3] = enableShadows ? 1.0f : 0.0f;
    g.groundColorPad[0] = light.groundColor.x; g.groundColorPad[1] = light.groundColor.y; g.groundColorPad[2] = light.groundColor.z;
    g.bgTopPad[0] = light.bgSkyTop.x; g.bgTopPad[1] = light.bgSkyTop.y; g.bgTopPad[2] = light.bgSkyTop.z;
    g.bgHorizPad[0] = light.bgSkyHorizon.x; g.bgHorizPad[1] = light.bgSkyHorizon.y; g.bgHorizPad[2] = light.bgSkyHorizon.z;
    return g;
}

GpuInstance packGpuInstance(const NgsInstance& inst) noexcept {
    GpuInstance g{};
    for (uint32_t c = 0; c < 4u; ++c) {
        g.row0[c] = inst.localToWorld(0, c);
        g.row1[c] = inst.localToWorld(1, c);
        g.row2[c] = inst.localToWorld(2, c);
    }
    g.lodBias = inst.lodBias;
    g.assetId = inst.assetId;
    g.flags = inst.flags;
    return g;
}

struct VkNgsSession::Impl {
    VkContext ctx{};
    VkNgsCreateInfo info{};
    VkNetwork decoder{};
    DescriptorArena arena{};
    VkTimestampProfiler profiler{};
    bool profilerEnabled = false;
    bool bdaActive = false;

    // Inline eval helpers (for cynnlEvalInline bound/BDA decode)
    InlineEvalDescBuffer inlineDescBuf{};
    GpuBuffer inlineAddrsBuf{};

    // Asset state
    uint32_t uploadedAnchorCount = 0u;
    uint32_t uploadedLodCount = 0u;
    Aabb assetBounds{};
    uint32_t maxAnchorCapacity = 4096u;
    uint32_t maxGaussians = 0u;
    uint32_t maxTiles = 0u;

    // Device buffers
    GpuBuffer cameraBuf;
    GpuBuffer sunBuf;
    GpuBuffer anchorsBuf;
    GpuBuffer lodsBuf;
    GpuBuffer instancesBuf;
    GpuBuffer instBoundsBuf;
    GpuBuffer countersBuf;         // uint[8]: [0]=visEvals, [1]=projCount, [2]=sortPairCount, [3]=visInstCount
    GpuBuffer decoderInBuf;
    GpuBuffer decoderOutBuf;
    GpuBuffer visibleMetaBuf;
    GpuBuffer gaussiansBuf;
    GpuBuffer projectedBuf;
    GpuBuffer sortKeysA;
    GpuBuffer sortKeysB;
    GpuBuffer sortValsA;
    GpuBuffer sortValsB;
    GpuBuffer radixHistBuf;
    GpuBuffer radixBlockSumsBuf;
    GpuBuffer tileRangesBuf;
    GpuBuffer opaqueDepthBuf;
    GpuBuffer stochDepthBuf;
    GpuBuffer stochWinnerBuf;
    GpuBuffer gbufAlbedoAlpha;
    GpuBuffer gbufNormalRough;
    GpuBuffer gbufDepthTrans;
    GpuBuffer shadowVisBuf;
    GpuBuffer outHdrRgbBuf;

    // Compute kernels
    ComputeKernel kResetCounters;
    ComputeKernel kCullLod;
    ComputeKernel kClampIndirect;
    ComputeKernel kUnpackProject;
    ComputeKernel kFinalizeSort;
    ComputeKernel kRadixHist;
    ComputeKernel kRadixScanBlocks;
    ComputeKernel kRadixScanSums;
    ComputeKernel kRadixAddOffsets;
    ComputeKernel kRadixScatter;
    ComputeKernel kClearTileRanges;
    ComputeKernel kIdentifyTileRanges;
    ComputeKernel kTileRaster;
    ComputeKernel kStochClear;
    ComputeKernel kStochDepth;
    ComputeKernel kStochWinner;
    ComputeKernel kStochResolve;
    ComputeKernel kRelight;
    ComputeKernel kRayShadows;
    ComputeKernel kRayPrimary;
    ComputeKernel kInlineDecodeBound;
    ComputeKernel kInlineDecodeBda;

    // Last recorded path (for timestamp decoding)
    RenderPath lastPath = RenderPath::SortedAlphaSplat;
    bool lastHadShadows = false;
};

VkNgsSession::VkNgsSession() = default;
VkNgsSession::~VkNgsSession() = default;
VkNgsSession::VkNgsSession(VkNgsSession&&) noexcept = default;
VkNgsSession& VkNgsSession::operator=(VkNgsSession&&) noexcept = default;

Result<VkNgsSession> VkNgsSession::create(const VkContext& ctx, const VkNgsCreateInfo& info) {
    if (!ctx.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkNgsSession::create: invalid VkContext");
    }
    if (auto s = validateDecoderConfig(info.decoderConfig); !s.ok()) {
        return s;
    }

    VkNgsSession sess;
    sess.impl_ = std::make_unique<Impl>();
    auto& d = *sess.impl_;
    d.ctx = ctx;
    d.info = info;

    const auto& caps = ctx.capabilities();
    d.bdaActive = info.deviceAddressBuffers && caps.supportsBufferDeviceAddress && caps.supportsInt64;

    // 1. Create CyNNL 0.4.0 decoder VkNetwork (inference-only for runtime session!)
    VkNetworkCreateInfo netInfo{};
    netInfo.config = buildDecoderNetworkConfig(info.decoderConfig);
    netInfo.maxBatchSize = std::max(256u, info.maxVisibleAnchors);
    netInfo.maxInferBatchSize = netInfo.maxBatchSize;
    netInfo.enableTraining = false;
    netInfo.inferBackend = info.inferBackend;
    netInfo.maxFramesInFlight = info.maxFramesInFlight;
    netInfo.pipelineCache = info.pipelineCache;
    netInfo.deviceAddressBuffers = d.bdaActive;

    auto netRes = VkNetwork::create(ctx, netInfo);
    if (!netRes.ok()) return netRes.status();
    d.decoder = std::move(netRes.value());

    // Inline eval desc + optional BDA addresses buffer
    auto descRes = InlineEvalDescBuffer::create(ctx, d.decoder, true);
    if (!descRes.ok()) return descRes.status();
    d.inlineDescBuf = std::move(descRes.value());
    if (d.bdaActive) {
        auto addrRes = cynnl::vk::inlineInferAddresses(d.decoder, true);
        if (!addrRes.ok()) return addrRes.status();
        auto ab = GpuBuffer::create(ctx, sizeof(InlineInferAddresses),
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!ab.ok()) return ab.status();
        d.inlineAddrsBuf = std::move(ab.value());
        if (auto s = d.inlineAddrsBuf.uploadHost(&addrRes.value(), sizeof(InlineInferAddresses)); !s.ok()) {
            return s;
        }
    }

    // 2. Descriptor arena & timestamp profiler
    DescriptorArenaDesc ad{};
    ad.frameSlots = std::max(3u, info.maxFramesInFlight);
    ad.setsPerPool = 512u;
    ad.maxBuffersPerSet = 16u;
    auto arenaRes = DescriptorArena::create(ctx, ad);
    if (!arenaRes.ok()) return arenaRes.status();
    d.arena = std::move(arenaRes.value());

    if (info.enableProfiler) {
        auto profRes = VkTimestampProfiler::create(ctx, 16u);
        if (profRes.ok()) {
            d.profiler = std::move(profRes.value());
            d.profilerEnabled = true;
        }
    }

    // 3. Allocate GPU buffers
    const auto devUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    const auto devMem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const auto hostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    auto allocBuf = [&](GpuBuffer& dst, VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags mem) -> Status {
        auto r = GpuBuffer::create(ctx, std::max<VkDeviceSize>(64u, sz), usage, mem);
        if (!r.ok()) return r.status();
        dst = std::move(r.value());
        return Status::success();
    };

    const uint32_t cpe = info.decoderConfig.childrenPerEval();
    d.maxGaussians = info.maxVisibleAnchors * cpe;
    const uint32_t maxTilesX = (info.maxWidth + 15u) / 16u;
    const uint32_t maxTilesY = (info.maxHeight + 15u) / 16u;
    d.maxTiles = maxTilesX * maxTilesY;
    const uint64_t maxPixels = static_cast<uint64_t>(info.maxWidth) * info.maxHeight;
    const uint32_t maxRadixGroups = (info.maxTileSplatPairs + 255u) / 256u;
    const uint32_t maxHistElems = maxRadixGroups * 16u;
    const uint32_t maxScanBlocks = (maxHistElems + 255u) / 256u;

    Status st = Status::success();
    if (!(st = allocBuf(d.cameraBuf, sizeof(GpuCamera), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostMem)).ok()) return st;
    if (!(st = allocBuf(d.sunBuf, sizeof(GpuSunLight), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostMem)).ok()) return st;
    if (!(st = allocBuf(d.anchorsBuf, static_cast<VkDeviceSize>(d.maxAnchorCapacity) * sizeof(GpuAnchor), devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.lodsBuf, static_cast<VkDeviceSize>(kMaxLodLevels) * sizeof(GpuLodLevel), devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.instancesBuf, static_cast<VkDeviceSize>(info.maxInstances) * sizeof(GpuInstance), devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.instBoundsBuf, static_cast<VkDeviceSize>(info.maxInstances) * sizeof(GpuInstanceBound), devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.countersBuf, 64u, devUsage | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, devMem)).ok()) return st;
    if (!(st = allocBuf(d.decoderInBuf, static_cast<VkDeviceSize>(info.maxVisibleAnchors) * info.decoderConfig.inputDim() * sizeof(float), devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.decoderOutBuf, static_cast<VkDeviceSize>(info.maxVisibleAnchors) * d.decoder.outputDim() * sizeof(float), devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.visibleMetaBuf, static_cast<VkDeviceSize>(info.maxVisibleAnchors) * 32u, devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.gaussiansBuf, static_cast<VkDeviceSize>(d.maxGaussians) * sizeof(GpuGaussian), devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.projectedBuf, static_cast<VkDeviceSize>(d.maxGaussians) * sizeof(GpuProjected), devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.sortKeysA, static_cast<VkDeviceSize>(info.maxTileSplatPairs) * sizeof(uint32_t), devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.sortKeysB, static_cast<VkDeviceSize>(info.maxTileSplatPairs) * sizeof(uint32_t), devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.sortValsA, static_cast<VkDeviceSize>(info.maxTileSplatPairs) * sizeof(uint32_t), devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.sortValsB, static_cast<VkDeviceSize>(info.maxTileSplatPairs) * sizeof(uint32_t), devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.radixHistBuf, static_cast<VkDeviceSize>(maxHistElems) * sizeof(uint32_t), devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.radixBlockSumsBuf, static_cast<VkDeviceSize>(std::max(256u, maxScanBlocks)) * sizeof(uint32_t), devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.tileRangesBuf, static_cast<VkDeviceSize>(d.maxTiles) * 8u, devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.opaqueDepthBuf, maxPixels * sizeof(float), devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.stochDepthBuf, maxPixels * sizeof(uint32_t), devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.stochWinnerBuf, maxPixels * sizeof(uint32_t), devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.gbufAlbedoAlpha, maxPixels * 16u, devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.gbufNormalRough, maxPixels * 16u, devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.gbufDepthTrans, maxPixels * 16u, devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.shadowVisBuf, maxPixels * sizeof(float), devUsage, devMem)).ok()) return st;
    if (!(st = allocBuf(d.outHdrRgbBuf, maxPixels * 16u, devUsage, devMem)).ok()) return st;

    // 4. Create compute pipelines
    auto mk = [&](ComputeKernel& dst, std::string_view name, uint32_t bufs, uint32_t pcSz) -> Status {
        auto r = createKernel(ctx, info.shaderSource, info.pipelineCache, name, bufs, pcSz);
        if (!r.ok()) return r.status();
        dst = std::move(r.value());
        return Status::success();
    };

    if (!(st = mk(d.kResetCounters,      "cyngs_reset_counters",       8u, sizeof(CullPushConstants))).ok()) return st;
    if (!(st = mk(d.kCullLod,            "cyngs_cull_lod",             8u, sizeof(CullPushConstants))).ok()) return st;
    if (!(st = mk(d.kClampIndirect,      "cyngs_clamp_indirect",       8u, sizeof(CullPushConstants))).ok()) return st;
    if (!(st = mk(d.kUnpackProject,      "cyngs_unpack_project",      10u, sizeof(UnpackPushConstants))).ok()) return st;
    if (!(st = mk(d.kFinalizeSort,       "cyngs_finalize_sort",       10u, sizeof(UnpackPushConstants))).ok()) return st;
    if (!(st = mk(d.kRadixHist,          "cyngs_radix_histogram",      8u, sizeof(RadixPushConstants))).ok()) return st;
    if (!(st = mk(d.kRadixScanBlocks,    "cyngs_radix_scan_blocks",    8u, sizeof(RadixPushConstants))).ok()) return st;
    if (!(st = mk(d.kRadixScanSums,      "cyngs_radix_scan_sums",      8u, sizeof(RadixPushConstants))).ok()) return st;
    if (!(st = mk(d.kRadixAddOffsets,    "cyngs_radix_add_offsets",    8u, sizeof(RadixPushConstants))).ok()) return st;
    if (!(st = mk(d.kRadixScatter,       "cyngs_radix_scatter",        8u, sizeof(RadixPushConstants))).ok()) return st;
    if (!(st = mk(d.kClearTileRanges,    "cyngs_clear_tile_ranges",    8u, sizeof(RadixPushConstants))).ok()) return st;
    if (!(st = mk(d.kIdentifyTileRanges, "cyngs_identify_tile_ranges", 8u, sizeof(RadixPushConstants))).ok()) return st;
    if (!(st = mk(d.kTileRaster,         "cyngs_tile_raster",          7u, sizeof(TileRasterPushConstants))).ok()) return st;
    if (!(st = mk(d.kStochClear,         "cyngs_stoch_clear",          8u, sizeof(StochasticPushConstants))).ok()) return st;
    if (!(st = mk(d.kStochDepth,         "cyngs_stoch_depth",          8u, sizeof(StochasticPushConstants))).ok()) return st;
    if (!(st = mk(d.kStochWinner,        "cyngs_stoch_winner",         8u, sizeof(StochasticPushConstants))).ok()) return st;
    if (!(st = mk(d.kStochResolve,       "cyngs_stoch_resolve",        8u, sizeof(StochasticPushConstants))).ok()) return st;
    if (!(st = mk(d.kRelight,            "cyngs_relight_pbr",          7u, sizeof(RelightPushConstants))).ok()) return st;
    if (!(st = mk(d.kRayShadows,         "cyngs_ray_shadows",          9u, sizeof(RayTracePushConstants))).ok()) return st;
    if (!(st = mk(d.kRayPrimary,         "cyngs_ray_primary",          9u, sizeof(RayTracePushConstants))).ok()) return st;
    if (!(st = mk(d.kInlineDecodeBound,  "cyngs_inline_decode_bound", 10u, sizeof(InlineDecodePushConstants))).ok()) return st;
    if (d.bdaActive) {
        if (!(st = mk(d.kInlineDecodeBda, "cyngs_inline_decode_bda", 6u, sizeof(InlineDecodePushConstants))).ok()) return st;
    }

    return sess;
}

uint64_t VkNgsSession::assetUploadStagingBytes(const NgsAsset& asset) const noexcept {
    const uint64_t netBytes = cynnl::alignUp64(impl_->decoder.uploadStagingBytes(), 64ull);
    const uint64_t ancBytes = cynnl::alignUp64(static_cast<uint64_t>(asset.anchors.size()) * sizeof(GpuAnchor), 64ull);
    const uint64_t lodBytes = cynnl::alignUp64(static_cast<uint64_t>(asset.lodLevels.size()) * sizeof(GpuLodLevel), 64ull);
    return netBytes + ancBytes + lodBytes;
}

Status VkNgsSession::recordUploadAsset(VkCommandBuffer cmd,
                                       const NgsAsset& asset,
                                       const StagingRange& staging) {
    auto& d = *impl_;
    if (!asset.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkNgsSession::recordUploadAsset: invalid asset");
    }
    if (asset.anchors.size() > d.maxAnchorCapacity) {
        return Status::error(StatusCode::OutOfRange, "Asset anchor count exceeds session capacity");
    }
    const uint64_t need = assetUploadStagingBytes(asset);
    if (!staging.buffer.valid() || !staging.mapped || staging.buffer.size < need) {
        return Status::error(StatusCode::InvalidArgument, "StagingRange too small for recordUploadAsset");
    }

    const uint64_t netBytes = cynnl::alignUp64(d.decoder.uploadStagingBytes(), 64ull);
    StagingRange netStage{};
    netStage.buffer = {staging.buffer.buffer, staging.buffer.offset, netBytes, 0u};
    netStage.mapped = staging.mapped;
    if (auto s = d.decoder.recordUploadFromCpu(cmd, *asset.decoder, netStage); !s.ok()) return s;

    const auto gpuAnchors = packAnchors(asset);
    const auto gpuLods = packLods(asset);
    const uint64_t ancBytes = gpuAnchors.size() * sizeof(GpuAnchor);
    const uint64_t lodBytes = gpuLods.size() * sizeof(GpuLodLevel);

    auto* basePtr = static_cast<uint8_t*>(staging.mapped);
    const uint64_t ancOff = netBytes;
    const uint64_t lodOff = cynnl::alignUp64(ancOff + ancBytes, 64ull);
    std::memcpy(basePtr + ancOff, gpuAnchors.data(), ancBytes);
    std::memcpy(basePtr + lodOff, gpuLods.data(), lodBytes);

    VkBufferCopy cAnc{staging.buffer.offset + ancOff, 0u, ancBytes};
    d.ctx.table().vkCmdCopyBuffer(cmd, staging.buffer.buffer, d.anchorsBuf.handle(), 1u, &cAnc);
    VkBufferCopy cLod{staging.buffer.offset + lodOff, 0u, lodBytes};
    d.ctx.table().vkCmdCopyBuffer(cmd, staging.buffer.buffer, d.lodsBuf.handle(), 1u, &cLod);
    d.ctx.barrierTransferToCompute(cmd);

    d.uploadedAnchorCount = static_cast<uint32_t>(asset.anchors.size());
    d.uploadedLodCount = static_cast<uint32_t>(asset.lodLevels.size());
    d.assetBounds = asset.localBounds;
    (void)d.inlineDescBuf.update(d.decoder, true);
    if (d.bdaActive) {
        auto addrRes = cynnl::vk::inlineInferAddresses(d.decoder, true);
        if (addrRes.ok()) {
            (void)d.inlineAddrsBuf.uploadHost(&addrRes.value(), sizeof(InlineInferAddresses));
        }
    }
    return Status::success();
}

Status VkNgsSession::uploadAsset(VkQueue queue, VkCommandPool cmdPool, const NgsAsset& asset) {
    auto& d = *impl_;
    if (asset.anchors.size() > d.maxAnchorCapacity) {
        // Grow device anchor buffer cleanly
        auto nb = GpuBuffer::create(d.ctx, asset.anchors.size() * sizeof(GpuAnchor),
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!nb.ok()) return nb.status();
        d.anchorsBuf = std::move(nb.value());
        d.maxAnchorCapacity = static_cast<uint32_t>(asset.anchors.size());
    }
    const uint64_t need = assetUploadStagingBytes(asset);
    auto stgRes = GpuBuffer::create(d.ctx, need, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stgRes.ok()) return stgRes.status();
    GpuBuffer stg = std::move(stgRes.value());

    void* mapped = nullptr;
    if (d.ctx.table().vkMapMemory(d.ctx.device(), stg.memory(), 0u, need, 0u, &mapped) != VK_SUCCESS) {
        return Status::error(StatusCode::DeviceError, "Failed to map asset upload staging buffer");
    }
    StagingRange range{stg.slice(0u, need), mapped};
    Status recSt = Status::success();
    auto subSt = cynnl::vk::submitOneShot(d.ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        recSt = recordUploadAsset(cmd, asset, range);
    });
    d.ctx.table().vkUnmapMemory(d.ctx.device(), stg.memory());
    return !subSt.ok() ? subSt : recSt;
}

Status VkNgsSession::recordUploadInstances(VkCommandBuffer cmd,
                                           std::span<const NgsInstance> instances,
                                           const StagingRange& staging) {
    auto& d = *impl_;
    if (instances.empty()) return Status::success();
    if (instances.size() > d.info.maxInstances) {
        return Status::error(StatusCode::OutOfRange, "Instance count exceeds maxInstances");
    }
    const uint64_t bytes = instances.size() * sizeof(GpuInstance);
    if (!staging.buffer.valid() || !staging.mapped || staging.buffer.size < bytes) {
        return Status::error(StatusCode::InvalidArgument, "StagingRange too small for instances");
    }
    auto* dst = static_cast<GpuInstance*>(staging.mapped);
    for (size_t i = 0; i < instances.size(); ++i) {
        dst[i] = packGpuInstance(instances[i]);
    }
    VkBufferCopy cp{staging.buffer.offset, 0u, bytes};
    d.ctx.table().vkCmdCopyBuffer(cmd, staging.buffer.buffer, d.instancesBuf.handle(), 1u, &cp);
    d.ctx.barrierTransferToCompute(cmd);
    return Status::success();
}

Status VkNgsSession::uploadInstances(VkQueue queue, VkCommandPool cmdPool, std::span<const NgsInstance> instances) {
    if (instances.empty()) return Status::success();
    auto& d = *impl_;
    const uint64_t bytes = instances.size() * sizeof(GpuInstance);
    auto stgRes = GpuBuffer::create(d.ctx, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stgRes.ok()) return stgRes.status();
    GpuBuffer stg = std::move(stgRes.value());
    std::vector<GpuInstance> packed(instances.size());
    for (size_t i = 0; i < instances.size(); ++i) packed[i] = packGpuInstance(instances[i]);
    if (auto s = stg.uploadHost(packed.data(), bytes); !s.ok()) return s;
    return cynnl::vk::submitOneShot(d.ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        VkBufferCopy cp{0u, 0u, bytes};
        d.ctx.table().vkCmdCopyBuffer(cmd, stg.handle(), d.instancesBuf.handle(), 1u, &cp);
        d.ctx.barrierTransferToCompute(cmd);
    });
}

Status VkNgsSession::uploadOpaqueSceneDepth(VkQueue queue, VkCommandPool cmdPool, std::span<const float> depth) {
    if (depth.empty()) return Status::success();
    auto& d = *impl_;
    const uint64_t bytes = depth.size() * sizeof(float);
    if (bytes > d.opaqueDepthBuf.size()) {
        return Status::error(StatusCode::OutOfRange, "Opaque depth buffer exceeds session maxWidth*maxHeight");
    }
    auto stgRes = GpuBuffer::create(d.ctx, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stgRes.ok()) return stgRes.status();
    GpuBuffer stg = std::move(stgRes.value());
    if (auto s = stg.uploadHost(depth.data(), bytes); !s.ok()) return s;
    return cynnl::vk::submitOneShot(d.ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        VkBufferCopy cp{0u, 0u, bytes};
        d.ctx.table().vkCmdCopyBuffer(cmd, stg.handle(), d.opaqueDepthBuf.handle(), 1u, &cp);
        d.ctx.barrierTransferToCompute(cmd);
    });
}

void VkNgsSession::beginFrame(uint32_t frameSlot) noexcept {
    impl_->arena.beginFrame(frameSlot);
    impl_->decoder.beginFrame(frameSlot);
}

Status VkNgsSession::recordRender(VkCommandBuffer cmd, const VkNgsRenderParams& params) {
    auto& d = *impl_;
    if (params.camera.width == 0u || params.camera.height == 0u ||
        params.camera.width > d.info.maxWidth || params.camera.height > d.info.maxHeight) {
        return Status::error(StatusCode::InvalidArgument, "Camera dimensions exceed VkNgsSession maxWidth/maxHeight");
    }
    if (params.instanceCount == 0u || params.instanceCount > d.info.maxInstances) {
        return Status::error(StatusCode::InvalidArgument, "Invalid instanceCount in VkNgsRenderParams");
    }
    if (d.uploadedAnchorCount == 0u) {
        return Status::error(StatusCode::InvalidArgument, "No NgsAsset uploaded to VkNgsSession");
    }

    // Update per-frame host-visible camera & sun UBOs
    const GpuCamera gpuCam = packGpuCamera(params.camera, d.info.decoderConfig.mipFilterVarPx);
    const GpuSunLight gpuSun = packGpuSunLight(params.sun, params.enableShadows3DGRT);
    if (auto s = d.cameraBuf.uploadHost(&gpuCam, sizeof(gpuCam)); !s.ok()) return s;
    if (auto s = d.sunBuf.uploadHost(&gpuSun, sizeof(gpuSun)); !s.ok()) return s;
    d.ctx.barrierHostToCompute(cmd);

    d.lastPath = params.path;
    d.lastHadShadows = params.enableShadows3DGRT;

    if (d.profilerEnabled) {
        d.profiler.reset(cmd, 12u);
        d.profiler.writeTimestamp(cmd, 0u); // T0: frame start
    }

    // -----------------------------------------------------------------------
    // Stage 1: Frustum Culling + Continuous LOD Selection -> Indirect Inputs
    // -----------------------------------------------------------------------
    const Vec3 aCenter = d.assetBounds.center();
    CullPushConstants cullPc{};
    cullPc.instanceCount = params.instanceCount;
    cullPc.totalAnchors = d.uploadedAnchorCount;
    cullPc.lodCount = d.uploadedLodCount;
    cullPc.featureDim = d.info.decoderConfig.featureDim();
    cullPc.inputDim = d.info.decoderConfig.inputDim();
    cullPc.evalsPerAnchor = d.info.decoderConfig.evalsPerAnchor();
    cullPc.maxVisibleAnchors = d.info.maxVisibleAnchors;
    cullPc.aabbCenterX = aCenter.x;
    cullPc.aabbCenterY = aCenter.y;
    cullPc.aabbCenterZ = aCenter.z;
    cullPc.aabbRadius = d.assetBounds.radius();
    cullPc.childrenPerAnchor = d.info.decoderConfig.childrenPerAnchor;

    const std::array<BufferSlice, 8> cullBufs = {
        d.cameraBuf.slice(), d.instancesBuf.slice(), d.anchorsBuf.slice(), d.lodsBuf.slice(),
        d.decoderInBuf.slice(), d.visibleMetaBuf.slice(), d.countersBuf.slice(), d.instBoundsBuf.slice()
    };
    if (auto s = d.kResetCounters.bind(cmd, cullBufs, &cullPc, sizeof(cullPc), &d.arena); !s.ok()) return s;
    d.kResetCounters.dispatch(cmd, 1u);
    d.ctx.barrierComputeToCompute(cmd);

    if (auto s = d.kCullLod.bind(cmd, cullBufs, &cullPc, sizeof(cullPc), &d.arena); !s.ok()) return s;
    d.kCullLod.dispatch(cmd, (params.instanceCount + 63u) / 64u);
    d.ctx.barrierComputeToCompute(cmd);

    if (auto s = d.kClampIndirect.bind(cmd, cullBufs, &cullPc, sizeof(cullPc), &d.arena); !s.ok()) return s;
    d.kClampIndirect.dispatch(cmd, 1u);
    d.ctx.barrierComputeToIndirectAndCompute(cmd);

    if (d.profilerEnabled) d.profiler.writeTimestamp(cmd, 1u); // T1: Cull+LOD done

    // -----------------------------------------------------------------------
    // Stage 2: CyNNL 0.4.0 Indirect Decode (or Inline BDA/Bound Decode)
    // -----------------------------------------------------------------------
    if (params.useInlineDecode) {
        InlineDecodePushConstants ipc{};
        ipc.maxVisibleAnchors = d.info.maxVisibleAnchors;
        ipc.featureDim = d.info.decoderConfig.featureDim();
        ipc.evalsPerAnchor = d.info.decoderConfig.evalsPerAnchor();
        ipc.mlpOutputDim = d.decoder.outputDim();
        if (d.bdaActive && d.kInlineDecodeBda.valid()) {
            const std::array<BufferSlice, 6> bdaBufs = {
                d.inlineDescBuf.slice(), d.inlineAddrsBuf.slice(), d.countersBuf.slice(),
                d.anchorsBuf.slice(), d.visibleMetaBuf.slice(), d.decoderOutBuf.slice()
            };
            if (auto s = d.kInlineDecodeBda.bind(cmd, bdaBufs, &ipc, sizeof(ipc), &d.arena); !s.ok()) return s;
            d.kInlineDecodeBda.dispatch(cmd, (d.info.maxVisibleAnchors + 63u) / 64u);
        } else {
            const auto netB = cynnl::vk::inlineInferBindings(d.decoder, params.useEmaWeights);
            const std::array<BufferSlice, 10> bndBufs = {
                d.inlineDescBuf.slice(),
                netB[InlineBinding::EncodingSlices],
                netB[InlineBinding::GridLevels],
                netB[InlineBinding::EncodingParamsFp16],
                netB[InlineBinding::MlpLayers],
                netB[InlineBinding::MlpFp16],
                d.countersBuf.slice(),
                d.anchorsBuf.slice(),
                d.visibleMetaBuf.slice(),
                d.decoderOutBuf.slice()
            };
            if (auto s = d.kInlineDecodeBound.bind(cmd, bndBufs, &ipc, sizeof(ipc), &d.arena); !s.ok()) return s;
            d.kInlineDecodeBound.dispatch(cmd, (d.info.maxVisibleAnchors + 63u) / 64u);
        }
        d.ctx.barrierComputeToCompute(cmd);
    } else {
        // CyNNL 0.4.0 recordInferIndirect: decodes ONLY visible anchors!
        auto s = d.decoder.recordInferIndirect(
            cmd, d.decoderInBuf.slice(), d.decoderOutBuf.slice(),
            d.countersBuf.slice(0u, 4u), d.info.maxVisibleAnchors, params.useEmaWeights, 0u);
        if (!s.ok()) return s;
        d.ctx.barrierComputeToCompute(cmd);
    }

    if (d.profilerEnabled) d.profiler.writeTimestamp(cmd, 2u); // T2: CyNNL Decode done

    // -----------------------------------------------------------------------
    // Stage 3: Unpack Child Gaussians + EWA 2D Projection + Mip-Splatting
    // -----------------------------------------------------------------------
    const uint32_t tilesX = (params.camera.width + 15u) / 16u;
    const uint32_t tilesY = (params.camera.height + 15u) / 16u;
    const uint32_t totalTiles = tilesX * tilesY;

    UnpackPushConstants upc{};
    upc.maxVisibleAnchors = d.info.maxVisibleAnchors;
    upc.childrenPerEval = d.info.decoderConfig.childrenPerEval();
    upc.floatsPerChild = d.info.decoderConfig.floatsPerChild();
    upc.mlpOutputDim = d.decoder.outputDim();
    upc.shadingMode = static_cast<uint32_t>(d.info.decoderConfig.shading);
    upc.maxChildOffsetScale = d.info.decoderConfig.maxChildOffsetScale;
    upc.emitSortKeys = (params.path == RenderPath::SortedAlphaSplat) ? 1u : 0u;
    upc.maxTileSplatPairs = d.info.maxTileSplatPairs;
    upc.tilesX = tilesX;
    upc.tilesY = tilesY;

    const std::array<BufferSlice, 10> unpackBufs = {
        d.cameraBuf.slice(), d.instancesBuf.slice(), d.anchorsBuf.slice(), d.visibleMetaBuf.slice(),
        d.decoderOutBuf.slice(), d.countersBuf.slice(), d.gaussiansBuf.slice(), d.projectedBuf.slice(),
        d.sortKeysA.slice(), d.sortValsA.slice()
    };
    const uint32_t maxPossibleG = std::min(d.maxGaussians,
                                           params.instanceCount * d.uploadedAnchorCount * d.info.decoderConfig.childrenPerAnchor);
    if (auto s = d.kUnpackProject.bind(cmd, unpackBufs, &upc, sizeof(upc), &d.arena); !s.ok()) return s;
    d.kUnpackProject.dispatch(cmd, (std::max(1u, maxPossibleG) + 63u) / 64u);
    d.ctx.barrierComputeToCompute(cmd);

    if (auto s = d.kFinalizeSort.bind(cmd, unpackBufs, &upc, sizeof(upc), &d.arena); !s.ok()) return s;
    d.kFinalizeSort.dispatch(cmd, 1u);
    d.ctx.barrierComputeToIndirectAndCompute(cmd);

    if (d.profilerEnabled) d.profiler.writeTimestamp(cmd, 3u); // T3: Unpack+EWA done

    // -----------------------------------------------------------------------
    // Stage 4: Path A (Radix Sort + Tile Raster) / Path B (Zero-Sort Stochastic) / Path C (3DGRT)
    // -----------------------------------------------------------------------
    if (params.path == RenderPath::SortedAlphaSplat) {
        // 8 passes x 4 bits = full 32-bit key sort: (tileId << 16 | depth16)
        // Uses GPU indirect dispatch (countersBuf offsets 32 & 48) for exact zero-waste pair coverage!
        for (uint32_t pass = 0u; pass < 8u; ++pass) {
            const bool even = (pass & 1u) == 0u;
            const std::array<BufferSlice, 8> rBufs = {
                d.countersBuf.slice(),
                even ? d.sortKeysA.slice() : d.sortKeysB.slice(),
                even ? d.sortValsA.slice() : d.sortValsB.slice(),
                even ? d.sortKeysB.slice() : d.sortKeysA.slice(),
                even ? d.sortValsB.slice() : d.sortValsA.slice(),
                d.radixHistBuf.slice(),
                d.radixBlockSumsBuf.slice(),
                d.tileRangesBuf.slice()
            };
            RadixPushConstants rpc{};
            rpc.maxElements = d.info.maxTileSplatPairs;
            rpc.bitShift = pass * 4u;
            rpc.totalTiles = totalTiles;

            if (auto s = d.kRadixHist.bind(cmd, rBufs, &rpc, sizeof(rpc), &d.arena); !s.ok()) return s;
            d.ctx.table().vkCmdDispatchIndirect(cmd, d.countersBuf.handle(), 32u);
            d.ctx.barrierComputeToCompute(cmd);

            if (auto s = d.kRadixScanBlocks.bind(cmd, rBufs, &rpc, sizeof(rpc), &d.arena); !s.ok()) return s;
            d.ctx.table().vkCmdDispatchIndirect(cmd, d.countersBuf.handle(), 48u);
            d.ctx.barrierComputeToCompute(cmd);

            if (auto s = d.kRadixScanSums.bind(cmd, rBufs, &rpc, sizeof(rpc), &d.arena); !s.ok()) return s;
            d.kRadixScanSums.dispatch(cmd, 1u);
            d.ctx.barrierComputeToCompute(cmd);

            if (auto s = d.kRadixAddOffsets.bind(cmd, rBufs, &rpc, sizeof(rpc), &d.arena); !s.ok()) return s;
            d.ctx.table().vkCmdDispatchIndirect(cmd, d.countersBuf.handle(), 48u);
            d.ctx.barrierComputeToCompute(cmd);

            if (auto s = d.kRadixScatter.bind(cmd, rBufs, &rpc, sizeof(rpc), &d.arena); !s.ok()) return s;
            d.ctx.table().vkCmdDispatchIndirect(cmd, d.countersBuf.handle(), 32u);
            d.ctx.barrierComputeToCompute(cmd);
        }

        // After 8 passes (even), sorted keys/vals are back in sortKeysA / sortValsA!
        const std::array<BufferSlice, 8> rangeBufs = {
            d.countersBuf.slice(), d.sortKeysA.slice(), d.sortValsA.slice(),
            d.sortKeysB.slice(), d.sortValsB.slice(),
            d.radixHistBuf.slice(), d.radixBlockSumsBuf.slice(), d.tileRangesBuf.slice()
        };
        RadixPushConstants tpc{};
        tpc.maxElements = d.info.maxTileSplatPairs;
        tpc.totalTiles = totalTiles;
        if (auto s = d.kClearTileRanges.bind(cmd, rangeBufs, &tpc, sizeof(tpc), &d.arena); !s.ok()) return s;
        d.kClearTileRanges.dispatch(cmd, (totalTiles + 63u) / 64u);
        d.ctx.barrierComputeToCompute(cmd);

        if (auto s = d.kIdentifyTileRanges.bind(cmd, rangeBufs, &tpc, sizeof(tpc), &d.arena); !s.ok()) return s;
        d.ctx.table().vkCmdDispatchIndirect(cmd, d.countersBuf.handle(), 32u);
        d.ctx.barrierComputeToCompute(cmd);

        if (d.profilerEnabled) d.profiler.writeTimestamp(cmd, 4u); // T4: RadixSort done

        // 16x16 Groupshared Tile Rasterizer + Early-Z
        TileRasterPushConstants trpc{};
        trpc.width = params.camera.width;
        trpc.height = params.camera.height;
        trpc.tilesX = tilesX;
        trpc.hasOpaqueSceneDepth = params.hasOpaqueSceneDepth ? 1u : 0u;
        const std::array<BufferSlice, 7> trBufs = {
            d.tileRangesBuf.slice(), d.sortValsA.slice(), d.projectedBuf.slice(), d.opaqueDepthBuf.slice(),
            d.gbufAlbedoAlpha.slice(), d.gbufNormalRough.slice(), d.gbufDepthTrans.slice()
        };
        if (auto s = d.kTileRaster.bind(cmd, trBufs, &trpc, sizeof(trpc), &d.arena); !s.ok()) return s;
        d.kTileRaster.dispatch(cmd, tilesX, tilesY, 1u);
        d.ctx.barrierComputeToCompute(cmd);

        if (d.profilerEnabled) d.profiler.writeTimestamp(cmd, 5u); // T5: Rasterize done
    } else if (params.path == RenderPath::StochasticSplat) {
        if (d.profilerEnabled) d.profiler.writeTimestamp(cmd, 4u); // T4: Zero sort! (0 ms)

        StochasticPushConstants spc{};
        spc.width = params.camera.width;
        spc.height = params.camera.height;
        spc.frameIndex = params.frameIndex;
        spc.maxProjected = d.maxGaussians;
        spc.hasOpaqueSceneDepth = params.hasOpaqueSceneDepth ? 1u : 0u;

        const std::array<BufferSlice, 8> sBufs = {
            d.countersBuf.slice(), d.projectedBuf.slice(), d.opaqueDepthBuf.slice(),
            d.stochDepthBuf.slice(), d.stochWinnerBuf.slice(),
            d.gbufAlbedoAlpha.slice(), d.gbufNormalRough.slice(), d.gbufDepthTrans.slice()
        };
        if (auto s = d.kStochClear.bind(cmd, sBufs, &spc, sizeof(spc), &d.arena); !s.ok()) return s;
        d.kStochClear.dispatch(cmd, tilesX, tilesY, 1u);
        d.ctx.barrierComputeToCompute(cmd);

        if (auto s = d.kStochDepth.bind(cmd, sBufs, &spc, sizeof(spc), &d.arena); !s.ok()) return s;
        d.ctx.table().vkCmdDispatchIndirect(cmd, d.countersBuf.handle(), 16u);
        d.ctx.barrierComputeToCompute(cmd);

        if (auto s = d.kStochWinner.bind(cmd, sBufs, &spc, sizeof(spc), &d.arena); !s.ok()) return s;
        d.ctx.table().vkCmdDispatchIndirect(cmd, d.countersBuf.handle(), 16u);
        d.ctx.barrierComputeToCompute(cmd);

        if (auto s = d.kStochResolve.bind(cmd, sBufs, &spc, sizeof(spc), &d.arena); !s.ok()) return s;
        d.kStochResolve.dispatch(cmd, tilesX, tilesY, 1u);
        d.ctx.barrierComputeToCompute(cmd);

        if (d.profilerEnabled) d.profiler.writeTimestamp(cmd, 5u); // T5: Stochastic Raster done
    } else {
        if (d.profilerEnabled) d.profiler.writeTimestamp(cmd, 4u); // T4: Zero sort

        RayTracePushConstants rtpc{};
        rtpc.width = params.camera.width;
        rtpc.height = params.camera.height;
        rtpc.maxGaussians = d.maxGaussians;
        rtpc.maxInstances = d.info.maxInstances;
        const std::array<BufferSlice, 9> rtBufs = {
            d.cameraBuf.slice(), d.sunBuf.slice(), d.countersBuf.slice(),
            d.instBoundsBuf.slice(), d.gaussiansBuf.slice(),
            d.gbufAlbedoAlpha.slice(), d.gbufNormalRough.slice(), d.gbufDepthTrans.slice(),
            d.shadowVisBuf.slice()
        };
        if (auto s = d.kRayPrimary.bind(cmd, rtBufs, &rtpc, sizeof(rtpc), &d.arena); !s.ok()) return s;
        d.kRayPrimary.dispatch(cmd, (params.camera.width + 7u) / 8u, (params.camera.height + 7u) / 8u, 1u);
        d.ctx.barrierComputeToCompute(cmd);

        if (d.profilerEnabled) d.profiler.writeTimestamp(cmd, 5u); // T5: 3DGRT Primary done
    }

    // -----------------------------------------------------------------------
    // Stage 5: Optional Path C 3DGRT Shadow Rays
    // -----------------------------------------------------------------------
    if (params.enableShadows3DGRT) {
        RayTracePushConstants rtpc{};
        rtpc.width = params.camera.width;
        rtpc.height = params.camera.height;
        rtpc.maxGaussians = d.maxGaussians;
        rtpc.maxInstances = d.info.maxInstances;
        const std::array<BufferSlice, 9> rtBufs = {
            d.cameraBuf.slice(), d.sunBuf.slice(), d.countersBuf.slice(),
            d.instBoundsBuf.slice(), d.gaussiansBuf.slice(),
            d.gbufAlbedoAlpha.slice(), d.gbufNormalRough.slice(), d.gbufDepthTrans.slice(),
            d.shadowVisBuf.slice()
        };
        if (auto s = d.kRayShadows.bind(cmd, rtBufs, &rtpc, sizeof(rtpc), &d.arena); !s.ok()) return s;
        d.kRayShadows.dispatch(cmd, tilesX, tilesY, 1u);
        d.ctx.barrierComputeToCompute(cmd);
    }
    if (d.profilerEnabled) d.profiler.writeTimestamp(cmd, 6u); // T6: Shadows done

    // -----------------------------------------------------------------------
    // Stage 6: Dynamic PBR Relighting
    // -----------------------------------------------------------------------
    RelightPushConstants rlpc{};
    rlpc.width = params.camera.width;
    rlpc.height = params.camera.height;
    rlpc.useShadowBuffer = params.enableShadows3DGRT ? 1u : 0u;
    const std::array<BufferSlice, 7> rlBufs = {
        d.cameraBuf.slice(), d.sunBuf.slice(),
        d.gbufAlbedoAlpha.slice(), d.gbufNormalRough.slice(), d.gbufDepthTrans.slice(),
        d.shadowVisBuf.slice(), d.outHdrRgbBuf.slice()
    };
    if (auto s = d.kRelight.bind(cmd, rlBufs, &rlpc, sizeof(rlpc), &d.arena); !s.ok()) return s;
    d.kRelight.dispatch(cmd, tilesX, tilesY, 1u);
    d.ctx.barrierComputeToCompute(cmd);

    if (d.profilerEnabled) d.profiler.writeTimestamp(cmd, 7u); // T7: Relight done
    return Status::success();
}

Result<uint32_t> VkNgsSession::readVisibleAnchorCount(VkQueue queue, VkCommandPool cmdPool) const {
    const auto& d = *impl_;
    auto stgRes = GpuBuffer::create(d.ctx, 32u, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stgRes.ok()) return stgRes.status();
    GpuBuffer stg = std::move(stgRes.value());
    auto st = cynnl::vk::submitOneShot(d.ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        d.ctx.barrierComputeToTransfer(cmd);
        VkBufferCopy cp{0u, 0u, 32u};
        d.ctx.table().vkCmdCopyBuffer(cmd, d.countersBuf.handle(), stg.handle(), 1u, &cp);
        d.ctx.barrierToHost(cmd);
    });
    if (!st.ok()) return st;
    uint32_t cnt[8]{};
    if (auto ds = stg.downloadHost(cnt, sizeof(cnt)); !ds.ok()) return ds;
    return cnt[0];
}

Result<std::vector<NgsGaussian>> VkNgsSession::downloadDecodedGaussians(VkQueue queue, VkCommandPool cmdPool) const {
    const auto& d = *impl_;
    auto cntRes = readVisibleAnchorCount(queue, cmdPool);
    if (!cntRes.ok()) return cntRes.status();
    const uint32_t visEvals = std::min(cntRes.value(), d.info.maxVisibleAnchors);
    const uint32_t gCount = visEvals * d.info.decoderConfig.childrenPerEval();
    std::vector<NgsGaussian> out(gCount);
    if (gCount == 0u) return out;

    const uint64_t bytes = static_cast<uint64_t>(gCount) * sizeof(GpuGaussian);
    auto stgRes = GpuBuffer::create(d.ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stgRes.ok()) return stgRes.status();
    GpuBuffer stg = std::move(stgRes.value());
    auto st = cynnl::vk::submitOneShot(d.ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        d.ctx.barrierComputeToTransfer(cmd);
        VkBufferCopy cp{0u, 0u, bytes};
        d.ctx.table().vkCmdCopyBuffer(cmd, d.gaussiansBuf.handle(), stg.handle(), 1u, &cp);
        d.ctx.barrierToHost(cmd);
    });
    if (!st.ok()) return st;

    std::vector<GpuGaussian> raw(gCount);
    if (auto ds = stg.downloadHost(raw.data(), bytes); !ds.ok()) return ds;
    for (uint32_t i = 0; i < gCount; ++i) {
        const auto& r = raw[i];
        auto& g = out[i];
        g.position = {r.posOpacity[0], r.posOpacity[1], r.posOpacity[2]};
        g.opacity = r.posOpacity[3];
        g.scale = {r.scaleRough[0], r.scaleRough[1], r.scaleRough[2]};
        g.roughness = r.scaleRough[3];
        g.rotation = {r.rotQuat[0], r.rotQuat[1], r.rotQuat[2], r.rotQuat[3]};
        g.albedo = {r.albedoTrans[0], r.albedoTrans[1], r.albedoTrans[2]};
        g.translucency = r.albedoTrans[3];
        g.normal = {r.normalInst[0], r.normalInst[1], r.normalInst[2]};
    }
    return out;
}

Result<PbrFrameBuffer> VkNgsSession::downloadGbuffer(VkQueue queue, VkCommandPool cmdPool, uint32_t w, uint32_t h) const {
    const auto& d = *impl_;
    const size_t pixCount = static_cast<size_t>(w) * h;
    const uint64_t bytes = pixCount * 16ull;
    auto stgRes = GpuBuffer::create(d.ctx, bytes * 3ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stgRes.ok()) return stgRes.status();
    GpuBuffer stg = std::move(stgRes.value());

    auto st = cynnl::vk::submitOneShot(d.ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        d.ctx.barrierComputeToTransfer(cmd);
        VkBufferCopy c0{0u, 0u, bytes};
        VkBufferCopy c1{0u, bytes, bytes};
        VkBufferCopy c2{0u, bytes * 2ull, bytes};
        d.ctx.table().vkCmdCopyBuffer(cmd, d.gbufAlbedoAlpha.handle(), stg.handle(), 1u, &c0);
        d.ctx.table().vkCmdCopyBuffer(cmd, d.gbufNormalRough.handle(), stg.handle(), 1u, &c1);
        d.ctx.table().vkCmdCopyBuffer(cmd, d.gbufDepthTrans.handle(), stg.handle(), 1u, &c2);
        d.ctx.barrierToHost(cmd);
    });
    if (!st.ok()) return st;

    std::vector<float> buf(pixCount * 12u);
    if (auto ds = stg.downloadHost(buf.data(), bytes * 3ull); !ds.ok()) return ds;

    PbrFrameBuffer fb;
    fb.resize(w, h);
    const float* pAlb = buf.data();
    const float* pNrm = buf.data() + pixCount * 4u;
    const float* pDep = buf.data() + pixCount * 8u;
    for (size_t i = 0; i < pixCount; ++i) {
        fb.albedo[i] = {pAlb[i * 4u + 0u], pAlb[i * 4u + 1u], pAlb[i * 4u + 2u]};
        fb.alpha[i] = pAlb[i * 4u + 3u];
        fb.normal[i] = {pNrm[i * 4u + 0u], pNrm[i * 4u + 1u], pNrm[i * 4u + 2u]};
        fb.roughness[i] = pNrm[i * 4u + 3u];
        fb.depth[i] = pDep[i * 4u + 0u];
        fb.translucency[i] = pDep[i * 4u + 1u];
    }
    return fb;
}

Result<std::vector<Vec3>> VkNgsSession::downloadLitImage(VkQueue queue, VkCommandPool cmdPool, uint32_t w, uint32_t h) const {
    const auto& d = *impl_;
    const size_t pixCount = static_cast<size_t>(w) * h;
    const uint64_t bytes = pixCount * 16ull;
    auto stgRes = GpuBuffer::create(d.ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stgRes.ok()) return stgRes.status();
    GpuBuffer stg = std::move(stgRes.value());

    auto st = cynnl::vk::submitOneShot(d.ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        d.ctx.barrierComputeToTransfer(cmd);
        VkBufferCopy c{0u, 0u, bytes};
        d.ctx.table().vkCmdCopyBuffer(cmd, d.outHdrRgbBuf.handle(), stg.handle(), 1u, &c);
        d.ctx.barrierToHost(cmd);
    });
    if (!st.ok()) return st;

    std::vector<float> raw(pixCount * 4u);
    if (auto ds = stg.downloadHost(raw.data(), bytes); !ds.ok()) return ds;
    std::vector<Vec3> out(pixCount);
    for (size_t i = 0; i < pixCount; ++i) {
        out[i] = {raw[i * 4u + 0u], raw[i * 4u + 1u], raw[i * 4u + 2u]};
    }
    return out;
}

Result<std::vector<float>> VkNgsSession::downloadShadowVisibility(VkQueue queue, VkCommandPool cmdPool, uint32_t w, uint32_t h) const {
    const auto& d = *impl_;
    const size_t pixCount = static_cast<size_t>(w) * h;
    const uint64_t bytes = pixCount * sizeof(float);
    auto stgRes = GpuBuffer::create(d.ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stgRes.ok()) return stgRes.status();
    GpuBuffer stg = std::move(stgRes.value());

    auto st = cynnl::vk::submitOneShot(d.ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        d.ctx.barrierComputeToTransfer(cmd);
        VkBufferCopy c{0u, 0u, bytes};
        d.ctx.table().vkCmdCopyBuffer(cmd, d.shadowVisBuf.handle(), stg.handle(), 1u, &c);
        d.ctx.barrierToHost(cmd);
    });
    if (!st.ok()) return st;

    std::vector<float> out(pixCount);
    if (auto ds = stg.downloadHost(out.data(), bytes); !ds.ok()) return ds;
    return out;
}

Result<VkNgsFrameTimingsMs> VkNgsSession::readLastTimings() const {
    const auto& d = *impl_;
    if (!d.profilerEnabled) {
        return Status::error(StatusCode::Unsupported, "Timestamp profiler is disabled");
    }
    auto tsRes = d.profiler.readResults(8u);
    if (!tsRes.ok()) return tsRes.status();
    const auto& t = tsRes.value();
    VkNgsFrameTimingsMs m{};
    m.cullAndLodMs    = d.profiler.ticksToMs(t[0], t[1]);
    m.cynnlDecodeMs   = d.profiler.ticksToMs(t[1], t[2]);
    m.unpackProjectMs = d.profiler.ticksToMs(t[2], t[3]);
    m.radixSortMs     = d.profiler.ticksToMs(t[3], t[4]);
    m.rasterizeMs     = d.profiler.ticksToMs(t[4], t[5]);
    m.rayShadowMs     = d.profiler.ticksToMs(t[5], t[6]);
    m.relightMs       = d.profiler.ticksToMs(t[6], t[7]);
    m.totalMs         = d.profiler.ticksToMs(t[0], t[7]);
    return m;
}

BufferSlice VkNgsSession::decodedGaussiansBuffer() const noexcept { return impl_->gaussiansBuf.slice(); }
BufferSlice VkNgsSession::indirectCountBuffer() const noexcept { return impl_->countersBuf.slice(0u, 4u); }
BufferSlice VkNgsSession::gbufAlbedoAlphaBuffer() const noexcept { return impl_->gbufAlbedoAlpha.slice(); }
BufferSlice VkNgsSession::gbufNormalRoughBuffer() const noexcept { return impl_->gbufNormalRough.slice(); }
BufferSlice VkNgsSession::gbufDepthTransBuffer() const noexcept { return impl_->gbufDepthTrans.slice(); }
BufferSlice VkNgsSession::shadowVisibilityBuffer() const noexcept { return impl_->shadowVisBuf.slice(); }
BufferSlice VkNgsSession::outputHdrRgbBuffer() const noexcept { return impl_->outHdrRgbBuf.slice(); }
const VkNetwork& VkNgsSession::decoderNetwork() const noexcept { return impl_->decoder; }
bool VkNgsSession::usesBufferDeviceAddress() const noexcept { return impl_->bdaActive; }

} // namespace cyngs::vk
