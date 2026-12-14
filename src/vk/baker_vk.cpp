// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#include "cyngs/vk/baker_vk.hpp"
#include "cyngs/core/serializer.hpp"
#include "cyngs/vk/session.hpp"
#include "cyngs/vk/shader_source.hpp"
#include "cynnl/core/thread_pool.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/network.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>

namespace cyngs::vk {

namespace {

using cynnl::vk::BufferSlice;
using cynnl::vk::ComputeKernel;
using cynnl::vk::ComputeKernelDesc;
using cynnl::vk::DescriptorArena;
using cynnl::vk::DescriptorArenaDesc;
using cynnl::vk::GpuBuffer;
using cynnl::vk::VkContext;
using cynnl::vk::VkNetwork;
using cynnl::vk::VkNetworkCreateInfo;

struct BakePushConstants {
    uint32_t anchorOffset;
    uint32_t anchorCount;
    uint32_t evalsPerAnchor;
    uint32_t childrenPerEval;
    uint32_t floatsPerChild;
    uint32_t featureDim;
    uint32_t inputDim;
    uint32_t mlpOutputDim;
    uint32_t shadingMode;
    uint32_t width;
    uint32_t height;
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
    uint32_t adamStep;
    uint32_t numMlpLayers;
    uint32_t hiddenWidth;
    float boundMinX;
    float boundMinY;
    float boundMinZ;
    float boundMaxX;
    float boundMaxY;
    float boundMaxZ;
};

struct BakeAdamPushConstants {
    uint32_t anchorOffset;
    uint32_t anchorCount;
    uint32_t evalsPerAnchor;
    uint32_t featureDim;
    uint32_t inputDim;
    uint32_t mlpOutputDim;
    float gradViewScale;
    float lrPos;
    float lrScale;
    float lrFeat;
    uint32_t adamStep;
    float boundMinX;
    float boundMinY;
    float boundMinZ;
    float boundMaxX;
    float boundMaxY;
    float boundMaxZ;
    uint32_t sortTotalG;
    uint32_t sortPaddedN;
    uint32_t sortStage;
    uint32_t sortPass;
};

constexpr uint32_t kBakeProjectedBytes = 96u; // 5*float4 + int4
constexpr uint32_t kProjGradFloats = 14u;

uint32_t nextPow2(uint32_t v) noexcept {
    uint32_t p = 1u;
    while (p < v) p <<= 1u;
    return p;
}

Result<ComputeKernel> makeBakeKernel(const VkContext& ctx, std::string_view progName,
                                     uint32_t bufs, uint32_t pcSz) {
    const auto* info = findSpirvProgram(progName);
    if (!info) return Status::error(StatusCode::InvalidArgument, "Unknown bake kernel: " + std::string(progName));
    auto spv = ctx.shaderSource() ? ctx.shaderSource()->spirv(progName) : std::span<const uint32_t>{};
    if (spv.empty()) spv = embeddedSpirv(progName);
    if (spv.empty()) return Status::error(StatusCode::InvalidFormat, "Missing SPIR-V for " + std::string(progName));

    ComputeKernelDesc desc{};
    desc.spirv = spv;
    desc.entryPoint = info->entryPoint;
    desc.storageBufferCount = bufs;
    desc.pushConstantBytes = pcSz;
    return ComputeKernel::create(ctx, desc);
}

} // namespace

Result<NgsAsset> bakeMeshGpu(const VkContext& ctx,
                             VkQueue queue,
                             VkCommandPool cmdPool,
                             const PbrMesh& mesh,
                             const NgsBakeConfig& cfg,
                             NgsBakeReport* outReport) {
    const auto tStart = std::chrono::steady_clock::now();

    auto assetRes = initializeAssetFromMesh(mesh, cfg);
    if (!assetRes.ok()) return assetRes.status();
    NgsAsset asset = std::move(assetRes.value());

    const auto& dcfg = asset.decoderConfig;
    const uint32_t numLods = static_cast<uint32_t>(asset.lodLevels.size());
    const uint32_t totalAnchors = asset.totalAnchorCount();
    const uint32_t evals = dcfg.evalsPerAnchor();
    const uint32_t cpe = dcfg.childrenPerEval();
    const uint32_t fpc = dcfg.floatsPerChild();
    const uint32_t fdim = dcfg.featureDim();
    const uint32_t inDim = dcfg.inputDim();
    const uint32_t maxSamplesPerView = asset.lodLevels[0].anchorCount * evals;
    const uint32_t maxGaussiansPerView = maxSamplesPerView * cpe;
    const uint32_t maxSortN = nextPow2(std::max(64u, maxGaussiansPerView));

    // 1. Capture multi-view PBR ground truth on CPU (parallel)
    const auto cameras = buildOrbitalCameras(mesh.bounds, cfg.viewCount,
                                             cfg.viewResolution, cfg.viewResolution, 2.6f, 45.0f);
    const uint32_t viewCount = static_cast<uint32_t>(cameras.size());
    std::vector<PbrFrameBuffer> targets(viewCount);
    cynnl::parallelFor(viewCount, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t i = b; i < e; ++i) {
            rasterizeMeshPbr(mesh, cameras[i], targets[i], 2u);
        }
    }, 1u);

    // 2. Create trainable CyNNL 0.4.0 VkNetwork and upload warm-started weights
    VkNetworkCreateInfo netInfo{};
    netInfo.config = buildDecoderNetworkConfig(dcfg);
    netInfo.maxBatchSize = std::max(256u, maxSamplesPerView);
    netInfo.maxInferBatchSize = netInfo.maxBatchSize;
    netInfo.maxTrainBatchSize = netInfo.maxBatchSize;
    netInfo.enableTraining = true;
    netInfo.inferBackend = cynnl::ExecutionBackend::Auto;
    netInfo.trainBackend = cynnl::ExecutionBackend::Auto;

    auto netRes = VkNetwork::create(ctx, netInfo);
    if (!netRes.ok()) return netRes.status();
    VkNetwork vkNet = std::move(netRes.value());
    if (auto s = vkNet.uploadFromCpu(queue, cmdPool, *asset.decoder); !s.ok()) return s;

    const uint32_t outDim = vkNet.outputDim();

    // 3. Create bake compute kernels & descriptor arena
    DescriptorArenaDesc ad{};
    ad.frameSlots = 3u;
    ad.setsPerPool = 512u;
    ad.maxBuffersPerSet = 16u;
    auto arenaRes = DescriptorArena::create(ctx, ad);
    if (!arenaRes.ok()) return arenaRes.status();
    DescriptorArena arena = std::move(arenaRes.value());

    ComputeKernel kPack, kUnpack, kRaster, kEwaBwd, kInitSort, kBitonic, kAdam;
    auto mk = [&](ComputeKernel& dst, std::string_view name, uint32_t bufs, uint32_t pcSz) -> Status {
        auto r = makeBakeKernel(ctx, name, bufs, pcSz);
        if (!r.ok()) return r.status();
        dst = std::move(r.value());
        return Status::success();
    };
    Status st = Status::success();
    if (!(st = mk(kPack,     "cyngs_bake_pack_inputs",    15u, sizeof(BakePushConstants))).ok()) return st;
    if (!(st = mk(kUnpack,   "cyngs_bake_unpack_project", 15u, sizeof(BakePushConstants))).ok()) return st;
    if (!(st = mk(kRaster,   "cyngs_bake_raster_fwd_bwd", 15u, sizeof(BakePushConstants))).ok()) return st;
    if (!(st = mk(kEwaBwd,   "cyngs_bake_ewa_bwd",        15u, sizeof(BakePushConstants))).ok()) return st;
    if (!(st = mk(kInitSort, "cyngs_bake_init_sort",      12u, sizeof(BakeAdamPushConstants))).ok()) return st;
    if (!(st = mk(kBitonic,  "cyngs_bake_bitonic_step",   12u, sizeof(BakeAdamPushConstants))).ok()) return st;
    if (!(st = mk(kAdam,     "cyngs_bake_anchor_adam",    12u, sizeof(BakeAdamPushConstants))).ok()) return st;

    // 4. Allocate GPU buffers for training
    const auto devUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    const auto devMem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const auto hostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto alloc = [&](GpuBuffer& dst, VkDeviceSize sz, VkBufferUsageFlags u, VkMemoryPropertyFlags m) -> Status {
        auto r = GpuBuffer::create(ctx, std::max<VkDeviceSize>(64u, sz), u, m);
        if (!r.ok()) return r.status();
        dst = std::move(r.value());
        return Status::success();
    };

    const uint64_t pixPerView = static_cast<uint64_t>(cfg.viewResolution) * cfg.viewResolution;
    GpuBuffer camBuf, anchorsBuf, trainInBuf, trainOutBuf, dLdOutBuf;
    GpuBuffer gaussiansBuf, bakeProjBuf, projGradBuf, lossBuf;
    GpuBuffer ancPosGradBuf, ancScaleGradBuf, adamMBuf, adamVBuf;
    GpuBuffer sortIdxBuf, sortDepthBuf;
    GpuBuffer tgtAlbBuf, tgtNrmBuf, tgtDepBuf;

    if (!(st = alloc(camBuf,          sizeof(GpuCamera),                                      devUsage, devMem)).ok()) return st;
    if (!(st = alloc(anchorsBuf,      totalAnchors * sizeof(GpuAnchor),                       devUsage, devMem)).ok()) return st;
    if (!(st = alloc(trainInBuf,      maxSamplesPerView * inDim * sizeof(float),              devUsage, devMem)).ok()) return st;
    if (!(st = alloc(trainOutBuf,     maxSamplesPerView * outDim * sizeof(float),             devUsage, devMem)).ok()) return st;
    if (!(st = alloc(dLdOutBuf,       maxSamplesPerView * outDim * sizeof(float),             devUsage, devMem)).ok()) return st;
    if (!(st = alloc(gaussiansBuf,    maxGaussiansPerView * sizeof(GpuGaussian),              devUsage, devMem)).ok()) return st;
    if (!(st = alloc(bakeProjBuf,     maxGaussiansPerView * kBakeProjectedBytes,              devUsage, devMem)).ok()) return st;
    if (!(st = alloc(projGradBuf,     maxGaussiansPerView * kProjGradFloats * sizeof(uint32_t), devUsage, devMem)).ok()) return st;
    if (!(st = alloc(lossBuf,         64u,                                                    devUsage, hostMem)).ok()) return st;
    if (!(st = alloc(ancPosGradBuf,   totalAnchors * 3u * sizeof(uint32_t),                   devUsage, devMem)).ok()) return st;
    if (!(st = alloc(ancScaleGradBuf, totalAnchors * 3u * sizeof(uint32_t),                   devUsage, devMem)).ok()) return st;
    if (!(st = alloc(adamMBuf,        totalAnchors * 22u * sizeof(float),                     devUsage, devMem)).ok()) return st;
    if (!(st = alloc(adamVBuf,        totalAnchors * 22u * sizeof(float),                     devUsage, devMem)).ok()) return st;
    if (!(st = alloc(sortIdxBuf,      maxSortN * sizeof(uint32_t),                            devUsage, devMem)).ok()) return st;
    if (!(st = alloc(sortDepthBuf,    maxSortN * sizeof(float),                               devUsage, devMem)).ok()) return st;

    // Upload all views' PBR target buffers once into device memory!
    const uint64_t viewSliceBytes = pixPerView * 16ull;
    if (!(st = alloc(tgtAlbBuf, viewCount * viewSliceBytes, devUsage, devMem)).ok()) return st;
    if (!(st = alloc(tgtNrmBuf, viewCount * viewSliceBytes, devUsage, devMem)).ok()) return st;
    if (!(st = alloc(tgtDepBuf, viewCount * viewSliceBytes, devUsage, devMem)).ok()) return st;

    // Upload initial anchors + zeroed Adam states + all multi-view targets + all view cameras
    std::vector<GpuAnchor> gpuAnchors(totalAnchors);
    for (uint32_t i = 0; i < totalAnchors; ++i) {
        const auto& a = asset.anchors[i];
        gpuAnchors[i].posRadius[0] = a.position.x; gpuAnchors[i].posRadius[1] = a.position.y;
        gpuAnchors[i].posRadius[2] = a.position.z; gpuAnchors[i].posRadius[3] = a.lodRadius;
        gpuAnchors[i].baseScaleLod[0] = a.baseScale.x; gpuAnchors[i].baseScaleLod[1] = a.baseScale.y;
        gpuAnchors[i].baseScaleLod[2] = a.baseScale.z; gpuAnchors[i].baseScaleLod[3] = static_cast<float>(a.lodLevel);
        for (uint32_t f = 0; f < kAnchorFeatureDimInt8; ++f) gpuAnchors[i].features[f] = a.features[f];
    }

    std::vector<GpuCamera> gpuCams(viewCount);
    for (uint32_t v = 0; v < viewCount; ++v) gpuCams[v] = packGpuCamera(cameras[v], dcfg.mipFilterVarPx);

    GpuBuffer allCamsBuf;
    if (!(st = alloc(allCamsBuf, viewCount * sizeof(GpuCamera), devUsage, hostMem)).ok()) return st;
    if (!(st = allCamsBuf.uploadHost(gpuCams.data(), viewCount * sizeof(GpuCamera))).ok()) return st;

    // Pack target views
    std::vector<float> packAlb(viewCount * pixPerView * 4u);
    std::vector<float> packNrm(viewCount * pixPerView * 4u);
    std::vector<float> packDep(viewCount * pixPerView * 4u);
    for (uint32_t v = 0; v < viewCount; ++v) {
        const auto& fb = targets[v];
        for (size_t i = 0; i < pixPerView; ++i) {
            const size_t base = (v * pixPerView + i) * 4u;
            packAlb[base + 0u] = fb.albedo[i].x; packAlb[base + 1u] = fb.albedo[i].y;
            packAlb[base + 2u] = fb.albedo[i].z; packAlb[base + 3u] = fb.alpha[i];
            packNrm[base + 0u] = fb.normal[i].x; packNrm[base + 1u] = fb.normal[i].y;
            packNrm[base + 2u] = fb.normal[i].z; packNrm[base + 3u] = fb.roughness[i];
            packDep[base + 0u] = fb.depth[i];    packDep[base + 1u] = fb.translucency[i];
            packDep[base + 2u] = 0.0f;           packDep[base + 3u] = 0.0f;
        }
    }

    {
        const uint64_t ancBytes = gpuAnchors.size() * sizeof(GpuAnchor);
        const uint64_t tgtTotalBytes = viewCount * viewSliceBytes;
        const uint64_t stgSize = std::max(ancBytes, tgtTotalBytes);
        auto stgRes = GpuBuffer::create(ctx, stgSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostMem);
        if (!stgRes.ok()) return stgRes.status();
        GpuBuffer stg = std::move(stgRes.value());

        auto uploadDev = [&](const void* src, uint64_t sz, GpuBuffer& dst) -> Status {
            if (auto s = stg.uploadHost(src, sz); !s.ok()) return s;
            return cynnl::vk::submitOneShot(ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
                VkBufferCopy cp{0u, 0u, sz};
                ctx.table().vkCmdCopyBuffer(cmd, stg.handle(), dst.handle(), 1u, &cp);
                ctx.barrierTransferToCompute(cmd);
            });
        };
        if (!(st = uploadDev(gpuAnchors.data(), ancBytes, anchorsBuf)).ok()) return st;
        if (!(st = uploadDev(packAlb.data(), tgtTotalBytes, tgtAlbBuf)).ok()) return st;
        if (!(st = uploadDev(packNrm.data(), tgtTotalBytes, tgtNrmBuf)).ok()) return st;
        if (!(st = uploadDev(packDep.data(), tgtTotalBytes, tgtDepBuf)).ok()) return st;

        // Zero Adam & anchor grad buffers
        if (!(st = cynnl::vk::submitOneShot(ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
            ctx.table().vkCmdFillBuffer(cmd, ancPosGradBuf.handle(), 0u, ancPosGradBuf.size(), 0u);
            ctx.table().vkCmdFillBuffer(cmd, ancScaleGradBuf.handle(), 0u, ancScaleGradBuf.size(), 0u);
            ctx.table().vkCmdFillBuffer(cmd, adamMBuf.handle(), 0u, adamMBuf.size(), 0u);
            ctx.table().vkCmdFillBuffer(cmd, adamVBuf.handle(), 0u, adamVBuf.size(), 0u);
            ctx.barrierTransferToCompute(cmd);
        })).ok()) return st;
    }

    // 5. GPU Differentiable Training Loop using CyNNL 0.4.0 Split Forward / Backward!
    const Vec3 pad = asset.localBounds.extent() * 0.15f + Vec3(0.15f);
    const Vec3 bMin = asset.localBounds.min - pad;
    const Vec3 bMax = asset.localBounds.max + pad;
    const uint32_t tilesX = (cfg.viewResolution + 7u) / 8u;
    const uint32_t tilesY = (cfg.viewResolution + 7u) / 8u;

    float initialLoss = 0.0f;
    float finalLoss = 0.0f;

    // Submit in chunks of 10 iterations per command buffer for minimal CPU/driver overhead!
    const uint32_t chunkSize = 10u;
    for (uint32_t iterBase = 0u; iterBase < cfg.iterations; iterBase += chunkSize) {
        const uint32_t iterEnd = std::min(cfg.iterations, iterBase + chunkSize);
        arena.beginFrame((iterBase / chunkSize) % 3u);

        Status recSt = Status::success();
        auto subSt = cynnl::vk::submitOneShot(ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
            for (uint32_t iter = iterBase; iter < iterEnd; ++iter) {
                uint32_t lodIdx = 0u;
                if (numLods > 1u && (iter % 4u == 3u)) {
                    lodIdx = 1u + ((iter / 4u) % (numLods - 1u));
                }
                const auto& lvl = asset.lodLevels[lodIdx];
                const uint32_t nA = lvl.anchorCount;
                const uint32_t nSamples = nA * evals;
                const uint32_t nGaussians = nSamples * cpe;
                const uint32_t sortN = nextPow2(std::max(64u, nGaussians));
                const uint32_t viewIdx = iter % viewCount;
                const float screenLodF = 1.0f - static_cast<float>(lodIdx) / static_cast<float>(std::max(1u, numLods));
                const float prog = static_cast<float>(iter) / static_cast<float>(std::max(1u, cfg.iterations));
                const float decay = 0.25f + 0.75f * 0.5f * (1.0f + std::cos(kPi * prog));

                // Copy active view camera
                VkBufferCopy camCp{static_cast<VkDeviceSize>(viewIdx) * sizeof(GpuCamera), 0u, sizeof(GpuCamera)};
                ctx.table().vkCmdCopyBuffer(cmd, allCamsBuf.handle(), camBuf.handle(), 1u, &camCp);
                ctx.barrierTransferToCompute(cmd);

                BakePushConstants bpc{};
                bpc.anchorOffset = lvl.anchorOffset;
                bpc.anchorCount = nA;
                bpc.evalsPerAnchor = evals;
                bpc.childrenPerEval = cpe;
                bpc.floatsPerChild = fpc;
                bpc.featureDim = fdim;
                bpc.inputDim = inDim;
                bpc.mlpOutputDim = outDim;
                bpc.shadingMode = static_cast<uint32_t>(dcfg.shading);
                bpc.width = cfg.viewResolution;
                bpc.height = cfg.viewResolution;
                bpc.screenLodFactor = screenLodF;
                bpc.lodOpacityScale = lvl.opacityScale;
                bpc.maxChildOffsetScale = dcfg.maxChildOffsetScale;
                bpc.wAlbedo = cfg.lossWeights.albedoL1 + cfg.lossWeights.albedoSsim;
                bpc.wNormal = cfg.lossWeights.normalL1;
                bpc.wRough = cfg.lossWeights.roughnessL1;
                bpc.wTrans = cfg.lossWeights.translucencyL1;
                bpc.wAlpha = cfg.lossWeights.alphaL1;
                bpc.wScaleReg = cfg.lossWeights.scaleReg;
                bpc.maxAnisotropy = cfg.lossWeights.maxAnisotropy;
                bpc.gradViewScale = 1.0f;
                bpc.lrPos = cfg.anchorPosLr * decay;
                bpc.lrScale = cfg.anchorScaleLr * decay;
                bpc.lrFeat = cfg.anchorFeatureLr * decay;
                bpc.adamStep = iter + 1u;
                bpc.numMlpLayers = 3u;
                bpc.hiddenWidth = dcfg.hiddenWidth();
                bpc.boundMinX = bMin.x; bpc.boundMinY = bMin.y; bpc.boundMinZ = bMin.z;
                bpc.boundMaxX = bMax.x; bpc.boundMaxY = bMax.y; bpc.boundMaxZ = bMax.z;

                const VkDeviceSize viewOff = static_cast<VkDeviceSize>(viewIdx) * viewSliceBytes;
                const std::array<BufferSlice, 15> bakeBufs = {
                    camBuf.slice(),
                    anchorsBuf.slice(),
                    trainInBuf.slice(),
                    trainOutBuf.slice(),
                    gaussiansBuf.slice(),
                    bakeProjBuf.slice(),
                    projGradBuf.slice(),
                    lossBuf.slice(),
                    tgtAlbBuf.slice(viewOff, viewSliceBytes),
                    tgtNrmBuf.slice(viewOff, viewSliceBytes),
                    tgtDepBuf.slice(viewOff, viewSliceBytes),
                    sortIdxBuf.slice(),
                    dLdOutBuf.slice(),
                    ancPosGradBuf.slice(),
                    ancScaleGradBuf.slice()
                };

                // 1. Pack inputs
                if (!(recSt = kPack.bind(cmd, bakeBufs, &bpc, sizeof(bpc), &arena)).ok()) return;
                kPack.dispatch(cmd, (nSamples + 63u) / 64u);
                ctx.barrierComputeToCompute(cmd);

                // 2. CyNNL 0.4.0 Split Forward!
                if (!(recSt = vkNet.recordTrainForward(cmd, trainInBuf.slice(), trainOutBuf.slice(), nSamples, 0u)).ok()) return;
                ctx.barrierComputeToCompute(cmd);

                // 3. Unpack + EWA + Mip-Splatting projection
                if (!(recSt = kUnpack.bind(cmd, bakeBufs, &bpc, sizeof(bpc), &arena)).ok()) return;
                kUnpack.dispatch(cmd, (nGaussians + 63u) / 64u);
                ctx.barrierComputeToCompute(cmd);

                // 4. GPU Bitonic depth sort of active Gaussians
                BakeAdamPushConstants apc{};
                apc.anchorOffset = lvl.anchorOffset;
                apc.anchorCount = nA;
                apc.evalsPerAnchor = evals;
                apc.featureDim = fdim;
                apc.inputDim = inDim;
                apc.mlpOutputDim = outDim;
                apc.gradViewScale = 1.0f;
                apc.lrPos = bpc.lrPos;
                apc.lrScale = bpc.lrScale;
                apc.lrFeat = bpc.lrFeat;
                apc.adamStep = iter + 1u;
                apc.boundMinX = bMin.x; apc.boundMinY = bMin.y; apc.boundMinZ = bMin.z;
                apc.boundMaxX = bMax.x; apc.boundMaxY = bMax.y; apc.boundMaxZ = bMax.z;
                apc.sortTotalG = nGaussians;
                apc.sortPaddedN = sortN;

                const std::array<BufferSlice, 12> adamBufs = {
                    vkNet.mlpLayerDescsBuffer(),
                    vkNet.mlpFloatParamsBuffer(/*useEma=*/false),
                    trainInBuf.slice(),
                    dLdOutBuf.slice(),
                    anchorsBuf.slice(),
                    ancPosGradBuf.slice(),
                    ancScaleGradBuf.slice(),
                    adamMBuf.slice(),
                    adamVBuf.slice(),
                    sortIdxBuf.slice(),
                    sortDepthBuf.slice(),
                    bakeProjBuf.slice()
                };

                if (!(recSt = kInitSort.bind(cmd, adamBufs, &apc, sizeof(apc), &arena)).ok()) return;
                kInitSort.dispatch(cmd, (sortN + 63u) / 64u);
                ctx.barrierComputeToCompute(cmd);

                for (uint32_t k = 2u; k <= sortN; k <<= 1u) {
                    for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                        apc.sortStage = k;
                        apc.sortPass = j;
                        if (!(recSt = kBitonic.bind(cmd, adamBufs, &apc, sizeof(apc), &arena)).ok()) return;
                        kBitonic.dispatch(cmd, (sortN + 63u) / 64u);
                        ctx.barrierComputeToCompute(cmd);
                    }
                }

                // 5. Differentiable EWA Forward + Exact Back-to-Front Backward
                if (!(recSt = kRaster.bind(cmd, bakeBufs, &bpc, sizeof(bpc), &arena)).ok()) return;
                kRaster.dispatch(cmd, tilesX, tilesY, 1u);
                ctx.barrierComputeToCompute(cmd);

                // 6. EWA Backward + Unpack Backward -> dLdOutput + Anchor Pos/Scale Grads
                if (!(recSt = kEwaBwd.bind(cmd, bakeBufs, &bpc, sizeof(bpc), &arena)).ok()) return;
                kEwaBwd.dispatch(cmd, (nGaussians + 63u) / 64u);
                ctx.barrierComputeToCompute(cmd);

                // 7. Exact Tiny-MLP Input Grad + GPU Adam update on Anchors (before MLP weights step!)
                if (!(recSt = kAdam.bind(cmd, adamBufs, &apc, sizeof(apc), &arena)).ok()) return;
                kAdam.dispatch(cmd, (nA + 63u) / 64u);
                ctx.barrierComputeToCompute(cmd);

                // 8. CyNNL 0.4.0 Split Backward step on MLP weights (Adam + EMA + FP16 synced!)
                if (!(recSt = vkNet.recordTrainBackward(cmd, trainInBuf.slice(), dLdOutBuf.slice(), nSamples, 0u, 1.0f)).ok()) return;
                ctx.barrierComputeToCompute(cmd);
            }
            ctx.barrierToHost(cmd);
        });
        if (!subSt.ok()) return subSt;
        if (!recSt.ok()) return recSt;

        uint32_t lossBits = 0u;
        if (auto ds = lossBuf.downloadHost(&lossBits, sizeof(lossBits)); ds.ok()) {
            float lossVal = 0.0f;
            std::memcpy(&lossVal, &lossBits, sizeof(lossVal));
            if (iterBase == 0u) initialLoss = lossVal;
            finalLoss = lossVal;
            if (cfg.verbose) {
                std::cout << "[cyngs-bake gpu] iter " << iterEnd << "/" << cfg.iterations
                          << " loss=" << lossVal << "\n";
            }
        }
    }

    // 6. Download optimized CyNNL decoder & anchors back to CPU NgsAsset
    if (auto s = vkNet.downloadToCpu(queue, cmdPool, *asset.decoder); !s.ok()) return s;
    asset.decoder->syncDerivedWeights();

    {
        const uint64_t ancBytes = totalAnchors * sizeof(GpuAnchor);
        auto stgRes = GpuBuffer::create(ctx, ancBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostMem);
        if (!stgRes.ok()) return stgRes.status();
        GpuBuffer stg = std::move(stgRes.value());
        if (auto s = cynnl::vk::submitOneShot(ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
            ctx.barrierComputeToTransfer(cmd);
            VkBufferCopy cp{0u, 0u, ancBytes};
            ctx.table().vkCmdCopyBuffer(cmd, anchorsBuf.handle(), stg.handle(), 1u, &cp);
            ctx.barrierToHost(cmd);
        }); !s.ok()) return s;

        std::vector<GpuAnchor> dlAnchors(totalAnchors);
        if (auto s = stg.downloadHost(dlAnchors.data(), ancBytes); !s.ok()) return s;
        for (uint32_t i = 0; i < totalAnchors; ++i) {
            asset.anchors[i].position = {dlAnchors[i].posRadius[0], dlAnchors[i].posRadius[1], dlAnchors[i].posRadius[2]};
            asset.anchors[i].lodRadius = dlAnchors[i].posRadius[3];
            asset.anchors[i].baseScale = {dlAnchors[i].baseScaleLod[0], dlAnchors[i].baseScaleLod[1], dlAnchors[i].baseScaleLod[2]};
            for (uint32_t f = 0; f < kAnchorFeatureDimInt8; ++f) {
                asset.anchors[i].features[f] = dlAnchors[i].features[f];
            }
        }
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
    if (outReport) {
        auto serRes = serializeAsset(asset);
        const uint64_t cyngsBytes = serRes.ok() ? serRes.value().size() : 0ull;
        const uint64_t meshBytes = mesh.approxUncompressedBytes();

        outReport->assetName = asset.name;
        outReport->backendUsed = "gpu (" + ctx.capabilities().deviceName + ")";
        outReport->meshTriangles = mesh.triangleCount();
        outReport->meshBytes = meshBytes;
        outReport->cyngsBytes = cyngsBytes;
        outReport->compressionRatio = (cyngsBytes > 0ull)
            ? static_cast<float>(static_cast<double>(meshBytes) / static_cast<double>(cyngsBytes))
            : 0.0f;
        outReport->totalAnchors = asset.totalAnchorCount();
        outReport->maxGaussians = asset.totalMaxGaussians();
        outReport->initialLoss = initialLoss;
        outReport->finalLoss = finalLoss;
        outReport->bakeSeconds = secs;
        outReport->lodMetrics = evaluateAssetQuality(mesh, asset, 6u, std::min(128u, cfg.viewResolution));
    }

    return asset;
}

} // namespace cyngs::vk
