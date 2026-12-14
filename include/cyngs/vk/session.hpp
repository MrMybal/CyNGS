// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// Vulkan 1.3/1.4 real-time CyNGS runtime session (cyngs_vk).
// Non-owning of VkInstance/VkDevice/VkQueue (uses cynnl::vk::VkContext / ExternalVkContext).
// Every per-frame operation is recorded non-blockingly into the caller's VkCommandBuffer.

#pragma once

#include "cyngs/core/asset.hpp"
#include "cyngs/core/config.hpp"
#include "cyngs/core/rasterizer.hpp"
#include "cyngs/core/types.hpp"
#include "cyngs/vk/shader_source.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/inline_eval.hpp"
#include "cynnl/vk/network.hpp"
#include "cynnl/vk/profiler.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace cyngs::vk {

// ---------------------------------------------------------------------------
// GPU POD structs (scalar layout, exact match with shaders/public/cyngs.slang)
// ---------------------------------------------------------------------------
struct GpuCamera {
    uint32_t width = 0u;
    uint32_t height = 0u;
    float fx = 0.0f;
    float fy = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;
    float nearPlane = 0.05f;
    float farPlane = 1000.0f;
    float viewRot[12]{}; // 3 rows of float4 (xyz = row, w = viewTrans[row])
    float camPos[4]{};   // xyz = world camera pos, w = mipFilterVarPx
};
static_assert(sizeof(GpuCamera) == 96, "GpuCamera must be 96 bytes");

struct GpuAnchor {
    float posRadius[4]{};    // xyz = local position, w = lodRadius
    float baseScaleLod[4]{}; // xyz = baseScale, w = float(lodLevel)
    float features[16]{};    // up to 16 latent features (FP32 unpacked for fast decode)
};
static_assert(sizeof(GpuAnchor) == 96, "GpuAnchor must be 96 bytes");

struct GpuLodLevel {
    uint32_t anchorOffset = 0u;
    uint32_t anchorCount = 0u;
    float minScreenPixels = 0.0f;
    float maxScreenPixels = 1e6f;
    float opacityScale = 1.0f;
    uint32_t pad[3]{};
};
static_assert(sizeof(GpuLodLevel) == 32, "GpuLodLevel must be 32 bytes");

struct GpuInstance {
    float row0[4]{1, 0, 0, 0};
    float row1[4]{0, 1, 0, 0};
    float row2[4]{0, 0, 1, 0};
    float lodBias = 0.0f;
    uint32_t assetId = 0u;
    uint32_t flags = 0u;
    uint32_t pad = 0u;
};
static_assert(sizeof(GpuInstance) == 64, "GpuInstance must be 64 bytes");

struct GpuGaussian {
    float posOpacity[4]{};     // xyz = world pos, w = opacity
    float scaleRough[4]{};     // xyz = world scale, w = roughness
    float rotQuat[4]{};        // xyzw = unit quaternion
    float albedoTrans[4]{};    // rgb = albedo, w = translucency
    float normalInst[4]{};     // xyz = world normal, w = uintBitsToFloat(instanceId)
};
static_assert(sizeof(GpuGaussian) == 80, "GpuGaussian must be 80 bytes");

struct GpuProjected {
    float meanDepthRad[4]{};   // xy = mean2D, z = depth, w = radiusPx
    float conicOpacity[4]{};   // xyz = conic(c00, c01, c11), w = opacityEff
    float albedoTrans[4]{};    // rgb = albedo, w = translucency
    float normalRough[4]{};    // xyz = normal, w = roughness
    int32_t bbox[4]{};         // minX, minY, maxX, maxY
};
static_assert(sizeof(GpuProjected) == 80, "GpuProjected must be 80 bytes");

struct GpuSunLight {
    float dirIntensity[4]{};   // xyz = unit dir toward sun, w = sunIntensity
    float sunColorAmb[4]{};    // rgb = sunColor, w = ambientIntensity
    float skyColorPad[4]{};    // rgb = skyColor, w = enableShadows (0/1)
    float groundColorPad[4]{}; // rgb = groundColor, w = 0
    float bgTopPad[4]{};       // rgb = bgSkyTop, w = 0
    float bgHorizPad[4]{};     // rgb = bgSkyHorizon, w = 0
};
static_assert(sizeof(GpuSunLight) == 96, "GpuSunLight must be 96 bytes");

struct GpuInstanceBound {
    float centerRadius[4]{};   // xyz = world center, w = world radius
    uint32_t gaussianStart = 0u;
    uint32_t gaussianCount = 0u;
    uint32_t pad[2]{};
};
static_assert(sizeof(GpuInstanceBound) == 32, "GpuInstanceBound must be 32 bytes");

// ---------------------------------------------------------------------------
// Session configuration & timing breakdown
// ---------------------------------------------------------------------------
struct VkNgsCreateInfo {
    NgsDecoderConfig decoderConfig{};
    uint32_t maxWidth = 2560u;
    uint32_t maxHeight = 1440u;
    uint32_t maxInstances = 2048u;
    uint32_t maxVisibleAnchors = 131072u;     // Max active anchor-evals after Frustum+LOD cull
    uint32_t maxTileSplatPairs = 4194304u;    // Capacity for Path A GPU Radix Sort pairs
    cynnl::ExecutionBackend inferBackend = cynnl::ExecutionBackend::Auto;
    uint32_t maxFramesInFlight = 0u;
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    const cynnl::vk::IShaderBinarySource* shaderSource = nullptr;
    bool deviceAddressBuffers = false;        // Enable BDA for cynnlEvalInline in custom shaders
    bool enableProfiler = true;
};

struct VkNgsFrameTimingsMs {
    double cullAndLodMs = 0.0;
    double cynnlDecodeMs = 0.0;
    double unpackProjectMs = 0.0;
    double radixSortMs = 0.0;
    double rasterizeMs = 0.0;
    double rayShadowMs = 0.0;
    double relightMs = 0.0;
    double totalMs = 0.0;
};

struct VkNgsRenderParams {
    Camera camera{};
    SunLight sun{};
    RenderPath path = RenderPath::SortedAlphaSplat;
    uint32_t instanceCount = 0u;
    uint32_t frameIndex = 0u;
    bool enableShadows3DGRT = false;
    bool hasOpaqueSceneDepth = false;
    bool useEmaWeights = true;
    bool useInlineDecode = false; // Optional: single-pass inline cynnlEvalInline decode instead of recordInferIndirect
};

// Non-blocking Vulkan 1.3/1.4 CyNGS Runtime Session
class VkNgsSession {
public:
    VkNgsSession();
    ~VkNgsSession();
    VkNgsSession(const VkNgsSession&) = delete;
    VkNgsSession& operator=(const VkNgsSession&) = delete;
    VkNgsSession(VkNgsSession&&) noexcept;
    VkNgsSession& operator=(VkNgsSession&&) noexcept;

    static Result<VkNgsSession> create(const cynnl::vk::VkContext& ctx,
                                       const VkNgsCreateInfo& info);

    // Uploads an NgsAsset (anchors, LODs, CyNNL 0.4.0 decoder weights) synchronously (load-time).
    Status uploadAsset(VkQueue queue, VkCommandPool cmdPool, const NgsAsset& asset);

    // Non-blocking record* upload using caller-owned StagingRange (CyNNL 0.4.0 convention).
    [[nodiscard]] uint64_t assetUploadStagingBytes(const NgsAsset& asset) const noexcept;
    Status recordUploadAsset(VkCommandBuffer cmd,
                             const NgsAsset& asset,
                             const cynnl::vk::StagingRange& staging);

    // Uploads per-frame instance list (host-visible or staging).
    Status uploadInstances(VkQueue queue, VkCommandPool cmdPool, std::span<const NgsInstance> instances);
    Status recordUploadInstances(VkCommandBuffer cmd,
                                 std::span<const NgsInstance> instances,
                                 const cynnl::vk::StagingRange& staging);

    // Optional: uploads an opaque scene depth buffer [W*H] for Early-Z testing against terrain/meshes.
    Status uploadOpaqueSceneDepth(VkQueue queue, VkCommandPool cmdPool, std::span<const float> depth);

    // Per-frame descriptor arena rotation (when maxFramesInFlight > 0).
    void beginFrame(uint32_t frameSlot) noexcept;

    // Non-blocking command-buffer recording of the entire CyNGS frame:
    //   1. Frustum + Continuous LOD Cull -> builds visible anchor inputs + indirect count
    //   2. CyNNL 0.4.0 recordInferIndirect (or inline cynnlEvalInline when useInlineDecode=true)
    //   3. Path A (SortedAlphaSplat: EWA+Mip -> GPU Radix Sort -> 16x16 Tile Raster + Early-Z)
    //      OR Path B (StochasticSplat: EWA+Mip -> Zero-Sort IGN Stochastic Depth + Resolve)
    //      OR Path C (RayQuery3DGRT: Analytical 3DGRT primary ray tracing)
    //   4. Optional Path C 3DGRT Shadow Rays (enableShadows3DGRT=true)
    //   5. Dynamic PBR Relighting -> outputHdrRgbBuffer()
    Status recordRender(VkCommandBuffer cmd, const VkNgsRenderParams& params);

    // Synchronous readback helpers (tests, parity checks, PPM dumps).
    Result<std::vector<NgsGaussian>> downloadDecodedGaussians(VkQueue queue, VkCommandPool cmdPool) const;
    Result<PbrFrameBuffer> downloadGbuffer(VkQueue queue, VkCommandPool cmdPool, uint32_t w, uint32_t h) const;
    Result<std::vector<Vec3>> downloadLitImage(VkQueue queue, VkCommandPool cmdPool, uint32_t w, uint32_t h) const;
    Result<std::vector<float>> downloadShadowVisibility(VkQueue queue, VkCommandPool cmdPool, uint32_t w, uint32_t h) const;
    Result<VkNgsFrameTimingsMs> readLastTimings() const;
    Result<uint32_t> readVisibleAnchorCount(VkQueue queue, VkCommandPool cmdPool) const;

    // Direct read-only GPU buffer slices for engine integration (e.g., CyNKP TAA/DLAA, CyNRC, Path Tracing).
    [[nodiscard]] cynnl::vk::BufferSlice decodedGaussiansBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice indirectCountBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice gbufAlbedoAlphaBuffer() const noexcept;  // float4[W*H]
    [[nodiscard]] cynnl::vk::BufferSlice gbufNormalRoughBuffer() const noexcept;  // float4[W*H]
    [[nodiscard]] cynnl::vk::BufferSlice gbufDepthTransBuffer() const noexcept;   // float4[W*H]
    [[nodiscard]] cynnl::vk::BufferSlice shadowVisibilityBuffer() const noexcept; // float[W*H]
    [[nodiscard]] cynnl::vk::BufferSlice outputHdrRgbBuffer() const noexcept;     // float4[W*H]
    [[nodiscard]] const cynnl::vk::VkNetwork& decoderNetwork() const noexcept;
    [[nodiscard]] bool usesBufferDeviceAddress() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Helper conversions
[[nodiscard]] GpuCamera packGpuCamera(const Camera& cam, float mipFilterVarPx) noexcept;
[[nodiscard]] GpuSunLight packGpuSunLight(const SunLight& light, bool enableShadows) noexcept;
[[nodiscard]] GpuInstance packGpuInstance(const NgsInstance& inst) noexcept;

} // namespace cyngs::vk
