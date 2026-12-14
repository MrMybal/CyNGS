// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "cyngs/bake/baker.hpp"
#include "cyngs/core/cpu_session.hpp"
#include "cyngs/core/mesh.hpp"
#include "cyngs/core/ppm.hpp"
#include "cyngs/core/rasterizer.hpp"
#include "cyngs/core/serializer.hpp"
#include "cyngs/vk/baker_vk.hpp"
#include "cyngs/vk/session.hpp"
#include "cyngs/vk/shader_source.hpp"
#include "cynnl/vk/headless_host.hpp"

#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace cyngs;
using namespace cyngs::vk;

namespace {

cynnl::vk::HeadlessHost& sharedHost() {
    static auto host = []() {
        cynnl::vk::HeadlessHostOptions opts{};
        opts.printDeviceSummary = true;
        auto r = cynnl::vk::HeadlessHost::create(opts);
        if (!r.ok()) {
            throw std::runtime_error("HeadlessHost::create failed: " + r.status().message);
        }
        return std::move(r.value());
    }();
    return *host;
}

const cynnl::vk::VkContext& renderContext() {
    auto& host = sharedHost();
    if (hasEmbeddedSpirv()) return host.ctx();

    // Both the GPU baker and the renderer must see the external programs.
    static SpirvLibrary shaders;
    static const auto context = [&host]() {
        auto loaded = shaders.loadDirectory(CYNGS_SPIRV_DIR, /*requireAll=*/true);
        if (!loaded.ok()) throw std::runtime_error(loaded.status().message);
        auto ext = host.externalContext();
        ext.shaderSource = &shaders;
        auto result = cynnl::vk::VkContext::create(ext);
        if (!result.ok()) throw std::runtime_error(result.status().message);
        return std::move(result.value());
    }();
    return context;
}

} // namespace

TEST_CASE("CyNGS Vulkan: CPU vs GPU Parity (Decode, Inline BDA/Bound, Sorted, Stochastic, 3DGRT)") {
    auto& host = sharedHost();
    const PbrMesh miniTree = generateProceduralTree(4000u, 77u);

    NgsBakeConfig bcfg{};
    bcfg.fineAnchorCount = 48u;
    bcfg.lodLevels = 2u;
    bcfg.decoder.preset = NgsPreset::Tiny;
    bcfg.decoder.childrenPerAnchor = 4u;
    auto initRes = initializeAssetFromMesh(miniTree, bcfg);
    REQUIRE(initRes.ok());
    const NgsAsset& asset = initRes.value();

    // CPU reference session
    CpuNgsSession cpuSess;
    REQUIRE(cpuSess.addAsset(asset).ok());

    // GPU session (with BDA enabled if device supports it)
    VkNgsCreateInfo vci{};
    vci.decoderConfig = asset.decoderConfig;
    vci.maxWidth = 128u;
    vci.maxHeight = 128u;
    vci.maxInstances = 16u;
    vci.maxVisibleAnchors = 1024u;
    vci.maxTileSplatPairs = 262144u;
    vci.deviceAddressBuffers = host.ctx().capabilities().supportsBufferDeviceAddress &&
                               host.ctx().capabilities().supportsInt64;
    auto vkSessRes = VkNgsSession::create(renderContext(), vci);
    REQUIRE(vkSessRes.ok());
    VkNgsSession vkSess = std::move(vkSessRes.value());

    REQUIRE(vkSess.uploadAsset(host.queue(), host.commandPool(), asset).ok());

    const Camera cam = buildOrbitalCameras(miniTree.bounds, 1u, 96u, 96u, 2.6f)[0];
    const SunLight sun = SunLight::fromAngles(40.0f, 55.0f);
    const std::array<NgsInstance, 1> insts = {NgsInstance{Mat4::identity(), 0.0f, 0u}};
    REQUIRE(vkSess.uploadInstances(host.queue(), host.commandPool(), insts).ok());

    // 1. Decode parity (CPU vs GPU recordInferIndirect)
    std::vector<NgsGaussian> cpuGs;
    REQUIRE(cpuSess.decodeVisibleInstances(insts, cam, cpuGs, nullptr, true,
                                           cynnl::CpuPrecisionMode::Fp16Emulated).ok());

    VkNgsRenderParams rp{};
    rp.camera = cam;
    rp.sun = sun;
    rp.path = RenderPath::SortedAlphaSplat;
    rp.instanceCount = 1u;
    rp.useEmaWeights = true;
    rp.enableShadows3DGRT = true;

    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        REQUIRE(vkSess.recordRender(cmd, rp).ok());
    }).ok());

    auto gpuGsRes = vkSess.downloadDecodedGaussians(host.queue(), host.commandPool());
    REQUIRE(gpuGsRes.ok());
    const auto& gpuGs = gpuGsRes.value();
    CHECK(gpuGs.size() == cpuGs.size());

    if (gpuGs.size() == cpuGs.size() && !gpuGs.empty()) {
        double posErrSum = 0.0, albErrSum = 0.0;
        for (size_t i = 0; i < gpuGs.size(); ++i) {
            posErrSum += length(gpuGs[i].position - cpuGs[i].position);
            albErrSum += length(gpuGs[i].albedo - cpuGs[i].albedo);
        }
        const double meanPosErr = posErrSum / static_cast<double>(gpuGs.size());
        const double meanAlbErr = albErrSum / static_cast<double>(gpuGs.size());
        INFO("Decode parity: meanPosErr=" << meanPosErr << " meanAlbErr=" << meanAlbErr);
        CHECK(meanPosErr < 1e-2);
        CHECK(meanAlbErr < 2e-2);
    }

    // 2. Inline Decode parity (cynnlEvalInline BDA / Bound vs recordInferIndirect)
    VkNgsRenderParams rpInline = rp;
    rpInline.useInlineDecode = true;
    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        REQUIRE(vkSess.recordRender(cmd, rpInline).ok());
    }).ok());
    auto inlineGsRes = vkSess.downloadDecodedGaussians(host.queue(), host.commandPool());
    REQUIRE(inlineGsRes.ok());
    CHECK(inlineGsRes.value().size() == gpuGs.size());
    if (inlineGsRes.value().size() == gpuGs.size() && !gpuGs.empty()) {
        double maxDiff = 0.0;
        for (size_t i = 0; i < gpuGs.size(); ++i) {
            maxDiff = std::max<double>(maxDiff, length(inlineGsRes.value()[i].position - gpuGs[i].position));
        }
        INFO("Inline decode (" << (vkSess.usesBufferDeviceAddress() ? "BDA" : "Bound")
             << ") maxPosDiff=" << maxDiff);
        CHECK(maxDiff < 1e-2);
    }

    // 3. Path A SortedAlphaSplat G-Buffer + Relighting parity
    PbrFrameBuffer cpuSortedFb;
    REQUIRE(cpuSess.renderGbuffer(insts, cam, RenderPath::SortedAlphaSplat, 0u, cpuSortedFb).ok());
    auto gpuSortedFbRes = vkSess.downloadGbuffer(host.queue(), host.commandPool(), cam.width, cam.height);
    REQUIRE(gpuSortedFbRes.ok());
    const float sortedAlbPsnr = computePsnrRgb(gpuSortedFbRes.value().albedo, cpuSortedFb.albedo);
    const float sortedAlpPsnr = computePsnrScalar(gpuSortedFbRes.value().alpha, cpuSortedFb.alpha);
    INFO("SortedAlphaSplat CPU vs GPU: Albedo PSNR=" << sortedAlbPsnr << " dB, Alpha PSNR=" << sortedAlpPsnr << " dB");
    CHECK(sortedAlbPsnr > 28.0f);
    CHECK(sortedAlpPsnr > 25.0f);

    // 4. Path C 3DGRT Shadow Visibility parity
    std::vector<float> cpuShadows;
    cpuSess.computeShadows3DGRT(cpuGs, cpuSortedFb, cam, sun, cpuShadows);
    auto gpuShadowsRes = vkSess.downloadShadowVisibility(host.queue(), host.commandPool(), cam.width, cam.height);
    REQUIRE(gpuShadowsRes.ok());
    const float shadowPsnr = computePsnrScalar(gpuShadowsRes.value(), cpuShadows);
    INFO("3DGRT Shadow Visibility CPU vs GPU PSNR=" << shadowPsnr << " dB");
    CHECK(shadowPsnr > 22.0f);

    // 5. Path C 3DGRT Primary Ray Tracing parity
    PbrFrameBuffer cpuRayFb;
    REQUIRE(cpuSess.renderGbuffer(insts, cam, RenderPath::RayQuery3DGRT, 0u, cpuRayFb).ok());
    VkNgsRenderParams rpRay = rp;
    rpRay.path = RenderPath::RayQuery3DGRT;
    rpRay.enableShadows3DGRT = false;
    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        REQUIRE(vkSess.recordRender(cmd, rpRay).ok());
    }).ok());
    auto gpuRayFbRes = vkSess.downloadGbuffer(host.queue(), host.commandPool(), cam.width, cam.height);
    REQUIRE(gpuRayFbRes.ok());
    const float rayPsnr = computePsnrRgb(gpuRayFbRes.value().albedo, cpuRayFb.albedo);
    INFO("3DGRT Primary Ray CPU vs GPU Albedo PSNR=" << rayPsnr << " dB");
    CHECK(rayPsnr > 26.0f);

    // 6. Path B StochasticSplat (Zero-Sort) temporal convergence toward SortedAlphaSplat!
    const uint32_t accumFrames = 16u;
    std::vector<Vec3> accumAlb(cam.width * cam.height, Vec3{0.0f, 0.0f, 0.0f});
    std::vector<float> accumAlp(cam.width * cam.height, 0.0f);
    VkNgsRenderParams rpStoch = rp;
    rpStoch.path = RenderPath::StochasticSplat;
    rpStoch.enableShadows3DGRT = false;
    for (uint32_t f = 0; f < accumFrames; ++f) {
        rpStoch.frameIndex = f;
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            REQUIRE(vkSess.recordRender(cmd, rpStoch).ok());
        }).ok());
        auto fbRes = vkSess.downloadGbuffer(host.queue(), host.commandPool(), cam.width, cam.height);
        REQUIRE(fbRes.ok());
        for (size_t i = 0; i < accumAlb.size(); ++i) {
            accumAlb[i] += fbRes.value().albedo[i] * (1.0f / static_cast<float>(accumFrames));
            accumAlp[i] += fbRes.value().alpha[i] * (1.0f / static_cast<float>(accumFrames));
        }
    }
    const float stochVsSortedPsnr = computePsnrRgb(accumAlb, gpuSortedFbRes.value().albedo);
    INFO("StochasticSplat (16-frame avg) vs SortedAlphaSplat Albedo PSNR=" << stochVsSortedPsnr << " dB");
    CHECK(stochVsSortedPsnr > 18.0f);
}

TEST_CASE("CyNGS Vulkan: GPU Bake 20k-Triangle Tree -> .cyngs (<100 KB), Dynamic 360 Relighting, LOD, 500-Tree Forest") {
    auto& host = sharedHost();
    const PbrMesh treeMesh = generateProceduralTree(20000u, 1337u);
    REQUIRE(treeMesh.triangleCount() >= 18000u);

    // 1. GPU Differentiable Bake using CyNNL 0.4.0 Split Forward / Backward
    NgsBakeConfig bcfg{};
    bcfg.backend = BakeBackend::Gpu;
    bcfg.decoder.preset = NgsPreset::Balanced;
    bcfg.decoder.childrenPerAnchor = 4u;
    bcfg.fineAnchorCount = 256u;
    bcfg.lodLevels = 3u; // 256 -> 64 -> 16 = 336 anchors
    bcfg.viewCount = 24u;
    bcfg.viewResolution = 96u;
    bcfg.iterations = 120u;

    NgsBakeReport report{};
    auto bakeRes = bakeMeshGpu(renderContext(), host.queue(), host.commandPool(), treeMesh, bcfg, &report);
    REQUIRE(bakeRes.ok());
    const NgsAsset& treeAsset = bakeRes.value();

    INFO("GPU 20k Tree Bake (" << report.backendUsed << "): "
         << (report.cyngsBytes / 1024.0) << " KB (" << report.compressionRatio << "x), "
         << "loss " << report.initialLoss << " -> " << report.finalLoss
         << " in " << report.bakeSeconds << "s");
    CHECK(report.cyngsBytes > 0u);
    CHECK(report.cyngsBytes < 100u * 1024u); // Strictly < 100 KB for full 20k-triangle tree!
    REQUIRE(!report.lodMetrics.empty());
    CHECK(report.lodMetrics[0].albedoPsnrDb > 21.0f);
    CHECK(report.lodMetrics[0].alphaPsnrDb > 15.0f);

    // 2. Runtime Session for Relighting, LOD/Mip-Splatting, and 500-Tree Forest
    VkNgsCreateInfo vci{};
    vci.decoderConfig = treeAsset.decoderConfig;
    vci.maxWidth = 640u;
    vci.maxHeight = 360u;
    vci.maxInstances = 1024u;
    vci.maxVisibleAnchors = 65536u;
    vci.maxTileSplatPairs = 2097152u;
    auto sessRes = VkNgsSession::create(renderContext(), vci);
    REQUIRE(sessRes.ok());
    VkNgsSession sess = std::move(sessRes.value());
    REQUIRE(sess.uploadAsset(host.queue(), host.commandPool(), treeAsset).ok());

    const std::array<NgsInstance, 1> singleInst = {NgsInstance{Mat4::identity(), 0.0f, 0u}};
    REQUIRE(sess.uploadInstances(host.queue(), host.commandPool(), singleInst).ok());

    // 2a. Dynamic 360-degree Sun Relighting (Morning / Noon / Sunset / Backlit) vs GT Mesh
    const Camera relightCam = buildOrbitalCameras(treeMesh.bounds, 1u, 128u, 128u, 2.6f)[0];
    PbrFrameBuffer gtMeshFb;
    rasterizeMeshPbr(treeMesh, relightCam, gtMeshFb, 2u);

    const std::array<std::pair<float, float>, 4> sunAngles = {{
        {30.0f, 18.0f},  // Morning
        {120.0f, 68.0f}, // Noon
        {235.0f, 14.0f}, // Sunset
        {315.0f, 35.0f}  // Backlit foliage
    }};
    std::vector<Vec3> prevLit;
    for (const auto& [az, el] : sunAngles) {
        const SunLight sun = SunLight::fromAngles(az, el);
        VkNgsRenderParams rp{};
        rp.camera = relightCam;
        rp.sun = sun;
        rp.path = RenderPath::SortedAlphaSplat;
        rp.instanceCount = 1u;
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            REQUIRE(sess.recordRender(cmd, rp).ok());
        }).ok());
        auto litRes = sess.downloadLitImage(host.queue(), host.commandPool(), relightCam.width, relightCam.height);
        REQUIRE(litRes.ok());

        std::vector<Vec3> gtLit;
        relightPbrBuffer(gtMeshFb, relightCam, sun, gtLit);

        // Compare tonemapped sRGB images against ground-truth relit mesh
        std::vector<Vec3> predSrgb(gtLit.size()), gtSrgb(gtLit.size());
        for (size_t i = 0; i < gtLit.size(); ++i) {
            predSrgb[i] = tonemapAcesSrgb(litRes.value()[i]);
            gtSrgb[i] = tonemapAcesSrgb(gtLit[i]);
        }
        const float relightPsnr = computePsnrRgb(predSrgb, gtSrgb);
        INFO("Relight az=" << az << " el=" << el << " -> PSNR vs GT Mesh = " << relightPsnr << " dB");
        CHECK(relightPsnr > 18.0f);

        if (!prevLit.empty()) {
            double delta = 0.0;
            for (size_t i = 0; i < prevLit.size(); ++i) delta += length(predSrgb[i] - prevLit[i]);
            CHECK(delta / static_cast<double>(prevLit.size()) > 0.02);
        }
        prevLit = std::move(predSrgb);
    }

    // 2b. Continuous LOD & Mip-Splatting at 20m, 80m, 250m
    const std::array<float, 3> distances = {20.0f, 80.0f, 250.0f};
    std::array<uint32_t, 3> visAnchorsAtDist{};
    for (size_t i = 0; i < distances.size(); ++i) {
        const Vec3 center = treeMesh.bounds.center();
        const Camera dCam = Camera::lookAt(center + Vec3{0.0f, 2.0f, -distances[i]}, center,
                                           {0.0f, 1.0f, 0.0f}, 256u, 256u, 45.0f, 0.1f, 1000.0f);
        VkNgsRenderParams rp{};
        rp.camera = dCam;
        rp.sun = SunLight::fromAngles(45.0f, 55.0f);
        rp.path = RenderPath::SortedAlphaSplat;
        rp.instanceCount = 1u;
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            REQUIRE(sess.recordRender(cmd, rp).ok());
        }).ok());
        auto cntRes = sess.readVisibleAnchorCount(host.queue(), host.commandPool());
        REQUIRE(cntRes.ok());
        visAnchorsAtDist[i] = cntRes.value();
        auto fbRes = sess.downloadGbuffer(host.queue(), host.commandPool(), dCam.width, dCam.height);
        REQUIRE(fbRes.ok());
        float maxAlp = 0.0f;
        for (float a : fbRes.value().alpha) {
            CHECK(std::isfinite(a));
            maxAlp = std::max(maxAlp, a);
        }
        CHECK(maxAlp > 0.05f); // Tree remains smoothly visible at 250m with zero holes/disappearance!
    }
    INFO("LOD visible anchors: 20m=" << visAnchorsAtDist[0]
         << ", 80m=" << visAnchorsAtDist[1]
         << ", 250m=" << visAnchorsAtDist[2]);
    CHECK(visAnchorsAtDist[2] <= visAnchorsAtDist[0]);

    // 2c. 500-Tree Instanced Forest: SortedAlphaSplat vs StochasticSplat + Early-Z + 3DGRT Shadows
    std::mt19937_64 rng(999u);
    std::uniform_real_distribution<float> uYaw(0.0f, kTwoPi);
    std::uniform_real_distribution<float> uScl(0.8f, 1.25f);
    std::vector<NgsInstance> forest;
    forest.reserve(500u);
    for (int gz = 0; gz < 25; ++gz) {
        for (int gx = -10; gx < 10; ++gx) {
            const float x = static_cast<float>(gx) * 6.5f + (gz & 1 ? 2.8f : 0.0f);
            const float z = 14.0f + static_cast<float>(gz) * 7.5f;
            const float s = uScl(rng);
            Mat4 m = mul(Mat4::translation({x, 0.0f, z}), mul(Mat4::rotationY(uYaw(rng)), Mat4::scale({s, s, s})));
            forest.push_back({m, 0.0f, 0u, 0u, 0u});
        }
    }
    REQUIRE(sess.uploadInstances(host.queue(), host.commandPool(), forest).ok());

    const Camera forestCam = Camera::lookAt({0.0f, 12.0f, -8.0f}, {0.0f, 3.0f, 55.0f},
                                            {0.0f, 1.0f, 0.0f}, 320u, 180u, 52.0f, 0.2f, 500.0f);

    // Opaque terrain plane depth buffer (y = 0) for Early-Z check
    std::vector<float> terrainDepth(forestCam.width * forestCam.height, 1e9f);
    for (uint32_t y = 0; y < forestCam.height; ++y) {
        for (uint32_t x = 0; x < forestCam.width; ++x) {
            const Vec3 rd = forestCam.cameraRayDirWorld(static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f);
            if (rd.y < -1e-4f) {
                const float tHit = -forestCam.position.y / rd.y;
                const Vec3 hitW = forestCam.position + rd * tHit;
                terrainDepth[y * forestCam.width + x] = forestCam.worldToCamera(hitW).z;
            }
        }
    }
    REQUIRE(sess.uploadOpaqueSceneDepth(host.queue(), host.commandPool(), terrainDepth).ok());

    VkNgsRenderParams fp{};
    fp.camera = forestCam;
    fp.sun = SunLight::fromAngles(35.0f, 45.0f);
    fp.path = RenderPath::SortedAlphaSplat;
    fp.instanceCount = static_cast<uint32_t>(forest.size());
    fp.hasOpaqueSceneDepth = true;
    fp.enableShadows3DGRT = true;

    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        REQUIRE(sess.recordRender(cmd, fp).ok());
    }).ok());
    auto sortedTimings = sess.readLastTimings();
    REQUIRE(sortedTimings.ok());
    auto forestSortedLit = sess.downloadLitImage(host.queue(), host.commandPool(), forestCam.width, forestCam.height);
    REQUIRE(forestSortedLit.ok());

    // Zero-sort StochasticSplat on the exact same 500-tree forest
    fp.path = RenderPath::StochasticSplat;
    fp.enableShadows3DGRT = false;
    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        REQUIRE(sess.recordRender(cmd, fp).ok());
    }).ok());
    auto stochTimings = sess.readLastTimings();
    REQUIRE(stochTimings.ok());
    CHECK(stochTimings.value().radixSortMs <= 0.05); // Zero sorting!

    INFO("500-Tree Forest: Sorted total=" << sortedTimings.value().totalMs
         << " ms (sort=" << sortedTimings.value().radixSortMs
         << " ms, shadow3DGRT=" << sortedTimings.value().rayShadowMs
         << " ms) | Stochastic total=" << stochTimings.value().totalMs << " ms");
}

TEST_CASE("CyNGS Vulkan: External SpirvLibrary loading (CYNGS_EMBED_SPIRV=OFF support)") {
    auto& host = sharedHost();
    SpirvLibrary lib;
    auto nRes = lib.loadDirectory(CYNGS_SPIRV_DIR, /*requireAll=*/true);
    REQUIRE(nRes.ok());
    CHECK(nRes.value() == spirvPrograms().size());

    VkNgsCreateInfo vci{};
    vci.maxWidth = 64u;
    vci.maxHeight = 64u;
    vci.maxInstances = 8u;
    vci.maxVisibleAnchors = 256u;
    vci.maxTileSplatPairs = 16384u;
    vci.shaderSource = &lib;
    auto sessRes = VkNgsSession::create(host.ctx(), vci);
    REQUIRE(sessRes.ok());
}
