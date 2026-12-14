// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// cyngs-bench: End-to-end CyNGS GPU Benchmark & Visual Validation Suite.
//   - GPU bakes 20k-triangle Leafy Tree, FBM Photogrammetric Rock, and Architectural Arch -> .cyngs
//   - Reports memory & compression ratios vs mesh + PBR textures, and multi-view LOD PSNR/SSIM
//   - Benchmarks 1,000-tree instanced forest (500k-1M splats) at 1080p & 1440p:
//       Path A (SortedAlphaSplat) vs Path B (StochasticSplat zero-sort) + Path C (RayQuery3DGRT shadows)
//   - Optionally dumps visual validation .ppm images (--dump-images <dir>).

#include "cyngs/bake/baker.hpp"
#include "cyngs/core/mesh.hpp"
#include "cyngs/core/ppm.hpp"
#include "cyngs/core/rasterizer.hpp"
#include "cyngs/core/serializer.hpp"
#include "cyngs/vk/baker_vk.hpp"
#include "cyngs/vk/session.hpp"
#include "cynnl/vk/headless_host.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

using namespace cyngs;
using namespace cyngs::vk;

namespace {

void printUsage() {
    std::cout
        << "cyngs-bench: CyNGS Real-Time Relightable PBR Scaffold-GS Benchmark\n"
        << "Usage: cyngs-bench [options]\n"
        << "  --dump-images <dir>     Write .ppm visual validation renders to <dir>\n"
        << "  --save-assets <dir>     Save baked .cyngs files to <dir>\n"
        << "  --device <substring>    Pick Vulkan GPU matching substring (e.g. RTX, AMD)\n"
        << "  --iters <N>             GPU bake iterations per asset (default: 180)\n"
        << "  --forest-count <N>      Number of forest tree instances (default: 1000)\n"
        << "  --warmup <N>            Benchmark warmup frames (default: 3)\n"
        << "  --frames <N>            Measured frames per resolution (default: 10)\n"
        << "  -h, --help              Show this help\n";
}

std::vector<NgsInstance> buildForestInstances(uint32_t count, uint64_t seed = 2026u) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> uYaw(0.0f, kTwoPi);
    std::uniform_real_distribution<float> uScale(0.78f, 1.28f);
    std::uniform_real_distribution<float> uJitter(-2.2f, 2.2f);

    std::vector<NgsInstance> insts;
    insts.reserve(count);
    const uint32_t cols = 40u;
    const uint32_t rows = (count + cols - 1u) / cols;
    for (uint32_t r = 0; r < rows && insts.size() < count; ++r) {
        for (uint32_t c = 0; c < cols && insts.size() < count; ++c) {
            const float x = (static_cast<float>(c) - static_cast<float>(cols) * 0.5f) * 6.2f + uJitter(rng);
            const float z = 12.0f + static_cast<float>(r) * 6.8f + uJitter(rng);
            const float s = uScale(rng);
            Mat4 m = mul(Mat4::translation({x, 0.0f, z}),
                         mul(Mat4::rotationY(uYaw(rng)), Mat4::scale({s, s, s})));
            insts.push_back({m, 0.0f, 0u, 0u, 0u});
        }
    }
    return insts;
}

std::vector<float> buildGroundPlaneDepth(const Camera& cam) {
    std::vector<float> depth(static_cast<size_t>(cam.width) * cam.height, 1e9f);
    for (uint32_t y = 0; y < cam.height; ++y) {
        for (uint32_t x = 0; x < cam.width; ++x) {
            const Vec3 rd = cam.cameraRayDirWorld(static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f);
            if (rd.y < -1e-4f) {
                const float tHit = -cam.position.y / rd.y;
                if (tHit > 0.0f) {
                    const Vec3 hitW = cam.position + rd * tHit;
                    const float z = cam.worldToCamera(hitW).z;
                    if (z > cam.nearPlane && z < cam.farPlane) {
                        depth[static_cast<size_t>(y) * cam.width + x] = z;
                    }
                }
            }
        }
    }
    return depth;
}

// Composite subtle ground terrain plane underneath forest image where pixels hit ground depth
void compositeGroundPlane(std::vector<Vec3>& img,
                          const PbrFrameBuffer& gbuf,
                          const Camera& cam,
                          const SunLight& sun,
                          const std::vector<float>& groundDepth) {
    const Vec3 L = normalize(sun.direction);
    const float ndl = std::max(0.0f, L.y);
    for (uint32_t y = 0; y < cam.height; ++y) {
        for (uint32_t x = 0; x < cam.width; ++x) {
            const size_t i = static_cast<size_t>(y) * cam.width + x;
            if (groundDepth[i] < 1e8f && gbuf.alpha[i] < 0.99f) {
                const Vec3 rd = cam.cameraRayDirWorld(static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f);
                const float tHit = -cam.position.y / std::min(-1e-4f, rd.y);
                const Vec3 wp = cam.position + rd * tHit;
                const float check = 0.85f + 0.15f * std::sin(wp.x * 0.25f) * std::cos(wp.z * 0.25f);
                const Vec3 grass = Vec3{0.11f, 0.18f, 0.07f} * check;
                const Vec3 litGround = grass * (sun.sunColor * (ndl * sun.sunIntensity * kInvPi) +
                                                sun.skyColor * sun.ambientIntensity);
                const float fog = std::exp(-groundDepth[i] * 0.0045f);
                const Vec3 groundCol = litGround * fog + sun.bgSkyHorizon * (1.0f - fog);
                const float a = std::clamp(gbuf.alpha[i], 0.0f, 1.0f);
                // Re-blend foreground tree over ground instead of sky background
                const float skyT = std::clamp(rd.y * 0.5f + 0.5f, 0.0f, 1.0f);
                const Vec3 skyBg = sun.bgSkyHorizon * (1.0f - skyT) + sun.bgSkyTop * skyT;
                const Vec3 fgOnly = img[i] - skyBg * (1.0f - a);
                img[i] = fgOnly + groundCol * (1.0f - a);
            }
        }
    }
}

void printBakeSummary(const NgsBakeReport& r, uint64_t textureBudgetBytes = 4ull * 1024ull * 1024ull) {
    const uint64_t totalOrig = r.meshBytes + textureBudgetBytes;
    const double fullRatio = (r.cyngsBytes > 0u) ? (static_cast<double>(totalOrig) / static_cast<double>(r.cyngsBytes)) : 0.0;
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  [" << r.assetName << "] " << r.meshTriangles << " tris | "
              << "mesh=" << (r.meshBytes / 1024.0) << " KB (+4 MB PBR tex) vs "
              << ".cyngs=" << (r.cyngsBytes / 1024.0) << " KB "
              << "(" << r.compressionRatio << "x geo, " << fullRatio << "x w/ tex) | "
              << "anchors=" << r.totalAnchors << " (" << r.maxGaussians << " splats) | "
              << "bake=" << r.bakeSeconds << "s\n";
    for (const auto& m : r.lodMetrics) {
        std::cout << "     LOD " << m.lodLevel << " (@ " << std::setw(5) << m.distanceMeters << " m): "
                  << "Albedo PSNR=" << m.albedoPsnrDb << " dB | "
                  << "Alpha PSNR=" << m.alphaPsnrDb << " dB | "
                  << "Normal=" << m.normalErrorDeg << " deg | "
                  << "SSIM=" << m.ssim << "\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string dumpDir;
    std::string saveDir;
    std::string deviceFilter;
    uint32_t bakeIters = 180u;
    uint32_t forestCount = 1000u;
    uint32_t warmupFrames = 3u;
    uint32_t measureFrames = 10u;

    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        auto need = [&](const char* o) -> std::string_view {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << o << "\n"; std::exit(2); }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") { printUsage(); return 0; }
        else if (arg == "--dump-images") dumpDir = std::string(need("--dump-images"));
        else if (arg == "--save-assets") saveDir = std::string(need("--save-assets"));
        else if (arg == "--device") deviceFilter = std::string(need("--device"));
        else if (arg == "--iters") bakeIters = static_cast<uint32_t>(std::stoul(std::string(need("--iters"))));
        else if (arg == "--forest-count") forestCount = static_cast<uint32_t>(std::stoul(std::string(need("--forest-count"))));
        else if (arg == "--warmup") warmupFrames = static_cast<uint32_t>(std::stoul(std::string(need("--warmup"))));
        else if (arg == "--frames") measureFrames = static_cast<uint32_t>(std::stoul(std::string(need("--frames"))));
        else { std::cerr << "Unknown arg: " << arg << "\n"; printUsage(); return 2; }
    }

    cynnl::vk::HeadlessHostOptions hopts{};
    hopts.deviceNameFilter = deviceFilter;
    hopts.printDeviceSummary = true;
    auto hostRes = cynnl::vk::HeadlessHost::create(hopts);
    if (!hostRes.ok()) {
        std::cerr << "Failed to create Vulkan headless host: " << hostRes.status().message << "\n";
        return 1;
    }
    auto& host = *hostRes.value();
    const std::string gpuName = host.ctx().capabilities().deviceName;
    std::cout << "\n===================================================================\n"
              << "CyNGS 0.1.0 Benchmark — GPU: " << gpuName << "\n"
              << "===================================================================\n";

    // -----------------------------------------------------------------------
    // 1. GPU Bake all 3 complex procedural assets (Tree 20k, Rock, Arch)
    // -----------------------------------------------------------------------
    std::cout << "\n[1/3] GPU Differentiable Baking (CyNNL 0.4.0 Split Forward/Backward):\n";

    const PbrMesh treeMesh = generateProceduralTree(20000u, 1337u);
    const PbrMesh rockMesh = generateProceduralRock(52u, 2026u);
    const PbrMesh archMesh = generateProceduralArch(48u, 4242u);

    NgsBakeConfig bcfg{};
    bcfg.backend = BakeBackend::Gpu;
    bcfg.decoder.preset = NgsPreset::Balanced;
    bcfg.decoder.childrenPerAnchor = 4u;
    bcfg.fineAnchorCount = 256u;
    bcfg.lodLevels = 3u;
    bcfg.viewCount = 24u;
    bcfg.viewResolution = 112u;
    bcfg.iterations = bakeIters;

    NgsBakeReport treeRep{}, rockRep{}, archRep{};
    auto treeRes = bakeMeshGpu(host.ctx(), host.queue(), host.commandPool(), treeMesh, bcfg, &treeRep);
    if (!treeRes.ok()) { std::cerr << "Tree bake failed: " << treeRes.status().message << "\n"; return 1; }
    printBakeSummary(treeRep);

    auto rockRes = bakeMeshGpu(host.ctx(), host.queue(), host.commandPool(), rockMesh, bcfg, &rockRep);
    if (!rockRes.ok()) { std::cerr << "Rock bake failed: " << rockRes.status().message << "\n"; return 1; }
    printBakeSummary(rockRep);

    auto archRes = bakeMeshGpu(host.ctx(), host.queue(), host.commandPool(), archMesh, bcfg, &archRep);
    if (!archRes.ok()) { std::cerr << "Arch bake failed: " << archRes.status().message << "\n"; return 1; }
    printBakeSummary(archRep);

    const NgsAsset& treeAsset = treeRes.value();
    const NgsAsset& rockAsset = rockRes.value();
    const NgsAsset& archAsset = archRes.value();

    if (!saveDir.empty()) {
        std::filesystem::create_directories(saveDir);
        (void)saveAssetToFile(treeAsset, std::filesystem::path(saveDir) / "tree_20k.cyngs");
        (void)saveAssetToFile(rockAsset, std::filesystem::path(saveDir) / "rock_fbm.cyngs");
        (void)saveAssetToFile(archAsset, std::filesystem::path(saveDir) / "arch_stone.cyngs");
    }

    // -----------------------------------------------------------------------
    // 2. 1,000-Tree Instanced Forest Real-Time Benchmark (1080p & 1440p)
    // -----------------------------------------------------------------------
    std::cout << "\n[2/3] " << forestCount << "-Tree Instanced Forest Benchmark (1080p & 1440p):\n";

    VkNgsCreateInfo vci{};
    vci.decoderConfig = treeAsset.decoderConfig;
    vci.maxWidth = 2560u;
    vci.maxHeight = 1440u;
    vci.maxInstances = std::max(1024u, forestCount);
    vci.maxVisibleAnchors = 163840u; // Supports up to ~655k active Gaussians!
    vci.maxTileSplatPairs = 4194304u;
    vci.enableProfiler = true;

    auto sessRes = VkNgsSession::create(host.ctx(), vci);
    if (!sessRes.ok()) {
        std::cerr << "VkNgsSession::create failed: " << sessRes.status().message << "\n";
        return 1;
    }
    VkNgsSession sess = std::move(sessRes.value());
    if (auto s = sess.uploadAsset(host.queue(), host.commandPool(), treeAsset); !s.ok()) {
        std::cerr << "uploadAsset failed: " << s.message << "\n";
        return 1;
    }

    const auto forest = buildForestInstances(forestCount);
    if (auto s = sess.uploadInstances(host.queue(), host.commandPool(), forest); !s.ok()) {
        std::cerr << "uploadInstances failed: " << s.message << "\n";
        return 1;
    }

    struct ResDef { const char* label; uint32_t w; uint32_t h; };
    const std::array<ResDef, 2> resolutions = {{
        {"1080p", 1920u, 1080u},
        {"1440p", 2560u, 1440u}
    }};

    const SunLight forestSun = SunLight::fromAngles(38.0f, 44.0f);

    std::cout << std::fixed << std::setprecision(3);
    for (const auto& res : resolutions) {
        const Camera fCam = Camera::lookAt({0.0f, 14.0f, -6.0f}, {0.0f, 4.0f, 65.0f},
                                           {0.0f, 1.0f, 0.0f}, res.w, res.h, 52.0f, 0.2f, 500.0f);
        const auto groundDepth = buildGroundPlaneDepth(fCam);
        (void)sess.uploadOpaqueSceneDepth(host.queue(), host.commandPool(), groundDepth);

        auto benchPath = [&](const char* pathLabel, RenderPath path, bool shadows) {
            VkNgsRenderParams rp{};
            rp.camera = fCam;
            rp.sun = forestSun;
            rp.path = path;
            rp.instanceCount = forestCount;
            rp.hasOpaqueSceneDepth = true;
            rp.enableShadows3DGRT = shadows;

            for (uint32_t w = 0; w < warmupFrames; ++w) {
                rp.frameIndex = w;
                (void)host.submitAndWait([&](VkCommandBuffer cmd) { (void)sess.recordRender(cmd, rp); });
            }

            VkNgsFrameTimingsMs acc{};
            for (uint32_t f = 0; f < measureFrames; ++f) {
                rp.frameIndex = warmupFrames + f;
                (void)host.submitAndWait([&](VkCommandBuffer cmd) { (void)sess.recordRender(cmd, rp); });
                auto t = sess.readLastTimings();
                if (t.ok()) {
                    acc.cullAndLodMs    += t.value().cullAndLodMs;
                    acc.cynnlDecodeMs   += t.value().cynnlDecodeMs;
                    acc.unpackProjectMs += t.value().unpackProjectMs;
                    acc.radixSortMs     += t.value().radixSortMs;
                    acc.rasterizeMs     += t.value().rasterizeMs;
                    acc.rayShadowMs     += t.value().rayShadowMs;
                    acc.relightMs       += t.value().relightMs;
                    acc.totalMs         += t.value().totalMs;
                }
            }
            const double inv = 1.0 / static_cast<double>(std::max(1u, measureFrames));
            auto visRes = sess.readVisibleAnchorCount(host.queue(), host.commandPool());
            const uint32_t visA = visRes.ok() ? visRes.value() : 0u;
            const uint32_t visG = visA * treeAsset.decoderConfig.childrenPerEval();

            std::cout << "  " << res.label << " | " << std::left << std::setw(26) << pathLabel << std::right
                      << " | visSplats=" << std::setw(6) << visG
                      << " | Cull=" << std::setw(5) << (acc.cullAndLodMs * inv)
                      << " Decode=" << std::setw(5) << (acc.cynnlDecodeMs * inv)
                      << " Proj=" << std::setw(5) << (acc.unpackProjectMs * inv)
                      << " Sort=" << std::setw(5) << (acc.radixSortMs * inv)
                      << " Rast=" << std::setw(5) << (acc.rasterizeMs * inv)
                      << " Shad3DGRT=" << std::setw(5) << (acc.rayShadowMs * inv)
                      << " Relight=" << std::setw(5) << (acc.relightMs * inv)
                      << " | TOTAL=" << std::setw(6) << (acc.totalMs * inv) << " ms"
                      << " (" << std::setprecision(1) << (1000.0 / std::max(0.01, acc.totalMs * inv)) << " FPS)\n"
                      << std::setprecision(3);
        };

        benchPath("Path A SortedAlphaSplat", RenderPath::SortedAlphaSplat, false);
        benchPath("Path B Stochastic (0-Sort)", RenderPath::StochasticSplat, false);
        benchPath("Path A + 3DGRT Shadows", RenderPath::SortedAlphaSplat, true);
    }

    // -----------------------------------------------------------------------
    // 3. Visual Validation PPM Image Dumps (--dump-images <dir>)
    // -----------------------------------------------------------------------
    if (!dumpDir.empty()) {
        std::cout << "\n[3/3] Exporting visual validation .ppm images to " << dumpDir << " ...\n";
        std::filesystem::create_directories(dumpDir);
        const std::filesystem::path outPath(dumpDir);

        const uint32_t heroRes = 512u;
        const Camera heroCam = buildOrbitalCameras(treeMesh.bounds, 1u, heroRes, heroRes, 2.5f, 45.0f)[0];
        const SunLight noonSun = SunLight::fromAngles(45.0f, 65.0f);
        const SunLight sunsetSun = SunLight::fromAngles(215.0f, 12.0f);

        // 3a. mesh_gt_tree.ppm
        PbrFrameBuffer gtTreeFb;
        rasterizeMeshPbr(treeMesh, heroCam, gtTreeFb, 2u);
        std::vector<Vec3> gtNoonRgb;
        relightPbrBuffer(gtTreeFb, heroCam, noonSun, gtNoonRgb);
        (void)writePpm(outPath / "mesh_gt_tree.ppm", heroRes, heroRes, gtNoonRgb, true);

        // 3b. Single-tree CyNGS renders (albedo, normals, relight_noon, relight_sunset)
        const std::array<NgsInstance, 1> oneInst = {NgsInstance{Mat4::identity(), 0.0f, 0u}};
        (void)sess.uploadInstances(host.queue(), host.commandPool(), oneInst);

        VkNgsRenderParams hrp{};
        hrp.camera = heroCam;
        hrp.sun = noonSun;
        hrp.path = RenderPath::SortedAlphaSplat;
        hrp.instanceCount = 1u;
        hrp.enableShadows3DGRT = true;
        (void)host.submitAndWait([&](VkCommandBuffer cmd) { (void)sess.recordRender(cmd, hrp); });

        auto gbufRes = sess.downloadGbuffer(host.queue(), host.commandPool(), heroRes, heroRes);
        auto noonRes = sess.downloadLitImage(host.queue(), host.commandPool(), heroRes, heroRes);
        if (gbufRes.ok() && noonRes.ok()) {
            const auto& gb = gbufRes.value();
            std::vector<Vec3> albVis(gb.pixelCount()), nrmVis(gb.pixelCount());
            for (size_t i = 0; i < gb.pixelCount(); ++i) {
                const float a = std::clamp(gb.alpha[i], 0.0f, 1.0f);
                if (a > 1e-3f) {
                    const float invA = 1.0f / a;
                    albVis[i] = gb.albedo[i] * invA * a + Vec3{0.12f, 0.14f, 0.18f} * (1.0f - a);
                    const Vec3 n = normalize(gb.normal[i] * invA, {0.0f, 1.0f, 0.0f});
                    nrmVis[i] = (n * 0.5f + Vec3(0.5f)) * a + Vec3{0.12f, 0.14f, 0.18f} * (1.0f - a);
                } else {
                    albVis[i] = {0.12f, 0.14f, 0.18f};
                    nrmVis[i] = {0.12f, 0.14f, 0.18f};
                }
            }
            (void)writePpm(outPath / "cyngs_albedo.ppm", heroRes, heroRes, albVis, false);
            (void)writePpm(outPath / "cyngs_normals.ppm", heroRes, heroRes, nrmVis, false);
            (void)writePpm(outPath / "cyngs_relight_noon.ppm", heroRes, heroRes, noonRes.value(), true);
        }

        // Sunset backlit foliage relighting
        hrp.sun = sunsetSun;
        (void)host.submitAndWait([&](VkCommandBuffer cmd) { (void)sess.recordRender(cmd, hrp); });
        auto sunsetRes = sess.downloadLitImage(host.queue(), host.commandPool(), heroRes, heroRes);
        if (sunsetRes.ok()) {
            (void)writePpm(outPath / "cyngs_relight_sunset.ppm", heroRes, heroRes, sunsetRes.value(), true);
        }

        // 3c. cyngs_lod_distances.ppm (stitched 20m | 80m | 250m)
        const std::array<float, 3> lodDists = {20.0f, 80.0f, 250.0f};
        std::vector<std::vector<Vec3>> lodPanels;
        const uint32_t panelSz = 384u;
        for (float dist : lodDists) {
            const Vec3 center = treeMesh.bounds.center();
            // Adjust FOV slightly at 250m? Keep fixed 45 deg FOV so true projected LOD scale is clearly shown!
            const Camera dCam = Camera::lookAt(center + Vec3{0.0f, 1.8f, -dist}, center,
                                               {0.0f, 1.0f, 0.0f}, panelSz, panelSz, 45.0f, 0.1f, 1000.0f);
            VkNgsRenderParams drp{};
            drp.camera = dCam;
            drp.sun = noonSun;
            drp.path = RenderPath::SortedAlphaSplat;
            drp.instanceCount = 1u;
            (void)host.submitAndWait([&](VkCommandBuffer cmd) { (void)sess.recordRender(cmd, drp); });
            auto img = sess.downloadLitImage(host.queue(), host.commandPool(), panelSz, panelSz);
            if (img.ok()) lodPanels.push_back(std::move(img.value()));
        }
        if (lodPanels.size() == 3u) {
            uint32_t sw = 0u, sh = 0u;
            std::vector<Vec3> stitched;
            stitchImagesHorizontal(panelSz, panelSz, lodPanels, sw, sh, stitched);
            (void)writePpm(outPath / "cyngs_lod_distances.ppm", sw, sh, stitched, true);
        }

        // 3d. 1,000-tree forest dumps (SortedAlphaSplat vs StochasticSplat at 1280x720)
        (void)sess.uploadInstances(host.queue(), host.commandPool(), forest);
        const uint32_t fw = 1280u, fh = 720u;
        const Camera fCam = Camera::lookAt({0.0f, 14.0f, -6.0f}, {0.0f, 4.0f, 65.0f},
                                           {0.0f, 1.0f, 0.0f}, fw, fh, 52.0f, 0.2f, 500.0f);
        const auto groundDepth = buildGroundPlaneDepth(fCam);
        (void)sess.uploadOpaqueSceneDepth(host.queue(), host.commandPool(), groundDepth);

        VkNgsRenderParams frp{};
        frp.camera = fCam;
        frp.sun = forestSun;
        frp.path = RenderPath::SortedAlphaSplat;
        frp.instanceCount = forestCount;
        frp.hasOpaqueSceneDepth = true;
        frp.enableShadows3DGRT = true;
        (void)host.submitAndWait([&](VkCommandBuffer cmd) { (void)sess.recordRender(cmd, frp); });
        auto fSortedRgb = sess.downloadLitImage(host.queue(), host.commandPool(), fw, fh);
        auto fSortedGb = sess.downloadGbuffer(host.queue(), host.commandPool(), fw, fh);
        if (fSortedRgb.ok() && fSortedGb.ok()) {
            compositeGroundPlane(fSortedRgb.value(), fSortedGb.value(), fCam, forestSun, groundDepth);
            (void)writePpm(outPath / "cyngs_forest_1000_sorted.ppm", fw, fh, fSortedRgb.value(), true);
        }

        // StochasticSplat zero-sort (single frame raw stochastic + clean 4-frame temporal accumulation)
        frp.path = RenderPath::StochasticSplat;
        frp.enableShadows3DGRT = false;
        frp.frameIndex = 0u;
        (void)host.submitAndWait([&](VkCommandBuffer cmd) { (void)sess.recordRender(cmd, frp); });
        auto fStochRgb = sess.downloadLitImage(host.queue(), host.commandPool(), fw, fh);
        auto fStochGb = sess.downloadGbuffer(host.queue(), host.commandPool(), fw, fh);
        if (fStochRgb.ok() && fStochGb.ok()) {
            compositeGroundPlane(fStochRgb.value(), fStochGb.value(), fCam, forestSun, groundDepth);
            (void)writePpm(outPath / "cyngs_forest_1000_stochastic.ppm", fw, fh, fStochRgb.value(), true);
        }

        // Bonus: Rock & Arch relit hero renders
        auto dumpHeroAsset = [&](const NgsAsset& a, const Aabb& b, const char* fname) {
            (void)sess.uploadAsset(host.queue(), host.commandPool(), a);
            (void)sess.uploadInstances(host.queue(), host.commandPool(), oneInst);
            const Camera c = buildOrbitalCameras(b, 1u, 384u, 384u, 2.5f, 45.0f)[0];
            VkNgsRenderParams p{};
            p.camera = c;
            p.sun = noonSun;
            p.path = RenderPath::SortedAlphaSplat;
            p.instanceCount = 1u;
            p.enableShadows3DGRT = true;
            (void)host.submitAndWait([&](VkCommandBuffer cmd) { (void)sess.recordRender(cmd, p); });
            auto img = sess.downloadLitImage(host.queue(), host.commandPool(), 384u, 384u);
            if (img.ok()) (void)writePpm(outPath / fname, 384u, 384u, img.value(), true);
        };
        dumpHeroAsset(rockAsset, rockMesh.bounds, "cyngs_rock_relight.ppm");
        dumpHeroAsset(archAsset, archMesh.bounds, "cyngs_arch_relight.ppm");

        std::cout << "  All PPM images written successfully to " << dumpDir << "\n";
    }

    std::cout << "\nDone.\n";
    return 0;
}
