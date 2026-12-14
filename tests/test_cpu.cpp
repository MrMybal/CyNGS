// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "cyngs/bake/baker.hpp"
#include "cyngs/core/asset.hpp"
#include "cyngs/core/config.hpp"
#include "cyngs/core/cpu_session.hpp"
#include "cyngs/core/ewa.hpp"
#include "cyngs/core/mesh.hpp"
#include "cyngs/core/ppm.hpp"
#include "cyngs/core/rasterizer.hpp"
#include "cyngs/core/ray.hpp"
#include "cyngs/core/serializer.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace cyngs;

TEST_CASE("CyNGS .cyngs serialization and CRC32 integrity") {
    PbrMesh miniTree = generateProceduralTree(4000u, 101u);
    NgsBakeConfig cfg{};
    cfg.fineAnchorCount = 64u;
    cfg.lodLevels = 3u;
    cfg.decoder.preset = NgsPreset::Tiny;
    cfg.decoder.childrenPerAnchor = 4u;

    auto assetRes = initializeAssetFromMesh(miniTree, cfg);
    REQUIRE(assetRes.ok());
    const NgsAsset& orig = assetRes.value();

    auto bytesRes = serializeAsset(orig);
    REQUIRE(bytesRes.ok());
    const auto& bytes = bytesRes.value();
    CHECK(bytes.size() < 40u * 1024u); // Compact (< 40 KB!)

    auto loadRes = deserializeAsset(bytes);
    REQUIRE(loadRes.ok());
    const NgsAsset& loaded = loadRes.value();
    CHECK(loaded.name == orig.name);
    CHECK(loaded.totalAnchorCount() == orig.totalAnchorCount());
    CHECK(loaded.lodLevels.size() == orig.lodLevels.size());
    CHECK(loaded.decoderConfig.preset == NgsPreset::Tiny);
    for (size_t i = 0; i < orig.anchors.size(); ++i) {
        CHECK(loaded.anchors[i].position.x == doctest::Approx(orig.anchors[i].position.x).epsilon(1e-5f));
        CHECK(loaded.anchors[i].baseScale.x == doctest::Approx(orig.anchors[i].baseScale.x).epsilon(2e-3f));
        CHECK(loaded.anchors[i].features[0] == doctest::Approx(orig.anchors[i].features[0]).epsilon(5e-3f));
    }

    // Corrupt header byte -> must detect ChecksumMismatch
    {
        auto corrupted = bytes;
        corrupted[12] ^= 0xFFu;
        auto bad = deserializeAsset(corrupted);
        CHECK(!bad.ok());
        CHECK(bad.status().code == StatusCode::ChecksumMismatch);
    }
    // Corrupt payload byte -> must detect ChecksumMismatch
    {
        auto corrupted = bytes;
        corrupted[corrupted.size() - 17u] ^= 0x55u;
        auto bad = deserializeAsset(corrupted);
        CHECK(!bad.ok());
        CHECK(bad.status().code == StatusCode::ChecksumMismatch);
    }

    // Test Int8x16 quantized anchor feature mode & Balanced preset
    cfg.decoder.preset = NgsPreset::Balanced;
    cfg.decoder.featureQuant = FeatureQuantMode::Int8x16;
    auto assetQ = initializeAssetFromMesh(miniTree, cfg);
    REQUIRE(assetQ.ok());
    auto qBytes = serializeAsset(assetQ.value());
    REQUIRE(qBytes.ok());
    auto qLoaded = deserializeAsset(qBytes.value());
    REQUIRE(qLoaded.ok());
    CHECK(qLoaded.value().decoderConfig.featureQuant == FeatureQuantMode::Int8x16);
}

TEST_CASE("CyNGS EWA projection and Mip-Splatting anti-aliasing exactness") {
    Camera cam = Camera::lookAt({0.0f, 0.0f, -10.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 256u, 256u, 50.0f);

    NgsGaussian g{};
    g.position = {0.0f, 0.0f, 0.0f};
    g.scale = {0.25f, 0.25f, 0.25f};
    g.rotation = {0.0f, 0.0f, 0.0f, 1.0f};
    g.opacity = 0.8f;

    const float sPxSq = 0.3f;
    ProjectedGaussian proj{};
    REQUIRE(projectGaussianEwa(g, 0u, cam, sPxSq, proj));

    // Expected projected variance of an isotropic sphere at z = 10: sigma_2d = fx * scale / z
    const float expectedSigma = cam.fx * 0.25f / 10.0f;
    const float expectedVarRaw = expectedSigma * expectedSigma;
    CHECK(proj.mean2D.x == doctest::Approx(128.0f).epsilon(1e-4f));
    CHECK(proj.mean2D.y == doctest::Approx(128.0f).epsilon(1e-4f));
    CHECK(proj.covRaw00 == doctest::Approx(expectedVarRaw).epsilon(1e-3f));
    CHECK(proj.covRaw11 == doctest::Approx(expectedVarRaw).epsilon(1e-3f));
    CHECK(proj.covRaw01 == doctest::Approx(0.0f).epsilon(1e-5f));

    // Verify sigma_eff = sqrt(sigma^2 + s_px^2) via inverse conic
    const float effVar = 1.0f / proj.conic00;
    CHECK(std::sqrt(effVar) == doctest::Approx(std::sqrt(expectedVarRaw + sPxSq)).epsilon(1e-4f));

    // Sub-pixel leaf at 250 meters: raw variance << s_px^2 -> opacity smoothly attenuated, footprint >= s_px!
    Camera farCam = Camera::lookAt({0.0f, 0.0f, -250.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 256u, 256u, 50.0f);
    NgsGaussian tinyLeaf = g;
    tinyLeaf.scale = {0.08f, 0.08f, 0.08f};
    ProjectedGaussian farProj{};
    REQUIRE(projectGaussianEwa(tinyLeaf, 0u, farCam, sPxSq, farProj));
    const float farEffSigma = std::sqrt(1.0f / farProj.conic00);
    CHECK(farEffSigma >= std::sqrt(sPxSq) - 1e-4f);
    CHECK(farProj.mipCompensation < 0.25f);
    CHECK(farProj.opacityEff < tinyLeaf.opacity * 0.25f);
}

TEST_CASE("CyNGS Differentiable EWA + Mip-Splatting Rasterizer Finite-Diff Gradient Check") {
    Camera cam = Camera::lookAt({0.2f, 0.3f, -4.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 24u, 24u, 50.0f);

    // 4 overlapping anisotropic rotated 3D Gaussians exercising full alpha-blending + Mip-Splatting chain
    std::vector<NgsGaussian> gs(4);
    gs[0] = {{ -0.35f,  0.15f, -0.20f}, {0.32f, 0.18f, 0.24f}, normalizeQuat({0.2f, -0.3f, 0.1f, 0.9f}),
             0.72f, {0.20f, 0.65f, 0.18f}, normalize({ 0.4f, 0.8f, -0.3f}), 0.45f, 0.55f};
    gs[1] = {{  0.22f, -0.10f,  0.10f}, {0.25f, 0.35f, 0.20f}, normalizeQuat({-0.1f, 0.25f, 0.3f, 0.85f}),
             0.64f, {0.75f, 0.32f, 0.15f}, normalize({-0.3f, 0.6f, -0.5f}), 0.62f, 0.25f};
    gs[2] = {{  0.00f,  0.05f,  0.35f}, {0.40f, 0.28f, 0.22f}, normalizeQuat({0.15f, 0.1f, -0.25f, 0.92f}),
             0.58f, {0.30f, 0.40f, 0.80f}, normalize({ 0.1f, 0.3f, -0.9f}), 0.30f, 0.40f};
    gs[3] = {{ -0.10f, -0.25f, -0.05f}, {0.22f, 0.22f, 0.30f}, normalizeQuat({-0.2f, -0.1f, 0.2f, 0.9f}),
             0.50f, {0.55f, 0.55f, 0.25f}, normalize({ 0.2f, -0.4f, -0.8f}), 0.78f, 0.10f};

    // Synthetic non-trivial target PBR buffer
    PbrFrameBuffer target;
    target.resize(cam.width, cam.height);
    for (uint32_t y = 0; y < cam.height; ++y) {
        for (uint32_t x = 0; x < cam.width; ++x) {
            const size_t i = static_cast<size_t>(y) * cam.width + x;
            const float u = static_cast<float>(x) / static_cast<float>(cam.width);
            const float v = static_cast<float>(y) / static_cast<float>(cam.height);
            target.albedo[i] = {0.2f + 0.5f * u, 0.3f + 0.4f * v, 0.4f};
            target.normal[i] = normalize({u - 0.5f, 0.6f, -0.5f});
            target.roughness[i] = 0.3f + 0.4f * u;
            target.translucency[i] = 0.2f + 0.3f * v;
            target.alpha[i] = (u > 0.2f && u < 0.8f && v > 0.2f && v < 0.8f) ? 0.85f : 0.1f;
        }
    }

    RasterLossWeights w{};
    w.albedoL1 = 1.0f;
    w.albedoSsim = 0.25f;
    w.normalL1 = 0.6f;
    w.roughnessL1 = 0.3f;
    w.translucencyL1 = 0.2f;
    w.alphaL1 = 1.0f;
    w.scaleReg = 0.05f;
    w.maxAnisotropy = 1.4f; // Actively exercise scale regularization gradient too!

    const auto chk = verifyRasterizerGradientsFiniteDiff(gs, cam, 0.3f, target, w, 5e-4f, 1.5e-2f);
    INFO("pos=" << chk.maxRelErrorPos << " scale=" << chk.maxRelErrorScale
         << " rot=" << chk.maxRelErrorRot << " op=" << chk.maxRelErrorOpacity
         << " alb=" << chk.maxRelErrorAlbedo << " nrm=" << chk.maxRelErrorNormal
         << " rgh=" << chk.maxRelErrorRoughness << " trn=" << chk.maxRelErrorTranslucency);
    CHECK(chk.maxRelErrorPos < 1.5e-2f);
    CHECK(chk.maxRelErrorScale < 1.5e-2f);
    CHECK(chk.maxRelErrorRot < 1.5e-2f);
    CHECK(chk.maxRelErrorOpacity < 1.5e-2f);
    CHECK(chk.maxRelErrorAlbedo < 1.5e-2f);
    CHECK(chk.maxRelErrorNormal < 1.5e-2f);
    CHECK(chk.maxRelErrorRoughness < 1.5e-2f);
    CHECK(chk.maxRelErrorTranslucency < 1.5e-2f);
    CHECK(chk.passed);
}

TEST_CASE("CyNGS unpackChildGaussianBackward Finite-Diff Gradient Check") {
    NgsDecoderConfig cfg{};
    NgsAnchor anchor{};
    anchor.position = {0.3f, -0.5f, 0.2f};
    anchor.baseScale = {0.25f, 0.35f, 0.20f};

    std::array<float, kChildFloatsPbr> raw = {
        0.2f, -0.4f, 0.15f,   // offset
        -0.3f, 0.25f, -0.1f,  // logScale
        0.1f, -0.2f, 0.15f, 0.3f, // rot
        0.4f,                 // opacity
        -0.2f, 0.5f, -0.1f,   // albedo
        0.3f, 0.6f, -0.2f,    // normal
        0.1f, -0.3f           // rough, trans
    };
    const float lodFade = 0.85f;
    const Vec3 viewDir{0.0f, 0.0f, 1.0f};

    NgsGaussianGrad dG{};
    dG.position = {0.7f, -0.4f, 0.3f};
    dG.scale = {-0.5f, 0.8f, 0.2f};
    dG.rotation = {0.2f, -0.3f, 0.5f, -0.1f};
    dG.opacity = 0.9f;
    dG.albedo = {0.4f, -0.6f, 0.3f};
    dG.normal = {-0.3f, 0.5f, 0.7f};
    dG.roughness = -0.4f;
    dG.translucency = 0.6f;

    auto evalDot = [&]() -> double {
        NgsGaussian g{};
        unpackChildGaussian(anchor, cfg, raw, viewDir, lodFade, g);
        return static_cast<double>(g.position.x) * dG.position.x +
               static_cast<double>(g.position.y) * dG.position.y +
               static_cast<double>(g.position.z) * dG.position.z +
               static_cast<double>(g.scale.x) * dG.scale.x +
               static_cast<double>(g.scale.y) * dG.scale.y +
               static_cast<double>(g.scale.z) * dG.scale.z +
               static_cast<double>(g.rotation.x) * dG.rotation.x +
               static_cast<double>(g.rotation.y) * dG.rotation.y +
               static_cast<double>(g.rotation.z) * dG.rotation.z +
               static_cast<double>(g.rotation.w) * dG.rotation.w +
               static_cast<double>(g.opacity) * dG.opacity +
               static_cast<double>(g.albedo.x) * dG.albedo.x +
               static_cast<double>(g.albedo.y) * dG.albedo.y +
               static_cast<double>(g.albedo.z) * dG.albedo.z +
               static_cast<double>(g.normal.x) * dG.normal.x +
               static_cast<double>(g.normal.y) * dG.normal.y +
               static_cast<double>(g.normal.z) * dG.normal.z +
               static_cast<double>(g.roughness) * dG.roughness +
               static_cast<double>(g.translucency) * dG.translucency;
    };

    std::array<float, kChildFloatsPbr> dRaw{};
    Vec3 dPos{}, dScale{};
    unpackChildGaussianBackward(anchor, cfg, raw, lodFade, dG, dRaw, dPos, dScale);

    const float eps = 5e-4f;
    for (size_t i = 0; i < raw.size(); ++i) {
        const float orig = raw[i];
        raw[i] = orig + eps;
        const double p = evalDot();
        raw[i] = orig - eps;
        const double m = evalDot();
        raw[i] = orig;
        const float num = static_cast<float>((p - m) / (2.0 * eps));
        const float rel = std::abs(num - dRaw[i]) / std::max({1e-4f, std::abs(num), std::abs(dRaw[i])});
        CHECK(rel < 1e-2f);
    }
    for (uint32_t k = 0; k < 3u; ++k) {
        const float op = anchor.position[k];
        anchor.position[k] = op + eps;
        const double pp = evalDot();
        anchor.position[k] = op - eps;
        const double pm = evalDot();
        anchor.position[k] = op;
        CHECK(std::abs(static_cast<float>((pp - pm) / (2.0 * eps)) - dPos[k]) < 1e-3f);

        const float os = anchor.baseScale[k];
        anchor.baseScale[k] = os + eps;
        const double sp = evalDot();
        anchor.baseScale[k] = os - eps;
        const double sm = evalDot();
        anchor.baseScale[k] = os;
        CHECK(std::abs(static_cast<float>((sp - sm) / (2.0 * eps)) - dScale[k]) < 1e-3f);
    }
}

TEST_CASE("CyNGS 3DGRT Analytical Ray-Ellipsoid Maximum Response & Proxies") {
    NgsGaussian g{};
    g.position = {1.0f, 2.0f, 5.0f};
    g.scale = {0.5f, 0.25f, 1.0f};
    g.rotation = normalizeQuat({0.0f, 0.3826834f, 0.0f, 0.9238795f}); // 45 deg around Y
    g.opacity = 0.9f;
    g.albedo = {0.2f, 0.7f, 0.2f};
    g.normal = {0.0f, 1.0f, 0.0f};

    // Ray passing straight through center -> tMax = 5.0, mahalanobisSq = 0, alpha = 0.9
    Ray centerRay{};
    centerRay.origin = {1.0f, 2.0f, 0.0f};
    centerRay.dir = {0.0f, 0.0f, 1.0f};
    const auto evCenter = evalRayGaussian(centerRay, g);
    REQUIRE(evCenter.hit);
    CHECK(evCenter.tMaxResponse == doctest::Approx(5.0f).epsilon(1e-4f));
    CHECK(evCenter.mahalanobisSq == doctest::Approx(0.0f).epsilon(1e-5f));
    CHECK(evCenter.response == doctest::Approx(1.0f).epsilon(1e-5f));
    CHECK(evCenter.alpha == doctest::Approx(0.9f).epsilon(1e-5f));

    // Ray offset along +Y by 1 sigma (0.25m) -> mahalanobisSq = 1.0, response = exp(-0.5)
    Ray offRay = centerRay;
    offRay.origin.y += 0.25f;
    const auto evOff = evalRayGaussian(offRay, g);
    REQUIRE(evOff.hit);
    CHECK(evOff.mahalanobisSq == doctest::Approx(1.0f).epsilon(1e-4f));
    CHECK(evOff.response == doctest::Approx(std::exp(-0.5f)).epsilon(1e-4f));

    // Tight AABB & icosahedron proxy generation
    std::vector<NgsGaussian> gs = {g};
    std::vector<Aabb> aabbs;
    generateGaussianAabbs(gs, aabbs);
    REQUIRE(aabbs.size() == 1u);
    CHECK(aabbs[0].valid());

    ProxyMesh proxy;
    generateIcosahedronProxies(gs, proxy);
    CHECK(proxy.positions.size() == 12u);
    CHECK(proxy.indices.size() == 60u);
    CHECK(proxy.gaussianIds.size() == 20u);

    // Shadow transmittance along two stacked Gaussians: T = (1 - 0.9) * (1 - 0.5) = 0.05
    NgsGaussian g2 = g;
    g2.position.z = 7.0f;
    g2.opacity = 0.5f;
    gs.push_back(g2);
    generateGaussianAabbs(gs, aabbs);
    const auto shadow = traceRayGaussiansCpu(centerRay, gs, aabbs, true);
    REQUIRE(shadow.hit);
    CHECK(shadow.transmittance == doctest::Approx(0.05f).epsilon(1e-4f));
}

TEST_CASE("CyNGS Procedural Assets (20k Tree, Rock, Arch) and MIT .obj loader") {
    const PbrMesh tree = generateProceduralTree(20000u);
    CHECK(tree.triangleCount() >= 18000u);
    CHECK(tree.triangleCount() <= 24000u);
    CHECK(tree.bounds.valid());

    const PbrMesh rock = generateProceduralRock(40u);
    CHECK(rock.triangleCount() > 15000u);
    CHECK(rock.bounds.valid());

    const PbrMesh arch = generateProceduralArch(36u);
    CHECK(arch.triangleCount() > 1500u);
    CHECK(arch.bounds.valid());

    // Write a tiny temporary .obj and verify clean-room parser
    const auto tmpObj = std::filesystem::temp_directory_path() / "cyngs_unit_test.obj";
    {
        std::ofstream f(tmpObj);
        f << "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
          << "vn 0 0 1\n"
          << "f 1//1 2//1 3//1 4//1\n";
    }
    auto objRes = loadObjMesh(tmpObj);
    std::filesystem::remove(tmpObj);
    REQUIRE(objRes.ok());
    CHECK(objRes.value().triangleCount() == 2u);
}

TEST_CASE("CyNGS CPU Differentiable Baking of Mini-Tree + Relighting + StochasticSplat + Early-Z") {
    const PbrMesh miniTree = generateProceduralTree(5000u, 2026u);

    NgsBakeConfig cfg{};
    cfg.backend = BakeBackend::Cpu;
    cfg.decoder.preset = NgsPreset::Tiny;
    cfg.decoder.childrenPerAnchor = 4u;
    cfg.fineAnchorCount = 64u;
    cfg.lodLevels = 2u;
    cfg.viewCount = 12u;
    cfg.viewResolution = 48u;
    cfg.iterations = 40u;
    cfg.viewsPerStep = 2u;

    NgsBakeReport report{};
    auto bakeRes = bakeMeshCpu(miniTree, cfg, &report);
    REQUIRE(bakeRes.ok());
    const NgsAsset& asset = bakeRes.value();

    INFO("CPU Mini-Tree Bake: size=" << (report.cyngsBytes / 1024.0) << " KB, loss "
         << report.initialLoss << " -> " << report.finalLoss
         << ", LOD0 Albedo PSNR=" << (report.lodMetrics.empty() ? 0.0f : report.lodMetrics[0].albedoPsnrDb)
         << " dB, Alpha PSNR=" << (report.lodMetrics.empty() ? 0.0f : report.lodMetrics[0].alphaPsnrDb) << " dB");

    CHECK(report.cyngsBytes > 0u);
    CHECK(report.cyngsBytes < 50u * 1024u);
    CHECK(report.finalLoss < report.initialLoss);
    REQUIRE(!report.lodMetrics.empty());
    CHECK(report.lodMetrics[0].albedoPsnrDb > 17.0f);
    CHECK(report.lodMetrics[0].alphaPsnrDb > 13.0f);

    // Verify CpuNgsSession: SortedAlphaSplat, Early-Z occlusion, StochasticSplat, and 360-deg relighting
    CpuNgsSession session;
    auto idRes = session.addAsset(asset);
    REQUIRE(idRes.ok());

    const auto cam = buildOrbitalCameras(miniTree.bounds, 1u, 64u, 64u, 2.6f)[0];
    const std::array<NgsInstance, 1> insts = {NgsInstance{Mat4::identity(), 0.0f, idRes.value()}};

    PbrFrameBuffer sortedFb, occludedFb, stochFb;
    CpuRenderStats stats{};
    REQUIRE(session.renderGbuffer(insts, cam, RenderPath::SortedAlphaSplat, 0u, sortedFb, {}, &stats).ok());
    CHECK(stats.visibleInstances == 1u);
    CHECK(stats.decodedGaussians > 0u);

    // Early-Z test: place opaque wall right in front of camera (z = 0.5m) -> tree must be 100% occluded
    std::vector<float> nearWall(sortedFb.pixelCount(), 0.5f);
    REQUIRE(session.renderGbuffer(insts, cam, RenderPath::SortedAlphaSplat, 0u, occludedFb, nearWall).ok());
    float maxAlphaOccluded = 0.0f;
    for (float a : occludedFb.alpha) maxAlphaOccluded = std::max(maxAlphaOccluded, a);
    CHECK(maxAlphaOccluded < 1e-4f);

    // StochasticSplat zero-sort test
    REQUIRE(session.renderGbuffer(insts, cam, RenderPath::StochasticSplat, 0u, stochFb).ok());
    uint32_t stochHits = 0u;
    for (float a : stochFb.alpha) if (a > 0.5f) ++stochHits;
    CHECK(stochHits > 50u);

    // Dynamic PBR relighting: noon vs sunset must produce distinct physically lit images
    std::vector<Vec3> noonRgb, sunsetRgb;
    relightPbrBuffer(sortedFb, cam, SunLight::fromAngles(45.0f, 65.0f), noonRgb);
    relightPbrBuffer(sortedFb, cam, SunLight::fromAngles(225.0f, 12.0f), sunsetRgb);
    double diff = 0.0;
    for (size_t i = 0; i < noonRgb.size(); ++i) {
        diff += std::abs(noonRgb[i].x - sunsetRgb[i].x) +
                std::abs(noonRgb[i].y - sunsetRgb[i].y) +
                std::abs(noonRgb[i].z - sunsetRgb[i].z);
    }
    CHECK(diff / static_cast<double>(noonRgb.size()) > 0.05);
}
