// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#include "cyngs/core/cpu_session.hpp"
#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>

namespace cyngs {

namespace {

// Tests whether a world-space sphere (center, radius) intersects the camera frustum.
bool isSphereInFrustum(const Camera& cam, const Vec3& worldCenter, float radius, float& outCamZ) noexcept {
    const Vec3 c = cam.worldToCamera(worldCenter);
    outCamZ = c.z;
    if (c.z + radius < cam.nearPlane || c.z - radius > cam.farPlane) {
        return false;
    }
    const float zTest = std::max(cam.nearPlane, c.z);
    const float halfW = (cam.cx / cam.fx) * zTest;
    const float halfH = (cam.cy / cam.fy) * zTest;
    // Conservative sphere-plane margin (1.15x guard)
    const float marginX = radius * std::sqrt(1.0f + (cam.cx / cam.fx) * (cam.cx / cam.fx)) * 1.05f;
    const float marginY = radius * std::sqrt(1.0f + (cam.cy / cam.fy) * (cam.cy / cam.fy)) * 1.05f;
    if (std::abs(c.x) > halfW + marginX) return false;
    if (std::abs(c.y) > halfH + marginY) return false;
    return true;
}

float maxColumnScale(const Mat4& m) noexcept {
    const float sx = length(Vec3{m(0, 0), m(1, 0), m(2, 0)});
    const float sy = length(Vec3{m(0, 1), m(1, 1), m(2, 1)});
    const float sz = length(Vec3{m(0, 2), m(1, 2), m(2, 2)});
    return std::max({1e-4f, sx, sy, sz});
}

} // namespace

Result<uint32_t> CpuNgsSession::addAsset(NgsAsset asset) {
    if (!asset.valid()) {
        return Status::error(StatusCode::InvalidArgument, "CpuNgsSession::addAsset: invalid NgsAsset");
    }
    const uint32_t id = static_cast<uint32_t>(assets_.size());
    assets_.push_back(std::move(asset));
    return id;
}

Status CpuNgsSession::decodeVisibleInstances(std::span<const NgsInstance> instances,
                                             const Camera& cam,
                                             std::vector<NgsGaussian>& outGaussians,
                                             CpuRenderStats* outStats,
                                             bool useEmaWeights,
                                             cynnl::CpuPrecisionMode precision) const {
    outGaussians.clear();
    CpuRenderStats stats{};
    stats.totalInstances = static_cast<uint32_t>(instances.size());

    struct ActiveQuery {
        uint32_t instanceIdx;
        uint32_t assetId;
        uint32_t anchorIdx;
        uint32_t subGroup;
        float lodFade;
        Vec3 viewDirLocal;
    };

    // Group active queries per assetId so each asset's CyNNL decoder runs as one batched infer()
    std::vector<std::vector<ActiveQuery>> perAssetQueries(assets_.size());
    std::vector<std::vector<float>> perAssetInputs(assets_.size());

    for (uint32_t instIdx = 0; instIdx < static_cast<uint32_t>(instances.size()); ++instIdx) {
        const auto& inst = instances[instIdx];
        if (inst.assetId >= assets_.size()) {
            return Status::error(StatusCode::OutOfRange, "NgsInstance::assetId out of range");
        }
        const auto& asset = assets_[inst.assetId];
        const float instScale = maxColumnScale(inst.localToWorld);
        const Vec3 worldCenter = transformPoint(inst.localToWorld, asset.localBounds.center());
        const float worldRadius = asset.localBounds.radius() * instScale;

        float instCamZ = 0.0f;
        if (!isSphereInFrustum(cam, worldCenter, worldRadius, instCamZ)) {
            continue;
        }
        stats.visibleInstances++;

        const float projDiamPx = (2.0f * worldRadius * cam.fy) / std::max(cam.nearPlane, instCamZ);
        const LodSelection lodSel = selectContinuousLod(asset, projDiamPx, inst.lodBias);

        // Inverse rotation for computing local viewDir
        const Mat3 lin = upper3x3(inst.localToWorld);
        const Vec3 c0 = normalize(Vec3{lin(0, 0), lin(1, 0), lin(2, 0)});
        const Vec3 c1 = normalize(Vec3{lin(0, 1), lin(1, 1), lin(2, 1)});
        const Vec3 c2 = normalize(Vec3{lin(0, 2), lin(1, 2), lin(2, 2)});
        Mat3 rInst{};
        rInst(0, 0) = c0.x; rInst(1, 0) = c0.y; rInst(2, 0) = c0.z;
        rInst(0, 1) = c1.x; rInst(1, 1) = c1.y; rInst(2, 1) = c1.z;
        rInst(0, 2) = c2.x; rInst(1, 2) = c2.y; rInst(2, 2) = c2.z;

        const auto& cfg = asset.decoderConfig;
        const uint32_t inDim = cfg.inputDim();
        const uint32_t evals = cfg.evalsPerAnchor();
        auto& qList = perAssetQueries[inst.assetId];
        auto& inBuf = perAssetInputs[inst.assetId];

        auto emitLodBand = [&](uint32_t lodIdx, float lodWeight) {
            if (lodWeight <= 1e-3f || lodIdx >= asset.lodLevels.size()) return;
            const auto& lvl = asset.lodLevels[lodIdx];
            stats.totalAnchors += lvl.anchorCount;
            for (uint32_t a = lvl.anchorOffset; a < lvl.anchorOffset + lvl.anchorCount; ++a) {
                const auto& anchor = asset.anchors[a];
                const Vec3 aWorld = transformPoint(inst.localToWorld, anchor.position);
                float aCamZ = 0.0f;
                if (!isSphereInFrustum(cam, aWorld, anchor.lodRadius * instScale, aCamZ)) {
                    continue;
                }
                stats.visibleAnchors++;
                const Vec3 viewDirWorld = normalize(cam.position - aWorld, {0.0f, 0.0f, 1.0f});
                const Vec3 viewDirLocal = normalize(mulTranspose(rInst, viewDirWorld), {0.0f, 0.0f, 1.0f});

                for (uint32_t sg = 0; sg < evals; ++sg) {
                    const size_t base = inBuf.size();
                    inBuf.resize(base + inDim);
                    packAnchorDecoderInput(anchor, cfg, viewDirLocal, lodSel.screenLodFactor, sg,
                                           std::span<float>(inBuf.data() + base, inDim));
                    qList.push_back({instIdx, inst.assetId, a, sg, lodWeight * lvl.opacityScale, viewDirLocal});
                }
            }
        };

        emitLodBand(lodSel.primaryLod, lodSel.primaryWeight);
        if (lodSel.secondaryWeight > 1e-3f && lodSel.secondaryLod != lodSel.primaryLod) {
            emitLodBand(lodSel.secondaryLod, lodSel.secondaryWeight);
        }
    }

    // Batched CyNNL 0.4.0 inference + unpack + instance transform
    for (uint32_t assetId = 0; assetId < static_cast<uint32_t>(assets_.size()); ++assetId) {
        const auto& qList = perAssetQueries[assetId];
        if (qList.empty()) continue;

        const auto& asset = assets_[assetId];
        const auto& cfg = asset.decoderConfig;
        const uint32_t sampleCount = static_cast<uint32_t>(qList.size());
        const uint32_t outDim = asset.decoder->outputDim();
        std::vector<float> rawOut(static_cast<size_t>(sampleCount) * outDim, 0.0f);

        auto st = asset.decoder->tryInfer(perAssetInputs[assetId], rawOut, sampleCount, useEmaWeights, precision, 0u);
        if (!st.ok()) return st;

        const uint32_t cpe = cfg.childrenPerEval();
        const uint32_t fpc = cfg.floatsPerChild();
        outGaussians.reserve(outGaussians.size() + static_cast<size_t>(sampleCount) * cpe);

        for (uint32_t q = 0; q < sampleCount; ++q) {
            const auto& meta = qList[q];
            const auto& anchor = asset.anchors[meta.anchorIdx];
            const auto& inst = instances[meta.instanceIdx];
            const float* samplePtr = rawOut.data() + static_cast<size_t>(q) * outDim;

            for (uint32_t c = 0; c < cpe; ++c) {
                NgsGaussian localG{};
                localG.sourceAnchor = meta.anchorIdx;
                unpackChildGaussian(anchor, cfg,
                                    std::span<const float>(samplePtr + static_cast<size_t>(c) * fpc, fpc),
                                    meta.viewDirLocal, meta.lodFade, localG);
                if (localG.opacity > 1e-3f) {
                    outGaussians.push_back(transformGaussian(localG, inst.localToWorld, meta.instanceIdx));
                }
            }
        }
    }

    stats.decodedGaussians = static_cast<uint32_t>(outGaussians.size());
    if (outStats) *outStats = stats;
    return Status::success();
}

Status CpuNgsSession::renderGbuffer(std::span<const NgsInstance> instances,
                                    const Camera& cam,
                                    RenderPath path,
                                    uint32_t frameIndex,
                                    PbrFrameBuffer& outFb,
                                    std::span<const float> opaqueSceneDepth,
                                    CpuRenderStats* outStats,
                                    bool useEmaWeights) const {
    std::vector<NgsGaussian> gaussians;
    auto st = decodeVisibleInstances(instances, cam, gaussians, outStats, useEmaWeights);
    if (!st.ok()) return st;

    if (path == RenderPath::SortedAlphaSplat) {
        rasterizeGaussiansSortedCpu(gaussians, cam,
                                    assets_.empty() ? 0.3f : assets_[0].decoderConfig.mipFilterVarPx,
                                    outFb, opaqueSceneDepth);
    } else if (path == RenderPath::StochasticSplat) {
        rasterizeGaussiansStochasticCpu(gaussians, cam,
                                        assets_.empty() ? 0.3f : assets_[0].decoderConfig.mipFilterVarPx,
                                        frameIndex, outFb, opaqueSceneDepth);
    } else {
        // Path C: Primary 3DGRT analytical ray-casting per pixel
        outFb.resize(cam.width, cam.height);
        std::vector<Aabb> aabbs;
        generateGaussianAabbs(gaussians, aabbs);
        cynnl::parallelFor(cam.height, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
            for (uint32_t py = yBegin; py < yEnd; ++py) {
                for (uint32_t px = 0; px < cam.width; ++px) {
                    Ray r{};
                    r.origin = cam.position;
                    r.dir = cam.cameraRayDirWorld(static_cast<float>(px) + 0.5f, static_cast<float>(py) + 0.5f);
                    r.tMin = cam.nearPlane;
                    r.tMax = cam.farPlane;
                    const auto hit = traceRayGaussiansCpu(r, gaussians, aabbs, false);
                    const size_t idx = static_cast<size_t>(py) * cam.width + px;
                    if (hit.hit) {
                        const float alpha = 1.0f - hit.transmittance;
                        outFb.albedo[idx] = hit.albedo * alpha;
                        outFb.normal[idx] = hit.normal * alpha;
                        outFb.roughness[idx] = hit.roughness * alpha;
                        outFb.translucency[idx] = hit.translucency * alpha;
                        outFb.alpha[idx] = alpha;
                        outFb.depth[idx] = hit.hitT;
                    }
                }
            }
        }, 4u);
    }
    return Status::success();
}

void CpuNgsSession::computeShadows3DGRT(std::span<const NgsGaussian> gaussians,
                                        const PbrFrameBuffer& gbuf,
                                        const Camera& cam,
                                        const SunLight& light,
                                        std::vector<float>& outShadowVis) const {
    const size_t n = gbuf.pixelCount();
    outShadowVis.assign(n, 1.0f);
    if (gaussians.empty() || n == 0u) return;

    std::vector<Aabb> aabbs;
    generateGaussianAabbs(gaussians, aabbs);
    const Vec3 sunDir = normalize(light.direction, {0.0f, 1.0f, 0.0f});

    cynnl::parallelFor(gbuf.height, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t py = yBegin; py < yEnd; ++py) {
            for (uint32_t px = 0; px < gbuf.width; ++px) {
                const size_t idx = static_cast<size_t>(py) * gbuf.width + px;
                if (gbuf.alpha[idx] <= 1e-3f || gbuf.depth[idx] > 1e8f) continue;

                // Reconstruct world position from camera depth
                const Vec3 camDir{(static_cast<float>(px) + 0.5f - cam.cx) / cam.fx,
                                  (static_cast<float>(py) + 0.5f - cam.cy) / cam.fy,
                                  1.0f};
                const Vec3 camP = camDir * gbuf.depth[idx];
                const Vec3 worldP = mulTranspose(cam.viewRot, camP - cam.viewTrans);

                Ray shadowRay{};
                shadowRay.origin = worldP + sunDir * 0.12f;
                shadowRay.dir = sunDir;
                shadowRay.tMin = 0.05f;
                shadowRay.tMax = 500.0f;

                const auto hit = traceRayGaussiansCpu(shadowRay, gaussians, aabbs, true);
                outShadowVis[idx] = hit.transmittance;
            }
        }
    }, 4u);
}

} // namespace cyngs
