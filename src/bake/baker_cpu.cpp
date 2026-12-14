// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#include "cyngs/bake/baker.hpp"
#include "cyngs/core/cpu_session.hpp"
#include "cyngs/core/ppm.hpp"
#include "cyngs/core/serializer.hpp"
#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>

#if defined(CYNGS_HAS_VULKAN) && CYNGS_HAS_VULKAN && defined(CYNGS_HAS_VK_HEADLESS) && CYNGS_HAS_VK_HEADLESS
#include "cyngs/vk/baker_vk.hpp"
#include "cynnl/vk/headless_host.hpp"
#endif

namespace cyngs {

namespace {

struct AdamState1D {
    std::vector<float> m;
    std::vector<float> v;
    uint32_t step = 0u;

    void init(size_t n) {
        m.assign(n, 0.0f);
        v.assign(n, 0.0f);
        step = 0u;
    }

    void update(std::span<float> params, std::span<const float> grads, float lr,
                float beta1 = 0.9f, float beta2 = 0.999f, float eps = 1e-8f) {
        ++step;
        const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
        const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));
        const float stepSize = lr * std::sqrt(bc2) / std::max(1e-8f, bc1);
        const size_t n = std::min(params.size(), grads.size());
        for (size_t i = 0; i < n; ++i) {
            const float g = std::isfinite(grads[i]) ? std::clamp(grads[i], -10.0f, 10.0f) : 0.0f;
            m[i] = beta1 * m[i] + (1.0f - beta1) * g;
            v[i] = beta2 * v[i] + (1.0f - beta2) * g * g;
            params[i] -= stepSize * m[i] / (std::sqrt(v[i]) + eps);
        }
    }
};

// K-means++ clustering of surface samples into `k` anchors with local PBR statistics.
struct ClusterResult {
    NgsAnchor anchor;
    std::vector<SurfaceSample> subSamples; // Representative child targets for warm-start
};

std::vector<ClusterResult> clusterSurfaceSamples(const std::vector<SurfaceSample>& samples,
                                                 uint32_t k,
                                                 uint32_t lodLevel,
                                                 uint32_t childrenPerAnchor,
                                                 uint64_t seed) {
    k = std::clamp(k, 1u, static_cast<uint32_t>(samples.size()));
    std::mt19937_64 rng(seed);

    // K-means++ seeding (subsampled pool for speed)
    std::vector<Vec3> centers;
    centers.reserve(k);
    centers.push_back(samples[rng() % samples.size()].position);

    std::vector<float> minDistSq(samples.size(), 1e30f);
    for (uint32_t c = 1u; c < k; ++c) {
        const Vec3& last = centers.back();
        double sumDist = 0.0;
        for (size_t i = 0; i < samples.size(); ++i) {
            const float d2 = lengthSq(samples[i].position - last);
            if (d2 < minDistSq[i]) minDistSq[i] = d2;
            sumDist += static_cast<double>(minDistSq[i]);
        }
        if (sumDist <= 1e-12) {
            centers.push_back(samples[rng() % samples.size()].position);
            continue;
        }
        std::uniform_real_distribution<double> u(0.0, sumDist);
        const double pick = u(rng);
        double acc = 0.0;
        size_t chosen = 0u;
        for (size_t i = 0; i < samples.size(); ++i) {
            acc += static_cast<double>(minDistSq[i]);
            if (acc >= pick) {
                chosen = i;
                break;
            }
        }
        centers.push_back(samples[chosen].position);
    }

    // 8 Lloyd refinement iterations
    std::vector<uint32_t> assign(samples.size(), 0u);
    std::vector<Vec3> sums(k);
    std::vector<uint32_t> counts(k);
    for (uint32_t iter = 0; iter < 8u; ++iter) {
        cynnl::parallelFor(static_cast<uint32_t>(samples.size()), [&](uint32_t b, uint32_t e, uint32_t) {
            for (uint32_t i = b; i < e; ++i) {
                const Vec3& p = samples[i].position;
                float bestD2 = 1e30f;
                uint32_t bestC = 0u;
                for (uint32_t c = 0; c < k; ++c) {
                    const float d2 = lengthSq(p - centers[c]);
                    if (d2 < bestD2) {
                        bestD2 = d2;
                        bestC = c;
                    }
                }
                assign[i] = bestC;
            }
        }, 512u);

        std::fill(sums.begin(), sums.end(), Vec3{0.0f, 0.0f, 0.0f});
        std::fill(counts.begin(), counts.end(), 0u);
        for (size_t i = 0; i < samples.size(); ++i) {
            sums[assign[i]] += samples[i].position;
            counts[assign[i]]++;
        }
        for (uint32_t c = 0; c < k; ++c) {
            if (counts[c] > 0u) {
                centers[c] = sums[c] / static_cast<float>(counts[c]);
            }
        }
    }

    // Aggregate per-cluster PBR statistics & representative child sub-samples
    std::vector<std::vector<uint32_t>> members(k);
    for (uint32_t i = 0; i < static_cast<uint32_t>(samples.size()); ++i) {
        members[assign[i]].push_back(i);
    }

    std::vector<ClusterResult> results(k);
    for (uint32_t c = 0; c < k; ++c) {
        auto& cr = results[c];
        auto& a = cr.anchor;
        a.position = centers[c];
        a.lodLevel = lodLevel;
        a.features.fill(0.0f);

        const auto& mem = members[c];
        if (mem.empty()) {
            a.baseScale = {0.12f, 0.12f, 0.12f};
            a.lodRadius = 0.25f;
            cr.subSamples.resize(childrenPerAnchor, samples[c % samples.size()]);
            continue;
        }

        Vec3 varAcc{0.0f, 0.0f, 0.0f};
        Vec3 albAcc{0.0f, 0.0f, 0.0f};
        Vec3 nrmAcc{0.0f, 0.0f, 0.0f};
        float rghAcc = 0.0f;
        float trnAcc = 0.0f;
        float maxRad = 0.0f;

        for (uint32_t idx : mem) {
            const auto& s = samples[idx];
            const Vec3 d = s.position - a.position;
            varAcc.x += d.x * d.x;
            varAcc.y += d.y * d.y;
            varAcc.z += d.z * d.z;
            maxRad = std::max(maxRad, length(d));
            albAcc += s.albedo;
            nrmAcc += s.normal;
            rghAcc += s.roughness;
            trnAcc += s.translucency;
        }

        const float invN = 1.0f / static_cast<float>(mem.size());
        const float childFactor = 1.05f / std::sqrt(static_cast<float>(std::max(1u, childrenPerAnchor)));
        a.baseScale = {
            std::clamp(std::sqrt(varAcc.x * invN) * (1.25f * childFactor + 0.45f), 0.03f, 1.5f),
            std::clamp(std::sqrt(varAcc.y * invN) * (1.25f * childFactor + 0.45f), 0.03f, 1.5f),
            std::clamp(std::sqrt(varAcc.z * invN) * (1.25f * childFactor + 0.45f), 0.03f, 1.5f)
        };
        a.lodRadius = std::max(maxRad, std::max({a.baseScale.x, a.baseScale.y, a.baseScale.z}) * 2.5f);

        const Vec3 meanAlb = albAcc * invN;
        const Vec3 meanNrm = normalize(nrmAcc, {0.0f, 1.0f, 0.0f});
        const float meanRgh = rghAcc * invN;
        const float meanTrn = trnAcc * invN;

        // Informative 8D (or 16D) initial latent feature vector
        a.features[0] = meanAlb.x * 2.0f - 1.0f;
        a.features[1] = meanAlb.y * 2.0f - 1.0f;
        a.features[2] = meanAlb.z * 2.0f - 1.0f;
        a.features[3] = meanNrm.x;
        a.features[4] = meanNrm.y;
        a.features[5] = meanNrm.z;
        a.features[6] = meanRgh * 2.0f - 1.0f;
        a.features[7] = meanTrn * 2.0f - 1.0f;
        // Additional spread features if Int8x16 mode is active
        a.features[8] = std::clamp(a.position.x * 0.25f, -1.0f, 1.0f);
        a.features[9] = std::clamp(a.position.y * 0.25f, -1.0f, 1.0f);
        a.features[10] = std::clamp(a.position.z * 0.25f, -1.0f, 1.0f);
        a.features[11] = std::clamp(a.baseScale.x * 2.0f - 0.5f, -1.0f, 1.0f);
        a.features[12] = std::clamp(a.baseScale.y * 2.0f - 0.5f, -1.0f, 1.0f);
        a.features[13] = std::clamp(a.baseScale.z * 2.0f - 0.5f, -1.0f, 1.0f);
        a.features[14] = std::clamp(a.lodRadius - 0.5f, -1.0f, 1.0f);
        a.features[15] = static_cast<float>(lodLevel) * 0.5f - 0.5f;

        // Pick K spread-out representative sub-samples inside this cluster for warm-start
        cr.subSamples.reserve(childrenPerAnchor);
        for (uint32_t ch = 0; ch < childrenPerAnchor; ++ch) {
            const size_t pickIdx = (ch * mem.size()) / childrenPerAnchor;
            cr.subSamples.push_back(samples[mem[pickIdx]]);
        }
    }
    return results;
}

// Fast supervised warm-start so iteration 0 already renders a coherent tree/rock/arch!
void warmStartDecoder(NgsAsset& asset,
                      const std::vector<std::vector<SurfaceSample>>& anchorTargets,
                      uint32_t steps = 40u) {
    const auto& cfg = asset.decoderConfig;
    const uint32_t nAnchors = asset.totalAnchorCount();
    const uint32_t evals = cfg.evalsPerAnchor();
    const uint32_t cpe = cfg.childrenPerEval();
    const uint32_t fpc = cfg.floatsPerChild();
    const uint32_t inDim = cfg.inputDim();
    const uint32_t outDim = asset.decoder->outputDim();
    const uint32_t totalSamples = nAnchors * evals;

    std::vector<float> inputs(static_cast<size_t>(totalSamples) * inDim, 0.0f);
    std::vector<float> targets(static_cast<size_t>(totalSamples) * outDim, 0.0f);
    std::vector<float> preds(static_cast<size_t>(totalSamples) * outDim, 0.0f);
    std::vector<float> dOut(static_cast<size_t>(totalSamples) * outDim, 0.0f);

    for (uint32_t aIdx = 0; aIdx < nAnchors; ++aIdx) {
        const auto& a = asset.anchors[aIdx];
        const float lodF = 1.0f - static_cast<float>(a.lodLevel) / static_cast<float>(std::max(1u, static_cast<uint32_t>(asset.lodLevels.size())));
        for (uint32_t sg = 0; sg < evals; ++sg) {
            const uint32_t sIdx = aIdx * evals + sg;
            packAnchorDecoderInput(a, cfg, {0.0f, 0.25f, 0.968f}, lodF, sg,
                                   std::span<float>(inputs.data() + static_cast<size_t>(sIdx) * inDim, inDim));

            float* tRow = targets.data() + static_cast<size_t>(sIdx) * outDim;
            for (uint32_t c = 0; c < cpe; ++c) {
                const uint32_t chIdx = sg * cpe + c;
                const auto& sub = anchorTargets[aIdx][chIdx % anchorTargets[aIdx].size()];
                float* tc = tRow + static_cast<size_t>(c) * fpc;

                // Target offset raw: atanh(clamp((sub.pos - a.pos) / (a.baseScale * maxOff)))
                for (uint32_t k = 0; k < 3u; ++k) {
                    const float normOff = (sub.position[k] - a.position[k]) /
                                          std::max(1e-4f, a.baseScale[k] * cfg.maxChildOffsetScale);
                    tc[k] = std::atanh(std::clamp(normOff, -0.85f, 0.85f));
                }
                // Target log-scale raw (slightly overlapping soft splats)
                tc[3] = 0.05f;
                tc[4] = 0.05f;
                tc[5] = 0.05f;
                // Identity quaternion
                tc[6] = 0.0f; tc[7] = 0.0f; tc[8] = 0.0f; tc[9] = 0.0f;
                // Opacity logit (~0.82)
                tc[10] = 1.0f;
                if (cfg.shading == ShadingMode::RelightablePbr) {
                    tc[11] = logit(sub.albedo.x);
                    tc[12] = logit(sub.albedo.y);
                    tc[13] = logit(sub.albedo.z);
                    tc[14] = sub.normal.x;
                    tc[15] = sub.normal.y - 0.25f;
                    tc[16] = sub.normal.z;
                    tc[17] = logit(std::clamp((sub.roughness - 0.04f) / 0.96f, 0.02f, 0.98f));
                    tc[18] = logit(std::clamp(sub.translucency, 0.02f, 0.98f)) + 1.0f;
                } else {
                    // SH DC term
                    constexpr float kInvC0 = 1.0f / 0.28209479177387814f;
                    tc[11] = (sub.albedo.x - 0.5f) * kInvC0;
                    tc[12] = (sub.albedo.y - 0.5f) * kInvC0;
                    tc[13] = (sub.albedo.z - 0.5f) * kInvC0;
                }
            }
        }
    }

    const float gradScale = 1.0f / static_cast<float>(totalSamples * outDim);
    for (uint32_t step = 0; step < steps; ++step) {
        asset.decoder->infer(inputs, preds, totalSamples, /*useEmaWeights=*/false);
        double mse = 0.0;
        for (size_t i = 0; i < preds.size(); ++i) {
            const float diff = preds[i] - targets[i];
            dOut[i] = 2.0f * diff;
            mse += static_cast<double>(diff * diff);
        }
        auto r = asset.decoder->trainStepFromOutputGrad(
            inputs, dOut, totalSamples, 0u, gradScale,
            static_cast<float>(mse / static_cast<double>(preds.size())));
        if (!r.ok()) break;
    }
    asset.decoder->syncDerivedWeights();
}

} // namespace

Result<NgsAsset> initializeAssetFromMesh(const PbrMesh& mesh, const NgsBakeConfig& cfg) {
    if (mesh.triangleCount() == 0u || !mesh.bounds.valid()) {
        return Status::error(StatusCode::InvalidArgument, "Cannot initialize NgsAsset from empty mesh");
    }
    if (auto s = validateDecoderConfig(cfg.decoder); !s.ok()) {
        return s;
    }

    const uint32_t numLods = std::clamp(cfg.lodLevels, 1u, kMaxLodLevels);
    const uint32_t sampleCount = std::max(4096u, cfg.fineAnchorCount * 32u);
    const auto samples = sampleMeshSurface(mesh, sampleCount, cfg.decoder.seed);

    NgsAsset asset{};
    asset.name = mesh.name.empty() ? "cyngs_asset" : mesh.name;
    asset.decoderConfig = cfg.decoder;
    asset.localBounds = mesh.bounds;

    auto netRes = cynnl::CpuNetwork::create(buildDecoderNetworkConfig(cfg.decoder));
    if (!netRes.ok()) {
        return netRes.status();
    }
    asset.decoder = std::make_shared<cynnl::CpuNetwork>(std::move(netRes.value()));

    std::vector<std::vector<SurfaceSample>> allTargets;
    uint32_t count = std::max(8u, cfg.fineAnchorCount);
    // Projected pixel thresholds: LOD 0 (>= 96px), LOD 1 (32..96px), LOD 2 (0..32px)
    const float baseThresholds[8] = {96.0f, 32.0f, 10.0f, 4.0f, 2.0f, 1.0f, 0.5f, 0.0f};

    for (uint32_t l = 0; l < numLods; ++l) {
        const uint32_t offset = static_cast<uint32_t>(asset.anchors.size());
        auto clusters = clusterSurfaceSamples(samples, count, l, cfg.decoder.childrenPerAnchor,
                                              cfg.decoder.seed + l * 997u);

        NgsLodLevel lvl{};
        lvl.anchorOffset = offset;
        lvl.anchorCount = static_cast<uint32_t>(clusters.size());
        lvl.minScreenPixels = (l + 1u == numLods) ? 0.0f : baseThresholds[l];
        lvl.maxScreenPixels = (l == 0u) ? 1e6f : baseThresholds[l - 1u];
        lvl.opacityScale = 1.0f;
        asset.lodLevels.push_back(lvl);

        for (auto& cr : clusters) {
            asset.anchors.push_back(cr.anchor);
            allTargets.push_back(std::move(cr.subSamples));
        }

        count = std::max(8u, count / 4u);
    }

    warmStartDecoder(asset, allTargets, 45u);
    return asset;
}

std::vector<LodQualityMetric> evaluateAssetQuality(const PbrMesh& mesh,
                                                   const NgsAsset& asset,
                                                   uint32_t evalViews,
                                                   uint32_t evalRes) {
    std::vector<LodQualityMetric> metrics;
    CpuNgsSession session;
    if (!session.addAsset(asset).ok()) return metrics;

    const float radius = std::max(0.25f, mesh.bounds.radius());
    const NgsInstance inst{};
    const std::array<NgsInstance, 1> insts = {inst};

    // Evaluate at distances matching each LOD level (near, medium, horizon)
    const uint32_t numLods = static_cast<uint32_t>(asset.lodLevels.size());
    for (uint32_t l = 0; l < numLods; ++l) {
        const float distScale = (l == 0u) ? 2.6f : ((l == 1u) ? 6.5f : 15.0f);
        const auto cams = buildOrbitalCameras(mesh.bounds, evalViews, evalRes, evalRes, distScale, 45.0f);

        double sumAlbPsnr = 0.0, sumAlpPsnr = 0.0, sumNrmErr = 0.0, sumSsim = 0.0;
        for (const auto& cam : cams) {
            PbrFrameBuffer gt, pred;
            rasterizeMeshPbr(mesh, cam, gt, 2u);
            (void)session.renderGbuffer(insts, cam, RenderPath::SortedAlphaSplat, 0u, pred);

            sumAlbPsnr += static_cast<double>(computePsnrRgb(pred.albedo, gt.albedo));
            sumAlpPsnr += static_cast<double>(computePsnrScalar(pred.alpha, gt.alpha));
            sumNrmErr  += static_cast<double>(computeNormalErrorDeg(pred.normal, gt.normal, gt.alpha));
            sumSsim    += static_cast<double>(computeSsimRgb(evalRes, evalRes, pred.albedo, gt.albedo));
        }
        const double inv = 1.0 / static_cast<double>(std::max(1u, evalViews));
        LodQualityMetric m{};
        m.lodLevel = l;
        m.distanceMeters = radius * distScale;
        m.albedoPsnrDb = static_cast<float>(sumAlbPsnr * inv);
        m.alphaPsnrDb = static_cast<float>(sumAlpPsnr * inv);
        m.normalErrorDeg = static_cast<float>(sumNrmErr * inv);
        m.ssim = static_cast<float>(sumSsim * inv);
        metrics.push_back(m);
    }
    return metrics;
}

Result<NgsAsset> bakeMeshCpu(const PbrMesh& mesh,
                             const NgsBakeConfig& cfg,
                             NgsBakeReport* outReport) {
    const auto tStart = std::chrono::steady_clock::now();
    auto assetRes = initializeAssetFromMesh(mesh, cfg);
    if (!assetRes.ok()) return assetRes.status();
    NgsAsset asset = std::move(assetRes.value());

    const auto& dcfg = asset.decoderConfig;
    const uint32_t numLods = static_cast<uint32_t>(asset.lodLevels.size());

    // 1. Capture multi-view PBR ground truth
    const auto cameras = buildOrbitalCameras(mesh.bounds, cfg.viewCount,
                                             cfg.viewResolution, cfg.viewResolution, 2.6f, 45.0f);
    std::vector<PbrFrameBuffer> targets(cameras.size());
    cynnl::parallelFor(static_cast<uint32_t>(cameras.size()), [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t i = b; i < e; ++i) {
            rasterizeMeshPbr(mesh, cameras[i], targets[i], 2u);
        }
    }, 1u);

    // 2. Adam optimizer states for anchor pos, baseScale, and latent features
    const uint32_t totalAnchors = asset.totalAnchorCount();
    const uint32_t fdim = dcfg.featureDim();
    std::vector<float> anchorPosFlat(static_cast<size_t>(totalAnchors) * 3u);
    std::vector<float> anchorScaleLogFlat(static_cast<size_t>(totalAnchors) * 3u);
    std::vector<float> anchorFeatFlat(static_cast<size_t>(totalAnchors) * fdim);
    for (uint32_t a = 0; a < totalAnchors; ++a) {
        for (uint32_t k = 0; k < 3u; ++k) {
            anchorPosFlat[a * 3u + k] = asset.anchors[a].position[k];
            anchorScaleLogFlat[a * 3u + k] = std::log(std::max(1e-3f, asset.anchors[a].baseScale[k]));
        }
        for (uint32_t k = 0; k < fdim; ++k) {
            anchorFeatFlat[a * fdim + k] = asset.anchors[a].features[k];
        }
    }
    AdamState1D adamPos, adamScale, adamFeat;
    adamPos.init(anchorPosFlat.size());
    adamScale.init(anchorScaleLogFlat.size());
    adamFeat.init(anchorFeatFlat.size());

    const uint32_t inDim = dcfg.inputDim();
    const uint32_t outDim = asset.decoder->outputDim();
    const uint32_t evals = dcfg.evalsPerAnchor();
    const uint32_t cpe = dcfg.childrenPerEval();
    const uint32_t fpc = dcfg.floatsPerChild();

    std::mt19937_64 rng(cfg.decoder.seed + 777u);
    float initialLoss = 0.0f;
    float finalLoss = 0.0f;

    std::vector<float> gradPos(anchorPosFlat.size(), 0.0f);
    std::vector<float> gradScaleLog(anchorScaleLogFlat.size(), 0.0f);
    std::vector<float> gradFeat(anchorFeatFlat.size(), 0.0f);

    // 3. Differentiable optimization loop using CyNNL 0.4.0 Split Forward / Backward
    for (uint32_t iter = 0; iter < cfg.iterations; ++iter) {
        // Select LOD tier to train this step (heaviest focus on LOD 0, regular steps on coarser LODs)
        uint32_t lodIdx = 0u;
        if (numLods > 1u && (iter % 4u == 3u)) {
            lodIdx = 1u + ((iter / 4u) % (numLods - 1u));
        }
        const auto& lvl = asset.lodLevels[lodIdx];
        const uint32_t nA = lvl.anchorCount;
        const uint32_t nSamples = nA * evals;
        const float screenLodF = 1.0f - static_cast<float>(lodIdx) / static_cast<float>(std::max(1u, numLods));

        std::fill(gradPos.begin(), gradPos.end(), 0.0f);
        std::fill(gradScaleLog.begin(), gradScaleLog.end(), 0.0f);
        std::fill(gradFeat.begin(), gradFeat.end(), 0.0f);

        std::vector<float> batchInputs;
        std::vector<float> batchDOut;
        const uint32_t vBatch = std::max(1u, cfg.viewsPerStep);
        batchInputs.reserve(static_cast<size_t>(vBatch) * nSamples * inDim);
        batchDOut.reserve(static_cast<size_t>(vBatch) * nSamples * outDim);

        float iterLoss = 0.0f;
        const float invVBatch = 1.0f / static_cast<float>(vBatch);

        for (uint32_t vb = 0; vb < vBatch; ++vb) {
            const uint32_t viewIdx = static_cast<uint32_t>((iter * vBatch + vb) % cameras.size());
            const Camera& cam = cameras[viewIdx];
            const PbrFrameBuffer& tgt = targets[viewIdx];

            // Build decoder inputs for active LOD anchors
            std::vector<float> viewInputs(static_cast<size_t>(nSamples) * inDim, 0.0f);
            std::vector<Vec3> viewDirs(nA);
            for (uint32_t i = 0; i < nA; ++i) {
                const uint32_t aIdx = lvl.anchorOffset + i;
                const auto& anchor = asset.anchors[aIdx];
                viewDirs[i] = normalize(cam.position - anchor.position, {0.0f, 0.0f, 1.0f});
                for (uint32_t sg = 0; sg < evals; ++sg) {
                    const uint32_t sIdx = i * evals + sg;
                    packAnchorDecoderInput(anchor, dcfg, viewDirs[i], screenLodF, sg,
                                           std::span<float>(viewInputs.data() + static_cast<size_t>(sIdx) * inDim, inDim));
                }
            }

            // Forward through CyNNL MLP (master weights) with activation cache for exact input gradients
            std::vector<float> rawOut(static_cast<size_t>(nSamples) * outDim, 0.0f);
            cynnl::MlpForwardCache cache{};
            asset.decoder->mlp().forwardTrain(viewInputs, asset.decoder->mlpMasterParams(),
                                              rawOut, cache, nSamples, 0u);

            // Unpack child Gaussians
            std::vector<NgsGaussian> gaussians(static_cast<size_t>(nSamples) * cpe);
            for (uint32_t i = 0; i < nA; ++i) {
                const uint32_t aIdx = lvl.anchorOffset + i;
                const auto& anchor = asset.anchors[aIdx];
                for (uint32_t sg = 0; sg < evals; ++sg) {
                    const uint32_t sIdx = i * evals + sg;
                    const float* row = rawOut.data() + static_cast<size_t>(sIdx) * outDim;
                    for (uint32_t c = 0; c < cpe; ++c) {
                        const uint32_t gi = sIdx * cpe + c;
                        gaussians[gi].sourceAnchor = aIdx;
                        unpackChildGaussian(anchor, dcfg,
                                            std::span<const float>(row + static_cast<size_t>(c) * fpc, fpc),
                                            viewDirs[i], lvl.opacityScale, gaussians[gi]);
                    }
                }
            }

            // Differentiable EWA rasterizer forward + backward
            PbrFrameBuffer rendered;
            std::vector<NgsGaussianGrad> gGrads;
            RasterLossBreakdown lb{};
            rasterizeGaussiansBackwardCpu(gaussians, cam, dcfg.mipFilterVarPx,
                                          tgt, cfg.lossWeights, rendered, gGrads, lb);
            iterLoss += lb.total * invVBatch;

            // Backpropagate from child Gaussians to raw MLP outputs + anchor pos/scale
            std::vector<float> viewDOut(static_cast<size_t>(nSamples) * outDim, 0.0f);
            for (uint32_t i = 0; i < nA; ++i) {
                const uint32_t aIdx = lvl.anchorOffset + i;
                const auto& anchor = asset.anchors[aIdx];
                Vec3 dAPos{0.0f, 0.0f, 0.0f};
                Vec3 dAScale{0.0f, 0.0f, 0.0f};
                for (uint32_t sg = 0; sg < evals; ++sg) {
                    const uint32_t sIdx = i * evals + sg;
                    const float* rawRow = rawOut.data() + static_cast<size_t>(sIdx) * outDim;
                    float* dRawRow = viewDOut.data() + static_cast<size_t>(sIdx) * outDim;
                    for (uint32_t c = 0; c < cpe; ++c) {
                        const uint32_t gi = sIdx * cpe + c;
                        unpackChildGaussianBackward(
                            anchor, dcfg,
                            std::span<const float>(rawRow + static_cast<size_t>(c) * fpc, fpc),
                            lvl.opacityScale, gGrads[gi],
                            std::span<float>(dRawRow + static_cast<size_t>(c) * fpc, fpc),
                            dAPos, dAScale);
                    }
                }
                for (uint32_t k = 0; k < 3u; ++k) {
                    gradPos[aIdx * 3u + k] += dAPos[k] * invVBatch;
                    gradScaleLog[aIdx * 3u + k] += (dAScale[k] * anchor.baseScale[k]) * invVBatch;
                }
            }

            // Compute exact dL/dAnchorFeature via CyNNL CpuMlp::backward (pre-step weights)
            std::vector<float> dInputs(static_cast<size_t>(nSamples) * inDim, 0.0f);
            asset.decoder->mlp().backward(viewInputs, asset.decoder->mlpMasterParams(),
                                          cache, viewDOut, {}, dInputs, 0u);
            for (uint32_t i = 0; i < nA; ++i) {
                const uint32_t aIdx = lvl.anchorOffset + i;
                for (uint32_t sg = 0; sg < evals; ++sg) {
                    const uint32_t sIdx = i * evals + sg;
                    for (uint32_t k = 0; k < fdim; ++k) {
                        gradFeat[aIdx * fdim + k] += dInputs[static_cast<size_t>(sIdx) * inDim + k] * invVBatch;
                    }
                }
            }

            batchInputs.insert(batchInputs.end(), viewInputs.begin(), viewInputs.end());
            batchDOut.insert(batchDOut.end(), viewDOut.begin(), viewDOut.end());
        }

        if (iter == 0u) initialLoss = iterLoss;
        finalLoss = iterLoss;

        // CyNNL 0.4.0 Split Backward step on MLP decoder weights (EMA + FP16 synced automatically)
        const uint32_t totalBatchSamples = vBatch * nSamples;
        auto stepRes = asset.decoder->trainStepFromOutputGrad(
            batchInputs, batchDOut, totalBatchSamples, 0u, invVBatch, iterLoss);
        if (!stepRes.ok()) {
            return stepRes.status();
        }

        // Cosine LR decay for anchors
        const float prog = static_cast<float>(iter) / static_cast<float>(std::max(1u, cfg.iterations));
        const float decay = 0.25f + 0.75f * 0.5f * (1.0f + std::cos(kPi * prog));
        adamPos.update(anchorPosFlat, gradPos, cfg.anchorPosLr * decay);
        adamScale.update(anchorScaleLogFlat, gradScaleLog, cfg.anchorScaleLr * decay);
        adamFeat.update(anchorFeatFlat, gradFeat, cfg.anchorFeatureLr * decay);

        // Write updated anchor parameters back (clamped within asset bounds margin)
        const Vec3 pad = asset.localBounds.extent() * 0.15f + Vec3(0.15f);
        for (uint32_t a = 0; a < totalAnchors; ++a) {
            for (uint32_t k = 0; k < 3u; ++k) {
                asset.anchors[a].position[k] = std::clamp(anchorPosFlat[a * 3u + k],
                                                          asset.localBounds.min[k] - pad[k],
                                                          asset.localBounds.max[k] + pad[k]);
                anchorScaleLogFlat[a * 3u + k] = std::clamp(anchorScaleLogFlat[a * 3u + k], -4.2f, 0.8f);
                asset.anchors[a].baseScale[k] = std::exp(anchorScaleLogFlat[a * 3u + k]);
            }
            for (uint32_t k = 0; k < fdim; ++k) {
                anchorFeatFlat[a * fdim + k] = std::clamp(anchorFeatFlat[a * fdim + k], -6.0f, 6.0f);
                asset.anchors[a].features[k] = anchorFeatFlat[a * fdim + k];
            }
        }

        if (cfg.verbose && (iter == 0u || (iter + 1u) % 25u == 0u || iter + 1u == cfg.iterations)) {
            std::cout << "[cyngs-bake cpu] iter " << (iter + 1u) << "/" << cfg.iterations
                      << " lod=" << lodIdx << " loss=" << iterLoss << "\n";
        }
    }

    asset.decoder->syncDerivedWeights();
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();

    if (outReport) {
        auto serRes = serializeAsset(asset);
        const uint64_t cyngsBytes = serRes.ok() ? serRes.value().size() : 0ull;
        const uint64_t meshBytes = mesh.approxUncompressedBytes();

        outReport->assetName = asset.name;
        outReport->backendUsed = "cpu";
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

Result<NgsAsset> bakeMesh(const PbrMesh& mesh,
                          const NgsBakeConfig& cfg,
                          NgsBakeReport* outReport) {
#if defined(CYNGS_HAS_VULKAN) && CYNGS_HAS_VULKAN && defined(CYNGS_HAS_VK_HEADLESS) && CYNGS_HAS_VK_HEADLESS
    if (cfg.backend == BakeBackend::Gpu || cfg.backend == BakeBackend::Auto) {
        auto hostRes = cynnl::vk::HeadlessHost::create();
        if (hostRes.ok()) {
            auto& host = *hostRes.value();
            auto gpuRes = vk::bakeMeshGpu(host.ctx(), host.queue(), host.commandPool(), mesh, cfg, outReport);
            if (gpuRes.ok() || cfg.backend == BakeBackend::Gpu) {
                return gpuRes;
            }
        } else if (cfg.backend == BakeBackend::Gpu) {
            return hostRes.status();
        }
    }
#else
    if (cfg.backend == BakeBackend::Gpu) {
        return Status::error(StatusCode::Unsupported,
                             "GPU baking requested but CyNGS was built with CYNGS_ENABLE_VULKAN=OFF");
    }
#endif
    return bakeMeshCpu(mesh, cfg, outReport);
}

} // namespace cyngs
