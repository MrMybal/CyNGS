// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#include "cyngs/core/rasterizer.hpp"
#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace cyngs {

namespace {

inline constexpr float kMaxAlphaClamp = 0.99f;
inline constexpr float kMinTransmittance = 0.002f;

// Interleaved Gradient Noise + Golden-Ratio temporal hash for Stochastic Splatting (Path B).
inline float stochasticThreshold(uint32_t px, uint32_t py, uint32_t frameIndex, uint32_t splatId) noexcept {
    // Jimenez IGN combined with R2 quasirandom temporal offset and per-splat decorrelation hash
    const float fx = static_cast<float>(px) + 5.588238f * static_cast<float>((frameIndex * 17u + splatId * 31u) & 255u);
    const float fy = static_cast<float>(py) + 5.588238f * static_cast<float>((frameIndex * 43u + splatId * 13u) & 255u);
    const float ign = std::fmod(52.9829189f * std::fmod(0.06711056f * fx + 0.00583715f * fy, 1.0f), 1.0f);
    // Hash jitter to break correlation between overlapping splats
    uint32_t h = (px * 73856093u) ^ (py * 19349663u) ^ (splatId * 83492791u) ^ (frameIndex * 2654435761u);
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    const float u = static_cast<float>(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return std::fmod(ign + u, 1.0f);
}

// Smooth L1 (Huber-like) with tiny epsilon for exact differentiability at 0 if desired;
// pure L1 sign is also fine when away from 0, but smooth L1 with eps=1e-5 gives rock-solid finite diffs.
inline float smoothAbs(float d, float& dLossDD) noexcept {
    constexpr float kEps = 1e-6f;
    const float s = std::sqrt(d * d + kEps);
    dLossDD = d / s;
    return s - std::sqrt(kEps);
}

// 3x3 box SSIM loss (1 - SSIM) and exact per-pixel gradient w.r.t. rendered albedo.
float computeSsimLossAndGrad(uint32_t w,
                             uint32_t h,
                             std::span<const Vec3> pred,
                             std::span<const Vec3> target,
                             float weight,
                             std::span<Vec3> dPred) {
    if (weight <= 0.0f || w < 3u || h < 3u) return 0.0f;
    constexpr float C1 = 0.01f * 0.01f;
    constexpr float C2 = 0.03f * 0.03f;
    const uint32_t innerW = w - 2u;
    const uint32_t innerH = h - 2u;
    const float invWin = 1.0f / 9.0f;
    const float invNorm = weight / static_cast<float>(innerW * innerH * 3u);

    double totalLoss = 0.0;
    for (uint32_t y = 1u; y + 1u < h; ++y) {
        for (uint32_t x = 1u; x + 1u < w; ++x) {
            for (uint32_t c = 0u; c < 3u; ++c) {
                float muX = 0.0f, muY = 0.0f;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const size_t idx = static_cast<size_t>(y + dy) * w + static_cast<size_t>(x + dx);
                        muX += pred[idx][c];
                        muY += target[idx][c];
                    }
                }
                muX *= invWin;
                muY *= invWin;

                float varX = 0.0f, varY = 0.0f, covXY = 0.0f;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const size_t idx = static_cast<size_t>(y + dy) * w + static_cast<size_t>(x + dx);
                        const float ex = pred[idx][c] - muX;
                        const float ey = target[idx][c] - muY;
                        varX += ex * ex;
                        varY += ey * ey;
                        covXY += ex * ey;
                    }
                }
                varX *= invWin;
                varY *= invWin;
                covXY *= invWin;

                const float num1 = 2.0f * muX * muY + C1;
                const float num2 = 2.0f * covXY + C2;
                const float den1 = muX * muX + muY * muY + C1;
                const float den2 = varX + varY + C2;
                const float ssim = (num1 * num2) / (den1 * den2);
                totalLoss += static_cast<double>(1.0f - ssim) * static_cast<double>(invNorm);

                // Exact derivatives of (-ssim) w.r.t. muX, varX, covXY
                const float dSsimDNum1 = num2 / (den1 * den2);
                const float dSsimDNum2 = num1 / (den1 * den2);
                const float dSsimDDen1 = -ssim / den1;
                const float dSsimDDen2 = -ssim / den2;

                const float dLDMuX   = -invNorm * (2.0f * muY * dSsimDNum1 + 2.0f * muX * dSsimDDen1);
                const float dLDVarX  = -invNorm * dSsimDDen2;
                const float dLDCovXY = -invNorm * (2.0f * dSsimDNum2);

                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const size_t idx = static_cast<size_t>(y + dy) * w + static_cast<size_t>(x + dx);
                        const float ex = pred[idx][c] - muX;
                        const float ey = target[idx][c] - muY;
                        dPred[idx][c] += invWin * (dLDMuX + 2.0f * dLDVarX * ex + dLDCovXY * ey);
                    }
                }
            }
        }
    }
    return static_cast<float>(totalLoss);
}

// Helper: project and sort Gaussians front-to-back
std::vector<ProjectedGaussian> projectAndSort(std::span<const NgsGaussian> gaussians,
                                              const Camera& cam,
                                              float mipFilterVarPx) {
    std::vector<ProjectedGaussian> projected;
    projected.reserve(gaussians.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(gaussians.size()); ++i) {
        ProjectedGaussian p{};
        if (projectGaussianEwa(gaussians[i], i, cam, mipFilterVarPx, p)) {
            projected.push_back(p);
        }
    }
    std::sort(projected.begin(), projected.end(), [](const ProjectedGaussian& a, const ProjectedGaussian& b) {
        if (a.depth != b.depth) return a.depth < b.depth;
        return a.gaussianIndex < b.gaussianIndex;
    });
    return projected;
}

} // namespace

void rasterizeGaussiansSortedCpu(std::span<const NgsGaussian> gaussians,
                                 const Camera& cam,
                                 float mipFilterVarPx,
                                 PbrFrameBuffer& outFb,
                                 std::span<const float> opaqueSceneDepth) {
    outFb.resize(cam.width, cam.height);
    const auto sorted = projectAndSort(gaussians, cam, mipFilterVarPx);
    if (sorted.empty()) return;

    // Bin into 16x16 tiles for fast rasterization (mirrors GPU tile-based path)
    constexpr uint32_t kTile = 16u;
    const uint32_t tilesX = (cam.width + kTile - 1u) / kTile;
    const uint32_t tilesY = (cam.height + kTile - 1u) / kTile;
    std::vector<std::vector<uint32_t>> tileLists(static_cast<size_t>(tilesX) * tilesY);

    for (uint32_t si = 0; si < static_cast<uint32_t>(sorted.size()); ++si) {
        const auto& g = sorted[si];
        const uint32_t tx0 = static_cast<uint32_t>(g.minX) / kTile;
        const uint32_t tx1 = static_cast<uint32_t>(g.maxX - 1) / kTile;
        const uint32_t ty0 = static_cast<uint32_t>(g.minY) / kTile;
        const uint32_t ty1 = static_cast<uint32_t>(g.maxY - 1) / kTile;
        for (uint32_t ty = ty0; ty <= ty1; ++ty) {
            for (uint32_t tx = tx0; tx <= tx1; ++tx) {
                tileLists[static_cast<size_t>(ty) * tilesX + tx].push_back(si);
            }
        }
    }

    const bool hasSceneDepth = opaqueSceneDepth.size() == outFb.pixelCount();
    const uint32_t totalTiles = tilesX * tilesY;

    cynnl::parallelFor(totalTiles, [&](uint32_t tBegin, uint32_t tEnd, uint32_t) {
        for (uint32_t tileId = tBegin; tileId < tEnd; ++tileId) {
            const auto& list = tileLists[tileId];
            if (list.empty()) continue;
            const uint32_t tx = tileId % tilesX;
            const uint32_t ty = tileId / tilesX;
            const uint32_t x0 = tx * kTile;
            const uint32_t y0 = ty * kTile;
            const uint32_t x1 = std::min(cam.width, x0 + kTile);
            const uint32_t y1 = std::min(cam.height, y0 + kTile);

            for (uint32_t py = y0; py < y1; ++py) {
                for (uint32_t px = x0; px < x1; ++px) {
                    const size_t pix = static_cast<size_t>(py) * cam.width + px;
                    const float sceneZ = hasSceneDepth ? opaqueSceneDepth[pix] : 1e9f;
                    const float fx = static_cast<float>(px) + 0.5f;
                    const float fy = static_cast<float>(py) + 0.5f;

                    float T = 1.0f;
                    Vec3 accAlbedo{0.0f, 0.0f, 0.0f};
                    Vec3 accNormal{0.0f, 0.0f, 0.0f};
                    float accRough = 0.0f;
                    float accTrans = 0.0f;
                    float accDepth = 0.0f;

                    for (uint32_t si : list) {
                        const auto& g = sorted[si];
                        if (g.depth >= sceneZ) break; // Early-Z against opaque scene geometry!
                        const float dx = fx - g.mean2D.x;
                        const float dy = fy - g.mean2D.y;
                        const float q = 0.5f * (g.conic00 * dx * dx + 2.0f * g.conic01 * dx * dy + g.conic11 * dy * dy);
                        if (q > 4.5f) continue; // > 3-sigma
                        const float a = std::min(kMaxAlphaClamp, g.opacityEff * std::exp(-q));
                        if (a < (1.0f / 255.0f)) continue;

                        const float w = T * a;
                        accAlbedo += g.albedo * w;
                        accNormal += g.normal * w;
                        accRough += g.roughness * w;
                        accTrans += g.translucency * w;
                        accDepth += g.depth * w;
                        T *= (1.0f - a);
                        if (T < kMinTransmittance) break;
                    }

                    const float alpha = 1.0f - T;
                    outFb.albedo[pix] = accAlbedo;
                    outFb.normal[pix] = accNormal;
                    outFb.roughness[pix] = accRough;
                    outFb.translucency[pix] = accTrans;
                    outFb.alpha[pix] = alpha;
                    outFb.depth[pix] = (alpha > 1e-4f) ? (accDepth / alpha) : 1e9f;
                }
            }
        }
    }, 8u);
}

void rasterizeGaussiansBackwardCpu(std::span<const NgsGaussian> gaussians,
                                   const Camera& cam,
                                   float mipFilterVarPx,
                                   const PbrFrameBuffer& target,
                                   const RasterLossWeights& weights,
                                   PbrFrameBuffer& outRendered,
                                   std::vector<NgsGaussianGrad>& outGrads,
                                   RasterLossBreakdown& outLoss) {
    outLoss = {};
    outGrads.assign(gaussians.size(), NgsGaussianGrad{});
    outRendered.resize(cam.width, cam.height);

    const auto sorted = projectAndSort(gaussians, cam, mipFilterVarPx);

    // 1. Tile binning
    constexpr uint32_t kTile = 16u;
    const uint32_t tilesX = (cam.width + kTile - 1u) / kTile;
    const uint32_t tilesY = (cam.height + kTile - 1u) / kTile;
    std::vector<std::vector<uint32_t>> tileLists(static_cast<size_t>(tilesX) * tilesY);

    for (uint32_t si = 0; si < static_cast<uint32_t>(sorted.size()); ++si) {
        const auto& g = sorted[si];
        const uint32_t tx0 = static_cast<uint32_t>(g.minX) / kTile;
        const uint32_t tx1 = static_cast<uint32_t>(g.maxX - 1) / kTile;
        const uint32_t ty0 = static_cast<uint32_t>(g.minY) / kTile;
        const uint32_t ty1 = static_cast<uint32_t>(g.maxY - 1) / kTile;
        for (uint32_t ty = ty0; ty <= ty1; ++ty) {
            for (uint32_t tx = tx0; tx <= tx1; ++tx) {
                tileLists[static_cast<size_t>(ty) * tilesX + tx].push_back(si);
            }
        }
    }

    // 2. Forward rasterization (identical math to SortedAlphaSplat, keeping exact per-pixel T_final)
    const size_t pixCount = outRendered.pixelCount();
    std::vector<uint32_t> pixelContribEnd(pixCount, 0u);
    std::vector<float> pixelFinalT(pixCount, 1.0f);

    const uint32_t totalTiles = tilesX * tilesY;
    cynnl::parallelFor(totalTiles, [&](uint32_t tBegin, uint32_t tEnd, uint32_t) {
        for (uint32_t tileId = tBegin; tileId < tEnd; ++tileId) {
            const auto& list = tileLists[tileId];
            if (list.empty()) continue;
            const uint32_t tx = tileId % tilesX;
            const uint32_t ty = tileId / tilesX;
            const uint32_t x0 = tx * kTile;
            const uint32_t y0 = ty * kTile;
            const uint32_t x1 = std::min(cam.width, x0 + kTile);
            const uint32_t y1 = std::min(cam.height, y0 + kTile);

            for (uint32_t py = y0; py < y1; ++py) {
                for (uint32_t px = x0; px < x1; ++px) {
                    const size_t pix = static_cast<size_t>(py) * cam.width + px;
                    const float fx = static_cast<float>(px) + 0.5f;
                    const float fy = static_cast<float>(py) + 0.5f;

                    float T = 1.0f;
                    Vec3 accAlbedo{0.0f, 0.0f, 0.0f};
                    Vec3 accNormal{0.0f, 0.0f, 0.0f};
                    float accRough = 0.0f;
                    float accTrans = 0.0f;
                    float accDepth = 0.0f;
                    uint32_t lastIdx = 0u;

                    for (uint32_t k = 0; k < static_cast<uint32_t>(list.size()); ++k) {
                        const auto& g = sorted[list[k]];
                        const float dx = fx - g.mean2D.x;
                        const float dy = fy - g.mean2D.y;
                        const float q = 0.5f * (g.conic00 * dx * dx + 2.0f * g.conic01 * dx * dy + g.conic11 * dy * dy);
                        if (q > 8.5f) continue;
                        const float rawA = g.opacityEff * std::exp(-q);
                        const float a = std::min(kMaxAlphaClamp, rawA);
                        if (a < 1e-5f) continue;

                        const float w = T * a;
                        accAlbedo += g.albedo * w;
                        accNormal += g.normal * w;
                        accRough += g.roughness * w;
                        accTrans += g.translucency * w;
                        accDepth += g.depth * w;
                        T *= (1.0f - a);
                        lastIdx = k + 1u;
                        if (T < kMinTransmittance) break;
                    }

                    const float alpha = 1.0f - T;
                    outRendered.albedo[pix] = accAlbedo;
                    outRendered.normal[pix] = accNormal;
                    outRendered.roughness[pix] = accRough;
                    outRendered.translucency[pix] = accTrans;
                    outRendered.alpha[pix] = alpha;
                    outRendered.depth[pix] = (alpha > 1e-4f) ? (accDepth / alpha) : 1e9f;
                    pixelFinalT[pix] = T;
                    pixelContribEnd[pix] = lastIdx;
                }
            }
        }
    }, 8u);

    // 3. Pixel-space loss & gradients dL/dPixel
    std::vector<Vec3> dAlbedo(pixCount, Vec3{0.0f, 0.0f, 0.0f});
    std::vector<Vec3> dNormal(pixCount, Vec3{0.0f, 0.0f, 0.0f});
    std::vector<float> dRough(pixCount, 0.0f);
    std::vector<float> dTrans(pixCount, 0.0f);
    std::vector<float> dAlpha(pixCount, 0.0f);

    const float invPix = 1.0f / static_cast<float>(std::max<size_t>(1u, pixCount));
    double lossAlbedo = 0.0, lossNormal = 0.0, lossRough = 0.0, lossTrans = 0.0, lossAlpha = 0.0;

    for (size_t i = 0; i < pixCount; ++i) {
        const float wA = weights.albedoL1 * invPix / 3.0f;
        for (uint32_t c = 0; c < 3u; ++c) {
            float g = 0.0f;
            lossAlbedo += static_cast<double>(wA * smoothAbs(outRendered.albedo[i][c] - target.albedo[i][c], g));
            dAlbedo[i][c] += wA * g;
        }
        const float wN = weights.normalL1 * invPix / 3.0f;
        for (uint32_t c = 0; c < 3u; ++c) {
            float g = 0.0f;
            lossNormal += static_cast<double>(wN * smoothAbs(outRendered.normal[i][c] - target.normal[i][c], g));
            dNormal[i][c] += wN * g;
        }
        const float wR = weights.roughnessL1 * invPix;
        {
            float g = 0.0f;
            lossRough += static_cast<double>(wR * smoothAbs(outRendered.roughness[i] - target.roughness[i], g));
            dRough[i] += wR * g;
        }
        const float wTr = weights.translucencyL1 * invPix;
        {
            float g = 0.0f;
            lossTrans += static_cast<double>(wTr * smoothAbs(outRendered.translucency[i] - target.translucency[i], g));
            dTrans[i] += wTr * g;
        }
        const float wAl = weights.alphaL1 * invPix;
        {
            float g = 0.0f;
            lossAlpha += static_cast<double>(wAl * smoothAbs(outRendered.alpha[i] - target.alpha[i], g));
            dAlpha[i] += wAl * g;
        }
    }

    const float lossSsim = computeSsimLossAndGrad(
        cam.width, cam.height, outRendered.albedo, target.albedo, weights.albedoSsim, dAlbedo);

    outLoss.albedoL1 = static_cast<float>(lossAlbedo);
    outLoss.albedoSsim = lossSsim;
    outLoss.normalL1 = static_cast<float>(lossNormal);
    outLoss.roughnessL1 = static_cast<float>(lossRough);
    outLoss.translucencyL1 = static_cast<float>(lossTrans);
    outLoss.alphaL1 = static_cast<float>(lossAlpha);

    // 4. Back-to-front per-pixel exact gradient accumulation into per-worker ProjectedGaussianGrad arrays
    const uint32_t workers = std::max(1u, cynnl::parallelWorkerCount(totalTiles, 8u));
    std::vector<std::vector<ProjectedGaussianGrad>> workerGrads(workers);
    for (auto& wg : workerGrads) {
        wg.resize(sorted.size());
    }

    cynnl::parallelForWorkers(totalTiles, workers, [&](uint32_t tBegin, uint32_t tEnd, uint32_t workerIdx) {
        auto& localGrads = workerGrads[workerIdx];
        for (uint32_t tileId = tBegin; tileId < tEnd; ++tileId) {
            const auto& list = tileLists[tileId];
            if (list.empty()) continue;
            const uint32_t tx = tileId % tilesX;
            const uint32_t ty = tileId / tilesX;
            const uint32_t x0 = tx * kTile;
            const uint32_t y0 = ty * kTile;
            const uint32_t x1 = std::min(cam.width, x0 + kTile);
            const uint32_t y1 = std::min(cam.height, y0 + kTile);

            for (uint32_t py = y0; py < y1; ++py) {
                for (uint32_t px = x0; px < x1; ++px) {
                    const size_t pix = static_cast<size_t>(py) * cam.width + px;
                    const uint32_t endK = pixelContribEnd[pix];
                    if (endK == 0u) continue;

                    const float fx = static_cast<float>(px) + 0.5f;
                    const float fy = static_cast<float>(py) + 0.5f;

                    const Vec3 dAlb = dAlbedo[pix];
                    const Vec3 dNrm = dNormal[pix];
                    const float dRgh = dRough[pix];
                    const float dTrn = dTrans[pix];
                    const float dTN = -dAlpha[pix]; // alpha = 1 - T_N

                    float T = pixelFinalT[pix];
                    float rAfter = dTN * T;

                    for (uint32_t rk = endK; rk > 0u; --rk) {
                        const uint32_t si = list[rk - 1u];
                        const auto& g = sorted[si];
                        const float dx = fx - g.mean2D.x;
                        const float dy = fy - g.mean2D.y;
                        const float q = 0.5f * (g.conic00 * dx * dx + 2.0f * g.conic01 * dx * dy + g.conic11 * dy * dy);
                        if (q > 8.5f) continue;
                        const float expQ = std::exp(-q);
                        const float rawA = g.opacityEff * expQ;
                        const bool clamped = rawA >= kMaxAlphaClamp;
                        const float a = clamped ? kMaxAlphaClamp : rawA;
                        if (a < 1e-5f) continue;

                        const float oneMinusA = std::max(1e-6f, 1.0f - a);
                        const float tPrev = T / oneMinusA;
                        const float w = tPrev * a;

                        auto& dg = localGrads[si];
                        dg.dAlbedo += dAlb * w;
                        dg.dNormal += dNrm * w;
                        dg.dRoughness += dRgh * w;
                        dg.dTranslucency += dTrn * w;

                        const float vI = dot(dAlb, g.albedo) + dot(dNrm, g.normal)
                                       + dRgh * g.roughness + dTrn * g.translucency;
                        const float dLda = tPrev * vI - rAfter / oneMinusA;

                        if (!clamped) {
                            dg.dOpacityEff += dLda * expQ;
                            const float dLdq = -dLda * rawA;
                            // dq/d(mean2D) = -C * d
                            dg.dMean2D.x += -dLdq * (g.conic00 * dx + g.conic01 * dy);
                            dg.dMean2D.y += -dLdq * (g.conic01 * dx + g.conic11 * dy);
                            dg.dConic00 += 0.5f * dLdq * dx * dx;
                            dg.dConic01 += dLdq * dx * dy;
                            dg.dConic11 += 0.5f * dLdq * dy * dy;
                        }

                        rAfter += w * vI;
                        T = tPrev;
                    }
                }
            }
        }
    });

    // Reduce worker projected gradients and chain through EWA backward to 3D Gaussians
    for (uint32_t si = 0; si < static_cast<uint32_t>(sorted.size()); ++si) {
        ProjectedGaussianGrad sum{};
        for (uint32_t w = 0; w < workers; ++w) {
            const auto& g = workerGrads[w][si];
            sum.dMean2D += g.dMean2D;
            sum.dConic00 += g.dConic00;
            sum.dConic01 += g.dConic01;
            sum.dConic11 += g.dConic11;
            sum.dOpacityEff += g.dOpacityEff;
            sum.dAlbedo += g.dAlbedo;
            sum.dNormal += g.dNormal;
            sum.dRoughness += g.dRoughness;
            sum.dTranslucency += g.dTranslucency;
        }
        const uint32_t gi = sorted[si].gaussianIndex;
        projectGaussianEwaBackward(gaussians[gi], sorted[si], cam, mipFilterVarPx, sum, outGrads[gi]);
    }

    // 5. Anti-needle scale anisotropy regularization
    double lossReg = 0.0;
    if (weights.scaleReg > 0.0f && !gaussians.empty()) {
        const float regW = weights.scaleReg / static_cast<float>(gaussians.size());
        const float maxR = std::max(1.1f, weights.maxAnisotropy);
        for (uint32_t i = 0; i < static_cast<uint32_t>(gaussians.size()); ++i) {
            const Vec3& s = gaussians[i].scale;
            const uint32_t iMax = (s.x >= s.y && s.x >= s.z) ? 0u : ((s.y >= s.z) ? 1u : 2u);
            const uint32_t iMin = (s.x <= s.y && s.x <= s.z) ? 0u : ((s.y <= s.z) ? 1u : 2u);
            const float sMax = std::max(1e-5f, s[iMax]);
            const float sMin = std::max(1e-5f, s[iMin]);
            const float ratio = sMax / sMin;
            if (ratio > maxR) {
                const float diff = ratio - maxR;
                lossReg += static_cast<double>(regW * diff * diff);
                const float dDiff = 2.0f * regW * diff;
                outGrads[i].scale[iMax] += dDiff / sMin;
                outGrads[i].scale[iMin] += -dDiff * sMax / (sMin * sMin);
            }
        }
    }
    outLoss.scaleReg = static_cast<float>(lossReg);
    outLoss.totalExact = lossAlbedo + static_cast<double>(lossSsim) + lossNormal +
                         lossRough + lossTrans + lossAlpha + lossReg;
    outLoss.total = static_cast<float>(outLoss.totalExact);
}

void rasterizeGaussiansStochasticCpu(std::span<const NgsGaussian> gaussians,
                                     const Camera& cam,
                                     float mipFilterVarPx,
                                     uint32_t frameIndex,
                                     PbrFrameBuffer& outFb,
                                     std::span<const float> opaqueSceneDepth) {
    outFb.resize(cam.width, cam.height);
    const bool hasSceneDepth = opaqueSceneDepth.size() == outFb.pixelCount();

    // ZERO SORT! Project every Gaussian independently and depth-test surviving stochastic samples.
    std::vector<ProjectedGaussian> projected;
    projected.reserve(gaussians.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(gaussians.size()); ++i) {
        ProjectedGaussian p{};
        if (projectGaussianEwa(gaussians[i], i, cam, mipFilterVarPx, p)) {
            projected.push_back(p);
        }
    }

    const size_t pixCount = outFb.pixelCount();
    std::vector<float> bestDepth(pixCount, 1e9f);
    if (hasSceneDepth) {
        std::copy(opaqueSceneDepth.begin(), opaqueSceneDepth.end(), bestDepth.begin());
    }
    std::vector<int32_t> winner(pixCount, -1);

    for (uint32_t pi = 0; pi < static_cast<uint32_t>(projected.size()); ++pi) {
        const auto& g = projected[pi];
        for (int32_t py = g.minY; py < g.maxY; ++py) {
            for (int32_t px = g.minX; px < g.maxX; ++px) {
                const size_t pix = static_cast<size_t>(py) * cam.width + static_cast<size_t>(px);
                if (g.depth >= bestDepth[pix]) continue;
                const float dx = (static_cast<float>(px) + 0.5f) - g.mean2D.x;
                const float dy = (static_cast<float>(py) + 0.5f) - g.mean2D.y;
                const float q = 0.5f * (g.conic00 * dx * dx + 2.0f * g.conic01 * dx * dy + g.conic11 * dy * dy);
                if (q > 4.5f) continue;
                const float a = std::min(kMaxAlphaClamp, g.opacityEff * std::exp(-q));
                const float xi = stochasticThreshold(static_cast<uint32_t>(px),
                                                     static_cast<uint32_t>(py),
                                                     frameIndex,
                                                     g.gaussianIndex);
                if (a > xi) {
                    bestDepth[pix] = g.depth;
                    winner[pix] = static_cast<int32_t>(pi);
                }
            }
        }
    }

    for (size_t pix = 0; pix < pixCount; ++pix) {
        if (winner[pix] >= 0) {
            const auto& g = projected[static_cast<size_t>(winner[pix])];
            outFb.albedo[pix] = g.albedo;
            outFb.normal[pix] = g.normal;
            outFb.roughness[pix] = g.roughness;
            outFb.translucency[pix] = g.translucency;
            outFb.alpha[pix] = 1.0f;
            outFb.depth[pix] = g.depth;
        }
    }
}

void relightPbrBuffer(const PbrFrameBuffer& gbuf,
                      const Camera& cam,
                      const SunLight& light,
                      std::vector<Vec3>& outRgb,
                      std::span<const float> shadowVisibility) {
    const size_t n = gbuf.pixelCount();
    outRgb.resize(n);
    const Vec3 L = normalize(light.direction, {0.0f, 1.0f, 0.0f});
    const bool hasShadow = shadowVisibility.size() == n;

    cynnl::parallelFor(gbuf.height, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t py = yBegin; py < yEnd; ++py) {
            for (uint32_t px = 0; px < gbuf.width; ++px) {
                const size_t idx = static_cast<size_t>(py) * gbuf.width + px;
                const Vec3 rayDir = cam.cameraRayDirWorld(static_cast<float>(px) + 0.5f,
                                                          static_cast<float>(py) + 0.5f);
                const float skyT = std::clamp(rayDir.y * 0.5f + 0.5f, 0.0f, 1.0f);
                const Vec3 bg = light.bgSkyHorizon * (1.0f - skyT) + light.bgSkyTop * skyT;

                const float alpha = std::clamp(gbuf.alpha[idx], 0.0f, 1.0f);
                if (alpha <= 1e-4f) {
                    outRgb[idx] = bg;
                    continue;
                }

                // Un-premultiply accumulated G-buffer channels
                const float invA = 1.0f / alpha;
                const Vec3 albedo = {
                    std::clamp(gbuf.albedo[idx].x * invA, 0.0f, 1.0f),
                    std::clamp(gbuf.albedo[idx].y * invA, 0.0f, 1.0f),
                    std::clamp(gbuf.albedo[idx].z * invA, 0.0f, 1.0f)
                };
                const Vec3 N = normalize(gbuf.normal[idx] * invA, {0.0f, 1.0f, 0.0f});
                const float rough = std::clamp(gbuf.roughness[idx] * invA, 0.04f, 1.0f);
                const float trans = std::clamp(gbuf.translucency[idx] * invA, 0.0f, 1.0f);

                const Vec3 V = -rayDir;
                const Vec3 H = normalize(V + L, N);
                const float NdotL = std::max(0.0f, dot(N, L));
                const float NdotV = std::max(1e-4f, std::abs(dot(N, V)));
                const float NdotH = std::max(0.0f, dot(N, H));
                const float VdotH = std::max(0.0f, dot(V, H));

                // GGX Microfacet Specular (dielectric F0 = 0.04)
                const float a2 = rough * rough * rough * rough;
                const float denom = NdotH * NdotH * (a2 - 1.0f) + 1.0f;
                const float D = a2 / std::max(1e-6f, kPi * denom * denom);
                const float k = (rough + 1.0f) * (rough + 1.0f) * 0.125f;
                const float gv = NdotV / (NdotV * (1.0f - k) + k);
                const float gl = NdotL / (NdotL * (1.0f - k) + k);
                const float F = 0.04f + 0.96f * std::pow(1.0f - VdotH, 5.0f);
                const float spec = (D * gv * gl * F) / std::max(1e-4f, 4.0f * NdotV * NdotL + 1e-4f);

                const float vis = hasShadow ? std::clamp(shadowVisibility[idx], 0.0f, 1.0f) : 1.0f;
                const Vec3 diffuse = albedo * ((1.0f - F) * kInvPi);
                Vec3 direct = (diffuse + Vec3(spec)) * (NdotL * light.sunIntensity * vis) * light.sunColor;

                // Foliage backlit subsurface translucency
                if (trans > 1e-4f) {
                    const float backScatter = std::pow(std::clamp(dot(V, -L), 0.0f, 1.0f), 3.0f);
                    const float wrapBack = std::max(0.0f, dot(-N, L) * 0.5f + 0.5f);
                    const Vec3 transTerm = albedo * (trans * (0.25f * wrapBack + 0.85f * backScatter) * light.sunIntensity * vis) * light.sunColor;
                    direct += transTerm;
                }

                // Hemisphere sky/ground ambient
                const float hemi = std::clamp(N.y * 0.5f + 0.5f, 0.0f, 1.0f);
                const Vec3 ambient = albedo * (light.groundColor * (1.0f - hemi) + light.skyColor * hemi) * light.ambientIntensity;

                const Vec3 shaded = direct + ambient;
                outRgb[idx] = shaded * alpha + bg * (1.0f - alpha);
            }
        }
    }, 8u);
}

GradCheckResult verifyRasterizerGradientsFiniteDiff(
    std::span<const NgsGaussian> gaussians,
    const Camera& cam,
    float mipFilterVarPx,
    const PbrFrameBuffer& target,
    const RasterLossWeights& weights,
    float eps,
    float relTol) {
    GradCheckResult res{};
    std::vector<NgsGaussian> work(gaussians.begin(), gaussians.end());
    PbrFrameBuffer rendered;
    std::vector<NgsGaussianGrad> analyticGrads;
    RasterLossBreakdown baseLoss{};
    rasterizeGaussiansBackwardCpu(work, cam, mipFilterVarPx, target, weights, rendered, analyticGrads, baseLoss);

    auto evalScalarLoss = [&]() -> double {
        PbrFrameBuffer fb;
        std::vector<NgsGaussianGrad> dummyG;
        RasterLossBreakdown lb{};
        rasterizeGaussiansBackwardCpu(work, cam, mipFilterVarPx, target, weights, fb, dummyG, lb);
        return lb.totalExact;
    };

    auto checkParam = [&](float& param, float analytic) -> float {
        const float orig = param;
        param = orig + eps;
        const double lPlus = evalScalarLoss();
        param = orig - eps;
        const double lMinus = evalScalarLoss();
        param = orig;
        const float numeric = static_cast<float>((lPlus - lMinus) / (2.0 * static_cast<double>(eps)));
        const float denom = std::max({1e-4f, std::abs(analytic), std::abs(numeric)});
        return std::abs(analytic - numeric) / denom;
    };

    for (size_t i = 0; i < work.size(); ++i) {
        for (uint32_t k = 0; k < 3u; ++k) {
            res.maxRelErrorPos = std::max(res.maxRelErrorPos, checkParam(work[i].position[k], analyticGrads[i].position[k]));
            res.maxRelErrorScale = std::max(res.maxRelErrorScale, checkParam(work[i].scale[k], analyticGrads[i].scale[k]));
            res.maxRelErrorAlbedo = std::max(res.maxRelErrorAlbedo, checkParam(work[i].albedo[k], analyticGrads[i].albedo[k]));
            res.maxRelErrorNormal = std::max(res.maxRelErrorNormal, checkParam(work[i].normal[k], analyticGrads[i].normal[k]));
        }
        res.maxRelErrorRot = std::max(res.maxRelErrorRot, checkParam(work[i].rotation.x, analyticGrads[i].rotation.x));
        res.maxRelErrorRot = std::max(res.maxRelErrorRot, checkParam(work[i].rotation.y, analyticGrads[i].rotation.y));
        res.maxRelErrorRot = std::max(res.maxRelErrorRot, checkParam(work[i].rotation.z, analyticGrads[i].rotation.z));
        res.maxRelErrorRot = std::max(res.maxRelErrorRot, checkParam(work[i].rotation.w, analyticGrads[i].rotation.w));
        res.maxRelErrorOpacity = std::max(res.maxRelErrorOpacity, checkParam(work[i].opacity, analyticGrads[i].opacity));
        res.maxRelErrorRoughness = std::max(res.maxRelErrorRoughness, checkParam(work[i].roughness, analyticGrads[i].roughness));
        res.maxRelErrorTranslucency = std::max(res.maxRelErrorTranslucency, checkParam(work[i].translucency, analyticGrads[i].translucency));
    }

    res.maxOverallRelError = std::max({
        res.maxRelErrorPos, res.maxRelErrorScale, res.maxRelErrorRot,
        res.maxRelErrorOpacity, res.maxRelErrorAlbedo, res.maxRelErrorNormal,
        res.maxRelErrorRoughness, res.maxRelErrorTranslucency
    });
    res.passed = res.maxOverallRelError <= relTol;
    return res;
}

} // namespace cyngs
