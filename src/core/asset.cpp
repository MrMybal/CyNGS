// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#include "cyngs/core/asset.hpp"

#include <algorithm>
#include <cmath>

namespace cyngs {

namespace {

inline constexpr float kScaleLogMin = -3.5f;
inline constexpr float kScaleLogMax = 1.25f;

// Smoothly maps raw scale logit to multiplier in [exp(-3.5), exp(1.25)] with exact derivative.
inline float decodeScaleFactor(float raw, float& dFactorDRaw) noexcept {
    if (raw <= kScaleLogMin) {
        dFactorDRaw = 0.0f;
        return std::exp(kScaleLogMin);
    }
    if (raw >= kScaleLogMax) {
        dFactorDRaw = 0.0f;
        return std::exp(kScaleLogMax);
    }
    const float v = std::exp(raw);
    dFactorDRaw = v;
    return v;
}

} // namespace

void packAnchorDecoderInput(const NgsAnchor& anchor,
                            const NgsDecoderConfig& cfg,
                            const Vec3& viewDirLocal,
                            float screenLodFactor,
                            uint32_t subGroup,
                            std::span<float> dstInput) noexcept {
    const uint32_t fdim = cfg.featureDim();
    for (uint32_t i = 0; i < fdim; ++i) {
        dstInput[i] = anchor.features[i];
    }
    dstInput[fdim + 0u] = viewDirLocal.x;
    dstInput[fdim + 1u] = viewDirLocal.y;
    dstInput[fdim + 2u] = viewDirLocal.z;
    dstInput[fdim + 3u] = std::clamp(screenLodFactor, 0.0f, 1.0f);
    const uint32_t evals = cfg.evalsPerAnchor();
    dstInput[fdim + 4u] = (evals > 1u)
        ? (static_cast<float>(subGroup) / static_cast<float>(evals - 1u)) * 2.0f - 1.0f
        : 0.0f;
}

Vec3 evalSphericalHarmonics(std::span<const Vec3> coeffs,
                            uint32_t degree,
                            const Vec3& dir) noexcept {
    constexpr float kC0 = 0.28209479177387814f;
    constexpr float kC1 = 0.4886025119029199f;
    constexpr float kC2_0 = 1.0925484305920792f;
    constexpr float kC2_1 = 0.31539156525252005f;
    constexpr float kC2_2 = 0.5462742152960396f;

    Vec3 c = coeffs[0] * kC0;
    if (degree >= 1u && coeffs.size() >= 4u) {
        c += coeffs[1] * (-kC1 * dir.y);
        c += coeffs[2] * ( kC1 * dir.z);
        c += coeffs[3] * (-kC1 * dir.x);
    }
    if (degree >= 2u && coeffs.size() >= 9u) {
        const float x = dir.x, y = dir.y, z = dir.z;
        c += coeffs[4] * ( kC2_0 * x * y);
        c += coeffs[5] * (-kC2_0 * y * z);
        c += coeffs[6] * ( kC2_1 * (3.0f * z * z - 1.0f));
        c += coeffs[7] * (-kC2_0 * x * z);
        c += coeffs[8] * ( kC2_2 * (x * x - y * y));
    }
    c += Vec3(0.5f);
    return {std::clamp(c.x, 0.0f, 1.0f),
            std::clamp(c.y, 0.0f, 1.0f),
            std::clamp(c.z, 0.0f, 1.0f)};
}

void unpackChildGaussian(const NgsAnchor& anchor,
                         const NgsDecoderConfig& cfg,
                         std::span<const float> raw,
                         const Vec3& viewDirLocal,
                         float lodFade,
                         NgsGaussian& outG) noexcept {
    // 0..2: bounded offset relative to anchor.baseScale
    const float ox = cfg.maxChildOffsetScale * std::tanh(raw[0]);
    const float oy = cfg.maxChildOffsetScale * std::tanh(raw[1]);
    const float oz = cfg.maxChildOffsetScale * std::tanh(raw[2]);
    outG.position = {
        anchor.position.x + ox * anchor.baseScale.x,
        anchor.position.y + oy * anchor.baseScale.y,
        anchor.position.z + oz * anchor.baseScale.z
    };

    // 3..5: scale
    float dummy = 0.0f;
    outG.scale = {
        std::max(1e-4f, anchor.baseScale.x * decodeScaleFactor(raw[3], dummy)),
        std::max(1e-4f, anchor.baseScale.y * decodeScaleFactor(raw[4], dummy)),
        std::max(1e-4f, anchor.baseScale.z * decodeScaleFactor(raw[5], dummy))
    };

    // 6..9: quaternion biased toward identity (0, 0, 0, 1)
    const Quat qRaw{raw[6], raw[7], raw[8], raw[9] + 1.0f};
    outG.rotation = normalizeQuat(qRaw);

    // 10: opacity (biased slightly positive so fresh anchors are visible during baking)
    outG.opacity = std::clamp(sigmoid(raw[10] + 0.5f) * lodFade, 0.0f, 1.0f);

    if (cfg.shading == ShadingMode::RelightablePbr) {
        // 11..13: albedo
        outG.albedo = {sigmoid(raw[11]), sigmoid(raw[12]), sigmoid(raw[13])};
        // 14..16: normal (biased toward +Y to avoid zero vector on zero init)
        const Vec3 nRaw{raw[14], raw[15] + 0.25f, raw[16]};
        outG.normal = normalize(nRaw, {0.0f, 1.0f, 0.0f});
        // 17: roughness in [0.04, 1.0]
        outG.roughness = 0.04f + 0.96f * sigmoid(raw[17]);
        // 18: translucency in [0, 1]
        outG.translucency = sigmoid(raw[18] - 1.0f);
    } else {
        const uint32_t deg = (cfg.shading == ShadingMode::BakedShL2) ? 2u : 1u;
        const uint32_t nCoeffs = (deg == 2u) ? 9u : 4u;
        for (uint32_t c = 0; c < nCoeffs; ++c) {
            outG.shCoeffs[c] = {raw[11u + c * 3u + 0u],
                                raw[11u + c * 3u + 1u],
                                raw[11u + c * 3u + 2u]};
        }
        outG.albedo = evalSphericalHarmonics(outG.shCoeffs, deg, viewDirLocal);
        outG.normal = {0.0f, 1.0f, 0.0f};
        outG.roughness = 1.0f;
        outG.translucency = 0.0f;
    }
}

void unpackChildGaussianBackward(const NgsAnchor& anchor,
                                 const NgsDecoderConfig& cfg,
                                 std::span<const float> raw,
                                 float lodFade,
                                 const NgsGaussianGrad& dG,
                                 std::span<float> dRaw,
                                 Vec3& dAnchorPos,
                                 Vec3& dAnchorBaseScale) noexcept {
    // 0..2: position = anchor.pos + maxOff * tanh(raw[0..2]) * anchor.baseScale
    for (uint32_t k = 0; k < 3u; ++k) {
        const float th = std::tanh(raw[k]);
        const float off = cfg.maxChildOffsetScale * th;
        const float dPos = dG.position[k];
        dAnchorPos[k] += dPos;
        dAnchorBaseScale[k] += dPos * off;
        dRaw[k] += dPos * anchor.baseScale[k] * cfg.maxChildOffsetScale * (1.0f - th * th);
    }

    // 3..5: scale = anchor.baseScale * exp(clamp(raw[3..5]))
    for (uint32_t k = 0; k < 3u; ++k) {
        float dFac = 0.0f;
        const float fac = decodeScaleFactor(raw[3u + k], dFac);
        const float dS = dG.scale[k];
        dAnchorBaseScale[k] += dS * fac;
        dRaw[3u + k] += dS * anchor.baseScale[k] * dFac;
    }

    // 6..9: q = qRaw / ||qRaw||
    {
        const float qx = raw[6], qy = raw[7], qz = raw[8], qw = raw[9] + 1.0f;
        const float n2 = qx * qx + qy * qy + qz * qz + qw * qw;
        if (n2 > 1e-16f) {
            const float invN = 1.0f / std::sqrt(n2);
            const float ux = qx * invN, uy = qy * invN, uz = qz * invN, uw = qw * invN;
            const float proj = dG.rotation.x * ux + dG.rotation.y * uy +
                               dG.rotation.z * uz + dG.rotation.w * uw;
            dRaw[6] += (dG.rotation.x - proj * ux) * invN;
            dRaw[7] += (dG.rotation.y - proj * uy) * invN;
            dRaw[8] += (dG.rotation.z - proj * uz) * invN;
            dRaw[9] += (dG.rotation.w - proj * uw) * invN;
        }
    }

    // 10: opacity = sigmoid(raw[10] + 0.5) * lodFade
    {
        const float s = sigmoid(raw[10] + 0.5f);
        dRaw[10] += dG.opacity * lodFade * s * (1.0f - s);
    }

    if (cfg.shading == ShadingMode::RelightablePbr) {
        // 11..13: albedo = sigmoid(raw[11..13])
        for (uint32_t k = 0; k < 3u; ++k) {
            const float a = sigmoid(raw[11u + k]);
            dRaw[11u + k] += dG.albedo[k] * a * (1.0f - a);
        }
        // 14..16: normal = normalize(raw[14], raw[15] + 0.25, raw[16])
        {
            const Vec3 nRaw{raw[14], raw[15] + 0.25f, raw[16]};
            const float n2 = lengthSq(nRaw);
            if (n2 > 1e-16f) {
                const float invN = 1.0f / std::sqrt(n2);
                const Vec3 u = nRaw * invN;
                const float proj = dot(dG.normal, u);
                dRaw[14] += (dG.normal.x - proj * u.x) * invN;
                dRaw[15] += (dG.normal.y - proj * u.y) * invN;
                dRaw[16] += (dG.normal.z - proj * u.z) * invN;
            }
        }
        // 17: roughness = 0.04 + 0.96 * sigmoid(raw[17])
        {
            const float sr = sigmoid(raw[17]);
            dRaw[17] += dG.roughness * 0.96f * sr * (1.0f - sr);
        }
        // 18: translucency = sigmoid(raw[18] - 1.0)
        {
            const float st = sigmoid(raw[18] - 1.0f);
            dRaw[18] += dG.translucency * st * (1.0f - st);
        }
    }
}

NgsGaussian transformGaussian(const NgsGaussian& localG,
                              const Mat4& localToWorld,
                              uint32_t instanceId) noexcept {
    NgsGaussian g = localG;
    g.sourceInstance = instanceId;
    g.position = transformPoint(localToWorld, localG.position);

    // Extract linear 3x3 = R_inst * diag(s_inst) (assuming orthogonal rotation + positive scale)
    const Mat3 lin = upper3x3(localToWorld);
    const Vec3 c0{lin(0, 0), lin(1, 0), lin(2, 0)};
    const Vec3 c1{lin(0, 1), lin(1, 1), lin(2, 1)};
    const Vec3 c2{lin(0, 2), lin(1, 2), lin(2, 2)};
    const float sx = std::max(1e-6f, length(c0));
    const float sy = std::max(1e-6f, length(c1));
    const float sz = std::max(1e-6f, length(c2));

    g.scale = {localG.scale.x * sx, localG.scale.y * sy, localG.scale.z * sz};

    Mat3 rInst{};
    rInst(0, 0) = c0.x / sx; rInst(1, 0) = c0.y / sx; rInst(2, 0) = c0.z / sx;
    rInst(0, 1) = c1.x / sy; rInst(1, 1) = c1.y / sy; rInst(2, 1) = c1.z / sy;
    rInst(0, 2) = c2.x / sz; rInst(1, 2) = c2.y / sz; rInst(2, 2) = c2.z / sz;

    // Compose rotation matrices -> quaternion
    const Mat3 rWorld = mul(rInst, quatToMat3(localG.rotation));
    const float trace = rWorld(0, 0) + rWorld(1, 1) + rWorld(2, 2);
    Quat q{};
    if (trace > 0.0f) {
        const float s = 2.0f * std::sqrt(trace + 1.0f);
        q.w = 0.25f * s;
        q.x = (rWorld(2, 1) - rWorld(1, 2)) / s;
        q.y = (rWorld(0, 2) - rWorld(2, 0)) / s;
        q.z = (rWorld(1, 0) - rWorld(0, 1)) / s;
    } else if (rWorld(0, 0) > rWorld(1, 1) && rWorld(0, 0) > rWorld(2, 2)) {
        const float s = 2.0f * std::sqrt(1.0f + rWorld(0, 0) - rWorld(1, 1) - rWorld(2, 2));
        q.w = (rWorld(2, 1) - rWorld(1, 2)) / s;
        q.x = 0.25f * s;
        q.y = (rWorld(0, 1) + rWorld(1, 0)) / s;
        q.z = (rWorld(0, 2) + rWorld(2, 0)) / s;
    } else if (rWorld(1, 1) > rWorld(2, 2)) {
        const float s = 2.0f * std::sqrt(1.0f + rWorld(1, 1) - rWorld(0, 0) - rWorld(2, 2));
        q.w = (rWorld(0, 2) - rWorld(2, 0)) / s;
        q.x = (rWorld(0, 1) + rWorld(1, 0)) / s;
        q.y = 0.25f * s;
        q.z = (rWorld(1, 2) + rWorld(2, 1)) / s;
    } else {
        const float s = 2.0f * std::sqrt(1.0f + rWorld(2, 2) - rWorld(0, 0) - rWorld(1, 1));
        q.w = (rWorld(1, 0) - rWorld(0, 1)) / s;
        q.x = (rWorld(0, 2) + rWorld(2, 0)) / s;
        q.y = (rWorld(1, 2) + rWorld(2, 1)) / s;
        q.z = 0.25f * s;
    }
    g.rotation = normalizeQuat(q);
    g.normal = normalize(mul(rInst, localG.normal), {0.0f, 1.0f, 0.0f});
    return g;
}

LodSelection selectContinuousLod(const NgsAsset& asset,
                                 float projectedDiameterPx,
                                 float lodBias) noexcept {
    LodSelection sel{};
    const uint32_t numLods = static_cast<uint32_t>(asset.lodLevels.size());
    if (numLods == 0u) {
        return sel;
    }
    // lodBias shifts effective projected screen size exponentially (e.g. +1 = 2x finer)
    const float effectivePx = std::max(0.5f, projectedDiameterPx * std::pow(2.0f, lodBias));
    sel.screenLodFactor = std::clamp(std::log2(effectivePx + 1.0f) / 10.0f, 0.0f, 1.0f);

    if (numLods == 1u) {
        sel.primaryLod = 0u;
        sel.primaryWeight = 1.0f;
        return sel;
    }

    // Find which LOD band effectivePx falls into, with a 25% smooth cross-fade zone
    for (uint32_t l = 0; l < numLods; ++l) {
        const auto& lvl = asset.lodLevels[l];
        if (effectivePx >= lvl.minScreenPixels || l + 1u == numLods) {
            sel.primaryLod = l;
            sel.primaryWeight = 1.0f;
            sel.secondaryLod = l;
            sel.secondaryWeight = 0.0f;
            // Smooth cross-fade into the next coarser LOD near minScreenPixels
            if (l + 1u < numLods && lvl.minScreenPixels > 0.0f) {
                const float fadeTop = lvl.minScreenPixels * 1.35f;
                const float fadeBot = lvl.minScreenPixels * 0.85f;
                if (effectivePx < fadeTop && effectivePx > fadeBot) {
                    const float t = (effectivePx - fadeBot) / (fadeTop - fadeBot);
                    sel.primaryWeight = t;
                    sel.secondaryLod = l + 1u;
                    sel.secondaryWeight = 1.0f - t;
                }
            }
            return sel;
        }
    }
    sel.primaryLod = numLods - 1u;
    sel.primaryWeight = 1.0f;
    return sel;
}

} // namespace cyngs
