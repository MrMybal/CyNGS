// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#include "cyngs/core/ewa.hpp"

#include <algorithm>
#include <cmath>

namespace cyngs {

namespace {
inline constexpr float kDetEps = 1e-8f;
} // namespace

Mat3 computeCovariance3D(const Vec3& scale, const Quat& rotation) noexcept {
    const Mat3 R = quatToMat3(rotation);
    Mat3 M{};
    for (uint32_t r = 0; r < 3u; ++r) {
        M(r, 0) = R(r, 0) * scale.x;
        M(r, 1) = R(r, 1) * scale.y;
        M(r, 2) = R(r, 2) * scale.z;
    }
    return mul(M, transpose(M));
}

bool projectGaussianEwa(const NgsGaussian& g,
                        uint32_t gaussianIndex,
                        const Camera& cam,
                        float mipFilterVarPx,
                        ProjectedGaussian& outProj) noexcept {
    outProj = {};
    outProj.visible = false;
    if (g.opacity <= 1e-4f) {
        return false;
    }

    const Vec3 t = cam.worldToCamera(g.position);
    if (t.z <= cam.nearPlane || t.z >= cam.farPlane) {
        return false;
    }

    const float invZ = 1.0f / t.z;
    const float u = cam.fx * t.x * invZ + cam.cx;
    const float v = cam.fy * t.y * invZ + cam.cy;

    // Frustum guard band for stable perspective Jacobian
    const float limX = 1.3f * (cam.cx / cam.fx) * t.z;
    const float limY = 1.3f * (cam.cy / cam.fy) * t.z;
    const float txClamped = std::clamp(t.x, -limX, limX);
    const float tyClamped = std::clamp(t.y, -limY, limY);

    const float invZ2 = invZ * invZ;
    // J is 2x3:
    //   [ fx/z,   0,   -fx*tx'/z^2 ]
    //   [   0,  fy/z,  -fy*ty'/z^2 ]
    const float j00 = cam.fx * invZ;
    const float j02 = -cam.fx * txClamped * invZ2;
    const float j11 = cam.fy * invZ;
    const float j12 = -cam.fy * tyClamped * invZ2;

    // T = J * viewRot (2x3)
    const Mat3& Rv = cam.viewRot;
    float T[2][3];
    for (uint32_t c = 0; c < 3u; ++c) {
        T[0][c] = j00 * Rv(0, c) + j02 * Rv(2, c);
        T[1][c] = j11 * Rv(1, c) + j12 * Rv(2, c);
    }

    const Mat3 cov3 = computeCovariance3D(g.scale, g.rotation);

    // P = T * cov3 (2x3)
    float P[2][3];
    for (uint32_t r = 0; r < 2u; ++r) {
        for (uint32_t c = 0; c < 3u; ++c) {
            P[r][c] = T[r][0] * cov3(0, c) + T[r][1] * cov3(1, c) + T[r][2] * cov3(2, c);
        }
    }

    // Sigma_raw = P * T^T (symmetric 2x2)
    const float a = std::max(0.0f, P[0][0] * T[0][0] + P[0][1] * T[0][1] + P[0][2] * T[0][2]);
    const float b = P[0][0] * T[1][0] + P[0][1] * T[1][1] + P[0][2] * T[1][2];
    const float c = std::max(0.0f, P[1][0] * T[1][0] + P[1][1] * T[1][1] + P[1][2] * T[1][2]);

    // Mip-Splatting anti-aliasing filter: Sigma_eff = Sigma_raw + s_px^2 * I
    const float s2 = std::max(0.0f, mipFilterVarPx);
    const float aEff = a + s2;
    const float cEff = c + s2;
    const float detEff = aEff * cEff - b * b;
    if (!(detEff > 1e-12f)) {
        return false;
    }

    float mipComp = 1.0f;
    if (s2 > 0.0f) {
        const float detRaw = std::max(0.0f, a * c - b * b) + kDetEps;
        mipComp = std::sqrt(std::clamp(detRaw / detEff, 0.0f, 1.0f));
    }
    const float alphaEff = g.opacity * mipComp;
    if (alphaEff <= 1e-4f) {
        return false;
    }

    const float invDet = 1.0f / detEff;
    const float conic00 =  cEff * invDet;
    const float conic01 = -b    * invDet;
    const float conic11 =  aEff * invDet;

    // 3.5-sigma bounding radius from largest eigenvalue of Sigma_eff (smooth tail past 3-sigma)
    const float mid = 0.5f * (aEff + cEff);
    const float disc = std::sqrt(std::max(0.0f, mid * mid - detEff));
    const float lambdaMax = mid + disc;
    const float radius = std::ceil(3.5f * std::sqrt(std::max(0.0f, lambdaMax)));
    if (radius <= 0.0f || radius > static_cast<float>(std::max(cam.width, cam.height)) * 4.0f) {
        return false;
    }

    const int32_t minX = std::max<int32_t>(0, static_cast<int32_t>(std::floor(u - radius)));
    const int32_t maxX = std::min<int32_t>(static_cast<int32_t>(cam.width), static_cast<int32_t>(std::ceil(u + radius)));
    const int32_t minY = std::max<int32_t>(0, static_cast<int32_t>(std::floor(v - radius)));
    const int32_t maxY = std::min<int32_t>(static_cast<int32_t>(cam.height), static_cast<int32_t>(std::ceil(v + radius)));
    if (minX >= maxX || minY >= maxY) {
        return false;
    }

    outProj.gaussianIndex = gaussianIndex;
    outProj.mean2D = {u, v};
    outProj.depth = t.z;
    outProj.covRaw00 = a;
    outProj.covRaw01 = b;
    outProj.covRaw11 = c;
    outProj.conic00 = conic00;
    outProj.conic01 = conic01;
    outProj.conic11 = conic11;
    outProj.opacityEff = alphaEff;
    outProj.mipCompensation = mipComp;
    outProj.radiusPx = radius;
    outProj.minX = minX;
    outProj.minY = minY;
    outProj.maxX = maxX;
    outProj.maxY = maxY;
    outProj.albedo = g.albedo;
    outProj.normal = g.normal;
    outProj.roughness = g.roughness;
    outProj.translucency = g.translucency;
    outProj.visible = true;
    return true;
}

void projectGaussianEwaBackward(const NgsGaussian& g,
                                const ProjectedGaussian& proj,
                                const Camera& cam,
                                float mipFilterVarPx,
                                const ProjectedGaussianGrad& dProj,
                                NgsGaussianGrad& outGrad) noexcept {
    if (!proj.visible) return;

    // Pass-through PBR attribute gradients
    outGrad.albedo += dProj.dAlbedo;
    outGrad.normal += dProj.dNormal;
    outGrad.roughness += dProj.dRoughness;
    outGrad.translucency += dProj.dTranslucency;

    // 1. Opacity and Mip-Splatting factor gradient
    outGrad.opacity += dProj.dOpacityEff * proj.mipCompensation;
    const float dMip = dProj.dOpacityEff * g.opacity;

    // 2. Conic C = Sigma_eff^-1 -> G_Sigma_eff = -C * G_C * C
    const float c00 = proj.conic00;
    const float c01 = proj.conic01;
    const float c11 = proj.conic11;
    const float gc00 = dProj.dConic00;
    const float gc01 = 0.5f * dProj.dConic01;
    const float gc11 = dProj.dConic11;

    // B = C * G_C
    const float b00 = c00 * gc00 + c01 * gc01;
    const float b01 = c00 * gc01 + c01 * gc11;
    const float b10 = c01 * gc00 + c11 * gc01;
    const float b11 = c01 * gc01 + c11 * gc11;

    // G_Sigma_eff = -B * C (symmetric 2x2)
    float dA = -(b00 * c00 + b01 * c01);
    float dC = -(b10 * c01 + b11 * c11);
    float dB = -2.0f * (b00 * c01 + b01 * c11); // scalar derivative w.r.t. off-diagonal b

    const float s2 = std::max(0.0f, mipFilterVarPx);
    const float a = proj.covRaw00;
    const float b = proj.covRaw01;
    const float c = proj.covRaw11;
    const float aEff = a + s2;
    const float cEff = c + s2;
    const float detEff = aEff * cEff - b * b;

    if (s2 > 0.0f && detEff > 1e-12f && proj.mipCompensation > 1e-7f) {
        const float detRawNoEps = a * c - b * b;
        const float detRaw = std::max(0.0f, detRawNoEps) + kDetEps;
        const float coeffEff = -0.5f * dMip * proj.mipCompensation / detEff;
        dA += coeffEff * cEff;
        dC += coeffEff * aEff;
        dB += coeffEff * (-2.0f * b);
        if (detRawNoEps > 0.0f) {
            const float coeffRaw = 0.5f * dMip * proj.mipCompensation / detRaw;
            dA += coeffRaw * c;
            dC += coeffRaw * a;
            dB += coeffRaw * (-2.0f * b);
        }
    }

    // Symmetric sensitivity matrix G_Sigma for Sigma_raw: tr(G_Sigma * dSigma_raw) = dA*da + dB*db + dC*dc
    const float gs00 = dA;
    const float gs01 = 0.5f * dB;
    const float gs11 = dC;

    // Recompute T = J * viewRot and cov3
    const Vec3 t = cam.worldToCamera(g.position);
    const float invZ = 1.0f / t.z;
    const float invZ2 = invZ * invZ;
    const float limX = 1.3f * (cam.cx / cam.fx) * t.z;
    const float limY = 1.3f * (cam.cy / cam.fy) * t.z;
    const bool clampX = (t.x < -limX || t.x > limX);
    const bool clampY = (t.y < -limY || t.y > limY);
    const float txClamped = std::clamp(t.x, -limX, limX);
    const float tyClamped = std::clamp(t.y, -limY, limY);

    const float j00 = cam.fx * invZ;
    const float j02 = -cam.fx * txClamped * invZ2;
    const float j11 = cam.fy * invZ;
    const float j12 = -cam.fy * tyClamped * invZ2;

    const Mat3& Rv = cam.viewRot;
    float T[2][3];
    for (uint32_t col = 0; col < 3u; ++col) {
        T[0][col] = j00 * Rv(0, col) + j02 * Rv(2, col);
        T[1][col] = j11 * Rv(1, col) + j12 * Rv(2, col);
    }

    // Reconstruct R, M = R * diag(s), cov3 = M * M^T
    const Quat q = normalizeQuat(g.rotation);
    const Mat3 R = quatToMat3(q);
    Mat3 M{};
    for (uint32_t r = 0; r < 3u; ++r) {
        M(r, 0) = R(r, 0) * g.scale.x;
        M(r, 1) = R(r, 1) * g.scale.y;
        M(r, 2) = R(r, 2) * g.scale.z;
    }
    const Mat3 cov3 = mul(M, transpose(M));

    // 3. G_cov3 = T^T * G_Sigma * T (symmetric 3x3)
    float GTmp[2][3];
    for (uint32_t col = 0; col < 3u; ++col) {
        GTmp[0][col] = gs00 * T[0][col] + gs01 * T[1][col];
        GTmp[1][col] = gs01 * T[0][col] + gs11 * T[1][col];
    }
    Mat3 gCov3{};
    for (uint32_t r = 0; r < 3u; ++r) {
        for (uint32_t col = 0; col < 3u; ++col) {
            gCov3(r, col) = T[0][r] * GTmp[0][col] + T[1][r] * GTmp[1][col];
        }
    }

    // 4. G_T = 2 * G_Sigma * T * cov3 (2x3) -> G_J = G_T * Rv^T (2x3)
    float gT[2][3];
    for (uint32_t r = 0; r < 2u; ++r) {
        for (uint32_t col = 0; col < 3u; ++col) {
            gT[r][col] = 2.0f * (GTmp[r][0] * cov3(0, col) + GTmp[r][1] * cov3(1, col) + GTmp[r][2] * cov3(2, col));
        }
    }
    const float gJ00 = gT[0][0] * Rv(0, 0) + gT[0][1] * Rv(0, 1) + gT[0][2] * Rv(0, 2);
    const float gJ02 = gT[0][0] * Rv(2, 0) + gT[0][1] * Rv(2, 1) + gT[0][2] * Rv(2, 2);
    const float gJ11 = gT[1][0] * Rv(1, 0) + gT[1][1] * Rv(1, 1) + gT[1][2] * Rv(1, 2);
    const float gJ12 = gT[1][0] * Rv(2, 0) + gT[1][1] * Rv(2, 1) + gT[1][2] * Rv(2, 2);

    // 5. Camera-space point t -> world position
    const float invZ3 = invZ2 * invZ;
    float dTx = dProj.dMean2D.x * cam.fx * invZ;
    float dTy = dProj.dMean2D.y * cam.fy * invZ;
    float dTz = -dProj.dMean2D.x * cam.fx * t.x * invZ2
                -dProj.dMean2D.y * cam.fy * t.y * invZ2
                -gJ00 * cam.fx * invZ2
                -gJ11 * cam.fy * invZ2;
    if (!clampX) {
        dTx += gJ02 * (-cam.fx * invZ2);
        dTz += gJ02 * (2.0f * cam.fx * txClamped * invZ3);
    } else {
        dTz += gJ02 * (cam.fx * txClamped * invZ3);
    }
    if (!clampY) {
        dTy += gJ12 * (-cam.fy * invZ2);
        dTz += gJ12 * (2.0f * cam.fy * tyClamped * invZ3);
    } else {
        dTz += gJ12 * (cam.fy * tyClamped * invZ3);
    }
    outGrad.position += mulTranspose(Rv, Vec3{dTx, dTy, dTz});

    // 6. Scale & Rotation gradients from G_cov3 (cov3 = M * M^T => G_M = 2 * G_cov3 * M)
    const Mat3 gM = mul(gCov3, M);
    for (uint32_t r = 0; r < 3u; ++r) {
        outGrad.scale.x += 2.0f * gM(r, 0) * R(r, 0);
        outGrad.scale.y += 2.0f * gM(r, 1) * R(r, 1);
        outGrad.scale.z += 2.0f * gM(r, 2) * R(r, 2);
    }

    Mat3 gR{};
    for (uint32_t r = 0; r < 3u; ++r) {
        gR(r, 0) = 2.0f * gM(r, 0) * g.scale.x;
        gR(r, 1) = 2.0f * gM(r, 1) * g.scale.y;
        gR(r, 2) = 2.0f * gM(r, 2) * g.scale.z;
    }

    // Exact derivatives of R(q) w.r.t. normalized quaternion q = (x, y, z, w)
    const float qx = q.x, qy = q.y, qz = q.z, qw = q.w;
    const float dQx = 2.0f * (
        gR(0, 1) * qy + gR(0, 2) * qz +
        gR(1, 0) * qy - 2.0f * gR(1, 1) * qx - gR(1, 2) * qw +
        gR(2, 0) * qz + gR(2, 1) * qw - 2.0f * gR(2, 2) * qx
    );
    const float dQy = 2.0f * (
        -2.0f * gR(0, 0) * qy + gR(0, 1) * qx + gR(0, 2) * qw +
        gR(1, 0) * qx + gR(1, 2) * qz -
        gR(2, 0) * qw + gR(2, 1) * qz - 2.0f * gR(2, 2) * qy
    );
    const float dQz = 2.0f * (
        -2.0f * gR(0, 0) * qz - gR(0, 1) * qw + gR(0, 2) * qx +
        gR(1, 0) * qw - 2.0f * gR(1, 1) * qz + gR(1, 2) * qy +
        gR(2, 0) * qx + gR(2, 1) * qy
    );
    const float dQw = 2.0f * (
        -gR(0, 1) * qz + gR(0, 2) * qy +
        gR(1, 0) * qz - gR(1, 2) * qx -
        gR(2, 0) * qy + gR(2, 1) * qx
    );

    // Project through normalizeQuat(g.rotation)
    const float n2 = g.rotation.x * g.rotation.x + g.rotation.y * g.rotation.y +
                     g.rotation.z * g.rotation.z + g.rotation.w * g.rotation.w;
    const float invN = (n2 > 1e-20f) ? (1.0f / std::sqrt(n2)) : 1.0f;
    const float projDot = dQx * qx + dQy * qy + dQz * qz + dQw * qw;
    outGrad.rotation.x += (dQx - projDot * qx) * invN;
    outGrad.rotation.y += (dQy - projDot * qy) * invN;
    outGrad.rotation.z += (dQz - projDot * qz) * invN;
    outGrad.rotation.w += (dQw - projDot * qw) * invN;
}

} // namespace cyngs
