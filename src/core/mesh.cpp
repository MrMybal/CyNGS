// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#include "cyngs/core/mesh.hpp"
#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <random>
#include <sstream>

namespace cyngs {

namespace {

inline float hash3(int x, int y, int z, uint32_t seed) noexcept {
    uint32_t h = static_cast<uint32_t>(x) * 374761393u +
                 static_cast<uint32_t>(y) * 668265263u +
                 static_cast<uint32_t>(z) * 2147483647u +
                 seed * 1274126177u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= (h >> 16u);
    return static_cast<float>(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

inline float valueNoise3D(const Vec3& p, uint32_t seed) noexcept {
    const int ix = static_cast<int>(std::floor(p.x));
    const int iy = static_cast<int>(std::floor(p.y));
    const int iz = static_cast<int>(std::floor(p.z));
    const float fx = p.x - static_cast<float>(ix);
    const float fy = p.y - static_cast<float>(iy);
    const float fz = p.z - static_cast<float>(iz);
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uy = fy * fy * (3.0f - 2.0f * fy);
    const float uz = fz * fz * (3.0f - 2.0f * fz);

    auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };
    const float c000 = hash3(ix,     iy,     iz,     seed);
    const float c100 = hash3(ix + 1, iy,     iz,     seed);
    const float c010 = hash3(ix,     iy + 1, iz,     seed);
    const float c110 = hash3(ix + 1, iy + 1, iz,     seed);
    const float c001 = hash3(ix,     iy,     iz + 1, seed);
    const float c101 = hash3(ix + 1, iy,     iz + 1, seed);
    const float c011 = hash3(ix,     iy + 1, iz + 1, seed);
    const float c111 = hash3(ix + 1, iy + 1, iz + 1, seed);

    const float x00 = lerp(c000, c100, ux);
    const float x10 = lerp(c010, c110, ux);
    const float x01 = lerp(c001, c101, ux);
    const float x11 = lerp(c011, c111, ux);
    return lerp(lerp(x00, x10, uy), lerp(x01, x11, uy), uz);
}

inline float fbm3D(const Vec3& p, uint32_t octaves, uint32_t seed) noexcept {
    float sum = 0.0f;
    float amp = 0.5f;
    float freq = 1.0f;
    float norm = 0.0f;
    for (uint32_t i = 0; i < octaves; ++i) {
        sum += amp * valueNoise3D(p * freq, seed + i * 97u);
        norm += amp;
        amp *= 0.5f;
        freq *= 2.03f;
    }
    return sum / std::max(1e-6f, norm);
}

void buildOrthonormalBasis(const Vec3& n, Vec3& t, Vec3& b) noexcept {
    const Vec3 up = (std::abs(n.y) < 0.9f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
    t = normalize(cross(up, n));
    b = normalize(cross(n, t));
}

void appendCylinderSegment(PbrMesh& mesh,
                           const Vec3& p0,
                           const Vec3& p1,
                           float r0,
                           float r1,
                           uint32_t radialSegs,
                           uint32_t heightSegs,
                           const Vec3& baseColor,
                           float roughness,
                           uint32_t noiseSeed) {
    const Vec3 axis = p1 - p0;
    const float len = length(axis);
    if (len < 1e-5f) return;
    const Vec3 dir = axis / len;
    Vec3 t{}, b{};
    buildOrthonormalBasis(dir, t, b);

    const uint32_t baseVert = static_cast<uint32_t>(mesh.vertices.size());
    for (uint32_t h = 0; h <= heightSegs; ++h) {
        const float v = static_cast<float>(h) / static_cast<float>(heightSegs);
        const Vec3 center = p0 + axis * v;
        const float r = r0 + (r1 - r0) * v;
        for (uint32_t s = 0; s < radialSegs; ++s) {
            const float ang = (static_cast<float>(s) / static_cast<float>(radialSegs)) * kTwoPi;
            const Vec3 radial = t * std::cos(ang) + b * std::sin(ang);
            const float barkNoise = 0.88f + 0.24f * valueNoise3D(center * 3.5f + radial * 2.0f, noiseSeed);
            const Vec3 pos = center + radial * (r * barkNoise);
            const float shade = 0.78f + 0.42f * valueNoise3D(pos * 4.0f, noiseSeed + 17u);
            MeshVertex mv{};
            mv.position = pos;
            mv.normal = normalize(radial);
            mv.albedo = {
                std::clamp(baseColor.x * shade, 0.02f, 0.95f),
                std::clamp(baseColor.y * shade, 0.02f, 0.95f),
                std::clamp(baseColor.z * shade, 0.02f, 0.95f)
            };
            mv.roughness = roughness;
            mv.translucency = 0.0f;
            mesh.vertices.push_back(mv);
        }
    }

    for (uint32_t h = 0; h < heightSegs; ++h) {
        for (uint32_t s = 0; s < radialSegs; ++s) {
            const uint32_t sNext = (s + 1u) % radialSegs;
            const uint32_t i00 = baseVert + h * radialSegs + s;
            const uint32_t i10 = baseVert + h * radialSegs + sNext;
            const uint32_t i01 = baseVert + (h + 1u) * radialSegs + s;
            const uint32_t i11 = baseVert + (h + 1u) * radialSegs + sNext;
            mesh.indices.push_back(i00);
            mesh.indices.push_back(i10);
            mesh.indices.push_back(i11);
            mesh.indices.push_back(i00);
            mesh.indices.push_back(i11);
            mesh.indices.push_back(i01);
        }
    }
}

// Appends a diamond-shaped double-sided leaf quad (2 triangles) with realistic foliage PBR
void appendLeafQuad(PbrMesh& mesh,
                    const Vec3& center,
                    const Vec3& right,
                    const Vec3& up,
                    const Vec3& normal,
                    float halfW,
                    float halfH,
                    const Vec3& albedo,
                    float roughness,
                    float translucency) {
    const uint32_t v0 = static_cast<uint32_t>(mesh.vertices.size());
    const Vec3 p0 = center - up * halfH;
    const Vec3 p1 = center + right * halfW;
    const Vec3 p2 = center + up * halfH;
    const Vec3 p3 = center - right * halfW;

    const Vec3 n = normalize(normal);
    mesh.vertices.push_back({p0, n, albedo * 0.85f, roughness, translucency});
    mesh.vertices.push_back({p1, n, albedo,         roughness, translucency});
    mesh.vertices.push_back({p2, n, albedo * 1.12f, roughness, translucency});
    mesh.vertices.push_back({p3, n, albedo,         roughness, translucency});

    mesh.indices.push_back(v0 + 0u);
    mesh.indices.push_back(v0 + 1u);
    mesh.indices.push_back(v0 + 2u);
    mesh.indices.push_back(v0 + 0u);
    mesh.indices.push_back(v0 + 2u);
    mesh.indices.push_back(v0 + 3u);
}

void appendBox(PbrMesh& mesh,
               const Vec3& center,
               const Vec3& halfExt,
               const Vec3& albedo,
               float roughness,
               uint32_t seed) {
    struct Face { Vec3 n, u, v; };
    static constexpr std::array<Face, 6> kFaces = {{
        {{ 1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
        {{-1, 0, 0}, {0, 1, 0}, {0, 0,-1}},
        {{ 0, 1, 0}, {1, 0, 0}, {0, 0,-1}},
        {{ 0,-1, 0}, {1, 0, 0}, {0, 0, 1}},
        {{ 0, 0, 1}, {1, 0, 0}, {0, 1, 0}},
        {{ 0, 0,-1}, {-1,0, 0}, {0, 1, 0}}
    }};
    for (const auto& f : kFaces) {
        const uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
        const Vec3 fc = center + f.n * halfExt;
        const Vec3 du = f.u * halfExt;
        const Vec3 dv = f.v * halfExt;
        const std::array<Vec3, 4> corners = {fc - du - dv, fc + du - dv, fc + du + dv, fc - du + dv};
        for (const Vec3& p : corners) {
            const float nVal = 0.84f + 0.30f * fbm3D(p * 1.8f, 3u, seed);
            mesh.vertices.push_back({p, f.n, albedo * nVal, roughness, 0.0f});
        }
        mesh.indices.push_back(base + 0u); mesh.indices.push_back(base + 1u); mesh.indices.push_back(base + 2u);
        mesh.indices.push_back(base + 0u); mesh.indices.push_back(base + 2u); mesh.indices.push_back(base + 3u);
    }
}

void recomputeVertexNormals(PbrMesh& mesh) {
    std::vector<Vec3> acc(mesh.vertices.size(), Vec3{0.0f, 0.0f, 0.0f});
    for (size_t i = 0; i + 2u < mesh.indices.size(); i += 3u) {
        const uint32_t i0 = mesh.indices[i + 0u];
        const uint32_t i1 = mesh.indices[i + 1u];
        const uint32_t i2 = mesh.indices[i + 2u];
        const Vec3 n = cross(mesh.vertices[i1].position - mesh.vertices[i0].position,
                             mesh.vertices[i2].position - mesh.vertices[i0].position);
        acc[i0] += n;
        acc[i1] += n;
        acc[i2] += n;
    }
    for (size_t i = 0; i < mesh.vertices.size(); ++i) {
        mesh.vertices[i].normal = normalize(acc[i], {0.0f, 1.0f, 0.0f});
    }
}

} // namespace

void PbrMesh::recomputeBounds() noexcept {
    bounds = {};
    for (const auto& v : vertices) {
        bounds.expand(v.position);
    }
}

PbrMesh generateProceduralTree(uint32_t targetTriangles, uint64_t seed) {
    PbrMesh mesh{};
    mesh.name = "procedural_leafy_tree";
    std::mt19937_64 rng(seed);
    auto randF = [&](float lo, float hi) {
        std::uniform_real_distribution<float> d(lo, hi);
        return d(rng);
    };

    const Vec3 barkCol{0.24f, 0.16f, 0.10f};
    const uint32_t noiseSeed = static_cast<uint32_t>(seed & 0xFFFFFFFFu);

    // 1. Multi-segment slightly curved trunk (height ~4.2m, base radius 0.36m -> 0.12m)
    std::vector<Vec3> trunkPts = {
        {0.00f, 0.00f, 0.00f},
        {0.04f, 0.85f, -0.02f},
        {-0.03f, 1.75f, 0.04f},
        {0.02f, 2.65f, 0.02f},
        {0.00f, 3.45f, -0.02f},
        {0.03f, 4.10f, 0.00f}
    };
    std::vector<float> trunkRad = {0.36f, 0.28f, 0.23f, 0.18f, 0.14f, 0.09f};
    for (size_t i = 0; i + 1u < trunkPts.size(); ++i) {
        appendCylinderSegment(mesh, trunkPts[i], trunkPts[i + 1u], trunkRad[i], trunkRad[i + 1u],
                              12u, 3u, barkCol, 0.88f, noiseSeed + static_cast<uint32_t>(i));
    }

    // 2. Primary & secondary branches + canopy anchor centers
    struct CanopyCluster {
        Vec3 center;
        float radius;
    };
    std::vector<CanopyCluster> clusters;
    const uint32_t numMainBranches = 14u;
    for (uint32_t b = 0; b < numMainBranches; ++b) {
        const float hFrac = 0.42f + 0.56f * (static_cast<float>(b) / static_cast<float>(numMainBranches));
        const float az = static_cast<float>(b) * 2.3999632f + randF(-0.18f, 0.18f); // Golden angle phyllotaxis
        const float elev = 0.25f + 0.72f * hFrac + randF(-0.1f, 0.1f);
        const Vec3 basePos{0.0f, 1.6f + 2.4f * hFrac, 0.0f};
        const float bLen = (1.65f - 0.55f * hFrac) * randF(0.85f, 1.15f);
        const Vec3 dir = normalize(Vec3{std::cos(az) * std::cos(elev),
                                        std::sin(elev),
                                        std::sin(az) * std::cos(elev)});
        const Vec3 midPos = basePos + dir * (bLen * 0.55f) + Vec3{0.0f, 0.12f, 0.0f};
        const Vec3 tipPos = basePos + dir * bLen + Vec3{0.0f, 0.22f, 0.0f};

        appendCylinderSegment(mesh, basePos, midPos, 0.11f * (1.1f - 0.4f * hFrac), 0.065f,
                              7u, 2u, barkCol, 0.86f, noiseSeed + 100u + b);
        appendCylinderSegment(mesh, midPos, tipPos, 0.065f, 0.028f,
                              6u, 2u, barkCol, 0.85f, noiseSeed + 200u + b);

        clusters.push_back({midPos + Vec3{0.0f, 0.18f, 0.0f}, 0.78f});
        clusters.push_back({tipPos, 0.92f});

        // Two twigs per primary branch
        for (uint32_t sub = 0; sub < 2u; ++sub) {
            const float subAz = az + (sub == 0u ? 0.65f : -0.65f) + randF(-0.2f, 0.2f);
            const Vec3 subDir = normalize(Vec3{std::cos(subAz) * 0.8f, 0.55f + randF(-0.15f, 0.2f), std::sin(subAz) * 0.8f});
            const Vec3 subTip = midPos + subDir * randF(0.65f, 1.05f);
            appendCylinderSegment(mesh, midPos, subTip, 0.045f, 0.018f,
                                  5u, 1u, barkCol, 0.85f, noiseSeed + 300u + b * 2u + sub);
            clusters.push_back({subTip, 0.72f});
        }
    }
    // Crown apex cluster
    clusters.push_back({{0.0f, 4.65f, 0.0f}, 1.05f});

    // 3. Populate remaining triangle budget with dense translucent leaf quads (2 triangles each)
    const uint32_t currentTris = mesh.triangleCount();
    const uint32_t remainingTris = (targetTriangles > currentTris) ? (targetTriangles - currentTris) : 2000u;
    const uint32_t leafQuadCount = std::max(500u, remainingTris / 2u);

    const Vec3 canopyCenter{0.0f, 3.5f, 0.0f};
    for (uint32_t i = 0; i < leafQuadCount; ++i) {
        const auto& cl = clusters[i % clusters.size()];
        // Random point inside spherical cluster
        Vec3 off{};
        do {
            off = {randF(-1.0f, 1.0f), randF(-0.85f, 0.95f), randF(-1.0f, 1.0f)};
        } while (lengthSq(off) > 1.0f);
        const Vec3 pos = cl.center + off * cl.radius;

        // Outward-biased leaf normal (critical for realistic relightable PBR canopy shading!)
        const Vec3 outward = normalize(pos - canopyCenter, {0.0f, 1.0f, 0.0f});
        const Vec3 jitter{randF(-0.45f, 0.45f), randF(-0.25f, 0.55f), randF(-0.45f, 0.45f)};
        const Vec3 normal = normalize(outward * 0.75f + jitter * 0.45f, {0.0f, 1.0f, 0.0f});
        Vec3 right{}, up{};
        buildOrthonormalBasis(normal, right, up);
        const float spin = randF(0.0f, kTwoPi);
        const Vec3 rRot = right * std::cos(spin) + up * std::sin(spin);
        const Vec3 uRot = -right * std::sin(spin) + up * std::cos(spin);

        // Realistic sunlit crown -> deeper shaded green variation
        const float heightTint = std::clamp((pos.y - 1.8f) / 3.4f, 0.0f, 1.0f);
        const float hueVar = randF(-0.06f, 0.06f);
        const Vec3 leafAlbedo{
            std::clamp(0.11f + 0.14f * heightTint + hueVar, 0.05f, 0.42f),
            std::clamp(0.28f + 0.24f * heightTint + hueVar * 0.5f, 0.14f, 0.68f),
            std::clamp(0.06f + 0.06f * heightTint, 0.03f, 0.20f)
        };
        const float leafSize = randF(0.10f, 0.19f);
        const float leafRough = randF(0.42f, 0.62f);
        const float leafTrans = randF(0.35f, 0.65f);

        appendLeafQuad(mesh, pos, rRot, uRot, normal, leafSize * 0.68f, leafSize,
                       leafAlbedo, leafRough, leafTrans);
    }

    mesh.recomputeBounds();
    return mesh;
}

PbrMesh generateProceduralRock(uint32_t subdivisions, uint64_t seed) {
    PbrMesh mesh{};
    mesh.name = "procedural_fbm_rock";
    const uint32_t n = std::max(16u, subdivisions);
    const uint32_t nSeed = static_cast<uint32_t>(seed & 0xFFFFFFFFu);

    // Subdivided cube-sphere with multi-octave FBM + ridged rock strata displacement
    struct FaceDef { Vec3 o, u, v; };
    static constexpr std::array<FaceDef, 6> kFaces = {{
        {{-1,-1, 1}, { 2, 0, 0}, { 0, 2, 0}},
        {{ 1,-1,-1}, {-2, 0, 0}, { 0, 2, 0}},
        {{ 1,-1, 1}, { 0, 0,-2}, { 0, 2, 0}},
        {{-1,-1,-1}, { 0, 0, 2}, { 0, 2, 0}},
        {{-1, 1, 1}, { 2, 0, 0}, { 0, 0,-2}},
        {{-1,-1,-1}, { 2, 0, 0}, { 0, 0, 2}}
    }};

    const uint32_t stride = n + 1u;
    for (uint32_t f = 0; f < 6u; ++f) {
        const uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
        for (uint32_t j = 0; j <= n; ++j) {
            const float tv = static_cast<float>(j) / static_cast<float>(n);
            for (uint32_t i = 0; i <= n; ++i) {
                const float tu = static_cast<float>(i) / static_cast<float>(n);
                const Vec3 cubeP = kFaces[f].o + kFaces[f].u * tu + kFaces[f].v * tv;
                const Vec3 dir = normalize(cubeP);

                // Multi-octave FBM + ridged fracture planes
                const float fbm = fbm3D(dir * 2.2f + Vec3{1.3f, 2.7f, -0.8f}, 5u, nSeed);
                const float ridge = 1.0f - std::abs(2.0f * fbm3D(dir * 4.5f, 4u, nSeed + 31u) - 1.0f);
                const float strata = 0.06f * std::sin(dir.y * 14.0f + fbm * 4.0f);
                const float r = 1.15f + 0.42f * (fbm - 0.5f) + 0.16f * (ridge * ridge) + strata;
                // Slightly flatter boulder proportions
                const Vec3 pos{dir.x * r * 1.25f, dir.y * r * 0.88f + 0.95f, dir.z * r * 1.08f};

                // Photogrammetric granite + top moss tint
                const float mossMask = std::clamp((dir.y - 0.38f) * 2.2f + (fbm - 0.45f) * 1.1f, 0.0f, 1.0f);
                const float cavity = std::clamp(ridge, 0.25f, 1.0f);
                const Vec3 stoneCol = Vec3{0.34f, 0.32f, 0.29f} * (0.65f + 0.55f * cavity);
                const Vec3 mossCol = Vec3{0.16f, 0.28f, 0.10f} * (0.75f + 0.45f * fbm);
                const Vec3 albedo = stoneCol * (1.0f - mossMask) + mossCol * mossMask;

                MeshVertex mv{};
                mv.position = pos;
                mv.normal = dir;
                mv.albedo = albedo;
                mv.roughness = 0.72f + 0.22f * (1.0f - cavity) - 0.08f * mossMask;
                mv.translucency = 0.0f;
                mesh.vertices.push_back(mv);
            }
        }
        for (uint32_t j = 0; j < n; ++j) {
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t i00 = base + j * stride + i;
                const uint32_t i10 = i00 + 1u;
                const uint32_t i01 = i00 + stride;
                const uint32_t i11 = i01 + 1u;
                mesh.indices.push_back(i00); mesh.indices.push_back(i10); mesh.indices.push_back(i11);
                mesh.indices.push_back(i00); mesh.indices.push_back(i11); mesh.indices.push_back(i01);
            }
        }
    }

    recomputeVertexNormals(mesh);
    mesh.recomputeBounds();
    return mesh;
}

PbrMesh generateProceduralArch(uint32_t segments, uint64_t seed) {
    PbrMesh mesh{};
    mesh.name = "procedural_stone_arch";
    const uint32_t nSeed = static_cast<uint32_t>(seed & 0xFFFFFFFFu);
    const Vec3 limestone{0.64f, 0.58f, 0.48f};
    const Vec3 trimStone{0.52f, 0.47f, 0.39f};

    // 1. Left & right plinths, fluted columns, and capitals
    for (int side : {-1, 1}) {
        const float sx = static_cast<float>(side) * 1.45f;
        appendBox(mesh, {sx, 0.22f, 0.0f}, {0.58f, 0.22f, 0.58f}, trimStone, 0.76f, nSeed + 1u);
        appendBox(mesh, {sx, 0.48f, 0.0f}, {0.48f, 0.08f, 0.48f}, limestone, 0.72f, nSeed + 2u);
        // Column shaft
        appendCylinderSegment(mesh, {sx, 0.56f, 0.0f}, {sx, 2.55f, 0.0f}, 0.38f, 0.35f,
                              24u, 10u, limestone, 0.70f, nSeed + (side > 0 ? 10u : 20u));
        // Capital moldings
        appendBox(mesh, {sx, 2.66f, 0.0f}, {0.48f, 0.11f, 0.48f}, trimStone, 0.68f, nSeed + 3u);
        appendBox(mesh, {sx, 2.82f, 0.0f}, {0.56f, 0.08f, 0.56f}, limestone, 0.68f, nSeed + 4u);
    }

    // 2. Semicircular voussoir arch ring (radius 1.45m, thickness 0.64m, depth 0.88m)
    const uint32_t archSegs = std::max(24u, segments);
    const float rInner = 1.12f;
    const float rOuter = 1.78f;
    const float halfD = 0.44f;
    const float archY = 2.86f;

    for (uint32_t i = 0; i < archSegs; ++i) {
        const float a0 = kPi * (static_cast<float>(i) / static_cast<float>(archSegs));
        const float a1 = kPi * (static_cast<float>(i + 1u) / static_cast<float>(archSegs));
        const bool isKeystone = (i == archSegs / 2u || i + 1u == archSegs / 2u);
        const float rOut = isKeystone ? (rOuter + 0.14f) : rOuter;
        const float hd = isKeystone ? (halfD + 0.06f) : halfD;
        const Vec3 col = isKeystone ? (trimStone * 1.08f) : ((i & 1u) ? limestone : limestone * 0.92f);

        auto pt = [&](float a, float r, float z) -> Vec3 {
            return {std::cos(a) * r, archY + std::sin(a) * r, z};
        };
        const std::array<Vec3, 8> p = {
            pt(a0, rInner, -hd), pt(a1, rInner, -hd), pt(a1, rOut, -hd), pt(a0, rOut, -hd),
            pt(a0, rInner,  hd), pt(a1, rInner,  hd), pt(a1, rOut,  hd), pt(a0, rOut,  hd)
        };
        static constexpr std::array<std::array<uint32_t, 4>, 6> kQuads = {{
            {4, 5, 6, 7}, // front (+Z)
            {1, 0, 3, 2}, // back (-Z)
            {0, 1, 5, 4}, // intrados (inner curve)
            {2, 3, 7, 6}, // extrados (outer curve)
            {0, 4, 7, 3}, // start bevel
            {1, 2, 6, 5}  // end bevel
        }};
        for (const auto& q : kQuads) {
            const uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
            const Vec3 n = normalize(cross(p[q[1]] - p[q[0]], p[q[2]] - p[q[0]]));
            for (uint32_t k = 0; k < 4u; ++k) {
                const float wear = 0.88f + 0.22f * fbm3D(p[q[k]] * 2.1f, 3u, nSeed + 50u);
                mesh.vertices.push_back({p[q[k]], n, col * wear, 0.72f, 0.0f});
            }
            mesh.indices.push_back(base + 0u); mesh.indices.push_back(base + 1u); mesh.indices.push_back(base + 2u);
            mesh.indices.push_back(base + 0u); mesh.indices.push_back(base + 2u); mesh.indices.push_back(base + 3u);
        }
    }

    // 3. Upper entablature & spandrel cornice blocks
    appendBox(mesh, {0.0f, archY + rOuter + 0.16f, 0.0f}, {2.12f, 0.16f, 0.56f}, trimStone, 0.74f, nSeed + 70u);
    appendBox(mesh, {0.0f, archY + rOuter + 0.36f, 0.0f}, {2.28f, 0.09f, 0.66f}, limestone, 0.70f, nSeed + 71u);
    appendBox(mesh, {-1.68f, archY + 0.85f, 0.0f}, {0.32f, 0.85f, 0.40f}, limestone * 0.94f, 0.75f, nSeed + 72u);
    appendBox(mesh, { 1.68f, archY + 0.85f, 0.0f}, {0.32f, 0.85f, 0.40f}, limestone * 0.94f, 0.75f, nSeed + 73u);

    mesh.recomputeBounds();
    return mesh;
}

PbrMesh generateProceduralAsset(ProceduralAssetKind kind, uint64_t seed) {
    switch (kind) {
    case ProceduralAssetKind::LeafyTree: return generateProceduralTree(20000u, seed);
    case ProceduralAssetKind::FbmRock:   return generateProceduralRock(52u, seed);
    case ProceduralAssetKind::Arch:      return generateProceduralArch(48u, seed);
    }
    return generateProceduralTree(20000u, seed);
}

Result<PbrMesh> loadObjMesh(const std::filesystem::path& path) {
    std::ifstream f(path);
    if (!f) {
        return Status::error(StatusCode::IoError, "Failed to open .obj file: " + path.string());
    }

    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    PbrMesh mesh{};
    mesh.name = path.stem().string();
    bool hasNormals = false;

    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string tok;
        iss >> tok;
        if (tok == "v") {
            Vec3 p{};
            if (iss >> p.x >> p.y >> p.z) positions.push_back(p);
        } else if (tok == "vn") {
            Vec3 n{};
            if (iss >> n.x >> n.y >> n.z) {
                normals.push_back(normalize(n));
                hasNormals = true;
            }
        } else if (tok == "f") {
            std::vector<uint32_t> faceVerts;
            std::string vertTok;
            while (iss >> vertTok) {
                int vIdx = 0, nIdx = 0;
                const size_t s1 = vertTok.find('/');
                if (s1 == std::string::npos) {
                    vIdx = std::stoi(vertTok);
                } else {
                    vIdx = std::stoi(vertTok.substr(0, s1));
                    const size_t s2 = vertTok.find('/', s1 + 1u);
                    if (s2 != std::string::npos && s2 + 1u < vertTok.size()) {
                        nIdx = std::stoi(vertTok.substr(s2 + 1u));
                    }
                }
                const auto resolveIdx = [](int idx, size_t count) -> int64_t {
                    if (idx > 0) return static_cast<int64_t>(idx - 1);
                    if (idx < 0) return static_cast<int64_t>(count) + idx;
                    return -1;
                };
                const int64_t vp = resolveIdx(vIdx, positions.size());
                if (vp < 0 || static_cast<size_t>(vp) >= positions.size()) continue;
                const int64_t np = resolveIdx(nIdx, normals.size());
                MeshVertex mv{};
                mv.position = positions[static_cast<size_t>(vp)];
                mv.normal = (np >= 0 && static_cast<size_t>(np) < normals.size())
                    ? normals[static_cast<size_t>(np)] : Vec3{0.0f, 1.0f, 0.0f};
                mv.albedo = {0.65f, 0.62f, 0.58f};
                mv.roughness = 0.65f;
                mv.translucency = 0.0f;
                faceVerts.push_back(static_cast<uint32_t>(mesh.vertices.size()));
                mesh.vertices.push_back(mv);
            }
            for (size_t i = 1; i + 1u < faceVerts.size(); ++i) {
                mesh.indices.push_back(faceVerts[0]);
                mesh.indices.push_back(faceVerts[i]);
                mesh.indices.push_back(faceVerts[i + 1u]);
            }
        }
    }

    if (mesh.indices.empty()) {
        return Status::error(StatusCode::InvalidFormat, "OBJ mesh contains no triangles: " + path.string());
    }
    if (!hasNormals) {
        recomputeVertexNormals(mesh);
    }
    mesh.recomputeBounds();
    return mesh;
}

std::vector<SurfaceSample> sampleMeshSurface(const PbrMesh& mesh,
                                             uint32_t sampleCount,
                                             uint64_t seed) {
    const uint32_t triCount = mesh.triangleCount();
    std::vector<SurfaceSample> samples;
    if (triCount == 0u || sampleCount == 0u) return samples;

    std::vector<double> cdf(triCount, 0.0);
    double totalArea = 0.0;
    for (uint32_t t = 0; t < triCount; ++t) {
        const Vec3& p0 = mesh.vertices[mesh.indices[t * 3u + 0u]].position;
        const Vec3& p1 = mesh.vertices[mesh.indices[t * 3u + 1u]].position;
        const Vec3& p2 = mesh.vertices[mesh.indices[t * 3u + 2u]].position;
        const double area = 0.5 * static_cast<double>(length(cross(p1 - p0, p2 - p0)));
        totalArea += std::max(area, 1e-10);
        cdf[t] = totalArea;
    }

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uArea(0.0, totalArea);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    samples.reserve(sampleCount);
    for (uint32_t i = 0; i < sampleCount; ++i) {
        const double pick = uArea(rng);
        auto it = std::lower_bound(cdf.begin(), cdf.end(), pick);
        const uint32_t t = static_cast<uint32_t>(
            std::min<size_t>(static_cast<size_t>(std::distance(cdf.begin(), it)), triCount - 1u));

        const auto& v0 = mesh.vertices[mesh.indices[t * 3u + 0u]];
        const auto& v1 = mesh.vertices[mesh.indices[t * 3u + 1u]];
        const auto& v2 = mesh.vertices[mesh.indices[t * 3u + 2u]];

        const float r1 = std::sqrt(u01(rng));
        const float r2 = u01(rng);
        const float b0 = 1.0f - r1;
        const float b1 = r1 * (1.0f - r2);
        const float b2 = r1 * r2;

        SurfaceSample s{};
        s.position = v0.position * b0 + v1.position * b1 + v2.position * b2;
        s.normal = normalize(v0.normal * b0 + v1.normal * b1 + v2.normal * b2, {0.0f, 1.0f, 0.0f});
        s.albedo = v0.albedo * b0 + v1.albedo * b1 + v2.albedo * b2;
        s.roughness = v0.roughness * b0 + v1.roughness * b1 + v2.roughness * b2;
        s.translucency = v0.translucency * b0 + v1.translucency * b1 + v2.translucency * b2;
        samples.push_back(s);
    }
    return samples;
}

std::vector<Camera> buildOrbitalCameras(const Aabb& bounds,
                                        uint32_t viewCount,
                                        uint32_t width,
                                        uint32_t height,
                                        float distanceScale,
                                        float fovYDeg) {
    std::vector<Camera> cams;
    cams.reserve(viewCount);
    const Vec3 center = bounds.center();
    const float radius = std::max(0.25f, bounds.radius());
    const float dist = radius * distanceScale;

    // Golden-spiral hemisphere + gentle lower ring so trunk/underside and crown are all well observed
    for (uint32_t i = 0; i < viewCount; ++i) {
        const float t = (static_cast<float>(i) + 0.5f) / static_cast<float>(std::max(1u, viewCount));
        const float az = static_cast<float>(i) * 2.39996323f; // Golden angle
        const float elevDeg = -10.0f + 72.0f * t;
        const float el = elevDeg * (kPi / 180.0f);
        const Vec3 eye = center + Vec3{std::cos(el) * std::cos(az),
                                       std::sin(el),
                                       std::cos(el) * std::sin(az)} * dist;
        cams.push_back(Camera::lookAt(eye, center, {0.0f, 1.0f, 0.0f}, width, height, fovYDeg,
                                      std::max(0.05f, dist * 0.02f), dist * 8.0f));
    }
    return cams;
}

void rasterizeMeshPbr(const PbrMesh& mesh,
                      const Camera& cam,
                      PbrFrameBuffer& outFb,
                      uint32_t ssaa) {
    const uint32_t scale = std::clamp(ssaa, 1u, 4u);
    const uint32_t rw = cam.width * scale;
    const uint32_t rh = cam.height * scale;

    Camera hiCam = cam;
    hiCam.width = rw;
    hiCam.height = rh;
    hiCam.fx = cam.fx * static_cast<float>(scale);
    hiCam.fy = cam.fy * static_cast<float>(scale);
    hiCam.cx = cam.cx * static_cast<float>(scale);
    hiCam.cy = cam.cy * static_cast<float>(scale);

    PbrFrameBuffer hiFb;
    hiFb.resize(rw, rh);

    // Pre-transform all vertices into camera & screen space
    const size_t vCount = mesh.vertices.size();
    std::vector<Vec3> camPos(vCount);
    std::vector<Vec2> scrPos(vCount);
    for (size_t i = 0; i < vCount; ++i) {
        const Vec3 cp = hiCam.worldToCamera(mesh.vertices[i].position);
        camPos[i] = cp;
        const float invZ = (cp.z > hiCam.nearPlane) ? (1.0f / cp.z) : 0.0f;
        scrPos[i] = {hiCam.fx * cp.x * invZ + hiCam.cx,
                     hiCam.fy * cp.y * invZ + hiCam.cy};
    }

    auto edgeFn = [](const Vec2& a, const Vec2& b, float px, float py) noexcept {
        return (px - a.x) * (b.y - a.y) - (py - a.y) * (b.x - a.x);
    };

    const uint32_t triCount = mesh.triangleCount();
    for (uint32_t t = 0; t < triCount; ++t) {
        const uint32_t i0 = mesh.indices[t * 3u + 0u];
        const uint32_t i1 = mesh.indices[t * 3u + 1u];
        const uint32_t i2 = mesh.indices[t * 3u + 2u];
        const float z0 = camPos[i0].z, z1 = camPos[i1].z, z2 = camPos[i2].z;
        if (z0 <= hiCam.nearPlane || z1 <= hiCam.nearPlane || z2 <= hiCam.nearPlane) continue;

        const Vec2& s0 = scrPos[i0];
        const Vec2& s1 = scrPos[i1];
        const Vec2& s2 = scrPos[i2];
        const float area = edgeFn(s0, s1, s2.x, s2.y);
        if (std::abs(area) < 1e-6f) continue;

        const int32_t minX = std::max<int32_t>(0, static_cast<int32_t>(std::floor(std::min({s0.x, s1.x, s2.x}))));
        const int32_t maxX = std::min<int32_t>(static_cast<int32_t>(rw) - 1, static_cast<int32_t>(std::ceil(std::max({s0.x, s1.x, s2.x}))));
        const int32_t minY = std::max<int32_t>(0, static_cast<int32_t>(std::floor(std::min({s0.y, s1.y, s2.y}))));
        const int32_t maxY = std::min<int32_t>(static_cast<int32_t>(rh) - 1, static_cast<int32_t>(std::ceil(std::max({s0.y, s1.y, s2.y}))));
        if (minX > maxX || minY > maxY) continue;

        const float invArea = 1.0f / area;
        const float iz0 = 1.0f / z0, iz1 = 1.0f / z1, iz2 = 1.0f / z2;
        const auto& v0 = mesh.vertices[i0];
        const auto& v1 = mesh.vertices[i1];
        const auto& v2 = mesh.vertices[i2];

        for (int32_t py = minY; py <= maxY; ++py) {
            const float fy = static_cast<float>(py) + 0.5f;
            for (int32_t px = minX; px <= maxX; ++px) {
                const float fx = static_cast<float>(px) + 0.5f;
                const float w0 = edgeFn(s1, s2, fx, fy) * invArea;
                const float w1 = edgeFn(s2, s0, fx, fy) * invArea;
                const float w2 = edgeFn(s0, s1, fx, fy) * invArea;
                if (w0 < 0.0f || w1 < 0.0f || w2 < 0.0f) continue;

                const float invZ = w0 * iz0 + w1 * iz1 + w2 * iz2;
                const float z = 1.0f / invZ;
                const size_t idx = static_cast<size_t>(py) * rw + static_cast<size_t>(px);
                if (z >= hiFb.depth[idx]) continue;

                // Perspective-correct interpolation
                const float b0 = (w0 * iz0) * z;
                const float b1 = (w1 * iz1) * z;
                const float b2 = (w2 * iz2) * z;

                hiFb.depth[idx] = z;
                hiFb.albedo[idx] = v0.albedo * b0 + v1.albedo * b1 + v2.albedo * b2;
                Vec3 n = normalize(v0.normal * b0 + v1.normal * b1 + v2.normal * b2, {0.0f, 1.0f, 0.0f});
                // Two-sided leaf cards: flip normal toward camera if needed
                const Vec3 worldP = v0.position * b0 + v1.position * b1 + v2.position * b2;
                if (dot(n, cam.position - worldP) < 0.0f && (v0.translucency + v1.translucency + v2.translucency) > 0.01f) {
                    n = -n;
                }
                hiFb.normal[idx] = n;
                hiFb.roughness[idx] = v0.roughness * b0 + v1.roughness * b1 + v2.roughness * b2;
                hiFb.translucency[idx] = v0.translucency * b0 + v1.translucency * b1 + v2.translucency * b2;
                hiFb.alpha[idx] = 1.0f;
            }
        }
    }

    if (scale == 1u) {
        outFb = std::move(hiFb);
        return;
    }

    // Downsample SSAA box filter (premultiplied convention matching Gaussian splatting target!)
    outFb.resize(cam.width, cam.height);
    const float invS2 = 1.0f / static_cast<float>(scale * scale);
    for (uint32_t y = 0; y < cam.height; ++y) {
        for (uint32_t x = 0; x < cam.width; ++x) {
            Vec3 alb{0.0f, 0.0f, 0.0f}, nrm{0.0f, 0.0f, 0.0f};
            float rgh = 0.0f, trn = 0.0f, alp = 0.0f, zSum = 0.0f;
            uint32_t zCnt = 0u;
            for (uint32_t sy = 0; sy < scale; ++sy) {
                for (uint32_t sx = 0; sx < scale; ++sx) {
                    const size_t si = static_cast<size_t>(y * scale + sy) * rw + (x * scale + sx);
                    if (hiFb.alpha[si] > 0.5f) {
                        alb += hiFb.albedo[si];
                        nrm += hiFb.normal[si];
                        rgh += hiFb.roughness[si];
                        trn += hiFb.translucency[si];
                        alp += 1.0f;
                        zSum += hiFb.depth[si];
                        ++zCnt;
                    }
                }
            }
            const size_t di = static_cast<size_t>(y) * cam.width + x;
            outFb.albedo[di] = alb * invS2;
            outFb.normal[di] = nrm * invS2;
            outFb.roughness[di] = rgh * invS2;
            outFb.translucency[di] = trn * invS2;
            outFb.alpha[di] = alp * invS2;
            outFb.depth[di] = (zCnt > 0u) ? (zSum / static_cast<float>(zCnt)) : 1e9f;
        }
    }
}

} // namespace cyngs
