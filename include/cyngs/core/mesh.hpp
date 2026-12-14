// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// Procedural PBR mesh generators (20k-triangle leafy tree, FBM photogrammetric rock,
// architectural arch), lightweight MIT .obj loader, surface sampling, and multi-view
// software PBR rasterizer for offline Mesh -> .cyngs baking and ground-truth comparisons.

#pragma once

#include "cyngs/core/rasterizer.hpp"
#include "cyngs/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace cyngs {

enum class ProceduralAssetKind : uint8_t {
    LeafyTree = 0, // ~20,000 triangles: tapered trunk + recursive branches + dense translucent foliage clusters
    FbmRock = 1,   // ~16,000 triangles: multi-octave FBM displaced photogrammetric boulder with moss/crevice PBR
    Arch = 2       // ~12,000 triangles: ornate architectural stone arch with pillars, voussoirs & capital moldings
};

struct MeshVertex {
    Vec3 position{0.0f, 0.0f, 0.0f};
    Vec3 normal{0.0f, 1.0f, 0.0f};
    Vec3 albedo{0.6f, 0.6f, 0.6f};
    float roughness = 0.7f;
    float translucency = 0.0f;
};

struct PbrMesh {
    std::string name;
    std::vector<MeshVertex> vertices;
    std::vector<uint32_t> indices; // 3 * triangleCount
    Aabb bounds{};

    [[nodiscard]] uint32_t triangleCount() const noexcept {
        return static_cast<uint32_t>(indices.size() / 3u);
    }
    [[nodiscard]] uint64_t approxUncompressedBytes() const noexcept {
        // Vertices (pos+normal+uv+tangent ~48 B) + indices (12 B/tri) + 1K PBR texture set (~4 MB)
        return static_cast<uint64_t>(vertices.size()) * sizeof(MeshVertex)
             + static_cast<uint64_t>(indices.size()) * sizeof(uint32_t);
    }
    void recomputeBounds() noexcept;
};

// Procedural complex PBR assets (100% deterministic given seed).
[[nodiscard]] PbrMesh generateProceduralTree(uint32_t targetTriangles = 20000u, uint64_t seed = 1337u);
[[nodiscard]] PbrMesh generateProceduralRock(uint32_t subdivisions = 64u, uint64_t seed = 2026u);
[[nodiscard]] PbrMesh generateProceduralArch(uint32_t segments = 48u, uint64_t seed = 4242u);
[[nodiscard]] PbrMesh generateProceduralAsset(ProceduralAssetKind kind, uint64_t seed = 1337u);

// Lightweight clean-room MIT Wavefront .obj loader (supports v, vn, f with triangles/quads/ngons).
[[nodiscard]] Result<PbrMesh> loadObjMesh(const std::filesystem::path& path);

// Uniform-area surface sample on a PbrMesh (used to initialize Scaffold-GS hierarchical anchors).
struct SurfaceSample {
    Vec3 position{0.0f, 0.0f, 0.0f};
    Vec3 normal{0.0f, 1.0f, 0.0f};
    Vec3 albedo{0.5f, 0.5f, 0.5f};
    float roughness = 0.7f;
    float translucency = 0.0f;
};

[[nodiscard]] std::vector<SurfaceSample> sampleMeshSurface(const PbrMesh& mesh,
                                                           uint32_t sampleCount,
                                                           uint64_t seed = 1u);

// Generates orbital multi-view cameras around `bounds` (covering multiple elevation rings).
[[nodiscard]] std::vector<Camera> buildOrbitalCameras(const Aabb& bounds,
                                                      uint32_t viewCount,
                                                      uint32_t width,
                                                      uint32_t height,
                                                      float distanceScale = 2.6f,
                                                      float fovYDeg = 45.0f);

// Software PBR rasterizer (2x2 SSAA optional) for generating ground-truth multi-view targets
// (Albedo, Normal, Roughness, Translucency, Alpha/Silhouette, Depth) from a PbrMesh.
void rasterizeMeshPbr(const PbrMesh& mesh,
                      const Camera& cam,
                      PbrFrameBuffer& outFb,
                      uint32_t ssaa = 2u);

} // namespace cyngs
