// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// Offline Mesh -> .cyngs Differentiable Baker (CPU + optional Vulkan GPU).
// Uses CyNNL 0.4.0 Split Forward / Backward API (trainStepFromOutputGrad on CPU,
// recordTrainForward / recordTrainBackward on GPU) to optimize hierarchical anchors
// and the Scaffold-GS PBR decoder end-to-end.

#pragma once

#include "cyngs/core/asset.hpp"
#include "cyngs/core/config.hpp"
#include "cyngs/core/mesh.hpp"
#include "cyngs/core/rasterizer.hpp"
#include "cyngs/core/types.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cyngs {

enum class BakeBackend : uint8_t {
    Auto = 0, // GPU if Vulkan is built & available, otherwise CPU
    Cpu = 1,
    Gpu = 2
};

struct NgsBakeConfig {
    BakeBackend backend = BakeBackend::Auto;
    NgsDecoderConfig decoder{};
    uint32_t fineAnchorCount = 256u;     // LOD 0 anchors (128, 256, 512)
    uint32_t lodLevels = 3u;             // Hierarchical LOD count (e.g. 256 -> 64 -> 16)
    uint32_t viewCount = 24u;            // Multi-view orbital PBR captures (24-48)
    uint32_t viewResolution = 128u;      // Training render resolution (square)
    uint32_t iterations = 250u;          // Differentiable optimization steps
    uint32_t viewsPerStep = 2u;          // Mini-batch views per iteration
    float anchorPosLr = 2e-3f;
    float anchorScaleLr = 3e-3f;
    float anchorFeatureLr = 1.5e-2f;
    RasterLossWeights lossWeights{};
    bool verbose = false;
};

struct LodQualityMetric {
    uint32_t lodLevel = 0u;
    float distanceMeters = 0.0f;
    float albedoPsnrDb = 0.0f;
    float alphaPsnrDb = 0.0f;
    float normalErrorDeg = 0.0f;
    float ssim = 0.0f;
};

struct NgsBakeReport {
    std::string assetName;
    std::string backendUsed;
    uint32_t meshTriangles = 0u;
    uint64_t meshBytes = 0u;
    uint64_t cyngsBytes = 0u;
    float compressionRatio = 0.0f;
    uint32_t totalAnchors = 0u;
    uint32_t maxGaussians = 0u;
    float initialLoss = 0.0f;
    float finalLoss = 0.0f;
    double bakeSeconds = 0.0;
    std::vector<LodQualityMetric> lodMetrics;
};

// Initializes hierarchical LOD anchors from a PbrMesh via surface sampling + k-means clustering.
[[nodiscard]] Result<NgsAsset> initializeAssetFromMesh(const PbrMesh& mesh,
                                                       const NgsBakeConfig& cfg);

// Evaluates multi-view PBR quality metrics (PSNR Albedo, PSNR Silhouette, Normal deg, SSIM)
// across LOD distances.
[[nodiscard]] std::vector<LodQualityMetric> evaluateAssetQuality(const PbrMesh& mesh,
                                                                 const NgsAsset& asset,
                                                                 uint32_t evalViews = 8u,
                                                                 uint32_t evalRes = 128u);

// CPU Differentiable Baker (always available, including CYNGS_ENABLE_VULKAN=OFF).
[[nodiscard]] Result<NgsAsset> bakeMeshCpu(const PbrMesh& mesh,
                                           const NgsBakeConfig& cfg,
                                           NgsBakeReport* outReport = nullptr);

// Unified entry point (dispatches to GPU baker when available and requested, else CPU).
[[nodiscard]] Result<NgsAsset> bakeMesh(const PbrMesh& mesh,
                                        const NgsBakeConfig& cfg,
                                        NgsBakeReport* outReport = nullptr);

} // namespace cyngs
