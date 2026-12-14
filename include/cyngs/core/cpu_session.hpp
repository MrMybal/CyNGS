// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// CPU reference runtime session (zero Vulkan): Frustum+LOD culling, CyNNL 0.4.0 anchor decode,
// and all 3 rendering paths (SortedAlphaSplat, StochasticSplat, RayQuery3DGRT) + PBR relighting.

#pragma once

#include "cyngs/core/asset.hpp"
#include "cyngs/core/rasterizer.hpp"
#include "cyngs/core/ray.hpp"
#include "cyngs/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cyngs {

struct CpuRenderStats {
    uint32_t totalInstances = 0u;
    uint32_t visibleInstances = 0u;
    uint32_t totalAnchors = 0u;
    uint32_t visibleAnchors = 0u;
    uint32_t decodedGaussians = 0u;
};

class CpuNgsSession {
public:
    CpuNgsSession() = default;

    // Registers an asset and returns its assetId (0, 1, ...).
    [[nodiscard]] Result<uint32_t> addAsset(NgsAsset asset);
    void clearAssets() noexcept { assets_.clear(); }

    [[nodiscard]] uint32_t assetCount() const noexcept { return static_cast<uint32_t>(assets_.size()); }
    [[nodiscard]] const NgsAsset& asset(uint32_t id) const { return assets_[id]; }

    // Frustum culling + continuous LOD selection + CyNNL 0.4.0 decoding of ONLY visible anchors.
    Status decodeVisibleInstances(std::span<const NgsInstance> instances,
                                  const Camera& cam,
                                  std::vector<NgsGaussian>& outGaussians,
                                  CpuRenderStats* outStats = nullptr,
                                  bool useEmaWeights = true,
                                  cynnl::CpuPrecisionMode precision = cynnl::CpuPrecisionMode::Fp32) const;

    // Renders visible instances through Path A (SortedAlphaSplat) or Path B (StochasticSplat).
    Status renderGbuffer(std::span<const NgsInstance> instances,
                         const Camera& cam,
                         RenderPath path,
                         uint32_t frameIndex,
                         PbrFrameBuffer& outFb,
                         std::span<const float> opaqueSceneDepth = {},
                         CpuRenderStats* outStats = nullptr,
                         bool useEmaWeights = true) const;

    // Computes per-pixel 3DGRT shadow visibility (Path C) from decoded Gaussians toward SunLight.
    void computeShadows3DGRT(std::span<const NgsGaussian> gaussians,
                             const PbrFrameBuffer& gbuf,
                             const Camera& cam,
                             const SunLight& light,
                             std::vector<float>& outShadowVis) const;

private:
    std::vector<NgsAsset> assets_;
};

} // namespace cyngs
