// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// GPU Differentiable Mesh -> .cyngs Baker using CyNNL 0.4.0 Split Forward / Backward
// (VkNetwork::recordTrainForward + GPU EWA differentiable rasterizer + VkNetwork::recordTrainBackward).

#pragma once

#include "cyngs/bake/baker.hpp"
#include "cynnl/vk/context.hpp"

namespace cyngs::vk {

[[nodiscard]] Result<NgsAsset> bakeMeshGpu(const cynnl::vk::VkContext& ctx,
                                           VkQueue queue,
                                           VkCommandPool cmdPool,
                                           const PbrMesh& mesh,
                                           const NgsBakeConfig& cfg,
                                           NgsBakeReport* outReport = nullptr);

} // namespace cyngs::vk
