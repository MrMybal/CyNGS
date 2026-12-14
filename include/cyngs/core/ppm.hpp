// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cyngs/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cyngs {

// ACES filmic tone-mapping + sRGB gamma encoding for LDR .ppm export.
[[nodiscard]] Vec3 tonemapAcesSrgb(const Vec3& linearHdr) noexcept;

// Writes an RGB image (linear or already sRGB when applyTonemap=false) to binary PPM (P6).
[[nodiscard]] Status writePpm(const std::filesystem::path& path,
                              uint32_t width,
                              uint32_t height,
                              std::span<const Vec3> rgb,
                              bool applyTonemap = true);

// Computes Peak Signal-to-Noise Ratio (dB) between two RGB images in [0, 1].
[[nodiscard]] float computePsnrRgb(std::span<const Vec3> a,
                                   std::span<const Vec3> b,
                                   std::span<const float> mask = {}) noexcept;

// Computes PSNR (dB) between two scalar buffers in [0, 1] (e.g. silhouette alpha).
[[nodiscard]] float computePsnrScalar(std::span<const float> a,
                                      std::span<const float> b) noexcept;

// Computes mean angular error in degrees between unit normals on masked pixels.
[[nodiscard]] float computeNormalErrorDeg(std::span<const Vec3> a,
                                          std::span<const Vec3> b,
                                          std::span<const float> mask) noexcept;

// Computes mean SSIM in [0, 1] between two RGB images (3x3 box window).
[[nodiscard]] float computeSsimRgb(uint32_t width,
                                   uint32_t height,
                                   std::span<const Vec3> a,
                                   std::span<const Vec3> b) noexcept;

// Horizontally stitches N equally sized RGB panels into one comparison image.
void stitchImagesHorizontal(uint32_t panelW,
                            uint32_t panelH,
                            const std::vector<std::vector<Vec3>>& panels,
                            uint32_t& outW,
                            uint32_t& outH,
                            std::vector<Vec3>& outRgb);

} // namespace cyngs
