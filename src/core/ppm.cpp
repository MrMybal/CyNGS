// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#include "cyngs/core/ppm.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>

namespace cyngs {

namespace {

inline float acesChannel(float x) noexcept {
    x = std::max(0.0f, x);
    constexpr float a = 2.51f;
    constexpr float b = 0.03f;
    constexpr float c = 2.43f;
    constexpr float d = 0.59f;
    constexpr float e = 0.14f;
    return std::clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

inline float linearToSrgb(float x) noexcept {
    x = std::clamp(x, 0.0f, 1.0f);
    return (x <= 0.0031308f) ? (12.92f * x) : (1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f);
}

} // namespace

Vec3 tonemapAcesSrgb(const Vec3& linearHdr) noexcept {
    return {
        linearToSrgb(acesChannel(linearHdr.x)),
        linearToSrgb(acesChannel(linearHdr.y)),
        linearToSrgb(acesChannel(linearHdr.z))
    };
}

Status writePpm(const std::filesystem::path& path,
                uint32_t width,
                uint32_t height,
                std::span<const Vec3> rgb,
                bool applyTonemap) {
    if (width == 0u || height == 0u || rgb.size() < static_cast<size_t>(width) * height) {
        return Status::error(StatusCode::InvalidArgument, "Invalid image dimensions for writePpm");
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        return Status::error(StatusCode::IoError, "Failed to open PPM output: " + path.string());
    }
    f << "P6\n" << width << " " << height << "\n255\n";
    std::vector<uint8_t> bytes(static_cast<size_t>(width) * height * 3u);
    for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
        const Vec3 c = applyTonemap ? tonemapAcesSrgb(rgb[i])
                                    : Vec3{std::clamp(rgb[i].x, 0.0f, 1.0f),
                                           std::clamp(rgb[i].y, 0.0f, 1.0f),
                                           std::clamp(rgb[i].z, 0.0f, 1.0f)};
        bytes[i * 3u + 0u] = static_cast<uint8_t>(std::lround(c.x * 255.0f));
        bytes[i * 3u + 1u] = static_cast<uint8_t>(std::lround(c.y * 255.0f));
        bytes[i * 3u + 2u] = static_cast<uint8_t>(std::lround(c.z * 255.0f));
    }
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!f) {
        return Status::error(StatusCode::IoError, "Failed to write PPM data");
    }
    return Status::success();
}

float computePsnrRgb(std::span<const Vec3> a,
                     std::span<const Vec3> b,
                     std::span<const float> mask) noexcept {
    const size_t n = std::min(a.size(), b.size());
    if (n == 0u) return 0.0f;
    const bool useMask = mask.size() >= n;
    double mse = 0.0;
    double weightSum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double w = useMask ? (mask[i] > 0.1f ? 1.0 : 0.0) : 1.0;
        if (w <= 0.0) continue;
        const double dx = a[i].x - b[i].x;
        const double dy = a[i].y - b[i].y;
        const double dz = a[i].z - b[i].z;
        mse += w * (dx * dx + dy * dy + dz * dz) / 3.0;
        weightSum += w;
    }
    if (weightSum <= 0.0) return 60.0f;
    mse /= weightSum;
    if (mse <= 1e-10) return 100.0f;
    return static_cast<float>(-10.0 * std::log10(mse));
}

float computePsnrScalar(std::span<const float> a, std::span<const float> b) noexcept {
    const size_t n = std::min(a.size(), b.size());
    if (n == 0u) return 0.0f;
    double mse = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        mse += d * d;
    }
    mse /= static_cast<double>(n);
    if (mse <= 1e-10) return 100.0f;
    return static_cast<float>(-10.0 * std::log10(mse));
}

float computeNormalErrorDeg(std::span<const Vec3> a,
                            std::span<const Vec3> b,
                            std::span<const float> mask) noexcept {
    const size_t n = std::min({a.size(), b.size(), mask.size()});
    if (n == 0u) return 0.0f;
    double errSum = 0.0;
    uint64_t count = 0u;
    for (size_t i = 0; i < n; ++i) {
        if (mask[i] <= 0.25f) continue;
        const Vec3 na = normalize(a[i]);
        const Vec3 nb = normalize(b[i]);
        const float d = std::clamp(dot(na, nb), -1.0f, 1.0f);
        errSum += static_cast<double>(std::acos(d) * (180.0f / kPi));
        ++count;
    }
    return count > 0u ? static_cast<float>(errSum / static_cast<double>(count)) : 0.0f;
}

float computeSsimRgb(uint32_t w, uint32_t h, std::span<const Vec3> a, std::span<const Vec3> b) noexcept {
    if (w < 3u || h < 3u) return 1.0f;
    constexpr float C1 = 0.01f * 0.01f;
    constexpr float C2 = 0.03f * 0.03f;
    double sum = 0.0;
    uint64_t count = 0u;
    for (uint32_t y = 1u; y + 1u < h; ++y) {
        for (uint32_t x = 1u; x + 1u < w; ++x) {
            for (uint32_t c = 0u; c < 3u; ++c) {
                float mx = 0.0f, my = 0.0f;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const size_t idx = static_cast<size_t>(y + dy) * w + static_cast<size_t>(x + dx);
                        mx += a[idx][c];
                        my += b[idx][c];
                    }
                mx /= 9.0f;
                my /= 9.0f;
                float vx = 0.0f, vy = 0.0f, cov = 0.0f;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const size_t idx = static_cast<size_t>(y + dy) * w + static_cast<size_t>(x + dx);
                        const float ex = a[idx][c] - mx;
                        const float ey = b[idx][c] - my;
                        vx += ex * ex;
                        vy += ey * ey;
                        cov += ex * ey;
                    }
                vx /= 9.0f; vy /= 9.0f; cov /= 9.0f;
                const float ssim = ((2.0f * mx * my + C1) * (2.0f * cov + C2)) /
                                   ((mx * mx + my * my + C1) * (vx + vy + C2));
                sum += static_cast<double>(ssim);
                ++count;
            }
        }
    }
    return count > 0u ? static_cast<float>(sum / static_cast<double>(count)) : 1.0f;
}

void stitchImagesHorizontal(uint32_t panelW,
                            uint32_t panelH,
                            const std::vector<std::vector<Vec3>>& panels,
                            uint32_t& outW,
                            uint32_t& outH,
                            std::vector<Vec3>& outRgb) {
    const uint32_t count = static_cast<uint32_t>(panels.size());
    outW = panelW * count;
    outH = panelH;
    outRgb.assign(static_cast<size_t>(outW) * outH, Vec3{0.0f, 0.0f, 0.0f});
    for (uint32_t p = 0; p < count; ++p) {
        for (uint32_t y = 0; y < panelH; ++y) {
            for (uint32_t x = 0; x < panelW; ++x) {
                outRgb[static_cast<size_t>(y) * outW + p * panelW + x] =
                    panels[p][static_cast<size_t>(y) * panelW + x];
            }
        }
    }
}

} // namespace cyngs
