// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/executor.hpp"
#include "cynnl/core/host_allocator.hpp"
#include "cynnl/core/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace cyngs {

// Re-export CyNNL 0.4.0 error, allocator, and parallel executor types for uniform Cyngine interop.
using StatusCode = cynnl::StatusCode;
using Status = cynnl::Status;
template <typename T>
using Result = cynnl::Result<T>;
using HostAllocatorCallbacks = cynnl::HostAllocatorCallbacks;
using HostMemoryStats = cynnl::HostMemoryStats;
using IParallelExecutor = cynnl::IParallelExecutor;
template <typename T>
using HostVector = cynnl::Vector<T>;

inline void setHostAllocator(const HostAllocatorCallbacks* callbacks) noexcept {
    cynnl::setHostAllocator(callbacks);
}
[[nodiscard]] inline HostMemoryStats hostMemoryStats() noexcept {
    return cynnl::hostMemoryStats();
}
inline void setParallelExecutor(IParallelExecutor* executor) {
    cynnl::setParallelExecutor(executor);
}
[[nodiscard]] inline IParallelExecutor* parallelExecutor() noexcept {
    return cynnl::parallelExecutor();
}

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kTwoPi = 6.28318530717958647692f;
inline constexpr float kInvPi = 0.31830988618379067154f;

// ---------------------------------------------------------------------------
// Basic Linear Algebra (Engine-agnostic, column-vector convention)
// ---------------------------------------------------------------------------
struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;

    constexpr Vec2() noexcept = default;
    constexpr Vec2(float x_, float y_) noexcept : x(x_), y(y_) {}

    constexpr Vec2 operator+(const Vec2& o) const noexcept { return {x + o.x, y + o.y}; }
    constexpr Vec2 operator-(const Vec2& o) const noexcept { return {x - o.x, y - o.y}; }
    constexpr Vec2 operator*(float s) const noexcept { return {x * s, y * s}; }
    constexpr Vec2 operator/(float s) const noexcept { return {x / s, y / s}; }
    constexpr Vec2& operator+=(const Vec2& o) noexcept { x += o.x; y += o.y; return *this; }
    constexpr Vec2& operator-=(const Vec2& o) noexcept { x -= o.x; y -= o.y; return *this; }
};

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr Vec3() noexcept = default;
    constexpr explicit Vec3(float v) noexcept : x(v), y(v), z(v) {}
    constexpr Vec3(float x_, float y_, float z_) noexcept : x(x_), y(y_), z(z_) {}

    constexpr float& operator[](uint32_t i) noexcept { return i == 0 ? x : (i == 1 ? y : z); }
    constexpr float operator[](uint32_t i) const noexcept { return i == 0 ? x : (i == 1 ? y : z); }

    constexpr Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }
    constexpr Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator*(const Vec3& o) const noexcept { return {x * o.x, y * o.y, z * o.z}; }
    constexpr Vec3 operator/(float s) const noexcept { return {x / s, y / s, z / s}; }
    constexpr Vec3 operator/(const Vec3& o) const noexcept { return {x / o.x, y / o.y, z / o.z}; }
    constexpr Vec3& operator+=(const Vec3& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
    constexpr Vec3& operator-=(const Vec3& o) noexcept { x -= o.x; y -= o.y; z -= o.z; return *this; }
    constexpr Vec3& operator*=(float s) noexcept { x *= s; y *= s; z *= s; return *this; }
};

[[nodiscard]] constexpr Vec3 operator*(float s, const Vec3& v) noexcept { return {s * v.x, s * v.y, s * v.z}; }

struct Vec4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;

    constexpr Vec4() noexcept = default;
    constexpr Vec4(float x_, float y_, float z_, float w_) noexcept : x(x_), y(y_), z(z_), w(w_) {}
    constexpr Vec4(const Vec3& v, float w_) noexcept : x(v.x), y(v.y), z(v.z), w(w_) {}

    [[nodiscard]] constexpr Vec3 xyz() const noexcept { return {x, y, z}; }
    constexpr Vec4 operator+(const Vec4& o) const noexcept { return {x + o.x, y + o.y, z + o.z, w + o.w}; }
    constexpr Vec4 operator-(const Vec4& o) const noexcept { return {x - o.x, y - o.y, z - o.z, w - o.w}; }
    constexpr Vec4 operator*(float s) const noexcept { return {x * s, y * s, z * s, w * s}; }
    constexpr Vec4& operator+=(const Vec4& o) noexcept { x += o.x; y += o.y; z += o.z; w += o.w; return *this; }
};

struct Quat {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 1.0f;

    constexpr Quat() noexcept = default;
    constexpr Quat(float x_, float y_, float z_, float w_) noexcept : x(x_), y(y_), z(z_), w(w_) {}
};

// Row-major 3x3 matrix: m[row * 3 + col]
struct Mat3 {
    std::array<float, 9> m{1.0f, 0.0f, 0.0f,
                           0.0f, 1.0f, 0.0f,
                           0.0f, 0.0f, 1.0f};

    constexpr float& operator()(uint32_t r, uint32_t c) noexcept { return m[r * 3u + c]; }
    constexpr float operator()(uint32_t r, uint32_t c) const noexcept { return m[r * 3u + c]; }

    static constexpr Mat3 identity() noexcept { return {}; }
};

// Row-major 4x4 matrix: m[row * 4 + col], transforms column vector v via M * v.
struct Mat4 {
    std::array<float, 16> m{1.0f, 0.0f, 0.0f, 0.0f,
                            0.0f, 1.0f, 0.0f, 0.0f,
                            0.0f, 0.0f, 1.0f, 0.0f,
                            0.0f, 0.0f, 0.0f, 1.0f};

    constexpr float& operator()(uint32_t r, uint32_t c) noexcept { return m[r * 4u + c]; }
    constexpr float operator()(uint32_t r, uint32_t c) const noexcept { return m[r * 4u + c]; }

    static constexpr Mat4 identity() noexcept { return {}; }
    static Mat4 translation(const Vec3& t) noexcept {
        Mat4 r{};
        r(0, 3) = t.x;
        r(1, 3) = t.y;
        r(2, 3) = t.z;
        return r;
    }
    static Mat4 scale(const Vec3& s) noexcept {
        Mat4 r{};
        r(0, 0) = s.x;
        r(1, 1) = s.y;
        r(2, 2) = s.z;
        return r;
    }
    static Mat4 rotationY(float radians) noexcept {
        const float c = std::cos(radians);
        const float s = std::sin(radians);
        Mat4 r{};
        r(0, 0) = c;  r(0, 2) = s;
        r(2, 0) = -s; r(2, 2) = c;
        return r;
    }
};

struct Aabb {
    Vec3 min{+std::numeric_limits<float>::infinity(),
             +std::numeric_limits<float>::infinity(),
             +std::numeric_limits<float>::infinity()};
    Vec3 max{-std::numeric_limits<float>::infinity(),
             -std::numeric_limits<float>::infinity(),
             -std::numeric_limits<float>::infinity()};

    void expand(const Vec3& p) noexcept {
        min.x = std::min(min.x, p.x);
        min.y = std::min(min.y, p.y);
        min.z = std::min(min.z, p.z);
        max.x = std::max(max.x, p.x);
        max.y = std::max(max.y, p.y);
        max.z = std::max(max.z, p.z);
    }

    void expand(const Aabb& b) noexcept {
        expand(b.min);
        expand(b.max);
    }

    [[nodiscard]] bool valid() const noexcept {
        return min.x <= max.x && min.y <= max.y && min.z <= max.z;
    }
    [[nodiscard]] Vec3 center() const noexcept { return (min + max) * 0.5f; }
    [[nodiscard]] Vec3 extent() const noexcept { return max - min; }
    [[nodiscard]] float radius() const noexcept {
        const Vec3 h = extent() * 0.5f;
        return std::sqrt(h.x * h.x + h.y * h.y + h.z * h.z);
    }
};

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------
[[nodiscard]] inline float dot(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
[[nodiscard]] inline float dot(const Vec2& a, const Vec2& b) noexcept {
    return a.x * b.x + a.y * b.y;
}
[[nodiscard]] inline Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}
[[nodiscard]] inline float lengthSq(const Vec3& v) noexcept { return dot(v, v); }
[[nodiscard]] inline float length(const Vec3& v) noexcept { return std::sqrt(lengthSq(v)); }
[[nodiscard]] inline Vec3 normalize(const Vec3& v, const Vec3& fallback = {0.0f, 1.0f, 0.0f}) noexcept {
    const float lenSq = lengthSq(v);
    if (lenSq <= 1e-20f) return fallback;
    const float inv = 1.0f / std::sqrt(lenSq);
    return v * inv;
}

[[nodiscard]] inline Quat normalizeQuat(const Quat& q) noexcept {
    const float n2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if (n2 <= 1e-20f) return {0.0f, 0.0f, 0.0f, 1.0f};
    const float inv = 1.0f / std::sqrt(n2);
    return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
}

[[nodiscard]] inline Mat3 quatToMat3(const Quat& qIn) noexcept {
    const Quat q = normalizeQuat(qIn);
    const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    const float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    const float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    Mat3 r{};
    r(0, 0) = 1.0f - 2.0f * (yy + zz);
    r(0, 1) = 2.0f * (xy - wz);
    r(0, 2) = 2.0f * (xz + wy);
    r(1, 0) = 2.0f * (xy + wz);
    r(1, 1) = 1.0f - 2.0f * (xx + zz);
    r(1, 2) = 2.0f * (yz - wx);
    r(2, 0) = 2.0f * (xz - wy);
    r(2, 1) = 2.0f * (yz + wx);
    r(2, 2) = 1.0f - 2.0f * (xx + yy);
    return r;
}

[[nodiscard]] inline Vec3 mul(const Mat3& m, const Vec3& v) noexcept {
    return {
        m(0, 0) * v.x + m(0, 1) * v.y + m(0, 2) * v.z,
        m(1, 0) * v.x + m(1, 1) * v.y + m(1, 2) * v.z,
        m(2, 0) * v.x + m(2, 1) * v.y + m(2, 2) * v.z
    };
}

[[nodiscard]] inline Vec3 mulTranspose(const Mat3& m, const Vec3& v) noexcept {
    return {
        m(0, 0) * v.x + m(1, 0) * v.y + m(2, 0) * v.z,
        m(0, 1) * v.x + m(1, 1) * v.y + m(2, 1) * v.z,
        m(0, 2) * v.x + m(1, 2) * v.y + m(2, 2) * v.z
    };
}

[[nodiscard]] inline Mat3 mul(const Mat3& a, const Mat3& b) noexcept {
    Mat3 r{};
    for (uint32_t i = 0; i < 3; ++i) {
        for (uint32_t j = 0; j < 3; ++j) {
            r(i, j) = a(i, 0) * b(0, j) + a(i, 1) * b(1, j) + a(i, 2) * b(2, j);
        }
    }
    return r;
}

[[nodiscard]] inline Mat3 transpose(const Mat3& m) noexcept {
    Mat3 r{};
    for (uint32_t i = 0; i < 3; ++i) {
        for (uint32_t j = 0; j < 3; ++j) {
            r(i, j) = m(j, i);
        }
    }
    return r;
}

[[nodiscard]] inline Mat4 mul(const Mat4& a, const Mat4& b) noexcept {
    Mat4 r{};
    for (uint32_t i = 0; i < 4; ++i) {
        for (uint32_t j = 0; j < 4; ++j) {
            r(i, j) = a(i, 0) * b(0, j) + a(i, 1) * b(1, j) + a(i, 2) * b(2, j) + a(i, 3) * b(3, j);
        }
    }
    return r;
}

[[nodiscard]] inline Vec3 transformPoint(const Mat4& m, const Vec3& p) noexcept {
    return {
        m(0, 0) * p.x + m(0, 1) * p.y + m(0, 2) * p.z + m(0, 3),
        m(1, 0) * p.x + m(1, 1) * p.y + m(1, 2) * p.z + m(1, 3),
        m(2, 0) * p.x + m(2, 1) * p.y + m(2, 2) * p.z + m(2, 3)
    };
}

[[nodiscard]] inline Vec3 transformVector(const Mat4& m, const Vec3& v) noexcept {
    return {
        m(0, 0) * v.x + m(0, 1) * v.y + m(0, 2) * v.z,
        m(1, 0) * v.x + m(1, 1) * v.y + m(1, 2) * v.z,
        m(2, 0) * v.x + m(2, 1) * v.y + m(2, 2) * v.z
    };
}

[[nodiscard]] inline Mat3 upper3x3(const Mat4& m) noexcept {
    Mat3 r{};
    for (uint32_t i = 0; i < 3; ++i) {
        for (uint32_t j = 0; j < 3; ++j) {
            r(i, j) = m(i, j);
        }
    }
    return r;
}

[[nodiscard]] inline float sigmoid(float x) noexcept {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

[[nodiscard]] inline float logit(float p) noexcept {
    const float c = std::clamp(p, 1e-5f, 1.0f - 1e-5f);
    return std::log(c / (1.0f - c));
}

// ---------------------------------------------------------------------------
// Camera (Pinhole, +X right, +Y down in image space, +Z forward in camera space)
// ---------------------------------------------------------------------------
struct Camera {
    uint32_t width = 256;
    uint32_t height = 256;
    float fx = 256.0f;
    float fy = 256.0f;
    float cx = 128.0f;
    float cy = 128.0f;
    float nearPlane = 0.05f;
    float farPlane = 1000.0f;

    // World-to-camera transform: p_cam = viewRot * p_world + viewTrans
    // Camera space convention: +X right, +Y down (pixel rows), +Z forward (depth > 0).
    Mat3 viewRot = Mat3::identity();
    Vec3 viewTrans{0.0f, 0.0f, 0.0f};
    Vec3 position{0.0f, 0.0f, 0.0f};

    [[nodiscard]] static Camera lookAt(const Vec3& eye,
                                       const Vec3& target,
                                       const Vec3& worldUp,
                                       uint32_t w,
                                       uint32_t h,
                                       float fovYDeg = 50.0f,
                                       float nearZ = 0.05f,
                                       float farZ = 1000.0f) noexcept {
        Camera cam{};
        cam.width = w;
        cam.height = h;
        cam.nearPlane = nearZ;
        cam.farPlane = farZ;
        const float fovRad = fovYDeg * (kPi / 180.0f);
        cam.fy = 0.5f * static_cast<float>(h) / std::tan(0.5f * fovRad);
        cam.fx = cam.fy;
        cam.cx = 0.5f * static_cast<float>(w);
        cam.cy = 0.5f * static_cast<float>(h);
        cam.position = eye;

        const Vec3 forward = normalize(target - eye, {0.0f, 0.0f, 1.0f});
        const Vec3 right = normalize(cross(forward, worldUp), {1.0f, 0.0f, 0.0f});
        // Image +Y goes down, which is -up_cam = cross(forward, right)
        const Vec3 down = normalize(cross(forward, right), {0.0f, -1.0f, 0.0f});

        cam.viewRot(0, 0) = right.x;   cam.viewRot(0, 1) = right.y;   cam.viewRot(0, 2) = right.z;
        cam.viewRot(1, 0) = down.x;    cam.viewRot(1, 1) = down.y;    cam.viewRot(1, 2) = down.z;
        cam.viewRot(2, 0) = forward.x; cam.viewRot(2, 1) = forward.y; cam.viewRot(2, 2) = forward.z;
        cam.viewTrans = -mul(cam.viewRot, eye);
        return cam;
    }

    [[nodiscard]] Vec3 worldToCamera(const Vec3& p) const noexcept {
        return mul(viewRot, p) + viewTrans;
    }

    [[nodiscard]] Vec3 cameraRayDirWorld(float px, float py) const noexcept {
        const Vec3 dirCam = normalize(Vec3{(px - cx) / fx, (py - cy) / fy, 1.0f});
        return normalize(mulTranspose(viewRot, dirCam));
    }
};

// ---------------------------------------------------------------------------
// Dynamic PBR Sun & Sky Lighting (for Relightable PBR validation & rendering)
// ---------------------------------------------------------------------------
struct SunLight {
    Vec3 direction{0.5f, 0.8f, 0.3f};   // Unit vector pointing TOWARD the sun
    Vec3 sunColor{1.0f, 0.96f, 0.90f};
    float sunIntensity = 2.8f;
    Vec3 skyColor{0.35f, 0.55f, 0.85f};
    Vec3 groundColor{0.18f, 0.16f, 0.12f};
    float ambientIntensity = 0.45f;
    Vec3 bgSkyTop{0.20f, 0.42f, 0.78f};
    Vec3 bgSkyHorizon{0.68f, 0.78f, 0.90f};
    bool enableShadows = false;

    [[nodiscard]] static SunLight fromAngles(float azimuthDeg, float elevationDeg) noexcept {
        SunLight l{};
        const float az = azimuthDeg * (kPi / 180.0f);
        const float el = elevationDeg * (kPi / 180.0f);
        l.direction = normalize(Vec3{std::cos(el) * std::cos(az),
                                     std::sin(el),
                                     std::cos(el) * std::sin(az)});
        // Warm sunset / crisp noon color shift based on sun elevation
        const float t = std::clamp(std::sin(el), 0.0f, 1.0f);
        l.sunColor = {1.0f, 0.55f + 0.43f * t, 0.25f + 0.68f * t};
        l.sunIntensity = 1.6f + 1.8f * t;
        l.skyColor = {0.25f + 0.15f * t, 0.32f + 0.28f * t, 0.42f + 0.45f * t};
        l.groundColor = {0.14f + 0.06f * t, 0.12f + 0.06f * t, 0.09f + 0.05f * t};
        l.ambientIntensity = 0.28f + 0.22f * t;
        l.bgSkyTop = {0.12f + 0.12f * t, 0.20f + 0.25f * t, 0.42f + 0.38f * t};
        l.bgSkyHorizon = {0.88f - 0.18f * t, 0.52f + 0.28f * t, 0.32f + 0.58f * t};
        return l;
    }
};

} // namespace cyngs
