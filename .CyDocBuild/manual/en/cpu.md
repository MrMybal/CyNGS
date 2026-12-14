---
id: cpu
title: Render on the CPU
description: Read a .cyngs asset, render its material buffers and save a lit image.
section: Integration
order: 4
revision: 1
---

## Produce a 512 × 512 preview {#preview}

[Bake the sample tree](doc:bake#first), link `cyngs::core` as in the [CMake example](doc:build#link), and run the executable from the CyNGS directory. It prints the number of decoded Gaussians and writes a binary PPM file.

```cpp
#include <cyngs/core/cpu_session.hpp>
#include <cyngs/core/mesh.hpp>
#include <cyngs/core/ppm.hpp>
#include <cyngs/core/serializer.hpp>
#include <array>
#include <iostream>
#include <utility>
#include <vector>

int main() {
    using namespace cyngs;
    auto loaded = loadAssetFromFile("build/tree.cyngs");
    if (!loaded.ok()) {
        std::cerr << loaded.status().message << '\n';
        return 1;
    }
    CpuNgsSession session;
    auto id = session.addAsset(std::move(loaded.value()));
    if (!id.ok()) return 2;
    auto cameras = buildOrbitalCameras(session.asset(id.value()).localBounds,
                                       1, 512, 512);
    std::array<NgsInstance, 1> instances{};
    instances[0].assetId = id.value();
    PbrFrameBuffer gbuffer;
    CpuRenderStats stats{};
    auto status = session.renderGbuffer(instances, cameras.front(),
        RenderPath::SortedAlphaSplat, 0, gbuffer, {}, &stats);
    if (!status.ok()) return 3;
    std::vector<Vec3> rgb;
    relightPbrBuffer(gbuffer, cameras.front(),
                     SunLight::fromAngles(45.0f, 65.0f), rgb);
    std::cout << stats.decodedGaussians << '\n';
    return writePpm("build/tree.ppm", 512, 512, rgb).ok() ? 0 : 4;
}
```

## Reuse a session {#reuse}

Call `addAsset` once per asset. Reuse its returned ID for each `NgsInstance` and vary `localToWorld`. A positive `lodBias` favors finer levels. The indices cease to be valid when you call `clearAssets()`.

For a fixed camera, call `relightPbrBuffer` again with another `SunLight`. Recompute any sun-dependent shadows. When the camera moves, render a fresh G-buffer so that visibility and level selection update.

## Inspect materials {#buffers}

Compare the unlit color with the world-space normal visualization. Look at surface orientation before adjusting the light. The benchmark maps each normal component from −1…1 to 0…1 for display.

```image
{"id":"material","src":"assets/cyngs_albedo.png","compare":"assets/cyngs_normals.png","labels":["Albedo","Normals"],"alt":"Tree albedo and world-space normals","controls":"minimal"}
```
