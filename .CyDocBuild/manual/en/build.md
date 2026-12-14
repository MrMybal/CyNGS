---
id: build
title: Build the tools
description: Choose a CMake preset and link the targets your application needs.
section: Getting started
parent: overview
order: 2
revision: 1
---

## Build for CPU {#cpu}

Use a C++20 compiler, CMake 3.23 or later and Ninja. On Windows, open an x64 Visual Studio developer shell. Keep CyNNL 0.4.0 and CyNGS in sibling directories. If you already have both trees, start at `cd CyNGS`.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNGS.git
cd CyNGS
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release --no-tests=error
```

Run `./build/cpu-release/cyngs-bake --help`. If the options appear, [create your first asset](doc:bake#first). The `cpu-debug` and `cpu-asan` presets enable debugging and sanitizer builds respectively.

## Enable Vulkan {#vk}

Use a Vulkan 1.3 compute device and driver. CyNNL looks for `slangc` and can download its pinned compiler on supported hosts. For an offline build, install Slang 2026.23.1 in advance and pass the absolute executable path with `-DCYNNL_SLANGC_PATH`.

```sh
cmake --preset vk-release
cmake --build --preset vk-release
ctest --preset vk-release --no-tests=error
```

Use `vk-release` for both command-line GPU tools. The [external SPIR-V preset](doc:vulkan#external) targets applications that supply their own shader source.

## Embed the library {#link}

For an application with `CyNGS` and `CyNNL` under its root, add these lines after your CMake `project()`. Put the [example](doc:cpu#preview) in `preview.cpp`.

```cmake
set(CYNGS_ENABLE_VULKAN OFF CACHE BOOL "")
add_subdirectory(CyNGS)
add_executable(preview preview.cpp)
target_link_libraries(preview PRIVATE cyngs::core)
```

Link `cyngs::bake` for mesh conversion. Set `CYNGS_ENABLE_VULKAN` to `ON` and link `cyngs::vk` for rendering on the GPU. If you move CyNNL, set `CYNNL_DIR` to its absolute source directory. Alternatively, `CYNGS_USE_INSTALLED_CYNNL=ON` selects an installed CyNNL 0.4 package with the required targets.
