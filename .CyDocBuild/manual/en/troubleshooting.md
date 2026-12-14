---
id: troubleshooting
title: Troubleshooting
description: Diagnose configuration, GPU loading and rendering problems.
section: Support
order: 8
revision: 1
---

## CMake cannot find CyNNL {#cmake}

Verify that `../CyNNL/CMakeLists.txt` declares version 0.4.0 or later. Run the preset from the CyNGS root. If you have moved the dependency, pass a quoted `"-DCYNNL_DIR=/absolute/path/to/CyNNL"`. The configure log should identify CyNGS and the expected CyNNL directory.

## The report says CPU {#backend}

`auto` can fall back to the CPU. Build `vk-release`, try `--backend gpu` and read the first error. Check the Vulkan driver and compute device. If the message names missing SPIR-V, [supply the programs in the context](doc:vulkan#external) or use the embedded build.

## No splats appear {#visibility}

Start with one identity instance, a camera looking at the asset's bounds and opaque scene depth disabled. Check `CpuRenderStats::visibleInstances` or `readVisibleAnchorCount` after completion. If those counts are positive, inspect the G-buffer before relighting and check your depth convention.

## The surface looks flat or noisy {#appearance}

The [OBJ importer](doc:bake#obj) uses a uniform material. Compare the albedo and normal views to check the input. If noise appears only with stochastic rendering, advance the frame index and check temporal accumulation against `SortedAlphaSplat`. To isolate shadow cost, repeat the same view with `enableShadows3DGRT` cleared.
