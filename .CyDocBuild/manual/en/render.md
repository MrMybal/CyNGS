---
id: render
title: Compare rendering paths
description: Choose a rasterizer, evaluate detail at distance and export a reference view.
section: Integration
parent: vulkan
order: 6
revision: 1
---

## Select a path {#paths}

| `RenderPath` | How it forms a pixel | When to try it |
| --- | --- | --- |
| `SortedAlphaSplat` | Projects ellipses, sorts tile and depth keys, then composites in 16 × 16 tiles. | Start here for a repeatable reference. Budget memory for tile pairs. |
| `StochasticSplat` | Samples coverage and resolves depth without sorting. | Compare when radix sorting is costly. Advance `frameIndex` and accumulate frames in the host to reduce noise. |
| `RayQuery3DGRT` | Evaluates the response along a ray through each candidate ellipsoid. | Compare primary visibility at low resolution before increasing the pixel count. |

You can also turn on `enableShadows3DGRT` independently of the primary path. For custom Slang code, import `cyngs` and `cyngs_ray` from `shaders/public` and use `cyngsEvalRayGaussian` to evaluate one Gaussian along a ray.

## Inspect distance transitions {#lod}

CyNGS selects levels from the projected size of each instance. Nearby objects use more anchors. The transition blends levels and the projection filter broadens small footprints while compensating opacity. These views use distances of 20, 80 and 250 metres with the same field of view.

```image
{"id":"distance","src":"assets/cyngs_lod_distances.png","alt":"Tree at 20, 80 and 250 metres from left to right","controls":"minimal"}
```

## Capture images {#capture}

Use the [Vulkan build](doc:build#vk). The benchmark bakes the procedural tree, rock and arch, then measures a forest at 1080p and 1440p. Set `--device` to part of the device name to select a GPU.

```sh
./build/vk-release/cyngs-bench --dump-images dumps/images --save-assets dumps/assets --iters 180
```

Compare `mesh_gt_tree.ppm` with `cyngs_relight_noon.ppm`. Inspect the trunk edge and canopy. The Gaussian image includes 3DGRT shadows, so shading differs as well as geometry.

```image
{"id":"reference","src":"assets/mesh_gt_tree.png","compare":"assets/cyngs_relight_noon.png","alt":"Triangle mesh and the resulting Gaussian representation","labels":["Mesh","Gaussians"],"controls":"minimal"}
```

The forest image below uses 1,000 instances, sorted alpha, ground depth and shadows. For timing comparisons, keep the same `--forest-count`, `--warmup` and `--frames`. Examine the sort, raster and shadow columns separately.

```image
{"id":"forest","src":"assets/cyngs_forest_1000_sorted.png","alt":"A thousand instances of a single baked tree on a ground plane","controls":"minimal"}
```
