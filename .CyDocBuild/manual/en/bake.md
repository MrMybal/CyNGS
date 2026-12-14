---
id: bake
title: Bake an asset
description: Convert a sample or an OBJ file and interpret the quality metrics.
section: Getting started
parent: overview
order: 3
revision: 1
---

## Make a small tree {#first}

Run this from the CyNGS root after the [CPU build](doc:build#cpu). Choose a writable output directory.

```sh
./build/cpu-release/cyngs-bake --input tree --output build/tree.cyngs --backend cpu --anchors 64 --preset tiny --views 6 --res 64 --iters 12
```

Look for `Backend` set to `cpu` and a final `Saved: build/tree.cyngs` line. The three levels contain 64, 16 and 8 anchors. With four children per anchor the report gives a maximum of 352 Gaussians. The renderer selects levels by projected size, so the visible count varies.

## Tune the bake {#options}

| Option | Default | Effect |
| --- | --- | --- |
| `--input` / `--output` | `tree` / `asset.cyngs` | Use `tree`, `rock`, `arch` or an OBJ path. Pick a fresh output name for each comparison. |
| `--backend` | `auto` | Attempts GPU baking when available, then falls back to CPU. Use `gpu` to see GPU errors directly. |
| `--preset` | `balanced` | Two 32-unit hidden layers. `tiny` uses two 16-unit layers. |
| `--anchors` / `--lods` | 256 / 3 | Set the finest anchor budget and the number of levels. The default yields 256, 64 and 16 anchors. |
| `--children` | 4 | Choose 4 or 8 Gaussians per anchor. More children increase decode and raster work. |
| `--views` / `--res` | 24 / 128 | Set the camera count and side length in pixels for each square training view. |
| `--iters` | 250 | Set the optimization steps. Add `--verbose` to follow the loss. |
| `--shading` | `pbr` | Use PBR for dynamic lighting. `sh1` and `sh2` select spherical harmonic layouts of degrees 1 and 2. |

## Import geometry {#obj}

```sh
./build/cpu-release/cyngs-bake --input arch.obj --output build/arch.cyngs --backend cpu
```

The OBJ reader handles vertices, normals and faces. It triangulates polygons as fans and assigns a uniform material. For per-vertex color, roughness and translucency, fill a `PbrMesh` and call `bakeMesh(mesh, config, &report)` from `<cyngs/bake/baker.hpp>`. Check the result before calling `saveAssetToFile`.

## Read the report {#quality}

Compare runs at the same camera distance and resolution. Higher albedo PSNR and SSIM indicate closer color reproduction. Alpha PSNR measures silhouette fidelity. A smaller normal error in degrees means the lighting directions are closer. The compression ratio compares the mesh buffers with the serialized asset. Inspect the contour in a [rendered view](doc:render#capture) before increasing the number of iterations.
