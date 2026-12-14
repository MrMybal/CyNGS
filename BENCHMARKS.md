# CyNGS 0.1.0 performance samples

These measurements describe individual runs of the procedural scenes. Timings vary with the device, driver and concurrent workloads. FPS is the reciprocal of the measured GPU time for these passes. A full application also has simulation, presentation and other rendering costs.

Run from the CyNGS directory after a Vulkan build.

```sh
./build/vk-release/cyngs-bench --iters 180 --forest-count 1000 --warmup 3 --frames 10
```

The geometry ratio uses mesh buffers. The second ratio assumes a 4 MiB texture budget per mesh. The benchmark adds this budget arithmetically. It does not import texture files. The size columns use units of 1024 bytes. PSNR and SSIM refer to albedo at each level's evaluation distance.

## GPU Differentiable Baking (CyNNL 0.4.0 Split Forward / Backward, 180 iters, Balanced 2×32, 336 anchors = 1,344 splats)

| Asset | Triangles | Mesh (+4 MB PBR Tex) | `.cyngs` Size | Compression | Bake Time (RTX 3090) | LOD 0 Albedo PSNR / SSIM | LOD 1 Albedo PSNR / SSIM | LOD 2 Albedo PSNR / SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Leafy Tree** | 20,000 | 1,881 KB (+4 MB) | **36.31 KB** | **51.8×** geo (**164.6×** w/ tex) | 8.10 s | **32.14 dB** / 0.92 | **41.04 dB** / 0.99 | **46.80 dB** / 1.00 |
| **FBM Rock** | 32,448 | 1,104 KB (+4 MB) | **36.31 KB** | **30.4×** geo (**143.2×** w/ tex) | 7.35 s | **32.79 dB** / 0.94 | **40.07 dB** / 0.99 | **44.70 dB** / 1.00 |
| **Stone Arch** | 1,680 | 104 KB (+4 MB) | **36.31 KB** | **2.9×** geo (**115.7×** w/ tex) | 7.25 s | **25.60 dB** / 0.87 | **33.02 dB** / 0.98 | **39.51 dB** / 0.99 |

## 1,000-Tree Instanced Forest Real-Time Performance (1080p & 1440p)

### NVIDIA GeForce RTX 3090
| Resolution | Path | Active Splats | Cull+LOD | CyNNL Decode | Unpack+EWA | RadixSort | Raster | 3DGRT Shadow | Relight | **Total** | **FPS** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1080p** | **Path A `SortedAlphaSplat`** | 344,044 | 0.450 ms | 0.243 ms | 0.140 ms | 1.661 ms | 0.493 ms | — | 0.135 ms | **3.122 ms** | **320.3** |
| **1080p** | **Path B `StochasticSplat` (0-Sort)** | 344,044 | 0.424 ms | 0.243 ms | 0.112 ms | **0.000 ms** | 2.983 ms | — | 0.134 ms | **3.897 ms** | **256.6** |
| **1080p** | **Path A + `RayQuery3DGRT` Shadows** | 344,044 | 0.428 ms | 0.244 ms | 0.143 ms | 1.616 ms | 0.497 ms | 23.964 ms | 0.225 ms | **27.118 ms** | **36.9** |
| **1440p** | **Path A `SortedAlphaSplat`** | 479,004 | 0.514 ms | 0.323 ms | 0.308 ms | 2.501 ms | 0.852 ms | — | 0.237 ms | **4.735 ms** | **211.2** |
| **1440p** | **Path B `StochasticSplat` (0-Sort)** | 479,004 | 0.486 ms | 0.323 ms | 0.216 ms | **0.000 ms** | 5.279 ms | — | 0.235 ms | **6.537 ms** | **153.0** |
| **1440p** | **Path A + `RayQuery3DGRT` Shadows** | 479,004 | 0.529 ms | 0.325 ms | 0.204 ms | 2.673 ms | 0.732 ms | 38.801 ms | 0.295 ms | **43.558 ms** | **23.0** |

### AMD Radeon(TM) Graphics (Integrated iGPU, wave64)
| Resolution | Path | Active Splats | Cull+LOD | CyNNL Decode | Unpack+EWA | RadixSort | Raster | Relight | **Total** | **FPS** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1080p** | **Path A `SortedAlphaSplat`** | 344,040 | 0.914 ms | 15.949 ms | 6.217 ms | 40.525 ms | 28.743 ms | 2.284 ms | **94.631 ms** | **10.6** |
| **1080p** | **Path B `StochasticSplat` (0-Sort)** | 344,040 | 0.901 ms | 15.938 ms | 4.664 ms | **0.000 ms** | 63.695 ms | 2.166 ms | **87.364 ms** | **11.4** |
| **1440p** | **Path A `SortedAlphaSplat`** | 478,996 | 1.323 ms | 22.189 ms | 9.227 ms | 80.542 ms | 40.823 ms | 3.785 ms | **157.889 ms** | **6.3** |
| **1440p** | **Path B `StochasticSplat` (0-Sort)** | 478,996 | 1.316 ms | 23.094 ms | 6.482 ms | **0.000 ms** | 114.424 ms | 3.580 ms | **148.896 ms** | **6.7** |
