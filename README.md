<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Offline manual</a><br>
      <a href="https://github.com/MrMybal/CyNGS">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNGS</strong><br>Cy Neural Gaussian Splatting
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.1.0</strong></a><br>Source distribution</p>
    </td>
  </tr>
</table>

<h1 align="center">CyNGS — Cy Neural Gaussian Splatting</h1>

CyNGS is a C++20 library for rendering a triangle mesh as a collection of 3D Gaussians. Bake the mesh once, place many instances and change the lighting at runtime. Start with the CPU reference renderer or record Vulkan compute work in your engine.

> **0.1.0 · Build from source**
>
> CyNGS uses CyNNL 0.4.0. Read the [version notes and limitations](VERSION.md) before choosing a build.

[![A forest of 1,000 tree instances rendered with sorted alpha and 3DGRT shadows](Documentation/DocData/assets/cyngs_forest_1000_sorted.png)](Documentation/DocData/assets/cyngs_forest_1000_sorted.png)

## From one tree to a forest

The forest above uses a single procedural tree with 20,000 triangles. With the Balanced preset, 256 fine anchors and three levels of detail, the baked file occupies **36.31 KiB**. Each instance supplies a transform and a detail bias. The renderer selects visible anchors, decodes their Gaussians and lights the resulting material buffers.

- **Bake** a procedural tree, rock, arch or OBJ mesh with `cyngs-bake`. The `.cyngs` file stores anchors, level ranges and the CyNNL decoder.
- **Render** with sorted alpha, stochastic coverage without sorting or analytical ray evaluation. Compare the [sample timings](BENCHMARKS.md) for your intended workload.
- **Relight** using albedo, normals, roughness, opacity and translucency. The [manual](Documentation/Documentation.html#/en/overview/light) compares the same tree under a high and a low sun.

[![Tree at 20, 80 and 250 metres with the same field of view](Documentation/DocData/assets/cyngs_lod_distances.png)](Documentation/DocData/assets/cyngs_lod_distances.png)

---

## Installation

Use CMake 3.23+, Ninja and a C++20 compiler. On Windows, run the commands in an x64 Visual Studio developer shell. The CPU build works without Vulkan or Slang. Keep the two checkouts side by side.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNGS.git
cd CyNGS
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release --no-tests=error
./build/cpu-release/cyngs-bake --input tree --output build/tree.cyngs --backend cpu --anchors 64 --preset tiny --views 6 --res 64 --iters 12
```

The last command converts a built-in tree and writes `build/tree.cyngs`. Run `./build/cpu-release/cyngs-bake --help` for every option. To render the file, follow the [C++ preview example](Documentation/Documentation.html#/en/cpu/preview).

Open `Documentation/Documentation.html` from the downloaded repository. Keep the entire `Documentation` directory together. GitHub displays the HTML source. The interactive reader runs locally in a browser.

<details>
<summary>Vulkan build, benchmark and CMake targets</summary>

Use a Vulkan 1.3 compute device and driver. CyNNL locates `slangc` or can fetch Slang 2026.23.1 on supported hosts. Set `CYNNL_SLANGC_PATH` to an installed compiler for offline builds.

```sh
cmake --preset vk-release
cmake --build --preset vk-release
ctest --preset vk-release --no-tests=error
./build/vk-release/cyngs-bench --dump-images dumps/images --save-assets dumps/assets --iters 180
```

Link `cyngs::core` for CPU rendering and serialization, `cyngs::bake` for mesh conversion or `cyngs::vk` for Vulkan. Set `CYNNL_DIR` to an absolute path for another source layout. See the [integration guide](Documentation/Documentation.html#/en/vulkan/record) and [external SPIR-V setup](Documentation/Documentation.html#/en/vulkan/external).

</details>

---

## License

CyNGS uses the [MIT license](LICENSE). Keep the applicable third-party notices when distributing the library or manual.

| Library · source | License · terms | Use |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | CPU and Vulkan networks, training and serialization |
| [doctest 2.4.11](third_party/doctest/doctest.h) | [MIT](licenses/doctest-MIT.txt) | Test executables only |
| [Vulkan-Headers 1.4.350](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 OR MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/vulkan-headers/LICENSE.md) | Vulkan headers through CyNNL |
| [volk 1.4.350](https://github.com/zeux/volk) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/volk/LICENSE.md) | Vulkan loader through CyNNL |
| [Slang 2026.23.1](https://github.com/shader-slang/slang/releases/tag/v2026.23.1) | [MIT and component notices](https://github.com/shader-slang/slang/blob/v2026.23.1/LICENSE) | Shader compiler for Vulkan builds |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Manual generator and offline reader |
| [marked](https://github.com/markedjs/marked), [Prism](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [MIT notices](Documentation/DocData/assets/licenses/THIRD-PARTY.txt) | Documentation parsing, highlighting and bundling |

## References

- [Offline manual](Documentation/Documentation.html#/en/overview)
- [Version notes](VERSION.md)
- [Public headers](include/cyngs) · [Slang modules](shaders/public)
- [Repository](https://github.com/MrMybal/CyNGS) · [Issue tracker](https://github.com/MrMybal/CyNGS/issues)
