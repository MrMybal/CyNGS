# CyNGS 0.1.0

[English](VERSION.md) · [Français](VERSION.fr.md)

## Source distribution

This version includes the CPU reference renderer, Vulkan compute renderer, mesh baker, benchmark and version 1 of the `.cyngs` format. The source build targets C++20 and CyNNL 0.4.0. The English and French [manual](Documentation/Documentation.html#/en/overview) uses CyDoc 0.2.0.

## Limitations

- The OBJ loader assigns a uniform material and ignores material libraries and texture maps. Use `PbrMesh` for per-vertex material attributes.
- The standalone GPU tools expect embedded shaders. Use `vk-release` for these tools. With `vk-noembed`, supply an external shader source to the [Vulkan context](Documentation/Documentation.html#/en/vulkan/external).
- Stochastic coverage varies from frame to frame. Temporal accumulation belongs to the host application.

## Issues

These notes do not include a bug-by-bug list. Consult the [issue tracker](https://github.com/MrMybal/CyNGS/issues) and include the selected preset and a minimal reproduction when reporting a problem.

[Back to the README](README.md)
