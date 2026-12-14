---
id: vulkan
title: Integrate Vulkan
description: Set up the CyNNL context, upload assets and record work into a command buffer.
section: Integration
order: 5
revision: 1
---

## Create a session {#context}

1. Query CyNNL device requirements before creating the Vulkan device. Describe the enabled features, extensions, device and compute queue family in `cynnl::vk::ExternalVkContext`. The host owns the Vulkan handles.
2. Call `cynnl::vk::VkContext::create(ext)`. Check `ok()` before using the context. Keep it and the device alive until all session work has finished.
3. Include `<cyngs/vk/session.hpp>`. Set `VkNgsCreateInfo::decoderConfig` from the loaded asset. Size `maxWidth`, `maxHeight`, `maxInstances`, `maxVisibleAnchors` and `maxTileSplatPairs` for the view. Call `cyngs::vk::VkNgsSession::create(ctx, info)` and check the returned status.

## Record a frame {#record}

Upload one asset per session with `uploadAsset(queue, pool, asset)`, then call `uploadInstances(queue, pool, instances)`. These helpers wait for completion. For asynchronous transfers, use `recordUploadAsset` and `recordUploadInstances`. Allocate at least `assetUploadStagingBytes(asset)` for the asset and keep each mapped staging range alive until its submission completes.

When using frame slots, call `beginFrame(slot)` after the slot's previous submission has completed. With `session` ready and `cmd` recording, the following function body returns a status to the host.

```cpp
cyngs::vk::VkNgsRenderParams frame{};
frame.camera = camera;
frame.sun = cyngs::SunLight::fromAngles(45.0f, 65.0f);
frame.path = cyngs::RenderPath::SortedAlphaSplat;
frame.instanceCount = static_cast<uint32_t>(instances.size());
frame.enableShadows3DGRT = true;
return session.recordRender(cmd, frame);
```

Supply a nonempty instance list. Only enable `hasOpaqueSceneDepth` after uploading a matching depth buffer with `uploadOpaqueSceneDepth`. Submit the command buffer and synchronize the compute writes before sampling `outputHdrRgbBuffer()`. Use `downloadLitImage` for a synchronous inspection.

## Supply external SPIR-V {#external}

Build and test the `vk-noembed` preset in place of `vk-release`. Keep the 29 CyNGS programs together. In a function returning a status, a CyNNL `HeadlessHost` can provide the device for a second context.

```cpp
cyngs::vk::SpirvLibrary programs;
auto loaded = programs.loadDirectory("build/vk-noembed/src/vk/spirv", true);
if (!loaded.ok()) return loaded.status();
auto ext = host.externalContext();
ext.shaderSource = &programs;
auto context = cynnl::vk::VkContext::create(ext);
if (!context.ok()) return context.status();
```

Keep `programs` alive while using this context. Create the session and call `cyngs::vk::bakeMeshGpu` with `context.value()`. Providing only `VkNgsCreateInfo::shaderSource` covers the renderer. The GPU baker reads the context's source. Use `vk-release` for the standalone GPU baker and benchmark, which create their own hosts.
