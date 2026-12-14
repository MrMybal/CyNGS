---
id: overview
title: From mesh to light
description: Bake a mesh once, place instances and change the sun at render time.
section: Getting started
order: 1
revision: 1
---

CyNGS turns a triangle mesh into a set of 3D anchors and a small CyNNL network. Each visible anchor expands into several oriented Gaussians. In PBR mode the decoder supplies albedo, normal, roughness, opacity and translucency. You can move the sun without baking the tree again.

## Choose a workflow {#start}

- **First run** — [Build the CPU tools](doc:build#cpu) and [bake a procedural tree](doc:bake#first). You need neither a GPU nor an input file.
- **Renderer integration** — [Produce a PPM image in C++](doc:cpu#preview), then [record the Vulkan frame](doc:vulkan#record).
- **Quality and cost** — [Compare rendering paths](doc:render#paths) and inspect the [asset layout](doc:format#sections).

## Move the sun {#light}

Drag the divider across the crown. The camera and tree stay fixed. Only the sun angles change, from 45° azimuth and 65° elevation to 215° and 12°. Look for light passing through the leaves.

```image
{"id":"sun","src":"assets/cyngs_relight_noon.png","compare":"assets/cyngs_relight_sunset.png","alt":"The same tree lit by a high sun and a low sun","labels":["High sun","Low sun"],"controls":"minimal"}
```

These views come from the [Vulkan benchmark](doc:render#capture) with sorted splats and 3DGRT shadows. The short CPU exercise uses fewer anchors to keep the first run quick.
