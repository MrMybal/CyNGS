---
id: format
title: The .cyngs file
description: Choose a storage format and verify an asset before rendering.
section: Integration
parent: cpu
order: 7
revision: 1
---

## Save and load {#io}

Include `<cyngs/core/serializer.hpp>` and link `cyngs::core`. Use `serializeAsset` and `deserializeAsset` for memory buffers or `saveAssetToFile` and `loadAssetFromFile` for paths. Check the returned status before accessing a value. The default save uses FP16 decoder weights. Set `CyngsSaveOptions::embedFp32DecoderWeights` when you also need full precision.

## Read the v1 layout {#sections}

A 64-byte header stores the magic, version, flags, total size and checksums. Four 32-byte table entries identify the sections. All values use little-endian order and section starts align to 64 bytes.

| Tag | Size | Contents |
| --- | --- | --- |
| `META` | 68 bytes plus the name | Decoder configuration, bounds, counts and asset name |
| `LODS` | 24 bytes per level | Anchor range, projected size thresholds and opacity scale |
| `ANCR` | 36 bytes per anchor | Position, base scales, level radius and 16 bytes of features |
| `CNNL` | Variable | Serialized CyNNL decoder |

`Fp16x8` uses eight half-precision features. `Int8x16` stores sixteen quantized features within the same record size. GPU upload expands the records to `GpuAnchor`. Do not copy the on-disk bytes directly into a shader buffer.

## Check a transfer {#integrity}

The reader checks CRC32 for the header, payload and sections. If the file fails to load, log `status().message`, compare its size with the source copy and repeat the transfer before trying to rebake. The file size limit is 512 MiB.
