---
id: format
title: Le fichier .cyngs
description: Choisir la représentation des données et vérifier un modèle avant le rendu.
section: Intégration
parent: cpu
order: 7
sourceRevision: 1
---

## Enregistrer et charger {#io}

Incluez `<cyngs/core/serializer.hpp>` et liez `cyngs::core`. Utilisez `serializeAsset` et `deserializeAsset` en mémoire, ou `saveAssetToFile` et `loadAssetFromFile` sur disque. Vérifiez le statut avant d’accéder à la valeur. Par défaut, les poids du décodeur sont enregistrés en FP16. Activez `CyngsSaveOptions::embedFp32DecoderWeights` si vous devez conserver la pleine précision.

## Comprendre le format v1 {#sections}

L’en-tête de 64 octets contient la signature, la version, les indicateurs, la taille totale et les sommes de contrôle. Quatre entrées de 32 octets identifient les sections. Les valeurs sont en petit-boutiste et les débuts de section sont alignés sur 64 octets.

| Code | Taille | Contenu |
| --- | --- | --- |
| `META` | 68 octets plus le nom | Configuration du décodeur, limites spatiales, compteurs et nom du modèle |
| `LODS` | 24 octets par niveau | Plage d’ancrages, seuils de taille projetée et facteur d’opacité |
| `ANCR` | 36 octets par ancrage | Position, échelles de base, rayon du niveau et 16 octets de paramètres latents |
| `CNNL` | Variable | Décodeur CyNNL sérialisé |

`Fp16x8` utilise huit paramètres en demi-précision. `Int8x16` stocke seize paramètres quantifiés dans le même espace. Le transfert vers le GPU développe ces données dans des structures `GpuAnchor`. Évitez de copier les octets du fichier directement dans un tampon de shader.

## Vérifier un transfert {#integrity}

Le lecteur vérifie les CRC32 de l’en-tête, des données et des sections. Si le chargement échoue, relevez `status().message`, comparez la taille avec celle de l’original et recommencez le transfert avant de relancer la conversion. La taille maximale du fichier est de 512 Mio.
