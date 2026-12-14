---
id: vulkan
title: Intégrer Vulkan
description: Configurer le contexte CyNNL, transférer les données et enregistrer les commandes de rendu.
section: Intégration
order: 5
sourceRevision: 1
---

## Créer une session {#context}

1. Consultez les exigences de CyNNL avant de créer le périphérique Vulkan. Décrivez les fonctions et extensions activées, le périphérique et la famille de files de calcul dans `cynnl::vk::ExternalVkContext`. L’application reste propriétaire des objets Vulkan.
2. Appelez `cynnl::vk::VkContext::create(ext)`. Vérifiez `ok()` avant d’utiliser le contexte. Conservez le contexte et le périphérique jusqu’à la fin des opérations de la session.
3. Incluez `<cyngs/vk/session.hpp>`. Copiez la configuration du décodeur du modèle dans `VkNgsCreateInfo::decoderConfig`. Dimensionnez `maxWidth`, `maxHeight`, `maxInstances`, `maxVisibleAnchors` et `maxTileSplatPairs` selon la vue. Appelez `cyngs::vk::VkNgsSession::create(ctx, info)` puis vérifiez le résultat.

## Enregistrer les commandes {#record}

Transférez un modèle par session avec `uploadAsset(queue, pool, asset)` puis appelez `uploadInstances(queue, pool, instances)`. Ces fonctions attendent la fin du transfert. Pour des transferts asynchrones, utilisez `recordUploadAsset` et `recordUploadInstances`. Réservez au moins `assetUploadStagingBytes(asset)` octets pour le modèle et conservez chaque plage de mémoire de transfert jusqu’à la fin de la soumission.

Si vous gérez plusieurs images en vol, appelez `beginFrame(slot)` lorsque la soumission précédente du même emplacement est terminée. Une fois `session` prête et `cmd` en cours d’enregistrement, ce corps de fonction renvoie le résultat à l’application.

```cpp
cyngs::vk::VkNgsRenderParams frame{};
frame.camera = camera;
frame.sun = cyngs::SunLight::fromAngles(45.0f, 65.0f);
frame.path = cyngs::RenderPath::SortedAlphaSplat;
frame.instanceCount = static_cast<uint32_t>(instances.size());
frame.enableShadows3DGRT = true;
return session.recordRender(cmd, frame);
```

Fournissez au moins une instance. Activez `hasOpaqueSceneDepth` seulement après avoir transféré la profondeur de la vue avec `uploadOpaqueSceneDepth`. Soumettez les commandes et synchronisez les écritures de calcul avant de lire `outputHdrRgbBuffer()`. Utilisez `downloadLitImage` pour une lecture synchrone.

## Fournir les fichiers SPIR-V externes {#external}

Compilez et testez avec `vk-noembed` à la place de `vk-release`. Regroupez les 29 programmes CyNGS dans un dossier. Dans une fonction qui renvoie un statut, un `HeadlessHost` de CyNNL peut fournir le périphérique à un second contexte.

```cpp
cyngs::vk::SpirvLibrary programs;
auto loaded = programs.loadDirectory("build/vk-noembed/src/vk/spirv", true);
if (!loaded.ok()) return loaded.status();
auto ext = host.externalContext();
ext.shaderSource = &programs;
auto context = cynnl::vk::VkContext::create(ext);
if (!context.ok()) return context.status();
```

Conservez `programs` pendant toute l’utilisation du contexte. Créez la session et appelez `cyngs::vk::bakeMeshGpu` avec `context.value()`. Fournir uniquement `VkNgsCreateInfo::shaderSource` couvre le rendu. Le convertisseur GPU consulte la source du contexte. Utilisez `vk-release` pour le convertisseur GPU autonome et le banc d’essai, qui créent leur propre contexte.
