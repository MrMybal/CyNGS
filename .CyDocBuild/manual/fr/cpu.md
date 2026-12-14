---
id: cpu
title: Effectuer un rendu CPU
description: Lire un fichier .cyngs, calculer les propriétés de surface et enregistrer une image éclairée.
section: Intégration
order: 4
sourceRevision: 1
---

## Produire un aperçu de 512 × 512 pixels {#preview}

[Convertissez l’arbre d’exemple](doc:bake#first), liez `cyngs::core` comme dans [l’exemple CMake](doc:build#link) et exécutez le programme depuis le dossier CyNGS. Il affiche le nombre de gaussiennes décodées puis écrit un fichier PPM binaire.

```cpp
#include <cyngs/core/cpu_session.hpp>
#include <cyngs/core/mesh.hpp>
#include <cyngs/core/ppm.hpp>
#include <cyngs/core/serializer.hpp>
#include <array>
#include <iostream>
#include <utility>
#include <vector>

int main() {
    using namespace cyngs;
    auto loaded = loadAssetFromFile("build/tree.cyngs");
    if (!loaded.ok()) {
        std::cerr << loaded.status().message << '\n';
        return 1;
    }
    CpuNgsSession session;
    auto id = session.addAsset(std::move(loaded.value()));
    if (!id.ok()) return 2;
    auto cameras = buildOrbitalCameras(session.asset(id.value()).localBounds,
                                       1, 512, 512);
    std::array<NgsInstance, 1> instances{};
    instances[0].assetId = id.value();
    PbrFrameBuffer gbuffer;
    CpuRenderStats stats{};
    auto status = session.renderGbuffer(instances, cameras.front(),
        RenderPath::SortedAlphaSplat, 0, gbuffer, {}, &stats);
    if (!status.ok()) return 3;
    std::vector<Vec3> rgb;
    relightPbrBuffer(gbuffer, cameras.front(),
                     SunLight::fromAngles(45.0f, 65.0f), rgb);
    std::cout << stats.decodedGaussians << '\n';
    return writePpm("build/tree.ppm", 512, 512, rgb).ok() ? 0 : 4;
}
```

## Réutiliser une session {#reuse}

Appelez `addAsset` une fois par modèle. Réutilisez l’identifiant obtenu pour chaque `NgsInstance` et faites varier `localToWorld`. Une valeur positive de `lodBias` favorise les niveaux les plus fins. Les identifiants perdent leur validité après `clearAssets()`.

À caméra fixe, rappelez `relightPbrBuffer` avec un autre `SunLight`. Recalculez les ombres qui dépendent du soleil. Lorsque la caméra bouge, actualisez le G-buffer pour tenir compte de la visibilité et des niveaux de détail.

## Examiner les matériaux {#buffers}

Comparez la couleur sans éclairage à la visualisation des normales dans le repère du monde. Vérifiez l’orientation des surfaces avant de régler la lumière. Pour l’affichage, le banc d’essai ramène chaque composante des normales de l’intervalle −1…1 à l’intervalle 0…1.

```image
{"id":"material","src":"assets/cyngs_albedo.png","compare":"assets/cyngs_normals.png","labels":["Albédo","Normales"],"alt":"Albédo de l’arbre et normales dans le repère du monde","controls":"minimal"}
```
