---
id: render
title: Comparer les modes de rendu
description: Choisir une méthode, évaluer le détail à distance et exporter une vue de référence.
section: Intégration
parent: vulkan
order: 6
sourceRevision: 1
---

## Choisir une méthode {#paths}

| `RenderPath` | Calcul du pixel | Cas d’usage |
| --- | --- | --- |
| `SortedAlphaSplat` | Projette des ellipses, trie les clés de tuile et de profondeur puis compose des tuiles de 16 × 16 pixels. | Commencez ici pour une référence reproductible. Prévoyez de la mémoire pour les couples tuile-gaussienne. |
| `StochasticSplat` | Échantillonne la couverture et résout la profondeur sans tri. | Essayez ce mode si le tri par base est coûteux. Incrémentez `frameIndex` et accumulez les images dans le moteur pour réduire le bruit. |
| `RayQuery3DGRT` | Évalue la réponse le long du rayon dans chaque ellipsoïde candidat. | Comparez la visibilité primaire à basse résolution avant d’augmenter le nombre de pixels. |

Vous pouvez aussi activer `enableShadows3DGRT` indépendamment du mode principal. Pour écrire votre propre code Slang, importez `cyngs` et `cyngs_ray` depuis `shaders/public`. Utilisez `cyngsEvalRayGaussian` pour évaluer une gaussienne le long d’un rayon.

## Examiner les transitions à distance {#lod}

CyNGS choisit les niveaux selon la taille projetée de chaque instance. Les objets proches utilisent plus d’ancrages. La transition mélange les niveaux et le filtre de projection élargit les petites empreintes en compensant leur opacité. Les vues ci-dessous conservent le même champ de vision à 20, 80 et 250 mètres.

```image
{"id":"distance","src":"assets/cyngs_lod_distances.png","alt":"Arbre à 20, 80 et 250 mètres de gauche à droite","controls":"minimal"}
```

## Capturer des images {#capture}

Utilisez la [configuration Vulkan](doc:build#vk). Le banc d’essai convertit l’arbre, le rocher et l’arche procéduraux, puis mesure le rendu d’une forêt en 1080p et 1440p. Pour choisir un GPU, indiquez une partie de son nom avec `--device`.

```sh
./build/vk-release/cyngs-bench --dump-images dumps/images --save-assets dumps/assets --iters 180
```

Comparez `mesh_gt_tree.ppm` et `cyngs_relight_noon.ppm`. Examinez le contour du tronc et le feuillage. Le rendu par gaussiennes comprend des ombres 3DGRT, ce qui explique aussi certaines différences d’éclairage.

```image
{"id":"reference","src":"assets/mesh_gt_tree.png","compare":"assets/cyngs_relight_noon.png","alt":"Maillage triangulé et représentation obtenue par gaussiennes","labels":["Maillage","Gaussiennes"],"controls":"minimal"}
```

La forêt ci-dessous utilise 1 000 instances, le tri alpha, la profondeur du sol et les ombres. Pour comparer les durées, conservez les mêmes valeurs de `--forest-count`, `--warmup` et `--frames`. Examinez séparément les colonnes du tri, de la rastérisation et des ombres.

```image
{"id":"forest","src":"assets/cyngs_forest_1000_sorted.png","alt":"Mille instances d’un même arbre sur un sol plat","controls":"minimal"}
```
