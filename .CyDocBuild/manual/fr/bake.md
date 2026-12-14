---
id: bake
title: Convertir un maillage
description: Traiter un exemple ou un fichier OBJ et interpréter les indicateurs de qualité.
section: Prise en main
parent: overview
order: 3
sourceRevision: 1
---

## Créer un petit arbre {#first}

Après la [compilation CPU](doc:build#cpu), lancez cette commande depuis la racine de CyNGS. Choisissez un dossier de sortie accessible en écriture.

```sh
./build/cpu-release/cyngs-bake --input tree --output build/tree.cyngs --backend cpu --anchors 64 --preset tiny --views 6 --res 64 --iters 12
```

Vérifiez que `Backend` affiche `cpu` et que le rapport se termine par `Saved: build/tree.cyngs`. Les trois niveaux contiennent 64, 16 et 8 ancrages. À raison de quatre gaussiennes par ancrage, le rapport donne un maximum de 352 gaussiennes. Le moteur choisit les niveaux selon la taille projetée, ce qui fait varier le nombre visible.

## Régler la conversion {#options}

| Option | Par défaut | Effet |
| --- | --- | --- |
| `--input` / `--output` | `tree` / `asset.cyngs` | Choisissez `tree`, `rock`, `arch` ou le chemin d’un OBJ. Changez de nom de sortie pour comparer plusieurs essais. |
| `--backend` | `auto` | Tente un calcul sur GPU si possible, puis se replie sur le CPU. Utilisez `gpu` pour afficher directement les erreurs du GPU. |
| `--preset` | `balanced` | Deux couches cachées de 32 neurones. `tiny` en utilise deux de 16. |
| `--anchors` / `--lods` | 256 / 3 | Réglez le nombre d’ancrages au niveau le plus fin et le nombre de niveaux. Par défaut, on obtient 256, 64 et 16 ancrages. |
| `--children` | 4 | Choisissez 4 ou 8 gaussiennes par ancrage. Leur nombre influe sur le coût du décodage et de la rastérisation. |
| `--views` / `--res` | 24 / 128 | Définissez le nombre de caméras et la largeur en pixels de chaque vue carrée d’entraînement. |
| `--iters` | 250 | Fixez le nombre d’étapes d’optimisation. Ajoutez `--verbose` pour suivre la fonction de perte. |
| `--shading` | `pbr` | Utilisez PBR pour l’éclairage dynamique. `sh1` et `sh2` sélectionnent les harmoniques sphériques de degrés 1 et 2. |

## Importer la géométrie {#obj}

```sh
./build/cpu-release/cyngs-bake --input arch.obj --output build/arch.cyngs --backend cpu
```

Le lecteur OBJ gère les sommets, les normales et les faces. Il triangule les polygones en éventail et applique un matériau uniforme. Pour régler la couleur, la rugosité et la translucidité par sommet, remplissez un `PbrMesh` puis appelez `bakeMesh(mesh, config, &report)` depuis `<cyngs/bake/baker.hpp>`. Vérifiez le résultat avant d’appeler `saveAssetToFile`.

## Lire le rapport {#quality}

Comparez les essais à distance et résolution identiques. Un PSNR d’albédo et un SSIM plus élevés indiquent une meilleure reproduction des couleurs. Le PSNR de l’alpha évalue la silhouette. Une erreur angulaire plus faible indique des normales plus proches de la référence. Le taux de compression compare les données du maillage au fichier sérialisé. Examinez le contour sur une [vue rendue](doc:render#capture) avant d’augmenter le nombre d’itérations.
