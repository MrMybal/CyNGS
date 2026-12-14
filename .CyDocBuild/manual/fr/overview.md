---
id: overview
title: Du maillage à la lumière
description: Convertir un maillage, placer des instances et déplacer le soleil au moment du rendu.
section: Prise en main
order: 1
sourceRevision: 1
---

CyNGS transforme un maillage triangulé en un ensemble d’ancrages 3D et un petit réseau CyNNL. Pour chaque ancrage visible, le réseau produit plusieurs gaussiennes orientées. En mode PBR, le décodeur fournit l’albédo, la normale, la rugosité, l’opacité et la translucidité. Vous pouvez déplacer le soleil sans reconvertir l’arbre.

## Choisir un parcours {#start}

- **Premier essai** — [Compilez les outils CPU](doc:build#cpu) et [convertissez un arbre procédural](doc:bake#first). Vous pouvez commencer sans GPU ni fichier d’entrée.
- **Intégration au moteur** — [Produisez une image PPM en C++](doc:cpu#preview), puis [enregistrez les commandes Vulkan](doc:vulkan#record).
- **Qualité et coût** — [Comparez les modes de rendu](doc:render#paths) et examinez la [structure du fichier](doc:format#sections).

## Déplacer le soleil {#light}

Faites glisser le séparateur sur le feuillage. La caméra et l’arbre restent fixes. Seule la direction du soleil change, de 45° d’azimut et 65° de hauteur à 215° et 12°. Observez la lumière qui traverse les feuilles.

```image
{"id":"sun","src":"assets/cyngs_relight_noon.png","compare":"assets/cyngs_relight_sunset.png","alt":"Le même arbre sous un soleil haut puis rasant","labels":["Soleil haut","Soleil rasant"],"controls":"minimal"}
```

Ces vues proviennent du [banc d’essai Vulkan](doc:render#capture) avec tri des gaussiennes et ombres 3DGRT. L’exercice sur CPU utilise moins d’ancrages pour accélérer le premier calcul.
