---
id: troubleshooting
title: Dépannage
description: Résoudre les problèmes de configuration, de chargement sur GPU et de rendu.
section: Assistance
order: 8
sourceRevision: 1
---

## CMake ne trouve pas CyNNL {#cmake}

Vérifiez que `../CyNNL/CMakeLists.txt` déclare la version 0.4.0 ou ultérieure. Lancez la configuration depuis la racine de CyNGS. Si vous avez déplacé la dépendance, utilisez `"-DCYNNL_DIR=/chemin/absolu/vers/CyNNL"` avec les guillemets. Le journal de configuration doit indiquer CyNGS et le dossier CyNNL attendu.

## Le rapport indique CPU {#backend}

Le mode `auto` peut se replier sur le CPU. Compilez `vk-release`, essayez `--backend gpu` et lisez la première erreur. Vérifiez le pilote Vulkan et le périphérique de calcul. Si un programme SPIR-V manque, [fournissez les programmes au contexte](doc:vulkan#external) ou choisissez la configuration avec programmes intégrés.

## Aucune gaussienne ne s’affiche {#visibility}

Commencez avec une seule instance sans transformation, une caméra orientée vers le centre du modèle et la profondeur de scène désactivée. Vérifiez `CpuRenderStats::visibleInstances` ou `readVisibleAnchorCount` une fois les calculs terminés. Si les compteurs sont positifs, examinez le G-buffer avant éclairage et vérifiez la convention de profondeur.

## La surface paraît uniforme ou bruitée {#appearance}

[L’import OBJ](doc:bake#obj) applique un matériau uniforme. Comparez l’albédo et les normales pour vérifier les données d’entrée. Si le bruit apparaît uniquement en rendu stochastique, incrémentez l’indice d’image et comparez l’accumulation temporelle à `SortedAlphaSplat`. Pour isoler le coût des ombres, reprenez la même vue en désactivant `enableShadows3DGRT`.
