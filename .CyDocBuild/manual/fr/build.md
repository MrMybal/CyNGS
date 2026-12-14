---
id: build
title: Compiler les outils
description: Choisir une configuration CMake et lier les cibles utiles à votre application.
section: Prise en main
parent: overview
order: 2
sourceRevision: 1
---

## Compiler pour le CPU {#cpu}

Utilisez un compilateur C++20, CMake 3.23 ou ultérieur et Ninja. Sous Windows, ouvrez une invite de développement Visual Studio x64. Placez CyNNL 0.4.0 et CyNGS dans deux dossiers voisins. Si vous avez déjà les sources, commencez à `cd CyNGS`.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNGS.git
cd CyNGS
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release --no-tests=error
```

Exécutez `./build/cpu-release/cyngs-bake --help`. Si les options apparaissent, [créez votre premier fichier](doc:bake#first). Les configurations `cpu-debug` et `cpu-asan` permettent respectivement le débogage et la détection d’erreurs mémoire.

## Activer Vulkan {#vk}

Utilisez un périphérique de calcul et un pilote compatibles Vulkan 1.3. CyNNL recherche `slangc` et peut télécharger la version prévue sur les plateformes prises en charge. Pour compiler hors ligne, installez Slang 2026.23.1 au préalable et précisez le chemin absolu de l’exécutable avec `-DCYNNL_SLANGC_PATH`.

```sh
cmake --preset vk-release
cmake --build --preset vk-release
ctest --preset vk-release --no-tests=error
```

Utilisez `vk-release` pour les deux outils GPU en ligne de commande. La [configuration avec SPIR-V externe](doc:vulkan#external) s’adresse aux applications qui fournissent leurs propres programmes.

## Intégrer la bibliothèque {#link}

Si les dossiers `CyNGS` et `CyNNL` se trouvent à la racine de votre application, ajoutez ces lignes après `project()` dans CMake. Enregistrez [l’exemple](doc:cpu#preview) dans `preview.cpp`.

```cmake
set(CYNGS_ENABLE_VULKAN OFF CACHE BOOL "")
add_subdirectory(CyNGS)
add_executable(preview preview.cpp)
target_link_libraries(preview PRIVATE cyngs::core)
```

Liez `cyngs::bake` pour convertir des maillages. Pour le rendu GPU, activez `CYNGS_ENABLE_VULKAN` avec la valeur `ON` et liez `cyngs::vk`. Si vous déplacez CyNNL, indiquez le chemin absolu de ses sources dans `CYNNL_DIR`. Avec `CYNGS_USE_INSTALLED_CYNNL=ON`, CMake recherche un paquet CyNNL 0.4 installé qui fournit les cibles requises.
