<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel hors ligne</a><br>
      <a href="https://github.com/MrMybal/CyNGS">Dépôt</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNGS</strong><br>Cy Neural Gaussian Splatting
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.1.0</strong></a><br>Distribution des sources</p>
    </td>
  </tr>
</table>

<h1 align="center">CyNGS — Cy Neural Gaussian Splatting</h1>

CyNGS est une bibliothèque C++20 qui représente un maillage triangulé par des gaussiennes 3D. Convertissez le maillage une fois, placez plusieurs instances et modifiez l’éclairage pendant le rendu. Commencez avec le moteur de référence sur CPU ou enregistrez les commandes de calcul Vulkan dans votre moteur.

> **0.1.0 · Compilation depuis les sources**
>
> CyNGS utilise CyNNL 0.4.0. Consultez les [notes de version et les limites](VERSION.fr.md) avant de choisir une configuration.

[![Forêt de 1 000 instances avec tri alpha et ombres 3DGRT](Documentation/DocData/assets/cyngs_forest_1000_sorted.png)](Documentation/DocData/assets/cyngs_forest_1000_sorted.png)

## D’un arbre à une forêt

La forêt ci-dessus reprend un seul arbre procédural de 20 000 triangles. Avec le profil Balanced, 256 ancrages fins et trois niveaux de détail, le fichier obtenu occupe **36,31 Kio**. Chaque instance fournit une transformation et un biais de détail. Le moteur sélectionne les ancrages visibles, décode leurs gaussiennes et éclaire les surfaces obtenues.

- **Convertissez** un arbre, un rocher, une arche ou un maillage OBJ avec `cyngs-bake`. Le fichier `.cyngs` contient les ancrages, les plages de niveaux et le décodeur CyNNL.
- **Choisissez le rendu** par tri alpha, couverture stochastique sans tri ou calcul analytique le long de rayons. Comparez les [mesures de performance](BENCHMARKS.md) pour votre usage.
- **Modifiez l’éclairage** à partir de l’albédo, des normales, de la rugosité, de l’opacité et de la translucidité. Le [manuel](Documentation/Documentation.html#/fr/overview/light) compare le même arbre sous un soleil haut puis rasant.

[![Arbre à 20, 80 et 250 mètres à champ de vision constant](Documentation/DocData/assets/cyngs_lod_distances.png)](Documentation/DocData/assets/cyngs_lod_distances.png)

---

## Installation

Utilisez CMake 3.23 ou ultérieur, Ninja et un compilateur C++20. Sous Windows, lancez les commandes dans une invite de développement Visual Studio x64. La version CPU fonctionne sans Vulkan ni Slang. Placez les deux dépôts côte à côte.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNGS.git
cd CyNGS
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release --no-tests=error
./build/cpu-release/cyngs-bake --input tree --output build/tree.cyngs --backend cpu --anchors 64 --preset tiny --views 6 --res 64 --iters 12
```

La dernière commande convertit l’arbre fourni et écrit `build/tree.cyngs`. Lancez `./build/cpu-release/cyngs-bake --help` pour afficher toutes les options. Pour obtenir une image, suivez [l’exemple C++](Documentation/Documentation.html#/fr/cpu/preview).

Ouvrez `Documentation/Documentation.html` depuis la copie du dépôt et conservez le dossier `Documentation` complet. GitHub affiche le code HTML. Le lecteur interactif s’exécute localement dans un navigateur.

<details>
<summary>Compilation Vulkan, banc d’essai et cibles CMake</summary>

Utilisez un périphérique de calcul et un pilote compatibles Vulkan 1.3. CyNNL recherche `slangc` et peut télécharger Slang 2026.23.1 sur les plateformes prises en charge. Pour compiler hors ligne, indiquez le compilateur installé avec `CYNNL_SLANGC_PATH`.

```sh
cmake --preset vk-release
cmake --build --preset vk-release
ctest --preset vk-release --no-tests=error
./build/vk-release/cyngs-bench --dump-images dumps/images --save-assets dumps/assets --iters 180
```

Liez `cyngs::core` pour le rendu CPU et la sérialisation, `cyngs::bake` pour la conversion ou `cyngs::vk` pour Vulkan. Si les dépôts sont ailleurs, précisez le chemin absolu de CyNNL dans `CYNNL_DIR`. Consultez le [guide d’intégration](Documentation/Documentation.html#/fr/vulkan/record) et la [configuration SPIR-V externe](Documentation/Documentation.html#/fr/vulkan/external).

</details>

---

## Licence

CyNGS est sous [licence MIT](LICENSE). Conservez les notices tierces applicables lors de la distribution de la bibliothèque ou du manuel.

| Bibliothèque · sources | Licence · texte | Utilisation |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Réseaux CPU et Vulkan, entraînement et sérialisation |
| [doctest 2.4.11](third_party/doctest/doctest.h) | [MIT](licenses/doctest-MIT.txt) | Exécutables de test uniquement |
| [Vulkan-Headers 1.4.350](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 OU MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/vulkan-headers/LICENSE.md) | En-têtes Vulkan fournis par CyNNL |
| [volk 1.4.350](https://github.com/zeux/volk) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/volk/LICENSE.md) | Chargeur Vulkan fourni par CyNNL |
| [Slang 2026.23.1](https://github.com/shader-slang/slang/releases/tag/v2026.23.1) | [MIT et notices des composants](https://github.com/shader-slang/slang/blob/v2026.23.1/LICENSE) | Compilateur de shaders pour Vulkan |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Génération du manuel et lecteur hors ligne |
| [marked](https://github.com/markedjs/marked), [Prism](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [Notices MIT](Documentation/DocData/assets/licenses/THIRD-PARTY.txt) | Analyse du Markdown, coloration et assemblage du manuel |

## Références

- [Manuel hors ligne](Documentation/Documentation.html#/fr/overview)
- [Notes de version](VERSION.fr.md)
- [En-têtes publics](include/cyngs) · [Modules Slang](shaders/public)
- [Dépôt](https://github.com/MrMybal/CyNGS) · [Suivi des problèmes](https://github.com/MrMybal/CyNGS/issues)
