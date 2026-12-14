# CyNGS 0.1.0

[English](VERSION.md) · [Français](VERSION.fr.md)

## Distribution des sources

Cette version comprend le moteur de référence CPU, le moteur de calcul Vulkan, le convertisseur de maillages, le banc d’essai et le format `.cyngs` v1. La compilation cible C++20 et CyNNL 0.4.0. Le [manuel](Documentation/Documentation.html#/fr/overview) anglais et français utilise CyDoc 0.2.0.

## Limites

- Le lecteur OBJ applique un matériau uniforme et ignore les bibliothèques de matériaux et les textures. Utilisez `PbrMesh` pour définir les propriétés par sommet.
- Les outils GPU autonomes attendent des shaders intégrés. Utilisez `vk-release` pour ces outils. Avec `vk-noembed`, fournissez une source de shaders externe au [contexte Vulkan](Documentation/Documentation.html#/fr/vulkan/external).
- La couverture stochastique change d’une image à l’autre. L’application hôte gère l’accumulation temporelle.

## Problèmes

Ces notes ne recensent pas les anomalies une à une. Consultez le [suivi des problèmes](https://github.com/MrMybal/CyNGS/issues) et indiquez la configuration choisie ainsi qu’un exemple minimal pour reproduire une anomalie.

[Retour au README](README.fr.md)
