// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#include "cyngs/bake/baker.hpp"
#include "cyngs/core/mesh.hpp"
#include "cyngs/core/serializer.hpp"

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>

namespace {

void printUsage() {
    std::cout
        << "cyngs-bake: Offline Mesh -> .cyngs Relightable PBR Scaffold-GS Baker\n"
        << "Usage:\n"
        << "  cyngs-bake [options]\n\n"
        << "Options:\n"
        << "  --input <tree|rock|arch|path.obj>   Source asset (default: tree)\n"
        << "  --output <path.cyngs>               Output .cyngs path (default: asset.cyngs)\n"
        << "  --backend <auto|gpu|cpu>            Compute backend (default: auto)\n"
        << "  --anchors <128|256|512|N>           Fine LOD 0 anchor count (default: 256)\n"
        << "  --preset <tiny|balanced>            CyNNL MLP preset 2x16 / 2x32 (default: balanced)\n"
        << "  --shading <pbr|sh1|sh2>             Shading mode (default: pbr)\n"
        << "  --children <4|8>                    Child Gaussians per anchor (default: 4)\n"
        << "  --lods <1..4>                       Hierarchical LOD levels (default: 3)\n"
        << "  --views <N>                         Multi-view capture count (default: 24)\n"
        << "  --res <N>                           Capture resolution (default: 128)\n"
        << "  --iters <N>                         Optimization iterations (default: "
        << cyngs::NgsBakeConfig{}.iterations << ")\n"
        << "  --verbose                           Print per-iteration training loss\n"
        << "  -h, --help                          Show this help\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string input = "tree";
    std::string output = "asset.cyngs";
    cyngs::NgsBakeConfig cfg{};

    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        auto needVal = [&](const char* opt) -> std::string_view {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << opt << "\n";
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            printUsage();
            return 0;
        } else if (arg == "--input") {
            input = std::string(needVal("--input"));
        } else if (arg == "--output") {
            output = std::string(needVal("--output"));
        } else if (arg == "--backend") {
            auto v = needVal("--backend");
            if (v == "auto") cfg.backend = cyngs::BakeBackend::Auto;
            else if (v == "gpu") cfg.backend = cyngs::BakeBackend::Gpu;
            else if (v == "cpu") cfg.backend = cyngs::BakeBackend::Cpu;
            else { std::cerr << "Unknown backend: " << v << "\n"; return 2; }
        } else if (arg == "--anchors") {
            cfg.fineAnchorCount = static_cast<uint32_t>(std::stoul(std::string(needVal("--anchors"))));
        } else if (arg == "--preset") {
            auto v = needVal("--preset");
            if (v == "tiny") cfg.decoder.preset = cyngs::NgsPreset::Tiny;
            else if (v == "balanced") cfg.decoder.preset = cyngs::NgsPreset::Balanced;
            else { std::cerr << "Unknown preset: " << v << "\n"; return 2; }
        } else if (arg == "--shading") {
            auto v = needVal("--shading");
            if (v == "pbr") cfg.decoder.shading = cyngs::ShadingMode::RelightablePbr;
            else if (v == "sh1") cfg.decoder.shading = cyngs::ShadingMode::BakedShL1;
            else if (v == "sh2") cfg.decoder.shading = cyngs::ShadingMode::BakedShL2;
            else { std::cerr << "Unknown shading: " << v << "\n"; return 2; }
        } else if (arg == "--children") {
            cfg.decoder.childrenPerAnchor = static_cast<uint32_t>(std::stoul(std::string(needVal("--children"))));
        } else if (arg == "--lods") {
            cfg.lodLevels = static_cast<uint32_t>(std::stoul(std::string(needVal("--lods"))));
        } else if (arg == "--views") {
            cfg.viewCount = static_cast<uint32_t>(std::stoul(std::string(needVal("--views"))));
        } else if (arg == "--res") {
            cfg.viewResolution = static_cast<uint32_t>(std::stoul(std::string(needVal("--res"))));
        } else if (arg == "--iters") {
            cfg.iterations = static_cast<uint32_t>(std::stoul(std::string(needVal("--iters"))));
        } else if (arg == "--verbose") {
            cfg.verbose = true;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage();
            return 2;
        }
    }

    cyngs::PbrMesh mesh{};
    if (input == "tree") {
        mesh = cyngs::generateProceduralTree(20000u);
    } else if (input == "rock") {
        mesh = cyngs::generateProceduralRock(52u);
    } else if (input == "arch") {
        mesh = cyngs::generateProceduralArch(48u);
    } else {
        auto res = cyngs::loadObjMesh(input);
        if (!res.ok()) {
            std::cerr << "Error loading mesh: " << res.status().message << "\n";
            return 1;
        }
        mesh = std::move(res.value());
    }

    cyngs::NgsBakeReport report{};
    auto bakeRes = cyngs::bakeMesh(mesh, cfg, &report);
    if (!bakeRes.ok()) {
        std::cerr << "Baking failed: " << bakeRes.status().message << "\n";
        return 1;
    }

    auto saveSt = cyngs::saveAssetToFile(bakeRes.value(), output);
    if (!saveSt.ok()) {
        std::cerr << "Save failed: " << saveSt.message << "\n";
        return 1;
    }

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== CyNGS Bake Report ===\n"
              << "  Asset       : " << report.assetName << " (" << report.meshTriangles << " tris)\n"
              << "  Backend     : " << report.backendUsed << " (" << report.bakeSeconds << " s)\n"
              << "  Anchors     : " << report.totalAnchors << " (" << report.maxGaussians << " max Gaussians)\n"
              << "  Size        : " << (report.cyngsBytes / 1024.0) << " KB vs "
              << (report.meshBytes / 1024.0) << " KB mesh (" << report.compressionRatio << "x compression)\n"
              << "  Loss        : " << report.initialLoss << " -> " << report.finalLoss << "\n";
    for (const auto& m : report.lodMetrics) {
        std::cout << "  LOD " << m.lodLevel << " (@ " << m.distanceMeters << " m): "
                  << "Albedo PSNR=" << m.albedoPsnrDb << " dB, "
                  << "Alpha PSNR=" << m.alphaPsnrDb << " dB, "
                  << "Normal Err=" << m.normalErrorDeg << " deg, "
                  << "SSIM=" << m.ssim << "\n";
    }
    std::cout << "Saved: " << output << "\n";
    return 0;
}
