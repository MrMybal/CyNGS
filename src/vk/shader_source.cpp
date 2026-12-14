// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT

#include "cyngs/vk/shader_source.hpp"

#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(CYNGS_EMBEDDED_SPIRV) && CYNGS_EMBEDDED_SPIRV
#include "cyngs_builtin_spirv.hpp"
#endif

namespace cyngs::vk {

namespace {

inline constexpr SpirvProgramInfo kPrograms[] = {
#define CYNGS_PROGRAM(name, src, entry, prof, caps, defs) { #name, src, entry, prof, caps, defs },
#include "programs.inc"
#undef CYNGS_PROGRAM
};

} // namespace

std::span<const SpirvProgramInfo> spirvPrograms() noexcept {
    return kPrograms;
}

const SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept {
    for (const auto& p : kPrograms) {
        if (name == p.name) return &p;
    }
    return nullptr;
}

bool hasEmbeddedSpirv() noexcept {
#if defined(CYNGS_EMBEDDED_SPIRV) && CYNGS_EMBEDDED_SPIRV
    return true;
#else
    return false;
#endif
}

std::span<const uint32_t> embeddedSpirv(std::string_view name) noexcept {
#if defined(CYNGS_EMBEDDED_SPIRV) && CYNGS_EMBEDDED_SPIRV
    for (const auto& entry : detail::kBuiltinSpirv) {
        if (name == entry.name) return entry.words;
    }
#else
    (void)name;
#endif
    return {};
}

struct SpirvLibrary::Impl {
    std::unordered_map<std::string, std::vector<uint32_t>> map;
};

SpirvLibrary::SpirvLibrary() : impl_(std::make_unique<Impl>()) {}
SpirvLibrary::~SpirvLibrary() = default;
SpirvLibrary::SpirvLibrary(SpirvLibrary&&) noexcept = default;
SpirvLibrary& SpirvLibrary::operator=(SpirvLibrary&&) noexcept = default;

Status SpirvLibrary::add(std::string_view name, std::span<const uint32_t> words) {
    if (!findSpirvProgram(name)) {
        return Status::error(StatusCode::InvalidArgument, "Unknown CyNGS SPIR-V program: " + std::string(name));
    }
    if (auto s = cynnl::vk::validateSpirv(words, name); !s.ok()) {
        return s;
    }
    impl_->map[std::string(name)] = std::vector<uint32_t>(words.begin(), words.end());
    return Status::success();
}

Status SpirvLibrary::addBytes(std::string_view name, std::span<const std::byte> bytes) {
    if (bytes.empty() || (bytes.size() % 4u) != 0u) {
        return Status::error(StatusCode::InvalidFormat, "SPIR-V byte size must be a non-zero multiple of 4");
    }
    std::vector<uint32_t> words(bytes.size() / 4u);
    std::memcpy(words.data(), bytes.data(), bytes.size());
    return add(name, words);
}

Result<uint32_t> SpirvLibrary::loadDirectory(const std::filesystem::path& directory, bool requireAll) {
    std::unordered_map<std::string, std::vector<uint32_t>> loaded;
    for (const auto& prog : kPrograms) {
        const auto filePath = directory / (std::string(prog.name) + ".spv");
        std::ifstream f(filePath, std::ios::binary | std::ios::ate);
        if (!f) {
            if (requireAll) {
                return Status::error(StatusCode::IoError, "Missing required SPIR-V file: " + filePath.string());
            }
            continue;
        }
        const auto sz = f.tellg();
        if (sz <= 0 || (static_cast<uint64_t>(sz) % 4ull) != 0ull) {
            return Status::error(StatusCode::InvalidFormat, "Corrupt SPIR-V file: " + filePath.string());
        }
        std::vector<uint32_t> words(static_cast<size_t>(sz) / 4u);
        f.seekg(0, std::ios::beg);
        if (!f.read(reinterpret_cast<char*>(words.data()), sz)) {
            return Status::error(StatusCode::IoError, "Failed to read SPIR-V file: " + filePath.string());
        }
        if (auto s = cynnl::vk::validateSpirv(words, prog.name); !s.ok()) {
            return s;
        }
        loaded.emplace(prog.name, std::move(words));
    }
    const uint32_t count = static_cast<uint32_t>(loaded.size());
    for (auto& kv : loaded) {
        impl_->map[kv.first] = std::move(kv.second);
    }
    return count;
}

std::span<const uint32_t> SpirvLibrary::spirv(std::string_view name) const {
    auto it = impl_->map.find(std::string(name));
    if (it == impl_->map.end()) return {};
    return it->second;
}

uint32_t SpirvLibrary::size() const noexcept {
    return static_cast<uint32_t>(impl_->map.size());
}

void SpirvLibrary::clear() noexcept {
    impl_->map.clear();
}

} // namespace cyngs::vk
