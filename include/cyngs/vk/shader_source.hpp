// Copyright (c) 2026 CyNGS Contributors
// SPDX-License-Identifier: MIT
//
// SPIR-V shader source contract for cyngs_vk (mirrors CyNNL 0.4.0 / CyNRC conventions).
// Supports both CYNGS_EMBED_SPIRV=ON (embedded) and CYNGS_EMBED_SPIRV=OFF (loaded via SpirvLibrary).

#pragma once

#include "cyngs/core/types.hpp"
#include "cynnl/vk/shader_source.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>

namespace cyngs::vk {

using SpirvProgramInfo = cynnl::vk::SpirvProgramInfo;

[[nodiscard]] std::span<const SpirvProgramInfo> spirvPrograms() noexcept;
[[nodiscard]] const SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept;

[[nodiscard]] bool hasEmbeddedSpirv() noexcept;
[[nodiscard]] std::span<const uint32_t> embeddedSpirv(std::string_view name) noexcept;

class SpirvLibrary final : public cynnl::vk::IShaderBinarySource {
public:
    SpirvLibrary();
    ~SpirvLibrary() override;
    SpirvLibrary(SpirvLibrary&&) noexcept;
    SpirvLibrary& operator=(SpirvLibrary&&) noexcept;
    SpirvLibrary(const SpirvLibrary&) = delete;
    SpirvLibrary& operator=(const SpirvLibrary&) = delete;

    Status add(std::string_view name, std::span<const uint32_t> words);
    Status addBytes(std::string_view name, std::span<const std::byte> bytes);
    Result<uint32_t> loadDirectory(const std::filesystem::path& directory, bool requireAll = false);

    [[nodiscard]] std::span<const uint32_t> spirv(std::string_view name) const override;
    [[nodiscard]] uint32_t size() const noexcept;
    void clear() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cyngs::vk
