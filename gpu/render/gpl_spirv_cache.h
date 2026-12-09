// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine render: compact disk cache of precompiled GPL stage SPIR-V binaries (`gpl_spirv_cache.bin`).
#pragma once

#include <array>
#include <filesystem>
#include <span>
#include <vector>

#include "bine/gpu_render_abi.h"
#include "common/types.h"
#include "render/gpl_cache_key.h"

namespace BineCore::Render {

struct GplSpirvOwnedEntry {
    static constexpr u8 StageFragment = 0;
    static constexpr u8 StageVertex = 1;
    static constexpr u8 StageCompute = 2;

    u8 stage = StageFragment;
    bool sample_shading_enable = false;
    bool has_spec_constants = false;
    u64 pgm_hash = 0;
    u64 stage_state_hash = 0;
    u32 subgroup_size = 64;
    std::array<u32, kGplMaxSpecConstants> spec_values{};
    std::vector<u32> spirv{};
};

class GplSpirvCache {
public:
    static void RecordRuntimeEntry(const BineGpuGplSpirvEntry& entry);
    [[nodiscard]] static bool RuntimeDirty() noexcept;
    [[nodiscard]] static std::size_t RuntimeCount() noexcept;
    static bool SaveRuntimeIfDirty(const std::filesystem::path& path,
                                   const BineGpuGplCacheKey& key);

    [[nodiscard]] static bool IsHeaderValid(const std::filesystem::path& path,
                                            const BineGpuGplCacheKey& expected_key);
    [[nodiscard]] static bool Load(const std::filesystem::path& path,
                                   const BineGpuGplCacheKey& expected_key,
                                   BineGpuGplSpirvEntryVisitFn visit_fn, void* user_data);
    [[nodiscard]] static bool LoadOwned(const std::filesystem::path& path,
                                        const BineGpuGplCacheKey& expected_key,
                                        std::vector<GplSpirvOwnedEntry>& out_entries);
    static bool Save(const std::filesystem::path& path, const BineGpuGplCacheKey& key,
                     std::span<const BineGpuGplSpirvEntry> entries);
    static bool SaveOwned(const std::filesystem::path& path, const BineGpuGplCacheKey& key,
                          const std::vector<GplSpirvOwnedEntry>& entries);
};

} // namespace BineCore::Render
