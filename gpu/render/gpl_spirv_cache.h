// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine render: compact disk cache of precompiled GPL stage SPIR-V binaries (`gpl_spirv_cache.bin`).
#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <span>
#include <unordered_map>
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

struct GplSpirvEntryView {
    u8 stage = GplSpirvOwnedEntry::StageFragment;
    bool sample_shading_enable = false;
    bool has_spec_constants = false;
    u64 pgm_hash = 0;
    u64 stage_state_hash = 0;
    u32 subgroup_size = 64;
    std::array<u32, kGplMaxSpecConstants> spec_values{};
    std::span<const u32> spirv{};
};

class GplSpirvMappedReader {
public:
    GplSpirvMappedReader() = default;
    ~GplSpirvMappedReader();

    GplSpirvMappedReader(const GplSpirvMappedReader&) = delete;
    GplSpirvMappedReader& operator=(const GplSpirvMappedReader&) = delete;
    GplSpirvMappedReader(GplSpirvMappedReader&& other) noexcept;
    GplSpirvMappedReader& operator=(GplSpirvMappedReader&& other) noexcept;

    [[nodiscard]] bool Open(const std::filesystem::path& path,
                            const BineGpuGplCacheKey& expected_key, bool use_mmap = true);
    void Close() noexcept;

    [[nodiscard]] bool IsOpen() const noexcept { return open_; }
    [[nodiscard]] bool IsMapped() const noexcept { return mapped_ptr_ != nullptr; }
    [[nodiscard]] std::size_t EntryCount() const noexcept { return records_.size(); }

    [[nodiscard]] bool Lookup(u8 stage, u64 pgm_hash, u64 stage_state_hash, u32 subgroup_size,
                              GplSpirvEntryView& out_view,
                              std::vector<u32>& scratch_spirv) const;

    [[nodiscard]] bool ReadAt(std::size_t index, GplSpirvEntryView& out_view,
                              std::vector<u32>& scratch_spirv) const;

    bool ForEach(BineGpuGplSpirvEntryVisitFn visit_fn, void* user_data) const;

private:
    struct IndexedRecord {
        u64 pgm_hash = 0;
        u64 stage_state_hash = 0;
        u64 spirv_offset = 0;
        u32 spirv_bytes = 0;
        u32 subgroup_size = 64;
        u8 stage = 0;
        u8 sample_shading_enable = 0;
        u8 has_spec_constants = 0;
        u8 spec_count = 0;
        std::array<u32, kGplMaxSpecConstants> spec_values{};
    };

    struct LookupKey {
        u64 pgm_hash = 0;
        u64 stage_state_hash = 0;
        u32 subgroup_size = 0;
        u8 stage = 0;

        bool operator==(const LookupKey&) const noexcept = default;
    };

    struct LookupKeyHash {
        std::size_t operator()(const LookupKey& k) const noexcept {
            u64 h = k.pgm_hash;
            h ^= k.stage_state_hash + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= (u64(k.subgroup_size) << 8) | k.stage;
            return static_cast<std::size_t>(h);
        }
    };

    bool ReadBytesAt(u64 offset, void* dst, std::size_t size) const noexcept;

    bool open_ = false;
    int fd_ = -1;
    std::filesystem::path path_{};
    const u8* mapped_ptr_ = nullptr;
    std::size_t mapped_size_ = 0;
    std::vector<IndexedRecord> records_{};
    std::unordered_map<LookupKey, std::size_t, LookupKeyHash> index_{};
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
