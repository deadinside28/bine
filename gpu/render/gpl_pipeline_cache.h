// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine render: self-learning deduplicating disk cache of observed full GPL pipeline states
// (`gpl_pipelines.bin`).
#pragma once

#include <filesystem>
#include <mutex>
#include <unordered_set>
#include <vector>

#include "bine/gpu_render_abi.h"
#include "common/types.h"
#include "render/pipeline_gpl.h"

namespace BineCore::Render {

class GplPipelineStateCache {
public:
    GplPipelineStateCache() = default;

    [[nodiscard]] static GplPipelineStateCache& Global() noexcept;

    bool Load(const std::filesystem::path& path, const BineGpuGplCacheKey& expected_key);
    bool Save(const std::filesystem::path& path, const BineGpuGplCacheKey& key) const;
    bool SaveIfDirty(const std::filesystem::path& path, const BineGpuGplCacheKey& key);

    bool RecordPipeline(const BineGpuGplPipelineStateEntry& entry);
    void ForEach(BineGpuGplPipelineEntryVisitFn visit_fn, void* user_data) const;

    [[nodiscard]] std::size_t Count() const;
    [[nodiscard]] bool IsDirty() const;
    void Clear();

private:
    [[nodiscard]] static GplFullPipelineKey MakeDedupKey(
        const BineGpuGplPipelineStateEntry& entry) noexcept;

    mutable std::mutex mutex_{};
    mutable std::mutex save_mutex_{};
    std::vector<BineGpuGplPipelineStateEntry> entries_{};
    std::unordered_set<GplFullPipelineKey, GplFullPipelineKeyHash> seen_{};
    u64 generation_ = 0;
    bool dirty_ = false;
};

} // namespace BineCore::Render
