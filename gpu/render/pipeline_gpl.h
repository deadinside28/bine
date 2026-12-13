// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine render: platform-neutral VK_EXT_graphics_pipeline_library (GPL) manager.
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <utility>
#include <vector>

#include <tsl/robin_map.h>

#include "bine/gpu_render_abi.h"
#include "common/types.h"
#include "render/gpl_cache_key.h"
#include "vulkan/vk_common.h"

namespace BineCore::Vulkan {
class Instance;
}

namespace BineCore::Render {

struct GplVertexInputKey {
    u32 topology = 3u;
    u8 primitive_restart_enable = 0;
    u8 vertex_input_dynamic_state = 1;
    u8 dynamic_topology = 0;

    bool operator==(const GplVertexInputKey&) const noexcept = default;
};

struct GplVertexInputKeyHash {
    std::size_t operator()(const GplVertexInputKey& key) const noexcept;
};

struct GplPreRasterKey {
    u64 vs_hash = 0;
    u64 gs_hash = 0;
    u64 tcs_hash = 0;
    u64 tes_hash = 0;
    u64 layout_bits = 0;
    u32 polygon_mode = 0;
    u32 provoking_vertex = 0;
    u32 patch_control_points = 0;
    u8 negative_one_to_one = 0;
    u8 depth_clip_enable = 1;
    u8 depth_clamp_enable = 0;

    bool operator==(const GplPreRasterKey&) const noexcept = default;
};

struct GplPreRasterKeyHash {
    std::size_t operator()(const GplPreRasterKey& key) const noexcept;
};

struct GplFragmentShaderKey {
    u64 fs_hash = 0;
    u64 color_spec_hash = 0;
    u64 layout_bits = 0;
    u32 rasterization_samples = 1;
    u8 sample_shading_enable = 0;
    u8 has_spec_constants = 0;

    bool operator==(const GplFragmentShaderKey&) const noexcept = default;
};

struct GplFragmentShaderKeyHash {
    std::size_t operator()(const GplFragmentShaderKey& key) const noexcept;
};

struct GplFragmentOutputKey {
    u32 num_color_attachments = 0;
    std::array<u32, kGplMaxColorAttachments> color_formats{};
    u32 depth_format = 0;
    u32 stencil_format = 0;
    u32 rasterization_samples = 1;
    u8 sample_shading_enable = 0;
    u64 blend_hash = 0;

    bool operator==(const GplFragmentOutputKey&) const noexcept = default;
};

struct GplFragmentOutputKeyHash {
    std::size_t operator()(const GplFragmentOutputKey& key) const noexcept;
};

struct GplFullPipelineKey {
    GplVertexInputKey vi{};
    GplPreRasterKey pr{};
    GplFragmentShaderKey fs{};
    GplFragmentOutputKey fo{};

    bool operator==(const GplFullPipelineKey&) const noexcept = default;
};

struct GplFullPipelineKeyHash {
    std::size_t operator()(const GplFullPipelineKey& key) const noexcept;
};

[[nodiscard]] GplVertexInputKey ToInternalViKey(const BineGpuGplVertexInputKey& k) noexcept;
[[nodiscard]] GplPreRasterKey ToInternalPrKey(const BineGpuGplPreRasterKey& k,
                                              bool eds3_pre_raster = false) noexcept;
void NormalizePreRasterKeyEds3(GplPreRasterKey& key) noexcept;
[[nodiscard]] GplFragmentShaderKey ToInternalFsKey(const BineGpuGplFragmentShaderKey& k) noexcept;
[[nodiscard]] GplFragmentOutputKey ToInternalFoKey(const BineGpuGplFragmentOutputKey& k) noexcept;
[[nodiscard]] GplFullPipelineKey ToInternalFullKey(const BineGpuGplFullPipelineKey& k) noexcept;

class GplManager {
public:
    GplManager(const BineCore::Vulkan::Instance& instance, const BineGpuGplConfig& cfg);
    ~GplManager();

    GplManager(const GplManager&) = delete;
    GplManager& operator=(const GplManager&) = delete;

    [[nodiscard]] bool IsSupported() const noexcept;
    [[nodiscard]] bool IsEds3PreRasterEnabled() const noexcept;
    [[nodiscard]] bool RetainsLtoInfo() const noexcept {
        return config_.retain_lto != 0u;
    }
    [[nodiscard]] bool UsesDynamicFsSpec() const noexcept {
        return (config_.statics_ext_enabled & BINE_GPU_GPL_CONFIG_FS_DYNAMIC_SPEC) != 0u;
    }

    [[nodiscard]] static u64 HashColorSpecConstants(const u32* values, u32 count) noexcept;
    [[nodiscard]] static u64 HashBlendState(const BineGpuGplFragmentOutputDesc& desc,
                                            u32 num_color_attachments) noexcept;

    [[nodiscard]] vk::Pipeline GetOrCreateVertexInput(const BineGpuGplVertexInputKey& key,
                                                      vk::PipelineCache cache, bool* out_miss);
    [[nodiscard]] vk::Pipeline GetOrCreatePreRaster(const BineGpuGplPreRasterKey& key,
                                                    const BineGpuGplPreRasterDesc& desc,
                                                    vk::PipelineCache cache, bool* out_miss);
    [[nodiscard]] vk::Pipeline GetOrCreateFragmentShader(const BineGpuGplFragmentShaderKey& key,
                                                         const BineGpuGplFragmentShaderDesc& desc,
                                                         vk::PipelineCache cache, bool* out_miss);
    [[nodiscard]] vk::Pipeline GetOrCreateFragmentOutput(const BineGpuGplFragmentOutputKey& key,
                                                         const BineGpuGplFragmentOutputDesc& desc,
                                                         vk::PipelineCache cache, bool* out_miss);

    [[nodiscard]] vk::Pipeline LinkPipeline(vk::Pipeline vi, vk::Pipeline pre_raster,
                                            vk::Pipeline frag_shader, vk::Pipeline frag_out,
                                            vk::PipelineLayout layout, vk::PipelineCache cache,
                                            bool optimized);

    [[nodiscard]] vk::Pipeline FindOptimized(const BineGpuGplFullPipelineKey& key) const;
    void StoreOptimized(const BineGpuGplFullPipelineKey& key, vk::Pipeline pipeline,
                        bool take_ownership);

    void EnqueueLtoTask(BineGpuRenderVoidTaskFn task_fn, void* user_data,
                        BineGpuRenderDestroyCtxFn destroy_fn);

    void RetirePipeline(vk::Pipeline pipeline, u64 retire_frame);
    void DrainRetired(u64 current_frame);
    void Shutdown();
    void FillStats(BineGpuGplStats& out_stats) const noexcept;

private:
    static constexpr std::size_t NumShards = 16;

    struct PipelineCacheLockGuard {
        const GplManager& self;
        bool exclusive;
        PipelineCacheLockGuard(const GplManager& s, bool excl) noexcept;
        ~PipelineCacheLockGuard() noexcept;
        PipelineCacheLockGuard(const PipelineCacheLockGuard&) = delete;
        PipelineCacheLockGuard& operator=(const PipelineCacheLockGuard&) = delete;
    };

    struct LtoTask {
        BineGpuRenderVoidTaskFn task_fn = nullptr;
        void* user_data = nullptr;
        BineGpuRenderDestroyCtxFn destroy_fn = nullptr;

        LtoTask() noexcept = default;
        LtoTask(BineGpuRenderVoidTaskFn fn, void* ud, BineGpuRenderDestroyCtxFn dfn) noexcept
            : task_fn{fn}, user_data{ud}, destroy_fn{dfn} {}
        LtoTask(LtoTask&& other) noexcept
            : task_fn{std::exchange(other.task_fn, nullptr)},
              user_data{std::exchange(other.user_data, nullptr)},
              destroy_fn{std::exchange(other.destroy_fn, nullptr)} {}
        LtoTask& operator=(LtoTask&& other) noexcept {
            if (this != &other) {
                Destroy();
                task_fn = std::exchange(other.task_fn, nullptr);
                user_data = std::exchange(other.user_data, nullptr);
                destroy_fn = std::exchange(other.destroy_fn, nullptr);
            }
            return *this;
        }
        LtoTask(const LtoTask&) = delete;
        LtoTask& operator=(const LtoTask&) = delete;
        ~LtoTask() noexcept {
            Destroy();
        }
        void Run() noexcept {
            if (task_fn != nullptr) {
                try {
                    task_fn(user_data);
                } catch (...) {
                }
            }
        }
        void Destroy() noexcept {
            if (destroy_fn != nullptr) {
                auto fn = std::exchange(destroy_fn, nullptr);
                void* ud = std::exchange(user_data, nullptr);
                task_fn = nullptr;
                try {
                    fn(ud);
                } catch (...) {
                }
            }
        }
    };

    struct OptEntry {
        vk::Pipeline pipeline{};
        bool owned = false;
    };

    template <typename Key, typename Hash>
    struct Shard {
        mutable std::shared_mutex mutex{};
        tsl::robin_map<Key, vk::Pipeline, Hash> map{};
    };

    template <typename Key, typename Hash, typename Builder>
    vk::Pipeline GetOrCreateImpl(std::array<Shard<Key, Hash>, NumShards>& shards, const Key& key,
                                 const Hash& hasher, std::atomic<u64>& count_stat,
                                 std::atomic<u64>* hit_stat, std::atomic<u64>* miss_stat,
                                 int hit_stat_kind, int miss_stat_kind, Builder&& builder,
                                 bool* out_miss);

    void EmitStat(BineGpuGplStatKind kind, u64 delta) const noexcept;
    [[nodiscard]] vk::PipelineCreateFlags LibraryFlags() const noexcept;

    [[nodiscard]] vk::Pipeline BuildVertexInput(const BineGpuGplVertexInputKey& key,
                                                vk::PipelineCache cache) const;
    [[nodiscard]] vk::Pipeline BuildPreRaster(const BineGpuGplPreRasterKey& key,
                                              const BineGpuGplPreRasterDesc& desc,
                                              vk::PipelineCache cache) const;
    [[nodiscard]] vk::Pipeline BuildFragmentShader(const BineGpuGplFragmentShaderKey& key,
                                                   const BineGpuGplFragmentShaderDesc& desc,
                                                   vk::PipelineCache cache) const;
    [[nodiscard]] vk::Pipeline BuildFragmentOutput(const BineGpuGplFragmentOutputKey& key,
                                                   const BineGpuGplFragmentOutputDesc& desc,
                                                   vk::PipelineCache cache) const;

    const BineCore::Vulkan::Instance& instance_;
    BineGpuGplConfig config_{};
    mutable std::shared_mutex fallback_pcache_mutex_{};

    std::array<Shard<GplVertexInputKey, GplVertexInputKeyHash>, NumShards> vi_shards_{};
    std::array<Shard<GplPreRasterKey, GplPreRasterKeyHash>, NumShards> pre_raster_shards_{};
    std::array<Shard<GplFragmentShaderKey, GplFragmentShaderKeyHash>, NumShards> fs_shards_{};
    std::array<Shard<GplFragmentOutputKey, GplFragmentOutputKeyHash>, NumShards> fo_shards_{};

    struct OptShard {
        mutable std::shared_mutex mutex{};
        tsl::robin_map<GplFullPipelineKey, OptEntry, GplFullPipelineKeyHash> map{};
    };
    std::array<OptShard, NumShards> opt_shards_{};

    std::atomic<u64> vi_count_{0};
    std::atomic<u64> pre_raster_count_{0};
    std::atomic<u64> fs_count_{0};
    std::atomic<u64> fo_count_{0};
    std::atomic<u64> hits_{0};
    std::atomic<u64> misses_{0};
    std::atomic<u64> pre_raster_hits_{0};
    std::atomic<u64> pre_raster_misses_{0};
    std::atomic<u64> fs_hits_{0};
    std::atomic<u64> fs_misses_{0};
    std::atomic<u64> fast_links_{0};
    std::atomic<u64> optimized_links_{0};
    mutable std::atomic<u64> optimized_hits_{0};
    std::atomic<u64> fast_link_total_ns_{0};
    std::atomic<u64> optimized_link_total_ns_{0};

    std::mutex lto_mutex_{};
    std::condition_variable lto_cv_{};
    std::deque<LtoTask> lto_queue_{};
    bool lto_stopping_ = false;
    std::vector<std::thread> lto_workers_{};

    std::mutex retired_mutex_{};
    std::vector<std::pair<u64, vk::Pipeline>> retired_pipelines_{};
};

} // namespace BineCore::Render
