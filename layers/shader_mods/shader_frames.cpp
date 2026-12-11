// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: BINE_SHADER_FRAMES (shader_frames.h).

#include "shader_frames.h"

#include "drs_profile.h"
#include "synthesized_upscale.h"
#include "swapchain_upscale.h"
#include "spirv_info.h"
#include "shader_roles.h"
#include "shader_json.h"
#include "shader_catalog.h"
#include "layer_state.h"
#include "implicit_profile.h"
#include "frame_plugin_host.h"
#include "frame_intercept.h"
#include "drs_heap.h"
#include "drs_viewport.h"
#include "descriptor_buffer_tracker.h"
#include "descriptor_bindings.h"

#include <vector>
#include <utility>
#include <unordered_set>
#include <unordered_map>
#include <string>
#include <shared_mutex>
#include <mutex>
#include <type_traits>
#include <memory>
#include <map>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cinttypes>
#include <atomic>
#include <algorithm>

namespace BineShaderMods::Frames {

namespace detail {
std::atomic<bool> g_initialized{false};
std::atomic<bool> g_capture_on{false};
std::atomic<bool> g_capture_endless{false};
std::atomic<bool> g_drs_lightweight{false};
} // namespace detail

namespace {

struct Capture {
    bool enabled = false;
    bool endless = false; ///< a frame plugin without BINE_SHADER_FRAMES: every frame, 1..inf
    bool drs_lightweight = false; ///< drs_viewport without catalog: resource/descriptor tracking only
    uint32_t start = 1; ///< first present that closes a recorded frame (1-based)
    uint32_t count = 1; ///< frames to record (endless: unused)
    bool fallback_last = false; ///< test-only: no swapchain, last pass is the final one
};

bool InWindow(const Capture& capture, uint64_t frame) {
    return frame >= capture.start &&
           (capture.endless || frame < uint64_t{capture.start} + capture.count);
}

bool PluginDriven() {
    return FramePipeline::Requested() || DrsViewport::Active() || SwapchainUpscale::Active();
}

const Capture& Settings() {
    static const Capture capture = [] {
        Capture result;
        const bool plugin = FramePipeline::Requested() || DrsViewport::Active() ||
                            SwapchainUpscale::Active();
        bool windowed = false;
        const char* value = ImplicitProfile::Lookup("BINE_SHADER_FRAMES", "shader_frames");
        if (value != nullptr && value[0] != '\0') {
            char* end = nullptr;
            const unsigned long start = std::strtoul(value, &end, 10);
            unsigned long count = 1;
            if (end != nullptr && *end == ':') {
                count = std::strtoul(end + 1, nullptr, 10);
            }
            if (start == 0 || count == 0) {
                Log("bine-shader-mods: BINE_SHADER_FRAMES=%s is not N[:K] with N,K >= 1\n",
                    value);
            } else {
                result.start = static_cast<uint32_t>(start);
                result.count = static_cast<uint32_t>(count);
                windowed = true;
            }
        }
        const char* swapchain = std::getenv("BINE_SHADER_FRAMES_SWAPCHAIN");
        result.fallback_last = swapchain != nullptr && std::strcmp(swapchain, "last") == 0;
        const bool drs_lightweight =
            !windowed && !Catalog::FileEnabled() &&
            FramePipeline::Synthesized::GetScaleMode() ==
                FramePipeline::Synthesized::ScaleMode::kDrsViewport;
        if (!windowed) {
            if (!plugin) {
                return result;
            }
            if (drs_lightweight) {
                result.drs_lightweight = true;
                result.count = 0;
            } else {
                // A frame plugin is a per-frame consumer: run on every frame, not a test window.
                result.endless = true;
            }
        } else if (!Catalog::FileEnabled() && !plugin) {
            Log("bine-shader-mods: BINE_SHADER_FRAMES needs BINE_SHADER_CATALOG; frame capture off\n");
            return result;
        }
        result.enabled = true;
        if (result.drs_lightweight) {
            Log("bine-shader-mods: lightweight resource tracking for drs_viewport "
                "(frame capture off)\n");
            return result;
        }
        if (!Catalog::FileEnabled()) {
            Log("bine-shader-mods: frame capture is in memory only (no BINE_SHADER_CATALOG); "
                "frame JSONL is off\n");
        }
        if (result.endless) {
            Log("bine-shader-mods: frame capture on every frame (frame plugin)%s\n",
                result.fallback_last ? " (test fallback: last pass, frame per submit)" : "");
        } else {
            Log("bine-shader-mods: frame capture from present %lu, %lu frame(s)%s\n",
                static_cast<unsigned long>(result.start),
                static_cast<unsigned long>(result.count),
                result.fallback_last ? " (test fallback: last pass, frame per submit)" : "");
        }
        return result;
    }();
    // Publish before g_initialized: the hot Enabled()/Recording() path must never observe the
    // capture flags before Settings() has filled them.
    static const bool published = [] {
        detail::g_capture_on.store(capture.enabled, std::memory_order_relaxed);
        detail::g_capture_endless.store(capture.endless, std::memory_order_relaxed);
        detail::g_drs_lightweight.store(capture.drs_lightweight, std::memory_order_relaxed);
        detail::g_initialized.store(true, std::memory_order_release);
        if (capture.enabled && !capture.drs_lightweight) {
            DrsPerf::InvalidateInlineFastGuard();
        }
        return true;
    }();
    (void)published;
    return capture;
}

std::atomic<uint64_t> presents{0};
std::atomic<bool> finished{false};
std::atomic<uint64_t> diag_desc_writes{0};
std::atomic<uint64_t> diag_desc_image_writes{0};
std::atomic<uint64_t> diag_desc_template_updates{0};
std::atomic<uint64_t> diag_desc_binds{0};
std::atomic<uint64_t> diag_desc_pushes{0};
std::atomic<uint64_t> diag_desc_push_templates{0};
std::atomic<uint64_t> diag_desc_push_template_misses{0};
std::atomic<uint64_t> diag_desc_cmd_misses{0};
std::atomic<uint64_t> diag_desc_views_missing{0};
std::atomic<uint64_t> diag_desc_get_descriptor{0};
std::atomic<uint64_t> diag_desc_set_buffer_offsets{0};
std::atomic<uint64_t> diag_desc_db_images_resolved{0};

uint64_t FrameNumber() {
    return presents.load(std::memory_order_relaxed) + 1;
}

struct PipelineUse {
    VkPipeline pipeline = VK_NULL_HANDLE;
    std::shared_ptr<const Catalog::PipelineSnapshot> snapshot;
    uint64_t draws = 0;
    uint64_t vertices = 0;
    uint64_t indices = 0;
    uint64_t instances = 0;
    uint64_t indexed = 0;
    uint64_t indirect = 0;
    uint64_t fullscreen = 0;
};

struct PassRecord {
    bool dynamic = false;
    VkRenderPass render_pass = VK_NULL_HANDLE;
    uint32_t subpass = 0;
    std::vector<uint32_t> colors;
    std::vector<uint32_t> color_loads;
    std::vector<uint32_t> color_stores;
    std::vector<uint32_t> color_layouts;
    uint32_t color_attachments = 0;
    uint32_t depth_format = 0;
    uint32_t depth_load = 0;
    uint32_t depth_store = 0;
    uint32_t depth_layout = 0;
    uint32_t depth_attachments = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    bool formats_known = false;
    /// The pipeline whose rendering info filled `colors`/`depth_format` (dynamic rendering).
    VkPipeline formats_pipeline = VK_NULL_HANDLE;
    bool swapchain = false;
    bool suppressed = false; ///< a frame plugin replaced this pass; do not run its draws
    /// A graphics insertion cannot record a compute dispatch inside the pass. The plugin records
    /// into this secondary buffer at draw time; the layer executes it after the pass ends.
    VkCommandBuffer deferred_cb = VK_NULL_HANDLE;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    std::vector<VkImageView> color_views;
    VkImageView depth_view = VK_NULL_HANDLE;
    /// The layout each colour/depth attachment has after the pass (finalLayout for a render pass,
    /// the attachment layout for dynamic rendering). A deferred insertion runs in this layout.
    std::vector<uint32_t> color_after_layouts;
    uint32_t depth_after_layout = 0;
    /// The viewport/scissor the pass's draw actually uses (dynamic state or pipeline static state).
    bool viewport_known = false;
    float viewport[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool scissor_known = false;
    int32_t scissor[4] = {0, 0, 0, 0};
    std::vector<PipelineUse> uses;
    std::unordered_map<VkPipeline, size_t> use_index;
    VkPipeline last_use_pipeline = VK_NULL_HANDLE;
    size_t last_use_idx = 0;
    uint64_t draws = 0;
    uint64_t vertices = 0;
    uint64_t indices = 0;
    uint64_t instances = 0;
    uint64_t indexed = 0;
    uint64_t indirect = 0;
    uint64_t fullscreen = 0;
};

struct DispatchRecord {
    VkPipeline pipeline = VK_NULL_HANDLE;
    std::shared_ptr<const Catalog::PipelineSnapshot> snapshot;
    uint32_t groups[3] = {0, 0, 0};
    uint32_t after_pass = 0;
    bool indirect = false;
    bool ray_tracing = false; ///< vkCmdTraceRays*: groups are the ray grid, not thread groups
};

/// The pipeline bound to one bind point (Vulkan keeps graphics and compute separate). The layout
/// of the bound descriptor sets lives in CommandRecord::graphics_layout/compute_layout: sets are
/// tracked per bind point, not per pipeline.
struct BoundPipeline {
    VkPipeline pipeline = VK_NULL_HANDLE;
    std::shared_ptr<const Catalog::PipelineSnapshot> snapshot;
};

struct CommandRecord {
    std::vector<PassRecord> passes;
    std::vector<DispatchRecord> dispatches;
    bool in_pass = false;
    BoundPipeline graphics;
    BoundPipeline compute;
    BoundPipeline ray;
    std::vector<VkBuffer> vertex_buffers;
    std::vector<VkDescriptorSet> graphics_sets;
    std::vector<VkDescriptorSet> compute_sets;
    std::vector<VkDescriptorSet> ray_sets;
    /// Dynamic offsets per bound set index, in the set's dynamic-descriptor order (empty when the
    /// set has none or the layer could not attribute them safely).
    std::vector<std::vector<uint32_t>> graphics_dynamic;
    std::vector<std::vector<uint32_t>> compute_dynamic;
    std::vector<std::vector<uint32_t>> ray_dynamic;
    VkPipelineLayout graphics_layout = VK_NULL_HANDLE;
    VkPipelineLayout compute_layout = VK_NULL_HANDLE;
    VkPipelineLayout ray_layout = VK_NULL_HANDLE;
    std::map<uint32_t, std::vector<DescriptorBinding>> push_graphics; // set -> bindings
    std::map<uint32_t, std::vector<DescriptorBinding>> push_compute;
    std::map<uint32_t, std::vector<DescriptorBinding>> push_ray;
    std::map<uint32_t, std::vector<FrameUniform>> push_graphics_uniforms; // set -> uniforms
    std::map<uint32_t, std::vector<FrameUniform>> push_compute_uniforms;
    std::map<uint32_t, std::vector<FrameUniform>> push_ray_uniforms;
    /// Command buffers a deferred graphics insertion recorded into. The pool is created with
    /// RESET_COMMAND_BUFFER_BIT; the whole pool is destroyed when the game re-begins/resets/frees
    /// this command buffer (Vulkan guarantees the previous submission completed by then).
    VkCommandPool deferred_pool = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> deferred_buffers;
    /// Current dynamic viewport/scissor state; the pipeline's static state is used when the
    /// pipeline does not declare the corresponding dynamic state.
    bool viewport_known = false;
    float viewport[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool scissor_known = false;
    int32_t scissor[4] = {0, 0, 0, 0};
    uint32_t lightweight_passes = 0;
    bool lightweight_had_hdr = false;
    uint32_t lw_color_count = 0;
    VkImage lw_color_images[8]{};
    VkImageLayout lw_color_after_layouts[8]{};
    VkImage lw_depth_image = VK_NULL_HANDLE;
    VkImageLayout lw_depth_after_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    FrameDeviceInfo device;

    void ResetKeepCapacity(const FrameDeviceInfo& dev) {
        passes.clear();
        dispatches.clear();
        in_pass = false;
        lightweight_passes = 0;
        lightweight_had_hdr = false;
        lw_color_count = 0;
        lw_depth_image = VK_NULL_HANDLE;
        lw_depth_after_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        graphics = {};
        compute = {};
        ray = {};
        vertex_buffers.clear();
        graphics_sets.clear();
        compute_sets.clear();
        ray_sets.clear();
        for (auto& v : graphics_dynamic) v.clear();
        for (auto& v : compute_dynamic) v.clear();
        for (auto& v : ray_dynamic) v.clear();
        graphics_layout = VK_NULL_HANDLE;
        compute_layout = VK_NULL_HANDLE;
        ray_layout = VK_NULL_HANDLE;
        for (auto& kv : push_graphics) kv.second.clear();
        for (auto& kv : push_compute) kv.second.clear();
        for (auto& kv : push_ray) kv.second.clear();
        for (auto& kv : push_graphics_uniforms) kv.second.clear();
        for (auto& kv : push_compute_uniforms) kv.second.clear();
        for (auto& kv : push_ray_uniforms) kv.second.clear();
        viewport_known = false;
        std::memset(viewport, 0, sizeof(viewport));
        scissor_known = false;
        std::memset(scissor, 0, sizeof(scissor));
        device = dev;
    }
};

struct ImageInfo {
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct ViewInfo {
    VkImage image = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageSubresourceRange subresource{0, 0, 1, 0, 1};
};

std::shared_mutex mutex;
std::mutex pool_mutex;
std::atomic<bool> has_tracked_cmd_pools{false};
constexpr size_t kCmdShardCount = 64;
struct alignas(64) CommandShard {
    std::mutex mutex;
    std::unordered_map<VkCommandBuffer, std::unique_ptr<CommandRecord>> commands;
};
CommandShard cmd_shards[kCmdShardCount];
std::atomic<uint64_t> cmd_map_epoch{1};

struct CmdTlsCache {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    CommandRecord* ptr = nullptr;
    uint64_t epoch = 0;
};
thread_local CmdTlsCache tls_cmd_cache;

size_t CmdShardIndex(VkCommandBuffer cmd) {
    return (reinterpret_cast<uintptr_t>(cmd) >> 4) * 0x9e3779b97f4a7c15ull >> 58;
}

CommandShard& ShardOf(VkCommandBuffer cmd) { return cmd_shards[CmdShardIndex(cmd)]; }

inline bool IsDrsLightweightFast() noexcept {
    return detail::g_initialized.load(std::memory_order_acquire) &&
           detail::g_drs_lightweight.load(std::memory_order_relaxed);
}

CommandRecord* LockCommandLocked(VkCommandBuffer cmd, std::unique_lock<std::mutex>* guard) {
    CommandShard& shard = ShardOf(cmd);
    *guard = std::unique_lock<std::mutex>(shard.mutex);
    const uint64_t ep = cmd_map_epoch.load(std::memory_order_acquire);
    if (tls_cmd_cache.epoch == ep && tls_cmd_cache.cmd == cmd && tls_cmd_cache.ptr != nullptr) {
        return tls_cmd_cache.ptr;
    }
    const auto it = shard.commands.find(cmd);
    if (it == shard.commands.end()) {
        return nullptr;
    }
    CommandRecord* rec = it->second.get();
    tls_cmd_cache = CmdTlsCache{cmd, rec, ep};
    return rec;
}

CommandRecord* RecordingCommandRecordFast(VkCommandBuffer cmd, bool create_if_missing = false) {
    if (cmd == VK_NULL_HANDLE) {
        return nullptr;
    }
    const uint64_t ep = cmd_map_epoch.load(std::memory_order_acquire);
    if (tls_cmd_cache.epoch == ep && tls_cmd_cache.cmd == cmd && tls_cmd_cache.ptr != nullptr) {
        return tls_cmd_cache.ptr;
    }
    CommandShard& shard = ShardOf(cmd);
    std::scoped_lock guard{shard.mutex};
    auto it = shard.commands.find(cmd);
    if (it == shard.commands.end()) {
        if (!create_if_missing) {
            return nullptr;
        }
        it = shard.commands.emplace(cmd, std::make_unique<CommandRecord>()).first;
    }
    CommandRecord* rec = it->second.get();
    tls_cmd_cache = CmdTlsCache{cmd, rec, cmd_map_epoch.load(std::memory_order_relaxed)};
    return rec;
}

void ClearAllCommandShards() {
    for (size_t i = 0; i < kCmdShardCount; ++i) {
        std::scoped_lock guard{cmd_shards[i].mutex};
        if (!cmd_shards[i].commands.empty()) {
            cmd_map_epoch.fetch_add(1, std::memory_order_acq_rel);
            cmd_shards[i].commands.clear();
        }
    }
}

std::vector<PassRecord> pending_passes;
std::vector<DispatchRecord> pending_dispatches;
std::unordered_set<VkImage> swapchain_images; ///< union of the live swapchains' images
std::unordered_map<VkSwapchainKHR, std::vector<VkImage>> swapchain_image_lists;
std::unordered_set<VkSwapchainKHR> swapchains;
uint32_t swapchain_width = 0;
uint32_t swapchain_height = 0;
VkFormat swapchain_format = VK_FORMAT_UNDEFINED;
std::atomic<uint32_t> fast_swapchain_w{0};
std::atomic<uint32_t> fast_swapchain_h{0};
constexpr size_t kFastSwapImgs = 8;
std::atomic<VkImage> fast_swapchain_imgs[kFastSwapImgs]{};
std::atomic<uint32_t> fast_swapchain_img_count{0}; // UINT32_MAX => >8 images, fall back to mutex

std::atomic<uint64_t> g_view_cache_epoch{1};

void RebuildFastSwapchainCacheLocked() {
    fast_swapchain_w.store(swapchain_width, std::memory_order_relaxed);
    fast_swapchain_h.store(swapchain_height, std::memory_order_release);
    if (swapchain_images.size() <= kFastSwapImgs) {
        uint32_t idx = 0;
        for (VkImage img : swapchain_images) {
            fast_swapchain_imgs[idx++].store(img, std::memory_order_relaxed);
        }
        for (uint32_t i = idx; i < kFastSwapImgs; ++i) {
            fast_swapchain_imgs[i].store(VK_NULL_HANDLE, std::memory_order_relaxed);
        }
        fast_swapchain_img_count.store(idx, std::memory_order_release);
    } else {
        fast_swapchain_img_count.store(UINT32_MAX, std::memory_order_release);
    }
    g_view_cache_epoch.fetch_add(1, std::memory_order_release);
}

std::unordered_map<VkImageView, ViewInfo> view_images;
std::unordered_map<VkImage, ImageInfo> image_info;
std::unordered_map<VkFramebuffer, std::vector<VkImageView>> framebuffer_views;

struct ViewFastSlot {
    VkImageView view = VK_NULL_HANDLE;
    uint64_t epoch = 0;
    VkImage image = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    bool is_swapchain = false;
};

struct ViewTlsTable {
    static constexpr size_t kBuckets = 128;
    ViewFastSlot slots[kBuckets][2]{};
};

thread_local std::unique_ptr<ViewTlsTable> tls_view_table;

constexpr size_t kDescSetShardCount = 64;
struct alignas(64) DescSetShard {
    std::mutex mutex;
    std::unordered_map<VkDescriptorSet, DescriptorBindingMap> sets;
};
DescSetShard desc_set_shards[kDescSetShardCount];

template <typename H>
uint64_t HandleBits(H h) noexcept {
    if constexpr (std::is_pointer_v<H>) {
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h));
    } else {
        return static_cast<uint64_t>(h);
    }
}

size_t DescSetShardIdx(VkDescriptorSet set) noexcept {
    const uint64_t v = HandleBits(set);
    return static_cast<size_t>(((v >> 4) * 0x9e3779b97f4a7c15ull) >> 58);
}

void EraseDescriptorSetSharded(VkDescriptorSet set) {
    if (set == VK_NULL_HANDLE) return;
    DescSetShard& sh = desc_set_shards[DescSetShardIdx(set)];
    std::scoped_lock lk{sh.mutex};
    sh.sets.erase(set);
}

void ClearAllDescriptorSetShards() {
    for (size_t i = 0; i < kDescSetShardCount; ++i) {
        std::scoped_lock lk{desc_set_shards[i].mutex};
        desc_set_shards[i].sets.clear();
    }
}

std::unordered_map<VkCommandPool, std::unordered_set<VkCommandBuffer>> command_pool_buffers;
std::unordered_map<VkDescriptorPool, std::unordered_set<VkDescriptorSet>> descriptor_pool_sets;

constexpr size_t kLayoutShardCount = 32;
struct alignas(64) LayoutShard {
    std::mutex mutex;
    std::unordered_map<VkImage, VkImageLayout> map;
};
LayoutShard layout_shards[kLayoutShardCount];

size_t LayoutShardIdx(VkImage image) noexcept {
    const uint64_t v = HandleBits(image);
    return static_cast<size_t>((v >> 4) ^ (v >> 13)) & (kLayoutShardCount - 1);
}

void SetImageLayoutSharded(VkImage image, VkImageLayout layout) {
    if (image == VK_NULL_HANDLE) {
        return;
    }
    LayoutShard& sh = layout_shards[LayoutShardIdx(image)];
    std::scoped_lock lk{sh.mutex};
    if (layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        sh.map.erase(image);
    } else {
        sh.map[image] = layout;
    }
}

VkImageLayout GetImageLayoutSharded(VkImage image, VkImageLayout fallback) {
    if (image == VK_NULL_HANDLE) {
        return fallback;
    }
    LayoutShard& sh = layout_shards[LayoutShardIdx(image)];
    std::scoped_lock lk{sh.mutex};
    const auto it = sh.map.find(image);
    return it != sh.map.end() ? it->second : fallback;
}

void ClearAllLayoutShards() {
    for (size_t i = 0; i < kLayoutShardCount; ++i) {
        std::scoped_lock lk{layout_shards[i].mutex};
        layout_shards[i].map.clear();
    }
}


void SetImageLayoutLocked(VkImage image, VkImageLayout layout) {
    SetImageLayoutSharded(image, layout);
}

VkImageLayout ImageLayoutLocked(VkImage image, VkImageLayout fallback) {
    return GetImageLayoutSharded(image, fallback);
}

bool IsSwapchainViewLocked(VkImageView view) { // mutex held
    const auto it = view_images.find(view);
    return it != view_images.end() && swapchain_images.count(it->second.image) != 0;
}

bool IsSwapchainImage(const std::vector<VkImageView>& views) { // mutex held
    for (const VkImageView view : views) {
        if (IsSwapchainViewLocked(view)) {
            return true;
        }
    }
    return false;
}

bool PassHitsSwapchain(const PassRecord& pass) { // mutex held
    if (IsSwapchainImage(pass.color_views)) {
        return true;
    }
    return pass.depth_view != VK_NULL_HANDLE && IsSwapchainViewLocked(pass.depth_view);
}

bool HasVertexBuffers(const CommandRecord& record) {
    for (const VkBuffer buffer : record.vertex_buffers) {
        if (buffer != VK_NULL_HANDLE) {
            return true;
        }
    }
    return false;
}

PipelineUse& UseOf(PassRecord& pass, VkPipeline pipeline,
                   const std::shared_ptr<const Catalog::PipelineSnapshot>& snapshot) {
    if (pass.last_use_pipeline == pipeline && pass.last_use_idx < pass.uses.size()) {
        return pass.uses[pass.last_use_idx];
    }
    const auto it = pass.use_index.find(pipeline);
    if (it != pass.use_index.end()) {
        pass.last_use_pipeline = pipeline;
        pass.last_use_idx = it->second;
        return pass.uses[it->second];
    }
    const size_t idx = pass.uses.size();
    pass.use_index[pipeline] = idx;
    pass.uses.push_back(PipelineUse{});
    pass.uses.back().pipeline = pipeline;
    pass.uses.back().snapshot = snapshot;
    pass.last_use_pipeline = pipeline;
    pass.last_use_idx = idx;
    return pass.uses.back();
}

/// Dynamic rendering has no render-pass object: the formats are the pipeline's rendering info.
/// `force` replaces formats prefilled from a pipeline that was still bound from the previous
/// pass: a bind inside the pass is the one the draws actually use.
void FillDynamicFormats(PassRecord& pass, VkPipeline pipeline,
                        const Catalog::PipelineSnapshot& snapshot, bool force) {
    if (!pass.dynamic || (pass.formats_known && !force) || !snapshot.facts.valid) {
        return;
    }
    pass.colors = snapshot.facts.color_formats;
    if (pass.color_views.empty()) {
        // VkRenderingInfo has no colour attachments: formats of the pipeline's slots are not
        // targets of this pass (e.g. a depth-only dynamic shadow pass).
        pass.colors.clear();
    }
    pass.depth_format = snapshot.facts.depth_format != 0 ? snapshot.facts.depth_format
                                                         : snapshot.facts.stencil_format;
    pass.formats_known = true;
    pass.formats_pipeline = pipeline;
}

void AppendHashText(std::string& out, uint64_t hash) {
    char text[32];
    std::snprintf(text, sizeof(text), "%016" PRIx64, hash);
    out += text;
}

void AppendUint(std::string& out, bool& first, const char* key, uint64_t value) {
    AppendJsonKey(out, first, key);
    out += std::to_string(value);
}

void AppendBool(std::string& out, bool& first, const char* key, bool value) {
    AppendJsonKey(out, first, key);
    out += value ? "true" : "false";
}

void AppendStringField(std::string& out, bool& first, const char* key, const std::string& value) {
    AppendJsonKey(out, first, key);
    AppendJsonString(out, value);
}

void AppendExtent(std::string& out, bool& first, const char* key, uint32_t width,
                  uint32_t height) {
    AppendJsonKey(out, first, key);
    out.push_back('[');
    out += std::to_string(width);
    out.push_back(',');
    out += std::to_string(height);
    out.push_back(']');
}

void AppendRatio(std::string& out, uint32_t value, uint32_t reference) {
    if (reference == 0) {
        out += "0.000";
        return;
    }
    const uint64_t per_mille =
        (static_cast<uint64_t>(value) * 1000 + reference / 2) / reference;
    out += std::to_string(per_mille / 1000);
    out.push_back('.');
    const uint64_t fraction = per_mille % 1000;
    if (fraction < 100) {
        out.push_back('0');
    }
    if (fraction < 10) {
        out.push_back('0');
    }
    out += std::to_string(fraction);
}

void AppendScale(std::string& out, bool& first, const char* key, uint32_t width, uint32_t height,
                 uint32_t swap_width, uint32_t swap_height) {
    AppendJsonKey(out, first, key);
    out.push_back('[');
    AppendRatio(out, width, swap_width);
    out.push_back(',');
    AppendRatio(out, height, swap_height);
    out.push_back(']');
}

bool IsPowerOfTwo(uint32_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

void AppendFormats(std::string& out, bool& first, const char* key,
                   const std::vector<uint32_t>& formats) {
    AppendJsonKey(out, first, key);
    out.push_back('[');
    bool first_format = true;
    for (const uint32_t format : formats) {
        if (!first_format) {
            out.push_back(',');
        }
        first_format = false;
        AppendJsonString(out, FormatName(format));
    }
    out.push_back(']');
}

void AppendOps(std::string& out, bool& first, const char* key, const std::vector<uint32_t>& ops,
               bool loads) {
    AppendJsonKey(out, first, key);
    out.push_back('[');
    bool first_op = true;
    for (const uint32_t op : ops) {
        if (!first_op) {
            out.push_back(',');
        }
        first_op = false;
        AppendJsonString(out, loads ? LoadOpName(op) : StoreOpName(op));
    }
    out.push_back(']');
}

void AppendStages(std::string& out, bool& first, const char* key,
                  const std::vector<Catalog::StageRef>& stages) {
    if (stages.empty()) {
        return;
    }
    AppendJsonKey(out, first, key);
    out.push_back('[');
    bool first_stage = true;
    for (const Catalog::StageRef& stage : stages) {
        if (!first_stage) {
            out.push_back(',');
        }
        first_stage = false;
        out.push_back('{');
        bool first_field = true;
        AppendStringField(out, first_field, "stage", StageName(stage.stage));
        AppendJsonKey(out, first_field, "hash");
        out.push_back('"');
        AppendHashText(out, stage.hash);
        out.push_back('"');
        if (!stage.name.empty()) {
            AppendStringField(out, first_field, "name", stage.name);
        }
        out.push_back('}');
    }
    out.push_back(']');
}

struct SceneState {
    uint32_t width = 0;
    uint32_t height = 0;
    bool had_hdr = false;
};

void DispatchExtent(const DispatchRecord& dispatch, const Catalog::PipelineSnapshot& snapshot,
                    bool known, uint32_t* out_width, uint32_t* out_height) {
    *out_width = 0;
    *out_height = 0;
    if (dispatch.ray_tracing || (known && snapshot.ray_tracing)) {
        if (!dispatch.indirect && dispatch.groups[0] != 0 && dispatch.groups[1] != 0) {
            *out_width = dispatch.groups[0];
            *out_height = dispatch.groups[1];
        }
        return;
    }
    if (!known || dispatch.indirect) {
        return;
    }
    if (snapshot.local_size[0] == 0 || snapshot.local_size[1] <= 1 ||
        snapshot.local_size[2] != 1 || dispatch.groups[0] == 0 || dispatch.groups[1] == 0 ||
        dispatch.groups[2] != 1) {
        return;
    }
    const uint64_t width = static_cast<uint64_t>(dispatch.groups[0]) * snapshot.local_size[0];
    const uint64_t height = static_cast<uint64_t>(dispatch.groups[1]) * snapshot.local_size[1];
    if (width <= 0xffffffffu && height <= 0xffffffffu) {
        *out_width = static_cast<uint32_t>(width);
        *out_height = static_cast<uint32_t>(height);
    }
}

// --- frame pipeline input (frame_intercept.h) ------------------------------------------------

FrameImage ImageOfViewLocked(VkImageView view, uint32_t fallback_format, VkImageLayout layout) {
    FrameImage image;
    image.view = view;
    image.layout = layout;
    const auto view_it = view_images.find(view);
    if (view_it != view_images.end()) {
        image.image = view_it->second.image;
        image.format = view_it->second.format;
        const auto image_it = image_info.find(image.image);
        if (image_it != image_info.end()) {
            if (image_it->second.format != VK_FORMAT_UNDEFINED) {
                image.format = image_it->second.format;
            }
            image.width = image_it->second.width;
            image.height = image_it->second.height;
        }
    } else if (view != VK_NULL_HANDLE) {
        diag_desc_views_missing.fetch_add(1, std::memory_order_relaxed);
    }
    if (image.format == VK_FORMAT_UNDEFINED && fallback_format != 0) {
        image.format = static_cast<VkFormat>(fallback_format);
    }
    return image;
}

void AddBoundImageLocked(VkImageView view, VkImageLayout layout, bool storage, uint32_t set,
                         uint32_t binding, std::vector<FrameImage>* sampled,
                         std::vector<FrameImage>* writes) {
    std::vector<FrameImage>& target = storage ? *writes : *sampled;
    for (const FrameImage& existing : target) {
        // The same view may be bound at several (set, binding) pairs; each one needs its own key
        // in the per-binding DRS mask.
        if (existing.view == view && existing.set == set && existing.binding == binding) {
            return;
        }
    }
    FrameImage image = ImageOfViewLocked(view, 0, layout);
    image.set = set;
    image.binding = binding;
    target.push_back(image);
}

void CollectDescriptorImagesLocked(const CommandRecord& record, VkCommandBuffer command_buffer,
                                   VkPipelineBindPoint bind_point,
                                   std::vector<FrameImage>* sampled,
                                   std::vector<FrameImage>* writes) {
    const bool graphics = bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS;
    const bool ray = bind_point == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR;
    const std::vector<VkDescriptorSet>& sets =
        graphics ? record.graphics_sets : ray ? record.ray_sets : record.compute_sets;
    const std::map<uint32_t, std::vector<DescriptorBinding>>& pushed =
        graphics ? record.push_graphics : ray ? record.push_ray : record.push_compute;
    // A vkd3d-proton bindless array can hold 65k elements. The contract only needs a bounded
    // sample of the live views; walking every element for every recorded draw is what made the
    // recorder unusable with descriptor indexing.
    //
    // The set number is the vector index: vkCmdBindDescriptorSets stores sets at first_set + i.
    // The per-binding DRS rewrite needs it to name the exact (set, binding) a sample reads.
    const auto collect = [&](uint32_t set, const DescriptorBinding& binding) {
        AddBoundImageLocked(binding.view, binding.layout, binding.storage, set, binding.binding,
                            sampled, writes);
    };
    for (uint32_t set = 0; set < sets.size(); ++set) {
        const VkDescriptorSet dset = sets[set];
        if (dset == VK_NULL_HANDLE) {
            continue;
        }
        DescSetShard& sh = desc_set_shards[DescSetShardIdx(dset)];
        std::scoped_lock lk{sh.mutex};
        const auto it = sh.sets.find(dset);
        if (it != sh.sets.end()) {
            VisitDescriptorBindings(it->second, 64, 256,
                                    [&](const DescriptorBinding& binding) {
                                        collect(set, binding);
                                    });
        }
    }
    for (const auto& entry : pushed) {
        VisitDescriptorBindings(entry.second, 64, 256,
                                [&](const DescriptorBinding& binding) {
                                    collect(entry.first, binding);
                                });
    }
    // VK_EXT_descriptor_buffer: the sets bound by vkCmdSetDescriptorBufferOffsetsEXT have no
    // VkDescriptorSet; the tracker resolves their bound bytes back to image views. The layout
    // recorded by vkCmdSetDescriptorBufferOffsetsEXT is the one those sets were bound with; a
    // pipeline layout from an earlier vkCmdBindDescriptorSets (record.*_layout) may be a different
    // one and would resolve the offsets against the wrong set layouts.
    std::vector<Descriptors::BoundImage> buffer_images;
    Descriptors::DescriptorBufferImages(command_buffer, bind_point, VK_NULL_HANDLE,
                                        &buffer_images);
    if (!buffer_images.empty()) {
        diag_desc_db_images_resolved.fetch_add(buffer_images.size(), std::memory_order_relaxed);
    }
    for (const Descriptors::BoundImage& image : buffer_images) {
        AddBoundImageLocked(image.view, image.layout, image.storage, image.set, image.binding,
                            sampled, writes);
    }
}

/// A compute dispatch without a usable local-size estimate still has a render extent: the largest
/// image it writes (a denoiser output) or, without a write, the largest one it reads. A 1x1 LUT
/// binding must not win over the full-resolution target, hence the area comparison.
void ExtentFromImages(const std::vector<FrameImage>& images, uint32_t* width, uint32_t* height) {
    uint64_t best = 0;
    for (const FrameImage& image : images) {
        if (image.width == 0 || image.height == 0) {
            continue;
        }
        const uint64_t area = static_cast<uint64_t>(image.width) * image.height;
        if (area > best) {
            best = area;
            *width = image.width;
            *height = image.height;
        }
    }
}

struct RecordingScene {
    uint32_t width = 0;
    uint32_t height = 0;
    bool had_hdr = false;
};

/// The scene of the last closed frame, kept when its pass records are dropped so the first pass of
/// the next frame still has a scale/HDR hint (shader_frames.cpp: continuous capture).
RecordingScene previous_scene;

RecordingScene SceneBeforeLocked(const std::vector<PassRecord>& passes, size_t before) {
    RecordingScene scene;
    if (before == 0) {
        scene = previous_scene;
    }
    for (size_t i = 0; i < before && i < passes.size(); ++i) {
        const PassRecord& pass = passes[i];
        for (const uint32_t format : pass.colors) {
            if (IsHdrFormat(format)) {
                scene.had_hdr = true;
                break;
            }
        }
        if (pass.color_attachments >= 1 && !pass.swapchain && pass.width >= 64 &&
            pass.height >= 64) {
            const bool updates = pass.depth_attachments >= 1 || pass.color_attachments >= 2 ||
                                 pass.draws >= 4 || scene.width == 0 ||
                                 (pass.width >= scene.width && pass.height >= scene.height);
            if (updates) {
                scene.width = pass.width;
                scene.height = pass.height;
            }
        }
    }
    return scene;
}

FrameFacts RecordingFactsLocked(const CommandRecord& record, bool is_dispatch,
                                const uint32_t groups[3], size_t pass_index,
                                const Catalog::PipelineSnapshot* snapshot,
                                bool is_ray_tracing = false) {
    FrameFacts facts;
    facts.known = true;
    facts.is_dispatch = is_dispatch;
    facts.frame = static_cast<uint32_t>(FrameNumber());
    facts.passes = static_cast<uint32_t>(record.passes.size());
    facts.swapchain_width = swapchain_width;
    facts.swapchain_height = swapchain_height;
    facts.scale_known = swapchain_width != 0 && swapchain_height != 0;
    if (is_dispatch) {
        facts.after_pass = static_cast<uint32_t>(record.passes.size());
        facts.dispatch_groups[0] = groups[0];
        facts.dispatch_groups[1] = groups[1];
        facts.dispatch_groups[2] = groups[2];
        uint32_t width = 0;
        uint32_t height = 0;
        if (is_ray_tracing || (snapshot != nullptr && snapshot->ray_tracing)) {
            if (groups[0] != 0 && groups[1] != 0) {
                width = groups[0];
                height = groups[1];
            }
        } else if (snapshot != nullptr && snapshot->local_size[0] != 0 &&
                   snapshot->local_size[1] > 1 && snapshot->local_size[2] == 1 && groups[0] != 0 &&
                   groups[1] != 0 && groups[2] == 1) {
            const uint64_t est_width =
                static_cast<uint64_t>(groups[0]) * snapshot->local_size[0];
            const uint64_t est_height =
                static_cast<uint64_t>(groups[1]) * snapshot->local_size[1];
            if (est_width <= 0xffffffffu && est_height <= 0xffffffffu) {
                width = static_cast<uint32_t>(est_width);
                height = static_cast<uint32_t>(est_height);
            }
        }
        facts.width = width;
        facts.height = height;
        facts.scale_known = facts.scale_known && width != 0 && height != 0;
        if (facts.scale_known) {
            facts.scale_x = static_cast<float>(width) / static_cast<float>(swapchain_width);
            facts.scale_y = static_cast<float>(height) / static_cast<float>(swapchain_height);
        }
    } else {
        const PassRecord& pass = record.passes[pass_index];
        facts.pass = static_cast<uint32_t>(pass_index + 1);
        facts.width = pass.width;
        facts.height = pass.height;
        facts.swapchain_target = pass.swapchain;
        facts.final_pass = pass.swapchain;
        facts.color_count = pass.color_attachments;
        facts.depth_count = pass.depth_attachments;
        facts.draws = static_cast<uint32_t>(pass.draws);
        if (facts.scale_known) {
            facts.scale_x = static_cast<float>(pass.width) / static_cast<float>(swapchain_width);
            facts.scale_y = static_cast<float>(pass.height) / static_cast<float>(swapchain_height);
        }
    }
    const RecordingScene scene = SceneBeforeLocked(
        record.passes, is_dispatch ? record.passes.size() : pass_index);
    facts.scene_width = scene.width;
    facts.scene_height = scene.height;
    facts.had_hdr_scene = scene.had_hdr;
    return facts;
}

/// The most recent completed pass that rendered a 3D scene: a colour target plus depth, not the
/// swapchain. A tonemap/composite pass often samples that colour through a bindless descriptor the
/// layer cannot resolve; the producing pass attachments are still an exact observation.
void SceneImagesBeforeLocked(const CommandRecord& record, size_t pass_index, FrameInterceptInput* input) {
    const auto resolve_image = [](VkImageView view, uint32_t format, uint32_t layout_raw) {
        FrameImage img = ImageOfViewLocked(view, format, static_cast<VkImageLayout>(layout_raw));
        img.layout = ImageLayoutLocked(img.image, static_cast<VkImageLayout>(img.layout));
        return img;
    };
    for (size_t i = pass_index; i-- > 0;) {
        const PassRecord& pass = record.passes[i];
        if (pass.swapchain || pass.depth_view == VK_NULL_HANDLE || pass.color_views.empty()) {
            continue;
        }
        const uint32_t color_fmt = pass.colors.empty() ? 0u : pass.colors[0];
        const uint32_t color_lay =
            pass.color_layouts.empty() ? static_cast<uint32_t>(VK_IMAGE_LAYOUT_UNDEFINED)
                                       : pass.color_layouts[0];
        const FrameImage color = resolve_image(pass.color_views[0], color_fmt, color_lay);
        if (color.width == 0 || color.height == 0 || IsDepthFormat(static_cast<uint32_t>(color.format))) {
            continue;
        }
        const uint32_t depth_lay = pass.depth_after_layout != 0 ? pass.depth_after_layout : pass.depth_layout;
        const FrameImage depth = resolve_image(pass.depth_view, pass.depth_format, depth_lay);
        if (depth.width != color.width || depth.height != color.height) {
            continue;
        }
        input->has_scene_color = true;
        input->scene_color = color;
        input->has_scene_depth = true;
        input->scene_depth = depth;
        return;
    }
}

void AppendPushedAndDbUniforms(const CommandRecord& record, VkCommandBuffer command_buffer,
                                 VkPipelineBindPoint bind_point, std::vector<FrameUniform>* out) {
    if (out == nullptr) {
        return;
    }
    const std::map<uint32_t, std::vector<FrameUniform>>* pushed = nullptr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        pushed = &record.push_graphics_uniforms;
        layout = record.graphics_layout;
    } else if (bind_point == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
        pushed = &record.push_ray_uniforms;
        layout = record.ray_layout;
    } else {
        pushed = &record.push_compute_uniforms;
        layout = record.compute_layout;
    }
    if (pushed != nullptr) {
        for (const auto& [set_idx, uniforms] : *pushed) {
            (void)set_idx;
            out->insert(out->end(), uniforms.begin(), uniforms.end());
        }
    }
    std::vector<Descriptors::BoundUniform> db_uniforms;
    Descriptors::DescriptorBufferUniforms(command_buffer, bind_point, layout, &db_uniforms);
    for (const Descriptors::BoundUniform& u : db_uniforms) {
        out->push_back(FrameUniform{u.set, u.binding, u.buffer, u.offset, u.range, false});
    }
}

FrameInterceptInput BuildPassInputLocked(CommandRecord& record, size_t pass_index,
                                         VkCommandBuffer command_buffer) {    FrameInterceptInput input;
    PassRecord& pass = record.passes[pass_index];
    input.valid = true;
    input.is_dispatch = false;
    input.frame = FrameNumber();
    input.pass = static_cast<uint32_t>(pass_index + 1);
    input.passes = static_cast<uint32_t>(record.passes.size());
    input.width = pass.width;
    input.height = pass.height;
    input.swapchain_width = swapchain_width;
    input.swapchain_height = swapchain_height;
    input.swapchain_target = pass.swapchain;
    // Passes are intercepted as they are recorded, so `pass_index + 1 == record.passes.size()`
    // is true for every pass. Only a swapchain attachment proves that a pass is final; treating
    // the newest recorded pass as final would veto a pre-UI composite (and its deferred
    // insertion) in every game.
    input.final_pass = pass.swapchain;
    input.had_hdr_scene = SceneBeforeLocked(record.passes, pass_index).had_hdr;
    input.command_buffer = command_buffer;
    input.owner_command_buffer = command_buffer;
    input.device = record.device;
    SceneImagesBeforeLocked(record, pass_index, &input);
    const Catalog::PipelineSnapshot* snapshot = record.graphics.snapshot.get();
    const bool dynamic_viewport = snapshot != nullptr && snapshot->dynamic_viewport;
    const bool dynamic_scissor = snapshot != nullptr && snapshot->dynamic_scissor;
    const auto set_viewport = [&input](const float viewport[4]) {
        input.viewport_known = true;
        input.viewport_x = viewport[0];
        input.viewport_y = viewport[1];
        input.viewport_width = viewport[2];
        input.viewport_height = viewport[3];
    };
    const auto set_scissor = [&input](const int32_t scissor[4]) {
        input.scissor_known = true;
        input.scissor_x = scissor[0];
        input.scissor_y = scissor[1];
        input.scissor_width = static_cast<uint32_t>(std::max<int32_t>(scissor[2], 0));
        input.scissor_height = static_cast<uint32_t>(std::max<int32_t>(scissor[3], 0));
    };
    if (dynamic_viewport || (snapshot == nullptr || !snapshot->viewport_known)) {
        if (record.viewport_known) {
            set_viewport(record.viewport);
        }
    } else {
        set_viewport(snapshot->viewport);
    }
    if (dynamic_scissor || (snapshot == nullptr || !snapshot->scissor_known)) {
        if (record.scissor_known) {
            set_scissor(record.scissor);
        }
    } else {
        set_scissor(snapshot->scissor);
    }
    input.colors.reserve(pass.color_views.size());
    for (size_t i = 0; i < pass.color_views.size(); ++i) {
        const uint32_t format = i < pass.colors.size() ? pass.colors[i] : 0;
        // color_layouts is filled parallel to color_views in BeginRenderPass/BeginRendering;
        // VK_IMAGE_LAYOUT_UNDEFINED means "not known", never a fabricated attachment layout.
        input.colors.push_back(
            ImageOfViewLocked(pass.color_views[i], format,
                              static_cast<VkImageLayout>(pass.color_layouts[i])));
    }
    if (pass.depth_view != VK_NULL_HANDLE) {
        input.depth = ImageOfViewLocked(pass.depth_view, pass.depth_format,
                                        static_cast<VkImageLayout>(pass.depth_layout));
        input.has_depth = true;
    }
    if (record.graphics.snapshot != nullptr) {
        const Catalog::PipelineSnapshot& snapshot = *record.graphics.snapshot;
        const FrameFacts facts =
            RecordingFactsLocked(record, false, nullptr, pass_index, &snapshot);
        PipelineFacts pipeline_facts = snapshot.facts;
        pipeline_facts.frame = &facts;
        input.roles = Catalog::ClassifyStages(snapshot.all_stages, pipeline_facts);
        input.fragment_reads_color =
            Catalog::StageReadsColor(snapshot.all_stages, Stage::Fragment);
    }
    CollectDescriptorImagesLocked(record, command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  &input.sampled, &input.storage);
    AppendPushedAndDbUniforms(record, command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              &input.uniforms);
    FramePipeline::Synthesized::CollectUniforms(record.device.device, record.graphics_sets,
                                                record.graphics_dynamic, &input.uniforms);
    return input;
}

FrameInterceptInput BuildDispatchInputLocked(CommandRecord& record,
                                             const DispatchRecord& dispatch,
                                             VkCommandBuffer command_buffer) {
    FrameInterceptInput input;
    input.valid = true;
    input.is_dispatch = true;
    input.is_ray_tracing =
        dispatch.ray_tracing || (dispatch.snapshot != nullptr && dispatch.snapshot->ray_tracing);
    input.frame = FrameNumber();
    input.passes = static_cast<uint32_t>(record.passes.size());
    input.after_pass = static_cast<uint32_t>(record.passes.size());
    input.swapchain_width = swapchain_width;
    input.swapchain_height = swapchain_height;
    input.had_hdr_scene = SceneBeforeLocked(record.passes, record.passes.size()).had_hdr;
    input.command_buffer = command_buffer;
    input.owner_command_buffer = command_buffer;
    input.dispatch_groups[0] = dispatch.groups[0];
    input.dispatch_groups[1] = dispatch.groups[1];
    input.dispatch_groups[2] = dispatch.groups[2];
    input.device = record.device;
    if (input.is_ray_tracing && !dispatch.indirect && dispatch.groups[0] != 0 &&
        dispatch.groups[1] != 0) {
        input.width = dispatch.groups[0];
        input.height = dispatch.groups[1];
    }
    if (dispatch.snapshot != nullptr) {
        const Catalog::PipelineSnapshot& snapshot = *dispatch.snapshot;
        const FrameFacts facts = RecordingFactsLocked(record, true, dispatch.groups, 0, &snapshot,
                                                      input.is_ray_tracing);
        input.width = facts.width;
        input.height = facts.height;
        PipelineFacts pipeline_facts = snapshot.facts;
        pipeline_facts.frame = &facts;
        input.roles = Catalog::ClassifyStages(snapshot.all_stages, pipeline_facts);
    }
    const VkPipelineBindPoint bind_point =
        dispatch.ray_tracing ? VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR
                             : VK_PIPELINE_BIND_POINT_COMPUTE;
    CollectDescriptorImagesLocked(record, command_buffer, bind_point, &input.sampled,
                                  &input.storage);
    if (!input.is_ray_tracing && (input.width == 0 || input.height == 0)) {
        // The shader metadata gave no local size (or this is an indirect dispatch): fall back to
        // the images the descriptor buffer resolved, output first, and keep the scale honest.
        input.width = 0;
        input.height = 0;
        ExtentFromImages(input.storage, &input.width, &input.height);
        if (input.width == 0 || input.height == 0) {
            input.width = 0;
            input.height = 0;
            ExtentFromImages(input.sampled, &input.width, &input.height);
        }
    }
    AppendPushedAndDbUniforms(record, command_buffer, bind_point, &input.uniforms);
    FramePipeline::Synthesized::CollectUniforms(
        record.device.device, dispatch.ray_tracing ? record.ray_sets : record.compute_sets,
        dispatch.ray_tracing ? record.ray_dynamic : record.compute_dynamic, &input.uniforms);
    return input;
}

namespace {

VkCommandBuffer AllocateDeferredLocked(CommandRecord* record) {
    if (!record->device.create_command_pool || !record->device.allocate_command_buffers) {
        return VK_NULL_HANDLE;
    }
    if (record->deferred_pool == VK_NULL_HANDLE) {
        const VkCommandPoolCreateInfo pool_ci{
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .pNext = nullptr,
            .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = record->device.queue_family,
        };
        if (record->device.create_command_pool(record->device.device, &pool_ci, nullptr,
                                               &record->deferred_pool) != VK_SUCCESS) {
            record->deferred_pool = VK_NULL_HANDLE;
            return VK_NULL_HANDLE;
        }
    }
    const VkCommandBufferAllocateInfo alloc_ci{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .pNext = nullptr,
        .commandPool = record->deferred_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (record->device.allocate_command_buffers(record->device.device, &alloc_ci, &cmd) !=
        VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    record->deferred_buffers.push_back(cmd);
    return cmd;
}

} // namespace

/// The first draw of a pass asks the frame pipeline; a replaced pass then suppresses all of its
/// draws. Returns true when the layer must not record the original draw.
bool RunFirstDrawIntercept(VkCommandBuffer command_buffer, uint32_t vertex_count,
                           uint32_t instance_count, uint64_t inc_draws, bool indexed,
                           bool indirect, uint64_t inc_count, uint64_t inc_indices,
                           bool check_fullscreen) {
    FrameInterceptInput input;
    bool first = false;
    bool already_suppressed = false;
    VkCommandBuffer deferred = VK_NULL_HANDLE;
    {
        std::unique_lock<std::mutex> cmd_guard;
        CommandRecord* record = LockCommandLocked(command_buffer, &cmd_guard);
        if (record == nullptr || !record->in_pass || record->passes.empty()) {
            return false;
        }
        PassRecord& pass = record->passes.back();
        if (pass.suppressed) {
            already_suppressed = true;
        } else if (pass.draws == 0) {
            first = true;
            std::shared_lock data_guard{mutex};
            input = BuildPassInputLocked(*record, record->passes.size() - 1, command_buffer);
            input.draw_vertices = vertex_count;
            input.draw_instances = instance_count;
        }
        if (!first) {
            PipelineUse& use =
                UseOf(pass, record->graphics.pipeline, record->graphics.snapshot);
            use.draws += inc_draws;
            pass.draws += inc_draws;
            if (indirect) {
                ++use.indirect;
                ++pass.indirect;
                if (indexed) {
                    use.indexed += inc_draws;
                    pass.indexed += inc_draws;
                }
            } else {
                use.vertices += inc_count;
                pass.vertices += inc_count;
                use.indices += inc_indices;
                pass.indices += inc_indices;
                use.instances += instance_count;
                pass.instances += instance_count;
                if (indexed) {
                    ++use.indexed;
                    ++pass.indexed;
                }
                if (check_fullscreen && !HasVertexBuffers(*record)) {
                    ++use.fullscreen;
                    ++pass.fullscreen;
                }
            }
            return already_suppressed;
        }
    }

    const bool try_deferred = FramePipeline::Synthesized::GraphicsCompositeCandidate(input) &&
                              input.device.cmd_execute_commands != nullptr;
    if (try_deferred) {
        std::unique_lock<std::mutex> cmd_guard;
        CommandRecord* record = LockCommandLocked(command_buffer, &cmd_guard);
        if (record != nullptr && !record->passes.empty()) {
            PassRecord& pass = record->passes.back();
            for (size_t i = 0; i < input.colors.size() && i < pass.color_after_layouts.size();
                 ++i) {
                input.colors[i].layout =
                    static_cast<VkImageLayout>(pass.color_after_layouts[i]);
            }
            if (input.has_depth) {
                input.depth.layout = static_cast<VkImageLayout>(pass.depth_after_layout);
            }
            bool layouts_known = true;
            for (const FrameImage& image : input.colors) {
                layouts_known = layouts_known && image.layout != VK_IMAGE_LAYOUT_UNDEFINED;
            }
            if (input.has_depth) {
                layouts_known = layouts_known && input.depth.layout != VK_IMAGE_LAYOUT_UNDEFINED;
            }
            if (input.has_scene_color) {
                layouts_known =
                    layouts_known && input.scene_color.layout != VK_IMAGE_LAYOUT_UNDEFINED;
            }
            if (input.has_scene_depth) {
                layouts_known =
                    layouts_known && input.scene_depth.layout != VK_IMAGE_LAYOUT_UNDEFINED;
            }
            if (layouts_known) {
                input.deferred = true;
                deferred = AllocateDeferredLocked(record);
                if (deferred != VK_NULL_HANDLE) {
                    pass.deferred_cb = deferred;
                }
            }
        }
    }
    bool replaced = false;
    bool begun = false;
    if (deferred != VK_NULL_HANDLE && input.device.begin_command_buffer != nullptr) {
        const VkCommandBufferInheritanceInfo inherit_ci{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
            .pNext = nullptr,
            .renderPass = VK_NULL_HANDLE,
            .subpass = 0,
            .framebuffer = VK_NULL_HANDLE,
            .occlusionQueryEnable = VK_FALSE,
            .queryFlags = 0,
            .pipelineStatistics = 0,
        };
        const VkCommandBufferBeginInfo begin_ci{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .pNext = nullptr,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            .pInheritanceInfo = &inherit_ci,
        };
        begun = input.device.begin_command_buffer(deferred, &begin_ci) == VK_SUCCESS;
    }
    if (begun) {
        replaced = FramePipeline::InterceptDeferred(input, deferred);
        if (input.device.end_command_buffer != nullptr &&
            input.device.end_command_buffer(deferred) != VK_SUCCESS) {
            replaced = false;
        }
    }
    if (!begun) {
        input.deferred = false;
        replaced = FramePipeline::Intercept(input);
        if (replaced) {
            DrsHeap::RestoreAppHeapState(command_buffer);
        }
    }

    std::unique_lock<std::mutex> cmd_guard;
    CommandRecord* record = LockCommandLocked(command_buffer, &cmd_guard);
    if (record != nullptr && record->in_pass && !record->passes.empty()) {
        PassRecord& pass = record->passes.back();
        if (replaced) {
            pass.suppressed = true;
        } else if (deferred != VK_NULL_HANDLE) {
            pass.deferred_cb = VK_NULL_HANDLE;
        }
        PipelineUse& use = UseOf(pass, record->graphics.pipeline, record->graphics.snapshot);
        use.draws += inc_draws;
        pass.draws += inc_draws;
        if (indirect) {
            ++use.indirect;
            ++pass.indirect;
            if (indexed) {
                use.indexed += inc_draws;
                pass.indexed += inc_draws;
            }
        } else {
            use.vertices += inc_count;
            pass.vertices += inc_count;
            use.indices += inc_indices;
            pass.indices += inc_indices;
            use.instances += instance_count;
            pass.instances += instance_count;
            if (indexed) {
                ++use.indexed;
                ++pass.indexed;
            }
            if (check_fullscreen && !HasVertexBuffers(*record)) {
                ++use.fullscreen;
                ++pass.fullscreen;
            }
        }
    }
    return replaced;
}

FrameFacts FactsFor(const PassRecord& pass, size_t index, size_t count, int final_index,                    uint32_t swap_width, uint32_t swap_height, const SceneState& scene,
                    const PipelineUse& use) {
    FrameFacts facts;
    facts.known = true;
    facts.is_dispatch = false;
    facts.frame = static_cast<uint32_t>(FrameNumber());
    facts.pass = static_cast<uint32_t>(index + 1);
    facts.passes = static_cast<uint32_t>(count);
    facts.swapchain_target = pass.swapchain;
    facts.final_pass = static_cast<int>(index) == final_index;
    facts.width = pass.width;
    facts.height = pass.height;
    facts.swapchain_width = swap_width;
    facts.swapchain_height = swap_height;
    facts.scale_known = swap_width != 0 && swap_height != 0;
    if (facts.scale_known) {
        facts.scale_x = static_cast<float>(pass.width) / static_cast<float>(swap_width);
        facts.scale_y = static_cast<float>(pass.height) / static_cast<float>(swap_height);
    }
    facts.scene_width = scene.width;
    facts.scene_height = scene.height;
    facts.had_hdr_scene = scene.had_hdr;
    facts.color_count = pass.color_attachments;
    facts.depth_count = pass.depth_attachments;
    facts.draws = static_cast<uint32_t>(pass.draws);
    facts.pipeline_draws = static_cast<uint32_t>(use.draws);
    facts.vertices = use.vertices;
    facts.indices = use.indices;
    facts.fullscreen_triangle = use.fullscreen != 0;
    facts.indexed = use.indexed != 0;
    facts.indirect = use.indirect != 0;
    return facts;
}

std::string PassJson(uint64_t frame, size_t index, size_t count, int final_index,
                     uint32_t swap_width, uint32_t swap_height, const PassRecord& pass) {
    std::string out;
    out.reserve(512);
    out.push_back('{');
    bool first = true;
    AppendStringField(out, first, "type", "frame_pass");
    AppendUint(out, first, "frame", frame);
    AppendUint(out, first, "pass", index + 1);
    AppendUint(out, first, "passes", count);
    AppendStringField(out, first, "kind", pass.dynamic ? "dynamic_rendering" : "render_pass");
    AppendUint(out, first, "color_count", pass.color_attachments);
    AppendFormats(out, first, "colors", pass.colors);
    if (pass.depth_format != 0) {
        AppendStringField(out, first, "depth", FormatName(pass.depth_format));
    }
    AppendUint(out, first, "depth_count", pass.depth_attachments);
    AppendOps(out, first, "load", pass.color_loads, true);
    AppendOps(out, first, "store", pass.color_stores, false);
    if (pass.depth_attachments != 0) {
        AppendStringField(out, first, "depth_load", LoadOpName(pass.depth_load));
        AppendStringField(out, first, "depth_store", StoreOpName(pass.depth_store));
    }
    AppendExtent(out, first, "extent", pass.width, pass.height);
    if (swap_width != 0 && swap_height != 0) {
        AppendExtent(out, first, "swapchain_extent", swap_width, swap_height);
        AppendScale(out, first, "scale", pass.width, pass.height, swap_width, swap_height);
    }
    AppendBool(out, first, "square", pass.width == pass.height && pass.width != 0);
    AppendBool(out, first, "power_of_two",
               pass.width == pass.height && IsPowerOfTwo(pass.width));
    AppendBool(out, first, "swapchain", pass.swapchain);
    AppendBool(out, first, "final", static_cast<int>(index) == final_index);
    AppendBool(out, first, "formats_known", pass.formats_known);
    AppendUint(out, first, "draws", pass.draws);
    AppendUint(out, first, "vertices", pass.vertices);
    AppendUint(out, first, "indices", pass.indices);
    AppendUint(out, first, "instances", pass.instances);
    AppendBool(out, first, "indexed", pass.indexed != 0);
    AppendBool(out, first, "indirect", pass.indirect != 0);
    AppendBool(out, first, "fullscreen_triangle", pass.fullscreen != 0);
    out.push_back('}');
    return out;
}

std::string PipelineJson(uint64_t frame, size_t index, size_t count, int final_index,
                         uint32_t swap_width, uint32_t swap_height, const SceneState& scene,
                         const PassRecord& pass, const PipelineUse& use,
                         const Catalog::PipelineSnapshot& snapshot, bool known) {
    std::string out;
    out.reserve(768);
    out.push_back('{');
    bool first = true;
    AppendStringField(out, first, "type", "frame_pipeline");
    AppendUint(out, first, "frame", frame);
    AppendUint(out, first, "pass", index + 1);
    AppendUint(out, first, "passes", count);
    AppendUint(out, first, "pipeline", known ? snapshot.id : 0);
    AppendStringField(out, first, "pipeline_type", "graphics");
    if (!known) {
        AppendBool(out, first, "unknown_pipeline", true);
    }
    AppendStages(out, first, "stages", snapshot.stages);
    AppendStages(out, first, "library_stages", snapshot.library_stages);
    AppendUint(out, first, "draws", use.draws);
    AppendUint(out, first, "vertices", use.vertices);
    AppendUint(out, first, "indices", use.indices);
    AppendUint(out, first, "instances", use.instances);
    AppendBool(out, first, "indexed", use.indexed != 0);
    AppendBool(out, first, "indirect", use.indirect != 0);
    AppendBool(out, first, "fullscreen_triangle", use.fullscreen != 0);
    AppendBool(out, first, "swapchain", pass.swapchain);
    AppendBool(out, first, "final", static_cast<int>(index) == final_index);
    AppendUint(out, first, "pass_draws", pass.draws);
    AppendExtent(out, first, "extent", pass.width, pass.height);
    if (swap_width != 0 && swap_height != 0) {
        AppendScale(out, first, "scale", pass.width, pass.height, swap_width, swap_height);
    }
    if (known) {
        PipelineFacts facts = snapshot.facts;
        const FrameFacts frame_facts =
            FactsFor(pass, index, count, final_index, swap_width, swap_height, scene, use);
        facts.frame = &frame_facts;
        const std::vector<RoleVerdict> roles =
            Catalog::ClassifyStages(snapshot.all_stages, facts);
        AppendRolesJson(out, first, roles);
    }
    out.push_back('}');
    return out;
}

std::string DispatchJson(uint64_t frame, size_t pass_count, uint32_t swap_width,
                         uint32_t swap_height, const SceneState& scene,
                         const DispatchRecord& dispatch, const Catalog::PipelineSnapshot& snapshot,
                         bool known) {
    std::string out;
    out.reserve(512);
    out.push_back('{');
    bool first = true;
    const uint32_t after_pass =
        std::min<uint32_t>(dispatch.after_pass, static_cast<uint32_t>(pass_count));
    uint32_t est_width = 0;
    uint32_t est_height = 0;
    DispatchExtent(dispatch, snapshot, known, &est_width, &est_height);
    AppendStringField(out, first, "type", "frame_dispatch");
    AppendUint(out, first, "frame", frame);
    AppendUint(out, first, "after_pass", after_pass);
    AppendUint(out, first, "passes", pass_count);
    AppendUint(out, first, "pipeline", known ? snapshot.id : 0);
    AppendStringField(out, first, "pipeline_type",
                      (dispatch.ray_tracing || snapshot.ray_tracing) ? "ray_tracing" : "compute");
    if (!known) {
        AppendBool(out, first, "unknown_pipeline", true);
    }
    AppendStages(out, first, "stages", snapshot.stages);
    AppendStages(out, first, "library_stages", snapshot.library_stages);
    if (dispatch.indirect) {
        AppendBool(out, first, "indirect", true);
    } else {
        AppendJsonKey(out, first, "groups");
        out.push_back('[');
        out += std::to_string(dispatch.groups[0]);
        out.push_back(',');
        out += std::to_string(dispatch.groups[1]);
        out.push_back(',');
        out += std::to_string(dispatch.groups[2]);
        out.push_back(']');
    }
    if (est_width != 0 && est_height != 0) {
        AppendExtent(out, first, "extent", est_width, est_height);
        if (swap_width != 0 && swap_height != 0) {
            AppendScale(out, first, "scale", est_width, est_height, swap_width, swap_height);
        }
    }
    if (known) {
        PipelineFacts facts = snapshot.facts;
        FrameFacts frame_facts;
        frame_facts.known = true;
        frame_facts.is_dispatch = true;
        frame_facts.frame = static_cast<uint32_t>(frame);
        frame_facts.passes = static_cast<uint32_t>(pass_count);
        frame_facts.after_pass = after_pass;
        frame_facts.dispatch_groups[0] = dispatch.groups[0];
        frame_facts.dispatch_groups[1] = dispatch.groups[1];
        frame_facts.dispatch_groups[2] = dispatch.groups[2];
        frame_facts.width = est_width;
        frame_facts.height = est_height;
        frame_facts.swapchain_width = swap_width;
        frame_facts.swapchain_height = swap_height;
        frame_facts.scale_known =
            est_width != 0 && est_height != 0 && swap_width != 0 && swap_height != 0;
        if (frame_facts.scale_known) {
            frame_facts.scale_x = static_cast<float>(est_width) / static_cast<float>(swap_width);
            frame_facts.scale_y = static_cast<float>(est_height) / static_cast<float>(swap_height);
        }
        frame_facts.scene_width = scene.width;
        frame_facts.scene_height = scene.height;
        frame_facts.had_hdr_scene = scene.had_hdr;
        frame_facts.indirect = dispatch.indirect;
        facts.frame = &frame_facts;
        const std::vector<RoleVerdict> roles =
            Catalog::ClassifyStages(snapshot.all_stages, facts);
        AppendRolesJson(out, first, roles);
    }
    out.push_back('}');
    return out;
}

void WriteFrameLocked(uint64_t frame) { // mutex held
    std::vector<PassRecord>& passes = pending_passes;
    const size_t count = passes.size();
    int final_index = -1;
    for (size_t i = 0; i < count; ++i) {
        if (passes[i].swapchain) {
            final_index = static_cast<int>(i);
        }
    }
    if (final_index < 0 && Settings().fallback_last && !passes.empty() &&
        swapchain_images.empty()) {
        final_index = static_cast<int>(passes.size() - 1);
        passes.back().swapchain = true;
    }
    uint32_t frame_width = swapchain_width;
    uint32_t frame_height = swapchain_height;
    if ((frame_width == 0 || frame_height == 0) && final_index >= 0) {
        frame_width = passes[static_cast<size_t>(final_index)].width;
        frame_height = passes[static_cast<size_t>(final_index)].height;
    }

    // Reconstruct the active scene resolution and HDR history chronologically so each pass and
    // compute dispatch sees the input resolution produced before it.
    std::vector<SceneState> pass_scene(count);
    std::vector<SceneState> dispatch_scene(pending_dispatches.size());
    SceneState current_scene;
    for (size_t i = 0; i <= count; ++i) {
        for (size_t d = 0; d < pending_dispatches.size(); ++d) {
            const DispatchRecord& dispatch = pending_dispatches[d];
            if (std::min<size_t>(dispatch.after_pass, count) != i) {
                continue;
            }
            dispatch_scene[d] = current_scene;
            const Catalog::PipelineSnapshot* snapshot = dispatch.snapshot.get();
            uint32_t est_w = 0;
            uint32_t est_h = 0;
            if (snapshot != nullptr) {
                DispatchExtent(dispatch, *snapshot, true, &est_w, &est_h);
            }
            if (est_w != 0 && est_h != 0 && frame_width != 0 && frame_height != 0 &&
                static_cast<uint64_t>(est_w) * 10 >= static_cast<uint64_t>(frame_width) * 9 &&
                static_cast<uint64_t>(est_h) * 10 >= static_cast<uint64_t>(frame_height) * 9 &&
                est_w > current_scene.width && est_h > current_scene.height) {
                current_scene.width = est_w;
                current_scene.height = est_h;
            }
        }
        if (i == count) {
            break;
        }
        pass_scene[i] = current_scene;
        const PassRecord& pass = passes[i];
        for (const uint32_t format : pass.colors) {
            if (IsHdrFormat(format)) {
                current_scene.had_hdr = true;
                break;
            }
        }
        if (pass.color_attachments >= 1 && !pass.swapchain && pass.width >= 64 &&
            pass.height >= 64) {
            const bool updates_scene =
                pass.depth_attachments >= 1 || pass.color_attachments >= 2 || pass.draws >= 4 ||
                current_scene.width == 0 ||
                (pass.width >= current_scene.width && pass.height >= current_scene.height);
            if (updates_scene) {
                current_scene.width = pass.width;
                current_scene.height = pass.height;
            }
        }
    }

    for (size_t i = 0; i < count; ++i) {
        const PassRecord& pass = passes[i];
        Catalog::AppendLine(
            PassJson(frame, i, count, final_index, frame_width, frame_height, pass));
        for (const PipelineUse& use : pass.uses) {
            // The snapshot was taken when the pipeline was bound; a pipeline destroyed before the
            // present still has its stages here. A missing snapshot is honest "unknown", not a
            // lookup by a possibly reused handle.
            Catalog::PipelineSnapshot fallback;
            const Catalog::PipelineSnapshot* snapshot = use.snapshot.get();
            Catalog::AppendLine(PipelineJson(frame, i, count, final_index, frame_width,
                                             frame_height, pass_scene[i], pass, use,
                                             snapshot != nullptr ? *snapshot : fallback,
                                             snapshot != nullptr));
        }
    }
    for (size_t d = 0; d < pending_dispatches.size(); ++d) {
        const DispatchRecord& dispatch = pending_dispatches[d];
        Catalog::PipelineSnapshot fallback;
        const Catalog::PipelineSnapshot* snapshot = dispatch.snapshot.get();
        Catalog::AppendLine(DispatchJson(frame, count, frame_width, frame_height,
                                         dispatch_scene[d], dispatch,
                                         snapshot != nullptr ? *snapshot : fallback,
                                         snapshot != nullptr));
    }
    pending_passes.clear();
    pending_dispatches.clear();
}

void ClearPendingLocked() { // mutex held
    pending_passes.clear();
    pending_dispatches.clear();
}

bool FinishFrameLocked() { // mutex held
    const uint64_t frame = FrameNumber();
    const Capture& capture = Settings();
    const bool keep_live_tracking =
        FramePipeline::Requested() || DrsViewport::Active() || SwapchainUpscale::Active();
    if (InWindow(capture, frame)) {
        // One summary survives the frame: the first pass of the next frame keeps the previous
        // scene scale/HDR hint, but the pass/dispatch vectors do not grow across frames.
        previous_scene = SceneBeforeLocked(pending_passes, pending_passes.size());
        if (Catalog::FileEnabled()) {
            WriteFrameLocked(frame);
        } else {
            ClearPendingLocked();
        }
    } else if (keep_live_tracking) {
        previous_scene = SceneBeforeLocked(pending_passes, pending_passes.size());
        ClearPendingLocked();
    }
    presents.fetch_add(1, std::memory_order_relaxed);
    if (!capture.endless && !keep_live_tracking &&
        presents.load(std::memory_order_relaxed) >=
            uint64_t{capture.start} + capture.count) {
        finished.store(true, std::memory_order_relaxed);
        Descriptors::PrintStats();
        return true;
    }
    return false;
}

void CopySubmittedCommandSnapshot(VkCommandBuffer command_buffer, std::vector<PassRecord>* out_passes,
                                  std::vector<DispatchRecord>* out_dispatches) {
    std::unique_lock<std::mutex> cmd_guard;
    CommandRecord* rec = LockCommandLocked(command_buffer, &cmd_guard);
    if (rec == nullptr) {
        return;
    }
    const uint32_t base_passes = static_cast<uint32_t>(out_passes->size());
    out_passes->insert(out_passes->end(), rec->passes.begin(), rec->passes.end());
    for (DispatchRecord dispatch : rec->dispatches) {
        dispatch.after_pass += base_passes;
        out_dispatches->push_back(std::move(dispatch));
    }
}

} // namespace

namespace detail {

bool EnabledSlow() {
    const Capture& capture = Settings();
    // Endless capture is plugin-driven; once the plugin failed there is nothing to capture.
    return capture.enabled && (!capture.endless || PluginDriven());
}

bool EnabledEndless() { return PluginDriven(); }

bool RecordingActive() {
    const Capture& capture = Settings();
    if (!capture.enabled) {
        return false;
    }
    const bool plugin = PluginDriven();
    if (capture.endless || plugin) {
        // The endless capture exists only for a plugin. A plugin that failed to load must not keep
        // the hooks and the contract builder running for every frame.
        return plugin;
    }
    const uint64_t done = presents.load(std::memory_order_relaxed);
    // Record command buffers one frame ahead too: a frontend may record the next frame before
    // its previous present. Stop once the last recorded present has happened.
    return done + 2 >= capture.start && done < uint64_t{capture.start} + capture.count;
}

bool RecordingSlow() { return RecordingActive(); }

} // namespace detail

bool CapturingContract(uint64_t frame) {
    const Capture& capture = Settings();
    if (!capture.enabled) {
        return true;
    }
    return InWindow(capture, frame);
}

bool Finished() {
    return finished.load(std::memory_order_relaxed);
}

FrameDeviceInfo DeviceInfoOf(const void* handle) {
    const DeviceData& data = Device(handle);
    FrameDeviceInfo info;
    info.instance = data.instance;
    info.physical = data.physical;
    info.device = data.device;
    info.queue = data.queue;
    info.queue_family = data.queue_family;
    info.get_instance_proc_addr = data.next_gipa;
    info.get_device_proc_addr = data.next_gdpa;
    info.create_command_pool = data.create_command_pool;
    info.destroy_command_pool = data.destroy_command_pool;
    info.allocate_command_buffers = data.allocate_command_buffers;
    info.begin_command_buffer = data.begin_command_buffer;
    info.end_command_buffer = data.end_command_buffer;
    info.cmd_execute_commands = data.cmd_execute_commands;
    return info;
}

namespace {

void DestroyDeferredLocked(CommandRecord* record) {
    if (record->deferred_pool != VK_NULL_HANDLE && record->device.destroy_command_pool != nullptr) {
        record->device.destroy_command_pool(record->device.device, record->deferred_pool, nullptr);
    }
    record->deferred_pool = VK_NULL_HANDLE;
    record->deferred_buffers.clear();
}

} // namespace

void BeginCommandBuffer(VkCommandBuffer command_buffer) {
    if (!Recording()) {
        return;
    }
    if (DrsPerf::FramesSkipUnused() && IsDrsLightweightFast() &&
        DrsHeap::HeapMode(Device(command_buffer).device)) {
        return;
    }
    const FrameDeviceInfo device = DeviceInfoOf(command_buffer);
    if (CommandRecord* rec = RecordingCommandRecordFast(command_buffer, /*create_if_missing=*/true)) {
        DestroyDeferredLocked(rec);
        rec->ResetKeepCapacity(device);
    }
    Descriptors::BeginCommandBuffer(command_buffer);
}

void ResetCommandBuffer(VkCommandBuffer command_buffer) {
    if (DrsPerf::FramesSkipUnused() && IsDrsLightweightFast() &&
        DrsHeap::HeapMode(Device(command_buffer).device)) {
        return;
    }
    if (CommandRecord* rec = RecordingCommandRecordFast(command_buffer, /*create_if_missing=*/false)) {
        DestroyDeferredLocked(rec);
        rec->ResetKeepCapacity(rec->device);
    }
    Descriptors::BeginCommandBuffer(command_buffer);
}

void ForgetCommandBuffer(VkCommandBuffer command_buffer) {
    {
        CommandShard& shard = ShardOf(command_buffer);
        std::scoped_lock guard{shard.mutex};
        const auto it = shard.commands.find(command_buffer);
        if (it != shard.commands.end()) {
            cmd_map_epoch.fetch_add(1, std::memory_order_acq_rel);
            DestroyDeferredLocked(it->second.get());
            shard.commands.erase(it);
        }
    }
    Descriptors::ForgetCommandBuffer(command_buffer);
}

void BeginRenderPass(VkCommandBuffer command_buffer, const VkRenderPassBeginInfo* info) {
    if (!Recording() || info == nullptr) {
        return;
    }
    if (DrsPerf::FramesSkipUnused() && IsDrsLightweightFast() &&
        DrsHeap::HeapMode(Device(command_buffer).device)) {
        return;
    }
    PassRecord pass;
    pass.dynamic = false;
    pass.render_pass = info->renderPass;
    pass.subpass = 0;
    pass.width = info->renderArea.extent.width;
    pass.height = info->renderArea.extent.height;
    pass.framebuffer = info->framebuffer;
    pass.color_attachments = 0;
    Catalog::RenderPassFacts facts;
    const bool known = Catalog::LookupRenderPass(info->renderPass, 0, &facts);
    if (known) {
        pass.colors = facts.color_formats;
        pass.color_loads = facts.color_load_ops;
        pass.color_stores = facts.color_store_ops;
        pass.color_attachments = static_cast<uint32_t>(facts.color_formats.size());
        pass.depth_format = facts.depth_format;
        pass.depth_load = facts.depth_load_op;
        pass.depth_store = facts.depth_store_op;
        pass.depth_attachments = facts.depth_format != 0 ? 1u : 0u;
        pass.formats_known = true;
    }
    CommandRecord* record = RecordingCommandRecordFast(command_buffer);
    if (record == nullptr) {
        return;
    }
    std::shared_lock guard{mutex};
    const auto framebuffer = framebuffer_views.find(info->framebuffer);
    if (framebuffer != framebuffer_views.end()) {
        const std::vector<VkImageView>& views = framebuffer->second;
        if (known && !facts.color_attachment_indices.empty()) {
            // The framebuffer holds every render-pass attachment (including resolve and input
            // attachments); only the subpass's colour references are this pass's colour targets.
            for (const uint32_t index : facts.color_attachment_indices) {
                if (index < views.size()) {
                    pass.color_views.push_back(views[index]);
                }
            }
        } else {
            pass.color_views = views;
        }
        if (known && facts.depth_attachment_index != VK_ATTACHMENT_UNUSED &&
            facts.depth_attachment_index < views.size()) {
            pass.depth_view = views[facts.depth_attachment_index];
            pass.depth_attachments = 1;
        }
    }
    if (pass.depth_view == VK_NULL_HANDLE) {
        // Without render-pass facts (catalog off, plugin-only capture) find the depth view by its
        // format instead of mistaking it for a colour target.
        for (auto it = pass.color_views.begin(); it != pass.color_views.end(); ++it) {
            const auto view = view_images.find(*it);
            if (view == view_images.end()) {
                continue;
            }
            if (IsDepthFormat(static_cast<uint32_t>(view->second.format))) {
                pass.depth_view = *it;
                pass.depth_attachments = 1;
                pass.color_views.erase(it);
                break;
            }
        }
    }
    // The layout of an attachment during its subpass is the reference layout, not
    // COLOR_ATTACHMENT_OPTIMAL: a subpass may read a colour attachment in GENERAL or
    // SHADER_READ_ONLY_OPTIMAL, and input/resolve attachments are not colour targets at all.
    // Without render-pass facts the layout is unknown and stays UNDEFINED instead of a guess.
    pass.color_layouts.assign(pass.color_views.size(), VK_IMAGE_LAYOUT_UNDEFINED);
    pass.color_after_layouts = pass.color_layouts;
    if (known && facts.color_layouts.size() == pass.color_views.size()) {
        pass.color_layouts.assign(facts.color_layouts.begin(), facts.color_layouts.end());
        pass.color_after_layouts = pass.color_layouts;
        if (facts.color_final_layouts.size() == facts.color_layouts.size()) {
            pass.color_after_layouts.assign(facts.color_final_layouts.begin(),
                                            facts.color_final_layouts.end());
        }
    }
    if (pass.depth_attachments != 0) {
        pass.depth_layout =
            known ? facts.depth_layout : static_cast<uint32_t>(VK_IMAGE_LAYOUT_UNDEFINED);
        pass.depth_after_layout =
            known && facts.depth_final_layout != 0 ? facts.depth_final_layout : pass.depth_layout;
    }
    pass.swapchain = PassHitsSwapchain(pass);
    // Inside the pass the attachments are already in the subpass layout.
    for (size_t i = 0; i < pass.color_views.size(); ++i) {
        const auto view = view_images.find(pass.color_views[i]);
        if (view != view_images.end()) {
            SetImageLayoutLocked(view->second.image,
                                 static_cast<VkImageLayout>(pass.color_layouts[i]));
        }
    }
    if (pass.depth_view != VK_NULL_HANDLE) {
        const auto view = view_images.find(pass.depth_view);
        if (view != view_images.end()) {
            SetImageLayoutLocked(view->second.image,
                                 static_cast<VkImageLayout>(pass.depth_layout));
        }
    }
    if (record->in_pass && !record->passes.empty()) {
        // A render pass cannot nest; close the stale record instead of growing forever.
        record->passes.pop_back();
    }
    record->passes.push_back(std::move(pass));
    record->in_pass = true;
}

void EndRenderPass(VkCommandBuffer command_buffer) {
    if (!Recording()) {
        return;
    }
    if (DrsPerf::FramesSkipUnused() && IsDrsLightweightFast() &&
        DrsHeap::HeapMode(Device(command_buffer).device)) {
        return;
    }
    CommandRecord* record = RecordingCommandRecordFast(command_buffer);
    if (record != nullptr) {
        record->in_pass = false;
        if (!record->passes.empty()) {
            PassRecord& pass = record->passes.back();
            if (pass.deferred_cb != VK_NULL_HANDLE) {
                if (record->device.cmd_execute_commands != nullptr) {
                    record->device.cmd_execute_commands(command_buffer, 1, &pass.deferred_cb);
                }
                pass.deferred_cb = VK_NULL_HANDLE;
            }
            std::shared_lock guard{mutex};
            for (size_t i = 0; i < pass.color_views.size() &&
                               i < pass.color_after_layouts.size();
                 ++i) {
                const auto view = view_images.find(pass.color_views[i]);
                if (view != view_images.end()) {
                    SetImageLayoutLocked(
                        view->second.image,
                        static_cast<VkImageLayout>(pass.color_after_layouts[i]));
                }
            }
            if (pass.depth_view != VK_NULL_HANDLE) {
                const auto view = view_images.find(pass.depth_view);
                if (view != view_images.end()) {
                    SetImageLayoutLocked(view->second.image,
                                         static_cast<VkImageLayout>(pass.depth_after_layout));
                }
            }
        }
    }
}

void BeginRendering(VkCommandBuffer command_buffer, const VkRenderingInfo* info) {
    if (!Recording() || info == nullptr) {
        return;
    }
    if (DrsPerf::FramesSkipUnused() && IsDrsLightweightFast() &&
        DrsHeap::HeapMode(Device(command_buffer).device)) {
        return;
    }
    if (IsDrsLightweightFast()) {
        CommandRecord* record = RecordingCommandRecordFast(command_buffer);
        if (record == nullptr) {
            return;
        }
        uint32_t c_n = 0;
        bool pass_hdr = false;
        for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
            const VkRenderingAttachmentInfo& att = info->pColorAttachments[i];
            if (att.imageView == VK_NULL_HANDLE) {
                continue;
            }
            const FrameImage img =
                LookupViewAndSwapchain(att.imageView, 0, att.imageLayout, nullptr);
            if (img.image != VK_NULL_HANDLE) {
                SetImageLayoutSharded(img.image, att.imageLayout);
                if (c_n < 8) {
                    record->lw_color_images[c_n] = img.image;
                    record->lw_color_after_layouts[c_n] = att.imageLayout;
                    ++c_n;
                }
            }
            if (IsHdrFormat(static_cast<uint32_t>(img.format))) {
                pass_hdr = true;
            }
        }
        record->lw_color_count = c_n;
        record->lw_depth_image = VK_NULL_HANDLE;
        const VkRenderingAttachmentInfo* depth = info->pDepthAttachment;
        if (depth == nullptr || depth->imageView == VK_NULL_HANDLE) {
            depth = info->pStencilAttachment;
        }
        if (depth != nullptr && depth->imageView != VK_NULL_HANDLE) {
            const FrameImage dimg =
                LookupViewAndSwapchain(depth->imageView, 0, depth->imageLayout, nullptr);
            if (dimg.image != VK_NULL_HANDLE) {
                SetImageLayoutSharded(dimg.image, depth->imageLayout);
                record->lw_depth_image = dimg.image;
                record->lw_depth_after_layout = depth->imageLayout;
            }
        }
        if (!record->in_pass) {
            ++record->lightweight_passes;
        }
        if (pass_hdr) {
            record->lightweight_had_hdr = true;
        }
        record->in_pass = true;
        return;
    }
    PassRecord pass;
    pass.dynamic = true;
    pass.width = info->renderArea.extent.width;
    pass.height = info->renderArea.extent.height;
    pass.color_views.reserve(info->colorAttachmentCount);
    pass.color_loads.reserve(info->colorAttachmentCount);
    pass.color_stores.reserve(info->colorAttachmentCount);
    pass.color_layouts.reserve(info->colorAttachmentCount);
    for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
        const VkRenderingAttachmentInfo& attachment = info->pColorAttachments[i];
        if (attachment.imageView == VK_NULL_HANDLE) {
            continue; // an unused slot is not a colour target
        }
        pass.color_views.push_back(attachment.imageView);
        pass.color_loads.push_back(attachment.loadOp);
        pass.color_stores.push_back(attachment.storeOp);
        pass.color_layouts.push_back(attachment.imageLayout);
    }
    pass.color_attachments = static_cast<uint32_t>(pass.color_views.size());
    // Dynamic rendering has no finalLayout: the attachment stays in imageLayout after the pass.
    pass.color_after_layouts = pass.color_layouts;
    const VkRenderingAttachmentInfo* depth = info->pDepthAttachment;
    if (depth == nullptr || depth->imageView == VK_NULL_HANDLE) {
        depth = info->pStencilAttachment;
    }
    if (depth != nullptr && depth->imageView != VK_NULL_HANDLE) {
        pass.depth_attachments = 1;
        pass.depth_view = depth->imageView;
        pass.depth_load = depth->loadOp;
        pass.depth_store = depth->storeOp;
        pass.depth_layout = depth->imageLayout;
        pass.depth_after_layout = depth->imageLayout;
    }
    CommandRecord* record = RecordingCommandRecordFast(command_buffer);
    if (record == nullptr) {
        return;
    }
    std::shared_lock guard{mutex};
    pass.swapchain = PassHitsSwapchain(pass);
    for (size_t i = 0; i < pass.color_views.size(); ++i) {
        const auto view = view_images.find(pass.color_views[i]);
        if (view != view_images.end()) {
            SetImageLayoutLocked(view->second.image,
                                 static_cast<VkImageLayout>(pass.color_layouts[i]));
        }
    }
    if (pass.depth_view != VK_NULL_HANDLE) {
        const auto view = view_images.find(pass.depth_view);
        if (view != view_images.end()) {
            SetImageLayoutLocked(view->second.image,
                                 static_cast<VkImageLayout>(pass.depth_layout));
        }
    }
    if (record->graphics.snapshot != nullptr) {
        FillDynamicFormats(pass, record->graphics.pipeline, *record->graphics.snapshot, false);
        pass.swapchain = pass.swapchain || PassHitsSwapchain(pass);
    }
    if (record->in_pass && !record->passes.empty()) {
        record->passes.pop_back();
    }
    record->passes.push_back(std::move(pass));
    record->in_pass = true;
}

void EndRendering(VkCommandBuffer command_buffer) {
    if (!Recording()) {
        return;
    }
    if (DrsPerf::FramesSkipUnused() && IsDrsLightweightFast() &&
        DrsHeap::HeapMode(Device(command_buffer).device)) {
        return;
    }
    CommandRecord* record = RecordingCommandRecordFast(command_buffer);
    if (record == nullptr) {
        return;
    }
    record->in_pass = false;
    if (IsDrsLightweightFast()) {
        for (uint32_t i = 0; i < record->lw_color_count; ++i) {
            SetImageLayoutSharded(record->lw_color_images[i], record->lw_color_after_layouts[i]);
        }
        if (record->lw_depth_image != VK_NULL_HANDLE) {
            SetImageLayoutSharded(record->lw_depth_image, record->lw_depth_after_layout);
        }
        record->lw_color_count = 0;
        record->lw_depth_image = VK_NULL_HANDLE;
        return;
    }
    if (record->passes.empty()) {
        return;
    }
    PassRecord& pass = record->passes.back();
    if (pass.deferred_cb != VK_NULL_HANDLE) {
        if (record->device.cmd_execute_commands != nullptr) {
            record->device.cmd_execute_commands(command_buffer, 1, &pass.deferred_cb);
        }
        pass.deferred_cb = VK_NULL_HANDLE;
    }
    std::shared_lock guard{mutex};
    for (size_t i = 0; i < pass.color_views.size() && i < pass.color_after_layouts.size(); ++i) {
        const auto view = view_images.find(pass.color_views[i]);
        if (view != view_images.end()) {
            SetImageLayoutLocked(view->second.image,
                                 static_cast<VkImageLayout>(pass.color_after_layouts[i]));
        }
    }
    if (pass.depth_view != VK_NULL_HANDLE) {
        const auto view = view_images.find(pass.depth_view);
        if (view != view_images.end()) {
            SetImageLayoutLocked(view->second.image,
                                 static_cast<VkImageLayout>(pass.depth_after_layout));
        }
    }
}

void SetViewport(VkCommandBuffer command_buffer, uint32_t first, uint32_t count,
                 const VkViewport* viewports) {
    if (IsDrsLightweightFast() || !Recording() || viewports == nullptr || count == 0 || first != 0) {
        return;
    }
    CommandRecord* record = RecordingCommandRecordFast(command_buffer);
    if (record == nullptr) {
        return;
    }
    record->viewport_known = true;
    record->viewport[0] = viewports[0].x;
    record->viewport[1] = viewports[0].y;
    record->viewport[2] = viewports[0].width;
    record->viewport[3] = viewports[0].height;
}

void SetScissor(VkCommandBuffer command_buffer, uint32_t first, uint32_t count,
                const VkRect2D* scissors) {
    if (IsDrsLightweightFast() || !Recording() || scissors == nullptr || count == 0 || first != 0) {
        return;
    }
    CommandRecord* record = RecordingCommandRecordFast(command_buffer);
    if (record == nullptr) {
        return;
    }
    record->scissor_known = true;
    record->scissor[0] = scissors[0].offset.x;
    record->scissor[1] = scissors[0].offset.y;
    record->scissor[2] = static_cast<int32_t>(scissors[0].extent.width);
    record->scissor[3] = static_cast<int32_t>(scissors[0].extent.height);
}

template <typename BarrierT>
void RecordBarrierLayouts(uint32_t count, const BarrierT* barriers) {
    if (DrsPerf::FramesSkipUnused() && IsDrsLightweightFast()) {
        return;
    }
    if (!Recording() || barriers == nullptr || count == 0) {
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        SetImageLayoutSharded(barriers[i].image, barriers[i].newLayout);
    }
}

void ImageBarriers(uint32_t count, const VkImageMemoryBarrier* barriers) {
    RecordBarrierLayouts(count, barriers);
}

void ImageBarriers2(uint32_t count, const VkImageMemoryBarrier2* barriers) {
    RecordBarrierLayouts(count, barriers);
}

void BindPipeline(VkCommandBuffer command_buffer, VkPipelineBindPoint bind_point,
                  VkPipeline pipeline) {
    if (IsDrsLightweightFast() || !Recording()) {
        return;
    }
    std::shared_ptr<const Catalog::PipelineSnapshot> held = Catalog::LookupPipelineShared(pipeline);
    CommandRecord* record = RecordingCommandRecordFast(command_buffer);
    if (record == nullptr) {
        return;
    }
    BoundPipeline* bound = nullptr;
    VkPipelineLayout* desc_layout = nullptr;
    if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        bound = &record->graphics;
        desc_layout = &record->graphics_layout;
    } else if (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
        bound = &record->compute;
        desc_layout = &record->compute_layout;
    } else if (bind_point == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
        bound = &record->ray;
        desc_layout = &record->ray_layout;
    }
    if (bound == nullptr) {
        return;
    }
    (void)desc_layout;
    bound->pipeline = pipeline;
    bound->snapshot = std::move(held);
    if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS && record->in_pass &&
        !record->passes.empty() && bound->snapshot != nullptr) {
        PassRecord& pass = record->passes.back();
        if (pass.dynamic && pass.formats_pipeline != pipeline) {
            std::shared_lock data_guard{mutex};
            FillDynamicFormats(pass, pipeline, *bound->snapshot, true);
            pass.swapchain = pass.swapchain || PassHitsSwapchain(pass);
        }
    }
}

void BindVertexBuffers(VkCommandBuffer command_buffer, uint32_t first, uint32_t count,
                       const VkBuffer* buffers) {
    if (IsDrsLightweightFast() || !Recording() || count == 0) {
        return;
    }
    CommandRecord* record = RecordingCommandRecordFast(command_buffer);
    if (record == nullptr) {
        return;
    }
    if (record->vertex_buffers.size() < first + count) {
        record->vertex_buffers.resize(first + count, VK_NULL_HANDLE);
    }
    for (uint32_t i = 0; i < count; ++i) {
        record->vertex_buffers[first + i] = buffers[i];
    }
}

bool Draw(VkCommandBuffer command_buffer, uint32_t vertex_count, uint32_t instance_count,
          bool indexed) {
    if (IsDrsLightweightFast() || !Recording() || Settings().drs_lightweight) {
        return false;
    }
    const uint64_t count = indexed ? 0 : vertex_count;
    const uint64_t indices = indexed ? vertex_count : 0;
    const bool check_fullscreen = vertex_count == 3 && instance_count == 1;
    return RunFirstDrawIntercept(command_buffer, vertex_count, instance_count, 1, indexed, false,
                                 count, indices, check_fullscreen);
}

bool DrawIndirect(VkCommandBuffer command_buffer, bool indexed, uint32_t draw_count) {
    if (IsDrsLightweightFast() || !Recording() || Settings().drs_lightweight || draw_count == 0) {
        return false;
    }
    return RunFirstDrawIntercept(command_buffer, 0, 1, draw_count, indexed, true, 0, 0, false);
}

bool DrawIndirectCount(VkCommandBuffer command_buffer, bool indexed) {
    // The real draw count lives on the GPU; record the call, not an invented number.
    if (IsDrsLightweightFast() || !Recording() || Settings().drs_lightweight) {
        return false;
    }
    return RunFirstDrawIntercept(command_buffer, 0, 1, 1, indexed, true, 0, 0, false);
}

bool Dispatch(VkCommandBuffer command_buffer, uint32_t group_x, uint32_t group_y,
              uint32_t group_z) {
    if (IsDrsLightweightFast() || !Recording() || Settings().drs_lightweight) {
        return false;
    }
    FrameInterceptInput input;
    {
        std::unique_lock<std::mutex> cmd_guard;
        CommandRecord* record = LockCommandLocked(command_buffer, &cmd_guard);
        if (record == nullptr || record->in_pass) {
            return false;
        }
        DispatchRecord dispatch;
        dispatch.pipeline = record->compute.pipeline;
        dispatch.snapshot = record->compute.snapshot;
        dispatch.after_pass = static_cast<uint32_t>(record->passes.size());
        dispatch.groups[0] = group_x;
        dispatch.groups[1] = group_y;
        dispatch.groups[2] = group_z;
        record->dispatches.push_back(std::move(dispatch));
        std::shared_lock data_guard{mutex};
        input = BuildDispatchInputLocked(*record, record->dispatches.back(), command_buffer);
    }
    if (FramePipeline::Intercept(input)) {
        DrsHeap::RestoreAppHeapState(command_buffer);
        return true;
    }
    return false;
}

bool DispatchIndirect(VkCommandBuffer command_buffer) {
    if (IsDrsLightweightFast() || !Recording() || Settings().drs_lightweight) {
        return false;
    }
    FrameInterceptInput input;
    {
        std::unique_lock<std::mutex> cmd_guard;
        CommandRecord* record = LockCommandLocked(command_buffer, &cmd_guard);
        if (record == nullptr || record->in_pass) {
            return false;
        }
        DispatchRecord dispatch;
        dispatch.pipeline = record->compute.pipeline;
        dispatch.snapshot = record->compute.snapshot;
        dispatch.after_pass = static_cast<uint32_t>(record->passes.size());
        dispatch.indirect = true;
        record->dispatches.push_back(std::move(dispatch));
        std::shared_lock data_guard{mutex};
        input = BuildDispatchInputLocked(*record, record->dispatches.back(), command_buffer);
    }
    if (FramePipeline::Intercept(input)) {
        DrsHeap::RestoreAppHeapState(command_buffer);
        return true;
    }
    return false;
}

bool TraceRays(VkCommandBuffer command_buffer, uint32_t width, uint32_t height, uint32_t depth) {
    if (IsDrsLightweightFast() || !Recording() || Settings().drs_lightweight) {
        return false;
    }
    FrameInterceptInput input;
    {
        std::unique_lock<std::mutex> cmd_guard;
        CommandRecord* record = LockCommandLocked(command_buffer, &cmd_guard);
        if (record == nullptr || record->in_pass) {
            return false;
        }
        DispatchRecord dispatch;
        dispatch.pipeline = record->ray.pipeline;
        dispatch.snapshot = record->ray.snapshot;
        dispatch.after_pass = static_cast<uint32_t>(record->passes.size());
        dispatch.groups[0] = width;
        dispatch.groups[1] = height;
        dispatch.groups[2] = depth;
        dispatch.ray_tracing = true;
        record->dispatches.push_back(std::move(dispatch));
        std::shared_lock data_guard{mutex};
        input = BuildDispatchInputLocked(*record, record->dispatches.back(), command_buffer);
    }
    if (FramePipeline::Intercept(input)) {
        DrsHeap::RestoreAppHeapState(command_buffer);
        return true;
    }
    return false;
}

bool TraceRaysIndirect(VkCommandBuffer command_buffer) {
    if (IsDrsLightweightFast() || !Recording() || Settings().drs_lightweight) {
        return false;
    }
    FrameInterceptInput input;
    {
        std::unique_lock<std::mutex> cmd_guard;
        CommandRecord* record = LockCommandLocked(command_buffer, &cmd_guard);
        if (record == nullptr || record->in_pass) {
            return false;
        }
        DispatchRecord dispatch;
        dispatch.pipeline = record->ray.pipeline;
        dispatch.snapshot = record->ray.snapshot;
        dispatch.after_pass = static_cast<uint32_t>(record->passes.size());
        dispatch.indirect = true;
        dispatch.ray_tracing = true;
        record->dispatches.push_back(std::move(dispatch));
        std::shared_lock data_guard{mutex};
        input = BuildDispatchInputLocked(*record, record->dispatches.back(), command_buffer);
    }
    if (FramePipeline::Intercept(input)) {
        DrsHeap::RestoreAppHeapState(command_buffer);
        return true;
    }
    return false;
}

void NoteSwapchain(VkSwapchainKHR swapchain, const VkSwapchainCreateInfoKHR* info) {
    if (info == nullptr) {
        return;
    }
    std::scoped_lock guard{mutex};
    swapchains.insert(swapchain);
    swapchain_width = info->imageExtent.width;
    swapchain_height = info->imageExtent.height;
    swapchain_format = info->imageFormat;
    RebuildFastSwapchainCacheLocked();
    // The images arrive from vkGetSwapchainImagesKHR. A previous swapchain may still be alive
    // (a game creates the new one before destroying the old), so its images stay tracked.
}

void ForgetSwapchain(VkSwapchainKHR swapchain) {
    std::scoped_lock guard{mutex};
    swapchains.erase(swapchain);
    const auto list = swapchain_image_lists.find(swapchain);
    if (list != swapchain_image_lists.end()) {
        for (const VkImage image : list->second) {
            bool other_chain = false;
            for (const auto& entry : swapchain_image_lists) {
                if (entry.first == swapchain) {
                    continue;
                }
                if (std::find(entry.second.begin(), entry.second.end(), image) !=
                    entry.second.end()) {
                    other_chain = true;
                    break;
                }
            }
            if (!other_chain) {
                swapchain_images.erase(image);
                image_info.erase(image);
            }
        }
        swapchain_image_lists.erase(list);
    }
    if (swapchains.empty()) {
        swapchain_images.clear();
        swapchain_image_lists.clear();
        swapchain_width = 0;
        swapchain_height = 0;
        swapchain_format = VK_FORMAT_UNDEFINED;
    }
    RebuildFastSwapchainCacheLocked();
}

void NoteSwapchainImages(VkSwapchainKHR swapchain, uint32_t count, const VkImage* images) {
    if (images == nullptr) {
        return;
    }
    std::scoped_lock guard{mutex};
    std::vector<VkImage>& list = swapchain_image_lists[swapchain];
    for (uint32_t i = 0; i < count; ++i) {
        swapchain_images.insert(images[i]);
        if (std::find(list.begin(), list.end(), images[i]) == list.end()) {
            list.push_back(images[i]);
        }
        // Swapchain images are not created with vkCreateImage, so their format/extent come from
        // VkSwapchainCreateInfoKHR (a plugin clearing an output slot needs the extent). Refresh
        // it on every call: a driver reuses a VkImage handle of a destroyed chain.
        ImageInfo& known = image_info[images[i]];
        known.format = swapchain_format;
        known.width = swapchain_width;
        known.height = swapchain_height;
    }
    RebuildFastSwapchainCacheLocked();
}

void NoteImage(VkImage image, const VkImageCreateInfo* info) {
    if (info == nullptr) {
        return;
    }
    std::scoped_lock guard{mutex};
    ImageInfo& known = image_info[image];
    known.format = info->format;
    known.width = info->extent.width;
    known.height = info->extent.height;
    g_view_cache_epoch.fetch_add(1, std::memory_order_release);
}

void ForgetImage(VkImage image) {
    std::scoped_lock guard{mutex};
    image_info.erase(image);
    g_view_cache_epoch.fetch_add(1, std::memory_order_release);
    // A driver may reuse the handle for a new image; a stale layout would make the next barrier
    // declare the wrong oldLayout.
    SetImageLayoutSharded(image, VK_IMAGE_LAYOUT_UNDEFINED);
}

void NoteImageView(VkImageView view, VkImage image, VkFormat format,
                   const VkImageSubresourceRange* subresource) {
    ViewInfo vi{};
    vi.image = image;
    vi.format = format;
    if (subresource != nullptr) {
        vi.subresource = *subresource;
    }
    std::scoped_lock guard{mutex};
    view_images[view] = vi;
    g_view_cache_epoch.fetch_add(1, std::memory_order_release);
}

void ForgetImageView(VkImageView view) {
    std::scoped_lock guard{mutex};
    view_images.erase(view);
    g_view_cache_epoch.fetch_add(1, std::memory_order_release);
}

namespace {

bool IsImageDescriptorType(VkDescriptorType type, bool* storage) {
    *storage = type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    return *storage || type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
           type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
           type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
}

} // namespace

void NoteDescriptorWrites(VkDevice device, uint32_t count, const VkWriteDescriptorSet* writes) {
    if (writes == nullptr || count == 0 || finished.load(std::memory_order_relaxed)) {
        return;
    }
    diag_desc_writes.fetch_add(count, std::memory_order_relaxed);
    FramePipeline::Synthesized::NoteDescriptorWrites(device, count, writes);
    bool any_image = false;
    for (uint32_t i = 0; i < count; ++i) {
        bool st = false;
        if (writes[i].pImageInfo != nullptr && writes[i].descriptorCount > 0 &&
            writes[i].dstSet != VK_NULL_HANDLE &&
            IsImageDescriptorType(writes[i].descriptorType, &st)) {
            any_image = true;
            break;
        }
    }
    if (!any_image) {
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const VkWriteDescriptorSet& write = writes[i];
        bool storage = false;
        if (write.pImageInfo == nullptr || write.descriptorCount == 0 ||
            write.dstSet == VK_NULL_HANDLE ||
            !IsImageDescriptorType(write.descriptorType, &storage)) {
            continue;
        }
        diag_desc_image_writes.fetch_add(write.descriptorCount, std::memory_order_relaxed);
        DescSetShard& sh = desc_set_shards[DescSetShardIdx(write.dstSet)];
        std::scoped_lock lk{sh.mutex};
        DescriptorBindingMap& bindings = sh.sets[write.dstSet];
        for (uint32_t element = 0; element < write.descriptorCount; ++element) {
            const VkDescriptorImageInfo& image = write.pImageInfo[element];
            if (image.imageView == VK_NULL_HANDLE) {
                RemoveDescriptorBindingRange(&bindings, write.dstBinding,
                                             write.dstArrayElement + element, 1);
                continue;
            }
            UpsertDescriptorBinding(&bindings,
                                    DescriptorBinding{write.dstBinding,
                                                      write.dstArrayElement + element,
                                                      image.imageView, image.imageLayout, storage});
        }
    }
}

void RemoveDescriptorRange(VkDescriptorSet set, uint32_t binding, uint32_t first,
                           uint32_t count) {
    if (set == VK_NULL_HANDLE || count == 0 || finished.load(std::memory_order_relaxed)) {
        return;
    }
    FramePipeline::Synthesized::RemoveUniformRange(set, binding, first, count);
    DescSetShard& sh = desc_set_shards[DescSetShardIdx(set)];
    std::scoped_lock lk{sh.mutex};
    const auto it = sh.sets.find(set);
    if (it != sh.sets.end()) {
        RemoveDescriptorBindingRange(&it->second, binding, first, count);
    }
}

void NoteDescriptorImages(VkDevice device, VkDescriptorSet set, uint32_t binding, uint32_t first,
                          uint32_t count, VkDescriptorType type, const void* image_info,
                          size_t stride) {
    if (set == VK_NULL_HANDLE || count == 0 || finished.load(std::memory_order_relaxed)) {
        return;
    }
    // A uniform-buffer template entry carries VkDescriptorBufferInfo, not VkDescriptorImageInfo;
    // the camera tracker consumes those before the image path ignores the type.
    FramePipeline::Synthesized::NoteUniformTemplate(device, set, binding, first, count, type,
                                                    image_info, stride);
    bool storage = false;
    const bool image = IsImageDescriptorType(type, &storage);
    // The template's pData is only valid during the call; copy what the contract needs now. A zero
    // stride repeats the same element for every array index (vkUpdateDescriptorSetWithTemplate
    // addresses pData + offset + element * stride).
    DescSetShard& sh = desc_set_shards[DescSetShardIdx(set)];
    std::scoped_lock lk{sh.mutex};
    if (!image || image_info == nullptr) {
        if (auto sit = sh.sets.find(set); sit != sh.sets.end()) {
            RemoveDescriptorBindingRange(&sit->second, binding, first, count);
        }
        return;
    }
    DescriptorBindingMap& bindings = sh.sets[set];
    RemoveDescriptorBindingRange(&bindings, binding, first, count);
    diag_desc_template_updates.fetch_add(count, std::memory_order_relaxed);
    const unsigned char* base = static_cast<const unsigned char*>(image_info);
    for (uint32_t element = 0; element < count; ++element) {
        const auto* info = reinterpret_cast<const VkDescriptorImageInfo*>(base + element * stride);
        if (info->imageView == VK_NULL_HANDLE) {
            continue;
        }
        UpsertDescriptorBinding(&bindings,
                                DescriptorBinding{binding, first + element, info->imageView,
                                                  info->imageLayout, storage});
    }
}

void NoteDescriptorTemplateUpdate(VkDevice device, VkDescriptorSet set,
                                  const Descriptors::UpdateTemplateEntry* entries,
                                  size_t entry_count, const void* data) {
    if (set == VK_NULL_HANDLE || entries == nullptr || entry_count == 0 ||
        finished.load(std::memory_order_relaxed)) {
        return;
    }
    FramePipeline::Synthesized::NoteUniformTemplateBatch(device, set, entries, entry_count, data);
    const auto* base = static_cast<const unsigned char*>(data);
    DescSetShard& sh = desc_set_shards[DescSetShardIdx(set)];
    std::scoped_lock lk{sh.mutex};
    auto set_it = sh.sets.find(set);
    for (size_t i = 0; i < entry_count; ++i) {
        const Descriptors::UpdateTemplateEntry& entry = entries[i];
        if (entry.count == 0) {
            continue;
        }
        bool storage = false;
        const bool is_img = IsImageDescriptorType(entry.type, &storage);
        if (!is_img) {
            if (set_it != sh.sets.end()) {
                RemoveDescriptorBindingRange(&set_it->second, entry.binding,
                                             entry.dst_array_element, entry.count);
            }
            continue;
        }
        if (set_it == sh.sets.end()) {
            if (base == nullptr) {
                continue;
            }
            set_it = sh.sets.emplace(set, DescriptorBindingMap{}).first;
        } else {
            RemoveDescriptorBindingRange(&set_it->second, entry.binding, entry.dst_array_element,
                                         entry.count);
        }
        if (base == nullptr) {
            continue;
        }
        diag_desc_template_updates.fetch_add(entry.count, std::memory_order_relaxed);
        const unsigned char* range = base + entry.offset;
        for (uint32_t element = 0; element < entry.count; ++element) {
            const auto* info =
                reinterpret_cast<const VkDescriptorImageInfo*>(range + element * entry.stride);
            if (info->imageView == VK_NULL_HANDLE) {
                continue;
            }
            UpsertDescriptorBinding(&set_it->second,
                                    DescriptorBinding{entry.binding,
                                                      entry.dst_array_element + element,
                                                      info->imageView, info->imageLayout, storage});
        }
    }
}

void CopyDescriptorSets(VkDevice device, uint32_t count, const VkCopyDescriptorSet* copies) {
    if (copies == nullptr || count == 0 || finished.load(std::memory_order_relaxed)) {
        return;
    }
    FramePipeline::Synthesized::CopyUniformSets(device, count, copies);
    for (uint32_t i = 0; i < count; ++i) {
        const VkCopyDescriptorSet& copy = copies[i];
        if (copy.srcSet == VK_NULL_HANDLE || copy.dstSet == VK_NULL_HANDLE ||
            copy.descriptorCount == 0) {
            continue;
        }
        const size_t src_idx = DescSetShardIdx(copy.srcSet);
        const size_t dst_idx = DescSetShardIdx(copy.dstSet);
        if (src_idx == dst_idx) {
            DescSetShard& sh = desc_set_shards[dst_idx];
            std::scoped_lock lk{sh.mutex};
            DescriptorBindingMap& target = sh.sets[copy.dstSet];
            const DescriptorBindingMap* source = nullptr;
            if (copy.srcSet == copy.dstSet) {
                source = &target;
            } else {
                const auto sit = sh.sets.find(copy.srcSet);
                if (sit != sh.sets.end()) source = &sit->second;
            }
            CopyDescriptorBindingRange(source, copy.srcBinding, copy.srcArrayElement,
                                       copy.descriptorCount, &target, copy.dstBinding,
                                       copy.dstArrayElement);
        } else {
            DescSetShard& sh_lo = desc_set_shards[std::min(src_idx, dst_idx)];
            DescSetShard& sh_hi = desc_set_shards[std::max(src_idx, dst_idx)];
            std::scoped_lock lk{sh_lo.mutex, sh_hi.mutex};
            DescSetShard& sh_src = desc_set_shards[src_idx];
            DescSetShard& sh_dst = desc_set_shards[dst_idx];
            const auto sit = sh_src.sets.find(copy.srcSet);
            const DescriptorBindingMap* source = sit != sh_src.sets.end() ? &sit->second : nullptr;
            DescriptorBindingMap& target = sh_dst.sets[copy.dstSet];
            CopyDescriptorBindingRange(source, copy.srcBinding, copy.srcArrayElement,
                                       copy.descriptorCount, &target, copy.dstBinding,
                                       copy.dstArrayElement);
        }
    }
}

void ForgetDescriptorSet(VkDescriptorSet set) {
    FramePipeline::Synthesized::ForgetDescriptorSet(set);
    EraseDescriptorSetSharded(set);
}

void NoteDescriptorSets(VkDescriptorPool pool, uint32_t count, const VkDescriptorSet* sets) {
    if (sets == nullptr || count == 0) {
        return;
    }
    {
        std::scoped_lock guard{mutex};
        std::unordered_set<VkDescriptorSet>& children = descriptor_pool_sets[pool];
        for (uint32_t i = 0; i < count; ++i) {
            children.insert(sets[i]);
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        EraseDescriptorSetSharded(sets[i]);
        FramePipeline::Synthesized::ForgetDescriptorSet(sets[i]);
    }
}

void ResetDescriptorPool(VkDescriptorPool pool) {
    std::vector<VkDescriptorSet> to_clear;
    {
        std::scoped_lock guard{mutex};
        const auto it = descriptor_pool_sets.find(pool);
        if (it == descriptor_pool_sets.end()) {
            return;
        }
        to_clear.assign(it->second.begin(), it->second.end());
        it->second.clear();
    }
    for (const VkDescriptorSet set : to_clear) {
        EraseDescriptorSetSharded(set);
        FramePipeline::Synthesized::ForgetDescriptorSet(set);
    }
}

void ReleaseDescriptorSets(VkDescriptorPool pool, uint32_t count, const VkDescriptorSet* sets) {
    if (sets == nullptr || count == 0) {
        return;
    }
    {
        std::scoped_lock guard{mutex};
        const auto it = descriptor_pool_sets.find(pool);
        if (it != descriptor_pool_sets.end()) {
            for (uint32_t i = 0; i < count; ++i) {
                it->second.erase(sets[i]);
            }
            if (it->second.empty()) {
                descriptor_pool_sets.erase(it);
            }
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        EraseDescriptorSetSharded(sets[i]);
        FramePipeline::Synthesized::ForgetDescriptorSet(sets[i]);
    }
}

void ForgetDescriptorPool(VkDescriptorPool pool) {
    std::vector<VkDescriptorSet> to_clear;
    {
        std::scoped_lock guard{mutex};
        const auto it = descriptor_pool_sets.find(pool);
        if (it == descriptor_pool_sets.end()) {
            return;
        }
        to_clear.assign(it->second.begin(), it->second.end());
        descriptor_pool_sets.erase(it);
    }
    for (const VkDescriptorSet set : to_clear) {
        EraseDescriptorSetSharded(set);
        FramePipeline::Synthesized::ForgetDescriptorSet(set);
    }
}

void NoteCommandBuffers(VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers) {
    if (buffers == nullptr || count == 0) {
        return;
    }
    if (DrsPerf::FramesSkipUnused() && IsDrsLightweightFast() &&
        DrsHeap::HeapMode(Device(buffers[0]).device)) {
        return;
    }
    std::scoped_lock pool_guard{pool_mutex};
    has_tracked_cmd_pools.store(true, std::memory_order_relaxed);
    std::unordered_set<VkCommandBuffer>& children = command_pool_buffers[pool];
    for (uint32_t i = 0; i < count; ++i) {
        children.insert(buffers[i]);
        CommandShard& shard = ShardOf(buffers[i]);
        std::scoped_lock shard_guard{shard.mutex};
        if (shard.commands.erase(buffers[i]) != 0) {
            cmd_map_epoch.fetch_add(1, std::memory_order_acq_rel);
        }
    }
}

void ResetCommandPool(VkCommandPool pool) {
    if (DrsPerf::FramesSkipUnused() && !has_tracked_cmd_pools.load(std::memory_order_relaxed)) {
        return;
    }
    std::scoped_lock pool_guard{pool_mutex};
    const auto it = command_pool_buffers.find(pool);
    if (it == command_pool_buffers.end()) {
        return;
    }
    for (const VkCommandBuffer command_buffer : it->second) {
        {
            CommandShard& shard = ShardOf(command_buffer);
            std::scoped_lock shard_guard{shard.mutex};
            const auto command = shard.commands.find(command_buffer);
            if (command != shard.commands.end() && command->second != nullptr) {
                DestroyDeferredLocked(command->second.get());
                command->second->ResetKeepCapacity(command->second->device);
            }
        }
        Descriptors::BeginCommandBuffer(command_buffer);
    }
}

void ReleaseCommandBuffers(VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers) {
    if (buffers == nullptr || count == 0) {
        return;
    }
    std::scoped_lock pool_guard{pool_mutex};
    const auto it = command_pool_buffers.find(pool);
    for (uint32_t i = 0; i < count; ++i) {
        {
            CommandShard& shard = ShardOf(buffers[i]);
            std::scoped_lock shard_guard{shard.mutex};
            if (shard.commands.erase(buffers[i]) != 0) {
                cmd_map_epoch.fetch_add(1, std::memory_order_acq_rel);
            }
        }
        Descriptors::ForgetCommandBuffer(buffers[i]);
        if (it != command_pool_buffers.end()) {
            it->second.erase(buffers[i]);
        }
    }
    if (it != command_pool_buffers.end() && it->second.empty()) {
        command_pool_buffers.erase(it);
    }
}

void ForgetCommandPool(VkCommandPool pool) {
    std::scoped_lock pool_guard{pool_mutex};
    const auto it = command_pool_buffers.find(pool);
    if (it == command_pool_buffers.end()) {
        return;
    }
    for (const VkCommandBuffer command_buffer : it->second) {
        {
            CommandShard& shard = ShardOf(command_buffer);
            std::scoped_lock shard_guard{shard.mutex};
            if (shard.commands.erase(command_buffer) != 0) {
                cmd_map_epoch.fetch_add(1, std::memory_order_acq_rel);
            }
        }
        Descriptors::ForgetCommandBuffer(command_buffer);
    }
    command_pool_buffers.erase(it);
}

void BindDescriptorSets(VkCommandBuffer command_buffer, VkPipelineBindPoint bind_point,
                        VkPipelineLayout layout, uint32_t first_set, uint32_t count,
                        const VkDescriptorSet* sets, uint32_t dynamic_offset_count,
                        const uint32_t* dynamic_offsets) {
    if (sets == nullptr || count == 0 || !Recording()) {
        return;
    }
    diag_desc_binds.fetch_add(1, std::memory_order_relaxed);
    CommandRecord* record = RecordingCommandRecordFast(command_buffer);
    if (record == nullptr) {
        diag_desc_cmd_misses.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    std::vector<VkDescriptorSet>* bound = nullptr;
    std::vector<std::vector<uint32_t>>* bound_dynamic = nullptr;
    VkPipelineLayout* bound_layout = nullptr;
    if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        bound = &record->graphics_sets;
        bound_dynamic = &record->graphics_dynamic;
        bound_layout = &record->graphics_layout;
    } else if (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
        bound = &record->compute_sets;
        bound_dynamic = &record->compute_dynamic;
        bound_layout = &record->compute_layout;
    } else if (bind_point == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
        bound = &record->ray_sets;
        bound_dynamic = &record->ray_dynamic;
        bound_layout = &record->ray_layout;
    }
    if (bound == nullptr) {
        return;
    }
    if (layout != VK_NULL_HANDLE) {
        *bound_layout = layout;
    }
    if (bound->size() < first_set + count || bound_dynamic->size() < first_set + count) {
        bound->resize(first_set + count, VK_NULL_HANDLE);
        bound_dynamic->resize(first_set + count);
    }
    for (uint32_t i = 0; i < count; ++i) {
        (*bound)[first_set + i] = sets[i];
        if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
            if (!record->push_graphics.empty()) {
                record->push_graphics.erase(first_set + i);
            }
            if (!record->push_graphics_uniforms.empty()) {
                record->push_graphics_uniforms.erase(first_set + i);
            }
        } else if (bind_point == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
            if (!record->push_ray.empty()) {
                record->push_ray.erase(first_set + i);
            }
            if (!record->push_ray_uniforms.empty()) {
                record->push_ray_uniforms.erase(first_set + i);
            }
        } else {
            if (!record->push_compute.empty()) {
                record->push_compute.erase(first_set + i);
            }
            if (!record->push_compute_uniforms.empty()) {
                record->push_compute_uniforms.erase(first_set + i);
            }
        }
    }
    if (dynamic_offset_count == 0) {
        for (uint32_t i = 0; i < count; ++i) {
            std::vector<uint32_t>& offsets = (*bound_dynamic)[first_set + i];
            if (!offsets.empty()) {
                offsets.clear();
            }
        }
        return;
    }
    // Dynamic offsets present: query DynamicDescriptorCount at most once per set on stack for <=16 sets.
    uint32_t stack_begins[16];
    uint32_t stack_dyn[16];
    std::vector<uint32_t> heap_begins;
    std::vector<uint32_t> heap_dyn;
    uint32_t* begins = stack_begins;
    uint32_t* dyn_counts = stack_dyn;
    if (count > 16) {
        heap_begins.resize(count, 0);
        heap_dyn.resize(count, 0);
        begins = heap_begins.data();
        dyn_counts = heap_dyn.data();
    }
    uint32_t cursor = 0;
    bool belongs = dynamic_offsets != nullptr;
    for (uint32_t i = 0; i < count && belongs; ++i) {
        begins[i] = cursor;
        const uint32_t dynamic = FramePipeline::Synthesized::DynamicDescriptorCount(sets[i]);
        dyn_counts[i] = dynamic;
        if (dynamic > dynamic_offset_count - cursor) {
            belongs = false;
        } else {
            cursor += dynamic;
        }
    }
    belongs = belongs && cursor == dynamic_offset_count;
    for (uint32_t i = 0; i < count; ++i) {
        std::vector<uint32_t>& offsets = (*bound_dynamic)[first_set + i];
        offsets.clear();
        if (belongs && dyn_counts[i] > 0) {
            offsets.assign(dynamic_offsets + begins[i],
                           dynamic_offsets + begins[i] + dyn_counts[i]);
        }
    }
}

namespace {

/// Whether a descriptor type carries an image and whether it is a storage image. Non-image types
/// still need their binding range removed from the pushed record.
bool ImageBindingType(VkDescriptorType type, bool* storage) {
    return IsImageDescriptorType(type, storage);
}

/// The pushed binding list for `set`, after applying the shared descriptor-set-slot bookkeeping.
/// A push at set N replaces what was bound/pushed there: the two mechanisms share the slot.
std::vector<DescriptorBinding>* PushSetLocked(CommandRecord* record,
                                              VkPipelineBindPoint bind_point,
                                              VkPipelineLayout layout, uint32_t set,
                                              std::vector<FrameUniform>** out_uniforms) {
    std::map<uint32_t, std::vector<DescriptorBinding>>* pushed = nullptr;
    std::map<uint32_t, std::vector<FrameUniform>>* pushed_uniforms = nullptr;
    std::vector<VkDescriptorSet>* bound = nullptr;
    std::vector<std::vector<uint32_t>>* bound_dynamic = nullptr;
    VkPipelineLayout* bound_layout = nullptr;
    if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        pushed = &record->push_graphics;
        pushed_uniforms = &record->push_graphics_uniforms;
        bound = &record->graphics_sets;
        bound_dynamic = &record->graphics_dynamic;
        bound_layout = &record->graphics_layout;
    } else if (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
        pushed = &record->push_compute;
        pushed_uniforms = &record->push_compute_uniforms;
        bound = &record->compute_sets;
        bound_dynamic = &record->compute_dynamic;
        bound_layout = &record->compute_layout;
    } else if (bind_point == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
        pushed = &record->push_ray;
        pushed_uniforms = &record->push_ray_uniforms;
        bound = &record->ray_sets;
        bound_dynamic = &record->ray_dynamic;
        bound_layout = &record->ray_layout;
    }
    if (pushed == nullptr) {
        return nullptr;
    }
    if (layout != VK_NULL_HANDLE) {
        *bound_layout = layout;
    }
    if (set < bound->size()) {
        (*bound)[set] = VK_NULL_HANDLE;
    }
    if (set < bound_dynamic->size()) {
        // Push descriptors use static offsets and replace the vkCmdBindDescriptorSets state of
        // this set slot: stale dynamic offsets must not shift a later camera UBO read.
        (*bound_dynamic)[set].clear();
    }
    if (out_uniforms != nullptr) {
        *out_uniforms = pushed_uniforms != nullptr ? &(*pushed_uniforms)[set] : nullptr;
    }
    return &(*pushed)[set];
}

void RemovePushedUniformBinding(std::vector<FrameUniform>* uniforms, uint32_t binding) {
    if (uniforms == nullptr) {
        return;
    }
    uniforms->erase(std::remove_if(uniforms->begin(), uniforms->end(),
                                   [binding](const FrameUniform& u) {
                                       return u.binding == binding;
                                   }),
                    uniforms->end());
}

void RecordPushedUniforms(std::vector<FrameUniform>* uniforms, uint32_t set, uint32_t binding,
                          uint32_t count, VkDescriptorType type, const void* buffer_info,
                          size_t stride) {
    if (uniforms == nullptr || buffer_info == nullptr) {
        return;
    }
    if (type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
        type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
        return;
    }
    const bool dynamic = type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    const unsigned char* base = static_cast<const unsigned char*>(buffer_info);
    for (uint32_t element = 0; element < count; ++element) {
        const auto* info =
            reinterpret_cast<const VkDescriptorBufferInfo*>(base + element * stride);
        if (info->buffer == VK_NULL_HANDLE) {
            continue;
        }
        uniforms->push_back(
            FrameUniform{set, binding, info->buffer, info->offset, info->range, dynamic});
    }
}

} // namespace

void PushDescriptorSet(VkCommandBuffer command_buffer, VkPipelineBindPoint bind_point,
                       VkPipelineLayout layout, uint32_t set, uint32_t count,
                       const VkWriteDescriptorSet* writes) {
    if (writes == nullptr || !Recording()) {
        return;
    }
    diag_desc_pushes.fetch_add(1, std::memory_order_relaxed);
    CommandRecord* record = RecordingCommandRecordFast(command_buffer);
    if (record == nullptr) {
        diag_desc_cmd_misses.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    std::vector<FrameUniform>* pushed_uniforms = nullptr;
    std::vector<DescriptorBinding>* bindings =
        PushSetLocked(record, bind_point, layout, set, &pushed_uniforms);
    if (bindings == nullptr) {
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const VkWriteDescriptorSet& write = writes[i];
        if (write.descriptorCount == 0) {
            continue;
        }
        // A push writes only the listed binding ranges: replace those and keep the other
        // bindings pushed earlier for the same set instead of dropping the whole set.
        RemoveDescriptorBindingRange(bindings, write.dstBinding, write.dstArrayElement,
                                     write.descriptorCount);
        RemovePushedUniformBinding(pushed_uniforms, write.dstBinding);
        RecordPushedUniforms(pushed_uniforms, set, write.dstBinding, write.descriptorCount,
                             write.descriptorType, write.pBufferInfo,
                             sizeof(VkDescriptorBufferInfo));
        bool storage = false;
        if (write.pImageInfo == nullptr || !ImageBindingType(write.descriptorType, &storage)) {
            continue;
        }
        for (uint32_t element = 0; element < write.descriptorCount; ++element) {
            const VkDescriptorImageInfo& image = write.pImageInfo[element];
            if (image.imageView == VK_NULL_HANDLE) {
                continue;
            }
            UpsertDescriptorBinding(bindings,
                                    DescriptorBinding{write.dstBinding,
                                                      write.dstArrayElement + element,
                                                      image.imageView, image.imageLayout, storage});
        }
    }
}

bool PushDescriptorSetWithTemplate(VkCommandBuffer command_buffer,
                                   VkPipelineBindPoint bind_point, VkPipelineLayout layout,
                                   uint32_t set, VkDescriptorUpdateTemplate descriptor_template,
                                   const void* data) {
    if (!Recording()) {
        return true;
    }
    diag_desc_push_templates.fetch_add(1, std::memory_order_relaxed);
    CommandRecord* record = RecordingCommandRecordFast(command_buffer);
    if (record == nullptr) {
        diag_desc_cmd_misses.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    std::vector<FrameUniform>* pushed_uniforms = nullptr;
    std::vector<DescriptorBinding>* bindings =
        PushSetLocked(record, bind_point, layout, set, &pushed_uniforms);
    if (bindings == nullptr) {
        return true;
    }
    const Descriptors::TemplateFastInfo* fast =
        Descriptors::LookupTemplateFast(descriptor_template);
    if (fast == nullptr) {
        diag_desc_push_template_misses.fetch_add(1, std::memory_order_relaxed);
        bindings->clear();
        if (pushed_uniforms != nullptr) {
            pushed_uniforms->clear();
        }
        return true;
    }
    bool image_changed = false;
    const unsigned char* base = static_cast<const unsigned char*>(data);
    for (const Descriptors::UpdateTemplateEntry& entry : fast->entries) {
        const size_t prev_count = bindings->size();
        RemoveDescriptorBindingRange(bindings, entry.binding, entry.dst_array_element,
                                     entry.count);
        if (bindings->size() != prev_count) {
            image_changed = true;
        }
        RemovePushedUniformBinding(pushed_uniforms, entry.binding);
        if (base != nullptr) {
            RecordPushedUniforms(pushed_uniforms, set, entry.binding, entry.count, entry.type,
                                 base + entry.offset, entry.stride);
        }
        bool storage = false;
        if (!ImageBindingType(entry.type, &storage)) {
            continue;
        }
        image_changed = true;
        if (base == nullptr) {
            continue;
        }
        const unsigned char* range = base + entry.offset;
        for (uint32_t element = 0; element < entry.count; ++element) {
            // stride 0 repeats the same VkDescriptorImageInfo for every array element
            // (vkCmdPushDescriptorSetWithTemplate* addresses pData + offset + element * stride).
            const auto* image =
                reinterpret_cast<const VkDescriptorImageInfo*>(range + element * entry.stride);
            if (image->imageView == VK_NULL_HANDLE) {
                continue;
            }
            UpsertDescriptorBinding(bindings,
                                    DescriptorBinding{entry.binding,
                                                      entry.dst_array_element + element,
                                                      image->imageView, image->imageLayout,
                                                      storage});
        }
    }
    return image_changed;
}

void NoteFramebuffer(VkFramebuffer framebuffer, uint32_t count, const VkImageView* views) {
    if (views == nullptr) {
        return;
    }
    std::scoped_lock guard{mutex};
    framebuffer_views[framebuffer] = std::vector<VkImageView>(views, views + count);
}

void ForgetFramebuffer(VkFramebuffer framebuffer) {
    std::scoped_lock guard{mutex};
    framebuffer_views.erase(framebuffer);
}

void Submit(uint32_t count, const VkSubmitInfo* infos) {
    const Capture& capture = Settings();
    if (capture.drs_lightweight || !Recording() || infos == nullptr) {
        return;
    }
    const uint64_t frame = FrameNumber();
    std::vector<PassRecord> batch_passes;
    std::vector<DispatchRecord> batch_dispatches;
    if (InWindow(capture, frame)) {
        for (uint32_t i = 0; i < count; ++i) {
            for (uint32_t c = 0; c < infos[i].commandBufferCount; ++c) {
                CopySubmittedCommandSnapshot(infos[i].pCommandBuffers[c], &batch_passes,
                                             &batch_dispatches);
            }
        }
    }
    bool clear_cmds = false;
    {
        std::scoped_lock guard{mutex};
        if (!batch_passes.empty() || !batch_dispatches.empty()) {
            const uint32_t base_passes = static_cast<uint32_t>(pending_passes.size());
            pending_passes.insert(pending_passes.end(),
                                  std::make_move_iterator(batch_passes.begin()),
                                  std::make_move_iterator(batch_passes.end()));
            for (DispatchRecord& d : batch_dispatches) {
                d.after_pass += base_passes;
                pending_dispatches.push_back(std::move(d));
            }
        }
        if (capture.fallback_last && swapchain_images.empty()) {
            clear_cmds = FinishFrameLocked();
        }
    }
    if (clear_cmds) {
        ClearAllCommandShards();
    }
}

void Submit2(uint32_t count, const VkSubmitInfo2* infos) {
    const Capture& capture = Settings();
    if (capture.drs_lightweight || !Recording() || infos == nullptr) {
        return;
    }
    const uint64_t frame = FrameNumber();
    std::vector<PassRecord> batch_passes;
    std::vector<DispatchRecord> batch_dispatches;
    if (InWindow(capture, frame)) {
        for (uint32_t i = 0; i < count; ++i) {
            for (uint32_t c = 0; c < infos[i].commandBufferInfoCount; ++c) {
                CopySubmittedCommandSnapshot(infos[i].pCommandBufferInfos[c].commandBuffer,
                                             &batch_passes, &batch_dispatches);
            }
        }
    }
    bool clear_cmds = false;
    {
        std::scoped_lock guard{mutex};
        if (!batch_passes.empty() || !batch_dispatches.empty()) {
            const uint32_t base_passes = static_cast<uint32_t>(pending_passes.size());
            pending_passes.insert(pending_passes.end(),
                                  std::make_move_iterator(batch_passes.begin()),
                                  std::make_move_iterator(batch_passes.end()));
            for (DispatchRecord& d : batch_dispatches) {
                d.after_pass += base_passes;
                pending_dispatches.push_back(std::move(d));
            }
        }
        if (capture.fallback_last && swapchain_images.empty()) {
            clear_cmds = FinishFrameLocked();
        }
    }
    if (clear_cmds) {
        ClearAllCommandShards();
    }
}

void Present() {
    const Capture& capture = Settings();
    if (!capture.enabled || finished.load(std::memory_order_relaxed)) {
        return;
    }
    if (capture.drs_lightweight) {
        presents.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    bool clear_cmds = false;
    {
        std::scoped_lock guard{mutex};
        clear_cmds = FinishFrameLocked();
    }
    if (clear_cmds) {
        ClearAllCommandShards();
    }
}

void Reset() {
    {
        std::scoped_lock guard{mutex};
        pending_passes.clear();
        pending_dispatches.clear();
        previous_scene = RecordingScene{};
        swapchain_images.clear();
        swapchain_image_lists.clear();
        swapchains.clear();
        swapchain_width = 0;
        swapchain_height = 0;
        swapchain_format = VK_FORMAT_UNDEFINED;
        view_images.clear();
        image_info.clear();
        framebuffer_views.clear();
        descriptor_pool_sets.clear();
        RebuildFastSwapchainCacheLocked();
        presents.store(0, std::memory_order_relaxed);
        finished.store(false, std::memory_order_relaxed);
    }
    {
        std::scoped_lock pool_guard{pool_mutex};
        command_pool_buffers.clear();
        has_tracked_cmd_pools.store(false, std::memory_order_relaxed);
    }
    ClearAllLayoutShards();
    ClearAllDescriptorSetShards();
    ClearAllCommandShards();
    Descriptors::Reset();
    DrsViewport::Reset();
    SwapchainUpscale::Reset();
    FramePipeline::Synthesized::Reset();
    FramePipeline::Reset();
}

void ForgetDevice(VkDevice device) {
    for (size_t i = 0; i < kCmdShardCount; ++i) {
        std::vector<VkCommandBuffer> erased;
        {
            std::scoped_lock shard_guard{cmd_shards[i].mutex};
            for (auto it = cmd_shards[i].commands.begin(); it != cmd_shards[i].commands.end();) {
                if (it->second->device.device == device) {
                    erased.push_back(it->first);
                    cmd_map_epoch.fetch_add(1, std::memory_order_acq_rel);
                    it = cmd_shards[i].commands.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (VkCommandBuffer cmd : erased) {
            Descriptors::ForgetCommandBuffer(cmd);
        }
    }
    DrsViewport::ForgetDevice(device);
    SwapchainUpscale::ForgetDevice(device);
    FramePipeline::ForgetDevice(device);
    FramePipeline::Synthesized::ForgetDevice(device);
}

uint64_t CurrentFrame() { return FrameNumber(); }

void SwapchainExtent(uint32_t* width, uint32_t* height) {
    const uint32_t h = fast_swapchain_h.load(std::memory_order_acquire);
    const uint32_t w = fast_swapchain_w.load(std::memory_order_relaxed);
    if (width != nullptr) {
        *width = w;
    }
    if (height != nullptr) {
        *height = h;
    }
}

FrameImage LookupViewAndSwapchain(VkImageView view, uint32_t fallback_format,
                                  VkImageLayout layout, bool* out_is_swapchain) {
    if (out_is_swapchain != nullptr) {
        *out_is_swapchain = false;
    }
    FrameImage out;
    out.view = view;
    out.layout = layout;
    if (view == VK_NULL_HANDLE) {
        if (fallback_format != 0) {
            out.format = static_cast<VkFormat>(fallback_format);
        }
        return out;
    }
    const uint64_t ep = g_view_cache_epoch.load(std::memory_order_acquire);
    ViewTlsTable* tbl = tls_view_table.get();
    if (tbl == nullptr) {
        tbl = new ViewTlsTable();
        tls_view_table.reset(tbl);
    }
    const uint64_t h = (HandleBits(view) >> 4) * 0x9e3779b97f4a7c15ull;
    const size_t b = static_cast<size_t>(h >> 57);
    ViewFastSlot* bucket = tbl->slots[b];
    for (int w = 0; w < 2; ++w) {
        if (bucket[w].epoch == ep && bucket[w].view == view) {
            out.image = bucket[w].image;
            out.format = bucket[w].format;
            out.width = bucket[w].width;
            out.height = bucket[w].height;
            if (out.format == VK_FORMAT_UNDEFINED && fallback_format != 0) {
                out.format = static_cast<VkFormat>(fallback_format);
            }
            if (out_is_swapchain != nullptr) {
                *out_is_swapchain = bucket[w].is_swapchain;
            }
            return out;
        }
    }
    bool is_swap = false;
    bool found_view = false;
    {
        std::shared_lock guard{mutex};
        const uint64_t locked_ep = g_view_cache_epoch.load(std::memory_order_acquire);
        const auto vit = view_images.find(view);
        if (vit != view_images.end()) {
            found_view = true;
            out.image = vit->second.image;
            out.format = vit->second.format;
            const auto iit = image_info.find(out.image);
            if (iit != image_info.end()) {
                if (iit->second.format != VK_FORMAT_UNDEFINED) {
                    out.format = iit->second.format;
                }
                out.width = iit->second.width;
                out.height = iit->second.height;
            }
            is_swap = swapchain_images.count(out.image) != 0;
            const int dst_w = (bucket[0].epoch != locked_ep) ? 0 : 1;
            if (dst_w == 1 && bucket[1].epoch == locked_ep) {
                bucket[0] = bucket[1];
            }
            bucket[dst_w] = ViewFastSlot{view, locked_ep, out.image, out.format, out.width,
                                         out.height, is_swap};
        }
    }
    if (!found_view) {
        diag_desc_views_missing.fetch_add(1, std::memory_order_relaxed);
    }
    if (out.format == VK_FORMAT_UNDEFINED && fallback_format != 0) {
        out.format = static_cast<VkFormat>(fallback_format);
    }
    if (out_is_swapchain != nullptr) {
        *out_is_swapchain = is_swap;
    }
    return out;
}

bool IsSwapchainView(VkImageView view) {
    bool is_swap = false;
    (void)LookupViewAndSwapchain(view, 0, VK_IMAGE_LAYOUT_UNDEFINED, &is_swap);
    return is_swap;
}

bool IsSwapchainImage(VkImage image) {
    if (image == VK_NULL_HANDLE) {
        return false;
    }
    const uint32_t cnt = fast_swapchain_img_count.load(std::memory_order_acquire);
    if (cnt <= kFastSwapImgs) {
        for (uint32_t i = 0; i < cnt; ++i) {
            if (fast_swapchain_imgs[i].load(std::memory_order_relaxed) == image) {
                return true;
            }
        }
        return false;
    }
    std::shared_lock guard{mutex};
    return swapchain_images.count(image) != 0;
}

FrameImage LookupView(VkImageView view, uint32_t fallback_format, VkImageLayout layout) {
    return LookupViewAndSwapchain(view, fallback_format, layout, nullptr);
}

VkImageSubresourceRange LookupViewSubresource(VkImageView view) {
    std::shared_lock guard{mutex};
    const auto it = view_images.find(view);
    if (it != view_images.end()) {
        return it->second.subresource;
    }
    return VkImageSubresourceRange{0, 0, 1, 0, 1};
}

std::vector<VkImageView> LookupFramebuffer(VkFramebuffer framebuffer) {
    std::shared_lock guard{mutex};
    const auto it = framebuffer_views.find(framebuffer);
    return it != framebuffer_views.end() ? it->second : std::vector<VkImageView>{};
}

void QueryBoundResources(VkCommandBuffer command_buffer, bool is_dispatch,
                         std::vector<FrameImage>* sampled, std::vector<FrameImage>* storage,
                         std::vector<FrameUniform>* uniforms, uint32_t* pass_count,
                         bool* had_hdr_scene) {
    DrsProfile::Scope prof_scope{DrsProfile::kQueryBound};
    CommandRecord* record = RecordingCommandRecordFast(command_buffer);
    if (record == nullptr) {
        return;
    }
    if (pass_count != nullptr) {
        *pass_count = !record->passes.empty() ? static_cast<uint32_t>(record->passes.size())
                                              : record->lightweight_passes;
    }
    if (had_hdr_scene != nullptr) {
        *had_hdr_scene = !record->passes.empty()
                             ? SceneBeforeLocked(record->passes, record->passes.size()).had_hdr
                             : record->lightweight_had_hdr;
    }
    const VkPipelineBindPoint bind_point =
        is_dispatch ? VK_PIPELINE_BIND_POINT_COMPUTE : VK_PIPELINE_BIND_POINT_GRAPHICS;
    if (sampled != nullptr && storage != nullptr) {
        std::shared_lock data_guard{mutex};
        CollectDescriptorImagesLocked(*record, command_buffer, bind_point, sampled, storage);
    }
    if (uniforms != nullptr) {
        AppendPushedAndDbUniforms(*record, command_buffer, bind_point, uniforms);
        const VkDevice dev = record->device.device;
        if (dev != VK_NULL_HANDLE) {
            const auto& sets = is_dispatch ? record->compute_sets : record->graphics_sets;
            const auto& dynamic =
                is_dispatch ? record->compute_dynamic : record->graphics_dynamic;
            FramePipeline::Synthesized::CollectUniforms(dev, sets, dynamic, uniforms);
        }
    }
}

void NoteDescriptorBufferGetDescriptor() {
    diag_desc_get_descriptor.fetch_add(1, std::memory_order_relaxed);
}

void NoteDescriptorBufferSetOffsets() {
    diag_desc_set_buffer_offsets.fetch_add(1, std::memory_order_relaxed);
}

void GetDescriptorDiagnostics(VkCommandBuffer command_buffer, bool is_dispatch,
                              DescriptorDiagnostics* out) {
    if (out == nullptr) {
        return;
    }
    *out = DescriptorDiagnostics{};
    out->writes = diag_desc_writes.load(std::memory_order_relaxed);
    out->image_writes = diag_desc_image_writes.load(std::memory_order_relaxed);
    out->template_updates = diag_desc_template_updates.load(std::memory_order_relaxed);
    out->binds = diag_desc_binds.load(std::memory_order_relaxed);
    out->pushes = diag_desc_pushes.load(std::memory_order_relaxed);
    out->push_templates = diag_desc_push_templates.load(std::memory_order_relaxed);
    out->push_template_misses = diag_desc_push_template_misses.load(std::memory_order_relaxed);
    out->cmd_misses = diag_desc_cmd_misses.load(std::memory_order_relaxed);
    out->views_missing = diag_desc_views_missing.load(std::memory_order_relaxed);
    out->get_descriptor = diag_desc_get_descriptor.load(std::memory_order_relaxed);
    out->set_buffer_offsets = diag_desc_set_buffer_offsets.load(std::memory_order_relaxed);
    out->db_images_resolved = diag_desc_db_images_resolved.load(std::memory_order_relaxed);
    std::unique_lock<std::mutex> cmd_guard;
    CommandRecord* record = LockCommandLocked(command_buffer, &cmd_guard);
    if (record != nullptr) {
        out->cmd_found = true;
        out->cmd_sets = static_cast<uint32_t>(
            is_dispatch ? record->compute_sets.size() : record->graphics_sets.size());
        out->cmd_pushed_sets = static_cast<uint32_t>(
            is_dispatch ? record->push_compute.size() : record->push_graphics.size());
    }
}

} // namespace BineShaderMods::Frames
