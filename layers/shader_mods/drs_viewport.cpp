// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: `scale_mode=drs_viewport` public Vulkan hook facade (drs_viewport.h).

#include "drs_viewport_internal.h"
#include "drs_heap.h"
#include "drs_profile.h"
#include "drs_cbv_census.h"
#include "drs_frame_verdict.h"
#include "overlay_render.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace BineShaderMods::DrsViewport {

GlobalState& State() {
    static auto& s = *new GlobalState();
    return s;
}

namespace {

struct DrsCmdTlsCache {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    CommandState* ptr = nullptr;
    uint64_t epoch = 0;
};

thread_local DrsCmdTlsCache tls_drs_cmd_cache;

struct DrsRecTlsCache {
    DrsCmdTlsCache slots[2];
    uint32_t next = 0;
};

thread_local DrsRecTlsCache tls_rec_cmd_cache;

size_t PipeLookupSlot(VkPipeline p) {
    uint64_t h = HandleToU64(p);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebull;
    h ^= h >> 31;
    return static_cast<size_t>(h) & (CommandState::kPipeLookupSlots - 1);
}

const GraphicsPipelineRecord* LookupCmdPipeCache(const CommandState& cs, VkPipeline p,
                                                 uint64_t pep) {
    if (cs.pipe_lookup_cache.size() != CommandState::kPipeLookupSlots) {
        return nullptr;
    }
    const size_t s0 = PipeLookupSlot(p);
    const auto& e0 = cs.pipe_lookup_cache[s0];
    if (e0.epoch == pep && e0.pipeline == p) {
        return e0.rec;
    }
    const auto& e1 = cs.pipe_lookup_cache[(s0 + 1) & (CommandState::kPipeLookupSlots - 1)];
    if (e1.epoch == pep && e1.pipeline == p) {
        return e1.rec;
    }
    return nullptr;
}

void StoreCmdPipeCache(CommandState& cs, VkPipeline p, const GraphicsPipelineRecord* rec,
                       uint64_t pep) {
    if (cs.pipe_lookup_cache.size() != CommandState::kPipeLookupSlots) {
        cs.pipe_lookup_cache.resize(CommandState::kPipeLookupSlots);
    }
    const size_t s0 = PipeLookupSlot(p);
    auto& e0 = cs.pipe_lookup_cache[s0];
    if (e0.epoch != pep || e0.pipeline == p || e0.rec == nullptr) {
        e0 = CommandState::PipeLookupEntry{p, rec, pep};
        return;
    }
    cs.pipe_lookup_cache[(s0 + 1) & (CommandState::kPipeLookupSlots - 1)] =
        CommandState::PipeLookupEntry{p, rec, pep};
}

void PrimeRecordingTls(VkCommandBuffer cmd, CommandState* ptr, uint64_t ep) {
    const uint32_t idx = tls_rec_cmd_cache.next & 1u;
    tls_rec_cmd_cache.next = idx ^ 1u;
    tls_rec_cmd_cache.slots[idx] = DrsCmdTlsCache{cmd, ptr, ep};
}

void CopyPipelinePushUbosToCommand(CommandState& cs, const GraphicsPipelineRecord& rec,
                                   bool pipe_fast) {
    cs.bound_pipe_has_dyn_vp_sc =
        (rec.has_dynamic_viewport || rec.has_dynamic_viewport_with_count) &&
        (rec.has_dynamic_scissor || rec.has_dynamic_scissor_with_count);
    cs.bound_pipe_has_push_ubos = !rec.push_address_ubos.empty();
    cs.bound_pipe_obj_mv_probed = rec.obj_mv_state.load(std::memory_order_acquire) != 0u;
    if (pipe_fast && rec.push_address_ubos.size() <= CommandState::kInlinePushUboCap) {
        cs.bound_pipe_use_inline_push_ubos = true;
        cs.bound_pipe_inline_push_ubo_count =
            static_cast<uint8_t>(rec.push_address_ubos.size());
        for (size_t i = 0; i < rec.push_address_ubos.size(); ++i) {
            cs.bound_pipe_inline_push_ubos[i] = rec.push_address_ubos[i];
        }
        return;
    }
    cs.bound_pipe_use_inline_push_ubos = false;
    cs.bound_pipe_inline_push_ubo_count = 0;
    cs.bound_pipe_push_ubos = rec.push_address_ubos;
}

DrsCmdShard& ShardFor(GlobalState& state, VkCommandBuffer cmd) {
    const size_t idx =
        (reinterpret_cast<uintptr_t>(cmd) >> 4) * 0x9e3779b97f4a7c15ull >> 58;
    return state.cmd_shards[idx];
}

void ResetOrEraseCommandStateLocked(GlobalState& state, VkCommandBuffer cmd, bool force_erase) {
    if (cmd == VK_NULL_HANDLE) {
        return;
    }
    DrsCmdShard& shard = ShardFor(state, cmd);
    std::scoped_lock guard{shard.mutex};
    if (force_erase || !DrsPerf::CmdRecordFast()) {
        if (shard.commands.erase(cmd) != 0) {
            state.cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
            state.rec_cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
        }
        return;
    }
    const auto it = shard.commands.find(cmd);
    if (it != shard.commands.end() && it->second != nullptr) {
        it->second->ResetForBegin();
        state.rec_cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
}

void EraseCommandStateLocked(GlobalState& state, VkCommandBuffer cmd) {
    ResetOrEraseCommandStateLocked(state, cmd, /*force_erase=*/true);
}



} // namespace

CommandState* FastRecordingCommandState(GlobalState& state, VkCommandBuffer cmd) {
    const uint64_t ep = state.rec_cmd_epoch.load(std::memory_order_acquire);
    for (uint32_t i = 0; i < 2; ++i) {
        const DrsCmdTlsCache& s = tls_rec_cmd_cache.slots[i];
        if (s.epoch == ep && s.cmd == cmd && s.ptr != nullptr && s.ptr->in_recording) {
            return s.ptr;
        }
    }
    if (cmd == VK_NULL_HANDLE) {
        return nullptr;
    }
    DrsCmdShard& shard = ShardFor(state, cmd);
    std::scoped_lock guard{shard.mutex};
    const auto it = shard.commands.find(cmd);
    if (it != shard.commands.end() && it->second != nullptr && it->second->in_recording) {
        CommandState* ptr = it->second.get();
        const uint64_t cur_ep = state.rec_cmd_epoch.load(std::memory_order_acquire);
        PrimeRecordingTls(cmd, ptr, cur_ep);
        return ptr;
    }
    return nullptr;
}

CommandState* LockCommandState(GlobalState& state, VkCommandBuffer cmd,
                               std::unique_lock<std::mutex>* guard, bool create_if_missing) {
    DrsCmdShard& shard = ShardFor(state, cmd);
    *guard = std::unique_lock<std::mutex>(shard.mutex);
    uint64_t ep = state.cmd_epoch.load(std::memory_order_acquire);
    if (tls_drs_cmd_cache.epoch == ep && tls_drs_cmd_cache.cmd == cmd &&
        tls_drs_cmd_cache.ptr != nullptr) {
        return tls_drs_cmd_cache.ptr;
    }
    const auto it = shard.commands.find(cmd);
    if (it != shard.commands.end()) {
        CommandState* ptr = it->second.get();
        tls_drs_cmd_cache = DrsCmdTlsCache{cmd, ptr, ep};
        return ptr;
    }
    if (!create_if_missing) {
        return nullptr;
    }
    ep = state.cmd_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
    auto cs = std::make_unique<CommandState>();
    CommandState* ptr = cs.get();
    shard.commands.emplace(cmd, std::move(cs));
    tls_drs_cmd_cache = DrsCmdTlsCache{cmd, ptr, ep};
    return ptr;
}

DeviceFrameState& FrameStateForLocked(GlobalState& state, VkDevice device) {
    return state.device_frames[device];
}

std::atomic<uint32_t> patched_shaders{0};
thread_local bool in_pre_ui_insertion = false;

namespace detail {

std::atomic<uint64_t> g_active_cache{0};
std::atomic<uint8_t> g_skip_draw_state{0};

bool ComputeActiveSlow() {
    if (!Overlay::detail::g_initialized_atomic.load(std::memory_order_acquire)) {
        (void)Overlay::Enabled();
    }
    const uint32_t ep = Overlay::detail::g_publish_epoch.load(std::memory_order_acquire);
    const bool active =
        FramePipeline::Synthesized::Active() &&
        FramePipeline::Synthesized::GetScaleMode() ==
            FramePipeline::Synthesized::ScaleMode::kDrsViewport &&
        FramePipeline::Requested();
    if (DrsPerf::FastActive() &&
        Overlay::detail::g_initialized_atomic.load(std::memory_order_acquire) &&
        Overlay::detail::g_publish_epoch.load(std::memory_order_acquire) == ep && ep != 0u) {
        g_active_cache.store((static_cast<uint64_t>(ep) << 32) | (active ? 1ull : 0ull),
                             std::memory_order_release);
    } else {
        g_active_cache.store(0, std::memory_order_release);
    }
    return active;
}

bool SkipDrawSlow(VkCommandBuffer cmd) {
    const bool active =
        DrsProfile::SkipActive() && (DrsProfile::SkipPass() > 0 || DrsProfile::HasSkipFs());
    if (DrsPerf::FastActive()) {
        g_skip_draw_state.store(active ? 2u : 1u, std::memory_order_release);
    }
    if (!active) {
        return false;
    }
    return SkipDraw(cmd);
}

} // namespace detail

bool UpscaledInFrame(uint64_t frame) {
    if (!Active()) {
        return false;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    for (const auto& [dev, ds] : state.device_frames) {
        if (ds.upscaled_in_current_frame || ds.upscaled_frame == frame) {
            return true;
        }
    }
    return false;
}

bool IsPreUiInsertionPass() { return in_pre_ui_insertion; }

uint32_t PatchedShaderCount() { return patched_shaders.load(std::memory_order_relaxed); }

uint32_t DrsPassesInFrame() {
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    uint32_t best = 0;
    for (const auto& [dev, ds] : state.device_frames) {
        best = std::max(best, ds.drs_passes_in_frame);
    }
    return best;
}

void AdjustImageCreateInfo(VkDevice /*device*/, VkImageCreateInfo* info) {
    if (!Active() || info == nullptr || info->imageType != VK_IMAGE_TYPE_2D ||
        info->samples != VK_SAMPLE_COUNT_1_BIT ||
        (info->usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0) {
        return;
    }
    const bool is_color_target =
        (info->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT)) != 0;
    const bool is_depth_target =
        (info->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0;
    if (is_color_target) {
        info->usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                       VK_IMAGE_USAGE_SAMPLED_BIT;
        if (SupportsStorageAugment(info->format)) {
            info->usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        }
    } else if (is_depth_target) {
        info->usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    }
}

namespace {

void UpdateSceneColorExtentCountLocked(GlobalState& state, const ImageExtent& ext, int32_t delta) {
    if (ext.device == VK_NULL_HANDLE || ext.width == 0 || ext.height == 0 ||
        (ext.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0 ||
        ext.samples != VK_SAMPLE_COUNT_1_BIT ||
        (ext.usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0) {
        return;
    }
    const bool eligible =
        (ext.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
    const bool is_final = eligible && IsFinalSceneColorFormat(ext.format);
    const bool is_contradicting = !eligible || !IsCompressibleDrsColorFormat(ext.format);
    if (!is_final && !is_contradicting) {
        return;
    }
    const uint64_t key = (static_cast<uint64_t>(ext.width) << 32) | ext.height;
    DeviceFrameState& ds = FrameStateForLocked(state, ext.device);
    SceneColorExtentCounts& counts = ds.scene_color_extents[key];
    if (is_final) {
        counts.eligible_final_count = static_cast<uint32_t>(
            std::max<int64_t>(0, static_cast<int64_t>(counts.eligible_final_count) + delta));
    }
    if (is_contradicting) {
        counts.contradicting_count = static_cast<uint32_t>(
            std::max<int64_t>(0, static_cast<int64_t>(counts.contradicting_count) + delta));
    }
    if (counts.eligible_final_count == 0 && counts.contradicting_count == 0) {
        ds.scene_color_extents.erase(key);
    }
}

void SyncBoundPipelineDiag(CommandState& cs, const GraphicsPipelineRecord* rec) {
    auto& pd = cs.pass_diag;
    if (rec != nullptr) {
        pd.pipe_depth_test_off = rec->depth_test_off;
        pd.pipe_depth_write_off = rec->depth_write_off;
        pd.pipe_blend0_on = rec->blend0_on;
        pd.pipe_is_ui = rec->is_ui;
        pd.pipe_role_ui2d = rec->role_ui2d;
        pd.pipe_vs_hash = rec->vs_hash;
        pd.pipe_fs_hash = rec->fs_hash;
        pd.pipe_cat_id = rec->catalog_id;
    } else {
        pd.pipe_depth_test_off = false;
        pd.pipe_depth_write_off = false;
        pd.pipe_blend0_on = false;
        pd.pipe_is_ui = false;
        pd.pipe_role_ui2d = false;
        pd.pipe_vs_hash = 0;
        pd.pipe_fs_hash = 0;
        pd.pipe_cat_id = 0;
    }
}

void RecordPassDrawDiag(CommandState& cs) {
    auto& pd = cs.pass_diag;
    const uint32_t draw_idx = pd.draws++;
    if (pd.pipe_depth_test_off) {
        ++pd.depth_test_off;
    }
    if (pd.pipe_depth_write_off) {
        ++pd.depth_write_off;
    }
    if (pd.pipe_blend0_on) {
        ++pd.blend0_on;
    }
    if (pd.pipe_is_ui) {
        ++pd.ui_draws;
    }
    if (pd.pipe_role_ui2d) {
        ++pd.role_ui2d_draws;
    }
    if (pd.pipe_fs_hash != 0) {
        if (pd.last_fs_idx < pd.fs_counts.size() && pd.fs_counts[pd.last_fs_idx].first == pd.pipe_fs_hash) {
            ++pd.fs_counts[pd.last_fs_idx].second;
        } else {
            bool found = false;
            for (size_t i = 0; i < pd.fs_counts.size(); ++i) {
                if (pd.fs_counts[i].first == pd.pipe_fs_hash) {
                    ++pd.fs_counts[i].second;
                    pd.last_fs_idx = i;
                    found = true;
                    break;
                }
            }
            if (!found) {
                pd.last_fs_idx = pd.fs_counts.size();
                pd.fs_counts.emplace_back(pd.pipe_fs_hash, 1u);
            }
        }
    }
    if (cs.bound_graphics != VK_NULL_HANDLE && cs.bound_graphics != pd.last_counted_pipeline) {
        pd.last_counted_pipeline = cs.bound_graphics;
        if (std::find(pd.seen_pipelines.begin(), pd.seen_pipelines.end(), cs.bound_graphics) ==
            pd.seen_pipelines.end()) {
            pd.seen_pipelines.push_back(cs.bound_graphics);
        }
    }
    if (pd.first_ui_draw_idx == UINT32_MAX &&
        (pd.pipe_is_ui || (pd.pipe_depth_test_off && pd.pipe_blend0_on))) {
        pd.first_ui_draw_idx = draw_idx;
        pd.first_ui_vs_hash = pd.pipe_vs_hash;
        pd.first_ui_fs_hash = pd.pipe_fs_hash;
        pd.first_ui_cat_id = pd.pipe_cat_id;
    }
}

} // namespace

void NoteImage(VkDevice device, VkImage image, const VkImageCreateInfo* info) {
    if (!Active() || image == VK_NULL_HANDLE || info == nullptr) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    EnsureDevicePoolLocked(state, device);
    if (const auto old_it = state.images.find(image); old_it != state.images.end()) {
        UpdateSceneColorExtentCountLocked(state, old_it->second, -1);
    }
    ImageExtent ext;
    ext.format = info->format;
    ext.width = info->extent.width;
    ext.height = info->extent.height;
    ext.samples = info->samples;
    ext.usage = info->usage;
    ext.device = device;
    state.images[image] = ext;
    state.image_layouts[image] = info->initialLayout;
    // A DRS target is always a render-pass attachment or a storage output, and every insertion
    // into drs_scaled_images requires IsImageEligibleForDrsLocked (single sample, no transient
    // attachment, TRANSFER_SRC). INPUT_ATTACHMENT and the attachment-role extension usages stay
    // here because the unrecorded-render-pass fallback treats every non-depth framebuffer
    // attachment as a colour target. Classify the image once so the descriptor thread can skip
    // hashing material textures that can never enter the DRS table; unknown images stay hashed.
    const VkImageUsageFlags drs_target_usage =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
        VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
        VK_IMAGE_USAGE_FRAGMENT_DENSITY_MAP_BIT_EXT;
    const bool can_be_drs_target =
        (info->usage & drs_target_usage) != 0 && info->samples == VK_SAMPLE_COUNT_1_BIT &&
        (info->usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) == 0 &&
        (info->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
    DrsHeap::NoteImage(device, image, can_be_drs_target);
    UpdateSceneColorExtentCountLocked(state, ext, +1);

    const bool is_color_attachment =
        (info->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0 &&
        (info->usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) == 0 &&
        info->samples == VK_SAMPLE_COUNT_1_BIT &&
        !IsDepthFormat(static_cast<uint32_t>(info->format));
    if (is_color_attachment && info->extent.width >= 64 && info->extent.height >= 64 &&
        info->extent.width != info->extent.height) {
        const uint64_t area =
            static_cast<uint64_t>(info->extent.width) * info->extent.height;
        const uint64_t best =
            static_cast<uint64_t>(state.largest_color_w) * state.largest_color_h;
        if (area > best) {
            state.largest_color_w = info->extent.width;
            state.largest_color_h = info->extent.height;
        }
    }
}

void ForgetImage(VkDevice /*device*/, VkImage image) {
    if (!Active() || image == VK_NULL_HANDLE) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    if (const auto old_it = state.images.find(image); old_it != state.images.end()) {
        UpdateSceneColorExtentCountLocked(state, old_it->second, -1);
        state.images.erase(old_it);
    }
    state.image_layouts.erase(image);
    for (auto& [dev, ds] : state.device_frames) {
        ds.drs_scaled_images.erase(image);
        ds.fullres_images.erase(image);
        ds.persistent_images.erase(image);
        ds.offscreen_ui_images.erase(image);
        if (ds.learned_scene_depth_image == image) {
            ds.learned_scene_depth_image = VK_NULL_HANDLE;
        }
        ds.depth_clear_stats.erase(image);
        if (ds.last_drs_color.image == image) {
            ds.last_drs_color = Frames::FrameImage{};
        }
        if (ds.last_drs_any_color.image == image) {
            ds.last_drs_any_color = Frames::FrameImage{};
        }
        if (ds.last_drs_depth.image == image) {
            ds.last_drs_depth = Frames::FrameImage{};
        }
        std::erase_if(ds.drs_depth_candidates,
                      [image](const DepthCandidate& c) { return c.image.image == image; });
        std::erase_if(ds.recorded_drs_depth_candidates,
                      [image](const DepthCandidate& c) { return c.image.image == image; });
    }
    for (size_t i = 0; i < kDrsCmdShardCount; ++i) {
        std::scoped_lock shard_guard{state.cmd_shards[i].mutex};
        for (auto& entry : state.cmd_shards[i].commands) {
            CommandState& cs = *entry.second;
            cs.drs_scaled_images.erase(image);
            if (cs.last_drs_color.image == image) {
                cs.last_drs_color = Frames::FrameImage{};
            }
            if (cs.last_drs_any_color.image == image) {
                cs.last_drs_any_color = Frames::FrameImage{};
            }
            if (cs.last_drs_depth.image == image) {
                cs.last_drs_depth = Frames::FrameImage{};
            }
            if (cs.current_pass_depth.image == image) {
                cs.current_pass_depth = Frames::FrameImage{};
                cs.current_pass_depth_writes = 0;
            }
            std::erase_if(cs.drs_depth_candidates,
                          [image](const DepthCandidate& c) { return c.image.image == image; });
        }
    }
}

void ForgetImageView(VkImageView view) {
    if (view == VK_NULL_HANDLE) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    for (auto& [dev, ds] : state.device_frames) {
        if (ds.last_drs_color.view == view) {
            ds.last_drs_color.view = VK_NULL_HANDLE;
        }
        if (ds.last_drs_any_color.view == view) {
            ds.last_drs_any_color.view = VK_NULL_HANDLE;
        }
        if (ds.last_drs_depth.view == view) {
            ds.last_drs_depth.view = VK_NULL_HANDLE;
        }
        for (DepthCandidate& c : ds.drs_depth_candidates) {
            if (c.image.view == view) {
                c.image.view = VK_NULL_HANDLE;
            }
        }
        for (DepthCandidate& c : ds.recorded_drs_depth_candidates) {
            if (c.image.view == view) {
                c.image.view = VK_NULL_HANDLE;
            }
        }
    }
    for (size_t i = 0; i < kDrsCmdShardCount; ++i) {
        std::scoped_lock shard_guard{state.cmd_shards[i].mutex};
        for (auto& entry : state.cmd_shards[i].commands) {
            CommandState& cs = *entry.second;
            if (cs.last_drs_color.view == view) {
                cs.last_drs_color.view = VK_NULL_HANDLE;
            }
            if (cs.last_drs_any_color.view == view) {
                cs.last_drs_any_color.view = VK_NULL_HANDLE;
            }
            if (cs.last_drs_depth.view == view) {
                cs.last_drs_depth.view = VK_NULL_HANDLE;
            }
            if (cs.current_pass_depth.view == view) {
                cs.current_pass_depth.view = VK_NULL_HANDLE;
            }
            for (DepthCandidate& c : cs.drs_depth_candidates) {
                if (c.image.view == view) {
                    c.image.view = VK_NULL_HANDLE;
                }
            }
        }
    }
}

void NoteRenderPass(VkRenderPass pass, const VkRenderPassCreateInfo* info) {
    if (!Active() || pass == VK_NULL_HANDLE || info == nullptr) {
        return;
    }
    RenderPassRecord rec;
    rec.initial_layouts.resize(info->attachmentCount, VK_IMAGE_LAYOUT_UNDEFINED);
    rec.final_layouts.resize(info->attachmentCount, VK_IMAGE_LAYOUT_UNDEFINED);
    rec.load_ops.resize(info->attachmentCount, VK_ATTACHMENT_LOAD_OP_DONT_CARE);
    rec.formats.resize(info->attachmentCount, VK_FORMAT_UNDEFINED);
    for (uint32_t i = 0; i < info->attachmentCount; ++i) {
        rec.initial_layouts[i] = info->pAttachments[i].initialLayout;
        rec.final_layouts[i] = info->pAttachments[i].finalLayout;
        rec.load_ops[i] = info->pAttachments[i].loadOp;
        rec.formats[i] = info->pAttachments[i].format;
    }
    if (info->subpassCount > 0 && info->pSubpasses != nullptr) {
        const VkSubpassDescription& sub = info->pSubpasses[0];
        for (uint32_t i = 0; i < sub.colorAttachmentCount; ++i) {
            if (sub.pColorAttachments[i].attachment < info->attachmentCount) {
                rec.color_indices.push_back(sub.pColorAttachments[i].attachment);
            }
        }
        if (sub.pDepthStencilAttachment != nullptr &&
            sub.pDepthStencilAttachment->attachment < info->attachmentCount) {
            rec.depth_index = sub.pDepthStencilAttachment->attachment;
        }
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    state.render_passes[pass] = std::move(rec);
}

void NoteRenderPass2(VkRenderPass pass, const VkRenderPassCreateInfo2* info) {
    if (!Active() || pass == VK_NULL_HANDLE || info == nullptr) {
        return;
    }
    RenderPassRecord rec;
    rec.initial_layouts.resize(info->attachmentCount, VK_IMAGE_LAYOUT_UNDEFINED);
    rec.final_layouts.resize(info->attachmentCount, VK_IMAGE_LAYOUT_UNDEFINED);
    rec.load_ops.resize(info->attachmentCount, VK_ATTACHMENT_LOAD_OP_DONT_CARE);
    rec.formats.resize(info->attachmentCount, VK_FORMAT_UNDEFINED);
    for (uint32_t i = 0; i < info->attachmentCount; ++i) {
        rec.initial_layouts[i] = info->pAttachments[i].initialLayout;
        rec.final_layouts[i] = info->pAttachments[i].finalLayout;
        rec.load_ops[i] = info->pAttachments[i].loadOp;
        rec.formats[i] = info->pAttachments[i].format;
    }
    if (info->subpassCount > 0 && info->pSubpasses != nullptr) {
        const VkSubpassDescription2& sub = info->pSubpasses[0];
        for (uint32_t i = 0; i < sub.colorAttachmentCount; ++i) {
            if (sub.pColorAttachments[i].attachment < info->attachmentCount) {
                rec.color_indices.push_back(sub.pColorAttachments[i].attachment);
            }
        }
        if (sub.pDepthStencilAttachment != nullptr &&
            sub.pDepthStencilAttachment->attachment < info->attachmentCount) {
            rec.depth_index = sub.pDepthStencilAttachment->attachment;
        }
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    state.render_passes[pass] = std::move(rec);
}

void ForgetRenderPass(VkRenderPass pass) {
    if (!Active() || pass == VK_NULL_HANDLE) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    state.render_passes.erase(pass);
}

void PopulateCommandStateForBegin(DeviceFrameState& ds, VkDevice dev, CommandState* cs) {
    cs->device = dev;
    cs->recorded_jitter_frame = ds.scene_jitter_index;
    cs->proj_jitter_camera =
        DrsProjJitter::MakeCameraProbeHint(ds.proj_jitter_state, cs->recorded_jitter_frame);
    cs->began_after_swapchain = ds.saw_swapchain_pass_in_frame || ds.swapchain_submitted_in_frame;
    if (ds.had_drs_scene_in_frame && !ds.upscaled_in_current_frame) {
        cs->had_drs_scene = true;
        cs->ds_had_drs_scene_cached = true;
        cs->had_hdr = ds.had_hdr_in_frame;
        cs->drs_passes = ds.drs_passes_in_frame;
        cs->scene_display_w = ds.scene_display_w_in_frame;
        cs->scene_display_h = ds.scene_display_h_in_frame;
        cs->drs_scaled_images = ds.drs_scaled_images;
        cs->last_drs_color = ds.last_drs_color;
        cs->last_drs_any_color = ds.last_drs_any_color;
        cs->last_drs_depth = ds.last_drs_depth;
        cs->last_scene_uniforms = ds.last_scene_uniforms;
        cs->best_scene_uniforms_draws = ds.best_scene_uniforms_draws;
        cs->best_scene_uniforms_mrt = ds.best_scene_uniforms_mrt;
        cs->viewport_y_flipped = ds.viewport_y_flipped_in_frame;
        cs->last_scene_pass_mrt = ds.last_scene_pass_mrt_in_frame;
    }
    cs->cached_heap_mode = DrsHeap::HeapMode(dev);
    cs->cached_vetoed = Verdict::Vetoed(dev);
    cs->cached_force_off = DrsProfile::ForceOff();
    cs->cached_ui_split_off = DrsProfile::UiSplitOff();
    cs->cached_trace_enabled = TraceEnabled();
    cs->cached_census_capturing = DrsCbvCensus::IsCapturing(dev, ds.current_frame);
    cs->cached_vp_jitter_mode = FramePipeline::Synthesized::ViewportJitterInjection();
    cs->cached_proj_jitter_mode = FramePipeline::Synthesized::ProjectionJitterInjection();
    cs->cached_proj_cpu_jitter_mode = FramePipeline::Synthesized::ProjectionCpuJitterInjection();
    cs->cached_obj_mv_enabled = ObjectMvEnabled();
    cs->cached_mip_bias_enabled = DrsMipBiasEnabled();
    cs->cached_reactive_enabled = ReactiveMaskEnabled();
    cs->cached_have_heap_camera = ds.shared_heap_camera.valid && !ds.prev_heap_scene_uniforms.empty();
    cs->cached_upscaled_in_frame =
        ds.upscaled_in_current_frame && ds.upscaled_frame == ds.current_frame;
}

void BeginCommandBuffer(VkCommandBuffer cmd) {
    if (!Active()) {
        return;
    }
    const VkDevice dev = Device(cmd).device;
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    DeviceFrameState& ds = FrameStateForLocked(state, dev);
    SyncFrameNumberLocked(ds, dev);
    if (DrsPerf::CmdRecordFast()) {
        DrsCmdShard& shard = ShardFor(state, cmd);
        std::scoped_lock shard_guard{shard.mutex};
        auto& slot = shard.commands[cmd];
        if (!slot) {
            slot = std::make_unique<CommandState>();
            state.cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
        } else {
            slot->ResetForBegin();
        }
        CommandState* cs = slot.get();
        PopulateCommandStateForBegin(ds, dev, cs);
        cs->in_recording = true;
        const uint64_t rec_ep = state.rec_cmd_epoch.load(std::memory_order_acquire);
        PrimeRecordingTls(cmd, cs, rec_ep);
        if (cs->cached_trace_enabled) {
            TraceEvent(kTraceBeginCb, cmd, 0, ds.current_frame, 0, 0, VK_FORMAT_UNDEFINED,
                       cs->had_drs_scene ? kTfHadDrsScene : 0u, ds.drs_passes_in_frame);
        }
        return;
    }
    auto cs = std::make_unique<CommandState>();
    PopulateCommandStateForBegin(ds, dev, cs.get());
    TraceEvent(kTraceBeginCb, cmd, 0, ds.current_frame, 0, 0, VK_FORMAT_UNDEFINED,
               cs->had_drs_scene ? kTfHadDrsScene : 0u, ds.drs_passes_in_frame);
    {
        DrsCmdShard& shard = ShardFor(state, cmd);
        std::scoped_lock shard_guard{shard.mutex};
        state.cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
        state.rec_cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
        shard.commands[cmd] = std::move(cs);
    }
}

void EndCommandBuffer(VkCommandBuffer cmd) {
    if (!Active() || cmd == VK_NULL_HANDLE || !DrsPerf::CmdRecordFast()) {
        return;
    }
    GlobalState& state = State();
    DrsCmdShard& shard = ShardFor(state, cmd);
    std::scoped_lock shard_guard{shard.mutex};
    const auto it = shard.commands.find(cmd);
    if (it != shard.commands.end() && it->second != nullptr && it->second->in_recording) {
        it->second->in_recording = false;
        state.rec_cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
}

void ResetCommandBuffer(VkCommandBuffer cmd) {
    if (!Active()) {
        return;
    }
    ResetOrEraseCommandStateLocked(State(), cmd, /*force_erase=*/false);
}

void ForgetCommandBuffer(VkCommandBuffer cmd) {
    if (!Active()) {
        return;
    }
    EraseCommandStateLocked(State(), cmd);
}

void NoteCommandBuffers(VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers) {
    if (!Active() || buffers == nullptr || count == 0) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock pool_guard{state.pool_mutex};
    std::unordered_set<VkCommandBuffer>& children = state.command_pool_buffers[pool];
    for (uint32_t i = 0; i < count; ++i) {
        children.insert(buffers[i]);
        ResetOrEraseCommandStateLocked(state, buffers[i], /*force_erase=*/false);
    }
}

void ReleaseCommandBuffers(VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers) {
    if (!Active() || buffers == nullptr || count == 0) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock pool_guard{state.pool_mutex};
    const auto it = state.command_pool_buffers.find(pool);
    for (uint32_t i = 0; i < count; ++i) {
        EraseCommandStateLocked(state, buffers[i]);
        if (it != state.command_pool_buffers.end()) {
            it->second.erase(buffers[i]);
        }
    }
    if (it != state.command_pool_buffers.end() && it->second.empty()) {
        state.command_pool_buffers.erase(it);
    }
}

void ResetCommandPool(VkCommandPool pool) {
    if (!Active()) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock pool_guard{state.pool_mutex};
    const auto it = state.command_pool_buffers.find(pool);
    if (it == state.command_pool_buffers.end()) {
        return;
    }
    for (VkCommandBuffer cmd : it->second) {
        ResetOrEraseCommandStateLocked(state, cmd, /*force_erase=*/false);
    }
}

void ForgetCommandPool(VkCommandPool pool) {
    if (!Active()) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock pool_guard{state.pool_mutex};
    const auto it = state.command_pool_buffers.find(pool);
    if (it == state.command_pool_buffers.end()) {
        return;
    }
    for (VkCommandBuffer cmd : it->second) {
        EraseCommandStateLocked(state, cmd);
    }
    state.command_pool_buffers.erase(it);
}

void NotePipelineBarrier(VkCommandBuffer cmd, uint32_t count,
                         const VkImageMemoryBarrier* barriers) {
    if (!Active() || barriers == nullptr || count == 0) {
        return;
    }
    bool saw_present_barrier_on_swapchain = false;
    for (uint32_t i = 0; i < count; ++i) {
        if (barriers[i].image != VK_NULL_HANDLE &&
            barriers[i].newLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR &&
            Frames::IsSwapchainImage(barriers[i].image)) {
            saw_present_barrier_on_swapchain = true;
            break;
        }
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    for (uint32_t i = 0; i < count; ++i) {
        if (barriers[i].image != VK_NULL_HANDLE &&
            barriers[i].newLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
            state.image_layouts[barriers[i].image] = barriers[i].newLayout;
        }
    }
    if (saw_present_barrier_on_swapchain) {
        std::unique_lock<std::mutex> cmd_guard;
        if (CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false); cs != nullptr) {
            const VkDevice dev = cs->device != VK_NULL_HANDLE ? cs->device : Device(cmd).device;
            const auto ds_it = state.device_frames.find(dev);
            const bool ds_had_pass =
                ds_it != state.device_frames.end() && ds_it->second.had_pass_or_dispatch_in_frame;
            if (cs->had_pass_or_dispatch || ds_had_pass) {
                cs->saw_swapchain_pass = true;
            }
        }
    }
}

void NotePipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfo* info) {
    if (!Active() || info == nullptr || info->pImageMemoryBarriers == nullptr ||
        info->imageMemoryBarrierCount == 0) {
        return;
    }
    bool saw_present_barrier_on_swapchain = false;
    for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
        const VkImageMemoryBarrier2& b = info->pImageMemoryBarriers[i];
        if (b.image != VK_NULL_HANDLE && b.newLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR &&
            Frames::IsSwapchainImage(b.image)) {
            saw_present_barrier_on_swapchain = true;
            break;
        }
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
        const VkImageMemoryBarrier2& b = info->pImageMemoryBarriers[i];
        if (b.image != VK_NULL_HANDLE && b.newLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
            state.image_layouts[b.image] = b.newLayout;
        }
    }
    if (saw_present_barrier_on_swapchain) {
        std::unique_lock<std::mutex> cmd_guard;
        if (CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false); cs != nullptr) {
            const VkDevice dev = cs->device != VK_NULL_HANDLE ? cs->device : Device(cmd).device;
            const auto ds_it = state.device_frames.find(dev);
            const bool ds_had_pass =
                ds_it != state.device_frames.end() && ds_it->second.had_pass_or_dispatch_in_frame;
            if (cs->had_pass_or_dispatch || ds_had_pass) {
                cs->saw_swapchain_pass = true;
            }
        }
    }
}

void BeginRenderPass(VkCommandBuffer cmd, VkRenderPassBeginInfo* info) {
    if (!Active() || info == nullptr) {
        return;
    }
    const std::vector<VkImageView> fb_views = Frames::LookupFramebuffer(info->framebuffer);
    PassEntryInputs inputs;
    inputs.render_pass = info->renderPass;
    inputs.framebuffer = info->framebuffer;
    for (VkImageView v : fb_views) {
        if (Frames::IsSwapchainView(v)) {
            inputs.swapchain_hit = true;
            break;
        }
    }
    std::vector<Frames::FrameImage> view_images;
    view_images.reserve(fb_views.size());
    for (VkImageView v : fb_views) {
        view_images.push_back(Frames::LookupView(v, 0, VK_IMAGE_LAYOUT_UNDEFINED));
    }

    std::vector<Frames::FrameImage> dummy_sampled;
    std::vector<Frames::FrameImage> dummy_storage;
    uint32_t pass_count = 0;
    bool frame_had_hdr = false;
    Frames::QueryBoundResources(cmd, false, &dummy_sampled, &dummy_storage, &inputs.bound_uniforms,
                                &pass_count, &frame_had_hdr);

    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto rp_it = state.render_passes.find(info->renderPass);
        const RenderPassRecord* rp = rp_it != state.render_passes.end() ? &rp_it->second : nullptr;
        if (rp != nullptr) {
            inputs.pre_has_depth = rp->depth_index != VK_ATTACHMENT_UNUSED;
            inputs.rp_is_ui = rp->has_ui_pipeline && !rp->has_scene_pipeline;
            inputs.rp_is_shadow_only = rp->has_shadow_pipeline && !rp->has_depth_prepass_pipeline;
            for (uint32_t idx : rp->color_indices) {
                if (idx < view_images.size()) {
                    Frames::FrameImage img = view_images[idx];
                    if (img.format == VK_FORMAT_UNDEFINED && idx < rp->formats.size()) {
                        img.format = rp->formats[idx];
                    }
                    if (idx < rp->final_layouts.size()) {
                        img.layout = rp->final_layouts[idx];
                    }
                    inputs.color_targets.push_back(img);
                    if (idx == rp->color_indices[0] && idx < rp->load_ops.size() &&
                        rp->load_ops[idx] == VK_ATTACHMENT_LOAD_OP_CLEAR) {
                        inputs.color_load_clear = true;
                    }
                    if (idx < rp->load_ops.size() &&
                        rp->load_ops[idx] == VK_ATTACHMENT_LOAD_OP_LOAD) {
                        inputs.color_load_preserve = true;
                    }
                    if (IsSdrDisplayFormat(img.format)) {
                        inputs.color_is_sdr = true;
                    }
                    if (IsHdrFormat(static_cast<uint32_t>(img.format))) {
                        inputs.color_is_hdr = true;
                    }
                }
            }
            if (rp->depth_index != VK_ATTACHMENT_UNUSED && rp->depth_index < view_images.size()) {
                inputs.depth_target = view_images[rp->depth_index];
                if (inputs.depth_target.format == VK_FORMAT_UNDEFINED &&
                    rp->depth_index < rp->formats.size()) {
                    inputs.depth_target.format = rp->formats[rp->depth_index];
                }
                if (rp->depth_index < rp->final_layouts.size()) {
                    inputs.depth_target.layout = rp->final_layouts[rp->depth_index];
                }
                if (rp->depth_index < rp->load_ops.size() &&
                    rp->load_ops[rp->depth_index] == VK_ATTACHMENT_LOAD_OP_CLEAR) {
                    inputs.depth_load_clear = true;
                }
                inputs.has_depth = true;
            }
        } else {
            for (const Frames::FrameImage& img : view_images) {
                if (IsDepthFormat(static_cast<uint32_t>(img.format))) {
                    inputs.depth_target = img;
                    inputs.has_depth = true;
                    inputs.pre_has_depth = true;
                } else {
                    inputs.color_targets.push_back(img);
                    if (IsSdrDisplayFormat(img.format)) {
                        inputs.color_is_sdr = true;
                    }
                    if (IsHdrFormat(static_cast<uint32_t>(img.format))) {
                        inputs.color_is_hdr = true;
                    }
                }
            }
        }
    }

    const VkRect2D app_area = info->renderArea;
    EvaluateAndEnterPass(cmd, &info->renderArea, inputs);
    {
        GlobalState& state = State();
        std::unique_lock<std::mutex> cmd_guard;
        if (CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false); cs != nullptr) {
            cs->app_render_area = app_area;
            cs->entered_render_area = info->renderArea;
        }
    }
}

namespace {

VkPipeline ChooseHeapGraphicsPipelineLocked(const GlobalState& state, const CommandState& cs,
                                            const GraphicsPipelineRecord& rec,
                                            bool* out_need_create, bool* out_scaled_viewport,
                                            bool* out_post_upscale, float* out_sx, float* out_sy,
                                            bool* out_with_object_mv = nullptr,
                                            bool* out_with_mip_bias = nullptr,
                                            bool* out_with_reactive = nullptr,
                                            bool from_begin_pass = false) {
    *out_need_create = false;
    *out_scaled_viewport = false;
    *out_post_upscale = false;
    *out_sx = 0.0f;
    *out_sy = 0.0f;
    if (out_with_object_mv != nullptr) {
        *out_with_object_mv = false;
    }
    if (out_with_mip_bias != nullptr) {
        *out_with_mip_bias = false;
    }
    if (out_with_reactive != nullptr) {
        *out_with_reactive = false;
    }
    const VkDevice dev = cs.device != VK_NULL_HANDLE ? cs.device : rec.device;
    const bool vetoed = Verdict::Vetoed(dev) || DrsProfile::ForceOff();
    const auto ds_it =
        dev != VK_NULL_HANDLE ? state.device_frames.find(dev) : state.device_frames.end();
    const DeviceFrameState* ds = ds_it != state.device_frames.end() ? &ds_it->second : nullptr;
    const bool already_upscaled =
        cs.upscaled_in_cmd ||
        (ds != nullptr && ds->upscaled_in_current_frame && ds->upscaled_frame == ds->current_frame);
    const bool in_drs_window =
        !vetoed && !already_upscaled &&
        (cs.had_drs_scene || cs.ds_had_drs_scene_cached ||
         (ds != nullptr && ds->had_drs_scene_in_frame));
    if (!vetoed && !already_upscaled && cs.in_drs_pass) {
        DrsProjJitter::ObjectMvLayout omv_unused{};
        const bool has_obj_mv_layout =
            DrsPerf::PipeFast()
                ? (rec.obj_mv_state.load(std::memory_order_acquire) == 2u)
                : DrsProjJitter::GetObjectMvLayout(dev, rec.original, &omv_unused);
        const bool want_obj_mv =
            ObjectMvEnabled() && cs.pass_is_3d_scene && !rec.is_ui && !rec.is_shadow &&
            !cs.bound_pipe_depth_write_off && !cs.bound_pipe_depth_test_off && has_obj_mv_layout;
        if (want_obj_mv) {
            bool attempted = false;
            const VkPipeline var = rec.heap_scaled_obj_mv.Load(&attempted);
            if (attempted) {
                if (var != VK_NULL_HANDLE) {
                    return var;
                }
            } else {
                *out_need_create = true;
                *out_scaled_viewport = true;
                *out_post_upscale = false;
                if (out_with_object_mv != nullptr) {
                    *out_with_object_mv = true;
                }
                if (out_with_mip_bias != nullptr) {
                    *out_with_mip_bias = DrsMipBiasEnabled();
                }
                if (cs.pass_display_w != 0 && cs.pass_display_h != 0 && cs.pass_render_w != 0 &&
                    cs.pass_render_h != 0) {
                    *out_sx =
                        static_cast<float>(cs.pass_render_w) / static_cast<float>(cs.pass_display_w);
                    *out_sy =
                        static_cast<float>(cs.pass_render_h) / static_cast<float>(cs.pass_display_h);
                }
                return VK_NULL_HANDLE;
            }
        }
        const bool want_reactive =
            ReactiveMaskEnabled() && !rec.is_ui && !rec.is_shadow &&
            rec.blend0_on && rec.depth_write_off;
        if (want_reactive) {
            bool attempted = false;
            const VkPipeline var = rec.heap_scaled_reactive.Load(&attempted);
            if (attempted) {
                if (var != VK_NULL_HANDLE) {
                    return var;
                }
            } else {
                *out_need_create = true;
                *out_scaled_viewport = true;
                *out_post_upscale = false;
                if (out_with_reactive != nullptr) {
                    *out_with_reactive = true;
                }
                if (out_with_mip_bias != nullptr) {
                    *out_with_mip_bias = DrsMipBiasEnabled() &&
                                         !cs.bound_pipe_depth_test_off && !rec.depth_test_off;
                }
                if (cs.pass_display_w != 0 && cs.pass_display_h != 0 && cs.pass_render_w != 0 &&
                    cs.pass_render_h != 0) {
                    *out_sx =
                        static_cast<float>(cs.pass_render_w) / static_cast<float>(cs.pass_display_w);
                    *out_sy =
                        static_cast<float>(cs.pass_render_h) / static_cast<float>(cs.pass_display_h);
                }
                return VK_NULL_HANDLE;
            }
        }
        const bool want_mip_bias =
            DrsMipBiasEnabled() && cs.pass_is_3d_scene && !rec.is_ui && !rec.is_shadow &&
            !cs.bound_pipe_depth_test_off && !rec.depth_test_off;
        if (want_mip_bias) {
            bool attempted = false;
            const VkPipeline var = rec.heap_scaled_mip.Load(&attempted);
            if (attempted) {
                if (var != VK_NULL_HANDLE) {
                    return var;
                }
            } else {
                *out_need_create = true;
                *out_scaled_viewport = true;
                *out_post_upscale = false;
                if (out_with_mip_bias != nullptr) {
                    *out_with_mip_bias = true;
                }
                if (cs.pass_display_w != 0 && cs.pass_display_h != 0 && cs.pass_render_w != 0 &&
                    cs.pass_render_h != 0) {
                    *out_sx =
                        static_cast<float>(cs.pass_render_w) / static_cast<float>(cs.pass_display_w);
                    *out_sy =
                        static_cast<float>(cs.pass_render_h) / static_cast<float>(cs.pass_display_h);
                } else if (cs.scene_display_w != 0 && cs.scene_display_h != 0) {
                    float raw_sx = 1.0f, raw_sy = 1.0f, sx = 1.0f, sy = 1.0f;
                    uint32_t rw = 0, rh = 0, dw = 0, dh = 0;
                    ResolveExtentsLocked(state, cs.scene_display_w, cs.scene_display_h, &rw, &rh,
                                         &dw, &dh, &sx, &sy, &raw_sx, &raw_sy);
                    const uint32_t srw =
                        FramePipeline::Synthesized::ScaledEven(cs.scene_display_w, raw_sx);
                    const uint32_t srh =
                        FramePipeline::Synthesized::ScaledEven(cs.scene_display_h, raw_sy);
                    if (srw != 0 && srh != 0) {
                        *out_sx = static_cast<float>(srw) / static_cast<float>(cs.scene_display_w);
                        *out_sy = static_cast<float>(srh) / static_cast<float>(cs.scene_display_h);
                    }
                }
                return VK_NULL_HANDLE;
            }
        }
        if (from_begin_pass && !cs.graphics_bound_outside_pass) {
            const VkPipeline mip_var = rec.heap_scaled_mip.LoadVariant();
            if (mip_var != VK_NULL_HANDLE) {
                return mip_var;
            }
        }
        {
            bool attempted = false;
            const VkPipeline var = rec.heap_scaled.Load(&attempted);
            if (attempted) {
                return var != VK_NULL_HANDLE
                           ? var
                           : (rec.drs_viewport_only != VK_NULL_HANDLE ? rec.drs_viewport_only
                                                                      : rec.original);
            }
        }
        *out_need_create = true;
        *out_scaled_viewport = true;
        *out_post_upscale = false;
        if (cs.pass_display_w != 0 && cs.pass_display_h != 0 && cs.pass_render_w != 0 &&
            cs.pass_render_h != 0) {
            *out_sx = static_cast<float>(cs.pass_render_w) / static_cast<float>(cs.pass_display_w);
            *out_sy = static_cast<float>(cs.pass_render_h) / static_cast<float>(cs.pass_display_h);
        } else if (cs.scene_display_w != 0 && cs.scene_display_h != 0) {
            float raw_sx = 1.0f, raw_sy = 1.0f, sx = 1.0f, sy = 1.0f;
            uint32_t rw = 0, rh = 0, dw = 0, dh = 0;
            ResolveExtentsLocked(state, cs.scene_display_w, cs.scene_display_h, &rw, &rh, &dw, &dh,
                                 &sx, &sy, &raw_sx, &raw_sy);
            const uint32_t srw = FramePipeline::Synthesized::ScaledEven(cs.scene_display_w, raw_sx);
            const uint32_t srh = FramePipeline::Synthesized::ScaledEven(cs.scene_display_h, raw_sy);
            if (srw != 0 && srh != 0) {
                *out_sx = static_cast<float>(srw) / static_cast<float>(cs.scene_display_w);
                *out_sy = static_cast<float>(srh) / static_cast<float>(cs.scene_display_h);
            }
        }
        return VK_NULL_HANDLE;
    }
    if (!vetoed && in_drs_window && !cs.bound_pipe_skip_non_drs &&
        rec.has_sampled_image_bindings) {
        bool attempted = false;
        const VkPipeline var = rec.heap_unscaled.Load(&attempted);
        if (attempted) {
            return var != VK_NULL_HANDLE ? var : rec.original;
        }
        *out_need_create = true;
        *out_scaled_viewport = false;
        *out_post_upscale = false;
        return VK_NULL_HANDLE;
    }
    if (!vetoed && already_upscaled && !cs.bound_pipe_skip_non_drs &&
        rec.has_sampled_image_bindings) {
        bool attempted = false;
        const VkPipeline var = rec.heap_post.Load(&attempted);
        if (attempted) {
            return var != VK_NULL_HANDLE ? var : rec.original;
        }
        *out_need_create = true;
        *out_scaled_viewport = false;
        *out_post_upscale = true;
        return VK_NULL_HANDLE;
    }
    return rec.original;
}

void ComputeLayerJitterPushLocked(const GlobalState& state, VkDevice dev, const CommandState& cs,
                                  bool* out_should_sync, bool* out_active, float* out_jx_ndc,
                                  float* out_jy_ndc) {
    *out_should_sync = false;
    *out_active = false;
    *out_jx_ndc = 0.0f;
    *out_jy_ndc = 0.0f;
    if (dev == VK_NULL_HANDLE || !DrsHeap::HeapMode(dev) ||
        !FramePipeline::Synthesized::ConfiguredProjectionVsJitter()) {
        return;
    }
    *out_should_sync = true;
    if (DrsProfile::ForceOff() || !FramePipeline::Synthesized::ProjectionVsJitterInjection() ||
        !cs.in_drs_pass || !cs.pass_is_3d_scene || cs.jitter_suppressed ||
        cs.pass_render_w == 0 || cs.pass_render_h == 0 || cs.pass_display_w == 0) {
        return;
    }
    const auto ds_it = state.device_frames.find(dev);
    const DeviceFrameState* ds = ds_it != state.device_frames.end() ? &ds_it->second : nullptr;
    const uint64_t frame = cs.recorded_jitter_frame != 0
                               ? cs.recorded_jitter_frame
                               : (ds != nullptr ? ds->scene_jitter_index : 0);
    bool y_flipped =
        cs.viewport_y_flipped || (ds != nullptr && ds->viewport_y_flipped_in_frame);
    if (cs.app_viewport_neg_height) {
        y_flipped = true;
    } else if (!cs.app_viewports_with_count.empty()) {
        for (const VkViewport& vp : cs.app_viewports_with_count) {
            if (vp.height < 0.0f) {
                y_flipped = true;
                break;
            }
        }
    } else {
        for (size_t i = 0; i < cs.app_viewports.size() && i < cs.app_viewport_set.size(); ++i) {
            if (cs.app_viewport_set[i] && cs.app_viewports[i].height < 0.0f) {
                y_flipped = true;
                break;
            }
        }
    }
    const uint32_t phases =
        FramePipeline::Synthesized::JitterPhases(cs.pass_render_w, cs.pass_display_w);
    float jitter[2] = {0.0f, 0.0f};
    float prev_jitter[2] = {0.0f, 0.0f};
    FramePipeline::Synthesized::JitterPixels(frame, phases, jitter, prev_jitter);
    *out_active = true;
    *out_jx_ndc = 2.0f * jitter[0] / static_cast<float>(cs.pass_render_w);
    *out_jy_ndc =
        (y_flipped ? -2.0f : 2.0f) * jitter[1] / static_cast<float>(cs.pass_render_h);
}

} // namespace

VkPipeline ChooseHeapGraphicsPipelineFast(const CommandState& cs, const GraphicsPipelineRecord& rec,
                                          bool* out_need_create);

void AfterBeginRenderPass(VkCommandBuffer cmd) {
    if (!Active()) {
        return;
    }
    if (DrsPerf::CmdRecordFast() && DrsPerf::PipeFast()) {
        GlobalState& state = State();
        if (CommandState* cs = FastRecordingCommandState(state, cmd);
            cs != nullptr && cs->cached_heap_mode &&
            !FramePipeline::Synthesized::ConfiguredProjectionVsJitter()) {
            if (cs->bound_graphics == VK_NULL_HANDLE) {
                ApplyActiveViewportScissor(cmd);
                return;
            }
            const uint64_t pep = state.pipe_epoch.load(std::memory_order_acquire);
            if (const GraphicsPipelineRecord* rec =
                    LookupCmdPipeCache(*cs, cs->bound_graphics, pep);
                rec != nullptr && rec->is_descriptor_heap) {
                bool fast_need_create = false;
                VkPipeline chosen = ChooseHeapGraphicsPipelineFast(*cs, *rec, &fast_need_create);
                if (!fast_need_create) {
                    const bool had_outside = cs->graphics_bound_outside_pass;
                    cs->graphics_bound_outside_pass = false;
                    if (!had_outside && cs->in_drs_pass &&
                        chosen == rec->heap_scaled.LoadVariant()) {
                        const VkPipeline mip_var = rec->heap_scaled_mip.LoadVariant();
                        if (mip_var != VK_NULL_HANDLE) {
                            chosen = mip_var;
                        }
                    }
                    if (cs->cached_trace_enabled) {
                        SyncBoundPipelineDiag(*cs, rec);
                    }
                    if (!rec->has_dynamic_viewport && !rec->has_dynamic_viewport_with_count) {
                        cs->vp_sc_dirty = true;
                    }
                    if (!rec->has_dynamic_scissor && !rec->has_dynamic_scissor_with_count) {
                        cs->vp_sc_dirty = true;
                    }
                    cs->bound_pipe_skip_non_drs = rec->is_depth_only || rec->is_shadow;
                    cs->bound_pipe_has_sampled_images = rec->has_sampled_image_bindings;
                    CopyPipelinePushUbosToCommand(*cs, *rec, /*pipe_fast=*/true);
                    cs->bound_pipe_is_ui = rec->is_ui;
                    cs->bound_pipe_depth_test_off = rec->depth_test_off;
                    cs->bound_pipe_depth_write_off = rec->depth_write_off;
                    cs->bound_pipe_blend0_on = rec->blend0_on;
                    cs->bound_pipe_fs_hash = rec->fs_hash;
                    const VkPipeline obj_mv_var = rec->heap_scaled_obj_mv.LoadVariant();
                    if (obj_mv_var != VK_NULL_HANDLE && chosen == obj_mv_var) {
                        cs->obj_mv_wrote_in_cb = true;
                    }
                    if (chosen != VK_NULL_HANDLE &&
                        (chosen != cs->active_hw_graphics || had_outside)) {
                        cs->active_hw_graphics = chosen;
                        const DeviceData& d = Device(cmd);
                        if (d.cmd_bind_pipeline != nullptr) {
                            d.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, chosen);
                        }
                    }
                    ApplyActiveViewportScissor(cmd);
                    return;
                }
            }
        }
    }
    VkPipeline to_bind = VK_NULL_HANDLE;
    VkPipeline create_app_pipe = VK_NULL_HANDLE;
    bool need_create = false;
    bool create_scaled_vp = false;
    bool create_post_upscale = false;
    bool create_with_object_mv = false;
    bool create_with_mip_bias = false;
    bool create_with_reactive = false;
    float create_sx = 0.0f;
    float create_sy = 0.0f;
    bool had_outside_bind = false;
    bool sync_layer_jitter = false;
    bool layer_jitter_active = false;
    float layer_jx_ndc = 0.0f;
    float layer_jy_ndc = 0.0f;
    {
        GlobalState& state = State();
        std::shared_lock guard{state.mutex};
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
        if (cs == nullptr) {
            return;
        }
        const VkDevice dev = cs->device != VK_NULL_HANDLE ? cs->device : Device(cmd).device;
        ComputeLayerJitterPushLocked(state, dev, *cs, &sync_layer_jitter, &layer_jitter_active,
                                     &layer_jx_ndc, &layer_jy_ndc);
        const bool heap_mode = DrsHeap::HeapMode(dev);
        if ((cs->graphics_bound_outside_pass || heap_mode) && cs->bound_graphics != VK_NULL_HANDLE) {
            had_outside_bind = cs->graphics_bound_outside_pass;
            cs->graphics_bound_outside_pass = false;
            const auto pit = state.graphics_pipelines.find(cs->bound_graphics);
            if (pit != state.graphics_pipelines.end()) {
                if (TraceEnabled()) {
                    SyncBoundPipelineDiag(*cs, &pit->second);
                }
                const bool has_dyn_vp = pit->second.has_dynamic_viewport ||
                                        pit->second.has_dynamic_viewport_with_count;
                const bool has_dyn_sc = pit->second.has_dynamic_scissor ||
                                        pit->second.has_dynamic_scissor_with_count;
                if (!(has_dyn_vp && has_dyn_sc)) {
                    cs->vp_sc_dirty = true;
                }
                cs->bound_pipe_skip_non_drs =
                    pit->second.is_depth_only || pit->second.is_shadow;
                if (DrsPerf::PipeFast()) {
                    const uint64_t pep = state.pipe_epoch.load(std::memory_order_acquire);
                    StoreCmdPipeCache(*cs, pit->first, &pit->second, pep);
                }
                cs->bound_pipe_has_sampled_images = pit->second.has_sampled_image_bindings;
                CopyPipelinePushUbosToCommand(*cs, pit->second, DrsPerf::PipeFast());
                cs->bound_pipe_is_ui = pit->second.is_ui;
                cs->bound_pipe_depth_test_off = pit->second.depth_test_off;
                cs->bound_pipe_depth_write_off = pit->second.depth_write_off;
                cs->bound_pipe_blend0_on = pit->second.blend0_on;
                cs->bound_pipe_fs_hash = pit->second.fs_hash;
                if (heap_mode && pit->second.is_descriptor_heap) {
                    to_bind = ChooseHeapGraphicsPipelineLocked(
                        state, *cs, pit->second, &need_create, &create_scaled_vp,
                        &create_post_upscale, &create_sx, &create_sy, &create_with_object_mv,
                        &create_with_mip_bias, &create_with_reactive, true);
                    if (need_create) {
                        create_app_pipe = cs->bound_graphics;
                    } else if (to_bind == cs->active_hw_graphics) {
                        to_bind = VK_NULL_HANDLE;
                    } else {
                        cs->active_hw_graphics = to_bind;
                    }
                    const VkPipeline obj_mv_var = pit->second.heap_scaled_obj_mv.LoadVariant();
                    if (!need_create && obj_mv_var != VK_NULL_HANDLE &&
                        cs->active_hw_graphics == obj_mv_var) {
                        cs->obj_mv_wrote_in_cb = true;
                    }
                } else {
                    if (cs->in_drs_pass) {
                        to_bind = pit->second.last_scaled_variant != VK_NULL_HANDLE
                                      ? pit->second.last_scaled_variant
                                      : (pit->second.drs_viewport_only != VK_NULL_HANDLE
                                             ? pit->second.drs_viewport_only
                                             : pit->second.original);
                    } else {
                        to_bind = pit->second.original;
                    }
                    if (to_bind == cs->active_hw_graphics) {
                        to_bind = VK_NULL_HANDLE;
                    } else {
                        cs->active_hw_graphics = to_bind;
                    }
                }
            } else {
                if (TraceEnabled()) {
                    SyncBoundPipelineDiag(*cs, nullptr);
                }
                cs->bound_pipe_is_ui = false;
                cs->bound_pipe_depth_test_off = false;
                cs->bound_pipe_depth_write_off = false;
                cs->bound_pipe_blend0_on = false;
                cs->bound_pipe_has_push_ubos = false;
                cs->bound_pipe_push_ubos.clear();
                cs->bound_pipe_fs_hash = 0;
                cs->vp_sc_dirty = true;
            }
        }
    }
    if (sync_layer_jitter) {
        DrsHeap::SetLayerJitterPush(cmd, layer_jitter_active, layer_jx_ndc, layer_jy_ndc,
                                    !DrsProfile::ForceOff());
    }
    if (need_create && create_app_pipe != VK_NULL_HANDLE) {
        const VkPipeline variant = GetOrCreateHeapGraphicsVariant(
            create_app_pipe, create_scaled_vp, create_post_upscale, create_sx, create_sy,
            create_with_object_mv, create_with_mip_bias, create_with_reactive);
        GlobalState& state = State();
        std::shared_lock guard{state.mutex};
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
        if (cs != nullptr && cs->bound_graphics == create_app_pipe) {
            const auto pit = state.graphics_pipelines.find(create_app_pipe);
            if (pit != state.graphics_pipelines.end()) {
                VkPipeline desired = variant;
                if (desired == VK_NULL_HANDLE) {
                    desired = create_scaled_vp && pit->second.drs_viewport_only != VK_NULL_HANDLE
                                  ? pit->second.drs_viewport_only
                                  : pit->second.original;
                }
                const VkPipeline obj_mv_var = pit->second.heap_scaled_obj_mv.LoadVariant();
                if (obj_mv_var != VK_NULL_HANDLE && desired == obj_mv_var) {
                    cs->obj_mv_wrote_in_cb = true;
                }
                if (desired != VK_NULL_HANDLE && desired != cs->active_hw_graphics) {
                    cs->active_hw_graphics = desired;
                    to_bind = desired;
                }
            }
        }
    }
    if (to_bind != VK_NULL_HANDLE && Device(cmd).cmd_bind_pipeline != nullptr) {
        Device(cmd).cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, to_bind);
    }
    if (had_outside_bind || to_bind != VK_NULL_HANDLE) {
        ApplyActiveViewportScissor(cmd);
    }
}

void SyncLayerJitterPush(VkCommandBuffer cmd) {
    bool sync_layer_jitter = false;
    bool layer_jitter_active = false;
    float layer_jx_ndc = 0.0f;
    float layer_jy_ndc = 0.0f;
    {
        GlobalState& state = State();
        std::shared_lock guard{state.mutex};
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
        if (cs == nullptr) {
            return;
        }
        const VkDevice dev = cs->device != VK_NULL_HANDLE ? cs->device : Device(cmd).device;
        ComputeLayerJitterPushLocked(state, dev, *cs, &sync_layer_jitter, &layer_jitter_active,
                                     &layer_jx_ndc, &layer_jy_ndc);
    }
    if (sync_layer_jitter) {
        DrsHeap::SetLayerJitterPush(cmd, layer_jitter_active, layer_jx_ndc, layer_jy_ndc,
                                    !DrsProfile::ForceOff());
    }
}

void EndRenderPass(VkCommandBuffer cmd) {
    if (!Active()) {
        return;
    }
    VkRenderPass rp_handle = VK_NULL_HANDLE;
    VkFramebuffer fb_handle = VK_NULL_HANDLE;
    VkDevice pass_dev = VK_NULL_HANDLE;
    uint64_t pass_rec_frame = 0;
    Frames::FrameImage pass_depth{};
    uint32_t pass_depth_writes = 0;
    uint32_t pass_scene_color_writes = 0;
    bool pass_saw_transparent = false;
    VkImage pass_color0_img = VK_NULL_HANDLE;
    bool pass_color0_clear = false;
    bool pass_has_draws = false;
    std::vector<DrsProjJitter::DrawUboRef> pass_proj_refs;
    {
        GlobalState& state = State();
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
        if (cs != nullptr) {
            rp_handle = cs->current_render_pass;
            fb_handle = cs->current_framebuffer;
            if (cs->in_pass) {
                pass_dev = cs->device;
                pass_rec_frame = cs->recorded_frame;
                pass_color0_img = cs->current_pass_color0.image;
                pass_color0_clear = cs->current_pass_color_load_clear;
                pass_has_draws = cs->current_pass_has_draws;
                if (cs->current_pass_depth_eligible) {
                    pass_depth = cs->current_pass_depth;
                    pass_depth_writes = cs->current_pass_depth_writes;
                }
                if (cs->in_drs_pass) {
                    pass_scene_color_writes = cs->current_pass_scene_color_writes;
                    pass_saw_transparent = cs->saw_transparent_drs_draws;
                    pass_proj_refs = cs->proj_jitter_refs;
                }
            }
            EndPassCommonLocked(cmd, *cs);
            cs->current_render_pass = VK_NULL_HANDLE;
            cs->current_framebuffer = VK_NULL_HANDLE;
        }
    }
    if ((pass_depth_writes > 0 || pass_scene_color_writes > 0 || pass_saw_transparent ||
         !pass_proj_refs.empty() || pass_color0_img != VK_NULL_HANDLE) &&
        pass_dev != VK_NULL_HANDLE) {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        DeviceFrameState& ds = FrameStateForLocked(state, pass_dev);
        if (pass_rec_frame == 0 || pass_rec_frame == ds.current_frame) {
            if (pass_color0_img != VK_NULL_HANDLE) {
                if (!pass_has_draws && pass_color0_clear) {
                    ds.cleared_no_draw_images.insert(pass_color0_img);
                } else if (pass_has_draws) {
                    ds.cleared_no_draw_images.erase(pass_color0_img);
                }
            }
            if (pass_depth_writes > 0 && pass_depth.image != VK_NULL_HANDLE) {
                MergeDepthCandidate(ds.recorded_drs_depth_candidates, pass_depth, pass_depth_writes,
                                    ds.diag_pass_total);
            }
            ds.recorded_scene_color_writes += pass_scene_color_writes;
            if (pass_saw_transparent) {
                ds.saw_transparent_drs_draws = true;
            }
            for (const DrsProjJitter::DrawUboRef& r : pass_proj_refs) {
                if (ds.recorded_proj_jitter_refs.size() >= 64) {
                    break;
                }
                ds.recorded_proj_jitter_refs.push_back(r);
            }
        }
    }
    if (rp_handle != VK_NULL_HANDLE && fb_handle != VK_NULL_HANDLE) {
        const std::vector<VkImageView> views = Frames::LookupFramebuffer(fb_handle);
        std::vector<Frames::FrameImage> imgs;
        imgs.reserve(views.size());
        for (VkImageView v : views) {
            imgs.push_back(Frames::LookupView(v, 0, VK_IMAGE_LAYOUT_UNDEFINED));
        }
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto rp_it = state.render_passes.find(rp_handle);
        if (rp_it != state.render_passes.end()) {
            for (size_t i = 0; i < imgs.size() && i < rp_it->second.final_layouts.size(); ++i) {
                if (imgs[i].image != VK_NULL_HANDLE &&
                    rp_it->second.final_layouts[i] != VK_IMAGE_LAYOUT_UNDEFINED) {
                    state.image_layouts[imgs[i].image] = rp_it->second.final_layouts[i];
                }
            }
        }
    }
    if (pass_depth_writes >= kMinDepthSnapshotDraws) {
        MaybeSnapshotPassDepthEnd(cmd, pass_dev, pass_rec_frame, pass_depth, pass_depth_writes);
    }
}

void BeginRendering(VkCommandBuffer cmd, VkRenderingInfo* info) {
    if (!Active() || info == nullptr) {
        return;
    }
    CommandState* cs_pre =
        DrsPerf::CmdRecordFast() ? FastRecordingCommandState(State(), cmd) : nullptr;
    PassEntryInputs local_inputs;
    PassEntryInputs& inputs = cs_pre != nullptr ? cs_pre->scratch_pass_inputs : local_inputs;
    inputs.color_targets.clear();
    inputs.bound_uniforms.clear();
    inputs.depth_target = Frames::FrameImage{};
    inputs.render_pass = VK_NULL_HANDLE;
    inputs.framebuffer = VK_NULL_HANDLE;
    inputs.has_depth = false;
    inputs.pre_has_depth = false;
    inputs.swapchain_hit = false;
    inputs.color_load_preserve = false;
    inputs.color_load_clear = false;
    inputs.depth_load_clear = false;
    inputs.color_is_sdr = false;
    inputs.color_is_hdr = false;
    inputs.rp_is_ui = false;
    inputs.rp_is_shadow_only = false;
    inputs.update_image_layouts = true;
    for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
        const VkRenderingAttachmentInfo& att = info->pColorAttachments[i];
        if (att.imageView == VK_NULL_HANDLE) {
            continue;
        }
        Frames::FrameImage img{};
        if (DrsPerf::FramesSkipUnused()) {
            bool is_swap = false;
            img = Frames::LookupViewAndSwapchain(att.imageView, 0, att.imageLayout, &is_swap);
            if (is_swap) {
                inputs.swapchain_hit = true;
            }
        } else {
            if (Frames::IsSwapchainView(att.imageView)) {
                inputs.swapchain_hit = true;
            }
            img = Frames::LookupView(att.imageView, 0, att.imageLayout);
        }
        inputs.color_targets.push_back(img);
        if (att.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) {
            inputs.color_load_preserve = true;
        }
        if (IsSdrDisplayFormat(img.format)) {
            inputs.color_is_sdr = true;
        }
        if (IsHdrFormat(static_cast<uint32_t>(img.format))) {
            inputs.color_is_hdr = true;
        }
    }
    if (info->colorAttachmentCount > 0 && info->pColorAttachments[0].imageView != VK_NULL_HANDLE &&
        info->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
        inputs.color_load_clear = true;
    }
    const VkRenderingAttachmentInfo* depth_att = info->pDepthAttachment;
    if (depth_att == nullptr || depth_att->imageView == VK_NULL_HANDLE) {
        depth_att = info->pStencilAttachment;
    }
    if (depth_att != nullptr && depth_att->imageView != VK_NULL_HANDLE) {
        inputs.depth_target = Frames::LookupView(depth_att->imageView, 0, depth_att->imageLayout);
        inputs.has_depth = true;
        inputs.pre_has_depth = true;
        inputs.depth_load_clear = (depth_att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
    }

    {
        GlobalState& state = State();
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = DrsPerf::CmdRecordFast() ? FastRecordingCommandState(state, cmd) : nullptr;
        if (cs == nullptr) {
            cs = LockCommandState(state, cmd, &cmd_guard, true);
        }
        cs->in_dynamic_rendering = true;
        cs->has_saved_rendering_info = true;
        cs->saved_rendering_flags = info->flags;
        cs->saved_render_area = info->renderArea;
        cs->saved_layer_count = info->layerCount;
        cs->saved_view_mask = info->viewMask;
        cs->saved_color_attachments.assign(info->pColorAttachments,
                                           info->pColorAttachments + info->colorAttachmentCount);
        for (VkRenderingAttachmentInfo& att : cs->saved_color_attachments) {
            att.pNext = nullptr;
        }
        cs->saved_has_depth_attachment =
            info->pDepthAttachment != nullptr && info->pDepthAttachment->imageView != VK_NULL_HANDLE;
        if (cs->saved_has_depth_attachment) {
            cs->saved_depth_attachment = *info->pDepthAttachment;
            cs->saved_depth_attachment.pNext = nullptr;
        }
        cs->saved_has_stencil_attachment = info->pStencilAttachment != nullptr &&
                                           info->pStencilAttachment->imageView != VK_NULL_HANDLE;
        if (cs->saved_has_stencil_attachment) {
            cs->saved_stencil_attachment = *info->pStencilAttachment;
            cs->saved_stencil_attachment.pNext = nullptr;
        }
    }

    const VkRect2D app_area = info->renderArea;
    EvaluateAndEnterPass(cmd, &info->renderArea, inputs);
    {
        GlobalState& state = State();
        if (CommandState* cs_fast =
                DrsPerf::CmdRecordFast() ? FastRecordingCommandState(state, cmd) : nullptr;
            cs_fast != nullptr) {
            cs_fast->app_render_area = app_area;
            cs_fast->entered_render_area = info->renderArea;
        } else {
            std::unique_lock<std::mutex> cmd_guard;
            if (CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false); cs != nullptr) {
                cs->app_render_area = app_area;
                cs->entered_render_area = info->renderArea;
            }
        }
    }
}

void AfterBeginRendering(VkCommandBuffer cmd) { AfterBeginRenderPass(cmd); }

void EndRendering(VkCommandBuffer cmd) {
    if (!Active()) {
        return;
    }
    VkDevice pass_dev = VK_NULL_HANDLE;
    uint64_t pass_rec_frame = 0;
    Frames::FrameImage pass_depth{};
    uint32_t pass_depth_writes = 0;
    uint32_t pass_scene_color_writes = 0;
    bool pass_saw_transparent = false;
    VkImage pass_color0_img = VK_NULL_HANDLE;
    bool pass_color0_clear = false;
    bool pass_has_draws = false;
    GlobalState& state = State();
    CommandState* cs_fast_end =
        DrsPerf::CmdRecordFast() ? FastRecordingCommandState(state, cmd) : nullptr;
    std::vector<DrsProjJitter::DrawUboRef> local_pass_proj_refs;
    auto& pass_proj_refs =
        cs_fast_end != nullptr ? cs_fast_end->scratch_pass_proj_refs : local_pass_proj_refs;
    pass_proj_refs.clear();
    {
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = cs_fast_end;
        if (cs == nullptr) {
            cs = LockCommandState(state, cmd, &cmd_guard, false);
        }
        if (cs != nullptr) {
            if (cs->in_pass) {
                pass_dev = cs->device;
                pass_rec_frame = cs->recorded_frame;
                pass_color0_img = cs->current_pass_color0.image;
                pass_color0_clear = cs->current_pass_color_load_clear;
                pass_has_draws = cs->current_pass_has_draws;
                if (cs->current_pass_depth_eligible) {
                    pass_depth = cs->current_pass_depth;
                    pass_depth_writes = cs->current_pass_depth_writes;
                }
                if (cs->in_drs_pass) {
                    pass_scene_color_writes = cs->current_pass_scene_color_writes;
                    pass_saw_transparent = cs->saw_transparent_drs_draws;
                    if (!cs->proj_jitter_refs.empty()) {
                        pass_proj_refs.assign(cs->proj_jitter_refs.begin(),
                                              cs->proj_jitter_refs.end());
                    }
                }
            }
            EndPassCommonLocked(cmd, *cs);
        }
    }
    if ((pass_depth_writes > 0 || pass_scene_color_writes > 0 || pass_saw_transparent ||
         !pass_proj_refs.empty() || pass_color0_img != VK_NULL_HANDLE) &&
        pass_dev != VK_NULL_HANDLE) {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        DeviceFrameState& ds = FrameStateForLocked(state, pass_dev);
        if (pass_rec_frame == 0 || pass_rec_frame == ds.current_frame) {
            if (pass_color0_img != VK_NULL_HANDLE) {
                if (!pass_has_draws && pass_color0_clear) {
                    ds.cleared_no_draw_images.insert(pass_color0_img);
                } else if (pass_has_draws) {
                    ds.cleared_no_draw_images.erase(pass_color0_img);
                }
            }
            if (pass_depth_writes > 0 && pass_depth.image != VK_NULL_HANDLE) {
                MergeDepthCandidate(ds.recorded_drs_depth_candidates, pass_depth, pass_depth_writes,
                                    ds.diag_pass_total);
            }
            ds.recorded_scene_color_writes += pass_scene_color_writes;
            if (pass_saw_transparent) {
                ds.saw_transparent_drs_draws = true;
            }
            for (const DrsProjJitter::DrawUboRef& r : pass_proj_refs) {
                if (ds.recorded_proj_jitter_refs.size() >= 64) {
                    break;
                }
                ds.recorded_proj_jitter_refs.push_back(r);
            }
        }
    }
    if (pass_depth_writes >= kMinDepthSnapshotDraws) {
        MaybeSnapshotPassDepthEnd(cmd, pass_dev, pass_rec_frame, pass_depth, pass_depth_writes);
    }
}

namespace {

bool HasDepthWritesInFrameLocked(const DeviceFrameState& ds, const CommandState* cs,
                                 VkImage image) {
    if (image == VK_NULL_HANDLE) {
        return false;
    }
    for (const DepthCandidate& c : ds.drs_depth_candidates) {
        if (c.image.image == image && c.depth_writes > 0) {
            return true;
        }
    }
    for (const DepthCandidate& c : ds.recorded_drs_depth_candidates) {
        if (c.image.image == image && c.depth_writes > 0) {
            return true;
        }
    }
    if (cs != nullptr) {
        for (const DepthCandidate& c : cs->drs_depth_candidates) {
            if (c.image.image == image && c.depth_writes > 0) {
                return true;
            }
        }
        if (cs->in_drs_pass && cs->current_pass_depth.image == image &&
            cs->current_pass_depth_writes > 0) {
            return true;
        }
    }
    return false;
}

} // namespace

void OnClearAttachments(VkCommandBuffer cmd, uint32_t attachment_count,
                        const VkClearAttachment* attachments, uint32_t rect_count,
                        const VkClearRect* rects, std::vector<VkClearRect>* out_clamped_rects) {
    if (!Active()) {
        return;
    }
    bool clears_depth = false;
    if (attachment_count > 0 && attachments != nullptr) {
        for (uint32_t i = 0; i < attachment_count; ++i) {
            if ((attachments[i].aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0) {
                clears_depth = true;
                break;
            }
        }
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    std::unique_lock<std::mutex> cmd_guard;
    const CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
    if (cs == nullptr || !cs->in_pass) {
        return;
    }
    if (cs->in_drs_pass && cs->pass_render_w > 0 && cs->pass_render_h > 0 && rect_count > 0 &&
        rects != nullptr && out_clamped_rects != nullptr) {
        const VkDevice dev = cs->device != VK_NULL_HANDLE ? cs->device : Device(cmd).device;
        const auto ds_it =
            dev != VK_NULL_HANDLE ? state.device_frames.find(dev) : state.device_frames.end();
        const DeviceFrameState* ds =
            ds_it != state.device_frames.end() ? &ds_it->second : nullptr;
        bool has_drs_attachment = false;
        if (attachment_count > 0 && attachments != nullptr) {
            for (uint32_t i = 0; i < attachment_count; ++i) {
                if ((attachments[i].aspectMask &
                     (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0 &&
                    cs->current_pass_depth.image != VK_NULL_HANDLE &&
                    IsDrsImage(*cs, ds, cs->current_pass_depth.image)) {
                    has_drs_attachment = true;
                    break;
                }
                if ((attachments[i].aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0) {
                    if (attachments[i].colorAttachment == 0 &&
                        cs->current_pass_color0.image != VK_NULL_HANDLE) {
                        if (IsDrsImage(*cs, ds, cs->current_pass_color0.image)) {
                            has_drs_attachment = true;
                            break;
                        }
                    } else {
                        for (VkImage img : cs->current_pass_attachments) {
                            if (IsDrsImage(*cs, ds, img)) {
                                has_drs_attachment = true;
                                break;
                            }
                        }
                        if (has_drs_attachment) {
                            break;
                        }
                    }
                }
            }
        }
        // Only a pass the layer really shrank needs its clear rects mapped; HUD/post passes that are
        // DRS-tracked but begun at full size must keep the game's rects (Metaphor HUD garbage).
        const bool layer_shrank_pass =
            cs->entered_render_area.extent.width != 0 &&
            (cs->entered_render_area.extent.width < cs->app_render_area.extent.width ||
             cs->entered_render_area.extent.height < cs->app_render_area.extent.height);
        has_drs_attachment = has_drs_attachment && layer_shrank_pass;
        bool exceeds_render = false;
        if (has_drs_attachment) {
            for (uint32_t i = 0; i < rect_count; ++i) {
                const VkRect2D& r = rects[i].rect;
                if (r.offset.x < 0 || r.offset.y < 0 ||
                    static_cast<int64_t>(r.offset.x) + r.extent.width > cs->pass_render_w ||
                    static_cast<int64_t>(r.offset.y) + r.extent.height > cs->pass_render_h) {
                    exceeds_render = true;
                    break;
                }
            }
        }
        if (has_drs_attachment && exceeds_render) {
            const uint32_t dw = cs->pass_display_w != 0 ? cs->pass_display_w : cs->pass_render_w;
            const uint32_t dh = cs->pass_display_h != 0 ? cs->pass_display_h : cs->pass_render_h;
            const float sx = static_cast<float>(cs->pass_render_w) / static_cast<float>(dw);
            const float sy = static_cast<float>(cs->pass_render_h) / static_cast<float>(dh);
            out_clamped_rects->assign(rects, rects + rect_count);
            for (VkClearRect& cr : *out_clamped_rects) {
                cr.rect =
                    ScaleRect(cr.rect, sx, sy, cs->pass_render_w, cs->pass_render_h, dw, dh);
            }
        }
    }
    if (!clears_depth || cs->current_pass_depth.image == VK_NULL_HANDLE) {
        return;
    }
    const VkDevice dev = cs->device != VK_NULL_HANDLE ? cs->device : Device(cmd).device;
    if (dev == VK_NULL_HANDLE) {
        return;
    }
    DeviceFrameState& ds = FrameStateForLocked(state, dev);
    if (cs->recorded_frame != 0 && cs->recorded_frame != ds.current_frame) {
        return;
    }
    const VkImage img = cs->current_pass_depth.image;
    DeviceFrameState::DepthClearStats& st = ds.depth_clear_stats[img];
    ++st.clears_attach;
    if (HasDepthWritesInFrameLocked(ds, cs, img)) {
        st.cleared_after_writes = true;
    }
}

void OnClearDepthStencilImage(VkCommandBuffer cmd, VkImage image, uint32_t range_count,
                              const VkImageSubresourceRange* ranges) {
    if (!Active() || image == VK_NULL_HANDLE) {
        return;
    }
    if (range_count > 0 && ranges != nullptr) {
        bool clears_depth = false;
        for (uint32_t i = 0; i < range_count; ++i) {
            if ((ranges[i].aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0) {
                clears_depth = true;
                break;
            }
        }
        if (!clears_depth) {
            return;
        }
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    std::unique_lock<std::mutex> cmd_guard;
    const CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
    const VkDevice dev =
        (cs != nullptr && cs->device != VK_NULL_HANDLE) ? cs->device : Device(cmd).device;
    if (dev == VK_NULL_HANDLE) {
        return;
    }
    DeviceFrameState& ds = FrameStateForLocked(state, dev);
    if (cs != nullptr && cs->recorded_frame != 0 && cs->recorded_frame != ds.current_frame) {
        return;
    }
    DeviceFrameState::DepthClearStats& st = ds.depth_clear_stats[image];
    ++st.clears_image;
    if (HasDepthWritesInFrameLocked(ds, cs, image)) {
        st.cleared_after_writes = true;
    }
}

VkPipeline ChooseHeapGraphicsPipelineFast(const CommandState& cs, const GraphicsPipelineRecord& rec,
                                          bool* out_need_create) {
    *out_need_create = false;
    const bool vetoed = cs.cached_vetoed || cs.cached_force_off;
    const bool already_upscaled = cs.upscaled_in_cmd || cs.cached_upscaled_in_frame;
    const bool in_drs_window =
        !vetoed && !already_upscaled && (cs.had_drs_scene || cs.ds_had_drs_scene_cached);
    if (!vetoed && !already_upscaled && cs.in_drs_pass) {
        const bool want_obj_mv =
            cs.cached_obj_mv_enabled && cs.pass_is_3d_scene && !rec.is_ui && !rec.is_shadow &&
            !rec.depth_write_off && !rec.depth_test_off &&
            rec.obj_mv_state.load(std::memory_order_acquire) == 2u;
        if (want_obj_mv) {
            bool attempted = false;
            const VkPipeline var = rec.heap_scaled_obj_mv.Load(&attempted);
            if (!attempted) {
                *out_need_create = true;
                return VK_NULL_HANDLE;
            }
            if (var != VK_NULL_HANDLE) {
                return var;
            }
        }
        const bool want_reactive =
            cs.cached_reactive_enabled && !rec.is_ui && !rec.is_shadow &&
            rec.blend0_on && rec.depth_write_off;
        if (want_reactive) {
            bool attempted = false;
            const VkPipeline var = rec.heap_scaled_reactive.Load(&attempted);
            if (!attempted) {
                *out_need_create = true;
                return VK_NULL_HANDLE;
            }
            if (var != VK_NULL_HANDLE) {
                return var;
            }
        }
        const bool want_mip_bias =
            cs.cached_mip_bias_enabled && cs.pass_is_3d_scene && !rec.is_ui && !rec.is_shadow &&
            !rec.depth_test_off;
        if (want_mip_bias) {
            bool attempted = false;
            const VkPipeline var = rec.heap_scaled_mip.Load(&attempted);
            if (!attempted) {
                *out_need_create = true;
                return VK_NULL_HANDLE;
            }
            if (var != VK_NULL_HANDLE) {
                return var;
            }
        }
        {
            bool attempted = false;
            const VkPipeline var = rec.heap_scaled.Load(&attempted);
            if (!attempted) {
                *out_need_create = true;
                return VK_NULL_HANDLE;
            }
            if (var != VK_NULL_HANDLE) {
                return var;
            }
        }
        return rec.drs_viewport_only != VK_NULL_HANDLE ? rec.drs_viewport_only : rec.original;
    }
    if (!vetoed && already_upscaled && !cs.in_drs_pass) {
        if (!rec.has_sampled_image_bindings) {
            return rec.original;
        }
        bool attempted = false;
        const VkPipeline var = rec.heap_post.Load(&attempted);
        if (!attempted) {
            *out_need_create = true;
            return VK_NULL_HANDLE;
        }
        return var != VK_NULL_HANDLE ? var : rec.original;
    }
    if (in_drs_window && !cs.in_drs_pass) {
        if (rec.is_depth_only || rec.is_shadow || !rec.has_sampled_image_bindings) {
            return rec.original;
        }
        bool attempted = false;
        const VkPipeline var = rec.heap_unscaled.Load(&attempted);
        if (!attempted) {
            *out_need_create = true;
            return VK_NULL_HANDLE;
        }
        return var != VK_NULL_HANDLE ? var : rec.original;
    }
    return rec.original;
}

VkPipeline OnBindPipelineFast(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline,
                              bool* out_need_after_bind) {
    if (pipeline == VK_NULL_HANDLE) {
        if (out_need_after_bind != nullptr) {
            *out_need_after_bind = false;
        }
        return pipeline;
    }
    GlobalState& state = State();
    const bool cmd_fast = DrsPerf::CmdRecordFast();
    const bool pipe_fast = DrsPerf::PipeFast();
    if (cmd_fast && pipe_fast) {
        if (CommandState* cs = FastRecordingCommandState(state, cmd); cs != nullptr) {
            if (point == VK_PIPELINE_BIND_POINT_COMPUTE) {
                cs->bound_compute = pipeline;
                if (out_need_after_bind != nullptr) {
                    *out_need_after_bind = false;
                }
                return pipeline;
            }
            if (point != VK_PIPELINE_BIND_POINT_GRAPHICS) {
                if (out_need_after_bind != nullptr) {
                    *out_need_after_bind = false;
                }
                return pipeline;
            }
            const uint64_t pep = state.pipe_epoch.load(std::memory_order_acquire);
            const GraphicsPipelineRecord* rec_ptr = LookupCmdPipeCache(*cs, pipeline, pep);
            if (rec_ptr != nullptr && rec_ptr->is_descriptor_heap && cs->cached_heap_mode) {
                const GraphicsPipelineRecord& rec = *rec_ptr;
                bool fast_need_create = false;
                const VkPipeline chosen =
                    ChooseHeapGraphicsPipelineFast(*cs, rec, &fast_need_create);
                if (!fast_need_create) {
                    cs->bound_graphics = pipeline;
                    cs->mask_cache_valid = false;
                    cs->graphics_bound_outside_pass = !cs->in_pass;
                    if (cs->cached_trace_enabled) {
                        SyncBoundPipelineDiag(*cs, &rec);
                    }
                    const bool has_dyn_vp =
                        rec.has_dynamic_viewport || rec.has_dynamic_viewport_with_count;
                    const bool has_dyn_sc =
                        rec.has_dynamic_scissor || rec.has_dynamic_scissor_with_count;
                    if (!(has_dyn_vp && has_dyn_sc)) {
                        cs->vp_sc_dirty = true;
                    }
                    cs->bound_pipe_skip_non_drs = rec.is_depth_only || rec.is_shadow;
                    cs->bound_pipe_has_sampled_images = rec.has_sampled_image_bindings;
                    CopyPipelinePushUbosToCommand(*cs, rec, /*pipe_fast=*/true);
                    cs->bound_pipe_is_ui = rec.is_ui;
                    cs->bound_pipe_depth_test_off = rec.depth_test_off;
                    cs->bound_pipe_depth_write_off = rec.depth_write_off;
                    cs->bound_pipe_blend0_on = rec.blend0_on;
                    cs->bound_pipe_fs_hash = rec.fs_hash;
                    cs->active_hw_graphics = chosen;
                    const VkPipeline obj_mv_var = rec.heap_scaled_obj_mv.LoadVariant();
                    if (obj_mv_var != VK_NULL_HANDLE && chosen == obj_mv_var) {
                        cs->obj_mv_wrote_in_cb = true;
                    }
                    if (out_need_after_bind != nullptr) {
                        *out_need_after_bind = cs->vp_sc_dirty;
                    }
                    return chosen;
                }
            }
        }
    }
    if (out_need_after_bind != nullptr) {
        *out_need_after_bind = (point == VK_PIPELINE_BIND_POINT_GRAPHICS);
    }
    bool need_create = false;
    bool create_scaled_vp = false;
    bool create_post_upscale = false;
    bool create_with_object_mv = false;
    bool create_with_mip_bias = false;
    bool create_with_reactive = false;
    float create_sx = 0.0f;
    float create_sy = 0.0f;
    {
        GlobalState& state = State();
        std::shared_lock guard{state.mutex};
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = LockCommandState(state, cmd, &cmd_guard, true);
        if (point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
            cs->bound_graphics = pipeline;
            cs->mask_cache_valid = false;
            cs->graphics_bound_outside_pass = !cs->in_pass;
            const auto pit = state.graphics_pipelines.find(pipeline);
            if (pit != state.graphics_pipelines.end()) {
                if (TraceEnabled()) {
                    SyncBoundPipelineDiag(*cs, &pit->second);
                }
                const bool has_dyn_vp = pit->second.has_dynamic_viewport ||
                                        pit->second.has_dynamic_viewport_with_count;
                const bool has_dyn_sc = pit->second.has_dynamic_scissor ||
                                        pit->second.has_dynamic_scissor_with_count;
                if (!(has_dyn_vp && has_dyn_sc)) {
                    cs->vp_sc_dirty = true;
                }
                cs->bound_pipe_skip_non_drs =
                    pit->second.is_depth_only || pit->second.is_shadow;
                if (DrsPerf::PipeFast()) {
                    const uint64_t pep = state.pipe_epoch.load(std::memory_order_acquire);
                    StoreCmdPipeCache(*cs, pit->first, &pit->second, pep);
                }
                cs->bound_pipe_has_sampled_images = pit->second.has_sampled_image_bindings;
                CopyPipelinePushUbosToCommand(*cs, pit->second, DrsPerf::PipeFast());
                cs->bound_pipe_is_ui = pit->second.is_ui;
                cs->bound_pipe_depth_test_off = pit->second.depth_test_off;
                cs->bound_pipe_depth_write_off = pit->second.depth_write_off;
                cs->bound_pipe_blend0_on = pit->second.blend0_on;
                cs->bound_pipe_fs_hash = pit->second.fs_hash;
                if (cs->device == VK_NULL_HANDLE) {
                    cs->device = pit->second.device;
                }
                if (pit->second.is_descriptor_heap && DrsHeap::HeapMode(cs->device)) {
                    const VkPipeline chosen = ChooseHeapGraphicsPipelineLocked(
                        state, *cs, pit->second, &need_create, &create_scaled_vp,
                        &create_post_upscale, &create_sx, &create_sy, &create_with_object_mv,
                        &create_with_mip_bias, &create_with_reactive);
                    if (!need_create) {
                        cs->active_hw_graphics = chosen;
                        const VkPipeline obj_mv_var = pit->second.heap_scaled_obj_mv.LoadVariant();
                        if (obj_mv_var != VK_NULL_HANDLE && chosen == obj_mv_var) {
                            cs->obj_mv_wrote_in_cb = true;
                        }
                        return chosen;
                    }
                } else if (cs->in_drs_pass) {
                    VkPipeline chosen =
                        (cs->has_samplable_drs_images && pit->second.has_sampled_image_bindings &&
                         pit->second.last_scaled_variant != VK_NULL_HANDLE)
                            ? pit->second.last_scaled_variant
                            : (pit->second.drs_viewport_only != VK_NULL_HANDLE
                                   ? pit->second.drs_viewport_only
                                   : pit->second.original);
                    cs->active_hw_graphics = chosen;
                    return chosen;
                } else {
                    cs->active_hw_graphics = pipeline;
                    return pipeline;
                }
            } else {
                if (TraceEnabled()) {
                    SyncBoundPipelineDiag(*cs, nullptr);
                }
                cs->vp_sc_dirty = true;
                cs->bound_pipe_skip_non_drs = false;
                cs->bound_pipe_has_sampled_images = true;
                cs->bound_pipe_has_push_ubos = false;
                cs->bound_pipe_push_ubos.clear();
                cs->bound_pipe_is_ui = false;
                cs->bound_pipe_depth_test_off = false;
                cs->bound_pipe_depth_write_off = false;
                cs->bound_pipe_blend0_on = false;
                cs->bound_pipe_has_push_ubos = false;
                cs->bound_pipe_push_ubos.clear();
                cs->bound_pipe_fs_hash = 0;
                cs->active_hw_graphics = pipeline;
                return pipeline;
            }
        } else if (point == VK_PIPELINE_BIND_POINT_COMPUTE) {
            cs->bound_compute = pipeline;
            return pipeline;
        } else {
            return pipeline;
        }
    }
    if (need_create) {
        const VkPipeline variant = GetOrCreateHeapGraphicsVariant(
            pipeline, create_scaled_vp, create_post_upscale, create_sx, create_sy,
            create_with_object_mv, create_with_mip_bias, create_with_reactive);
        GlobalState& state = State();
        std::shared_lock guard{state.mutex};
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
        const auto pit = state.graphics_pipelines.find(pipeline);
        VkPipeline chosen = variant;
        if (chosen == VK_NULL_HANDLE) {
            if (create_scaled_vp && pit != state.graphics_pipelines.end() &&
                pit->second.drs_viewport_only != VK_NULL_HANDLE) {
                chosen = pit->second.drs_viewport_only;
            } else {
                chosen = pipeline;
            }
        }
        if (cs != nullptr && cs->bound_graphics == pipeline) {
            cs->active_hw_graphics = chosen;
            if (pit != state.graphics_pipelines.end()) {
                const VkPipeline obj_mv_var = pit->second.heap_scaled_obj_mv.LoadVariant();
                if (obj_mv_var != VK_NULL_HANDLE && chosen == obj_mv_var) {
                    cs->obj_mv_wrote_in_cb = true;
                }
            }
        }
        return chosen;
    }
    return pipeline;
}

VkPipeline OnBindPipeline(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline) {
    if (!Active() || pipeline == VK_NULL_HANDLE) {
        return pipeline;
    }
    return OnBindPipelineFast(cmd, point, pipeline, nullptr);
}

void AfterBindPipeline(VkCommandBuffer cmd, VkPipelineBindPoint point,
                       VkPipeline /*app_pipeline*/) {
    if (!Active() || point != VK_PIPELINE_BIND_POINT_GRAPHICS) {
        return;
    }
    GlobalState& state = State();
    if (DrsPerf::CmdRecordFast()) {
        if (const CommandState* cs = FastRecordingCommandState(state, cmd); cs != nullptr) {
            if (cs->vp_sc_dirty) {
                ApplyActiveViewportScissor(cmd);
            }
            return;
        }
    }
    bool dirty = false;
    {
        std::unique_lock<std::mutex> cmd_guard;
        if (const CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
            cs != nullptr) {
            dirty = cs->vp_sc_dirty;
        }
    }
    if (dirty) {
        ApplyActiveViewportScissor(cmd);
    }
}

void OnBindDescriptorSets(VkCommandBuffer cmd, VkPipelineBindPoint point) {
    if (!Active() || point != VK_PIPELINE_BIND_POINT_GRAPHICS) {
        return;
    }
    GlobalState& state = State();
    std::unique_lock<std::mutex> cmd_guard;
    CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
    if (cs == nullptr) {
        return;
    }
    ++cs->descriptor_generation;
    cs->mask_cache_valid = false;
    if (cs->in_drs_pass && cs->pass_is_3d_scene && cs->last_scene_uniforms.empty()) {
        cs->captured_pass_uniforms = false;
    }
}

void CmdSetViewport(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                    const VkViewport* viewports) {
    DrsProfile::Scope prof_scope{DrsProfile::kViewport};
    const DeviceData& d = Device(cmd);
    if (!Active() || viewports == nullptr || count == 0) {
        if (d.cmd_set_viewport != nullptr) {
            d.cmd_set_viewport(cmd, first, count, viewports);
        }
        return;
    }
    if (DrsPerf::CmdRecordFast()) {
        GlobalState& state = State();
        if (CommandState* cs = FastRecordingCommandState(state, cmd); cs != nullptr) {
            bool y_flipped_changed = false;
            if (cs->in_drs_pass && cs->pass_is_3d_scene) {
                for (uint32_t i = 0; i < count; ++i) {
                    if (viewports[i].height < 0.0f && !cs->viewport_y_flipped) {
                        y_flipped_changed = true;
                        break;
                    }
                }
            }
            if (!y_flipped_changed && (!cs->in_drs_pass || cs->cached_pass_scales_ready)) {
                if (cs->app_viewports.size() < first + count) {
                    cs->app_viewports.resize(first + count);
                    cs->app_viewport_set.resize(first + count, false);
                }
                for (uint32_t i = 0; i < count; ++i) {
                    cs->app_viewports[first + i] = viewports[i];
                    cs->app_viewport_set[first + i] = true;
                    if (first + i == 0) {
                        cs->app_viewport_neg_height = viewports[i].height < 0.0f;
                    }
                }
                cs->vp_sc_dirty = false;
                if (!cs->in_drs_pass) {
                    cs->viewport_jitter_applied = false;
                    if (d.cmd_set_viewport != nullptr) {
                        d.cmd_set_viewport(cmd, first, count, viewports);
                    }
                    return;
                }
                const bool want_jitter = cs->pass_is_3d_scene && !cs->jitter_suppressed &&
                                         !cs->bound_pipe_depth_test_off &&
                                         cs->cached_vp_jitter_mode;
                cs->viewport_jitter_applied = want_jitter;
                const float jx =
                    (want_jitter && cs->cached_pass_jitter_ready) ? cs->cached_pass_jx : 0.0f;
                const float jy =
                    (want_jitter && cs->cached_pass_jitter_ready) ? cs->cached_pass_jy : 0.0f;
                VkViewport stack_scaled[16];
                std::vector<VkViewport> heap_scaled;
                VkViewport* scaled = stack_scaled;
                if (count > 16) {
                    heap_scaled.resize(count);
                    scaled = heap_scaled.data();
                }
                for (uint32_t i = 0; i < count; ++i) {
                    scaled[i] = ScaleViewport(viewports[i], cs->cached_pass_sx,
                                              cs->cached_pass_sy, jx, jy);
                }
                if (d.cmd_set_viewport != nullptr) {
                    d.cmd_set_viewport(cmd, first, count, scaled);
                }
                return;
            }
        }
    }
    bool in_drs = false;
    bool is_3d_scene = false;
    bool jitter_suppressed = false;
    bool want_jitter = false;
    bool need_resolve = false;
    uint64_t eff_frame = 0;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t render_w = 0, render_h = 0, display_w = 0, display_h = 0;
    float scale_x = 1.0f, scale_y = 1.0f;
    bool sync_layer_jitter = false;
    bool layer_jitter_active = false;
    float layer_jx_ndc = 0.0f;
    float layer_jy_ndc = 0.0f;
    {
        GlobalState& state = State();
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = LockCommandState(state, cmd, &cmd_guard, true);
        if (cs->app_viewports.size() < first + count) {
            cs->app_viewports.resize(first + count);
            cs->app_viewport_set.resize(first + count, false);
        }
        bool y_flipped_changed = false;
        for (uint32_t i = 0; i < count; ++i) {
            cs->app_viewports[first + i] = viewports[i];
            cs->app_viewport_set[first + i] = true;
            if (first + i == 0) {
                cs->app_viewport_neg_height = viewports[i].height < 0.0f;
            }
            if (cs->in_drs_pass && cs->pass_is_3d_scene && viewports[i].height < 0.0f) {
                if (!cs->viewport_y_flipped) {
                    y_flipped_changed = true;
                }
                cs->viewport_y_flipped = true;
            }
        }
        if (y_flipped_changed) {
            const VkDevice dev = cs->device != VK_NULL_HANDLE ? cs->device : Device(cmd).device;
            ComputeLayerJitterPushLocked(state, dev, *cs, &sync_layer_jitter, &layer_jitter_active,
                                         &layer_jx_ndc, &layer_jy_ndc);
        }
        cs->vp_sc_dirty = false;
        in_drs = cs->in_drs_pass;
        is_3d_scene = cs->pass_is_3d_scene;
        jitter_suppressed = cs->jitter_suppressed;
        want_jitter = in_drs && is_3d_scene && !jitter_suppressed &&
                      !cs->bound_pipe_depth_test_off &&
                      FramePipeline::Synthesized::ViewportJitterInjection();
        eff_frame = cs->recorded_jitter_frame;
        device = cs->device;
        if (in_drs) {
            if (cs->pass_display_w != 0 && cs->pass_display_h != 0 && cs->pass_render_w != 0 &&
                cs->pass_render_h != 0) {
                display_w = cs->pass_display_w;
                display_h = cs->pass_display_h;
                render_w = cs->pass_render_w;
                render_h = cs->pass_render_h;
                scale_x = static_cast<float>(render_w) / static_cast<float>(display_w);
                scale_y = static_cast<float>(render_h) / static_cast<float>(display_h);
                cs->viewport_jitter_applied = want_jitter;
            } else {
                need_resolve = true;
                display_w = cs->pass_display_w;
                display_h = cs->pass_display_h;
            }
        } else {
            cs->viewport_jitter_applied = false;
        }
    }
    if (!in_drs) {
        if (d.cmd_set_viewport != nullptr) {
            d.cmd_set_viewport(cmd, first, count, viewports);
        }
        return;
    }
    if (sync_layer_jitter) {
        DrsHeap::SetLayerJitterPush(cmd, layer_jitter_active, layer_jx_ndc, layer_jy_ndc,
                                    !DrsProfile::ForceOff());
    }
    if (need_resolve) {
        GlobalState& state = State();
        {
            std::shared_lock guard{state.mutex};
            ResolveExtentsLocked(state, display_w, display_h, &render_w, &render_h, &display_w,
                                 &display_h, &scale_x, &scale_y);
        }
        const bool applied = want_jitter && render_w != 0 && display_w != 0;
        std::unique_lock<std::mutex> cmd_guard;
        if (CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false); cs != nullptr) {
            cs->viewport_jitter_applied = applied;
        }
    }
    float jitter[2] = {0.0f, 0.0f};
    float prev_jitter[2] = {0.0f, 0.0f};
    if (want_jitter && render_w != 0 && display_w != 0) {
        if (eff_frame == 0) {
            GlobalState& state = State();
            std::shared_lock guard{state.mutex};
            const VkDevice dev = device != VK_NULL_HANDLE ? device : Device(cmd).device;
            const auto it = state.device_frames.find(dev);
            eff_frame = it != state.device_frames.end() ? it->second.current_frame
                                                        : Frames::CurrentFrame();
        }
        const uint32_t phases = FramePipeline::Synthesized::JitterPhases(render_w, display_w);
        FramePipeline::Synthesized::JitterPixels(eff_frame, phases, jitter, prev_jitter);
    }
    VkViewport stack_scaled[16];
    std::vector<VkViewport> heap_scaled;
    VkViewport* scaled = stack_scaled;
    if (count > 16) {
        heap_scaled.resize(count);
        scaled = heap_scaled.data();
    }
    for (uint32_t i = 0; i < count; ++i) {
        scaled[i] = ScaleViewport(viewports[i], scale_x, scale_y, jitter[0], jitter[1]);
    }
    if (d.cmd_set_viewport != nullptr) {
        d.cmd_set_viewport(cmd, first, count, scaled);
    }
}

void CmdSetScissor(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                   const VkRect2D* scissors) {
    DrsProfile::Scope prof_scope{DrsProfile::kViewport};
    const DeviceData& d = Device(cmd);
    if (!Active() || scissors == nullptr || count == 0) {
        if (d.cmd_set_scissor != nullptr) {
            d.cmd_set_scissor(cmd, first, count, scissors);
        }
        return;
    }
    if (DrsPerf::CmdRecordFast()) {
        GlobalState& state = State();
        if (CommandState* cs = FastRecordingCommandState(state, cmd); cs != nullptr) {
            if (!cs->in_drs_pass || cs->cached_pass_scales_ready) {
                if (cs->app_scissors.size() < first + count) {
                    cs->app_scissors.resize(first + count);
                    cs->app_scissor_set.resize(first + count, false);
                }
                for (uint32_t i = 0; i < count; ++i) {
                    cs->app_scissors[first + i] = scissors[i];
                    cs->app_scissor_set[first + i] = true;
                }
                cs->vp_sc_dirty = false;
                if (!cs->in_drs_pass) {
                    if (d.cmd_set_scissor != nullptr) {
                        d.cmd_set_scissor(cmd, first, count, scissors);
                    }
                    return;
                }
                VkRect2D stack_scaled[16];
                std::vector<VkRect2D> heap_scaled;
                VkRect2D* scaled = stack_scaled;
                if (count > 16) {
                    heap_scaled.resize(count);
                    scaled = heap_scaled.data();
                }
                for (uint32_t i = 0; i < count; ++i) {
                    scaled[i] = ScaleRect(scissors[i], cs->cached_pass_sx, cs->cached_pass_sy,
                                          cs->pass_render_w, cs->pass_render_h,
                                          cs->pass_display_w, cs->pass_display_h);
                }
                if (d.cmd_set_scissor != nullptr) {
                    d.cmd_set_scissor(cmd, first, count, scaled);
                }
                return;
            }
        }
    }
    bool in_drs = false;
    bool need_resolve = false;
    uint32_t render_w = 0, render_h = 0, display_w = 0, display_h = 0;
    float scale_x = 1.0f, scale_y = 1.0f;
    {
        GlobalState& state = State();
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = LockCommandState(state, cmd, &cmd_guard, true);
        if (cs->app_scissors.size() < first + count) {
            cs->app_scissors.resize(first + count);
            cs->app_scissor_set.resize(first + count, false);
        }
        for (uint32_t i = 0; i < count; ++i) {
            cs->app_scissors[first + i] = scissors[i];
            cs->app_scissor_set[first + i] = true;
        }
        cs->vp_sc_dirty = false;
        in_drs = cs->in_drs_pass;
        if (in_drs) {
            if (cs->pass_display_w != 0 && cs->pass_display_h != 0 && cs->pass_render_w != 0 &&
                cs->pass_render_h != 0) {
                display_w = cs->pass_display_w;
                display_h = cs->pass_display_h;
                render_w = cs->pass_render_w;
                render_h = cs->pass_render_h;
                scale_x = static_cast<float>(render_w) / static_cast<float>(display_w);
                scale_y = static_cast<float>(render_h) / static_cast<float>(display_h);
            } else {
                need_resolve = true;
                display_w = cs->pass_display_w;
                display_h = cs->pass_display_h;
            }
        }
    }
    if (!in_drs) {
        if (d.cmd_set_scissor != nullptr) {
            d.cmd_set_scissor(cmd, first, count, scissors);
        }
        return;
    }
    if (need_resolve) {
        GlobalState& state = State();
        std::shared_lock guard{state.mutex};
        ResolveExtentsLocked(state, display_w, display_h, &render_w, &render_h, &display_w,
                             &display_h, &scale_x, &scale_y);
    }
    VkRect2D stack_scaled[16];
    std::vector<VkRect2D> heap_scaled;
    VkRect2D* scaled = stack_scaled;
    if (count > 16) {
        heap_scaled.resize(count);
        scaled = heap_scaled.data();
    }
    for (uint32_t i = 0; i < count; ++i) {
        scaled[i] =
            ScaleRect(scissors[i], scale_x, scale_y, render_w, render_h, display_w, display_h);
    }
    if (d.cmd_set_scissor != nullptr) {
        d.cmd_set_scissor(cmd, first, count, scaled);
    }
}

void CmdSetViewportWithCount(VkCommandBuffer cmd, uint32_t count, const VkViewport* viewports,
                             bool ext) {
    const DeviceData& d = Device(cmd);
    const auto fn = ext ? d.cmd_set_viewport_with_count_ext : d.cmd_set_viewport_with_count;
    if (!Active() || viewports == nullptr || count == 0) {
        if (fn != nullptr) {
            fn(cmd, count, viewports);
        }
        return;
    }
    bool in_drs = false;
    bool is_3d_scene = false;
    bool jitter_suppressed = false;
    bool want_jitter = false;
    bool need_resolve = false;
    uint64_t eff_frame = 0;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t render_w = 0, render_h = 0, display_w = 0, display_h = 0;
    float scale_x = 1.0f, scale_y = 1.0f;
    bool sync_layer_jitter = false;
    bool layer_jitter_active = false;
    float layer_jx_ndc = 0.0f;
    float layer_jy_ndc = 0.0f;
    {
        GlobalState& state = State();
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = LockCommandState(state, cmd, &cmd_guard, true);
        cs->app_viewports_with_count.assign(viewports, viewports + count);
        cs->viewport_with_count_ext = ext;
        if (count > 0 && viewports != nullptr) {
            cs->app_viewport_neg_height = viewports[0].height < 0.0f;
        }
        bool y_flipped_changed = false;
        if (cs->in_drs_pass && cs->pass_is_3d_scene) {
            for (uint32_t i = 0; i < count; ++i) {
                if (viewports[i].height < 0.0f) {
                    if (!cs->viewport_y_flipped) {
                        y_flipped_changed = true;
                    }
                    cs->viewport_y_flipped = true;
                    break;
                }
            }
        }
        if (y_flipped_changed) {
            const VkDevice dev = cs->device != VK_NULL_HANDLE ? cs->device : Device(cmd).device;
            ComputeLayerJitterPushLocked(state, dev, *cs, &sync_layer_jitter, &layer_jitter_active,
                                         &layer_jx_ndc, &layer_jy_ndc);
        }
        cs->vp_sc_dirty = false;
        in_drs = cs->in_drs_pass;
        is_3d_scene = cs->pass_is_3d_scene;
        jitter_suppressed = cs->jitter_suppressed;
        want_jitter = in_drs && is_3d_scene && !jitter_suppressed &&
                      !cs->bound_pipe_depth_test_off &&
                      FramePipeline::Synthesized::ViewportJitterInjection();
        eff_frame = cs->recorded_jitter_frame;
        device = cs->device;
        if (in_drs) {
            if (cs->pass_display_w != 0 && cs->pass_display_h != 0 && cs->pass_render_w != 0 &&
                cs->pass_render_h != 0) {
                display_w = cs->pass_display_w;
                display_h = cs->pass_display_h;
                render_w = cs->pass_render_w;
                render_h = cs->pass_render_h;
                scale_x = static_cast<float>(render_w) / static_cast<float>(display_w);
                scale_y = static_cast<float>(render_h) / static_cast<float>(display_h);
                cs->viewport_jitter_applied = want_jitter;
            } else {
                need_resolve = true;
                display_w = cs->pass_display_w;
                display_h = cs->pass_display_h;
            }
        } else {
            cs->viewport_jitter_applied = false;
        }
    }
    if (!in_drs) {
        if (fn != nullptr) {
            fn(cmd, count, viewports);
        }
        return;
    }
    if (sync_layer_jitter) {
        DrsHeap::SetLayerJitterPush(cmd, layer_jitter_active, layer_jx_ndc, layer_jy_ndc,
                                    !DrsProfile::ForceOff());
    }
    if (need_resolve) {
        GlobalState& state = State();
        {
            std::shared_lock guard{state.mutex};
            ResolveExtentsLocked(state, display_w, display_h, &render_w, &render_h, &display_w,
                                 &display_h, &scale_x, &scale_y);
        }
        const bool applied = want_jitter && render_w != 0 && display_w != 0;
        std::unique_lock<std::mutex> cmd_guard;
        if (CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false); cs != nullptr) {
            cs->viewport_jitter_applied = applied;
        }
    }
    float jitter[2] = {0.0f, 0.0f};
    float prev_jitter[2] = {0.0f, 0.0f};
    if (want_jitter && render_w != 0 && display_w != 0) {
        if (eff_frame == 0) {
            GlobalState& state = State();
            std::shared_lock guard{state.mutex};
            const VkDevice dev = device != VK_NULL_HANDLE ? device : Device(cmd).device;
            const auto it = state.device_frames.find(dev);
            eff_frame = it != state.device_frames.end() ? it->second.current_frame
                                                        : Frames::CurrentFrame();
        }
        const uint32_t phases = FramePipeline::Synthesized::JitterPhases(render_w, display_w);
        FramePipeline::Synthesized::JitterPixels(eff_frame, phases, jitter, prev_jitter);
    }
    VkViewport stack_scaled[16];
    std::vector<VkViewport> heap_scaled;
    VkViewport* scaled = stack_scaled;
    if (count > 16) {
        heap_scaled.resize(count);
        scaled = heap_scaled.data();
    }
    for (uint32_t i = 0; i < count; ++i) {
        scaled[i] = ScaleViewport(viewports[i], scale_x, scale_y, jitter[0], jitter[1]);
    }
    if (fn != nullptr) {
        fn(cmd, count, scaled);
    }
}

void CmdSetScissorWithCount(VkCommandBuffer cmd, uint32_t count, const VkRect2D* scissors,
                            bool ext) {
    const DeviceData& d = Device(cmd);
    const auto fn = ext ? d.cmd_set_scissor_with_count_ext : d.cmd_set_scissor_with_count;
    if (!Active() || scissors == nullptr || count == 0) {
        if (fn != nullptr) {
            fn(cmd, count, scissors);
        }
        return;
    }
    bool in_drs = false;
    bool need_resolve = false;
    uint32_t render_w = 0, render_h = 0, display_w = 0, display_h = 0;
    float scale_x = 1.0f, scale_y = 1.0f;
    {
        GlobalState& state = State();
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = LockCommandState(state, cmd, &cmd_guard, true);
        cs->app_scissors_with_count.assign(scissors, scissors + count);
        cs->scissor_with_count_ext = ext;
        cs->vp_sc_dirty = false;
        in_drs = cs->in_drs_pass;
        if (in_drs) {
            if (cs->pass_display_w != 0 && cs->pass_display_h != 0 && cs->pass_render_w != 0 &&
                cs->pass_render_h != 0) {
                display_w = cs->pass_display_w;
                display_h = cs->pass_display_h;
                render_w = cs->pass_render_w;
                render_h = cs->pass_render_h;
                scale_x = static_cast<float>(render_w) / static_cast<float>(display_w);
                scale_y = static_cast<float>(render_h) / static_cast<float>(display_h);
            } else {
                need_resolve = true;
                display_w = cs->pass_display_w;
                display_h = cs->pass_display_h;
            }
        }
    }
    if (!in_drs) {
        if (fn != nullptr) {
            fn(cmd, count, scissors);
        }
        return;
    }
    if (need_resolve) {
        GlobalState& state = State();
        std::shared_lock guard{state.mutex};
        ResolveExtentsLocked(state, display_w, display_h, &render_w, &render_h, &display_w,
                             &display_h, &scale_x, &scale_y);
    }
    VkRect2D stack_scaled[16];
    std::vector<VkRect2D> heap_scaled;
    VkRect2D* scaled = stack_scaled;
    if (count > 16) {
        heap_scaled.resize(count);
        scaled = heap_scaled.data();
    }
    for (uint32_t i = 0; i < count; ++i) {
        scaled[i] =
            ScaleRect(scissors[i], scale_x, scale_y, render_w, render_h, display_w, display_h);
    }
    if (fn != nullptr) {
        fn(cmd, count, scaled);
    }
}

bool InlineInsertObjMvPipe(CommandState& cs, uint64_t pipe_bits) {
    for (uint8_t i = 0; i < cs.inline_obj_mv_probed_count; ++i) {
        if (cs.inline_obj_mv_probed_pipes[i] == pipe_bits) {
            return false;
        }
    }
    if (cs.inline_obj_mv_probed_count < CommandState::kInlineProbeDedupeCap) {
        cs.inline_obj_mv_probed_pipes[cs.inline_obj_mv_probed_count++] = pipe_bits;
        return true;
    }
    return cs.obj_mv_probed_pipes.insert(pipe_bits).second;
}

bool InlineHasObjMvPipe(const CommandState& cs, uint64_t pipe_bits) {
    for (uint8_t i = 0; i < cs.inline_obj_mv_probed_count; ++i) {
        if (cs.inline_obj_mv_probed_pipes[i] == pipe_bits) {
            return true;
        }
    }
    return cs.inline_obj_mv_probed_count >= CommandState::kInlineProbeDedupeCap &&
           cs.obj_mv_probed_pipes.count(pipe_bits) != 0;
}

bool InlineInsertSeenHeapSlice(CommandState& cs, const DrsProjJitter::SliceKey& key) {
    for (uint8_t i = 0; i < cs.inline_seen_heap_count; ++i) {
        if (cs.inline_seen_heap_offsets[i] == key) {
            return false;
        }
    }
    if (cs.inline_seen_heap_count < CommandState::kInlineProbeDedupeCap) {
        cs.inline_seen_heap_offsets[cs.inline_seen_heap_count++] = key;
        return true;
    }
    return cs.proj_jitter_seen_heap_offsets.insert(key).second;
}

bool InlineInsertSeenPushAddr(CommandState& cs, uint64_t addr) {
    for (uint8_t i = 0; i < cs.inline_seen_push_count; ++i) {
        if (cs.inline_seen_push_addrs[i] == addr) {
            return false;
        }
    }
    if (cs.inline_seen_push_count < CommandState::kInlineProbeDedupeCap) {
        cs.inline_seen_push_addrs[cs.inline_seen_push_count++] = addr;
        return true;
    }
    return cs.proj_jitter_seen_push_addrs.insert(addr).second;
}

void BeforeDraw(VkCommandBuffer cmd) {
    if (!Active()) {
        return;
    }
    BeforeDrawActive(cmd);
}

void BeforeDrawActive(VkCommandBuffer cmd) {
    DrsProfile::Scope prof_scope{DrsProfile::kDraw};
    constexpr size_t kMaxPassUniforms = 32;
    GlobalState& state = State();
    if (DrsPerf::CmdRecordFast() && DrsPerf::PipeFast()) {
        if (CommandState* cs = FastRecordingCommandState(state, cmd);
            cs != nullptr && cs->cached_heap_mode) {
            const bool maybe_ui_split =
                !cs->cached_ui_split_off && cs->in_pass && cs->in_drs_pass &&
                cs->bound_pipe_is_ui && !cs->debug_skip && !cs->upscaled_in_cmd;
            const bool skip_pass_heap_uniforms =
                DrsPerf::HeapFast() && cs->cached_have_heap_camera && !cs->cached_census_capturing;
            const bool need_heap_uniforms_fast =
                !skip_pass_heap_uniforms && !cs->cached_vetoed &&
                cs->bound_graphics != VK_NULL_HANDLE && cs->in_drs_pass && cs->pass_is_3d_scene &&
                !cs->captured_pass_uniforms && cs->bound_pipe_has_push_ubos;
            if (!maybe_ui_split && !need_heap_uniforms_fast && !cs->cached_census_capturing) {
                if (cs->cached_trace_enabled && cs->in_pass) {
                    RecordPassDrawDiag(*cs);
                }
                if (cs->in_pass && !cs->bound_pipe_is_ui) {
                    if (cs->current_pass_depth_eligible &&
                        cs->current_pass_depth.image != VK_NULL_HANDLE &&
                        !cs->bound_pipe_depth_test_off && !cs->bound_pipe_depth_write_off) {
                        ++cs->current_pass_depth_writes;
                    }
                    if (cs->in_drs_pass && cs->pass_is_3d_scene && !cs->current_pass_is_mrt &&
                        cs->current_pass_color0.image != VK_NULL_HANDLE &&
                        !cs->bound_pipe_depth_test_off) {
                        ++cs->current_pass_scene_color_writes;
                    }
                }
                if (cs->in_pass && cs->in_drs_pass && cs->bound_pipe_blend0_on &&
                    cs->bound_pipe_depth_write_off && !cs->bound_pipe_is_ui) {
                    cs->saw_transparent_drs_draws = true;
                }
                if (cs->cached_vetoed) {
                    return;
                }
                const bool want_jitter =
                    cs->in_drs_pass && cs->pass_is_3d_scene && !cs->jitter_suppressed &&
                    !cs->bound_pipe_depth_test_off && cs->cached_vp_jitter_mode;
                if (want_jitter != cs->viewport_jitter_applied) {
                    cs->vp_sc_dirty = true;
                }
                const bool apply_vp_sc_fast = cs->vp_sc_dirty;
                cs->current_pass_has_draws = true;
                if (cs->in_drs_pass && cs->pass_is_3d_scene) {
                    ++cs->current_pass_draws;
                }
                const uint64_t pipe_bits = HandleToU64(cs->bound_graphics);
                const bool need_obj_mv_probe =
                    cs->cached_obj_mv_enabled && cs->in_drs_pass && cs->pass_is_3d_scene &&
                    cs->bound_pipe_has_push_ubos && !cs->bound_pipe_obj_mv_probed &&
                    !cs->bound_pipe_depth_write_off && !cs->bound_pipe_depth_test_off &&
                    !cs->bound_pipe_is_ui && !cs->bound_pipe_skip_non_drs &&
                    cs->bound_graphics != VK_NULL_HANDLE && !InlineHasObjMvPipe(*cs, pipe_bits);
                const bool record_proj_ubos =
                    cs->cached_proj_cpu_jitter_mode || !cs->pass_is_3d_scene ||
                    cs->bound_pipe_depth_test_off || need_obj_mv_probe;
                if (record_proj_ubos && !cs->cached_force_off && cs->in_drs_pass &&
                    cs->bound_graphics != VK_NULL_HANDLE && cs->bound_pipe_has_push_ubos &&
                    cs->pass_render_w != 0 && cs->pass_render_h != 0 && cs->pass_display_w != 0) {
                    const bool key_filter_enabled =
                        !cs->cached_proj_cpu_jitter_mode && !need_obj_mv_probe;
                    const bool camera_only_mode = !cs->cached_proj_jitter_mode;
                    const DrsProjJitter::CameraProbeHint& cam = cs->proj_jitter_camera;
                    const bool cam_key_usable = key_filter_enabled && cam.key_fresh && cam.key.valid;
                    const bool cam_pipeline_matches =
                        !cam_key_usable || pipe_bits == cam.key.pipeline;
                    const uint32_t probe_cap =
                        (camera_only_mode && !need_obj_mv_probe)
                            ? DrsProjJitter::kMaxCameraProbeRefs
                            : UINT32_MAX;
                    const bool under_cap = cs->proj_jitter_refs.size() < probe_cap;
                    if (under_cap &&
                        (!(camera_only_mode && cam.found_this_frame) || need_obj_mv_probe) &&
                        (!(cam_key_usable && !cam_pipeline_matches) || need_obj_mv_probe)) {
                        if (need_obj_mv_probe) {
                            InlineInsertObjMvPipe(*cs, pipe_bits);
                        }
                        const PushAddressUboBinding* ubos =
                            cs->bound_pipe_use_inline_push_ubos
                                ? cs->bound_pipe_inline_push_ubos.data()
                                : cs->bound_pipe_push_ubos.data();
                        const size_t ubo_cnt =
                            cs->bound_pipe_use_inline_push_ubos
                                ? cs->bound_pipe_inline_push_ubo_count
                                : cs->bound_pipe_push_ubos.size();
                        std::array<uint32_t, kMaxPassUniforms> heap_idx_map{};
                        std::array<uint32_t, kMaxPassUniforms> push_idx_map{};
                        std::array<uint32_t, kMaxPassUniforms> push_indices{};
                        size_t heap_n = 0;
                        size_t push_n = 0;
                        for (size_t ui = 0; ui < ubo_cnt; ++ui) {
                            const PushAddressUboBinding& u = ubos[ui];
                            if (cam_key_usable &&
                                (u.set != cam.key.set || u.binding != cam.key.binding)) {
                                continue;
                            }
                            if (u.kind == PushAddressMappingKind::kHeapPushIndex) {
                                if (heap_n < kMaxPassUniforms) {
                                    heap_idx_map[heap_n++] = static_cast<uint32_t>(ui);
                                }
                            } else if (u.kind == PushAddressMappingKind::kPushAddress) {
                                if (push_n < kMaxPassUniforms) {
                                    push_idx_map[push_n++] = static_cast<uint32_t>(ui);
                                }
                            }
                        }
                        if (heap_n > 0) {
                            std::array<uint32_t, kMaxPassUniforms> raw_offsets{};
                            for (size_t i = 0; i < heap_n; ++i) {
                                raw_offsets[i] = ubos[heap_idx_map[i]].push_offset;
                            }
                            uint64_t heap_base = 0;
                            uint64_t heap_size = 0;
                            DrsHeap::ReadHeapPushOffsets(cmd, raw_offsets.data(), heap_n,
                                                         &heap_base, &heap_size,
                                                         push_indices.data());
                            if (heap_base != 0) {
                                for (size_t i = 0; i < heap_n; ++i) {
                                    if (cs->proj_jitter_refs.size() >= probe_cap) {
                                        break;
                                    }
                                    const PushAddressUboBinding& u = ubos[heap_idx_map[i]];
                                    const uint64_t byte_off =
                                        static_cast<uint64_t>(push_indices[i]) *
                                            u.heap_index_stride +
                                        u.heap_offset;
                                    if ((heap_size == 0 || byte_off < heap_size) &&
                                        InlineInsertSeenHeapSlice(
                                            *cs, DrsProjJitter::SliceKey{heap_base, byte_off})) {
                                        DrsProjJitter::DrawUboRef ref;
                                        ref.pipeline = cs->bound_graphics;
                                        ref.set = u.set;
                                        ref.binding = u.binding;
                                        ref.is_heap_push = true;
                                        ref.heap_base = heap_base;
                                        ref.heap_byte_offset = byte_off;
                                        ref.render_w = cs->pass_render_w;
                                        ref.render_h = cs->pass_render_h;
                                        ref.display_w = cs->pass_display_w;
                                        ref.y_flipped = cs->viewport_y_flipped;
                                        ref.for_object_mv_probe = need_obj_mv_probe;
                                        cs->proj_jitter_refs.push_back(ref);
                                    }
                                }
                            }
                        }
                        if (push_n > 0) {
                            std::array<uint32_t, kMaxPassUniforms> raw_offsets{};
                            std::array<uint64_t, kMaxPassUniforms> addrs{};
                            for (size_t i = 0; i < push_n; ++i) {
                                raw_offsets[i] = ubos[push_idx_map[i]].push_offset;
                            }
                            DrsHeap::ReadPushAddresses(cmd, raw_offsets.data(), push_n,
                                                       addrs.data());
                            for (size_t i = 0; i < push_n; ++i) {
                                if (cs->proj_jitter_refs.size() >= probe_cap) {
                                    break;
                                }
                                if (addrs[i] != 0 && InlineInsertSeenPushAddr(*cs, addrs[i])) {
                                    const PushAddressUboBinding& u = ubos[push_idx_map[i]];
                                    DrsProjJitter::DrawUboRef ref;
                                    ref.pipeline = cs->bound_graphics;
                                    ref.set = u.set;
                                    ref.binding = u.binding;
                                    ref.is_heap_push = false;
                                    ref.push_addr = addrs[i];
                                    ref.render_w = cs->pass_render_w;
                                    ref.render_h = cs->pass_render_h;
                                    ref.display_w = cs->pass_display_w;
                                    ref.y_flipped = cs->viewport_y_flipped;
                                    ref.for_object_mv_probe = need_obj_mv_probe;
                                    cs->proj_jitter_refs.push_back(ref);
                                }
                            }
                        }
                    }
                }
                if (apply_vp_sc_fast) {
                    ApplyActiveViewportScissor(cmd);
                }
                return;
            }
        }
    }
    bool need_uniforms = false;
    bool need_heap_uniforms = false;
    bool need_census_ubos = false;
    bool draw_heap_mode = false;
    VkDevice heap_uniform_dev = VK_NULL_HANDLE;
    VkPipeline heap_uniform_pipe = VK_NULL_HANDLE;
    bool need_sampled = false;
    bool apply_vp_sc = false;
    bool need_fullres_check = false;
    std::vector<Frames::FrameImage> sampled;
    std::vector<Frames::FrameImage> dummy_storage;
    std::vector<Frames::FrameUniform> bound_uniforms;
    DrsBindingMask mask;
    {
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
        if (cs == nullptr) {
            return;
        }
        if (TraceEnabled() && cs->in_pass) {
            RecordPassDrawDiag(*cs);
        }
        if (cs->in_pass && !cs->bound_pipe_is_ui) {
            if (cs->current_pass_depth_eligible && cs->current_pass_depth.image != VK_NULL_HANDLE &&
                !cs->bound_pipe_depth_test_off && !cs->bound_pipe_depth_write_off) {
                ++cs->current_pass_depth_writes;
            }
            if (cs->in_drs_pass && cs->pass_is_3d_scene && !cs->current_pass_is_mrt &&
                cs->current_pass_color0.image != VK_NULL_HANDLE && !cs->bound_pipe_depth_test_off) {
                ++cs->current_pass_scene_color_writes;
            }
        }
        if (cs->in_pass && cs->in_drs_pass && cs->bound_pipe_blend0_on &&
            cs->bound_pipe_depth_write_off && !cs->bound_pipe_is_ui) {
            cs->saw_transparent_drs_draws = true;
        }
        const bool maybe_ui_split = !DrsProfile::UiSplitOff() && cs->in_pass && cs->in_drs_pass && cs->bound_pipe_is_ui &&
                                    !cs->debug_skip && !cs->upscaled_in_cmd;
        if (maybe_ui_split) {
            if (!cs->in_dynamic_rendering) {
                static std::atomic<bool> logged_rp_split{false};
                if (!logged_rp_split.exchange(true, std::memory_order_relaxed)) {
                    Log("bine-shader-mods: drs_viewport: UI pass split skipped (classic render pass)\n");
                }
            } else if (cs->has_saved_rendering_info && !cs->saved_color_attachments.empty()) {
                const bool split_has_depth =
                    cs->saved_has_depth_attachment || cs->saved_has_stencil_attachment;
                bool split_has_load = false;
                for (const VkRenderingAttachmentInfo& att : cs->saved_color_attachments) {
                    if (att.imageView != VK_NULL_HANDLE &&
                        att.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) {
                        split_has_load = true;
                        break;
                    }
                }
                if (!split_has_load && cs->saved_has_depth_attachment &&
                    cs->saved_depth_attachment.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) {
                    split_has_load = true;
                }
                if (!split_has_load && cs->saved_has_stencil_attachment &&
                    cs->saved_stencil_attachment.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) {
                    split_has_load = true;
                }
                const bool at_draw_zero = !cs->current_pass_has_draws;
                const uint64_t ui_fs_hash = cs->bound_pipe_fs_hash;
                const Frames::FrameImage split_color = cs->current_pass_color0;
                if (cs->pass_is_3d_scene && !cs->current_pass_uniforms.empty()) {
                    const bool better_pass =
                        cs->last_scene_uniforms.empty() ||
                        (cs->current_pass_is_mrt && !cs->best_scene_uniforms_mrt &&
                         cs->current_pass_draws >= 4) ||
                        (cs->current_pass_is_mrt == cs->best_scene_uniforms_mrt &&
                         cs->current_pass_draws > cs->best_scene_uniforms_draws);
                    if (better_pass) {
                        cs->last_scene_uniforms = cs->current_pass_uniforms;
                        cs->best_scene_uniforms_draws = cs->current_pass_draws;
                        cs->best_scene_uniforms_mrt = cs->current_pass_is_mrt;
                    }
                }
                if (cs->pass_is_3d_scene && !cs->current_pass_pending_heap_ubos.empty()) {
                    const bool better_heap_pass =
                        cs->pending_heap_ubos.empty() ||
                        (cs->current_pass_is_mrt && !cs->pending_heap_ubos_mrt &&
                         cs->current_pass_draws >= 4) ||
                        (cs->current_pass_is_mrt == cs->pending_heap_ubos_mrt &&
                         cs->current_pass_draws > cs->pending_heap_ubos_draws);
                    if (better_heap_pass) {
                        cs->pending_heap_ubos = cs->current_pass_pending_heap_ubos;
                        cs->pending_heap_ubos_draws = cs->current_pass_draws;
                        cs->pending_heap_ubos_mrt = cs->current_pass_is_mrt;
                    }
                }
                cmd_guard.unlock();
                bool already_upscaled = false;
                bool had_hdr = false;
                uint32_t eff_scene_w = 0;
                uint32_t eff_scene_h = 0;
                bool has_prior_scene_color = false;
                bool has_depth_writes_in_frame = false;
                bool split_color_was_shrunk = false;
                {
                    std::shared_lock<std::shared_mutex> guard{state.mutex};
                    CommandState* cs_check = LockCommandState(state, cmd, &cmd_guard, false);
                    if (cs_check != nullptr && cs_check->device != VK_NULL_HANDLE) {
                        has_depth_writes_in_frame = cs_check->current_pass_depth_writes > 0;
                        if (!has_depth_writes_in_frame) {
                            for (const DepthCandidate& c : cs_check->drs_depth_candidates) {
                                if (c.depth_writes > 0) {
                                    has_depth_writes_in_frame = true;
                                    break;
                                }
                            }
                        }
                        split_color_was_shrunk =
                            split_color.image != VK_NULL_HANDLE &&
                            cs_check->drs_scaled_images.count(split_color.image) != 0;
                        const auto ds_it = state.device_frames.find(cs_check->device);
                        if (ds_it != state.device_frames.end()) {
                            const uint64_t eff_frame = cs_check->recorded_frame != 0
                                                           ? cs_check->recorded_frame
                                                           : ds_it->second.current_frame;
                            already_upscaled = cs_check->upscaled_in_cmd ||
                                               (ds_it->second.upscaled_in_current_frame &&
                                                ds_it->second.upscaled_frame == eff_frame);
                            had_hdr = cs_check->had_hdr || ds_it->second.had_hdr_in_frame;
                            if (!has_depth_writes_in_frame) {
                                for (const DepthCandidate& c : ds_it->second.drs_depth_candidates) {
                                    if (c.depth_writes > 0) {
                                        has_depth_writes_in_frame = true;
                                        break;
                                    }
                                }
                            }
                            if (!has_depth_writes_in_frame) {
                                for (const DepthCandidate& c :
                                     ds_it->second.recorded_drs_depth_candidates) {
                                    if (c.depth_writes > 0) {
                                        has_depth_writes_in_frame = true;
                                        break;
                                    }
                                }
                            }
                            if (!split_color_was_shrunk && split_color.image != VK_NULL_HANDLE) {
                                split_color_was_shrunk =
                                    ds_it->second.drs_scaled_images.count(split_color.image) != 0;
                            }
                            eff_scene_w =
                                cs_check->scene_display_w != 0
                                    ? cs_check->scene_display_w
                                    : (ds_it->second.scene_display_w_in_frame != 0
                                           ? ds_it->second.scene_display_w_in_frame
                                           : ds_it->second.learned_scene_w);
                            eff_scene_h =
                                cs_check->scene_display_h != 0
                                    ? cs_check->scene_display_h
                                    : (ds_it->second.scene_display_h_in_frame != 0
                                           ? ds_it->second.scene_display_h_in_frame
                                           : ds_it->second.learned_scene_h);
                            const bool last_mrt = cs_check->last_scene_pass_mrt ||
                                                  ds_it->second.last_scene_pass_mrt_in_frame;
                            Frames::FrameImage prior_color =
                                cs_check->last_drs_color.image != VK_NULL_HANDLE
                                    ? cs_check->last_drs_color
                                    : ds_it->second.last_drs_color;
                            if (prior_color.image == VK_NULL_HANDLE && !last_mrt) {
                                prior_color = cs_check->last_drs_any_color.image != VK_NULL_HANDLE
                                                  ? cs_check->last_drs_any_color
                                                  : ds_it->second.last_drs_any_color;
                            }
                            if (prior_color.image != VK_NULL_HANDLE &&
                                prior_color.image != split_color.image &&
                                std::find(cs_check->current_pass_attachments.begin(),
                                          cs_check->current_pass_attachments.end(),
                                          prior_color.image) ==
                                    cs_check->current_pass_attachments.end()) {
                                has_prior_scene_color = true;
                            }
                        }
                    }
                    if (cmd_guard.owns_lock()) {
                        cmd_guard.unlock();
                    }
                }
                const bool format_ok =
                    IsFinalSceneColorFormat(split_color.format) &&
                    (!had_hdr || IsHdrFormat(static_cast<uint32_t>(split_color.format)));
                const bool extent_ok =
                    eff_scene_w == 0 || eff_scene_h == 0 ||
                    (split_color.width == eff_scene_w && split_color.height == eff_scene_h);
                const bool continues_scene = split_has_depth || split_has_load;
                const bool is_scene_color_candidate = format_ok && extent_ok && continues_scene;
                if (!already_upscaled && !is_scene_color_candidate) {
                    {
                        std::scoped_lock guard{state.mutex};
                        CommandState* cs_off = LockCommandState(state, cmd, &cmd_guard, false);
                        if (cs_off != nullptr) {
                            cs_off->in_drs_pass = false;
                            cs_off->pass_is_3d_scene = false;
                            cs_off->cached_pass_scales_ready = false;
                            cs_off->cached_pass_jitter_ready = false;
                            cs_off->vp_sc_dirty = true;
                            if (cs_off->drs_passes > 0) {
                                --cs_off->drs_passes;
                            }
                            for (VkImage img : cs_off->current_pass_attachments) {
                                if (img != VK_NULL_HANDLE &&
                                    img != cs_off->current_pass_depth.image) {
                                    cs_off->drs_scaled_images.erase(img);
                                }
                            }
                            if (cs_off->device != VK_NULL_HANDLE) {
                                const auto ds_it = state.device_frames.find(cs_off->device);
                                if (ds_it != state.device_frames.end()) {
                                    if (ds_it->second.drs_passes_in_frame > 0) {
                                        --ds_it->second.drs_passes_in_frame;
                                    }
                                    FramePipeline::Synthesized::SetDrsPassesInFrame(
                                        ds_it->second.drs_passes_in_frame, cs_off->device);
                                    for (VkImage img : cs_off->current_pass_attachments) {
                                        if (img != VK_NULL_HANDLE &&
                                            img != cs_off->current_pass_depth.image) {
                                            ds_it->second.drs_scaled_images.erase(img);
                                            ds_it->second.fullres_images.insert(img);
                                        }
                                    }
                                    if (split_color.image != VK_NULL_HANDLE && !split_has_depth) {
                                        ds_it->second.offscreen_ui_images.insert(split_color.image);
                                    }
                                    if (split_color.image != VK_NULL_HANDLE) {
                                        if (ds_it->second.last_drs_color.image ==
                                            split_color.image) {
                                            ds_it->second.last_drs_color =
                                                ds_it->second.prev_last_drs_color;
                                        }
                                        if (ds_it->second.last_drs_any_color.image ==
                                            split_color.image) {
                                            ds_it->second.last_drs_any_color =
                                                ds_it->second.prev_last_drs_color;
                                        }
                                    }
                                }
                            }
                            if (split_color.image != VK_NULL_HANDLE) {
                                if (cs_off->last_drs_color.image == split_color.image) {
                                    cs_off->last_drs_color = cs_off->prev_last_drs_color;
                                }
                                if (cs_off->last_drs_any_color.image == split_color.image) {
                                    cs_off->last_drs_any_color = cs_off->prev_last_drs_color;
                                }
                            }
                        }
                        if (cmd_guard.owns_lock()) {
                            cmd_guard.unlock();
                        }
                    }
                    static std::mutex offscreen_log_mu;
                    static std::unordered_set<uint64_t> offscreen_logged;
                    const uint64_t log_key =
                        ui_fs_hash ^
                        (static_cast<uint64_t>(static_cast<uint32_t>(split_color.format)) *
                         0x9e3779b97f4a7c15ull);
                    bool should_log = false;
                    {
                        std::scoped_lock log_guard{offscreen_log_mu};
                        should_log = offscreen_logged.insert(log_key).second;
                    }
                    if (should_log) {
                        Log("bine-shader-mods: drs_viewport: UI split skipped (offscreen target "
                            "fs=%016llx fmt=%d %ux%u)\n",
                            static_cast<unsigned long long>(ui_fs_hash),
                            static_cast<int>(split_color.format), split_color.width,
                            split_color.height);
                    }
                } else if (!already_upscaled && !(at_draw_zero && !split_has_load) &&
                           (!has_depth_writes_in_frame || !split_color_was_shrunk)) {
                    if (!has_depth_writes_in_frame) {
                        std::scoped_lock guard{state.mutex};
                        CommandState* cs_off = LockCommandState(state, cmd, &cmd_guard, false);
                        if (cs_off != nullptr) {
                            cs_off->in_drs_pass = false;
                            cs_off->pass_is_3d_scene = false;
                            cs_off->cached_pass_scales_ready = false;
                            cs_off->cached_pass_jitter_ready = false;
                            cs_off->vp_sc_dirty = true;
                            if (cs_off->drs_passes > 0) {
                                --cs_off->drs_passes;
                            }
                            if (cs_off->device != VK_NULL_HANDLE) {
                                const auto ds_it = state.device_frames.find(cs_off->device);
                                if (ds_it != state.device_frames.end()) {
                                    if (ds_it->second.drs_passes_in_frame > 0) {
                                        --ds_it->second.drs_passes_in_frame;
                                    }
                                    FramePipeline::Synthesized::SetDrsPassesInFrame(
                                        ds_it->second.drs_passes_in_frame, cs_off->device);
                                }
                            }
                        }
                        if (cmd_guard.owns_lock()) {
                            cmd_guard.unlock();
                        }
                    }
                } else if (!already_upscaled) {
                    const DeviceData& d = Device(cmd);
                    const PFN_vkCmdEndRendering end_fn =
                        d.cmd_end_rendering != nullptr ? d.cmd_end_rendering
                                                       : d.cmd_end_rendering_khr;
                    const PFN_vkCmdBeginRendering begin_fn =
                        d.cmd_begin_rendering != nullptr ? d.cmd_begin_rendering
                                                         : d.cmd_begin_rendering_khr;
                    if (end_fn != nullptr && begin_fn != nullptr) {
                        const bool split_at_clear_draw0 = at_draw_zero && !split_has_load;
                        end_fn(cmd);
                        if (split_at_clear_draw0) {
                            if (has_prior_scene_color && has_depth_writes_in_frame) {
                                TryRunSynthesizedUpscalerBeforeUi(cmd, false, nullptr);
                            }
                        } else {
                            TryRunSynthesizedUpscalerBeforeUi(cmd, split_has_depth, &split_color);
                        }
                        bool rebegin_full_res = false;
                        VkRenderingFlags r_flags = 0;
                        VkRect2D r_area{};
                        uint32_t r_layers = 1;
                        uint32_t r_view_mask = 0;
                        std::vector<VkRenderingAttachmentInfo> r_colors;
                        bool r_has_depth = false;
                        VkRenderingAttachmentInfo r_depth{};
                        bool r_has_stencil = false;
                        VkRenderingAttachmentInfo r_stencil{};
                        VkDevice dev_for_heap = VK_NULL_HANDLE;
                        std::vector<VkImage> non_drs_written;
                        std::vector<VkImage> split_upscaled_attachments;
                        {
                            std::scoped_lock guard{state.mutex};
                            CommandState* cs_after = LockCommandState(state, cmd, &cmd_guard, false);
                            if (cs_after != nullptr) {
                                const auto ds_it = cs_after->device != VK_NULL_HANDLE
                                                       ? state.device_frames.find(cs_after->device)
                                                       : state.device_frames.end();
                                const uint64_t eff_frame =
                                    cs_after->recorded_frame != 0
                                        ? cs_after->recorded_frame
                                        : (ds_it != state.device_frames.end()
                                               ? ds_it->second.current_frame
                                               : 0);
                                const bool upscaled_now =
                                    cs_after->upscaled_in_cmd ||
                                    (ds_it != state.device_frames.end() &&
                                     ds_it->second.upscaled_in_current_frame &&
                                     ds_it->second.upscaled_frame == eff_frame);
                                rebegin_full_res = split_at_clear_draw0 || upscaled_now;
                                if (rebegin_full_res) {
                                    cs_after->in_drs_pass = false;
                                    cs_after->cached_pass_scales_ready = false;
                                    cs_after->cached_pass_jitter_ready = false;
                                    cs_after->cached_upscaled_in_frame = upscaled_now;
                                    cs_after->vp_sc_dirty = true;
                                    cs_after->graphics_bound_outside_pass = true;
                                    dev_for_heap = cs_after->device;
                                    if (DrsHeap::HeapMode(dev_for_heap) &&
                                        DrsCbvCensus::IsCapturing(dev_for_heap, eff_frame)) {
                                        DrsCbvCensus::PassCapture split_cap;
                                        split_cap.is_compute = false;
                                        split_cap.width = r_area.extent.width;
                                        split_cap.height = r_area.extent.height;
                                        split_cap.flags = DrsCbvCensus::kFlagUiSplit;
                                        cs_after->census_passes.push_back(std::move(split_cap));
                                    }
                                    bool skipped_color0 = false;
                                    for (VkImage img : cs_after->current_pass_attachments) {
                                        if (img == VK_NULL_HANDLE) {
                                            continue;
                                        }
                                        if (!split_at_clear_draw0 && !skipped_color0 &&
                                            img == split_color.image) {
                                            skipped_color0 = true;
                                            continue;
                                        }
                                        non_drs_written.push_back(img);
                                    }
                                    // After a real split upscale the attachments (depth, MRT 1..n) were
                                    // rendered at DRS size earlier in this frame: keep them DRS targets
                                    // for their pre-split readers (the GPU table is frame-wide) and mark
                                    // them upscaled so post-split readers use the POST table.
                                    if (!split_at_clear_draw0) {
                                        split_upscaled_attachments.swap(non_drs_written);
                                    }
                                    for (VkImage img : non_drs_written) {
                                        cs_after->drs_scaled_images.erase(img);
                                        if (ds_it != state.device_frames.end()) {
                                            ds_it->second.drs_scaled_images.erase(img);
                                        }
                                    }
                                    if (split_at_clear_draw0 && !has_prior_scene_color) {
                                        if (cs_after->last_drs_color.image == split_color.image) {
                                            cs_after->last_drs_color = cs_after->prev_last_drs_color;
                                        }
                                        if (ds_it != state.device_frames.end() &&
                                            ds_it->second.last_drs_color.image ==
                                                split_color.image) {
                                            ds_it->second.last_drs_color =
                                                ds_it->second.prev_last_drs_color;
                                        }
                                        if (cs_after->drs_passes > 0) {
                                            --cs_after->drs_passes;
                                        }
                                        if (cs_after->drs_passes == 0) {
                                            cs_after->had_drs_scene = false;
                                            cs_after->last_scene_pass_mrt = false;
                                            cs_after->last_drs_color = Frames::FrameImage{};
                                            cs_after->last_drs_any_color = Frames::FrameImage{};
                                            cs_after->last_drs_depth = Frames::FrameImage{};
                                            cs_after->current_pass_depth = Frames::FrameImage{};
                                            cs_after->current_pass_depth_writes = 0;
                                            cs_after->current_pass_scene_color_writes = 0;
                                            cs_after->scene_color_writes = 0;
                                            cs_after->drs_depth_candidates.clear();
                                        }
                                        if (ds_it != state.device_frames.end()) {
                                            if (ds_it->second.drs_passes_in_frame > 0) {
                                                --ds_it->second.drs_passes_in_frame;
                                            }
                                            if (ds_it->second.drs_passes_in_frame == 0) {
                                                ds_it->second.had_drs_scene_in_frame = false;
                                                ds_it->second.last_scene_pass_mrt_in_frame = false;
                                                ds_it->second.last_drs_color = Frames::FrameImage{};
                                                ds_it->second.last_drs_any_color =
                                                    Frames::FrameImage{};
                                                ds_it->second.last_drs_depth = Frames::FrameImage{};
                                                ds_it->second.drs_depth_candidates.clear();
                                                ds_it->second.recorded_drs_depth_candidates.clear();
                                                ds_it->second.recorded_scene_color_writes = 0;
                                                ds_it->second.submitted_scene_color_writes = 0;
                                            }
                                            FramePipeline::Synthesized::SetDrsPassesInFrame(
                                                ds_it->second.drs_passes_in_frame,
                                                cs_after->device);
                                        }
                                    }
                                }
                                r_flags =
                                    cs_after->saved_rendering_flags & ~VK_RENDERING_SUSPENDING_BIT;
                                r_area = rebegin_full_res
                                             ? cs_after->saved_render_area
                                             : VkRect2D{{0, 0},
                                                        {cs_after->pass_render_w != 0
                                                             ? cs_after->pass_render_w
                                                             : cs_after->saved_render_area.extent.width,
                                                         cs_after->pass_render_h != 0
                                                             ? cs_after->pass_render_h
                                                             : cs_after->saved_render_area.extent.height}};
                                r_layers = cs_after->saved_layer_count;
                                r_view_mask = cs_after->saved_view_mask;
                                r_colors = cs_after->saved_color_attachments;
                                if (!split_at_clear_draw0) {
                                    for (VkRenderingAttachmentInfo& att : r_colors) {
                                        if (att.imageView != VK_NULL_HANDLE) {
                                            att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                                        }
                                    }
                                }
                                r_has_depth = cs_after->saved_has_depth_attachment;
                                if (r_has_depth) {
                                    r_depth = cs_after->saved_depth_attachment;
                                    if (!split_at_clear_draw0) {
                                        r_depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                                    }
                                }
                                r_has_stencil = cs_after->saved_has_stencil_attachment;
                                if (r_has_stencil) {
                                    r_stencil = cs_after->saved_stencil_attachment;
                                    if (!split_at_clear_draw0) {
                                        r_stencil.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                                    }
                                }
                            }
                            if (cmd_guard.owns_lock()) {
                                cmd_guard.unlock();
                            }
                        }
                        if (dev_for_heap != VK_NULL_HANDLE && !non_drs_written.empty() &&
                            DrsHeap::HeapMode(dev_for_heap)) {
                            DrsHeap::NoteNonDrsImageWrites(dev_for_heap, non_drs_written);
                        }
                        if (dev_for_heap != VK_NULL_HANDLE && DrsHeap::HeapMode(dev_for_heap)) {
                            for (VkImage img : split_upscaled_attachments) {
                                DrsHeap::NoteUpscaledSource(dev_for_heap, img);
                            }
                        }
                        if (!r_colors.empty()) {
                            VkRenderingInfo ri{};
                            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
                            ri.flags = r_flags;
                            ri.renderArea = r_area;
                            ri.layerCount = r_layers;
                            ri.viewMask = r_view_mask;
                            ri.colorAttachmentCount = static_cast<uint32_t>(r_colors.size());
                            ri.pColorAttachments = r_colors.data();
                            ri.pDepthAttachment = r_has_depth ? &r_depth : nullptr;
                            ri.pStencilAttachment = r_has_stencil ? &r_stencil : nullptr;
                            begin_fn(cmd, &ri);
                            if (rebegin_full_res) {
                                AfterBeginRenderPass(cmd);
                            }
                        }
                    }
                }
                cs = LockCommandState(state, cmd, &cmd_guard, false);
                if (cs == nullptr) {
                    return;
                }
            }
        }
        const bool heap_mode = DrsHeap::HeapMode(cs->device);
        draw_heap_mode = heap_mode;
        if (Verdict::Vetoed(cs->device)) {
            // A MixedResolution veto lasts while frames still composite a persistent
            // full-resolution scene image. Resolving bound images can be expensive (with
            // VK_EXT_descriptor_buffer it reads descriptor bytes from mapped VRAM), so only the
            // first few draws of a scene-sized pass are checked.
            bool passive = false;
            if (!heap_mode && cs->bound_graphics != VK_NULL_HANDLE &&
                cs->bound_pipe_has_sampled_images && cs->pass_scene_sized &&
                cs->passive_checks_in_pass < kMaxPassiveChecksPerPass &&
                (cs->fullres_check_pipeline != cs->bound_graphics ||
                 cs->fullres_check_generation != cs->descriptor_generation) &&
                Verdict::VetoedForMixed(cs->device)) {
                cs->fullres_check_pipeline = cs->bound_graphics;
                cs->fullres_check_generation = cs->descriptor_generation;
                ++cs->passive_checks_in_pass;
                passive = true;
            }
            cmd_guard.unlock();
            if (passive) {
                PassivePersistentCheck(cmd);
            }
            return;
        }
        const bool want_jitter = cs->in_drs_pass && cs->pass_is_3d_scene &&
                                 !cs->jitter_suppressed && !cs->bound_pipe_depth_test_off &&
                                 FramePipeline::Synthesized::ViewportJitterInjection();
        if (want_jitter != cs->viewport_jitter_applied) {
            cs->vp_sc_dirty = true;
        }
        apply_vp_sc = cs->vp_sc_dirty;
        cs->current_pass_has_draws = true;
        if (cs->in_drs_pass && cs->pass_is_3d_scene) {
            ++cs->current_pass_draws;
        }
        if (!heap_mode && cs->bound_graphics != VK_NULL_HANDLE) {
            if (cs->in_drs_pass) {
                if (cs->pass_is_3d_scene && !cs->captured_pass_uniforms) {
                    need_uniforms = true;
                }
                if (cs->bound_pipe_has_sampled_images && cs->has_samplable_drs_images) {
                    need_sampled = !cs->mask_cache_valid ||
                                   cs->mask_cache_pipeline != cs->bound_graphics ||
                                   cs->mask_cache_generation != cs->descriptor_generation;
                }
            } else if (!cs->bound_pipe_skip_non_drs && cs->bound_pipe_has_sampled_images &&
                       (cs->had_drs_scene || cs->ds_had_drs_scene_cached)) {
                need_sampled = !cs->mask_cache_valid ||
                               cs->mask_cache_pipeline != cs->bound_graphics ||
                               cs->mask_cache_generation != cs->descriptor_generation;
            }
        } else if (heap_mode && cs->bound_graphics != VK_NULL_HANDLE &&
                   cs->in_drs_pass && cs->pass_is_3d_scene && !cs->captured_pass_uniforms &&
                   cs->bound_pipe_has_push_ubos) {
            need_heap_uniforms = true;
            heap_uniform_dev = cs->device;
            heap_uniform_pipe = cs->bound_graphics;
        }
        const bool need_obj_mv_probe =
            heap_mode && ObjectMvEnabled() && cs->in_drs_pass && cs->pass_is_3d_scene &&
            !cs->bound_pipe_depth_write_off && !cs->bound_pipe_depth_test_off &&
            !cs->bound_pipe_is_ui && !cs->bound_pipe_skip_non_drs &&
            cs->bound_graphics != VK_NULL_HANDLE &&
            cs->obj_mv_probed_pipes.count(reinterpret_cast<uint64_t>(cs->bound_graphics)) == 0 &&
            !DrsProjJitter::IsObjectMvProbed(cs->device, cs->bound_graphics);
        const bool record_proj_ubos =
            FramePipeline::Synthesized::ProjectionCpuJitterInjection() ||
            !cs->pass_is_3d_scene || cs->bound_pipe_depth_test_off || need_obj_mv_probe;
        // Shared camera CBV selection (stage 6d). projection_cpu patches every UBO slice, so it
        // keeps recording everything. The other modes only need the camera: once its
        // pipeline/set/binding key is known, only that binding is recorded; while the key is
        // unknown, at most the first kMaxCameraProbeRefs references per frame are recorded, and
        // nothing at all once the camera was already found for this frame.
        const bool key_filter_enabled =
            !FramePipeline::Synthesized::ProjectionCpuJitterInjection() && !need_obj_mv_probe;
        const bool camera_only_mode =
            !FramePipeline::Synthesized::ProjectionJitterInjection();
        const DrsProjJitter::CameraProbeHint& cam = cs->proj_jitter_camera;
        const bool cam_key_usable = key_filter_enabled && cam.key_fresh && cam.key.valid;
        const bool cam_pipeline_matches =
            !cam_key_usable || reinterpret_cast<uint64_t>(cs->bound_graphics) == cam.key.pipeline;
        const uint32_t probe_cap =
            (camera_only_mode && !need_obj_mv_probe) ? DrsProjJitter::kMaxCameraProbeRefs
                                                     : UINT32_MAX;
        if (heap_mode && record_proj_ubos &&
            (!(camera_only_mode && cam.found_this_frame) || need_obj_mv_probe) &&
            (!(cam_key_usable && !cam_pipeline_matches) || need_obj_mv_probe) &&
            !DrsProfile::ForceOff() &&
            cs->in_drs_pass && cs->bound_graphics != VK_NULL_HANDLE &&
            cs->bound_pipe_has_push_ubos && cs->pass_render_w != 0 &&
            cs->pass_render_h != 0 && cs->pass_display_w != 0) {
            if (need_obj_mv_probe) {
                cs->obj_mv_probed_pipes.insert(reinterpret_cast<uint64_t>(cs->bound_graphics));
            }
            const PushAddressUboBinding* slow_ubos =
                cs->bound_pipe_use_inline_push_ubos ? cs->bound_pipe_inline_push_ubos.data()
                                                    : cs->bound_pipe_push_ubos.data();
            const size_t slow_ubo_cnt =
                cs->bound_pipe_use_inline_push_ubos ? cs->bound_pipe_inline_push_ubo_count
                                                    : cs->bound_pipe_push_ubos.size();
            std::array<uint32_t, kMaxPassUniforms> heap_offsets{};
            std::array<uint32_t, kMaxPassUniforms> push_offsets{};
            std::array<uint32_t, kMaxPassUniforms> push_indices{};
            size_t heap_n = 0;
            size_t push_n = 0;
            for (size_t ui = 0; ui < slow_ubo_cnt; ++ui) {
                const PushAddressUboBinding& u = slow_ubos[ui];
                if (cam_key_usable && (u.set != cam.key.set || u.binding != cam.key.binding)) {
                    continue;
                }
                if (u.kind == PushAddressMappingKind::kHeapPushIndex) {
                    if (heap_n < kMaxPassUniforms) {
                        heap_offsets[heap_n++] = static_cast<uint32_t>(ui);
                    }
                } else if (u.kind == PushAddressMappingKind::kPushAddress) {
                    if (push_n < kMaxPassUniforms) {
                        push_offsets[push_n++] = static_cast<uint32_t>(ui);
                    }
                }
            }
            if (heap_n > 0) {
                std::array<uint32_t, kMaxPassUniforms> raw_push_offsets{};
                for (size_t i = 0; i < heap_n; ++i) {
                    raw_push_offsets[i] = slow_ubos[heap_offsets[i]].push_offset;
                }
                uint64_t heap_base = 0;
                uint64_t heap_size = 0;
                DrsHeap::ReadHeapPushOffsets(cmd, raw_push_offsets.data(), heap_n, &heap_base,
                                             &heap_size, push_indices.data());
                if (heap_base != 0) {
                    for (size_t i = 0; i < heap_n; ++i) {
                        if (cs->proj_jitter_refs.size() >= probe_cap) {
                            break;
                        }
                        const PushAddressUboBinding& u = slow_ubos[heap_offsets[i]];
                        const uint64_t byte_off =
                            static_cast<uint64_t>(push_indices[i]) * u.heap_index_stride +
                            u.heap_offset;
                        if (heap_size == 0 || byte_off < heap_size) {
                            if (cs->proj_jitter_seen_heap_offsets
                                    .insert(DrsProjJitter::SliceKey{heap_base, byte_off})
                                    .second) {
                                DrsProjJitter::DrawUboRef ref;
                                ref.pipeline = cs->bound_graphics;
                                ref.set = u.set;
                                ref.binding = u.binding;
                                ref.is_heap_push = true;
                                ref.heap_base = heap_base;
                                ref.heap_byte_offset = byte_off;
                                ref.render_w = cs->pass_render_w;
                                ref.render_h = cs->pass_render_h;
                                ref.display_w = cs->pass_display_w;
                                ref.y_flipped = cs->viewport_y_flipped;
                                ref.for_object_mv_probe = need_obj_mv_probe;
                                cs->proj_jitter_refs.push_back(ref);
                            }
                        }
                    }
                }
            }
            if (push_n > 0) {
                std::array<uint32_t, kMaxPassUniforms> raw_push_offsets{};
                std::array<uint64_t, kMaxPassUniforms> addrs{};
                for (size_t i = 0; i < push_n; ++i) {
                    raw_push_offsets[i] = slow_ubos[push_offsets[i]].push_offset;
                }
                DrsHeap::ReadPushAddresses(cmd, raw_push_offsets.data(), push_n, addrs.data());
                for (size_t i = 0; i < push_n; ++i) {
                    if (cs->proj_jitter_refs.size() >= probe_cap) {
                        break;
                    }
                    if (addrs[i] != 0 &&
                        cs->proj_jitter_seen_push_addrs.insert(addrs[i]).second) {
                        const PushAddressUboBinding& u = slow_ubos[push_offsets[i]];
                        DrsProjJitter::DrawUboRef ref;
                        ref.pipeline = cs->bound_graphics;
                        ref.set = u.set;
                        ref.binding = u.binding;
                        ref.is_heap_push = false;
                        ref.push_addr = addrs[i];
                        ref.render_w = cs->pass_render_w;
                        ref.render_h = cs->pass_render_h;
                        ref.display_w = cs->pass_display_w;
                        ref.y_flipped = cs->viewport_y_flipped;
                        ref.for_object_mv_probe = need_obj_mv_probe;
                        cs->proj_jitter_refs.push_back(ref);
                    }
                }
            }
        }
        if (heap_mode && DrsCbvCensus::IsCapturing(cs->device, cs->recorded_frame)) {
            if (cs->census_passes.empty()) {
                DrsCbvCensus::PassCapture cap;
                cap.width = cs->pass_display_w;
                cap.height = cs->pass_display_h;
                cap.flags = (cs->in_drs_pass ? DrsCbvCensus::kFlagDrs : 0u) |
                            (cs->pass_is_3d_scene ? DrsCbvCensus::kFlagScene : 0u) |
                            (cs->current_pass_is_mrt ? DrsCbvCensus::kFlagMrt : 0u);
                cs->census_passes.push_back(std::move(cap));
            }
            DrsCbvCensus::PassCapture& cpass = cs->census_passes.back();
            ++cpass.draws;
            if (cpass.first_fs_hash == 0) {
                cpass.first_fs_hash = cs->bound_pipe_fs_hash;
            }
            if (cs->bound_graphics != VK_NULL_HANDLE && cs->bound_pipe_has_push_ubos &&
                cs->census_ubo_refs < DrsCbvCensus::kMaxCensusUboRefs) {
                need_census_ubos = true;
                heap_uniform_dev = cs->device;
                heap_uniform_pipe = cs->bound_graphics;
            }
        }
        if (need_sampled) {
            sampled.swap(cs->scratch_sampled);
            dummy_storage.swap(cs->scratch_storage);
            sampled.clear();
            dummy_storage.clear();
            mask.keys.swap(cs->scratch_mask.keys);
            mask.keys.clear();
        }
        if (need_uniforms || need_heap_uniforms) {
            bound_uniforms.swap(cs->scratch_uniforms);
            bound_uniforms.clear();
        }
        // A DRS pass sampling a full-resolution input of this frame reads its top-left corner
        // (pixel-coordinate fetches are scaled to the render viewport). Checked once per bind
        // state and only while such inputs exist, so normal frames pay nothing.
        if (!heap_mode && cs->in_drs_pass && cs->fullres_known && !cs->mixed_res &&
            cs->passive_checks_in_pass < kMaxPassiveChecksPerPass &&
            cs->bound_graphics != VK_NULL_HANDLE && cs->bound_pipe_has_sampled_images &&
            (cs->fullres_check_pipeline != cs->bound_graphics ||
             cs->fullres_check_generation != cs->descriptor_generation)) {
            cs->fullres_check_pipeline = cs->bound_graphics;
            ++cs->passive_checks_in_pass;
            cs->fullres_check_generation = cs->descriptor_generation;
            need_fullres_check = true;
        }
    }

    if (need_fullres_check) {
        CheckDrsDrawSamplesFullres(cmd);
    }

    if (!need_uniforms && !need_sampled && !need_heap_uniforms && !need_census_ubos) {
        if (apply_vp_sc) {
            ApplyActiveViewportScissor(cmd);
        }
        return;
    }

    DrsProfile::Scope prof_slow{DrsProfile::kDrawSlow};
    if (need_uniforms || need_sampled) {
        Frames::QueryBoundResources(cmd, false, need_sampled ? &sampled : nullptr,
                                    need_sampled ? &dummy_storage : nullptr,
                                    need_uniforms ? &bound_uniforms : nullptr, nullptr, nullptr);
    }
    std::vector<PendingHeapUboCandidate> pending_heap_candidates;
    std::vector<DrsCbvCensus::UboRefCapture> census_refs;
    if (need_heap_uniforms || need_census_ubos) {
        std::vector<PushAddressUboBinding> push_ubos;
        std::vector<PushAddressUboBinding> heap_push_ubos;
        {
            GlobalState& state = State();
            std::shared_lock read_guard{state.mutex};
            const auto pit = state.graphics_pipelines.find(heap_uniform_pipe);
            if (pit != state.graphics_pipelines.end()) {
                for (const PushAddressUboBinding& u : pit->second.push_address_ubos) {
                    if (u.kind == PushAddressMappingKind::kPushAddress) {
                        if (push_ubos.size() < kMaxPassUniforms) {
                            push_ubos.push_back(u);
                        }
                    } else if (u.kind == PushAddressMappingKind::kHeapPushIndex) {
                        if (heap_push_ubos.size() < kMaxPassUniforms) {
                            heap_push_ubos.push_back(u);
                        }
                    }
                }
            }
        }
        if (!push_ubos.empty()) {
            std::array<uint32_t, kMaxPassUniforms> offsets{};
            std::array<uint64_t, kMaxPassUniforms> addrs{};
            std::array<DrsHeap::ResolvedBufferAddress, kMaxPassUniforms> resolved{};
            const size_t n = push_ubos.size();
            for (size_t i = 0; i < n; ++i) {
                offsets[i] = push_ubos[i].push_offset;
            }
            DrsHeap::ReadPushAddresses(cmd, offsets.data(), n, addrs.data());
            if (need_census_ubos) {
                for (size_t i = 0; i < n; ++i) {
                    if (addrs[i] != 0) {
                        DrsCbvCensus::UboRefCapture ref;
                        ref.set = push_ubos[i].set;
                        ref.binding = push_ubos[i].binding;
                        ref.is_heap_push = false;
                        ref.push_addr = addrs[i];
                        census_refs.push_back(ref);
                    }
                }
            }
            if (need_heap_uniforms) {
                DrsHeap::ResolveBufferAddresses(heap_uniform_dev, addrs.data(), n, resolved.data());
                for (size_t i = 0; i < n; ++i) {
                    if (resolved[i].buffer == VK_NULL_HANDLE ||
                        resolved[i].offset >= resolved[i].buffer_size) {
                        continue;
                    }
                    const VkDeviceSize remaining = resolved[i].buffer_size - resolved[i].offset;
                    const VkDeviceSize range = std::min<VkDeviceSize>(remaining, 65536ull);
                    bound_uniforms.push_back(Frames::FrameUniform{
                        push_ubos[i].set, push_ubos[i].binding, resolved[i].buffer,
                        resolved[i].offset, range, false});
                }
            }
        }
        if (!heap_push_ubos.empty()) {
            std::array<uint32_t, kMaxPassUniforms> offsets{};
            std::array<uint32_t, kMaxPassUniforms> push_indices{};
            const size_t n = heap_push_ubos.size();
            for (size_t i = 0; i < n; ++i) {
                offsets[i] = heap_push_ubos[i].push_offset;
            }
            uint64_t heap_base = 0;
            uint64_t heap_size = 0;
            DrsHeap::ReadHeapPushOffsets(cmd, offsets.data(), n, &heap_base, &heap_size,
                                         push_indices.data());
            if (heap_base != 0) {
                for (size_t i = 0; i < n; ++i) {
                    const uint64_t byte_off =
                        static_cast<uint64_t>(push_indices[i]) *
                            heap_push_ubos[i].heap_index_stride +
                        heap_push_ubos[i].heap_offset;
                    if (heap_size == 0 || byte_off < heap_size) {
                        if (need_heap_uniforms) {
                            pending_heap_candidates.push_back(PendingHeapUboCandidate{
                                heap_push_ubos[i].set, heap_push_ubos[i].binding, heap_base,
                                byte_off});
                        }
                        if (need_census_ubos) {
                            DrsCbvCensus::UboRefCapture ref;
                            ref.set = heap_push_ubos[i].set;
                            ref.binding = heap_push_ubos[i].binding;
                            ref.is_heap_push = true;
                            ref.heap_base = heap_base;
                            ref.heap_byte_offset = byte_off;
                            census_refs.push_back(ref);
                        }
                    }
                }
            }
        }
    }
    VkPipeline rebind = VK_NULL_HANDLE;
    VkPipeline mask_pipeline = VK_NULL_HANDLE;
    bool mask_scaled_viewport = false;
    float pass_scale_x = 0.0f;
    float pass_scale_y = 0.0f;
    const bool need_write_device_uniforms =
        (need_uniforms || need_heap_uniforms) && !bound_uniforms.empty();
    {
        GlobalState& state = State();
        std::unique_lock<std::shared_mutex> write_guard;
        std::shared_lock<std::shared_mutex> read_guard;
        if (need_write_device_uniforms) {
            write_guard = std::unique_lock<std::shared_mutex>{state.mutex};
        } else {
            read_guard = std::shared_lock<std::shared_mutex>{state.mutex};
        }
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
        if (cs != nullptr) {
            if (!census_refs.empty() && !cs->census_passes.empty()) {
                DrsCbvCensus::PassCapture& cpass = cs->census_passes.back();
                for (const DrsCbvCensus::UboRefCapture& ref : census_refs) {
                    DrsCbvCensus::AddUniqueUboRef(&cpass, &cs->census_ubo_refs, ref);
                }
            }
            if (cs->in_drs_pass && cs->pass_is_3d_scene) {
                if (!need_heap_uniforms || !bound_uniforms.empty() ||
                    !pending_heap_candidates.empty()) {
                    cs->captured_pass_uniforms = true;
                }
                if (!pending_heap_candidates.empty()) {
                    if (cs->current_pass_pending_heap_ubos.empty()) {
                        cs->current_pass_pending_heap_ubos = pending_heap_candidates;
                    }
                    if (cs->pending_heap_ubos.empty()) {
                        cs->pending_heap_ubos = cs->current_pass_pending_heap_ubos;
                        cs->pending_heap_ubos_draws = cs->current_pass_draws;
                        cs->pending_heap_ubos_mrt = cs->current_pass_is_mrt;
                    }
                }
                if (!bound_uniforms.empty()) {
                    if (cs->current_pass_uniforms.empty()) {
                        cs->current_pass_uniforms = bound_uniforms;
                        if (cs->current_pass_uniforms.size() > kMaxPassUniforms) {
                            cs->current_pass_uniforms.resize(kMaxPassUniforms);
                        }
                    } else {
                        for (const Frames::FrameUniform& u : bound_uniforms) {
                            bool replaced = false;
                            for (Frames::FrameUniform& existing : cs->current_pass_uniforms) {
                                if (existing.set == u.set && existing.binding == u.binding) {
                                    existing = u;
                                    replaced = true;
                                    break;
                                }
                            }
                            if (!replaced && cs->current_pass_uniforms.size() < kMaxPassUniforms) {
                                cs->current_pass_uniforms.push_back(u);
                            }
                        }
                    }
                    if (cs->last_scene_uniforms.empty()) {
                        cs->last_scene_uniforms = cs->current_pass_uniforms;
                        if (cs->device != VK_NULL_HANDLE) {
                            FrameStateForLocked(state, cs->device).last_scene_uniforms =
                                cs->last_scene_uniforms;
                        }
                    }
                }
            }
            if (need_sampled && cs->bound_graphics != VK_NULL_HANDLE) {
                const auto ds_it =
                    cs->device != VK_NULL_HANDLE ? state.device_frames.find(cs->device)
                                                 : state.device_frames.end();
                const DeviceFrameState* ds =
                    ds_it != state.device_frames.end() ? &ds_it->second : nullptr;
                bool all_bindings_fallback = BuildDrsBindingMask(*cs, ds, sampled, &mask);
                if (!all_bindings_fallback && mask.empty() && sampled.empty()) {
                    const auto pit = state.graphics_pipelines.find(cs->bound_graphics);
                    const bool had_drs_scene =
                        cs->in_drs_pass || cs->had_drs_scene ||
                        (ds != nullptr && ds->had_drs_scene_in_frame);
                    const bool already_upscaled =
                        cs->upscaled_in_cmd ||
                        (ds != nullptr && ds->upscaled_in_current_frame &&
                         ds->upscaled_frame == ds->current_frame);
                    if (pit != state.graphics_pipelines.end() && had_drs_scene &&
                        pit->second.has_sampled_image_bindings) {
                        const size_t drs_imgs =
                            cs->drs_scaled_images.size() +
                            (ds != nullptr ? ds->drs_scaled_images.size() : 0);
                        LogAllBindingsFallbackOnce(
                            cmd, sampled.size(), drs_imgs, mask.keys.size(),
                            static_cast<uint32_t>(pit->second.stage_code.size()),
                            pit->second.libraries.size(), pit->second.has_fragment_stage);
                        if (!cs->in_drs_pass && !already_upscaled && cs->pass_scene_sized) {
                            Verdict::NoteUnresolved(cs->device, Verdict::Reason::BlindConsumer,
                                                    cs->pass_display_w, cs->pass_display_h,
                                                    VK_FORMAT_UNDEFINED);
                        }
                    }
                }
                if (all_bindings_fallback) {
                    mask.keys.assign(1, kAllBindingsMaskKey);
                }
                // A DRS pass sampling a scene-sized image that no pass of this frame rendered
                // reads a persistent full-resolution scene copy: pixel-coordinate fetches land in
                // its top-left corner and the composite shows that corner zoomed.
                if (cs->in_drs_pass && !cs->mixed_res && ds != nullptr &&
                    (cs->recorded_frame == 0 || cs->recorded_frame == ds->current_frame)) {
                    const uint32_t scene_w = cs->scene_display_w != 0
                                                 ? cs->scene_display_w
                                                 : ds->scene_display_w_in_frame;
                    const uint32_t scene_h = cs->scene_display_w != 0
                                                 ? cs->scene_display_h
                                                 : ds->scene_display_h_in_frame;
                    for (const Frames::FrameImage& img : sampled) {
                        if (scene_w != 0 && img.width == scene_w && img.height == scene_h &&
                            !IsDrsImage(*cs, ds, img.image) &&
                            ds->fullres_images.count(img.image) == 0) {
                            cs->pending_persistent_image = img.image;
                            NoteMixedLocked(*cs, nullptr, cmd, kMixedPersistent, img.width,
                                            img.height, img.format);
                            break;
                        }
                    }
                }
                if (TraceEnabled()) {
                    for (const Frames::FrameImage& img : sampled) {
                        if (cs->trace_samples_in_pass >= 8) {
                            break;
                        }
                        ++cs->trace_samples_in_pass;
                        const uint32_t flags =
                            (cs->in_drs_pass ? kTfDrs : 0u) |
                            (IsDrsImage(*cs, ds, img.image) ? kTfTouchesDrs : 0u) |
                            (cs->upscaled_in_cmd ? kTfAlreadyUpscaled : 0u) |
                            (all_bindings_fallback ? kTfMixed : 0u);
                        TraceEvent(kTraceSample, cmd, cs->recorded_frame,
                                   ds != nullptr ? ds->current_frame : 0, img.width, img.height,
                                   img.format, flags, static_cast<uint32_t>(mask.keys.size()),
                                   img.image);
                    }
                }
                cs->mask_cache_valid = true;
                cs->mask_cache_pipeline = cs->bound_graphics;
                cs->mask_cache_generation = cs->descriptor_generation;
                cs->mask_cache.keys = mask.keys;
                const auto pit = state.graphics_pipelines.find(cs->bound_graphics);
                if (pit != state.graphics_pipelines.end() && !mask.empty()) {
                    mask_pipeline = cs->bound_graphics;
                    mask_scaled_viewport = cs->in_drs_pass;
                    if (cs->pass_display_w != 0 && cs->pass_display_h != 0 &&
                        cs->pass_render_w != 0 && cs->pass_render_h != 0) {
                        pass_scale_x =
                            static_cast<float>(cs->pass_render_w) / cs->pass_display_w;
                        pass_scale_y =
                            static_cast<float>(cs->pass_render_h) / cs->pass_display_h;
                    } else if (cs->scene_display_w != 0 && cs->scene_display_h != 0) {
                        float raw_sx = 1.0f, raw_sy = 1.0f, sx = 1.0f, sy = 1.0f;
                        uint32_t rw = 0, rh = 0, dw = 0, dh = 0;
                        ResolveExtentsLocked(state, cs->scene_display_w, cs->scene_display_h, &rw,
                                             &rh, &dw, &dh, &sx, &sy, &raw_sx, &raw_sy);
                        const uint32_t srw = FramePipeline::Synthesized::ScaledEven(
                            cs->scene_display_w, raw_sx);
                        const uint32_t srh = FramePipeline::Synthesized::ScaledEven(
                            cs->scene_display_h, raw_sy);
                        if (srw != 0 && srh != 0) {
                            pass_scale_x =
                                static_cast<float>(srw) / static_cast<float>(cs->scene_display_w);
                            pass_scale_y =
                                static_cast<float>(srh) / static_cast<float>(cs->scene_display_h);
                        }
                    }
                }
            }
            if (need_sampled) {
                sampled.clear();
                dummy_storage.clear();
                cs->scratch_sampled.swap(sampled);
                cs->scratch_storage.swap(dummy_storage);
            }
            if (need_uniforms || need_heap_uniforms) {
                bound_uniforms.clear();
                cs->scratch_uniforms.swap(bound_uniforms);
            }
            apply_vp_sc = cs->vp_sc_dirty;
        }
    }

    if (mask_pipeline != VK_NULL_HANDLE) {
        const VkPipeline variant = GetOrCreateMaskedGraphicsVariant(
            mask_pipeline, mask, mask_scaled_viewport, pass_scale_x, pass_scale_y);
        if (variant != VK_NULL_HANDLE) {
            GlobalState& state = State();
            std::shared_lock guard{state.mutex};
            std::unique_lock<std::mutex> cmd_guard;
            CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
            if (cs != nullptr) {
                if (variant != cs->active_hw_graphics) {
                    cs->active_hw_graphics = variant;
                    const auto pit = state.graphics_pipelines.find(cs->bound_graphics);
                    const bool has_dyn_vp_sc =
                        pit != state.graphics_pipelines.end() &&
                        (pit->second.has_dynamic_viewport ||
                         pit->second.has_dynamic_viewport_with_count) &&
                        (pit->second.has_dynamic_scissor ||
                         pit->second.has_dynamic_scissor_with_count);
                    if (!has_dyn_vp_sc) {
                        cs->vp_sc_dirty = true;
                    }
                    rebind = variant;
                }
                apply_vp_sc = cs->vp_sc_dirty;
            }
        } else {
            mask_pipeline = VK_NULL_HANDLE;
        }
    }
    if (need_sampled) {
        GlobalState& state = State();
        std::unique_lock<std::mutex> cmd_guard;
        if (CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false); cs != nullptr) {
            mask.keys.clear();
            cs->scratch_mask.keys.swap(mask.keys);
        }
    }
    // Heap mode chooses its PRE/POST heap variants on bind; the descriptor-set fallback below
    // (drs_viewport_only / original) would replace them for this draw.
    if (!draw_heap_mode && rebind == VK_NULL_HANDLE && mask_pipeline == VK_NULL_HANDLE) {
        GlobalState& state = State();
        std::shared_lock guard{state.mutex};
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
        if (cs != nullptr) {
            const auto pit = state.graphics_pipelines.find(cs->bound_graphics);
            const bool has_dyn_vp_sc =
                pit != state.graphics_pipelines.end() &&
                (pit->second.has_dynamic_viewport ||
                 pit->second.has_dynamic_viewport_with_count) &&
                (pit->second.has_dynamic_scissor ||
                 pit->second.has_dynamic_scissor_with_count);
            if (cs->in_drs_pass && pit != state.graphics_pipelines.end()) {
                const VkPipeline desired = pit->second.drs_viewport_only != VK_NULL_HANDLE
                                               ? pit->second.drs_viewport_only
                                               : pit->second.original;
                if (desired != VK_NULL_HANDLE && desired != cs->active_hw_graphics) {
                    cs->active_hw_graphics = desired;
                    if (!has_dyn_vp_sc) {
                        cs->vp_sc_dirty = true;
                    }
                    rebind = desired;
                }
            } else if (!cs->in_drs_pass && pit != state.graphics_pipelines.end() &&
                       cs->active_hw_graphics != pit->second.original &&
                       pit->second.original != VK_NULL_HANDLE) {
                cs->active_hw_graphics = pit->second.original;
                if (!has_dyn_vp_sc) {
                    cs->vp_sc_dirty = true;
                }
                rebind = pit->second.original;
            }
            apply_vp_sc = cs->vp_sc_dirty;
        }
    }
    if (rebind != VK_NULL_HANDLE && Device(cmd).cmd_bind_pipeline != nullptr) {
        Device(cmd).cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, rebind);
    }
    if (apply_vp_sc) {
        ApplyActiveViewportScissor(cmd);
    }
}

bool AdjustDispatch(VkCommandBuffer cmd, uint32_t* group_x, uint32_t* group_y,
                    uint32_t* /*group_z*/) {
    DrsProfile::Scope prof_scope{DrsProfile::kDispatch};
    if (!Active() || group_x == nullptr || group_y == nullptr) {
        return false;
    }
    bool heap_mode = false;
    {
        GlobalState& state = State();
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
        if (cs != nullptr && (cs->in_pass || cs->upscaled_in_cmd || Verdict::Vetoed(cs->device))) {
            return false;
        }
        const VkDevice dev =
            (cs != nullptr && cs->device != VK_NULL_HANDLE) ? cs->device : Device(cmd).device;
        heap_mode = DrsHeap::HeapMode(dev);
    }
    std::vector<Frames::FrameImage> sampled;
    std::vector<Frames::FrameImage> storage;
    std::vector<Frames::FrameUniform> uniforms;
    uint32_t pass_count = 0;
    bool frame_had_hdr = false;
    if (!heap_mode) {
        Frames::QueryBoundResources(cmd, true, &sampled, &storage, &uniforms, &pass_count,
                                    &frame_had_hdr);
    }

    VkPipeline drs_pipe = VK_NULL_HANDLE;
    VkPipeline compute_mask_pipeline = VK_NULL_HANDLE;
    VkPipeline heap_compute_pipeline = VK_NULL_HANDLE;
    bool heap_compute_post_upscale = false;
    DrsBindingMask compute_mask;
    bool should_scale = false;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        std::unique_lock<std::mutex> cmd_guard;
        CommandState& cs = *LockCommandState(state, cmd, &cmd_guard, true);
        if (cs.device == VK_NULL_HANDLE) {
            cs.device = Device(cmd).device;
        }
        const VkDevice device = cs.device;
        DeviceFrameState& ds = FrameStateForLocked(state, device);
        SyncFrameNumberLocked(ds, device);
        AdoptCurrentFrameLocked(cs, ds);
        MergePendingPersistentLocked(cs, ds);
        if (cs.recorded_frame == 0) {
            cs.recorded_frame = ds.current_frame;
        }
        const uint64_t cur_frame = cs.recorded_frame;
        if (ds.presented_frames == 0) {
            DrsCbvCensus::PollTrigger(device, cur_frame);
        }
        if (heap_mode && DrsCbvCensus::IsCapturing(device, cur_frame)) {
            DrsCbvCensus::PassCapture cap;
            cap.is_compute = true;
            cap.width = *group_x;
            cap.height = *group_y;
            cap.depth_z = 1;
            cap.draws = 1;
            if (cs.bound_compute != VK_NULL_HANDLE) {
                const auto cit = state.compute_pipelines.find(cs.bound_compute);
                if (cit != state.compute_pipelines.end() &&
                    !cit->second.push_address_ubos.empty()) {
                    for (const PushAddressUboBinding& u : cit->second.push_address_ubos) {
                        if (u.kind == PushAddressMappingKind::kPushAddress) {
                            uint64_t addr = 0;
                            DrsHeap::ReadPushAddresses(cmd, &u.push_offset, 1, &addr);
                            if (addr != 0) {
                                DrsCbvCensus::UboRefCapture ref;
                                ref.set = u.set;
                                ref.binding = u.binding;
                                ref.is_heap_push = false;
                                ref.push_addr = addr;
                                DrsCbvCensus::AddUniqueUboRef(&cap, &cs.census_ubo_refs, ref);
                            }
                        } else if (u.kind == PushAddressMappingKind::kHeapPushIndex) {
                            uint64_t heap_base = 0, heap_size = 0;
                            uint32_t idx = 0;
                            DrsHeap::ReadHeapPushOffsets(cmd, &u.push_offset, 1, &heap_base,
                                                         &heap_size, &idx);
                            if (heap_base != 0) {
                                const uint64_t byte_off =
                                    static_cast<uint64_t>(idx) * u.heap_index_stride +
                                    u.heap_offset;
                                if (heap_size == 0 || byte_off < heap_size) {
                                    DrsCbvCensus::UboRefCapture ref;
                                    ref.set = u.set;
                                    ref.binding = u.binding;
                                    ref.is_heap_push = true;
                                    ref.heap_base = heap_base;
                                    ref.heap_byte_offset = byte_off;
                                    DrsCbvCensus::AddUniqueUboRef(&cap, &cs.census_ubo_refs, ref);
                                }
                            }
                        }
                    }
                }
            }
            cs.census_passes.push_back(std::move(cap));
        }
        ds.had_pass_or_dispatch_in_frame = true;
        cs.ds_had_drs_scene_cached = ds.had_drs_scene_in_frame;
        cs.had_pass_or_dispatch = true;
        const bool already_upscaled =
            cs.upscaled_in_cmd || (ds.upscaled_in_current_frame && ds.upscaled_frame == cur_frame);
        const bool had_drs_scene = cs.had_drs_scene || ds.had_drs_scene_in_frame;
        const uint32_t eff_scene_w =
            cs.scene_display_w != 0 ? cs.scene_display_w : ds.scene_display_w_in_frame;
        const uint32_t eff_scene_h =
            cs.scene_display_h != 0 ? cs.scene_display_h : ds.scene_display_h_in_frame;
        FramePipeline::Synthesized::SetDrsUpscaledInFrame(
            already_upscaled, already_upscaled ? cur_frame : UINT64_MAX, device);
        if (cs.in_pass || (!heap_mode && already_upscaled)) {
            return false;
        }
        uint32_t base_render_w = 0, base_render_h = 0, base_display_w = 0, base_display_h = 0;
        float scale_x = 1.0f, scale_y = 1.0f;
        ResolveExtentsLocked(state, 0, 0, &base_render_w, &base_render_h, &base_display_w,
                             &base_display_h, &scale_x, &scale_y);
        uint32_t display_w = eff_scene_w != 0 ? eff_scene_w : base_display_w;
        uint32_t display_h = eff_scene_h != 0 ? eff_scene_h : base_display_h;
        uint32_t render_w = eff_scene_w != 0
                                ? FramePipeline::Synthesized::ScaledEven(display_w, scale_x)
                                : base_render_w;
        uint32_t render_h = eff_scene_h != 0
                                ? FramePipeline::Synthesized::ScaledEven(display_h, scale_y)
                                : base_render_h;
        if (display_w == 0 || display_h == 0 || (render_w >= display_w && render_h >= display_h)) {
            return false;
        }
        for (const Frames::FrameImage& img : storage) {
            if (base_display_w != 0 && base_display_h != 0 &&
                (img.width > base_display_w || img.height > base_display_h)) {
                return false;
            }
        }
        uint32_t local_x = 0;
        uint32_t local_y = 0;
        if (cs.bound_compute != VK_NULL_HANDLE) {
            const auto cit = state.compute_pipelines.find(cs.bound_compute);
            if (cit != state.compute_pipelines.end()) {
                local_x = cit->second.local_size[0];
                local_y = cit->second.local_size[1];
            }
        }
        bool touches_drs_image = false;
        for (const Frames::FrameImage& img : sampled) {
            if (cs.drs_scaled_images.count(img.image) != 0 ||
                ds.drs_scaled_images.count(img.image) != 0) {
                touches_drs_image = true;
                break;
            }
        }
        if (touches_drs_image && cs.bound_compute != VK_NULL_HANDLE) {
            const bool unnamed = BuildDrsBindingMask(cs, &ds, sampled, &compute_mask);
            if (unnamed) {
                compute_mask.keys.assign(1, kAllBindingsMaskKey);
            }
            compute_mask_pipeline = cs.bound_compute;
        }
        bool untracked_sampling_dispatch = false;
        if (!heap_mode && !touches_drs_image && sampled.empty() && had_drs_scene &&
            cs.bound_compute != VK_NULL_HANDLE) {
            const auto cit = state.compute_pipelines.find(cs.bound_compute);
            if (cit != state.compute_pipelines.end() &&
                cit->second.has_sampled_image_bindings) {
                untracked_sampling_dispatch = true;
                Verdict::NoteUnresolved(device, Verdict::Reason::BlindConsumer, display_w,
                                        display_h, VK_FORMAT_UNDEFINED);
            }
        }
        bool writes_display_storage = false;
        for (const Frames::FrameImage& img : storage) {
            const bool matches_scene_or_display =
                (img.width <= base_display_w && img.height <= base_display_h) &&
                ((img.width == display_w && img.height == display_h) ||
                 (img.width == base_display_w && img.height == base_display_h));
            if (matches_scene_or_display && !IsSdrDisplayFormat(img.format)) {
                writes_display_storage = true;
                if (img.width != display_w || img.height != display_h) {
                    display_w = img.width;
                    display_h = img.height;
                    render_w = FramePipeline::Synthesized::ScaledEven(display_w, scale_x);
                    render_h = FramePipeline::Synthesized::ScaledEven(display_h, scale_y);
                }
            }
        }
        const bool screen_sized_groups =
            local_x > 0 && local_y > 0 && (*group_x * local_x >= display_w) &&
            (*group_y * local_y >= display_h) &&
            (base_display_w == 0 || *group_x * local_x <= base_display_w + local_x) &&
            (base_display_h == 0 || *group_y * local_y <= base_display_h + local_y);
        if (!already_upscaled && !Verdict::Vetoed(device) && !untracked_sampling_dispatch &&
            (touches_drs_image ||
             (had_drs_scene && (writes_display_storage || screen_sized_groups)))) {
            should_scale = true;
            if (local_x > 0 && *group_x * local_x >= display_w) {
                *group_x = (render_w + local_x - 1) / local_x;
            } else {
                *group_x = std::max<uint32_t>(
                    1u, static_cast<uint32_t>(std::ceil(static_cast<double>(*group_x) * scale_x)));
            }
            if (local_y > 0 && *group_y * local_y >= display_h) {
                *group_y = (render_h + local_y - 1) / local_y;
            } else {
                *group_y = std::max<uint32_t>(
                    1u, static_cast<uint32_t>(std::ceil(static_cast<double>(*group_y) * scale_y)));
            }
            ++ds.drs_passes_in_frame;
            cs.drs_passes = ds.drs_passes_in_frame;
            FramePipeline::Synthesized::SetDrsPassesInFrame(ds.drs_passes_in_frame, device);
            for (const Frames::FrameImage& img : storage) {
                const bool matches_scene_or_display =
                    (img.width <= base_display_w && img.height <= base_display_h) &&
                    ((img.width == display_w && img.height == display_h) ||
                     (img.width == base_display_w && img.height == base_display_h));
                if (img.image != VK_NULL_HANDLE && matches_scene_or_display &&
                    IsImageEligibleForDrsLocked(state, img.image, false)) {
                    cs.drs_scaled_images.insert(img.image);
                    ds.drs_scaled_images.insert(img.image);
                    if (IsSupportedUpscalerColorFormat(img.format)) {
                        cs.last_drs_color = img;
                        ds.last_drs_color = img;
                    }
                    cs.last_drs_any_color = img;
                    ds.last_drs_any_color = img;
                    const auto layout_it = state.image_layouts.find(img.image);
                    if (layout_it == state.image_layouts.end() ||
                        layout_it->second == VK_IMAGE_LAYOUT_UNDEFINED) {
                        state.image_layouts[img.image] = VK_IMAGE_LAYOUT_GENERAL;
                    }
                }
            }
        }
        if (should_scale && compute_mask_pipeline == VK_NULL_HANDLE &&
            untracked_sampling_dispatch) {
            LogAllBindingsFallbackOnce(
                cmd, sampled.size(), cs.drs_scaled_images.size() + ds.drs_scaled_images.size(),
                compute_mask.keys.size(), 1, 0, false, true);
        }
        // Mixed-resolution bookkeeping for dispatches (see EvaluateAndEnterPass).
        if (should_scale) {
            for (const Frames::FrameImage& img : sampled) {
                if (ds.fullres_images.count(img.image) != 0) {
                    NoteMixedLocked(cs, &ds, cmd, kMixedSample, img.width, img.height,
                                    img.format);
                    break;
                }
            }
            for (const Frames::FrameImage& img : storage) {
                if (ds.fullres_images.count(img.image) != 0) {
                    NoteMixedLocked(cs, &ds, cmd, kMixedStorage, img.width, img.height,
                                    img.format);
                    break;
                }
            }
        } else {
            std::vector<VkImage> written_storage;
            for (const Frames::FrameImage& img : storage) {
                if (img.image == VK_NULL_HANDLE) {
                    continue;
                }
                written_storage.push_back(img.image);
                if (cs.drs_scaled_images.count(img.image) != 0 ||
                    ds.drs_scaled_images.count(img.image) != 0) {
                    NoteMixedLocked(cs, &ds, cmd, kMixedOverwrite, img.width, img.height,
                                    img.format);
                    if (MixedGuardEnabled()) {
                        cs.drs_scaled_images.erase(img.image);
                        ds.drs_scaled_images.erase(img.image);
                    }
                }
                const bool scene_sized =
                    (img.width == display_w && img.height == display_h) ||
                    (img.width == base_display_w && img.height == base_display_h);
                if (scene_sized && !IsSdrDisplayFormat(img.format)) {
                    ds.fullres_images.insert(img.image);
                }
            }
            if (!written_storage.empty()) {
                if (heap_mode) {
                    for (VkImage img : written_storage) {
                        cs.drs_scaled_images.erase(img);
                        ds.drs_scaled_images.erase(img);
                    }
                }
                for (VkImage img : written_storage) {
                    TraceEvent(kTraceTableDel, cmd, cs.recorded_frame, ds.current_frame, 0, 0,
                               VK_FORMAT_UNDEFINED, 0, 2, img);
                }
                DrsHeap::NoteNonDrsImageWrites(device, written_storage);
            }
        }
        if (!already_upscaled && should_scale) {
            SyncHeapTableLocked(state, device, ds);
        }
        if (heap_mode && !Verdict::Vetoed(device) && !DrsProfile::ForceOff() &&
            cs.bound_compute != VK_NULL_HANDLE) {
            const auto cit = state.compute_pipelines.find(cs.bound_compute);
            if (cit != state.compute_pipelines.end() && cit->second.is_descriptor_heap) {
                // Limitation: storage outputs are not known at record time in heap mode, so
                // group scaling relies on had_drs_scene && screen_sized_groups only; any
                // sampled-image compute dispatch in the DRS window uses the PRE heap variant, and
                // after pre-UI upscale uses the POST heap variant (upscaled source -> 1.0, other
                // DRS images -> still scaled).
                const bool in_drs_window = had_drs_scene && !already_upscaled;
                const bool post_upscale = already_upscaled;
                if ((!already_upscaled && should_scale) ||
                    ((in_drs_window || post_upscale) &&
                     cit->second.has_sampled_image_bindings)) {
                    const bool attempted = post_upscale ? cit->second.heap_post_attempted
                                                        : cit->second.heap_variant_attempted;
                    const VkPipeline cached = post_upscale ? cit->second.heap_post_variant
                                                           : cit->second.heap_variant;
                    if (attempted) {
                        drs_pipe = cached;
                    } else {
                        heap_compute_pipeline = cs.bound_compute;
                        heap_compute_post_upscale = post_upscale;
                    }
                }
            }
        }
        if (TraceEnabled()) {
            const Frames::FrameImage* out_img = !storage.empty() ? &storage.front() : nullptr;
            uint32_t flags = should_scale ? kTfDrs : 0u;
            flags |= touches_drs_image ? kTfTouchesDrs : 0u;
            flags |= had_drs_scene ? kTfHadDrsScene : 0u;
            flags |= Verdict::Vetoed(device) ? kTfVetoed : 0u;
            flags |= cs.mixed_res ? kTfMixed : 0u;
            TraceEvent(kTraceDispatch, cmd, cur_frame, ds.current_frame,
                       out_img != nullptr ? out_img->width : 0,
                       out_img != nullptr ? out_img->height : 0,
                       out_img != nullptr ? out_img->format : VK_FORMAT_UNDEFINED, flags,
                       ds.drs_passes_in_frame);
        }
    }

    if (heap_compute_pipeline != VK_NULL_HANDLE) {
        const VkPipeline variant =
            GetOrCreateHeapComputeVariant(heap_compute_pipeline, heap_compute_post_upscale);
        if (variant != VK_NULL_HANDLE) {
            drs_pipe = variant;
        }
    } else if (should_scale && compute_mask_pipeline != VK_NULL_HANDLE) {
        const VkPipeline variant =
            GetOrCreateMaskedComputeVariant(compute_mask_pipeline, compute_mask);
        if (variant != VK_NULL_HANDLE) {
            drs_pipe = variant;
        }
    }
    if (drs_pipe != VK_NULL_HANDLE && Device(cmd).cmd_bind_pipeline != nullptr) {
        {
            GlobalState& state = State();
            std::unique_lock<std::mutex> cmd_guard;
            if (CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
                cs != nullptr) {
                cs->compute_variant_bound = true;
            }
        }
        Device(cmd).cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, drs_pipe);
    }
    return should_scale;
}

void AfterDispatch(VkCommandBuffer cmd, bool was_drs) {
    if (!Active()) {
        return;
    }
    VkPipeline orig = VK_NULL_HANDLE;
    {
        GlobalState& state = State();
        std::unique_lock<std::mutex> cmd_guard;
        if (CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
            cs != nullptr && (was_drs || cs->compute_variant_bound)) {
            cs->compute_variant_bound = false;
            orig = cs->bound_compute;
        }
    }
    if (orig != VK_NULL_HANDLE && Device(cmd).cmd_bind_pipeline != nullptr) {
        Device(cmd).cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, orig);
    }
}

namespace {

void MergeSubmittedCommandStateLocked(GlobalState& state, VkCommandBuffer cmd, bool* out_any_work) {
    std::unique_lock<std::mutex> cmd_guard;
    CommandState* cs_mut = LockCommandState(state, cmd, &cmd_guard, false);
    if (cs_mut == nullptr) {
        return;
    }
    if (cs_mut->in_recording) {
        cs_mut->in_recording = false;
        state.rec_cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
    const CommandState* cs_ptr = cs_mut;
    const CommandState& cs = *cs_ptr;
    if (!cs.had_pass_or_dispatch) {
        return;
    }
    if (out_any_work != nullptr) {
        *out_any_work = true;
    }
    const VkDevice device = cs.device;
    if (device == VK_NULL_HANDLE) {
        return;
    }
    DeviceFrameState& ds = FrameStateForLocked(state, device);
    if (!cs.proj_jitter_refs.empty() && !DrsProfile::ForceOff()) {
        const bool apply_patch = FramePipeline::Synthesized::ProjectionJitterInjection() &&
                                 !DrsProfile::JitterCbvOff();
        const bool shared_only =
            FramePipeline::Synthesized::ProjectionVsJitterInjection() || !apply_patch;
        DrsProjJitter::SharedCameraSnapshot shared_cam;
        {
            DrsProfile::Scope prof_proj{DrsProfile::kProjJitter};
            const uint64_t patch_frame = cs.recorded_jitter_frame != 0
                                             ? cs.recorded_jitter_frame
                                             : ds.scene_jitter_index;
            const bool cmd_y_flipped = cs.viewport_y_flipped || ds.viewport_y_flipped_in_frame;
            std::vector<DrsProjJitter::ObjMvStateUpdate> tls_omv_updates;
            DrsProjJitter::SubmitAndPatch(device, patch_frame, cs.proj_jitter_refs, cmd_y_flipped,
                                          &ds.proj_jitter_state, shared_only, apply_patch,
                                          &shared_cam, &tls_omv_updates);
            if (!tls_omv_updates.empty()) {
                for (const auto& upd : tls_omv_updates) {
                    const auto pit = state.graphics_pipelines.find(upd.pipeline);
                    if (pit != state.graphics_pipelines.end()) {
                        pit->second.obj_mv_state.store(upd.state, std::memory_order_release);
                    }
                }
                state.pipe_epoch.fetch_add(1, std::memory_order_acq_rel);
            }
        }
        if (shared_cam.valid) {
            ds.shared_heap_camera = shared_cam;
        }
    }
    TraceEvent(kTraceSubmit, cmd, cs.recorded_frame, ds.current_frame, cs.scene_display_w,
               cs.scene_display_h, VK_FORMAT_UNDEFINED,
               (cs.upscaled_in_cmd ? kTfAlreadyUpscaled : 0u) |
                   (cs.had_drs_scene ? kTfHadDrsScene : 0u) |
                   (cs.saw_swapchain_pass ? kTfSwap : 0u) | (cs.mixed_res ? kTfMixed : 0u) |
                   (cs.recorded_frame != ds.current_frame ? kTfOtherFrame : 0u),
               cs.drs_passes);
    if (cs.mixed_res && (cs.recorded_frame == 0 || cs.recorded_frame == ds.current_frame)) {
        ds.mixed_in_frame = true;
        if (ds.mixed_kind == kMixedNone) {
            ds.mixed_kind = cs.mixed_kind;
        }
    }
    if (cs.recorded_frame != 0 && cs.recorded_frame != ds.current_frame) {
        if (cs.recorded_frame < ds.current_frame) {
            for (PendingFrameVerdict& pv : ds.early_prev_queue) {
                if (pv.frame == cs.recorded_frame) {
                    pv.upscaled |= cs.upscaled_in_cmd;
                    pv.mixed |= cs.mixed_res;
                    pv.drs_passes = std::max(pv.drs_passes, cs.drs_passes);
                    if (cs.scene_color_writes > 0) {
                        pv.scene_rendered = true;
                    }
                    for (const DepthCandidate& cand : cs.drs_depth_candidates) {
                        if (cand.depth_writes > 0) {
                            pv.scene_rendered = true;
                            if (pv.depth_src_writes == 0) {
                                pv.depth_src_writes = cand.depth_writes;
                                pv.depth_src_image = cand.image.image;
                            }
                            break;
                        }
                    }
                    if (pv.scene_w == 0 && cs.scene_display_w != 0) {
                        pv.scene_w = cs.scene_display_w;
                        pv.scene_h = cs.scene_display_h;
                    }
                    break;
                }
            }
        }
        return;
    }
    if (cs.saw_swapchain_pass) {
        ds.swapchain_submitted_in_frame = true;
        ds.saw_swapchain_pass_in_frame = true;
    }
    for (const DepthCandidate& cand : cs.drs_depth_candidates) {
        MergeDepthCandidate(ds.drs_depth_candidates, cand.image, cand.depth_writes,
                            cand.pass_index);
    }
    ds.submitted_scene_color_writes += cs.scene_color_writes;
    if (cs.upscaled_in_cmd) {
        // The pre-UI upscaler already ran in this command buffer; clear pending un-upscaled scene
        // state so frame N+1 can start clean even if recorded before frame N's present. The
        // submitted flag lets the next fresh 3D command buffer detect that transition.
        ds.upscaled_in_current_frame = true;
        ds.upscaled_frame = ds.current_frame;
        ds.upscaled_submitted_in_frame = true;
        ds.had_drs_scene_in_frame = false;
        ds.drs_passes_in_frame = cs.drs_passes;
        if (cs.scene_display_w != 0) {
            ds.scene_display_w_in_frame = cs.scene_display_w;
            ds.scene_display_h_in_frame = cs.scene_display_h;
        }
        ds.drs_scaled_images.clear();
    } else if (cs.had_drs_scene) {
        // Multi-command-buffer frame: publish pending scene state for the next command buffer of
        // the same frame.
        ds.had_drs_scene_in_frame = true;
        ds.had_hdr_in_frame = ds.had_hdr_in_frame || cs.had_hdr;
        ds.drs_passes_in_frame = std::max(ds.drs_passes_in_frame, cs.drs_passes);
        ds.scene_display_w_in_frame = cs.scene_display_w;
        ds.scene_display_h_in_frame = cs.scene_display_h;
        ds.last_scene_pass_mrt_in_frame = cs.last_scene_pass_mrt;
        ds.drs_scaled_images.insert(cs.drs_scaled_images.begin(), cs.drs_scaled_images.end());
        SyncHeapTableLocked(state, cs.device, ds);
        if (cs.last_drs_color.image != VK_NULL_HANDLE) {
            ds.last_drs_color = cs.last_drs_color;
        } else if (cs.last_scene_pass_mrt) {
            ds.last_drs_color = Frames::FrameImage{};
        }
        if (cs.last_drs_any_color.image != VK_NULL_HANDLE) {
            ds.last_drs_any_color = cs.last_drs_any_color;
        }
        if (cs.last_drs_depth.image != VK_NULL_HANDLE) {
            ds.last_drs_depth = cs.last_drs_depth;
        }
        if (cs.saw_transparent_drs_draws) {
            ds.saw_transparent_drs_draws = true;
        }
        if (cs.obj_mv_wrote_in_cb) {
            ds.obj_mv_wrote_in_frame = true;
        }
        if (cs.obj_mv_cleared_in_cb) {
            ds.obj_mv_cleared_in_frame = true;
        }
        if (!cs.motion_candidates.empty()) {
            ds.motion_candidates.insert(ds.motion_candidates.end(),
                                        cs.motion_candidates.begin(),
                                        cs.motion_candidates.end());
        }
        if (!cs.last_scene_uniforms.empty() &&
            (ds.last_scene_uniforms.empty() ||
             (cs.best_scene_uniforms_mrt && !ds.best_scene_uniforms_mrt &&
              cs.best_scene_uniforms_draws >= 4) ||
             (cs.best_scene_uniforms_mrt == ds.best_scene_uniforms_mrt &&
              cs.best_scene_uniforms_draws >= ds.best_scene_uniforms_draws))) {
            ds.last_scene_uniforms = cs.last_scene_uniforms;
            ds.best_scene_uniforms_draws = cs.best_scene_uniforms_draws;
            ds.best_scene_uniforms_mrt = cs.best_scene_uniforms_mrt;
        }
        if (cs.viewport_y_flipped) {
            ds.viewport_y_flipped_in_frame = true;
        }
    }
    if (!cs.census_passes.empty() && cs.device != VK_NULL_HANDLE &&
        DrsCbvCensus::IsCapturing(cs.device, cs.recorded_frame)) {
        DrsCbvCensus::SubmitCommandBuffer(cs.device, cs.recorded_frame, cs.census_passes);
    }
    const std::vector<PendingHeapUboCandidate>& heap_candidates =
        !cs.pending_heap_ubos.empty() ? cs.pending_heap_ubos
                                      : cs.current_pass_pending_heap_ubos;
    const bool skip_redundant_submit_ubos =
        DrsPerf::HeapFast() && ds.shared_heap_camera.valid && !ds.prev_heap_scene_uniforms.empty();
    if (!skip_redundant_submit_ubos && !heap_candidates.empty() && cs.device != VK_NULL_HANDLE) {
        const uint32_t cand_draws = !cs.pending_heap_ubos.empty() ? cs.pending_heap_ubos_draws
                                                                  : cs.current_pass_draws;
        const bool cand_mrt = !cs.pending_heap_ubos.empty() ? cs.pending_heap_ubos_mrt
                                                            : cs.current_pass_is_mrt;
        const bool better_heap =
            ds.prev_heap_scene_uniforms.empty() ||
            (cand_mrt && !ds.best_heap_scene_uniforms_mrt && cand_draws >= 4) ||
            (cand_mrt == ds.best_heap_scene_uniforms_mrt &&
             cand_draws >= ds.best_heap_scene_uniforms_draws);
        if (better_heap) {
            constexpr size_t kMaxHeapCands = 32;
            const size_t n = std::min(heap_candidates.size(), kMaxHeapCands);
            std::array<DrsHeap::HeapUboDescriptorQuery, kMaxHeapCands> queries{};
            std::array<DrsHeap::ResolvedHeapUbo, kMaxHeapCands> resolved{};
            for (size_t i = 0; i < n; ++i) {
                queries[i].heap_base = heap_candidates[i].heap_base;
                queries[i].heap_byte_offset = heap_candidates[i].heap_byte_offset;
            }
            DrsHeap::ResolveHeapUboDescriptors(cs.device, queries.data(), n, resolved.data());
            std::vector<Frames::FrameUniform> heap_uniforms;
            heap_uniforms.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                if (resolved[i].buffer != VK_NULL_HANDLE && resolved[i].range > 0) {
                    heap_uniforms.push_back(Frames::FrameUniform{
                        heap_candidates[i].set, heap_candidates[i].binding,
                        resolved[i].buffer, resolved[i].offset, resolved[i].range, false});
                }
            }
            if (!heap_uniforms.empty()) {
                ds.prev_heap_scene_uniforms = std::move(heap_uniforms);
                ds.best_heap_scene_uniforms_draws = cand_draws;
                ds.best_heap_scene_uniforms_mrt = cand_mrt;
                if (ds.last_scene_uniforms.empty()) {
                    ds.last_scene_uniforms = ds.prev_heap_scene_uniforms;
                }
            }
        }
    }
}

} // namespace

void OnQueueSubmit(uint32_t count, const VkSubmitInfo* submits) {
    if (!Active() || submits == nullptr) {
        return;
    }
    static const char* const swap_env = std::getenv("BINE_SHADER_FRAMES_SWAPCHAIN");
    const bool fallback_last = swap_env != nullptr && std::strcmp(swap_env, "last") == 0;
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    bool any_work = false;
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t c = 0; c < submits[i].commandBufferCount; ++c) {
            MergeSubmittedCommandStateLocked(state, submits[i].pCommandBuffers[c], &any_work);
        }
    }
    if (fallback_last && any_work) {
        ResetAllFrameStatesLocked(state);
    }
}

void OnQueueSubmit2(uint32_t count, const VkSubmitInfo2* submits) {
    if (!Active() || submits == nullptr) {
        return;
    }
    static const char* const swap_env = std::getenv("BINE_SHADER_FRAMES_SWAPCHAIN");
    const bool fallback_last = swap_env != nullptr && std::strcmp(swap_env, "last") == 0;
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    bool any_work = false;
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t c = 0; c < submits[i].commandBufferInfoCount; ++c) {
            MergeSubmittedCommandStateLocked(state, submits[i].pCommandBufferInfos[c].commandBuffer,
                                             &any_work);
        }
    }
    if (fallback_last && any_work) {
        ResetAllFrameStatesLocked(state);
    }
}

void OnPresent(VkDevice device) {
    if (!Active()) {
        return;
    }
    DrsProfile::PollForceOff();
    DrsProfile::NotePresent();
    if (device != VK_NULL_HANDLE && DrsHeap::HeapMode(device)) {
        const float live_scale = FramePipeline::Synthesized::RenderScale();
        if (!DrsMipBiasEnabled() || DrsProfile::ForceOff() || Verdict::Vetoed(device) ||
            live_scale <= 0.0f || live_scale >= 1.0f) {
            DrsHeap::SetMipLodBias(device, 0.0f);
        }
    }
    VkDevice report_device = device;
    bool upscaled_this_frame = false;
    uint32_t drs_passes = 0;
    uint32_t display_w = 0;
    uint32_t display_h = 0;
    uint32_t swapchain_display_w = 0;
    uint32_t swapchain_display_h = 0;
    uint32_t scene_w = 0;
    uint32_t scene_h = 0;
    uint32_t render_w = 0;
    uint32_t render_h = 0;
    uint64_t presented_frame = 0;
    uint32_t cam_quality = BINE_CHANNEL_MISSING;
    bool spatial_only = true;
    VkImage depth_src_image = VK_NULL_HANDLE;
    uint32_t depth_src_writes = 0;
    uint64_t dup_frames = 0;
    const char* gate_reason = "none";
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        bool called_for_device = false;
        display_w = state.last_swapchain_w;
        display_h = state.last_swapchain_h;
        swapchain_display_w = display_w;
        swapchain_display_h = display_h;
        for (auto& [dev, ds] : state.device_frames) {
            // A present on one device must not clear another device's unfinished frame.
            if (device != VK_NULL_HANDLE && dev != device) {
                continue;
            }
            if (report_device == VK_NULL_HANDLE) {
                report_device = dev;
            }
            ++ds.presented_frames;
            presented_frame = ds.presented_frames;
            // A device that already started recording frame N+1 before this present keeps its early
            // state; resetting it here would mix full-res and scaled-res targets in that frame.
            // Process frame N's verdict using the FIFO snapshot saved when frame N+1 started early.
            if (!ds.early_prev_queue.empty()) {
                const PendingFrameVerdict pv = ds.early_prev_queue.front();
                ds.early_prev_queue.pop_front();
                ds.early_next_frame_active = !ds.early_prev_queue.empty();
                upscaled_this_frame |= pv.upscaled;
                drs_passes += pv.drs_passes;
                cam_quality = pv.cam_quality;
                spatial_only = pv.spatial_only;
                depth_src_image = pv.depth_src_image;
                depth_src_writes = pv.depth_src_writes;
                if (pv.upscaled && !pv.scene_rendered && ds.ever_saw_scene_rendered) {
                    ++ds.duplicate_frames_count;
                }
                dup_frames = ds.duplicate_frames_count;
                if (scene_w == 0 && pv.scene_w != 0) {
                    scene_w = pv.scene_w;
                    scene_h = pv.scene_h;
                }
                OnPresentDiagLocked(ds, pv.upscaled, pv.drs_passes, pv.mixed, true);
                Verdict::OnPresent(dev, pv.upscaled, pv.had_drs_scene, pv.last_w, pv.last_h,
                                   pv.last_fmt, pv.passive_3d_returned);
                if (dev == device) {
                    called_for_device = true;
                }
                continue;
            }
            upscaled_this_frame |= ds.upscaled_in_current_frame;
            drs_passes += ds.drs_passes_in_frame;
            cam_quality = ds.prev_frame_cam_quality;
            spatial_only = ds.prev_frame_spatial_only;
            depth_src_image = ds.prev_frame_depth_src_image;
            depth_src_writes = ds.prev_frame_depth_src_writes;
            gate_reason = ds.diag_gate_reason != nullptr ? ds.diag_gate_reason : "none";
            if (ds.upscaled_in_current_frame) {
                gate_reason = "ok";
            }
            bool frame_scene_rendered = ds.prev_frame_depth_src_writes >= MinSceneDepthWrites();
            VkImage best_depth_img = VK_NULL_HANDLE;
            uint32_t best_depth_writes = 0;
            for (const DepthCandidate& dc : ds.drs_depth_candidates) {
                if (dc.depth_writes > 0) {
                    if (dc.depth_writes >= best_depth_writes) {
                        best_depth_writes = dc.depth_writes;
                        best_depth_img = dc.image.image;
                    }
                }
            }
            for (const DepthCandidate& dc : ds.recorded_drs_depth_candidates) {
                if (dc.depth_writes > 0) {
                    if (dc.depth_writes >= best_depth_writes) {
                        best_depth_writes = dc.depth_writes;
                        best_depth_img = dc.image.image;
                    }
                }
            }
            frame_scene_rendered = frame_scene_rendered || best_depth_writes >= MinSceneDepthWrites();
            if (frame_scene_rendered) {
                ds.ever_saw_scene_rendered = true;
                ds.consecutive_no_scene_frames = 0;
                if (best_depth_img != VK_NULL_HANDLE) {
                    ds.learned_scene_depth_image = best_depth_img;
                }
            } else {
                ++ds.consecutive_no_scene_frames;
                if (ds.consecutive_no_scene_frames >= 4) {
                    ds.learned_scene_depth_image = VK_NULL_HANDLE;
                }
                if (ds.consecutive_no_scene_frames >= 8) {
                    ds.ever_saw_scene_rendered = false;
                    ds.ever_saw_depth_writes = false;
                }
            }
            if (!ds.jitter_advanced_in_frame && frame_scene_rendered) {
                ds.ever_saw_depth_writes = true;
                ds.last_scene_jitter_index = ds.scene_jitter_index;
                ++ds.scene_jitter_index;
            }
            if (ds.upscaled_in_current_frame && !frame_scene_rendered &&
                ds.ever_saw_scene_rendered) {
                ++ds.duplicate_frames_count;
            }
            dup_frames = ds.duplicate_frames_count;
            if (scene_w == 0 && ds.scene_display_w_in_frame != 0) {
                scene_w = ds.scene_display_w_in_frame;
                scene_h = ds.scene_display_h_in_frame;
            }
            if (ds.had_drs_scene_in_frame && !ds.upscaled_in_current_frame) {
                LogDiagUnresolvedLocked(ds, "boundary_failed", ds.current_frame);
            }
            OnPresentDiagLocked(ds, ds.upscaled_in_current_frame, ds.drs_passes_in_frame,
                                ds.mixed_in_frame, false);
            const Frames::FrameImage& last_buf =
                ds.last_drs_any_color.image != VK_NULL_HANDLE ? ds.last_drs_any_color
                                                              : ds.last_drs_depth;
            Verdict::OnPresent(dev, ds.upscaled_in_current_frame, ds.had_drs_scene_in_frame,
                               last_buf.width, last_buf.height, last_buf.format,
                               ds.passive_saw_3d_scene_in_frame);
            if (dev == device) {
                called_for_device = true;
            }
            ResetDeviceFrameStateLocked(ds, dev);
            ds.current_frame = ds.presented_frames + 1;
        }
        if (device != VK_NULL_HANDLE && !called_for_device) {
            Verdict::OnPresent(device, false, false);
        }
        if (display_w == 0 && scene_w != 0) {
            display_w = scene_w;
            display_h = scene_h;
        }
        if (display_w != 0 && display_h != 0) {
            float sx = 1.0f;
            float sy = 1.0f;
            float raw_sx = 1.0f;
            float raw_sy = 1.0f;
            ResolveExtentsLocked(state, display_w, display_h, &render_w, &render_h, &display_w,
                                 &display_h, &sx, &sy, &raw_sx, &raw_sy);
            if (scene_w != 0 && scene_h != 0 && (scene_w != display_w || scene_h != display_h)) {
                display_w = scene_w;
                display_h = scene_h;
                render_w = FramePipeline::Synthesized::ScaledEven(display_w, raw_sx);
                render_h = FramePipeline::Synthesized::ScaledEven(display_h, raw_sy);
            }
        }
    }
    if (report_device != VK_NULL_HANDLE) {
        FramePipeline::OnPresent(report_device);
        DrsCbvCensus::FinishFrameAndDump(report_device, presented_frame, display_w, display_h,
                                         render_w, render_h);
        DrsCbvCensus::PollTrigger(report_device, presented_frame + 1);
    }
    PollTraceDump(presented_frame);
    bool vetoed = false;
    uint32_t veto_remaining = 0;
    const char* veto_reason = nullptr;
    if (report_device != VK_NULL_HANDLE) {
        Verdict::GetSummary(report_device, &vetoed, &veto_remaining, nullptr, &veto_reason);
    }
    Overlay::NoteDrsStatus(true, vetoed, veto_remaining, veto_reason, drs_passes,
                           PatchedShaderCount(), upscaled_this_frame);
    if (render_w != 0 && render_h != 0 && display_w != 0 && display_h != 0) {
        Overlay::NoteExtents(render_w, render_h, display_w, display_h);
    }
    MaybeLogDiagStatus(presented_frame, drs_passes, upscaled_this_frame, cam_quality, spatial_only,
                       vetoed, veto_reason,
                       swapchain_display_w != 0 ? swapchain_display_w : display_w,
                       swapchain_display_h != 0 ? swapchain_display_h : display_h,
                       scene_w != 0 ? scene_w : display_w, scene_h != 0 ? scene_h : display_h,
                       depth_src_image, depth_src_writes, dup_frames, gate_reason);
}

void NoteSwapchain(VkDevice device, uint32_t width, uint32_t height) {
    if (!Active() || device == VK_NULL_HANDLE) {
        return;
    }
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        if (width != 0 && height != 0) {
            if (state.last_swapchain_w != width || state.last_swapchain_h != height) {
                auto dit = state.device_frames.find(device);
                if (dit != state.device_frames.end()) {
                    dit->second.learned_scene_w = 0;
                    dit->second.learned_scene_h = 0;
                }
            }
            state.last_swapchain_w = width;
            state.last_swapchain_h = height;
        }
    }
    Verdict::OnSwapchainChanged(device, width, height);
}

void ForgetDevice(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    DrsCbvCensus::ForgetDevice(device);
    DrsProjJitter::ForgetDevice(device);
    Verdict::ClearDevice(device);
    DeviceInternalPool pool_to_destroy;
    std::vector<VkPipeline> pipes_to_destroy;
    std::vector<VkShaderModule> mods_to_destroy;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto dit = state.devices.find(device);
        if (dit != state.devices.end()) {
            pool_to_destroy = std::move(dit->second);
            state.devices.erase(dit);
        } else {
            pool_to_destroy.fns = CaptureDeviceFns(device);
        }
        for (auto it = state.graphics_pipelines.begin(); it != state.graphics_pipelines.end();) {
            if (it->second.device == device) {
                for (const auto& entry : it->second.scaled_variants) {
                    if (entry.second != VK_NULL_HANDLE) {
                        pipes_to_destroy.push_back(entry.second);
                    }
                }
                for (const auto& entry : it->second.unscaled_variants) {
                    if (entry.second != VK_NULL_HANDLE) {
                        pipes_to_destroy.push_back(entry.second);
                    }
                }
                if (it->second.drs_viewport_only != VK_NULL_HANDLE &&
                    it->second.drs_viewport_only != it->second.original) {
                    pipes_to_destroy.push_back(it->second.drs_viewport_only);
                }
                for (VkShaderModule m : it->second.drs_modules) {
                    if (m != VK_NULL_HANDLE) {
                        mods_to_destroy.push_back(m);
                    }
                }
                it = state.graphics_pipelines.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = state.compute_pipelines.begin(); it != state.compute_pipelines.end();) {
            if (it->second.device == device) {
                for (const auto& entry : it->second.variants) {
                    if (entry.second != VK_NULL_HANDLE) {
                        pipes_to_destroy.push_back(entry.second);
                    }
                }
                for (VkShaderModule m : it->second.drs_modules) {
                    if (m != VK_NULL_HANDLE) {
                        mods_to_destroy.push_back(m);
                    }
                }
                it = state.compute_pipelines.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = state.drs_module_cache.begin(); it != state.drs_module_cache.end();) {
            if (it->first.device == device) {
                state.shader_modules.erase(it->first.orig_module);
                state.shader_module_mappings.erase(it->first.orig_module);
                it = state.drs_module_cache.erase(it);
            } else {
                ++it;
            }
        }
        for (size_t i = 0; i < kDrsCmdShardCount; ++i) {
            std::vector<VkCommandBuffer> erased;
            {
                std::scoped_lock shard_guard{state.cmd_shards[i].mutex};
                for (auto it = state.cmd_shards[i].commands.begin();
                     it != state.cmd_shards[i].commands.end();) {
                    if (it->second->device == device) {
                        erased.push_back(it->first);
                        state.cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
                        it = state.cmd_shards[i].commands.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            if (!erased.empty()) {
                std::scoped_lock pool_guard{state.pool_mutex};
                for (VkCommandBuffer c : erased) {
                    for (auto& p : state.command_pool_buffers) {
                        p.second.erase(c);
                    }
                }
            }
        }
        {
            std::scoped_lock pool_guard{state.pool_mutex};
            for (auto it = state.command_pool_buffers.begin();
                 it != state.command_pool_buffers.end();) {
                if (it->second.empty()) {
                    it = state.command_pool_buffers.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (auto it = state.images.begin(); it != state.images.end();) {
            if (it->second.device == device) {
                state.image_layouts.erase(it->first);
                it = state.images.erase(it);
            } else {
                ++it;
            }
        }
        state.device_frames.erase(device);
        state.pipe_epoch.fetch_add(1, std::memory_order_acq_rel);
        state.rec_cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
    }

    DestroyDevicePoolResources(pool_to_destroy);
    const DeviceCleanupFns& fns = pool_to_destroy.fns;
    if (fns.destroy_pipeline != nullptr) {
        for (VkPipeline p : pipes_to_destroy) {
            fns.destroy_pipeline(device, p, nullptr);
        }
    }
    if (fns.destroy_shader_module != nullptr) {
        for (VkShaderModule m : mods_to_destroy) {
            fns.destroy_shader_module(device, m, nullptr);
        }
    }
}

void Reset() {
    detail::g_active_cache.store(0, std::memory_order_release);
    detail::g_skip_draw_state.store(0, std::memory_order_release);
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    state.devices.clear();
    state.images.clear();
    state.render_passes.clear();
    state.shader_modules.clear();
    state.drs_module_cache.clear();
    state.graphics_pipelines.clear();
    state.compute_pipelines.clear();
    for (size_t i = 0; i < kDrsCmdShardCount; ++i) {
        std::scoped_lock shard_guard{state.cmd_shards[i].mutex};
        if (!state.cmd_shards[i].commands.empty()) {
            state.cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
            state.cmd_shards[i].commands.clear();
        }
    }
    state.pipe_epoch.fetch_add(1, std::memory_order_acq_rel);
    state.rec_cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
    {
        std::scoped_lock pool_guard{state.pool_mutex};
        state.command_pool_buffers.clear();
    }
    state.image_layouts.clear();
    state.device_frames.clear();
    state.largest_color_w = 0;
    state.largest_color_h = 0;
    state.last_swapchain_w = 0;
    state.last_swapchain_h = 0;
    FramePipeline::Synthesized::SetDrsUpscaledInFrame(false, UINT64_MAX, VK_NULL_HANDLE);
    FramePipeline::Synthesized::SetDrsPassesInFrame(0, VK_NULL_HANDLE);
    patched_shaders.store(0, std::memory_order_relaxed);
}

void RestoreAppPipelinesAndViewport(VkCommandBuffer cmd) {
    if (!Active() || cmd == VK_NULL_HANDLE) {
        return;
    }
    VkPipeline gfx = VK_NULL_HANDLE;
    VkPipeline comp = VK_NULL_HANDLE;
    {
        GlobalState& state = State();
        std::shared_lock guard{state.mutex};
        std::unique_lock<std::mutex> cmd_guard;
        const CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
        if (cs == nullptr) {
            return;
        }
        gfx = cs->active_hw_graphics != VK_NULL_HANDLE ? cs->active_hw_graphics
                                                       : cs->bound_graphics;
        comp = cs->bound_compute;
    }
    const DeviceData& d = Device(cmd);
    if (d.cmd_bind_pipeline != nullptr) {
        if (gfx != VK_NULL_HANDLE) {
            d.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx);
        }
        if (comp != VK_NULL_HANDLE) {
            d.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, comp);
        }
    }
    ApplyActiveViewportScissor(cmd);
}

} // namespace BineShaderMods::DrsViewport

namespace BineShaderMods::DrsViewport {

bool SkipDraw(VkCommandBuffer cmd) {
    if (!DrsProfile::SkipActive()) {
        return false;
    }
    const bool check_pass = DrsProfile::SkipPass() > 0;
    const bool check_fs = DrsProfile::HasSkipFs();
    if (!check_pass && !check_fs) {
        return false;
    }
    GlobalState& state = State();
    std::unique_lock<std::mutex> cmd_guard;
    const CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
    if (cs == nullptr) {
        return false;
    }
    if (check_pass && cs->debug_skip) {
        return true;
    }
    if (check_fs && cs->bound_pipe_fs_hash != 0 &&
        DrsProfile::MatchesSkipFs(cs->bound_pipe_fs_hash)) {
        return true;
    }
    return false;
}

} // namespace BineShaderMods::DrsViewport
