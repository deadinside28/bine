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

void PrimeRecordingTls(VkCommandBuffer cmd, CommandState* ptr, uint64_t ep) {
    const uint32_t idx = tls_rec_cmd_cache.next & 1u;
    tls_rec_cmd_cache.next = idx ^ 1u;
    tls_rec_cmd_cache.slots[idx] = DrsCmdTlsCache{cmd, ptr, ep};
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

bool InlineRecordObjMvPipeDraw(CommandState& cs, uint64_t pipe_bits) {
    if (!DrsPerf::StateSyncFixR5()) {
        InlineInsertObjMvPipe(cs, pipe_bits);
        return true;
    }
    for (uint8_t i = 0; i < cs.inline_obj_mv_draw_slots; ++i) {
        if (cs.inline_obj_mv_draw_pipes[i] == pipe_bits) {
            if (++cs.inline_obj_mv_draw_counts[i] >=
                CommandState::kMaxObjMvProbeDrawsPerPipeInCb) {
                InlineInsertObjMvPipe(cs, pipe_bits);
                return true;
            }
            return false;
        }
    }
    if (cs.inline_obj_mv_draw_slots < CommandState::kInlineProbeDedupeCap) {
        const uint8_t idx = cs.inline_obj_mv_draw_slots++;
        cs.inline_obj_mv_draw_pipes[idx] = pipe_bits;
        cs.inline_obj_mv_draw_counts[idx] = 1;
        return false;
    }
    InlineInsertObjMvPipe(cs, pipe_bits);
    return true;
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

struct TlsGraphicsPipeSlot {
    VkPipeline app_pipe = VK_NULL_HANDLE;
    uint64_t pipe_epoch = 0;
    uint64_t obj_mv_epoch = 0;
    uint64_t ctx_key = 0;
    VkPipeline hw_pipe = VK_NULL_HANDLE;
    const GraphicsPipelineRecord* rec_ptr = nullptr;
    const std::vector<PushAddressUboBinding>* push_ubos_ptr = nullptr;
    uint64_t fs_hash = 0;
    uint32_t translator_camera_set = 0;
    uint32_t translator_camera_binding = 0;
    uint32_t translator_camera_offset = 0;
    bool has_vs_jitter = false;
    bool has_obj_mv = false;
    bool has_reactive = false;
    bool has_dyn_vp = false;
    bool has_dyn_sc = false;
    bool has_static_vp0 = false;
    bool static_vp0_neg_h = false;
    bool obj_mv_probed = false;
    bool needs_kinematic = false;
    bool skip_non_drs = false;
    bool has_sampled_images = false;
    bool has_push_ubos = false;
    bool is_ui = false;
    bool depth_test_off = false;
    bool depth_write_off = false;
    bool blend0_on = false;
    bool sem_cam_known = false;
    bool has_translator_camera = false;
};

struct TlsComputePipeSlot {
    VkPipeline app_pipe = VK_NULL_HANDLE;
    uint64_t pipe_epoch = 0;
    uint32_t local_x = 0;
    uint32_t local_y = 0;
    bool known = false;
    bool is_descriptor_heap = false;
    bool has_sampled_image_bindings = false;
    bool heap_variant_attempted = false;
    bool heap_post_attempted = false;
    VkPipeline heap_variant = VK_NULL_HANDLE;
    VkPipeline heap_post_variant = VK_NULL_HANDLE;
};

struct TlsPipeCache {
    static constexpr size_t kGfxBuckets = 1024;
    static constexpr size_t kGfxWays = 4;
    static constexpr size_t kCompBuckets = 256;
    static constexpr size_t kCompWays = 4;
    TlsGraphicsPipeSlot gfx[kGfxBuckets][kGfxWays]{};
    TlsComputePipeSlot comp[kCompBuckets][kCompWays]{};
};

// Intentionally retained in GlobalState::pipe_caches for the lifetime of the
// process (left intact across Reset()) to avoid TLS destructor overhead / UAF.
constinit thread_local TlsPipeCache* tls_pipe_cache_ptr = nullptr;
std::atomic<bool> g_any_force_eager_depth_snap{false};

[[gnu::noinline]] TlsPipeCache* AllocTlsPipeCacheSlow() {
    auto sp = std::make_shared<TlsPipeCache>();
    TlsPipeCache* raw = sp.get();
    {
        GlobalState& s = State();
        std::scoped_lock lk{s.pipe_cache_mutex};
        s.pipe_caches.push_back(std::move(sp));
    }
    tls_pipe_cache_ptr = raw;
    return raw;
}

inline TlsPipeCache* GetTlsPipeCache() {
    TlsPipeCache* c = tls_pipe_cache_ptr;
    return __builtin_expect(c != nullptr, 1) ? c : AllocTlsPipeCacheSlow();
}

inline uint64_t MixHandle64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

inline size_t GfxPipeBucket(VkPipeline pipe, uint64_t ctx_key) noexcept {
    const uint64_t p = GlobalState::HandleBits(pipe);
    if (DrsPerf::BindPassFastR4()) {
        const uint64_t h = MixHandle64(p ^ (ctx_key * 0x9e3779b97f4a7c15ull));
        return static_cast<size_t>(h & (TlsPipeCache::kGfxBuckets - 1u));
    }
    const uint64_t h = ((p >> 4) * 0x9e3779b97f4a7c15ull) ^ (ctx_key * 0xbf58476d1ce4e5b9ull);
    return static_cast<size_t>(h >> 56);
}

inline size_t CompPipeBucket(VkPipeline pipe) noexcept {
    const uint64_t p = GlobalState::HandleBits(pipe);
    if (DrsPerf::DispatchFastR4()) {
        return static_cast<size_t>(MixHandle64(p) & (TlsPipeCache::kCompBuckets - 1u));
    }
    return static_cast<size_t>(((p >> 4) * 0x9e3779b97f4a7c15ull) >> 57);
}

inline uint64_t BuildBindContextKey(const CommandState& cs, bool from_begin_pass) noexcept {
    const bool already_upscaled = cs.upscaled_in_cmd || cs.ds_upscaled_in_frame_cached;
    const bool in_drs_window =
        !already_upscaled && (cs.had_drs_scene || cs.ds_had_drs_scene_cached);
    const bool frame_is_native_aa =
        (cs.scene_snapshot.valid && cs.scene_snapshot.is_native_aa) ||
        cs.ds_frame_is_native_aa_cached;
    uint32_t rw = cs.pass_render_w;
    uint32_t rh = cs.pass_render_h;
    uint32_t dw = cs.pass_display_w;
    uint32_t dh = cs.pass_display_h;
    if ((rw == 0 || rh == 0) && cs.scene_snapshot.valid) {
        rw = cs.scene_snapshot.render_extent.width;
        rh = cs.scene_snapshot.render_extent.height;
        dw = cs.scene_snapshot.scene_extent.width;
        dh = cs.scene_snapshot.scene_extent.height;
    }
    uint64_t k = 0;
    k |= cs.in_pass ? (1ull << 0) : 0ull;
    k |= cs.in_drs_pass ? (1ull << 1) : 0ull;
    k |= cs.pass_is_native_aa ? (1ull << 2) : 0ull;
    k |= cs.pass_is_3d_scene ? (1ull << 3) : 0ull;
    k |= already_upscaled ? (1ull << 4) : 0ull;
    k |= in_drs_window ? (1ull << 5) : 0ull;
    k |= frame_is_native_aa ? (1ull << 6) : 0ull;
    k |= DrsMipBiasEnabled() ? (1ull << 7) : 0ull;
    k |= ReactiveMaskEnabled() ? (1ull << 8) : 0ull;
    k |= ReactiveSplitEnabled() ? (1ull << 9) : 0ull;
    k |= FramePipeline::Synthesized::ConfiguredProjectionVsJitter() ? (1ull << 10) : 0ull;
    k |= cs.cached_heap_mode ? (1ull << 11) : 0ull;
    k |= DrsProfile::HasNativeFs() ? (1ull << 12) : 0ull;
    k |= (from_begin_pass && !cs.graphics_bound_outside_pass) ? (1ull << 13) : 0ull;
    k |= (static_cast<uint64_t>(rw & 0xFFFFu) << 16);
    k |= (static_cast<uint64_t>(rh & 0xFFFFu) << 32);
    k |= (static_cast<uint64_t>((dw ^ (dh << 5)) & 0xFFFFu) << 48);
    return k;
}

DrsCmdShard& ShardFor(GlobalState& state, VkCommandBuffer cmd) {
    const size_t idx =
        (reinterpret_cast<uintptr_t>(cmd) >> 4) * 0x9e3779b97f4a7c15ull >> 58;
    return state.cmd_shards[idx];
}

void EraseCommandStateLocked(GlobalState& state, VkCommandBuffer cmd) {
    DrsCmdShard& shard = ShardFor(state, cmd);
    std::scoped_lock guard{shard.mutex};
    if (shard.commands.erase(cmd) != 0) {
        state.cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
        state.rec_cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
        DrsPerf::InvalidateInlineFastGuard();
    }
}

} // namespace

namespace detail {

std::atomic<uint64_t> g_active_cache{0};
std::atomic<uint64_t> g_tracking_active_cache{0};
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

bool ComputeTrackingActiveSlow() {
    if (!DrsPerf::StateSyncFixR5()) {
        return Active();
    }
    if (!Overlay::detail::g_initialized_atomic.load(std::memory_order_acquire)) {
        (void)Overlay::Enabled();
    }
    const uint32_t ep = Overlay::detail::g_publish_epoch.load(std::memory_order_acquire);
    const bool scale_is_drs =
        FramePipeline::Synthesized::GetScaleMode() ==
        FramePipeline::Synthesized::ScaleMode::kDrsViewport;
    const bool active =
        scale_is_drs &&
        ((FramePipeline::Synthesized::Active() && FramePipeline::Requested()) ||
         Overlay::SuppressFramePlugin());
    if (DrsPerf::FastActive() &&
        Overlay::detail::g_initialized_atomic.load(std::memory_order_acquire) &&
        Overlay::detail::g_publish_epoch.load(std::memory_order_acquire) == ep && ep != 0u) {
        g_tracking_active_cache.store((static_cast<uint64_t>(ep) << 32) | (active ? 1ull : 0ull),
                                      std::memory_order_release);
    } else {
        g_tracking_active_cache.store(0, std::memory_order_release);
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
    const uint64_t ep = state.cmd_epoch.load(std::memory_order_acquire);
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
    auto cs = std::make_unique<CommandState>();
    CommandState* ptr = cs.get();
    shard.commands.emplace(cmd, std::move(cs));
    tls_drs_cmd_cache = DrsCmdTlsCache{cmd, ptr, ep};
    return ptr;
}

namespace {

uint64_t EnsureInlineFastGuard() noexcept {
    uint64_t cur = DrsPerf::detail::g_inline_fast_guard.load(std::memory_order_acquire);
    if (__builtin_expect((cur & 1ull) != 0, 1)) {
        return cur;
    }
    const bool draw_r5 = DrsPerf::DrawFastR5();
    if (draw_r5 && (cur & 2ull) != 0) {
        return 0;
    }
    const bool intercept_active = Frames::InterceptActive();
    const bool ok = DrsPerf::DrawFastR4() && DrsPerf::FastActive() && DrsPerf::CmdRecordFast() &&
                    Active() && !intercept_active && !DrsProfile::Enabled() &&
                    !DrsProfile::ForceOff() && !DrsProfile::SkipActive() &&
                    !Verdict::AnyVetoedFast() &&
                    !DeviceFrameState::post_diag_any_pending.load(std::memory_order_acquire);
    if (!ok) {
        if (draw_r5 && !intercept_active) {
            const uint64_t dis_g = (cur & ~3ull) | 2ull;
            DrsPerf::detail::g_inline_fast_guard.compare_exchange_strong(
                cur, dis_g, std::memory_order_acq_rel, std::memory_order_relaxed);
        }
        return 0;
    }
    const uint64_t next_g = (cur & ~3ull) | 1ull;
    if (DrsPerf::detail::g_inline_fast_guard.compare_exchange_strong(
            cur, next_g, std::memory_order_acq_rel, std::memory_order_acquire)) {
        return next_g;
    }
    return (cur & 1ull) != 0 ? cur : 0;
}

} // namespace

InlineDrawState* TryBindInlineFastCmd(VkCommandBuffer cmd, uint64_t* out_guard_epoch) noexcept {
    if (out_guard_epoch != nullptr) {
        *out_guard_epoch = 0;
    }
    if (cmd == VK_NULL_HANDLE) {
        return nullptr;
    }
    const uint64_t g = EnsureInlineFastGuard();
    if (g == 0) {
        return nullptr;
    }
    CommandState* cs = FastRecordingCommandState(State(), cmd);
    if (cs == nullptr || !cs->in_recording) {
        return nullptr;
    }
    if (out_guard_epoch != nullptr) {
        *out_guard_epoch = g;
    }
    return static_cast<InlineDrawState*>(cs);
}

CommandState* RecordingCommandStateFast(GlobalState& state, VkCommandBuffer cmd,
                                        bool create_if_missing) {
    if (cmd == VK_NULL_HANDLE) {
        return nullptr;
    }
    if (DrsPerf::CmdRecordFast()) {
        if (CommandState* fast = FastRecordingCommandState(state, cmd); fast != nullptr) {
            return fast;
        }
    }
    const uint64_t ep = state.cmd_epoch.load(std::memory_order_acquire);
    if (tls_drs_cmd_cache.epoch == ep && tls_drs_cmd_cache.cmd == cmd &&
        tls_drs_cmd_cache.ptr != nullptr) {
        return tls_drs_cmd_cache.ptr;
    }
    std::unique_lock<std::mutex> guard;
    return LockCommandState(state, cmd, &guard, create_if_missing);
}

void RecomputeDrawFastState(CommandState& cs, uint64_t known_omv_epoch) noexcept {
    cs.inline_same_pipe_probed =
        (cs.bound_graphics != VK_NULL_HANDLE && cs.last_probed_pipe == cs.bound_graphics);
    cs.inline_last_probed_seq = static_cast<uint32_t>(cs.last_probed_push_seq);
    cs.fast_draw_depth_inc = 0;
    cs.fast_draw_color_inc = 0;
    cs.fast_draw_3d_inc = 0;
    cs.fast_draw_transparent = false;
    cs.fast_jitter_req_inc = 0;
    cs.fast_jitter_inst_inc = 0;
    cs.fast_jitter_push_inc = 0;
    cs.fast_jitter_apply = false;
    cs.fast_jitter_unstamped = false;
    cs.fast_jitter_y_flip = false;

    if (!cs.in_pass) {
        cs.draw_fast_mode = cs.native_fs_pending ? kDrawFastSlow : kDrawFastOutsidePass;
        return;
    }
    if (cs.native_fs_pending || TraceEnabled()) {
        cs.draw_fast_mode = kDrawFastSlow;
        return;
    }
    const bool modes_r4 = cs.cached_pass_modes_ready;
    const bool ui_split_off = modes_r4 ? cs.cached_ui_split_off : DrsProfile::UiSplitOff();
    const bool maybe_ui_split = !ui_split_off && cs.in_temporal_pass &&
                                cs.bound_pipe_is_ui && !cs.debug_skip && !cs.upscaled_in_cmd;
    if (maybe_ui_split) {
        cs.draw_fast_mode = kDrawFastSlow;
        return;
    }
    const bool vp_jitter_on = modes_r4 ? cs.cached_vp_jitter_mode
                                       : FramePipeline::Synthesized::ViewportJitterInjection();
    const bool want_vp_j = cs.in_drs_pass && cs.pass_is_3d_scene && !cs.jitter_suppressed &&
                           !cs.bound_pipe_depth_test_off && vp_jitter_on;
    if ((want_vp_j != cs.viewport_jitter_applied) || cs.vp_sc_dirty) {
        cs.draw_fast_mode = kDrawFastSlow;
        return;
    }

    bool need_heap_probe = false;
    if (!cs.cached_heap_mode && cs.bound_graphics != VK_NULL_HANDLE) {
        if (cs.in_temporal_pass && cs.pass_is_3d_scene && !cs.captured_pass_uniforms &&
            cs.attempted_pass_uniforms_pipe != cs.bound_graphics) {
            cs.draw_fast_mode = kDrawFastSlow;
            return;
        }
        if (cs.in_drs_pass) {
            if (cs.bound_pipe_has_sampled_images && cs.has_samplable_drs_images &&
                (!cs.mask_cache_valid || cs.mask_cache_pipeline != cs.bound_graphics ||
                 cs.mask_cache_generation != cs.descriptor_generation)) {
                cs.draw_fast_mode = kDrawFastSlow;
                return;
            }
            if (cs.fullres_known && !cs.mixed_res &&
                cs.passive_checks_in_pass < kMaxPassiveChecksPerPass &&
                cs.bound_pipe_has_sampled_images &&
                (cs.fullres_check_pipeline != cs.bound_graphics ||
                 cs.fullres_check_generation != cs.descriptor_generation)) {
                cs.draw_fast_mode = kDrawFastSlow;
                return;
            }
        } else if (!cs.pass_is_native_aa && !cs.bound_pipe_skip_non_drs &&
                   cs.bound_pipe_has_sampled_images &&
                   (cs.had_drs_scene || cs.ds_had_drs_scene_cached) &&
                   (!cs.mask_cache_valid || cs.mask_cache_pipeline != cs.bound_graphics ||
                    cs.mask_cache_generation != cs.descriptor_generation)) {
            cs.draw_fast_mode = kDrawFastSlow;
            return;
        }
    } else if (cs.cached_heap_mode && cs.bound_graphics != VK_NULL_HANDLE) {
        if (DrsCbvCensus::IsCapturingFast()) {
            cs.draw_fast_mode = kDrawFastSlow;
            return;
        }
        const bool skip_pass_heap_uniforms =
            DrsPerf::HeapFast() && cs.cached_have_heap_camera;
        if (!skip_pass_heap_uniforms && cs.in_temporal_pass && cs.pass_is_3d_scene &&
            !cs.captured_pass_uniforms && cs.bound_pipe_has_push_ubos &&
            cs.attempted_pass_uniforms_pipe != cs.bound_graphics) {
            cs.draw_fast_mode = kDrawFastSlow;
            return;
        }
        if (cs.in_temporal_pass && cs.bound_pipe_has_push_ubos &&
            cs.bound_pipe_push_ubos_ptr != nullptr && cs.pass_render_w != 0 &&
            cs.pass_render_h != 0 && cs.pass_display_w != 0) {
            const uint64_t cur_omv_ep =
                known_omv_epoch != 0 ? known_omv_epoch : DrsProjJitter::StateEpoch();
            bool need_obj_mv_probe = false;
            const bool obj_mv_on = modes_r4 ? cs.cached_obj_mv_on : ObjectMvEnabled();
            if (obj_mv_on && cs.pass_is_3d_scene && !cs.bound_pipe_depth_write_off &&
                !cs.bound_pipe_depth_test_off && !cs.bound_pipe_is_ui &&
                !cs.bound_pipe_skip_non_drs) {
                if (cs.bound_pipe_obj_mv_epoch != cur_omv_ep) {
                    cs.draw_fast_mode = kDrawFastSlow;
                    return;
                }
                const bool kin_on = modes_r4 ? cs.cached_kin_hist_on
                                             : DrsProjJitter::KinematicHistoryEnabled();
                need_obj_mv_probe =
                    (!cs.bound_pipe_probed_in_cb && !cs.bound_pipe_obj_mv_probed) ||
                    (kin_on && cs.bound_pipe_needs_kinematic);
            }
            const bool cpu_jitter = modes_r4
                                        ? cs.cached_cpu_jitter_on
                                        : FramePipeline::Synthesized::ProjectionCpuJitterInjection();
            const bool camera_only_mode = !cpu_jitter;
            const DrsProjJitter::CameraProbeHint& cam = cs.proj_jitter_camera;
            const bool key_filter_enabled = !cpu_jitter && !need_obj_mv_probe;
            const bool cam_key_usable = key_filter_enabled && cam.key_fresh && cam.key.valid;
            const bool cam_pipeline_matches =
                !cam_key_usable || HandleToU64(cs.bound_graphics) == cam.key.pipeline;
            const bool record_proj_ubos =
                cpu_jitter || !cs.pass_is_3d_scene || cs.bound_pipe_depth_test_off ||
                need_obj_mv_probe || (cam_key_usable ? cam_pipeline_matches : !cam.found_this_frame);
            const bool fast_cam_key_cap =
                DrsPerf::ProjJitterFastR4() && camera_only_mode && !need_obj_mv_probe &&
                cam_key_usable && cam_pipeline_matches;
            const uint32_t probe_cap =
                (camera_only_mode && !need_obj_mv_probe) ? DrsProjJitter::kMaxCameraProbeRefs
                                                         : UINT32_MAX;
            if (record_proj_ubos &&
                (!(camera_only_mode && cam.found_this_frame) || need_obj_mv_probe) &&
                (!(cam_key_usable && !cam_pipeline_matches) || need_obj_mv_probe) &&
                cs.proj_jitter_refs.size() < probe_cap &&
                (!fast_cam_key_cap || cs.cam_key_probe_refs < 4u)) {
                need_heap_probe = true;
            }
        }
    }

    if (!cs.bound_pipe_is_ui) {
        if (cs.current_pass_depth_eligible && cs.current_pass_depth.image != VK_NULL_HANDLE &&
            !cs.bound_pipe_depth_test_off && !cs.bound_pipe_depth_write_off) {
            cs.fast_draw_depth_inc = 1;
        }
        if (cs.in_temporal_pass && cs.pass_is_3d_scene && !cs.current_pass_is_mrt &&
            cs.current_pass_color0.image != VK_NULL_HANDLE && !cs.bound_pipe_depth_test_off) {
            cs.fast_draw_color_inc = 1;
        }
    }
    cs.fast_draw_transparent =
        cs.in_temporal_pass && cs.bound_pipe_blend0_on && cs.bound_pipe_depth_write_off &&
        !cs.bound_pipe_is_ui;
    cs.fast_draw_3d_inc = (cs.in_temporal_pass && cs.pass_is_3d_scene) ? 1 : 0;

    if (cs.in_temporal_pass && cs.pass_is_3d_scene && !cs.bound_pipe_is_ui &&
        !cs.bound_pipe_depth_test_off && !cs.debug_skip) {
        const uint32_t rw =
            (cs.scene_snapshot.valid && cs.scene_snapshot.render_extent.width != 0)
                ? cs.scene_snapshot.render_extent.width
                : cs.pass_render_w;
        const uint32_t rh =
            (cs.scene_snapshot.valid && cs.scene_snapshot.render_extent.height != 0)
                ? cs.scene_snapshot.render_extent.height
                : cs.pass_render_h;
        const uint32_t dw =
            (cs.scene_snapshot.valid && cs.scene_snapshot.scene_extent.width != 0)
                ? cs.scene_snapshot.scene_extent.width
                : cs.pass_display_w;
        if (rw != 0 && rh != 0 && dw != 0) {
            const bool yf = cs.viewport_y_known
                                ? cs.viewport_y_flipped
                                : (cs.bound_pipe_static_vp0 ? cs.bound_pipe_static_vp0_neg_h : false);
            cs.fast_jitter_y_flip = yf;
            const bool vs_jitter_cfg =
                modes_r4 ? cs.cached_vs_jitter_cfg
                         : FramePipeline::Synthesized::ConfiguredProjectionVsJitter();
            if (vs_jitter_cfg) {
                cs.fast_jitter_req_inc = 1;
                if (cs.active_hw_has_vs_jitter) {
                    cs.fast_jitter_inst_inc = 1;
                    if (!cs.jitter_suppressed && cs.cached_jitter_push_active) {
                        const float pjx = cs.cached_jitter_ndc[0];
                        const float pjy = cs.cached_jitter_ndc[1];
                        if (std::fabs(pjx) > 1e-8f || std::fabs(pjy) > 1e-8f) {
                            cs.fast_jitter_push_inc = 1;
                            if (!modes_r4 || !cs.scene_jitter.applied_in_scene ||
                                cs.scene_jitter.applied_y_flipped != yf) {
                                cs.fast_jitter_apply = true;
                                cs.fast_jitter_px[0] = 0.5f * pjx * static_cast<float>(rw);
                                cs.fast_jitter_px[1] =
                                    (yf ? -0.5f : 0.5f) * pjy * static_cast<float>(rh);
                                cs.fast_jitter_ndc[0] = pjx;
                                cs.fast_jitter_ndc[1] = pjy;
                            }
                        }
                    }
                }
            } else if (vp_jitter_on) {
                cs.fast_jitter_req_inc = 1;
                if (cs.in_drs_pass && cs.viewport_jitter_applied && !cs.jitter_suppressed) {
                    if (!cs.scene_snapshot.valid) {
                        cs.draw_fast_mode = kDrawFastSlow;
                        return;
                    }
                    cs.fast_jitter_inst_inc = 1;
                    cs.fast_jitter_push_inc = 1;
                    const float jx = cs.scene_snapshot.cur_jitter[0];
                    const float jy = cs.scene_snapshot.cur_jitter[1];
                    if (std::fabs(jx) > 1e-8f || std::fabs(jy) > 1e-8f) {
                        cs.fast_jitter_apply = true;
                        cs.fast_jitter_px[0] = jx;
                        cs.fast_jitter_px[1] = jy;
                    }
                }
            } else if ((modes_r4 ? (cs.cached_cpu_jitter_on && !cs.cached_jitter_cbv_off)
                                 : (FramePipeline::Synthesized::ProjectionCpuJitterInjection() &&
                                    !DrsProfile::JitterCbvOff()))) {
                cs.fast_jitter_req_inc = 1;
                if (!cs.jitter_suppressed && !cs.proj_jitter_refs.empty()) {
                    if (!cs.scene_snapshot.valid) {
                        cs.draw_fast_mode = kDrawFastSlow;
                        return;
                    }
                    cs.fast_jitter_inst_inc = 1;
                    cs.fast_jitter_push_inc = 1;
                    const float jx = cs.scene_snapshot.cur_jitter[0];
                    const float jy = cs.scene_snapshot.cur_jitter[1];
                    if (std::fabs(jx) > 1e-8f || std::fabs(jy) > 1e-8f) {
                        cs.fast_jitter_apply = true;
                        cs.fast_jitter_px[0] = jx;
                        cs.fast_jitter_px[1] = jy;
                    }
                }
            }
        }
    }
    cs.fast_jitter_unstamped = cs.fast_jitter_apply;
    cs.draw_fast_mode = need_heap_probe ? kDrawFastHeapProbe : kDrawFastInPass;
}

void ResetCommandStateKeepCapacity(CommandState& cs) {
    cs.draw_fast_mode = kDrawFastOutsidePass;
    cs.fast_draw_depth_inc = 0;
    cs.fast_draw_color_inc = 0;
    cs.fast_draw_3d_inc = 0;
    cs.fast_draw_transparent = false;
    cs.fast_jitter_req_inc = 0;
    cs.fast_jitter_inst_inc = 0;
    cs.fast_jitter_push_inc = 0;
    cs.fast_jitter_apply = false;
    cs.fast_jitter_unstamped = false;
    cs.fast_jitter_y_flip = false;
    cs.fast_jitter_px[0] = 0.0f;
    cs.fast_jitter_px[1] = 0.0f;
    cs.fast_jitter_ndc[0] = 0.0f;
    cs.fast_jitter_ndc[1] = 0.0f;
    cs.bound_pipe_obj_mv_probed = false;
    cs.bound_pipe_needs_kinematic = false;
    cs.bound_pipe_probed_in_cb = false;
    cs.bound_pipe_static_vp0 = false;
    cs.bound_pipe_static_vp0_neg_h = false;
    cs.bound_pipe_obj_mv_epoch = 0;
    cs.last_probed_push_seq = UINT64_MAX;
    cs.last_probed_pipe = VK_NULL_HANDLE;
    cs.attempted_pass_uniforms_pipe = VK_NULL_HANDLE;
    cs.synced_proj_jitter_refs = 0;
    cs.ds_upscaled_in_frame_cached = false;
    cs.ds_frame_is_native_aa_cached = false;
    cs.ds_has_cleared_no_draw_cached = false;
    cs.cached_base_render_w = 0;
    cs.cached_base_render_h = 0;
    cs.cached_base_display_w = 0;
    cs.cached_base_display_h = 0;
    cs.cached_scale_x = 1.0f;
    cs.cached_scale_y = 1.0f;
    cs.device = VK_NULL_HANDLE;
    cs.recorded_frame = 0;
    cs.recorded_jitter_frame = 0;
    cs.in_pass = false;
    cs.in_drs_pass = false;
    cs.in_temporal_pass = false;
    cs.pass_is_native_aa = false;
    cs.pass_is_3d_scene = false;
    cs.captured_pass_uniforms = false;
    cs.bound_pipe_has_push_ubos = false;
    cs.had_pass_or_dispatch = false;
    cs.upscaled_in_cmd = false;
    cs.had_drs_scene = false;
    cs.had_temporal_scene = false;
    cs.had_hdr = false;
    cs.saw_swapchain_pass = false;
    cs.last_scene_pass_mrt = false;
    cs.drs_passes = 0;
    cs.mixed_res = false;
    cs.mixed_kind = 0;
    cs.fullres_known = false;
    cs.fullres_check_pipeline = VK_NULL_HANDLE;
    cs.fullres_check_generation = UINT32_MAX;
    cs.trace_samples_in_pass = 0;
    cs.passive_checks_in_pass = 0;
    cs.debug_skip = false;
    cs.pending_persistent_image = VK_NULL_HANDLE;
    cs.began_after_swapchain = false;
    cs.pass_scene_sized = true;
    cs.descriptor_generation = 0;
    cs.mask_cache_valid = false;
    cs.mask_cache_pipeline = VK_NULL_HANDLE;
    cs.mask_cache_generation = 0;
    cs.mask_cache.keys.clear();
    cs.drs_scaled_images.clear();
    cs.last_drs_color = {};
    cs.prev_last_drs_color = {};
    cs.last_drs_any_color = {};
    cs.last_drs_depth = {};
    cs.last_drs_normals = {};
    cs.current_pass_color_targets.clear();
    cs.current_pass_mrt_vel_mask = 0;
    cs.current_pass_mrt_norm_mask = 0;
    cs.current_pass_mrt_col_mask = 0;
    cs.has_translator_camera = false;
    cs.translator_camera_set = 0;
    cs.translator_camera_binding = 0;
    cs.translator_camera_offset = 0;
    cs.current_pass_depth = {};
    cs.current_pass_depth_eligible = false;
    cs.current_pass_depth_writes = 0;
    cs.current_pass_scene_color_writes = 0;
    cs.scene_color_writes = 0;
    cs.drs_depth_candidates.clear();
    cs.saw_transparent_drs_draws = false;
    cs.obj_mv_cleared_in_frame = false;
    cs.obj_mv_wrote_in_frame = false;
    cs.obj_mv_cleared_in_cb = false;
    cs.obj_mv_wrote_in_cb = false;
    cs.reactive_cleared_in_frame = false;
    cs.reactive_cleared_in_cb = false;
    cs.reactive_wrote_in_cb = false;
    cs.learned_offscreen_ui_in_cb.clear();
    cs.obj_mv_probed_pipes.clear();
    cs.current_pass_motion_candidates.clear();
    cs.motion_candidates.clear();
    cs.last_scene_uniforms.clear();
    cs.scene_display_w = 0;
    cs.scene_display_h = 0;
    cs.current_render_pass = VK_NULL_HANDLE;
    cs.current_framebuffer = VK_NULL_HANDLE;
    cs.bound_graphics = VK_NULL_HANDLE;
    cs.active_hw_graphics = VK_NULL_HANDLE;
    cs.graphics_bound_outside_pass = false;
    cs.bound_compute = VK_NULL_HANDLE;
    cs.active_hw_compute = VK_NULL_HANDLE;
    cs.compute_variant_bound = false;
    cs.app_viewports.clear();
    cs.app_viewport_set.clear();
    cs.app_viewports_with_count.clear();
    cs.viewport_with_count_ext = false;
    cs.app_scissors.clear();
    cs.app_scissor_set.clear();
    cs.app_scissors_with_count.clear();
    cs.scissor_with_count_ext = false;
    cs.vp_sc_dirty = true;
    cs.ds_had_drs_scene_cached = false;
    cs.ds_had_temporal_scene_cached = false;
    cs.active_hw_has_vs_jitter = false;
    cs.bound_pipe_skip_non_drs = false;
    cs.bound_pipe_has_sampled_images = true;
    cs.bound_pipe_is_ui = false;
    cs.bound_pipe_depth_test_off = false;
    cs.bound_pipe_depth_write_off = false;
    cs.bound_pipe_blend0_on = false;
    cs.viewport_jitter_applied = false;
    cs.bound_pipe_fs_hash = 0;
    cs.has_samplable_drs_images = false;
    cs.jitter_suppressed = false;
    cs.viewport_y_flipped = false;
    cs.viewport_y_known = false;
    cs.last_vp_used_with_count = false;
    cs.app_viewport_neg_height = false;
    cs.scene_snapshot = {};
    cs.scene_jitter = {};
    cs.current_pass_draws = 0;
    cs.current_pass_has_draws = false;
    cs.native_fs_pending = false;
    cs.current_pass_is_mrt = false;
    cs.current_pass_color_load_clear = false;
    cs.current_pass_uniforms.clear();
    cs.current_pass_pending_heap_ubos.clear();
    cs.pending_heap_ubos.clear();
    cs.census_passes.clear();
    cs.census_ubo_refs = 0;
    cs.bound_pipe_push_ubos.clear();
    cs.bound_pipe_push_ubos_ptr = nullptr;
    cs.bound_pipe_epoch = 0;
    cs.cached_heap_mode = false;
    cs.cached_jitter_push_active = false;
    cs.cached_jitter_ndc[0] = 0.0f;
    cs.cached_jitter_ndc[1] = 0.0f;
    ++cs.pass_pipe_cache_gen;
    cs.pass_pipe_cache_cursor = 0;
    cs.current_pipe_fast = nullptr;
    cs.proj_jitter_refs.clear();
    cs.proj_jitter_camera = {};
    cs.proj_jitter_seen_heap_offsets.clear();
    cs.proj_jitter_seen_push_addrs.clear();
    cs.pending_heap_ubos_draws = 0;
    cs.pending_heap_ubos_mrt = false;
    cs.best_scene_uniforms_draws = 0;
    cs.best_scene_uniforms_mrt = false;
    cs.current_pass_attachments.clear();
    cs.current_pass_color0 = {};
    cs.in_dynamic_rendering = false;
    cs.rendering_is_khr = false;
    cs.has_saved_rendering_info = false;
    cs.saved_rendering_flags = 0;
    cs.saved_render_area = {};
    cs.entered_render_area = {};
    cs.app_render_area = {};
    cs.saved_layer_count = 1;
    cs.saved_view_mask = 0;
    cs.saved_color_attachments_count = 0;
    cs.saved_color_attachments.clear();
    cs.saved_has_depth_attachment = false;
    cs.saved_depth_attachment = {};
    cs.saved_has_stencil_attachment = false;
    cs.saved_stencil_attachment = {};
    cs.pass_display_w = 0;
    cs.pass_display_h = 0;
    cs.pass_render_w = 0;
    cs.pass_render_h = 0;
    cs.scratch_sampled.clear();
    cs.scratch_storage.clear();
    cs.scratch_uniforms.clear();
    cs.scratch_mask.keys.clear();
    cs.in_recording = false;
    cs.inline_same_pipe_probed = false;
    cs.inline_last_probed_seq = UINT32_MAX;
    cs.has_unflushed_pass_stats = false;
    cs.unflushed_saw_transparent = false;
    cs.unflushed_had_jitter_info = false;
    cs.unflushed_scene_color_writes = 0;
    cs.unflushed_pass_jitter = {};
    cs.unflushed_depth_cands.clear();
    cs.unflushed_clear_ops_count = 0;
    cs.cached_have_heap_camera = false;
    cs.cached_vp_jitter_mode = false;
    cs.cached_pass_scales_ready = false;
    cs.cached_pass_jitter_ready = false;
    cs.cached_pass_sx = 1.0f;
    cs.cached_pass_sy = 1.0f;
    cs.cached_pass_jx = 0.0f;
    cs.cached_pass_jy = 0.0f;
    cs.bound_pipe_has_dyn_vp_sc = false;
    cs.inline_obj_mv_probed_count = 0;
    cs.inline_obj_mv_draw_slots = 0;
    cs.unflushed_depth_write_color0 = VK_NULL_HANDLE;
    cs.inline_seen_heap_count = 0;
    cs.inline_seen_push_count = 0;
    cs.began_present_epoch = 0;
    cs.began_frame_state_epoch = 0;
    cs.began_device_frame = 0;
    cs.synced_heap_rebuild_seq = 0;
    cs.bound_scene_info_sid = 0;
    cs.cached_bind_ctx_key = 0;
    cs.cached_bind_ctx_gen = 0;
    cs.cam_key_probe_refs = 0;
    cs.unmerged_drs_dispatches = 0;
    cs.cached_comp_app_pipe = VK_NULL_HANDLE;
    cs.cached_comp_pipe_epoch = 0;
    cs.cached_comp_known = false;
    cs.cached_pass_modes_ready = false;
    ResetPassDiagCounters(cs);
}

void ReconcileCommandDestroyedHandlesLocked(const GlobalState& state, CommandState& cs) {
    const uint64_t cur_seq = state.destroy_seq.load(std::memory_order_acquire);
    if (cs.synced_destroy_seq == cur_seq) {
        return;
    }
    for (const auto& di : state.destroyed_images) {
        if (di.seq <= cs.synced_destroy_seq) continue;
        const VkImage image = di.image;
        cs.drs_scaled_images.erase(image);
        if (cs.last_drs_color.image == image) cs.last_drs_color = Frames::FrameImage{};
        if (cs.last_drs_any_color.image == image) cs.last_drs_any_color = Frames::FrameImage{};
        if (cs.last_drs_depth.image == image) cs.last_drs_depth = Frames::FrameImage{};
        if (cs.current_pass_depth.image == image) {
            cs.current_pass_depth = Frames::FrameImage{};
            cs.current_pass_depth_writes = 0;
        }
        std::erase_if(cs.drs_depth_candidates,
                      [image](const DepthCandidate& c) { return c.image.image == image; });
        std::erase_if(cs.unflushed_depth_cands,
                      [image](const DepthCandidate& c) { return c.image.image == image; });
    }
    for (const auto& dv : state.destroyed_views) {
        if (dv.seq <= cs.synced_destroy_seq) continue;
        const VkImageView view = dv.view;
        if (cs.last_drs_color.view == view) cs.last_drs_color.view = VK_NULL_HANDLE;
        if (cs.last_drs_any_color.view == view) cs.last_drs_any_color.view = VK_NULL_HANDLE;
        if (cs.last_drs_depth.view == view) cs.last_drs_depth.view = VK_NULL_HANDLE;
        if (cs.current_pass_depth.view == view) cs.current_pass_depth.view = VK_NULL_HANDLE;
        for (DepthCandidate& c : cs.drs_depth_candidates) {
            if (c.image.view == view) c.image.view = VK_NULL_HANDLE;
        }
        for (DepthCandidate& c : cs.unflushed_depth_cands) {
            if (c.image.view == view) c.image.view = VK_NULL_HANDLE;
        }
    }
    cs.synced_destroy_seq = cur_seq;
}

DeviceFrameState& FrameStateForLocked(GlobalState& state, VkDevice device) {
    return state.device_frames[device];
}

std::atomic<uint32_t> patched_shaders{0};
thread_local bool in_pre_ui_insertion = false;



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
    if (!TrackingActive() || info == nullptr || info->imageType != VK_IMAGE_TYPE_2D ||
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

static void NotePipelineSemanticsOnCmd(CommandState& cs, const GraphicsPipelineRecord& rec) {
    if (cs.in_temporal_pass && rec.fs_semantics.valid) {
        cs.current_pass_mrt_vel_mask |= rec.fs_semantics.mrt_depth_vel_mask;
        cs.current_pass_mrt_norm_mask |= rec.fs_semantics.mrt_normal_mask;
        cs.current_pass_mrt_col_mask |= rec.fs_semantics.mrt_color_mask;
    }
    if (cs.in_temporal_pass && cs.pass_is_3d_scene && !rec.is_ui && !rec.is_shadow &&
        !rec.semantic_skybox && rec.vs_semantics.valid && rec.vs_semantics.has_camera_binding &&
        !cs.has_translator_camera) {
        cs.has_translator_camera = true;
        cs.translator_camera_set = rec.vs_semantics.camera_set;
        cs.translator_camera_binding = rec.vs_semantics.camera_binding;
        cs.translator_camera_offset = rec.vs_semantics.camera_byte_offset;
    }
    if (cs.in_pass && !cs.current_pass_depth_eligible && !cs.saw_swapchain_pass &&
        (rec.is_ui || rec.semantic_ui2d) && cs.current_pass_color0.image != VK_NULL_HANDLE) {
        cs.learned_offscreen_ui_in_cb.insert(cs.current_pass_color0.image);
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
    if (!TrackingActive() || image == VK_NULL_HANDLE || info == nullptr) {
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
    state.SetImageLayout(image, info->initialLayout);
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
    if (!TrackingActive() || image == VK_NULL_HANDLE) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    if (const auto old_it = state.images.find(image); old_it != state.images.end()) {
        UpdateSceneColorExtentCountLocked(state, old_it->second, -1);
        state.images.erase(old_it);
    }
    state.EraseImageLayout(image);
    for (auto& [dev, ds] : state.device_frames) {
        ds.drs_scaled_images.erase(image);
        ds.fullres_images.erase(image);
        ds.persistent_images.erase(image);
        ds.offscreen_ui_images.erase(image);
        if (ds.learned_scene_depth_image == image) {
            ds.learned_scene_depth_image = VK_NULL_HANDLE;
        }
        ds.depth_clear_stats.erase(image);
        ds.force_eager_depth_snap_images.erase(image);
        if (ds.last_drs_color.image == image) {
            ds.last_drs_color = Frames::FrameImage{};
        }
        if (ds.last_drs_any_color.image == image) {
            ds.last_drs_any_color = Frames::FrameImage{};
        }
        if (ds.last_drs_depth.image == image) {
            ds.last_drs_depth = Frames::FrameImage{};
        }
        if (ds.last_drs_normals.image == image) {
            ds.last_drs_normals = Frames::FrameImage{};
        }
        std::erase_if(ds.drs_depth_candidates,
                      [image](const DepthCandidate& c) { return c.image.image == image; });
        std::erase_if(ds.recorded_drs_depth_candidates,
                      [image](const DepthCandidate& c) { return c.image.image == image; });
    }
    {
        const uint64_t seq = state.destroy_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
        state.destroyed_images.push_back({seq, image});
        while (state.destroyed_images.size() > 512) {
            state.destroyed_images.pop_front();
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
        if (ds.last_drs_normals.view == view) {
            ds.last_drs_normals.view = VK_NULL_HANDLE;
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
    {
        const uint64_t seq = state.destroy_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
        state.destroyed_views.push_back({seq, view});
        while (state.destroyed_views.size() > 512) {
            state.destroyed_views.pop_front();
        }
    }
}

void NoteRenderPass(VkRenderPass pass, const VkRenderPassCreateInfo* info) {
    if (!TrackingActive() || pass == VK_NULL_HANDLE || info == nullptr) {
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
    if (!TrackingActive() || pass == VK_NULL_HANDLE || info == nullptr) {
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
    if (!TrackingActive() || pass == VK_NULL_HANDLE) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    state.render_passes.erase(pass);
}

void BeginCommandBuffer(VkCommandBuffer cmd) {
    if (!Active()) {
        return;
    }
    DrsHeap::ResetCommandBuffer(cmd);
    DrsProfile::PollForceOff();
    const VkDevice dev = Device(cmd).device;
    const bool heap_mode = DrsHeap::HeapMode(dev);
    GlobalState& state = State();
    CommandState* cs = RecordingCommandStateFast(state, cmd, /*create_if_missing=*/true);
    if (cs == nullptr) {
        return;
    }
    ResetCommandStateKeepCapacity(*cs);
    cs->device = dev;
    cs->cached_heap_mode = heap_mode;
    std::scoped_lock guard{state.mutex};
    cs->synced_destroy_seq = state.destroy_seq.load(std::memory_order_relaxed);
    DeviceFrameState& ds = FrameStateForLocked(state, dev);
    SyncFrameNumberLocked(ds, dev);
    cs->began_present_epoch = state.present_epoch.load(std::memory_order_acquire);
    cs->began_frame_state_epoch = state.frame_state_epoch.load(std::memory_order_acquire);
    cs->began_device_frame = ds.current_frame;
    cs->recorded_jitter_frame = ds.scene_jitter_index;
    cs->proj_jitter_camera =
        DrsProjJitter::MakeCameraProbeHint(ds.proj_jitter_state, cs->recorded_jitter_frame);
    cs->began_after_swapchain = ds.saw_swapchain_pass_in_frame || ds.swapchain_submitted_in_frame;
    // If an earlier command buffer in the same frame recorded a 3D scene pass without yet reaching
    // the pre-UI upscaler boundary, inherit its pending scene state.
    if ((ds.had_drs_scene_in_frame || ds.had_temporal_scene_in_frame) &&
        !ds.upscaled_in_current_frame) {
        cs->had_drs_scene = ds.had_drs_scene_in_frame;
        cs->ds_had_drs_scene_cached = ds.had_drs_scene_in_frame;
        cs->had_temporal_scene = ds.had_temporal_scene_in_frame;
        cs->ds_had_temporal_scene_cached = ds.had_temporal_scene_in_frame;
        cs->scene_snapshot = ds.active_scene_snapshot;
        if (cs->scene_snapshot.valid) {
            cs->recorded_jitter_frame = cs->scene_snapshot.jitter_index;
        }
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
        cs->viewport_y_known = ds.viewport_y_known_in_frame;
        cs->last_scene_pass_mrt = ds.last_scene_pass_mrt_in_frame;
    }
    cs->ds_upscaled_in_frame_cached = ds.upscaled_in_current_frame;
    cs->ds_frame_is_native_aa_cached =
        ds.prev_completed_native_aa && ds.upscaled_in_current_frame;
    cs->ds_has_cleared_no_draw_cached = !ds.cleared_no_draw_images.empty();
    cs->cached_have_heap_camera =
        ds.shared_heap_camera.valid && !ds.prev_heap_scene_uniforms.empty();
    cs->cached_vp_jitter_mode = FramePipeline::Synthesized::ViewportJitterInjection();
    ResolveExtentsLocked(state, 0, 0, &cs->cached_base_render_w, &cs->cached_base_render_h,
                         &cs->cached_base_display_w, &cs->cached_base_display_h,
                         &cs->cached_scale_x, &cs->cached_scale_y);
    if (DrsPerf::CmdRecordFast()) {
        cs->in_recording = true;
        const uint64_t rec_ep = state.rec_cmd_epoch.load(std::memory_order_acquire);
        PrimeRecordingTls(cmd, cs, rec_ep);
    }
    RecomputeDrawFastState(*cs);
    TraceEvent(kTraceBeginCb, cmd, 0, ds.current_frame, 0, 0, VK_FORMAT_UNDEFINED,
               cs->had_drs_scene ? kTfHadDrsScene : 0u, ds.drs_passes_in_frame);
}

void EndCommandBuffer(VkCommandBuffer cmd) {
    if (!Active() || cmd == VK_NULL_HANDLE ||
        (!DrsPerf::CmdRecordFast() && !DrsPerf::BindPassFastR5())) {
        return;
    }
    GlobalState& state = State();
    bool need_flush = false;
    {
        DrsCmdShard& shard = ShardFor(state, cmd);
        std::scoped_lock shard_guard{shard.mutex};
        const auto it = shard.commands.find(cmd);
        if (it != shard.commands.end() && it->second != nullptr) {
            if (DrsPerf::CmdRecordFast() && it->second->in_recording) {
                it->second->in_recording = false;
                state.rec_cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
                DrsPerf::InvalidateInlineFastGuard();
            }
            need_flush = it->second->has_unflushed_pass_stats &&
                         it->second->device != VK_NULL_HANDLE;
        }
    }
    if (need_flush) {
        std::scoped_lock guard{state.mutex};
        std::unique_lock<std::mutex> cmd_guard;
        if (CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
            cs != nullptr && cs->has_unflushed_pass_stats && cs->device != VK_NULL_HANDLE) {
            FlushUnmergedPassStatsLocked(*cs, FrameStateForLocked(state, cs->device));
        }
    }
}

void ResetCommandBuffer(VkCommandBuffer cmd) {
    if (!Active()) {
        return;
    }
    DrsHeap::ResetCommandBuffer(cmd);
    GlobalState& state = State();
    DrsCmdShard& shard = ShardFor(state, cmd);
    std::scoped_lock shard_guard{shard.mutex};
    const auto it = shard.commands.find(cmd);
    if (it != shard.commands.end() && it->second != nullptr) {
        const bool was_rec = it->second->in_recording;
        ResetCommandStateKeepCapacity(*it->second);
        if (was_rec) {
            state.rec_cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
        DrsPerf::InvalidateInlineFastGuard();
        }
    }
}

void ForgetCommandBuffer(VkCommandBuffer cmd) {
    if (!TrackingActive()) {
        return;
    }
    EraseCommandStateLocked(State(), cmd);
}

void NoteCommandBuffers(VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers) {
    if (!TrackingActive() || buffers == nullptr || count == 0) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock pool_guard{state.pool_mutex};
    std::unordered_set<VkCommandBuffer>& children = state.command_pool_buffers[pool];
    for (uint32_t i = 0; i < count; ++i) {
        children.insert(buffers[i]);
        EraseCommandStateLocked(state, buffers[i]);
    }
}

void ReleaseCommandBuffers(VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers) {
    if (!TrackingActive() || buffers == nullptr || count == 0) {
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
    if (!TrackingActive()) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock pool_guard{state.pool_mutex};
    const auto it = state.command_pool_buffers.find(pool);
    if (it == state.command_pool_buffers.end()) {
        return;
    }
    bool any_recording = false;
    for (VkCommandBuffer cmd : it->second) {
        DrsCmdShard& shard = ShardFor(state, cmd);
        std::scoped_lock sguard{shard.mutex};
        auto cit = shard.commands.find(cmd);
        if (cit != shard.commands.end() && cit->second != nullptr) {
            if (cit->second->in_recording) {
                any_recording = true;
            }
            ResetCommandStateKeepCapacity(*cit->second);
        }
    }
    if (any_recording) {
        state.rec_cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
        DrsPerf::InvalidateInlineFastGuard();
    }
}

void ForgetCommandPool(VkCommandPool pool) {
    if (!TrackingActive()) {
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
    if (!TrackingActive() || barriers == nullptr || count == 0) {
        return;
    }
    GlobalState& state = State();
    bool saw_present_barrier_on_swapchain = false;
    for (uint32_t i = 0; i < count; ++i) {
        const VkImage img = barriers[i].image;
        const VkImageLayout nl = barriers[i].newLayout;
        if (img != VK_NULL_HANDLE && nl != VK_IMAGE_LAYOUT_UNDEFINED) {
            state.SetImageLayout(img, nl);
            if (nl == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR && Frames::IsSwapchainImage(img)) {
                saw_present_barrier_on_swapchain = true;
            }
        }
    }
    if (saw_present_barrier_on_swapchain) {
        if (CommandState* cs = RecordingCommandStateFast(state, cmd); cs != nullptr) {
            if (cs->had_pass_or_dispatch) {
                cs->saw_swapchain_pass = true;
            } else {
                const VkDevice dev = cs->device != VK_NULL_HANDLE ? cs->device : Device(cmd).device;
                std::shared_lock guard{state.mutex};
                const auto ds_it = state.device_frames.find(dev);
                if (ds_it != state.device_frames.end() &&
                    ds_it->second.had_pass_or_dispatch_in_frame) {
                    cs->saw_swapchain_pass = true;
                }
            }
        }
    }
}

void NotePipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfo* info) {
    if (!TrackingActive() || info == nullptr || info->pImageMemoryBarriers == nullptr ||
        info->imageMemoryBarrierCount == 0) {
        return;
    }
    GlobalState& state = State();
    bool saw_present_barrier_on_swapchain = false;
    for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
        const VkImage img = info->pImageMemoryBarriers[i].image;
        const VkImageLayout nl = info->pImageMemoryBarriers[i].newLayout;
        if (img != VK_NULL_HANDLE && nl != VK_IMAGE_LAYOUT_UNDEFINED) {
            state.SetImageLayout(img, nl);
            if (nl == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR && Frames::IsSwapchainImage(img)) {
                saw_present_barrier_on_swapchain = true;
            }
        }
    }
    if (saw_present_barrier_on_swapchain) {
        if (CommandState* cs = RecordingCommandStateFast(state, cmd); cs != nullptr) {
            if (cs->had_pass_or_dispatch) {
                cs->saw_swapchain_pass = true;
            } else {
                const VkDevice dev = cs->device != VK_NULL_HANDLE ? cs->device : Device(cmd).device;
                std::shared_lock guard{state.mutex};
                const auto ds_it = state.device_frames.find(dev);
                if (ds_it != state.device_frames.end() &&
                    ds_it->second.had_pass_or_dispatch_in_frame) {
                    cs->saw_swapchain_pass = true;
                }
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
                if (rp->depth_index < rp->load_ops.size()) {
                    const VkAttachmentLoadOp dlop = rp->load_ops[rp->depth_index];
                    if (dlop == VK_ATTACHMENT_LOAD_OP_CLEAR) {
                        inputs.depth_load_clear = true;
                    }
                    if (dlop == VK_ATTACHMENT_LOAD_OP_CLEAR ||
                        dlop == VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
                        inputs.depth_destructive_load = true;
                    }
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
    if (CommandState* cs = RecordingCommandStateFast(State(), cmd); cs != nullptr) {
        cs->app_render_area = app_area;
        cs->entered_render_area = info->renderArea;
    }
}

namespace {

void MergeSceneJitterTelemetry(SceneJitterTelemetry* dst, const SceneJitterTelemetry& src) {
    dst->variants_requested += src.variants_requested;
    dst->position_rewrite_installed += src.position_rewrite_installed;
    dst->bound_and_pushed_draws += src.bound_and_pushed_draws;
    if (src.applied_in_scene) {
        dst->applied_in_scene = true;
        dst->applied_jitter_px[0] = src.applied_jitter_px[0];
        dst->applied_jitter_px[1] = src.applied_jitter_px[1];
        dst->applied_ndc[0] = src.applied_ndc[0];
        dst->applied_ndc[1] = src.applied_ndc[1];
        dst->applied_y_flipped = src.applied_y_flipped;
    }
}

bool ResolveCommandViewportYFlippedLocked(const GlobalState& state, const CommandState& cs,
                                          const DeviceFrameState* ds,
                                          bool* out_known = nullptr) {
    if (out_known != nullptr) {
        *out_known = false;
    }
    if (cs.bound_graphics != VK_NULL_HANDLE) {
        const auto pit = state.graphics_pipelines.find(cs.bound_graphics);
        if (pit != state.graphics_pipelines.end()) {
            const GraphicsPipelineRecord& pipe = pit->second;
            if (pipe.has_dynamic_viewport_with_count) {
                if (!cs.app_viewports_with_count.empty()) {
                    if (out_known != nullptr) {
                        *out_known = true;
                    }
                    return cs.app_viewports_with_count[0].height < 0.0f;
                }
            } else if (pipe.has_dynamic_viewport) {
                if (!cs.app_viewports.empty() && !cs.app_viewport_set.empty() &&
                    cs.app_viewport_set[0]) {
                    if (out_known != nullptr) {
                        *out_known = true;
                    }
                    return cs.app_viewports[0].height < 0.0f;
                }
            } else if (!pipe.static_viewports.empty()) {
                if (out_known != nullptr) {
                    *out_known = true;
                }
                return pipe.static_viewports[0].height < 0.0f;
            }
        }
    }
    if (cs.last_vp_used_with_count && !cs.app_viewports_with_count.empty()) {
        if (out_known != nullptr) {
            *out_known = true;
        }
        return cs.app_viewports_with_count[0].height < 0.0f;
    }
    if (!cs.last_vp_used_with_count && !cs.app_viewports.empty() &&
        !cs.app_viewport_set.empty() && cs.app_viewport_set[0]) {
        if (out_known != nullptr) {
            *out_known = true;
        }
        return cs.app_viewports[0].height < 0.0f;
    }
    if (!cs.app_viewports_with_count.empty()) {
        if (out_known != nullptr) {
            *out_known = true;
        }
        return cs.app_viewports_with_count[0].height < 0.0f;
    }
    if (!cs.app_viewports.empty() && !cs.app_viewport_set.empty() && cs.app_viewport_set[0]) {
        if (out_known != nullptr) {
            *out_known = true;
        }
        return cs.app_viewports[0].height < 0.0f;
    }
    if (cs.viewport_y_known) {
        if (out_known != nullptr) {
            *out_known = true;
        }
        return cs.viewport_y_flipped;
    }
    if (ds != nullptr && ds->viewport_y_known_in_frame) {
        if (out_known != nullptr) {
            *out_known = true;
        }
        return ds->viewport_y_flipped_in_frame;
    }
    return cs.viewport_y_flipped || (ds != nullptr && ds->viewport_y_flipped_in_frame);
}

void FillPassTargetGeometryLocked(const GlobalState& state, const CommandState& cs,
                                  const GraphicsPipelineRecord& rec, HeapVariantRequest* req) {
    if (cs.pass_display_w != 0 && cs.pass_display_h != 0 && cs.pass_render_w != 0 &&
        cs.pass_render_h != 0) {
        req->target_render_w = cs.pass_render_w;
        req->target_render_h = cs.pass_render_h;
        req->target_display_w = cs.pass_display_w;
        req->target_display_h = cs.pass_display_h;
        req->pass_scale_x =
            static_cast<float>(cs.pass_render_w) / static_cast<float>(cs.pass_display_w);
        req->pass_scale_y =
            static_cast<float>(cs.pass_render_h) / static_cast<float>(cs.pass_display_h);
        return;
    }
    if (SceneSnapshotEnabled() && cs.scene_snapshot.valid &&
        cs.scene_snapshot.render_extent.width != 0 && cs.scene_snapshot.scene_extent.width != 0) {
        req->target_render_w = cs.scene_snapshot.render_extent.width;
        req->target_render_h = cs.scene_snapshot.render_extent.height;
        req->target_display_w = cs.scene_snapshot.scene_extent.width;
        req->target_display_h = cs.scene_snapshot.scene_extent.height;
        req->pass_scale_x = static_cast<float>(req->target_render_w) /
                            static_cast<float>(req->target_display_w);
        req->pass_scale_y = static_cast<float>(req->target_render_h) /
                            static_cast<float>(req->target_display_h);
        return;
    }
    if (cs.scene_display_w != 0 && cs.scene_display_h != 0) {
        float raw_sx = 1.0f, raw_sy = 1.0f, sx = 1.0f, sy = 1.0f;
        uint32_t rw = 0, rh = 0, dw = 0, dh = 0;
        ResolveExtentsLocked(state, cs.scene_display_w, cs.scene_display_h, &rw, &rh, &dw, &dh,
                             &sx, &sy, &raw_sx, &raw_sy);
        const uint32_t srw = FramePipeline::Synthesized::ScaledEven(cs.scene_display_w, raw_sx);
        const uint32_t srh = FramePipeline::Synthesized::ScaledEven(cs.scene_display_h, raw_sy);
        if (srw != 0 && srh != 0) {
            req->target_render_w = srw;
            req->target_render_h = srh;
            req->target_display_w = cs.scene_display_w;
            req->target_display_h = cs.scene_display_h;
            req->pass_scale_x = static_cast<float>(srw) / static_cast<float>(cs.scene_display_w);
            req->pass_scale_y = static_cast<float>(srh) / static_cast<float>(cs.scene_display_h);
            return;
        }
    }
    req->target_render_w = rec.render_w;
    req->target_render_h = rec.render_h;
    req->target_display_w = rec.display_w;
    req->target_display_h = rec.display_h;
    req->pass_scale_x = rec.scale_x;
    req->pass_scale_y = rec.scale_y;
}

HeapVariantKey KeyForRequest(const GraphicsPipelineRecord& rec, const HeapVariantRequest& req) {
    HeapVariantKey key{};
    if (req.scaled_viewport) {
        key.flags |= kHeapVarScaledViewport;
    }
    if (req.native_aa_temporal) {
        key.flags |= kHeapVarNativeAaTemporal;
    }
    if (req.post_upscale) {
        key.flags |= kHeapVarPostUpscale;
    }
    if (req.with_object_mv) {
        key.flags |= kHeapVarWithObjectMv;
    }
    if (req.with_mip_bias && req.scaled_viewport && !req.post_upscale) {
        key.flags |= kHeapVarWithMipBias;
    }
    if (req.with_reactive) {
        key.flags |= kHeapVarWithReactive;
    }
    const bool already_dynamic_vp_sc =
        (rec.has_dynamic_viewport || rec.has_dynamic_viewport_with_count) &&
        (rec.has_dynamic_scissor || rec.has_dynamic_scissor_with_count);
    if (req.scaled_viewport && !rec.is_library && !already_dynamic_vp_sc) {
        key.baked_render_w = req.target_render_w != 0 ? req.target_render_w : rec.render_w;
        key.baked_render_h = req.target_render_h != 0 ? req.target_render_h : rec.render_h;
    }
    return key;
}

VkPipeline ChooseHeapGraphicsPipelineLocked(const GlobalState& state, const CommandState& cs,
                                            const GraphicsPipelineRecord& rec,
                                            bool* out_need_create, HeapVariantRequest* out_req,
                                            bool from_begin_pass = false) {
    *out_need_create = false;
    *out_req = HeapVariantRequest{};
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
    const bool is_native_fs_pipe = rec.fs_hash != 0 && DrsProfile::IsNativeFs(rec.fs_hash);

    const bool reactive_enabled = ReactiveMaskEnabled() && !rec.is_ui && !rec.is_shadow;
    const bool split_reactive = reactive_enabled && ReactiveSplitEnabled();
    const ReactiveSource reactive_source = reactive_enabled
        ? SelectReactiveSource(split_reactive, rec.blend0_on && rec.depth_write_off,
                               rec.semantic_alpha_test_or_proc,
                               cs.pass_is_3d_scene && !rec.is_depth_only && !is_native_fs_pipe &&
                                   rec.vs_semantics.has_bone_palette)
        : ReactiveSource::None;
    const bool skinning_fallback = reactive_source == ReactiveSource::Skinning;
    auto can_use_object_mv = [&] {
        DrsProjJitter::ObjectMvLayout layout{};
        return DrsProjJitter::GetObjectMvLayout(dev, rec.original, &layout) &&
               (!skinning_fallback ||
                HasSkinningMotion(layout.use_kinematic_bda, layout.has_bone_palette,
                                  layout.bone_is_buffer_srv, layout.bone_stride));
    };

    if (!vetoed && !already_upscaled && cs.in_drs_pass) {
        HeapVariantRequest base_req{};
        base_req.scaled_viewport = true;
        FillPassTargetGeometryLocked(state, cs, rec, &base_req);

        const bool want_obj_mv =
            ObjectMvEnabled() && cs.pass_is_3d_scene && !rec.is_ui && !rec.is_shadow &&
            !is_native_fs_pipe && !cs.bound_pipe_depth_write_off && !cs.bound_pipe_depth_test_off &&
            can_use_object_mv();
        if (want_obj_mv) {
            HeapVariantRequest req = base_req;
            req.with_object_mv = true;
            req.fallback_to_skinning_reactive = skinning_fallback;
            req.with_mip_bias = DrsMipBiasEnabled();
            const HeapVariantEntry* hit = rec.FindHeapVariant(KeyForRequest(rec, req));
            if (hit != nullptr && hit->attempted) {
                if (hit->pipeline != VK_NULL_HANDLE &&
                    (!skinning_fallback || hit->has_object_mv)) {
                    return hit->pipeline;
                }
            } else {
                *out_need_create = true;
                *out_req = req;
                return VK_NULL_HANDLE;
            }
        }
        if (reactive_source != ReactiveSource::None) {
            HeapVariantRequest req = base_req;
            req.with_reactive = true;
            req.with_mip_bias =
                DrsMipBiasEnabled() && !cs.bound_pipe_depth_test_off && !rec.depth_test_off;
            const HeapVariantEntry* hit = rec.FindHeapVariant(KeyForRequest(rec, req));
            if (hit != nullptr && hit->attempted) {
                if (hit->pipeline != VK_NULL_HANDLE) {
                    return hit->pipeline;
                }
            } else {
                *out_need_create = true;
                *out_req = req;
                return VK_NULL_HANDLE;
            }
        }
        const bool want_mip_bias =
            DrsMipBiasEnabled() && cs.pass_is_3d_scene && !rec.is_ui && !rec.is_shadow &&
            !cs.bound_pipe_depth_test_off && !rec.depth_test_off;
        if (want_mip_bias || (from_begin_pass && !cs.graphics_bound_outside_pass)) {
            HeapVariantRequest mip_req = base_req;
            mip_req.with_mip_bias = true;
            const HeapVariantEntry* mip_hit = rec.FindHeapVariant(KeyForRequest(rec, mip_req));
            if (want_mip_bias) {
                if (mip_hit != nullptr && mip_hit->attempted) {
                    if (mip_hit->pipeline != VK_NULL_HANDLE) {
                        return mip_hit->pipeline;
                    }
                } else {
                    *out_need_create = true;
                    *out_req = mip_req;
                    return VK_NULL_HANDLE;
                }
            } else if (mip_hit != nullptr && mip_hit->attempted &&
                       mip_hit->pipeline != VK_NULL_HANDLE) {
                return mip_hit->pipeline;
            }
        }
        const HeapVariantEntry* hit = rec.FindHeapVariant(KeyForRequest(rec, base_req));
        if (hit != nullptr && hit->attempted) {
            if (hit->pipeline != VK_NULL_HANDLE) {
                return hit->pipeline;
            }
            const bool same_initial_extent =
                base_req.target_render_w == rec.render_w &&
                base_req.target_render_h == rec.render_h;
            return (same_initial_extent && rec.drs_viewport_only != VK_NULL_HANDLE)
                       ? rec.drs_viewport_only
                       : rec.original;
        }
        *out_need_create = true;
        *out_req = base_req;
        return VK_NULL_HANDLE;
    }

    if (!vetoed && !already_upscaled && cs.pass_is_native_aa) {
        if (!cs.pass_is_3d_scene || rec.is_ui || rec.is_shadow || is_native_fs_pipe) {
            return rec.original;
        }
        HeapVariantRequest base_req{};
        base_req.native_aa_temporal = true;
        FillPassTargetGeometryLocked(state, cs, rec, &base_req);

        const bool want_obj_mv =
            ObjectMvEnabled() && !cs.bound_pipe_depth_write_off && !cs.bound_pipe_depth_test_off &&
            can_use_object_mv();
        if (want_obj_mv) {
            HeapVariantRequest req = base_req;
            req.with_object_mv = true;
            req.fallback_to_skinning_reactive = skinning_fallback;
            const HeapVariantEntry* hit = rec.FindHeapVariant(KeyForRequest(rec, req));
            if (hit != nullptr && hit->attempted) {
                if (hit->pipeline != VK_NULL_HANDLE &&
                    (!skinning_fallback || hit->has_object_mv)) {
                    return hit->pipeline;
                }
            } else {
                *out_need_create = true;
                *out_req = req;
                return VK_NULL_HANDLE;
            }
        }
        if (reactive_source != ReactiveSource::None) {
            HeapVariantRequest req = base_req;
            req.with_reactive = true;
            const HeapVariantEntry* hit = rec.FindHeapVariant(KeyForRequest(rec, req));
            if (hit != nullptr && hit->attempted) {
                if (hit->pipeline != VK_NULL_HANDLE) {
                    return hit->pipeline;
                }
            } else {
                *out_need_create = true;
                *out_req = req;
                return VK_NULL_HANDLE;
            }
        }
        const bool is_transparent_scene = rec.blend0_on && rec.depth_write_off;
        const bool want_vs_jitter =
            !rec.skip_vs_jitter && !rec.depth_test_off && !cs.bound_pipe_depth_test_off &&
            FramePipeline::Synthesized::ConfiguredProjectionVsJitter() &&
            DrsHeap::SupportsLayerJitterPush(dev);
        if (!want_vs_jitter && !is_transparent_scene) {
            return rec.original;
        }
        const HeapVariantEntry* hit = rec.FindHeapVariant(KeyForRequest(rec, base_req));
        if (hit != nullptr && hit->attempted) {
            return hit->pipeline != VK_NULL_HANDLE ? hit->pipeline : rec.original;
        }
        *out_need_create = true;
        *out_req = base_req;
        return VK_NULL_HANDLE;
    }

    if (!vetoed && in_drs_window && !cs.bound_pipe_skip_non_drs &&
        rec.has_sampled_image_bindings) {
        HeapVariantRequest req{};
        const HeapVariantEntry* hit = rec.FindHeapVariant(KeyForRequest(rec, req));
        if (hit != nullptr && hit->attempted) {
            return hit->pipeline != VK_NULL_HANDLE ? hit->pipeline : rec.original;
        }
        *out_need_create = true;
        *out_req = req;
        return VK_NULL_HANDLE;
    }
    const bool frame_is_native_aa =
        (cs.scene_snapshot.valid && cs.scene_snapshot.is_native_aa) ||
        (ds != nullptr && ds->prev_completed_native_aa &&
         ds->upscaled_in_current_frame && ds->upscaled_frame == ds->current_frame);
    if (!vetoed && already_upscaled && !frame_is_native_aa && !cs.bound_pipe_skip_non_drs &&
        rec.has_sampled_image_bindings) {
        HeapVariantRequest req{};
        req.post_upscale = true;
        const HeapVariantEntry* hit = rec.FindHeapVariant(KeyForRequest(rec, req));
        if (hit != nullptr && hit->attempted) {
            return hit->pipeline != VK_NULL_HANDLE ? hit->pipeline : rec.original;
        }
        *out_need_create = true;
        *out_req = req;
        return VK_NULL_HANDLE;
    }
    return rec.original;
}

VkPipeline CreateRequestedHeapVariant(VkPipeline original, HeapVariantRequest req) {
    HeapVariantEntry created{};
    VkPipeline variant = GetOrCreateHeapGraphicsVariant(original, req, &created);
    if (req.fallback_to_skinning_reactive && !created.has_object_mv) {
        req.with_object_mv = false;
        req.fallback_to_skinning_reactive = false;
        req.with_reactive = true;
        variant = GetOrCreateHeapGraphicsVariant(original, req);
    }
    return variant;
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
        !cs.in_temporal_pass || !cs.pass_is_3d_scene || cs.jitter_suppressed) {
        return;
    }
    uint32_t rw = cs.pass_render_w;
    uint32_t rh = cs.pass_render_h;
    uint32_t dw = cs.pass_display_w;
    float jitter[2] = {0.0f, 0.0f};
    const auto ds_it = state.device_frames.find(dev);
    const DeviceFrameState* ds = ds_it != state.device_frames.end() ? &ds_it->second : nullptr;
    if (SceneSnapshotEnabled() && cs.scene_snapshot.valid &&
        cs.scene_snapshot.render_extent.width != 0 &&
        cs.scene_snapshot.render_extent.height != 0 &&
        cs.scene_snapshot.scene_extent.width != 0) {
        rw = cs.scene_snapshot.render_extent.width;
        rh = cs.scene_snapshot.render_extent.height;
        dw = cs.scene_snapshot.scene_extent.width;
        jitter[0] = cs.scene_snapshot.cur_jitter[0];
        jitter[1] = cs.scene_snapshot.cur_jitter[1];
    } else {
        if (rw == 0 || rh == 0 || dw == 0) {
            return;
        }
        const uint64_t frame = cs.recorded_jitter_frame != 0
                                   ? cs.recorded_jitter_frame
                                   : (ds != nullptr ? ds->scene_jitter_index : 0);
        const uint32_t phases = FramePipeline::Synthesized::JitterPhases(rw, dw);
        float prev_jitter[2] = {0.0f, 0.0f};
        FramePipeline::Synthesized::JitterPixels(frame, phases, jitter, prev_jitter);
    }
    if (rw == 0 || rh == 0 || dw == 0) {
        return;
    }
    const bool y_flipped = ResolveCommandViewportYFlippedLocked(state, cs, ds);
    *out_active = true;
    *out_jx_ndc = 2.0f * jitter[0] / static_cast<float>(rw);
    *out_jy_ndc = (y_flipped ? -2.0f : 2.0f) * jitter[1] / static_cast<float>(rh);
}

} // namespace

static void ApplyCachedGfxSlotToCmd(CommandState& cs, VkPipeline pipeline,
                                     const TlsGraphicsPipeSlot& slot, uint64_t cur_pipe_epoch,
                                     uint64_t cur_omv_epoch) noexcept {
    cs.bound_graphics = pipeline;
    cs.mask_cache_valid = false;
    cs.graphics_bound_outside_pass = !cs.in_pass;
    cs.bound_pipe_has_dyn_vp_sc = slot.has_dyn_vp && slot.has_dyn_sc;
    if (!cs.bound_pipe_has_dyn_vp_sc) {
        cs.vp_sc_dirty = true;
    }
    if (DrsPerf::BindPassFastR4()) {
        cs.bound_pipe_skip_non_drs = slot.skip_non_drs;
        cs.bound_pipe_has_sampled_images = slot.has_sampled_images;
        cs.bound_pipe_push_ubos_ptr = slot.push_ubos_ptr;
        cs.bound_pipe_epoch = cur_pipe_epoch;
        cs.bound_pipe_has_push_ubos = slot.has_push_ubos;
        cs.bound_pipe_is_ui = slot.is_ui;
        cs.bound_pipe_depth_test_off = slot.depth_test_off;
        cs.bound_pipe_depth_write_off = slot.depth_write_off;
        cs.bound_pipe_blend0_on = slot.blend0_on;
        cs.bound_pipe_fs_hash = slot.fs_hash;
        if (slot.sem_cam_known) {
            if (slot.has_translator_camera && !cs.has_translator_camera) {
                cs.has_translator_camera = true;
                cs.translator_camera_set = slot.translator_camera_set;
                cs.translator_camera_binding = slot.translator_camera_binding;
                cs.translator_camera_offset = slot.translator_camera_offset;
            }
        } else if (!cs.has_translator_camera && slot.rec_ptr != nullptr) {
            NotePipelineSemanticsOnCmd(cs, *slot.rec_ptr);
        }
    } else {
        const GraphicsPipelineRecord& rec = *slot.rec_ptr;
        cs.bound_pipe_skip_non_drs = rec.is_depth_only || rec.is_shadow;
        cs.bound_pipe_has_sampled_images = rec.has_sampled_image_bindings;
        cs.bound_pipe_push_ubos_ptr = &rec.push_address_ubos;
        cs.bound_pipe_epoch = cur_pipe_epoch;
        cs.bound_pipe_has_push_ubos = !rec.push_address_ubos.empty();
        cs.bound_pipe_is_ui = rec.is_ui;
        cs.bound_pipe_depth_test_off = rec.depth_test_off;
        cs.bound_pipe_depth_write_off = rec.depth_write_off;
        cs.bound_pipe_blend0_on = rec.blend0_on;
        cs.bound_pipe_fs_hash = rec.fs_hash;
        NotePipelineSemanticsOnCmd(cs, rec);
    }
    cs.bound_pipe_static_vp0 = slot.has_static_vp0;
    cs.bound_pipe_static_vp0_neg_h = slot.static_vp0_neg_h;
    cs.bound_pipe_obj_mv_epoch = cur_omv_epoch;
    cs.bound_pipe_obj_mv_probed = slot.obj_mv_probed;
    cs.bound_pipe_needs_kinematic = slot.needs_kinematic;
    cs.bound_pipe_probed_in_cb =
        slot.obj_mv_probed || InlineHasObjMvPipe(cs, HandleToU64(pipeline));
    cs.active_hw_graphics = slot.hw_pipe;
    cs.active_hw_has_vs_jitter = slot.has_vs_jitter;
    if (slot.has_obj_mv) {
        cs.obj_mv_wrote_in_cb = true;
    }
    if (slot.has_reactive) {
        cs.reactive_wrote_in_cb = true;
    }
    if (DrsPerf::BindPassFastR5() && cs.in_pass && cs.cached_heap_mode &&
        cs.cached_pass_modes_ready && !cs.native_fs_pending && !cs.vp_sc_dirty &&
        !cs.cached_vp_jitter_mode && !cs.cached_cpu_jitter_on &&
        !cs.viewport_jitter_applied && !TraceEnabled() && !DrsCbvCensus::IsCapturingFast()) {
        const bool maybe_ui_split = !cs.cached_ui_split_off && cs.in_temporal_pass && slot.is_ui &&
                                    !cs.debug_skip && !cs.upscaled_in_cmd;
        const bool skip_pass_heap_uniforms = DrsPerf::HeapFast() && cs.cached_have_heap_camera;
        const bool need_pass_uniforms =
            !skip_pass_heap_uniforms && cs.in_temporal_pass && cs.pass_is_3d_scene &&
            !cs.captured_pass_uniforms && slot.has_push_ubos &&
            cs.attempted_pass_uniforms_pipe != pipeline;
        if (!maybe_ui_split && !need_pass_uniforms) {
            bool can_prebake = true;
            bool need_heap_probe = false;
            if (cs.in_temporal_pass && slot.has_push_ubos && slot.push_ubos_ptr != nullptr &&
                cs.pass_render_w != 0 && cs.pass_render_h != 0 && cs.pass_display_w != 0) {
                const bool need_omv =
                    cs.cached_obj_mv_on && cs.pass_is_3d_scene && !slot.depth_write_off &&
                    !slot.depth_test_off && !slot.is_ui && !slot.skip_non_drs &&
                    ((!cs.bound_pipe_probed_in_cb && !slot.obj_mv_probed) ||
                     (cs.cached_kin_hist_on && slot.needs_kinematic));
                const DrsProjJitter::CameraProbeHint& cam = cs.proj_jitter_camera;
                const bool cam_key_usable = !need_omv && cam.key_fresh && cam.key.valid;
                const bool cam_pipe_matches =
                    !cam_key_usable || HandleToU64(pipeline) == cam.key.pipeline;
                const bool record_ubos =
                    !cs.pass_is_3d_scene || slot.depth_test_off || need_omv ||
                    (cam_key_usable ? cam_pipe_matches : !cam.found_this_frame);
                const bool fast_cam_cap =
                    DrsPerf::ProjJitterFastR4() && !need_omv && cam_key_usable && cam_pipe_matches;
                const uint32_t probe_cap =
                    !need_omv ? DrsProjJitter::kMaxCameraProbeRefs : UINT32_MAX;
                if (record_ubos && (!cam.found_this_frame || need_omv) &&
                    (!(cam_key_usable && !cam_pipe_matches) || need_omv) &&
                    cs.proj_jitter_refs.size() < probe_cap &&
                    (!fast_cam_cap || cs.cam_key_probe_refs < 4u)) {
                    need_heap_probe = true;
                }
            }
            const bool yf = cs.viewport_y_known
                                ? cs.viewport_y_flipped
                                : (slot.has_static_vp0 ? slot.static_vp0_neg_h : false);
            const bool active_3d_jitter =
                cs.in_temporal_pass && cs.pass_is_3d_scene && !slot.is_ui && !slot.depth_test_off &&
                !cs.debug_skip;
            if (active_3d_jitter && cs.cached_vs_jitter_cfg && slot.has_vs_jitter &&
                !cs.jitter_suppressed && cs.cached_jitter_push_active &&
                (!cs.scene_jitter.applied_in_scene ||
                 cs.scene_jitter.applied_y_flipped != yf)) {
                can_prebake = false;
            }
            if (can_prebake) {
                cs.inline_same_pipe_probed = (cs.last_probed_pipe == pipeline);
                cs.inline_last_probed_seq = static_cast<uint32_t>(cs.last_probed_push_seq);
                cs.fast_draw_depth_inc =
                    (!slot.is_ui && cs.current_pass_depth_eligible &&
                     cs.current_pass_depth.image != VK_NULL_HANDLE && !slot.depth_test_off &&
                     !slot.depth_write_off)
                        ? 1
                        : 0;
                cs.fast_draw_color_inc =
                    (!slot.is_ui && cs.in_temporal_pass && cs.pass_is_3d_scene &&
                     !cs.current_pass_is_mrt && cs.current_pass_color0.image != VK_NULL_HANDLE &&
                     !slot.depth_test_off)
                        ? 1
                        : 0;
                cs.fast_draw_transparent =
                    cs.in_temporal_pass && slot.blend0_on && slot.depth_write_off && !slot.is_ui;
                cs.fast_draw_3d_inc = (cs.in_temporal_pass && cs.pass_is_3d_scene) ? 1 : 0;
                cs.fast_jitter_req_inc = 0;
                cs.fast_jitter_inst_inc = 0;
                cs.fast_jitter_push_inc = 0;
                cs.fast_jitter_apply = false;
                cs.fast_jitter_unstamped = false;
                cs.fast_jitter_y_flip = false;
                if (active_3d_jitter && cs.cached_vs_jitter_cfg) {
                    const uint32_t rw =
                        (cs.scene_snapshot.valid && cs.scene_snapshot.render_extent.width != 0)
                            ? cs.scene_snapshot.render_extent.width
                            : cs.pass_render_w;
                    const uint32_t rh =
                        (cs.scene_snapshot.valid && cs.scene_snapshot.render_extent.height != 0)
                            ? cs.scene_snapshot.render_extent.height
                            : cs.pass_render_h;
                    const uint32_t dw =
                        (cs.scene_snapshot.valid && cs.scene_snapshot.scene_extent.width != 0)
                            ? cs.scene_snapshot.scene_extent.width
                            : cs.pass_display_w;
                    if (rw != 0 && rh != 0 && dw != 0) {
                        cs.fast_jitter_y_flip = yf;
                        cs.fast_jitter_req_inc = 1;
                        if (slot.has_vs_jitter) {
                            cs.fast_jitter_inst_inc = 1;
                            if (!cs.jitter_suppressed && cs.cached_jitter_push_active &&
                                (std::fabs(cs.cached_jitter_ndc[0]) > 1e-8f ||
                                 std::fabs(cs.cached_jitter_ndc[1]) > 1e-8f)) {
                                cs.fast_jitter_push_inc = 1;
                            }
                        }
                    }
                }
                cs.draw_fast_mode = need_heap_probe ? kDrawFastHeapProbe : kDrawFastInPass;
                return;
            }
        }
    }
    RecomputeDrawFastState(cs, cur_omv_epoch);
}

static const TlsGraphicsPipeSlot* LookupTlsGfxSlot(VkPipeline pipeline, uint64_t cur_pipe_epoch,
                                                    uint64_t cur_omv_epoch,
                                                    uint64_t ctx_key) noexcept {
    TlsPipeCache* cache = GetTlsPipeCache();
    TlsGraphicsPipeSlot* bucket = cache->gfx[GfxPipeBucket(pipeline, ctx_key)];
    const int ways = DrsPerf::BindPassFastR4() ? static_cast<int>(TlsPipeCache::kGfxWays) : 2;
    for (int w = 0; w < ways; ++w) {
        if (bucket[w].app_pipe == pipeline && bucket[w].ctx_key == ctx_key &&
            bucket[w].pipe_epoch == cur_pipe_epoch &&
            bucket[w].obj_mv_epoch == cur_omv_epoch &&
            bucket[w].rec_ptr != nullptr) {
            return &bucket[w];
        }
    }
    return nullptr;
}

static void StoreTlsGfxSlot(VkPipeline pipeline, uint64_t cur_pipe_epoch, uint64_t cur_omv_epoch,
                            uint64_t ctx_key, VkPipeline chosen_hw,
                            const GraphicsPipelineRecord& rec, bool has_vj, bool has_omv,
                            bool has_reac, bool has_dyn_vp, bool has_dyn_sc,
                            bool sem_known = false, bool has_sem_cam = false,
                            uint32_t sem_set = 0, uint32_t sem_bind = 0,
                            uint32_t sem_off = 0) noexcept {
    DrsProjJitter::PipelineFastObjMvInfo fast_omv{};
    DrsProjJitter::QueryPipelineFastObjMv(rec.device, pipeline, &fast_omv);
    const bool omv_probed = fast_omv.is_probed;
    const bool needs_kin = fast_omv.needs_kinematic_feed;
    const uint64_t post_omv_ep = DrsProjJitter::StateEpoch();
    if (post_omv_ep != cur_omv_epoch) {
        return;
    }
    TlsPipeCache* cache = GetTlsPipeCache();
    TlsGraphicsPipeSlot* bucket = cache->gfx[GfxPipeBucket(pipeline, ctx_key)];
    TlsGraphicsPipeSlot s{};
    s.app_pipe = pipeline;
    s.pipe_epoch = cur_pipe_epoch;
    s.obj_mv_epoch = cur_omv_epoch;
    s.ctx_key = ctx_key;
    s.hw_pipe = chosen_hw;
    s.rec_ptr = &rec;
    s.push_ubos_ptr = &rec.push_address_ubos;
    s.fs_hash = rec.fs_hash;
    s.skip_non_drs = rec.is_depth_only || rec.is_shadow;
    s.has_sampled_images = rec.has_sampled_image_bindings;
    s.has_push_ubos = !rec.push_address_ubos.empty();
    s.is_ui = rec.is_ui;
    s.depth_test_off = rec.depth_test_off;
    s.depth_write_off = rec.depth_write_off;
    s.blend0_on = rec.blend0_on;
    s.sem_cam_known = sem_known;
    s.has_translator_camera = has_sem_cam;
    s.translator_camera_set = sem_set;
    s.translator_camera_binding = sem_bind;
    s.translator_camera_offset = sem_off;
    s.has_vs_jitter = has_vj;
    s.has_obj_mv = has_omv;
    s.has_reactive = has_reac;
    s.has_dyn_vp = has_dyn_vp;
    s.has_dyn_sc = has_dyn_sc;
    s.has_static_vp0 = !rec.static_viewports.empty();
    s.static_vp0_neg_h = s.has_static_vp0 && rec.static_viewports[0].height < 0.0f;
    s.obj_mv_probed = omv_probed;
    s.needs_kinematic = needs_kin;
    if (DrsPerf::BindPassFastR4()) {
        for (size_t w = 0; w < TlsPipeCache::kGfxWays; ++w) {
            if (bucket[w].pipe_epoch != cur_pipe_epoch ||
                bucket[w].obj_mv_epoch != cur_omv_epoch ||
                (bucket[w].app_pipe == pipeline && bucket[w].ctx_key == ctx_key)) {
                bucket[w] = s;
                return;
            }
        }
        for (size_t w = TlsPipeCache::kGfxWays - 1; w > 0; --w) {
            bucket[w] = bucket[w - 1];
        }
        bucket[0] = s;
    } else {
        const int dst_w = (bucket[0].pipe_epoch != cur_pipe_epoch ||
                           bucket[0].obj_mv_epoch != cur_omv_epoch)
                              ? 0
                              : 1;
        if (dst_w == 1 && bucket[1].pipe_epoch == cur_pipe_epoch &&
            bucket[1].obj_mv_epoch == cur_omv_epoch) {
            bucket[0] = bucket[1];
        }
        bucket[dst_w] = s;
    }
}

static void AfterBeginRenderPassImpl(VkCommandBuffer cmd, CommandState* known_cs,
                                     const DeviceData* known_dev) {
    if (!Active()) {
        return;
    }
    GlobalState& fast_state = State();
    CommandState* fast_cs =
        (DrsPerf::BindPassFastR5() && known_cs != nullptr)
            ? known_cs
            : RecordingCommandStateFast(fast_state, cmd);
    if (fast_cs == nullptr) {
        return;
    }
    if (!TraceEnabled() && !Verdict::AnyVetoedFast() && !DrsProfile::ForceOff() &&
        !(fast_cs->in_drs_pass && fast_cs->has_samplable_drs_images && !fast_cs->cached_heap_mode)) {
        const bool heap_mode = fast_cs->cached_heap_mode;
        const bool vs_cfg = fast_cs->cached_pass_modes_ready
                                ? fast_cs->cached_vs_jitter_cfg
                                : FramePipeline::Synthesized::ConfiguredProjectionVsJitter();
        bool can_fast_jitter = false;
        bool fast_sync_jitter = false;
        bool fast_jitter_active = false;
        float fast_jx = 0.0f, fast_jy = 0.0f;
        if (!heap_mode || !vs_cfg) {
            can_fast_jitter = true;
        } else {
            fast_sync_jitter = true;
            if (!FramePipeline::Synthesized::ProjectionVsJitterInjection() ||
                !fast_cs->in_temporal_pass || !fast_cs->pass_is_3d_scene ||
                fast_cs->jitter_suppressed) {
                can_fast_jitter = true;
            } else if (SceneSnapshotEnabled() && fast_cs->scene_snapshot.valid &&
                       fast_cs->scene_snapshot.render_extent.width != 0 &&
                       fast_cs->scene_snapshot.render_extent.height != 0 &&
                       fast_cs->scene_snapshot.scene_extent.width != 0 &&
                       (fast_cs->viewport_y_known || fast_cs->bound_pipe_static_vp0)) {
                can_fast_jitter = true;
                fast_jitter_active = true;
                const uint32_t rw = fast_cs->scene_snapshot.render_extent.width;
                const uint32_t rh = fast_cs->scene_snapshot.render_extent.height;
                const bool yf = fast_cs->viewport_y_known ? fast_cs->viewport_y_flipped
                                                          : fast_cs->bound_pipe_static_vp0_neg_h;
                fast_jx = 2.0f * fast_cs->scene_snapshot.cur_jitter[0] / static_cast<float>(rw);
                fast_jy = (yf ? -2.0f : 2.0f) * fast_cs->scene_snapshot.cur_jitter[1] /
                          static_cast<float>(rh);
            }
        }
        if (can_fast_jitter) {
            const bool need_rebind_check =
                (fast_cs->graphics_bound_outside_pass || heap_mode || fast_cs->pass_is_native_aa) &&
                fast_cs->bound_graphics != VK_NULL_HANDLE;
            if (!need_rebind_check) {
                if (fast_sync_jitter) {
                    const bool j_changed =
                        !DrsPerf::BindPassFastR5() ||
                        (fast_cs->cached_jitter_push_active != fast_jitter_active) ||
                        (fast_cs->cached_jitter_ndc[0] != (fast_jitter_active ? fast_jx : 0.0f)) ||
                        (fast_cs->cached_jitter_ndc[1] != (fast_jitter_active ? fast_jy : 0.0f));
                    fast_cs->cached_jitter_push_active = fast_jitter_active;
                    fast_cs->cached_jitter_ndc[0] = fast_jitter_active ? fast_jx : 0.0f;
                    fast_cs->cached_jitter_ndc[1] = fast_jitter_active ? fast_jy : 0.0f;
                    DrsHeap::SetLayerJitterPush(cmd, fast_jitter_active, fast_jx, fast_jy, true);
                    if (j_changed) {
                        RecomputeDrawFastState(*fast_cs);
                    }
                } else if (!DrsPerf::BindPassFastR5()) {
                    RecomputeDrawFastState(*fast_cs);
                }
                return;
            }
            const uint64_t cur_pipe_ep = fast_state.pipe_epoch.load(std::memory_order_acquire);
            const uint64_t cur_omv_ep = DrsProjJitter::StateEpoch();
            const uint64_t ctx_key = BuildBindContextKey(*fast_cs, /*from_begin_pass=*/true);
            if (const TlsGraphicsPipeSlot* slot =
                    LookupTlsGfxSlot(fast_cs->bound_graphics, cur_pipe_ep, cur_omv_ep, ctx_key)) {
                const bool had_outside = fast_cs->graphics_bound_outside_pass;
                fast_cs->graphics_bound_outside_pass = false;
                const VkPipeline prev_hw = fast_cs->active_hw_graphics;
                if (fast_sync_jitter) {
                    fast_cs->cached_jitter_push_active = fast_jitter_active;
                    fast_cs->cached_jitter_ndc[0] = fast_jitter_active ? fast_jx : 0.0f;
                    fast_cs->cached_jitter_ndc[1] = fast_jitter_active ? fast_jy : 0.0f;
                    DrsHeap::SetLayerJitterPush(cmd, fast_jitter_active, fast_jx, fast_jy, true);
                }
                ApplyCachedGfxSlotToCmd(*fast_cs, fast_cs->bound_graphics, *slot, cur_pipe_ep,
                                        cur_omv_ep);
                const VkPipeline to_bind_fast =
                    (slot->hw_pipe != prev_hw) ? slot->hw_pipe : VK_NULL_HANDLE;
                if (!DrsPerf::BindPassFastR5()) {
                    RecomputeDrawFastState(*fast_cs);
                }
                const DeviceData& d = known_dev != nullptr ? *known_dev : Device(cmd);
                if (to_bind_fast != VK_NULL_HANDLE && d.cmd_bind_pipeline != nullptr) {
                    d.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, to_bind_fast);
                }
                if (had_outside || to_bind_fast != VK_NULL_HANDLE) {
                    ApplyActiveViewportScissor(cmd);
                }
                return;
            }
        }
    }

    VkPipeline to_bind = VK_NULL_HANDLE;
    VkPipeline create_app_pipe = VK_NULL_HANDLE;
    bool need_create_heap = false;
    bool need_create_native_aa = false;
    HeapVariantRequest create_req{};
    bool had_outside_bind = false;
    bool sync_layer_jitter = false;
    bool layer_jitter_active = false;
    float layer_jx_ndc = 0.0f;
    float layer_jy_ndc = 0.0f;
    {
        GlobalState& state = State();
        std::shared_lock guard{state.mutex};
        CommandState* cs = RecordingCommandStateFast(state, cmd);
        if (cs == nullptr) {
            return;
        }
        const VkDevice dev = cs->device != VK_NULL_HANDLE ? cs->device : Device(cmd).device;
        ComputeLayerJitterPushLocked(state, dev, *cs, &sync_layer_jitter, &layer_jitter_active,
                                     &layer_jx_ndc, &layer_jy_ndc);
        const bool heap_mode = DrsHeap::HeapMode(dev);
        if ((cs->graphics_bound_outside_pass || heap_mode || cs->pass_is_native_aa) &&
            cs->bound_graphics != VK_NULL_HANDLE) {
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
                cs->bound_pipe_has_dyn_vp_sc = has_dyn_vp && has_dyn_sc;
                if (!cs->bound_pipe_has_dyn_vp_sc) {
                    cs->vp_sc_dirty = true;
                }
                cs->bound_pipe_skip_non_drs =
                    pit->second.is_depth_only || pit->second.is_shadow;
                cs->bound_pipe_has_sampled_images = pit->second.has_sampled_image_bindings;
                cs->bound_pipe_has_push_ubos = !pit->second.push_address_ubos.empty();
                cs->bound_pipe_push_ubos_ptr = &pit->second.push_address_ubos;
                cs->bound_pipe_epoch = state.pipe_epoch.load(std::memory_order_acquire);
                cs->bound_pipe_is_ui = pit->second.is_ui;
                cs->bound_pipe_depth_test_off = pit->second.depth_test_off;
                cs->bound_pipe_depth_write_off = pit->second.depth_write_off;
                cs->bound_pipe_blend0_on = pit->second.blend0_on;
                cs->bound_pipe_fs_hash = pit->second.fs_hash;
                NotePipelineSemanticsOnCmd(*cs, pit->second);
                if (heap_mode && pit->second.is_descriptor_heap) {
                    to_bind = ChooseHeapGraphicsPipelineLocked(
                        state, *cs, pit->second, &need_create_heap, &create_req, true);
                    if (need_create_heap) {
                        create_app_pipe = cs->bound_graphics;
                    } else {
                        const uint64_t omv_ep = DrsProjJitter::StateEpoch();
                        const uint64_t bctx = BuildBindContextKey(*cs, /*from_begin_pass=*/true);
                        StoreTlsGfxSlot(cs->bound_graphics, cs->bound_pipe_epoch, omv_ep, bctx,
                                        to_bind, pit->second,
                                        pit->second.HasVsJitterVariant(to_bind),
                                        pit->second.HasObjMvVariant(to_bind),
                                        pit->second.HasReactiveVariant(to_bind), has_dyn_vp,
                                        has_dyn_sc);
                        if (to_bind == cs->active_hw_graphics) {
                            to_bind = VK_NULL_HANDLE;
                        } else {
                            cs->active_hw_graphics = to_bind;
                        }
                        cs->active_hw_has_vs_jitter =
                            pit->second.HasVsJitterVariant(cs->active_hw_graphics);
                        if (pit->second.HasObjMvVariant(cs->active_hw_graphics)) {
                            cs->obj_mv_wrote_in_cb = true;
                        }
                        if (pit->second.HasReactiveVariant(cs->active_hw_graphics)) {
                            cs->reactive_wrote_in_cb = true;
                        }
                    }
                } else {
                    if (cs->in_drs_pass) {
                        to_bind = pit->second.last_scaled_variant != VK_NULL_HANDLE
                                      ? pit->second.last_scaled_variant
                                      : (pit->second.drs_viewport_only != VK_NULL_HANDLE
                                             ? pit->second.drs_viewport_only
                                             : pit->second.original);
                    } else if (cs->pass_is_native_aa && cs->pass_is_3d_scene &&
                               !pit->second.is_ui && !pit->second.is_shadow &&
                               !pit->second.skip_vs_jitter && !pit->second.depth_test_off &&
                               !(pit->second.fs_hash != 0 &&
                                 DrsProfile::IsNativeFs(pit->second.fs_hash)) &&
                               FramePipeline::Synthesized::ConfiguredProjectionVsJitter() &&
                               DrsHeap::SupportsLayerJitterPush(dev)) {
                        bool naa_attempted = false;
                        const VkPipeline naa_var =
                            pit->second.native_aa_jitter.Load(&naa_attempted);
                        if (naa_attempted) {
                            to_bind = naa_var != VK_NULL_HANDLE ? naa_var : pit->second.original;
                        } else {
                            need_create_native_aa = true;
                            create_app_pipe = cs->bound_graphics;
                        }
                    } else {
                        to_bind = pit->second.original;
                    }
                    if (!need_create_native_aa) {
                        if (to_bind == cs->active_hw_graphics) {
                            to_bind = VK_NULL_HANDLE;
                        } else {
                            cs->active_hw_graphics = to_bind;
                        }
                        cs->active_hw_has_vs_jitter =
                            pit->second.HasVsJitterVariant(cs->active_hw_graphics);
                    }
                }
            } else {
                if (TraceEnabled()) {
                    SyncBoundPipelineDiag(*cs, nullptr);
                }
                cs->active_hw_has_vs_jitter = false;
                cs->bound_pipe_is_ui = false;
                cs->bound_pipe_depth_test_off = false;
                cs->bound_pipe_depth_write_off = false;
                cs->bound_pipe_blend0_on = false;
                cs->bound_pipe_has_push_ubos = false;
                cs->bound_pipe_push_ubos_ptr = nullptr;
                cs->bound_pipe_push_ubos.clear();
                cs->bound_pipe_fs_hash = 0;
                cs->vp_sc_dirty = true;
            }
        }
    }
    if (sync_layer_jitter) {
        if (CommandState* jcs_ = RecordingCommandStateFast(State(), cmd)) { jcs_->cached_jitter_push_active = layer_jitter_active; jcs_->cached_jitter_ndc[0] = layer_jitter_active ? layer_jx_ndc : 0.0f; jcs_->cached_jitter_ndc[1] = layer_jitter_active ? layer_jy_ndc : 0.0f; RecomputeDrawFastState(*jcs_); }
        DrsHeap::SetLayerJitterPush(cmd, layer_jitter_active, layer_jx_ndc, layer_jy_ndc,
                                    !DrsProfile::ForceOff());
    }
    if ((need_create_heap || need_create_native_aa) && create_app_pipe != VK_NULL_HANDLE) {
        const VkPipeline variant =
            need_create_heap ? CreateRequestedHeapVariant(create_app_pipe, create_req)
                             : GetOrCreateNativeAaGraphicsVariant(create_app_pipe);
        GlobalState& state = State();
        std::shared_lock guard{state.mutex};
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
        if (cs != nullptr && cs->bound_graphics == create_app_pipe) {
            const auto pit = state.graphics_pipelines.find(create_app_pipe);
            if (pit != state.graphics_pipelines.end()) {
                VkPipeline desired = variant;
                if (desired == VK_NULL_HANDLE) {
                    const bool same_initial_extent =
                        create_req.target_render_w == pit->second.render_w &&
                        create_req.target_render_h == pit->second.render_h;
                    desired = (need_create_heap && create_req.scaled_viewport &&
                               same_initial_extent &&
                               pit->second.drs_viewport_only != VK_NULL_HANDLE)
                                  ? pit->second.drs_viewport_only
                                  : pit->second.original;
                }
                if (pit->second.HasObjMvVariant(desired)) {
                    cs->obj_mv_wrote_in_cb = true;
                }
                if (pit->second.HasReactiveVariant(desired)) {
                    cs->reactive_wrote_in_cb = true;
                }
                cs->active_hw_has_vs_jitter = pit->second.HasVsJitterVariant(desired);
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
    if (CommandState* cs_fin = RecordingCommandStateFast(State(), cmd)) {
        RecomputeDrawFastState(*cs_fin);
    }
}

void AfterBeginRenderPass(VkCommandBuffer cmd) {
    AfterBeginRenderPassImpl(cmd, nullptr, nullptr);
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
        if (CommandState* jcs_ = RecordingCommandStateFast(State(), cmd)) { jcs_->cached_jitter_push_active = layer_jitter_active; jcs_->cached_jitter_ndc[0] = layer_jitter_active ? layer_jx_ndc : 0.0f; jcs_->cached_jitter_ndc[1] = layer_jitter_active ? layer_jy_ndc : 0.0f; RecomputeDrawFastState(*jcs_); }
        DrsHeap::SetLayerJitterPush(cmd, layer_jitter_active, layer_jx_ndc, layer_jy_ndc,
                                    !DrsProfile::ForceOff());
    }
}

void EndRenderPass(VkCommandBuffer cmd) {
    if (!Active()) {
        return;
    }
    struct EndPassCpuScope {
        uint64_t t0 = CpuTelemetry::MonoNs();
        uint64_t up0 = CpuTelemetry::NestedUpscaleNs();
        ~EndPassCpuScope() {
            const uint64_t dt = CpuTelemetry::MonoNs() - t0;
            const uint64_t nested = CpuTelemetry::NestedUpscaleNs() - up0;
            if (dt > nested) CpuTelemetry::AddPassNs(dt - nested);
        }
    } end_pass_cpu_scope{};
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
    bool pass_had_jitter_info = false;
    SceneJitterTelemetry pass_jitter{};
    size_t proj_refs_begin = 0;
    size_t proj_refs_end = 0;
    bool need_clear_no_draw_sync = false;
    CommandState* cs = RecordingCommandStateFast(State(), cmd);
    if (cs != nullptr) {
        rp_handle = cs->current_render_pass;
        fb_handle = cs->current_framebuffer;
        if (cs->in_pass) {
            pass_dev = cs->device;
            pass_rec_frame = cs->recorded_frame;
            pass_color0_img = cs->current_pass_color0.image;
            pass_color0_clear = cs->current_pass_color_load_clear;
            pass_has_draws = cs->current_pass_has_draws;
            need_clear_no_draw_sync =
                pass_color0_img != VK_NULL_HANDLE &&
                ((!pass_has_draws && pass_color0_clear) ||
                 (pass_has_draws && cs->ds_has_cleared_no_draw_cached));
            if (cs->current_pass_depth_eligible) {
                pass_depth = cs->current_pass_depth;
                pass_depth_writes = cs->current_pass_depth_writes;
            }
            if (cs->in_temporal_pass) {
                pass_scene_color_writes = cs->current_pass_scene_color_writes;
                pass_saw_transparent = cs->saw_transparent_drs_draws;
                proj_refs_begin = cs->synced_proj_jitter_refs;
                proj_refs_end = cs->proj_jitter_refs.size();
                cs->synced_proj_jitter_refs = proj_refs_end;
                pass_jitter = cs->scene_jitter;
                pass_had_jitter_info = pass_jitter.applied_in_scene;
            }
        }
        EndPassCommonLocked(cmd, *cs);
        cs->current_render_pass = VK_NULL_HANDLE;
        cs->current_framebuffer = VK_NULL_HANDLE;
    }
    if ((pass_depth_writes > 0 || pass_scene_color_writes > 0 || pass_saw_transparent ||
         proj_refs_end > proj_refs_begin || need_clear_no_draw_sync || pass_had_jitter_info) &&
        pass_dev != VK_NULL_HANDLE) {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        DeviceFrameState& ds = FrameStateForLocked(state, pass_dev);
        if (pass_rec_frame == 0 || pass_rec_frame == ds.current_frame) {
            if (pass_had_jitter_info && pass_jitter.applied_in_scene) {
                ds.scene_jitter.applied_in_scene = true;
                ds.scene_jitter.applied_jitter_px[0] = pass_jitter.applied_jitter_px[0];
                ds.scene_jitter.applied_jitter_px[1] = pass_jitter.applied_jitter_px[1];
                ds.scene_jitter.applied_ndc[0] = pass_jitter.applied_ndc[0];
                ds.scene_jitter.applied_ndc[1] = pass_jitter.applied_ndc[1];
                ds.scene_jitter.applied_y_flipped = pass_jitter.applied_y_flipped;
            }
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
                if (DrsPerf::StateSyncFixR5() && pass_color0_img != VK_NULL_HANDLE) {
                    ds.offscreen_ui_images.erase(pass_color0_img);
                }
            }
            ds.recorded_scene_color_writes += pass_scene_color_writes;
            if (pass_saw_transparent) {
                ds.saw_transparent_drs_draws = true;
            }
            for (size_t ri = proj_refs_begin; ri < proj_refs_end && cs != nullptr &&
                                              ri < cs->proj_jitter_refs.size();
                 ++ri) {
                if (ds.recorded_proj_jitter_refs.size() >= 64) {
                    break;
                }
                ds.recorded_proj_jitter_refs.push_back(cs->proj_jitter_refs[ri]);
            }
            if (cs != nullptr) {
                cs->ds_has_cleared_no_draw_cached = !ds.cleared_no_draw_images.empty();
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
                    state.SetImageLayout(imgs[i].image, rp_it->second.final_layouts[i]);
                }
            }
        }
    }
    if (pass_depth_writes >= kMinDepthSnapshotDraws &&
        (!DrsPerf::DepthSnapFastR5() ||
         g_any_force_eager_depth_snap.load(std::memory_order_relaxed))) {
        MaybeSnapshotPassDepthEnd(cmd, pass_dev, pass_rec_frame, pass_depth, pass_depth_writes);
    }
    if (pass_dev != VK_NULL_HANDLE) {
        if (DrsPerf::BindPassFastR4() && cs != nullptr) {
            if (cs->cached_heap_mode) {
                const uint64_t tseq = DrsHeap::TableRebuildSeq();
                if (cs->synced_heap_rebuild_seq != tseq) {
                    const DeviceData& d = Device(cmd);
                    DrsHeap::SyncTablesToCmd(cmd, pass_dev, d.cmd_update_buffer,
                                             d.cmd_pipeline_barrier);
                    cs->synced_heap_rebuild_seq = tseq;
                }
            }
        } else if (DrsHeap::HeapMode(pass_dev)) {
            const DeviceData& d = Device(cmd);
            DrsHeap::SyncTablesToCmd(cmd, pass_dev, d.cmd_update_buffer, d.cmd_pipeline_barrier);
        }
    }
}

static void BeginRenderingImpl(VkCommandBuffer cmd, CommandState* known_cs,
                               const DeviceData* known_dev, VkRenderingInfo* info) {
    if (!Active() || info == nullptr) {
        return;
    }
    GlobalState& state = State();
    CommandState* cs = (DrsPerf::BindPassFastR5() && known_cs != nullptr)
                           ? known_cs
                           : RecordingCommandStateFast(state, cmd, true);
    if (cs == nullptr) {
        return;
    }
    PassEntryInputs& inputs = cs->scratch_pass_inputs;
    inputs.ClearKeepCapacity();
    inputs.update_image_layouts = true;
    if (DrsProfile::HasNativeFs() && info->flags == 0 && info->pNext == nullptr &&
        info->layerCount == 1 && info->viewMask == 0 && info->colorAttachmentCount == 1 &&
        info->pDepthAttachment == nullptr && info->pStencilAttachment == nullptr) {
        const auto& color = info->pColorAttachments[0];
        bool plain_attachment = color.pNext == nullptr;
#ifdef VK_KHR_maintenance10
        const auto* extra = static_cast<const VkBaseInStructure*>(color.pNext);
        if (extra != nullptr && extra->sType == VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR &&
            extra->pNext == nullptr) {
            plain_attachment =
                static_cast<const VkRenderingAttachmentFlagsInfoKHR*>(color.pNext)->flags == 0;
        }
#endif
        inputs.allow_native_fs = plain_attachment &&
                                 color.resolveMode == VK_RESOLVE_MODE_NONE &&
                                 color.storeOp == VK_ATTACHMENT_STORE_OP_STORE;
    }
    for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
        const VkRenderingAttachmentInfo& att = info->pColorAttachments[i];
        if (att.imageView == VK_NULL_HANDLE) {
            continue;
        }
        bool is_swap = false;
        Frames::FrameImage img =
            Frames::LookupViewAndSwapchain(att.imageView, 0, att.imageLayout, &is_swap);
        if (is_swap) {
            inputs.swapchain_hit = true;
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
        inputs.depth_target =
            Frames::LookupViewAndSwapchain(depth_att->imageView, 0, depth_att->imageLayout, nullptr);
        inputs.has_depth = true;
        inputs.pre_has_depth = true;
        inputs.depth_load_clear = (depth_att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
        inputs.depth_destructive_load =
            (depth_att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ||
             depth_att->loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE ||
             (depth_att->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD &&
              depth_att->storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE));
    }

    cs->in_dynamic_rendering = true;
    cs->has_saved_rendering_info = true;
    cs->saved_rendering_flags = info->flags;
    cs->saved_render_area = info->renderArea;
    cs->saved_layer_count = info->layerCount;
    cs->saved_view_mask = info->viewMask;
    if (DrsPerf::BindPassFastR5() &&
        info->colorAttachmentCount <= CommandState::kInlineSavedColorCap) {
        cs->saved_color_attachments.clear();
        cs->saved_color_attachments_count = info->colorAttachmentCount;
        for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
            cs->saved_color_attachments_inline[i] = info->pColorAttachments[i];
            cs->saved_color_attachments_inline[i].pNext = nullptr;
        }
    } else {
        cs->saved_color_attachments_count = 0;
        cs->saved_color_attachments.assign(info->pColorAttachments,
                                           info->pColorAttachments + info->colorAttachmentCount);
        for (VkRenderingAttachmentInfo& att : cs->saved_color_attachments) {
            att.pNext = nullptr;
        }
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

    const VkRect2D app_area = info->renderArea;
    EvaluateAndEnterPass(cmd, &info->renderArea, inputs, cs, known_dev);
    CommandState* post_cs =
        (DrsPerf::BindPassFastR5() && cs != nullptr) ? cs : RecordingCommandStateFast(State(), cmd);
    if (post_cs != nullptr) {
        post_cs->app_render_area = app_area;
        post_cs->entered_render_area = info->renderArea;
    }
}

void BeginRendering(VkCommandBuffer cmd, VkRenderingInfo* info) {
    BeginRenderingImpl(cmd, nullptr, nullptr, info);
}

void BeginRenderingKnownCmd(VkCommandBuffer cmd, InlineDrawState* known_cs,
                            const DeviceData* known_dev, VkRenderingInfo* info) {
    BeginRenderingImpl(cmd, static_cast<CommandState*>(known_cs), known_dev, info);
}

void AfterBeginRendering(VkCommandBuffer cmd) { AfterBeginRenderPass(cmd); }

void AfterBeginRenderingKnownCmd(VkCommandBuffer cmd, InlineDrawState* known_cs,
                                 const DeviceData* known_dev) {
    AfterBeginRenderPassImpl(cmd, static_cast<CommandState*>(known_cs), known_dev);
}

namespace {

void ResolveNativeFsPass(VkCommandBuffer cmd, bool first_draw) {
    GlobalState& state = State();
    {
        std::unique_lock<std::mutex> cmd_guard;
        const CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
        if (cs == nullptr || !cs->native_fs_pending) {
            return;
        }
    }
    {
        std::scoped_lock guard{state.mutex};
        std::unique_lock<std::mutex> cmd_guard;
        CommandState& cs = *LockCommandState(state, cmd, &cmd_guard, false);
        cs.native_fs_pending = false;
        DeviceFrameState& ds = FrameStateForLocked(state, cs.device);
        const bool current_frame = cs.recorded_frame == ds.current_frame;
        const auto pipe = state.graphics_pipelines.find(cs.bound_graphics);
        const VkImage target = cs.current_pass_color0.image;
        const bool use_native =
            first_draw && pipe != state.graphics_pipelines.end() &&
            pipe->second.is_descriptor_heap && !cs.bound_pipe_is_ui && !cs.bound_pipe_blend0_on &&
            cs.bound_pipe_depth_test_off && DrsProfile::IsNativeFs(cs.bound_pipe_fs_hash) &&
            (!current_frame || ds.drs_scaled_images.count(target) == 0);
        if (!use_native) {
            cs.drs_scaled_images.insert(target);
            if (current_frame) {
                ds.drs_scaled_images.insert(target);
                SyncHeapTableLocked(state, cs.device, ds);
            }
            return;
        }
        cs.in_drs_pass = false;
        cs.in_temporal_pass = false;
        cs.pass_is_native_aa = false;
        if (DrsPerf::StateSyncFixR5()) {
            cs.pass_is_3d_scene = false;
            cs.cached_pass_scales_ready = false;
            cs.cached_pass_jitter_ready = false;
            ++cs.pass_pipe_cache_gen;
            cs.current_pipe_fast = nullptr;
            cs.graphics_bound_outside_pass = true;
        }
        cs.pass_render_w = cs.pass_display_w;
        cs.pass_render_h = cs.pass_display_h;
        cs.current_pass_motion_candidates.clear();
        cs.vp_sc_dirty = true;
        if (DrsPerf::StateSyncFixR5()) {
            RefreshCommandPassFastState(&ds, cs);
        }
        if (current_frame && ds.drs_passes_in_frame > 0) {
            --ds.drs_passes_in_frame;
            cs.drs_passes = ds.drs_passes_in_frame;
            FramePipeline::Synthesized::SetDrsPassesInFrame(ds.drs_passes_in_frame, cs.device);
        } else if (cs.drs_passes > 0) {
            --cs.drs_passes;
        }
        // PRE readers still see the scaled depth/G-buffer entries; this output needs none.
        if (current_frame) {
            DrsHeap::NoteNonDrsImageWrites(cs.device, {target});
        }
        static std::unordered_set<uint64_t> logged;
        if (logged.insert(cs.bound_pipe_fs_hash).second) {
            Log("bine-shader-mods: drs_viewport: drs_native_fs active fs=%016llx extent=%ux%u\n",
                static_cast<unsigned long long>(cs.bound_pipe_fs_hash), cs.pass_render_w,
                cs.pass_render_h);
        }
    }
    AfterBeginRenderPass(cmd);
}

} // namespace

static void EndRenderingImpl(VkCommandBuffer cmd, CommandState* known_cs,
                             const DeviceData* known_dev) {
    if (!Active()) {
        return;
    }
    struct EndRendCpuScope {
        uint64_t t0 = CpuTelemetry::MonoNs();
        uint64_t up0 = CpuTelemetry::NestedUpscaleNs();
        ~EndRendCpuScope() {
            const uint64_t dt = CpuTelemetry::MonoNs() - t0;
            const uint64_t nested = CpuTelemetry::NestedUpscaleNs() - up0;
            if (dt > nested) CpuTelemetry::AddPassNs(dt - nested);
        }
    } end_rend_cpu_scope{};
    if (DrsProfile::HasNativeFs()) {
        ResolveNativeFsPass(cmd, false);
    }
    const bool fast_r5 = DrsPerf::BindPassFastR5();
    VkDevice pass_dev = VK_NULL_HANDLE;
    uint64_t pass_rec_frame = 0;
    Frames::FrameImage pass_depth{};
    uint32_t pass_depth_writes = 0;
    uint32_t pass_scene_color_writes = 0;
    bool pass_saw_transparent = false;
    VkImage pass_color0_img = VK_NULL_HANDLE;
    bool pass_color0_clear = false;
    bool pass_has_draws = false;
    bool pass_had_jitter_info = false;
    SceneJitterTelemetry pass_jitter{};
    size_t proj_refs_begin = 0;
    size_t proj_refs_end = 0;
    bool need_clear_no_draw_sync = false;
    CommandState* cs = (fast_r5 && known_cs != nullptr)
                           ? known_cs
                           : RecordingCommandStateFast(State(), cmd);
    if (cs != nullptr) {
        if (cs->in_pass) {
            pass_dev = cs->device;
            pass_rec_frame = cs->recorded_frame;
            pass_color0_img = cs->current_pass_color0.image;
            pass_color0_clear = cs->current_pass_color_load_clear;
            pass_has_draws = cs->current_pass_has_draws;
            need_clear_no_draw_sync =
                pass_color0_img != VK_NULL_HANDLE &&
                ((!pass_has_draws && pass_color0_clear) ||
                 (pass_has_draws && cs->ds_has_cleared_no_draw_cached));
            if (cs->current_pass_depth_eligible) {
                pass_depth = cs->current_pass_depth;
                pass_depth_writes = cs->current_pass_depth_writes;
            }
            if (cs->in_temporal_pass) {
                pass_scene_color_writes = cs->current_pass_scene_color_writes;
                pass_saw_transparent = cs->saw_transparent_drs_draws;
                proj_refs_begin = cs->synced_proj_jitter_refs;
                proj_refs_end = cs->proj_jitter_refs.size();
                if (!fast_r5) {
                    cs->synced_proj_jitter_refs = proj_refs_end;
                }
                pass_jitter = cs->scene_jitter;
                pass_had_jitter_info = pass_jitter.applied_in_scene;
            }
        }
        EndPassCommonLocked(cmd, *cs);
    }
    const bool any_stats =
        (pass_depth_writes > 0 || pass_scene_color_writes > 0 || pass_saw_transparent ||
         proj_refs_end > proj_refs_begin || need_clear_no_draw_sync || pass_had_jitter_info);
    if (any_stats && pass_dev != VK_NULL_HANDLE) {
        if (fast_r5 && cs != nullptr) {
            bool overflow_clear_ops = false;
            if (need_clear_no_draw_sync && pass_color0_img != VK_NULL_HANDLE) {
                const bool is_cnd = (!pass_has_draws && pass_color0_clear);
                if (is_cnd) {
                    cs->ds_has_cleared_no_draw_cached = true;
                }
                bool updated = false;
                for (uint8_t i = 0; i < cs->unflushed_clear_ops_count; ++i) {
                    if (cs->unflushed_clear_ops[i].image == pass_color0_img) {
                        cs->unflushed_clear_ops[i].is_clear_no_draw = is_cnd;
                        updated = true;
                        break;
                    }
                }
                if (!updated) {
                    if (cs->unflushed_clear_ops_count < cs->unflushed_clear_ops.size()) {
                        cs->unflushed_clear_ops[cs->unflushed_clear_ops_count++] =
                            CommandState::UnflushedClearOp{pass_color0_img, is_cnd};
                    } else {
                        overflow_clear_ops = true;
                    }
                }
            }
            if (pass_had_jitter_info && pass_jitter.applied_in_scene) {
                cs->unflushed_had_jitter_info = true;
                cs->unflushed_pass_jitter = pass_jitter;
            }
            if (pass_depth_writes > 0 && pass_depth.image != VK_NULL_HANDLE) {
                MergeDepthCandidate(cs->unflushed_depth_cands, pass_depth, pass_depth_writes, 0);
                if (DrsPerf::StateSyncFixR5() && pass_color0_img != VK_NULL_HANDLE) {
                    cs->unflushed_depth_write_color0 = pass_color0_img;
                }
            }
            cs->unflushed_scene_color_writes += pass_scene_color_writes;
            if (pass_saw_transparent) {
                cs->unflushed_saw_transparent = true;
            }
            cs->has_unflushed_pass_stats = true;
            if (__builtin_expect(overflow_clear_ops, 0)) {
                GlobalState& state = State();
                std::scoped_lock guard{state.mutex};
                DeviceFrameState& ds = FrameStateForLocked(state, pass_dev);
                FlushUnmergedPassStatsLocked(*cs, ds);
                if (pass_color0_img != VK_NULL_HANDLE) {
                    if (!pass_has_draws && pass_color0_clear) {
                        ds.cleared_no_draw_images.insert(pass_color0_img);
                    } else if (pass_has_draws) {
                        ds.cleared_no_draw_images.erase(pass_color0_img);
                    }
                    cs->ds_has_cleared_no_draw_cached = !ds.cleared_no_draw_images.empty();
                }
            }
        } else {
            GlobalState& state = State();
            std::scoped_lock guard{state.mutex};
            DeviceFrameState& ds = FrameStateForLocked(state, pass_dev);
            if (pass_rec_frame == 0 || pass_rec_frame == ds.current_frame) {
                if (pass_had_jitter_info && pass_jitter.applied_in_scene) {
                    ds.scene_jitter.applied_in_scene = true;
                    ds.scene_jitter.applied_jitter_px[0] = pass_jitter.applied_jitter_px[0];
                    ds.scene_jitter.applied_jitter_px[1] = pass_jitter.applied_jitter_px[1];
                    ds.scene_jitter.applied_ndc[0] = pass_jitter.applied_ndc[0];
                    ds.scene_jitter.applied_ndc[1] = pass_jitter.applied_ndc[1];
                    ds.scene_jitter.applied_y_flipped = pass_jitter.applied_y_flipped;
                }
                if (pass_color0_img != VK_NULL_HANDLE) {
                    if (!pass_has_draws && pass_color0_clear) {
                        ds.cleared_no_draw_images.insert(pass_color0_img);
                    } else if (pass_has_draws) {
                        ds.cleared_no_draw_images.erase(pass_color0_img);
                    }
                }
                if (pass_depth_writes > 0 && pass_depth.image != VK_NULL_HANDLE) {
                    MergeDepthCandidate(ds.recorded_drs_depth_candidates, pass_depth,
                                        pass_depth_writes, ds.diag_pass_total);
                    if (DrsPerf::StateSyncFixR5() && pass_color0_img != VK_NULL_HANDLE) {
                        ds.offscreen_ui_images.erase(pass_color0_img);
                    }
                }
                ds.recorded_scene_color_writes += pass_scene_color_writes;
                if (pass_saw_transparent) {
                    ds.saw_transparent_drs_draws = true;
                }
                for (size_t ri = proj_refs_begin; ri < proj_refs_end && cs != nullptr &&
                                                  ri < cs->proj_jitter_refs.size();
                     ++ri) {
                    if (ds.recorded_proj_jitter_refs.size() >= 64) {
                        break;
                    }
                    ds.recorded_proj_jitter_refs.push_back(cs->proj_jitter_refs[ri]);
                }
                if (cs != nullptr) {
                    cs->ds_has_cleared_no_draw_cached = !ds.cleared_no_draw_images.empty();
                }
            }
        }
    }
    if (pass_depth_writes >= kMinDepthSnapshotDraws &&
        (!DrsPerf::DepthSnapFastR5() ||
         g_any_force_eager_depth_snap.load(std::memory_order_relaxed))) {
        if (fast_r5 && cs != nullptr && cs->has_unflushed_pass_stats &&
            pass_dev != VK_NULL_HANDLE) {
            GlobalState& state = State();
            std::scoped_lock guard{state.mutex};
            FlushUnmergedPassStatsLocked(*cs, FrameStateForLocked(state, pass_dev));
        }
        MaybeSnapshotPassDepthEnd(cmd, pass_dev, pass_rec_frame, pass_depth, pass_depth_writes);
    }
    if (pass_dev != VK_NULL_HANDLE) {
        if (DrsPerf::BindPassFastR4() && cs != nullptr) {
            if (cs->cached_heap_mode) {
                const uint64_t tseq = DrsHeap::TableRebuildSeq();
                if (cs->synced_heap_rebuild_seq != tseq) {
                    const DeviceData& d = known_dev != nullptr ? *known_dev : Device(cmd);
                    DrsHeap::SyncTablesToCmd(cmd, pass_dev, d.cmd_update_buffer,
                                             d.cmd_pipeline_barrier);
                    cs->synced_heap_rebuild_seq = tseq;
                }
            }
        } else if (DrsHeap::HeapMode(pass_dev)) {
            const DeviceData& d = known_dev != nullptr ? *known_dev : Device(cmd);
            DrsHeap::SyncTablesToCmd(cmd, pass_dev, d.cmd_update_buffer, d.cmd_pipeline_barrier);
        }
    }
}

void EndRendering(VkCommandBuffer cmd) {
    EndRenderingImpl(cmd, nullptr, nullptr);
}

void EndRenderingKnownCmd(VkCommandBuffer cmd, InlineDrawState* known_cs,
                          const DeviceData* known_dev) {
    EndRenderingImpl(cmd, static_cast<CommandState*>(known_cs), known_dev);
}

namespace {

uint32_t MaxDepthWritesInFrameLocked(const DeviceFrameState& ds, const CommandState* cs,
                                     VkImage image, Frames::FrameImage* out_img = nullptr) {
    if (image == VK_NULL_HANDLE) {
        return 0;
    }
    uint32_t submitted_sum = 0;
    uint32_t best = 0;
    Frames::FrameImage found{};
    for (const DepthCandidate& c : ds.drs_depth_candidates) {
        if (c.image.image == image) {
            submitted_sum += c.depth_writes;
            if (c.image.view != VK_NULL_HANDLE) found = c.image;
        }
    }
    best = submitted_sum;
    for (const DepthCandidate& c : ds.recorded_drs_depth_candidates) {
        if (c.image.image == image) {
            best = std::max(best, c.depth_writes);
            if (c.image.view != VK_NULL_HANDLE) found = c.image;
        }
    }
    if (cs != nullptr) {
        for (const DepthCandidate& c : cs->drs_depth_candidates) {
            if (c.image.image == image) {
                best = std::max(best, c.depth_writes);
                if (c.image.view != VK_NULL_HANDLE) found = c.image;
            }
        }
        if (DrsPerf::StateSyncFixR5()) {
            for (const DepthCandidate& c : cs->unflushed_depth_cands) {
                if (c.image.image == image) {
                    best = std::max(best, c.depth_writes);
                    if (c.image.view != VK_NULL_HANDLE) found = c.image;
                }
            }
        }
        if (cs->in_temporal_pass && cs->current_pass_depth.image == image &&
            cs->current_pass_depth_writes > 0) {
            best = std::max(best, cs->current_pass_depth_writes);
            if (cs->current_pass_depth.view != VK_NULL_HANDLE) found = cs->current_pass_depth;
        }
    }
    if (out_img != nullptr && found.image != VK_NULL_HANDLE) {
        *out_img = found;
    }
    return best;
}

bool ComputeDepthSnapshotExtentLocked(const GlobalState& state, const DeviceFrameState& ds,
                                      uint32_t img_w, uint32_t img_h,
                                      uint32_t* out_w, uint32_t* out_h) {
    uint32_t rw = 0, rh = 0, dw = 0, dh = 0;
    float sx = 1.0f, sy = 1.0f, raw_sx = 1.0f, raw_sy = 1.0f;
    if (SceneSnapshotEnabled() && ds.active_scene_snapshot.valid) {
        rw = ds.active_scene_snapshot.base_render_extent.width;
        rh = ds.active_scene_snapshot.base_render_extent.height;
        dw = ds.active_scene_snapshot.base_display_extent.width;
        dh = ds.active_scene_snapshot.base_display_extent.height;
        raw_sx = ds.active_scene_snapshot.raw_scale_x;
        raw_sy = ds.active_scene_snapshot.raw_scale_y;
    } else {
        ResolveExtentsLocked(state, img_w, img_h, &rw, &rh, &dw, &dh, &sx, &sy, &raw_sx, &raw_sy);
    }
    if (img_w != 0 && img_h != 0 && (img_w != dw || img_h != dh)) {
        rw = FramePipeline::Synthesized::ScaledEven(img_w, raw_sx);
        rh = FramePipeline::Synthesized::ScaledEven(img_h, raw_sy);
    }
    *out_w = (rw > 0 && rw < img_w) ? rw : img_w;
    *out_h = (rh > 0 && rh < img_h) ? rh : img_h;
    return *out_w > 0 && *out_h > 0;
}

} // namespace

void OnClearAttachments(VkCommandBuffer cmd, uint32_t attachment_count,
                        const VkClearAttachment* attachments, uint32_t rect_count,
                        const VkClearRect* rects, std::vector<VkClearRect>* out_clamped_rects) {
    if (!Active()) {
        return;
    }
    if (DrsProfile::HasNativeFs()) {
        ResolveNativeFsPass(cmd, false);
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
    bool do_suspend_depth_snap = false;
    VkDevice snap_dev = VK_NULL_HANDLE;
    Frames::FrameImage snap_depth{};
    VkImageLayout snap_old_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    uint32_t snap_w = 0, snap_h = 0, snap_writes = 0;
    VkRenderingFlags r_flags = 0;
    VkRect2D r_area{};
    uint32_t r_layers = 1, r_view_mask = 0;
    uint32_t r_color_count = 0;
    std::array<VkRenderingAttachmentInfo, CommandState::kInlineSavedColorCap> r_colors_inline{};
    std::vector<VkRenderingAttachmentInfo> r_colors_vec;
    bool r_has_depth = false, r_has_stencil = false, r_is_khr = false;
    VkRenderingAttachmentInfo r_depth{}, r_stencil{};
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs_mut = LockCommandState(state, cmd, &cmd_guard, false);
        const CommandState* cs = cs_mut;
        if (cs == nullptr || !cs->in_pass) {
            return;
        }
        const VkDevice dev_early = cs->device != VK_NULL_HANDLE ? cs->device : Device(cmd).device;
        if (dev_early != VK_NULL_HANDLE && cs_mut->has_unflushed_pass_stats) {
            FlushUnmergedPassStatsLocked(*cs_mut, FrameStateForLocked(state, dev_early));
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
        Frames::FrameImage cand_img = cs->current_pass_depth;
        const uint32_t cand_writes = MaxDepthWritesInFrameLocked(ds, cs, img, &cand_img);
        if (cand_writes > 0) {
            st.cleared_after_writes = true;
        }
        if (DrsPerf::DepthSnapFastR5() && !DrsProfile::DepthSnapOff() &&
            cand_writes >= kMinDepthSnapshotDraws &&
            IsSupportedUpscalerDepthFormat(cand_img.format) &&
            (ds.saved_scene_depth_source != img || cand_writes > ds.saved_scene_depth_writes)) {
            const DeviceData& d = Device(cmd);
            const auto end_fn = cs->rendering_is_khr
                ? (d.cmd_end_rendering_khr != nullptr ? d.cmd_end_rendering_khr
                                                      : d.cmd_end_rendering)
                : (d.cmd_end_rendering != nullptr ? d.cmd_end_rendering
                                                  : d.cmd_end_rendering_khr);
            const auto begin_fn = cs->rendering_is_khr
                ? (d.cmd_begin_rendering_khr != nullptr ? d.cmd_begin_rendering_khr
                                                        : d.cmd_begin_rendering)
                : (d.cmd_begin_rendering != nullptr ? d.cmd_begin_rendering
                                                    : d.cmd_begin_rendering_khr);
            bool can_suspend = cs->in_dynamic_rendering && cs->has_saved_rendering_info &&
                               end_fn != nullptr && begin_fn != nullptr &&
                               (cs->saved_rendering_flags &
                                (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)) == 0;
            const uint32_t col_n = cs->SavedColorAttachmentsSize();
            const VkRenderingAttachmentInfo* col_p = cs->SavedColorAttachmentsPtr();
            if (can_suspend) {
                for (uint32_t i = 0; i < col_n; ++i) {
                    if (col_p[i].imageView != VK_NULL_HANDLE &&
                        (col_p[i].storeOp != VK_ATTACHMENT_STORE_OP_STORE ||
                         col_p[i].resolveMode != VK_RESOLVE_MODE_NONE)) {
                        can_suspend = false;
                        break;
                    }
                }
                if (cs->saved_has_depth_attachment &&
                    cs->saved_depth_attachment.imageView != VK_NULL_HANDLE &&
                    (cs->saved_depth_attachment.storeOp != VK_ATTACHMENT_STORE_OP_STORE ||
                     cs->saved_depth_attachment.resolveMode != VK_RESOLVE_MODE_NONE)) {
                    can_suspend = false;
                }
                if (cs->saved_has_stencil_attachment &&
                    cs->saved_stencil_attachment.imageView != VK_NULL_HANDLE &&
                    (cs->saved_stencil_attachment.storeOp != VK_ATTACHMENT_STORE_OP_STORE ||
                     cs->saved_stencil_attachment.resolveMode != VK_RESOLVE_MODE_NONE)) {
                    can_suspend = false;
                }
            }
            if (can_suspend && ComputeDepthSnapshotExtentLocked(state, ds, cand_img.width,
                                                                cand_img.height, &snap_w, &snap_h)) {
                do_suspend_depth_snap = true;
                r_is_khr = cs->rendering_is_khr;
                snap_dev = dev;
                snap_depth = cand_img;
                snap_writes = cand_writes;
                if (cs->saved_has_depth_attachment &&
                    cs->saved_depth_attachment.imageLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
                    snap_old_layout = cs->saved_depth_attachment.imageLayout;
                } else if (const VkImageLayout klay = state.GetImageLayout(img);
                           klay != VK_IMAGE_LAYOUT_UNDEFINED) {
                    snap_old_layout = klay;
                } else if (cand_img.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                    snap_old_layout = cand_img.layout;
                }
                r_flags = cs->saved_rendering_flags;
                r_area = cs->entered_render_area.extent.width != 0 ? cs->entered_render_area
                                                                   : cs->saved_render_area;
                r_layers = cs->saved_layer_count;
                r_view_mask = cs->saved_view_mask;
                r_color_count = col_n;
                if (col_n <= CommandState::kInlineSavedColorCap) {
                    for (uint32_t i = 0; i < col_n; ++i) {
                        r_colors_inline[i] = col_p[i];
                        if (r_colors_inline[i].imageView != VK_NULL_HANDLE) {
                            r_colors_inline[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                        }
                    }
                } else {
                    r_colors_vec.assign(col_p, col_p + col_n);
                    for (auto& att : r_colors_vec) {
                        if (att.imageView != VK_NULL_HANDLE) {
                            att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                        }
                    }
                }
                r_has_depth = cs->saved_has_depth_attachment;
                if (r_has_depth) {
                    r_depth = cs->saved_depth_attachment;
                    r_depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                }
                r_has_stencil = cs->saved_has_stencil_attachment;
                if (r_has_stencil) {
                    r_stencil = cs->saved_stencil_attachment;
                    r_stencil.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                }
            } else {
                ds.force_eager_depth_snap_images.insert(img);
                g_any_force_eager_depth_snap.store(true, std::memory_order_release);
            }
        }
    }
    if (do_suspend_depth_snap) {
        const DeviceData& d = Device(cmd);
        const auto end_fn = r_is_khr
            ? (d.cmd_end_rendering_khr != nullptr ? d.cmd_end_rendering_khr : d.cmd_end_rendering)
            : (d.cmd_end_rendering != nullptr ? d.cmd_end_rendering : d.cmd_end_rendering_khr);
        const auto begin_fn = r_is_khr
            ? (d.cmd_begin_rendering_khr != nullptr ? d.cmd_begin_rendering_khr
                                                    : d.cmd_begin_rendering)
            : (d.cmd_begin_rendering != nullptr ? d.cmd_begin_rendering
                                                : d.cmd_begin_rendering_khr);
        end_fn(cmd);
        CopySceneDepthSnapshot(cmd, snap_dev, snap_depth, snap_old_layout, snap_w, snap_h,
                               snap_writes);
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.flags = r_flags;
        ri.renderArea = r_area;
        ri.layerCount = r_layers;
        ri.viewMask = r_view_mask;
        ri.colorAttachmentCount = r_color_count;
        ri.pColorAttachments =
            r_color_count == 0
                ? nullptr
                : (r_color_count <= CommandState::kInlineSavedColorCap ? r_colors_inline.data()
                                                                       : r_colors_vec.data());
        ri.pDepthAttachment = r_has_depth ? &r_depth : nullptr;
        ri.pStencilAttachment = r_has_stencil ? &r_stencil : nullptr;
        begin_fn(cmd, &ri);
    }
}

void OnClearDepthStencilImage(VkCommandBuffer cmd, VkImage image, uint32_t range_count,
                              const VkImageSubresourceRange* ranges, VkImageLayout image_layout) {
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
    bool do_pre_clear_snap = false;
    VkDevice snap_dev = VK_NULL_HANDLE;
    Frames::FrameImage snap_depth{};
    VkImageLayout snap_old_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    uint32_t snap_w = 0, snap_h = 0, snap_writes = 0;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs_mut = LockCommandState(state, cmd, &cmd_guard, false);
        const CommandState* cs = cs_mut;
        const VkDevice dev =
            (cs != nullptr && cs->device != VK_NULL_HANDLE) ? cs->device : Device(cmd).device;
        if (dev == VK_NULL_HANDLE) {
            return;
        }
        DeviceFrameState& ds = FrameStateForLocked(state, dev);
        if (cs_mut != nullptr && cs_mut->has_unflushed_pass_stats) {
            FlushUnmergedPassStatsLocked(*cs_mut, ds);
        }
        if (cs != nullptr && cs->recorded_frame != 0 && cs->recorded_frame != ds.current_frame) {
            return;
        }
        DeviceFrameState::DepthClearStats& st = ds.depth_clear_stats[image];
        ++st.clears_image;
        Frames::FrameImage cand_img{};
        const uint32_t cand_writes = MaxDepthWritesInFrameLocked(ds, cs, image, &cand_img);
        if (cand_writes > 0) {
            st.cleared_after_writes = true;
        }
        if (DrsPerf::DepthSnapFastR5() && !DrsProfile::DepthSnapOff() &&
            cand_writes >= kMinDepthSnapshotDraws &&
            (ds.saved_scene_depth_source != image || cand_writes > ds.saved_scene_depth_writes)) {
            if (cand_img.image == VK_NULL_HANDLE) {
                if (const auto iit = state.images.find(image); iit != state.images.end()) {
                    cand_img.image = image;
                    cand_img.format = iit->second.format;
                    cand_img.width = iit->second.width;
                    cand_img.height = iit->second.height;
                }
            }
            if (cand_img.image != VK_NULL_HANDLE &&
                IsSupportedUpscalerDepthFormat(cand_img.format) &&
                ComputeDepthSnapshotExtentLocked(state, ds, cand_img.width, cand_img.height,
                                                 &snap_w, &snap_h)) {
                do_pre_clear_snap = true;
                snap_dev = dev;
                snap_depth = cand_img;
                snap_writes = cand_writes;
                if (image_layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                    snap_old_layout = image_layout;
                } else if (const VkImageLayout klay = state.GetImageLayout(image);
                           klay != VK_IMAGE_LAYOUT_UNDEFINED) {
                    snap_old_layout = klay;
                } else if (cand_img.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                    snap_old_layout = cand_img.layout;
                }
            }
        }
    }
    if (do_pre_clear_snap) {
        CopySceneDepthSnapshot(cmd, snap_dev, snap_depth, snap_old_layout, snap_w, snap_h,
                               snap_writes);
    }
}

VkPipeline OnBindPipelineFast(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline,
                              bool* out_vp_sc_dirty) {
    if (out_vp_sc_dirty != nullptr) {
        *out_vp_sc_dirty = false;
    }
    if (!Active() || pipeline == VK_NULL_HANDLE) {
        return pipeline;
    }
    GlobalState& state = State();
    CommandState* cs = RecordingCommandStateFast(state, cmd, /*create_if_missing=*/true);
    if (cs == nullptr) {
        return pipeline;
    }
    return OnBindPipelineKnownCmd(cmd, static_cast<InlineDrawState*>(cs), point, pipeline,
                                  out_vp_sc_dirty);
}

VkPipeline OnBindPipelineKnownCmd(VkCommandBuffer cmd, InlineDrawState* known_cs,
                                  VkPipelineBindPoint point, VkPipeline pipeline,
                                  bool* out_vp_sc_dirty, const DeviceData* known_dev) {
    if (out_vp_sc_dirty != nullptr) {
        *out_vp_sc_dirty = false;
    }
    if (__builtin_expect(pipeline == VK_NULL_HANDLE || known_cs == nullptr, 0)) {
        return pipeline;
    }
    (void)cmd;
    (void)known_dev;
    GlobalState& state = State();
    CommandState* cs = static_cast<CommandState*>(known_cs);
    if (point == VK_PIPELINE_BIND_POINT_COMPUTE) {
        cs->bound_compute = pipeline;
        cs->active_hw_compute = pipeline;
        cs->compute_variant_bound = false;
        return pipeline;
    }
    if (point != VK_PIPELINE_BIND_POINT_GRAPHICS) {
        return pipeline;
    }

    const uint64_t cur_pipe_epoch = state.pipe_epoch.load(std::memory_order_acquire);
    const uint64_t cur_omv_epoch = DrsProjJitter::StateEpoch();
    const bool bind_fast_ok =
        DrsPerf::PipeFast() && !TraceEnabled() && !Verdict::AnyVetoedFast() &&
        !DrsProfile::ForceOff() &&
        !(cs->in_drs_pass && cs->has_samplable_drs_images && !cs->cached_heap_mode);
    if (bind_fast_ok && DrsPerf::BindPassFastR4() && pipeline == cs->bound_graphics &&
        cs->bound_pipe_epoch == cur_pipe_epoch && cs->bound_pipe_obj_mv_epoch == cur_omv_epoch &&
        cs->cached_bind_ctx_gen == cs->pass_pipe_cache_gen &&
        cs->active_hw_graphics != VK_NULL_HANDLE &&
        cs->graphics_bound_outside_pass == !cs->in_pass) {
        if (out_vp_sc_dirty != nullptr && cs->in_pass) {
            *out_vp_sc_dirty = cs->vp_sc_dirty;
        }
        return cs->active_hw_graphics;
    }
    uint64_t ctx_key = 0;
    if (DrsPerf::BindPassFastR4() && cs->cached_bind_ctx_gen == cs->pass_pipe_cache_gen) {
        ctx_key = cs->cached_bind_ctx_key;
    } else {
        ctx_key = BuildBindContextKey(*cs, /*from_begin_pass=*/false);
        cs->cached_bind_ctx_key = ctx_key;
        cs->cached_bind_ctx_gen = cs->pass_pipe_cache_gen;
    }
    if (bind_fast_ok) {
        if (const TlsGraphicsPipeSlot* slot =
                LookupTlsGfxSlot(pipeline, cur_pipe_epoch, cur_omv_epoch, ctx_key)) {
            ApplyCachedGfxSlotToCmd(*cs, pipeline, *slot, cur_pipe_epoch, cur_omv_epoch);
            if (out_vp_sc_dirty != nullptr && cs->in_pass) {
                *out_vp_sc_dirty = cs->vp_sc_dirty;
            }
            return slot->hw_pipe;
        }
    }

    bool need_create_heap = false;
    bool need_create_native_aa = false;
    HeapVariantRequest create_req{};
    {
        std::shared_lock guard{state.mutex};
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
                cs->bound_pipe_has_dyn_vp_sc = has_dyn_vp && has_dyn_sc;
                if (!cs->bound_pipe_has_dyn_vp_sc) {
                    cs->vp_sc_dirty = true;
                }
                cs->bound_pipe_skip_non_drs =
                    pit->second.is_depth_only || pit->second.is_shadow;
                cs->bound_pipe_has_sampled_images = pit->second.has_sampled_image_bindings;
                cs->bound_pipe_has_push_ubos = !pit->second.push_address_ubos.empty();
                cs->bound_pipe_push_ubos_ptr = &pit->second.push_address_ubos;
                cs->bound_pipe_epoch = cur_pipe_epoch;
                cs->current_pipe_fast = nullptr;
                cs->bound_pipe_static_vp0 = !pit->second.static_viewports.empty();
                cs->bound_pipe_static_vp0_neg_h =
                    cs->bound_pipe_static_vp0 && pit->second.static_viewports[0].height < 0.0f;
                DrsProjJitter::PipelineFastObjMvInfo fast_omv_init{};
                DrsProjJitter::QueryPipelineFastObjMv(
                    pit->second.device, pipeline, &fast_omv_init);
                const bool omv_probed_init = fast_omv_init.is_probed;
                const bool needs_kin_init = fast_omv_init.needs_kinematic_feed;
                cs->bound_pipe_obj_mv_epoch = cur_omv_epoch;
                cs->bound_pipe_obj_mv_probed = omv_probed_init;
                cs->bound_pipe_needs_kinematic = needs_kin_init;
                cs->bound_pipe_probed_in_cb =
                    omv_probed_init || InlineHasObjMvPipe(*cs, HandleToU64(pipeline));
                const bool had_tc_before = cs->has_translator_camera;
                NotePipelineSemanticsOnCmd(*cs, pit->second);
                const bool sem_known_here = !had_tc_before;
                const bool sem_has_cam_here = !had_tc_before && cs->has_translator_camera;
                auto cache_pipe_slot = [&](VkPipeline chosen_hw, bool has_vj, bool has_omv,
                                           bool has_reac) {
                    if (!(cs->in_drs_pass && cs->has_samplable_drs_images && !cs->cached_heap_mode) &&
                        !Verdict::AnyVetoedFast() && !DrsProfile::ForceOff()) {
                        StoreTlsGfxSlot(pipeline, cur_pipe_epoch, cur_omv_epoch, ctx_key,
                                        chosen_hw, pit->second, has_vj, has_omv, has_reac,
                                        has_dyn_vp, has_dyn_sc, sem_known_here, sem_has_cam_here,
                                        cs->translator_camera_set, cs->translator_camera_binding,
                                        cs->translator_camera_offset);
                    }
                    if (!cs->in_pass ||
                        (cs->in_drs_pass && cs->has_samplable_drs_images && !cs->cached_heap_mode)) {
                        RecomputeDrawFastState(*cs);
                        if (out_vp_sc_dirty != nullptr && cs->in_pass) {
                            *out_vp_sc_dirty = cs->vp_sc_dirty;
                        }
                        return;
                    }
                    auto& slot = cs->pass_pipe_cache[cs->pass_pipe_cache_cursor++ & 3u];
                    slot.gen = cs->pass_pipe_cache_gen;
                    slot.pipe_epoch = cur_pipe_epoch;
                    slot.app_pipe = pipeline;
                    slot.hw_pipe = chosen_hw;
                    slot.rec_ptr = &pit->second;
                    slot.has_vs_jitter = has_vj;
                    slot.has_obj_mv = has_omv;
                    slot.has_reactive = has_reac;
                    slot.has_dyn_vp = has_dyn_vp;
                    slot.has_dyn_sc = has_dyn_sc;
                    slot.has_static_vp0 = !pit->second.static_viewports.empty();
                    slot.static_vp0_neg_h =
                        slot.has_static_vp0 && pit->second.static_viewports[0].height < 0.0f;
                    cs->current_pipe_fast = &slot;
                    RecomputeDrawFastState(*cs);
                    if (out_vp_sc_dirty != nullptr && cs->in_pass) {
                        *out_vp_sc_dirty = cs->vp_sc_dirty;
                    }
                };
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
                        state, *cs, pit->second, &need_create_heap, &create_req);
                    if (!need_create_heap) {
                        const bool has_vj = pit->second.HasVsJitterVariant(chosen);
                        const bool has_omv = pit->second.HasObjMvVariant(chosen);
                        const bool has_reac = pit->second.HasReactiveVariant(chosen);
                        cs->active_hw_graphics = chosen;
                        cs->active_hw_has_vs_jitter = has_vj;
                        if (has_omv) {
                            cs->obj_mv_wrote_in_cb = true;
                        }
                        if (has_reac) {
                            cs->reactive_wrote_in_cb = true;
                        }
                        cache_pipe_slot(chosen, has_vj, has_omv, has_reac);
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
                    const bool has_vj = pit->second.HasVsJitterVariant(chosen);
                    cs->active_hw_graphics = chosen;
                    cs->active_hw_has_vs_jitter = has_vj;
                    cache_pipe_slot(chosen, has_vj, false, false);
                    return chosen;
                } else if (cs->pass_is_native_aa && cs->pass_is_3d_scene &&
                           !pit->second.is_ui && !pit->second.is_shadow &&
                           !pit->second.skip_vs_jitter && !pit->second.depth_test_off &&
                           !(pit->second.fs_hash != 0 &&
                             DrsProfile::IsNativeFs(pit->second.fs_hash)) &&
                           FramePipeline::Synthesized::ConfiguredProjectionVsJitter() &&
                           DrsHeap::SupportsLayerJitterPush(cs->device)) {
                    bool naa_attempted = false;
                    const VkPipeline naa_var =
                        pit->second.native_aa_jitter.Load(&naa_attempted);
                    if (naa_attempted) {
                        VkPipeline chosen = naa_var != VK_NULL_HANDLE ? naa_var : pipeline;
                        const bool has_vj = pit->second.HasVsJitterVariant(chosen);
                        cs->active_hw_graphics = chosen;
                        cs->active_hw_has_vs_jitter = has_vj;
                        cache_pipe_slot(chosen, has_vj, false, false);
                        return chosen;
                    }
                    need_create_native_aa = true;
                } else {
                    cs->active_hw_graphics = pipeline;
                    cs->active_hw_has_vs_jitter = false;
                    cache_pipe_slot(pipeline, false, false, false);
                    return pipeline;
                }
            } else {
                if (TraceEnabled()) {
                    SyncBoundPipelineDiag(*cs, nullptr);
                }
                cs->bound_pipe_has_dyn_vp_sc = false;
                cs->vp_sc_dirty = true;
                cs->active_hw_has_vs_jitter = false;
                cs->bound_pipe_skip_non_drs = false;
                cs->bound_pipe_has_sampled_images = true;
                cs->bound_pipe_has_push_ubos = false;
                cs->bound_pipe_push_ubos_ptr = nullptr;
                cs->bound_pipe_push_ubos.clear();
                cs->current_pipe_fast = nullptr;
                cs->bound_pipe_is_ui = false;
                cs->bound_pipe_depth_test_off = false;
                cs->bound_pipe_depth_write_off = false;
                cs->bound_pipe_blend0_on = false;
                cs->bound_pipe_fs_hash = 0;
                cs->bound_pipe_static_vp0 = false;
                cs->bound_pipe_static_vp0_neg_h = false;
                cs->bound_pipe_obj_mv_probed = false;
                cs->bound_pipe_needs_kinematic = false;
                cs->bound_pipe_probed_in_cb = false;
                cs->active_hw_graphics = pipeline;
                RecomputeDrawFastState(*cs);
                if (out_vp_sc_dirty != nullptr && cs->in_pass) {
                    *out_vp_sc_dirty = cs->vp_sc_dirty;
                }
                return pipeline;
            }
        } else if (point == VK_PIPELINE_BIND_POINT_COMPUTE) {
            cs->bound_compute = pipeline;
            cs->active_hw_compute = pipeline;
            cs->compute_variant_bound = false;
            return pipeline;
        } else {
            return pipeline;
        }
    }
    if (need_create_heap || need_create_native_aa) {
        const VkPipeline variant =
            need_create_heap ? CreateRequestedHeapVariant(pipeline, create_req)
                             : GetOrCreateNativeAaGraphicsVariant(pipeline);
        std::shared_lock guard{state.mutex};
        const auto pit = state.graphics_pipelines.find(pipeline);
        VkPipeline chosen = variant;
        if (chosen == VK_NULL_HANDLE) {
            const bool same_initial_extent =
                pit != state.graphics_pipelines.end() &&
                create_req.target_render_w == pit->second.render_w &&
                create_req.target_render_h == pit->second.render_h;
            if (need_create_heap && create_req.scaled_viewport && same_initial_extent &&
                pit != state.graphics_pipelines.end() &&
                pit->second.drs_viewport_only != VK_NULL_HANDLE) {
                chosen = pit->second.drs_viewport_only;
            } else {
                chosen = pipeline;
            }
        }
        if (cs->bound_graphics == pipeline) {
            cs->active_hw_graphics = chosen;
            if (pit != state.graphics_pipelines.end()) {
                const bool has_vj = pit->second.HasVsJitterVariant(chosen);
                const bool has_omv = pit->second.HasObjMvVariant(chosen);
                const bool has_reac = pit->second.HasReactiveVariant(chosen);
                cs->active_hw_has_vs_jitter = has_vj;
                if (has_omv) {
                    cs->obj_mv_wrote_in_cb = true;
                }
                if (has_reac) {
                    cs->reactive_wrote_in_cb = true;
                }
                const bool has_dyn_vp = pit->second.has_dynamic_viewport ||
                                        pit->second.has_dynamic_viewport_with_count;
                const bool has_dyn_sc = pit->second.has_dynamic_scissor ||
                                        pit->second.has_dynamic_scissor_with_count;
                const uint64_t post_pipe_ep = state.pipe_epoch.load(std::memory_order_acquire);
                const uint64_t post_omv_ep = DrsProjJitter::StateEpoch();
                StoreTlsGfxSlot(pipeline, post_pipe_ep, post_omv_ep, ctx_key, chosen, pit->second,
                                has_vj, has_omv, has_reac, has_dyn_vp, has_dyn_sc);
            } else {
                cs->active_hw_has_vs_jitter = false;
            }
            RecomputeDrawFastState(*cs);
            if (out_vp_sc_dirty != nullptr && cs->in_pass) {
                *out_vp_sc_dirty = cs->vp_sc_dirty;
            }
        }
        return chosen;
    }
    RecomputeDrawFastState(*cs);
    if (out_vp_sc_dirty != nullptr && cs->in_pass) {
        *out_vp_sc_dirty = cs->vp_sc_dirty;
    }
    return pipeline;
}

VkPipeline OnBindPipeline(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline) {
    return OnBindPipelineFast(cmd, point, pipeline, nullptr);
}

void AfterBindPipeline(VkCommandBuffer cmd, VkPipelineBindPoint point,
                       VkPipeline /*app_pipeline*/) {
    if (!Active() || point != VK_PIPELINE_BIND_POINT_GRAPHICS) {
        return;
    }
    GlobalState& state = State();
    if (const CommandState* cs = RecordingCommandStateFast(state, cmd);
        cs != nullptr && cs->vp_sc_dirty) {
        ApplyActiveViewportScissor(cmd);
    }
}

void OnBindDescriptorSets(VkCommandBuffer cmd, VkPipelineBindPoint point) {
    if (!Active() || point != VK_PIPELINE_BIND_POINT_GRAPHICS) {
        return;
    }
    GlobalState& state = State();
    CommandState* cs = RecordingCommandStateFast(state, cmd);
    if (cs == nullptr) {
        return;
    }
    ++cs->descriptor_generation;
    cs->mask_cache_valid = false;
    if (cs->in_temporal_pass && cs->pass_is_3d_scene && cs->last_scene_uniforms.empty()) {
        cs->captured_pass_uniforms = false;
        cs->attempted_pass_uniforms_pipe = VK_NULL_HANDLE;
    }
    RecomputeDrawFastState(*cs);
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
            const bool touches_vp0 = (first == 0);
            const bool neg_h_0 = touches_vp0 ? (viewports[0].height < 0.0f)
                                             : (!cs->app_viewports.empty() &&
                                                !cs->app_viewport_set.empty() &&
                                                cs->app_viewport_set[0] &&
                                                cs->app_viewports[0].height < 0.0f);
            const bool has_vp0 = touches_vp0 || (!cs->app_viewports.empty() &&
                                                 !cs->app_viewport_set.empty() &&
                                                 cs->app_viewport_set[0]);
            const bool y_flipped_changed =
                has_vp0 && cs->in_temporal_pass && cs->pass_is_3d_scene &&
                (!cs->viewport_y_known || cs->viewport_y_flipped != neg_h_0);
            if (!y_flipped_changed && (!cs->in_drs_pass || cs->cached_pass_scales_ready)) {
                cs->last_vp_used_with_count = false;
                if (cs->app_viewports.size() < first + count) {
                    cs->app_viewports.resize(first + count);
                    cs->app_viewport_set.resize(first + count, false);
                }
                for (uint32_t i = 0; i < count; ++i) {
                    cs->app_viewports[first + i] = viewports[i];
                    cs->app_viewport_set[first + i] = true;
                }
                if (touches_vp0) {
                    cs->app_viewport_neg_height = neg_h_0;
                }
                const bool prev_dirty = cs->vp_sc_dirty;
                const bool prev_vj = cs->viewport_jitter_applied;
                cs->vp_sc_dirty = false;
                if (!cs->in_drs_pass) {
                    cs->viewport_jitter_applied = false;
                    if (prev_dirty || prev_vj) {
                        RecomputeDrawFastState(*cs);
                    }
                    if (d.cmd_set_viewport != nullptr) {
                        d.cmd_set_viewport(cmd, first, count, viewports);
                    }
                    return;
                }
                const bool want_jitter = cs->pass_is_3d_scene && !cs->jitter_suppressed &&
                                         !cs->bound_pipe_depth_test_off &&
                                         cs->cached_vp_jitter_mode;
                cs->viewport_jitter_applied = want_jitter;
                if (prev_dirty || prev_vj != want_jitter) {
                    RecomputeDrawFastState(*cs);
                }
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
    bool has_snap_jitter = false;
    float snap_jitter[2] = {0.0f, 0.0f};
    uint64_t snap_scene_id = 0;
    uint32_t obj_mv_rw = 0, obj_mv_rh = 0;
    bool new_y_flipped_val = false;
    bool y_flipped_changed = false;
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
        CommandState* cs = RecordingCommandStateFast(state, cmd, /*create_if_missing=*/true);
        cs->last_vp_used_with_count = false;
        if (cs->app_viewports.size() < first + count) {
            cs->app_viewports.resize(first + count);
            cs->app_viewport_set.resize(first + count, false);
        }
        for (uint32_t i = 0; i < count; ++i) {
            cs->app_viewports[first + i] = viewports[i];
            cs->app_viewport_set[first + i] = true;
        }
        if (!cs->app_viewports.empty() && !cs->app_viewport_set.empty() &&
            cs->app_viewport_set[0]) {
            const bool neg_h = cs->app_viewports[0].height < 0.0f;
            cs->app_viewport_neg_height = neg_h;
            if (cs->in_temporal_pass && cs->pass_is_3d_scene) {
                if (!cs->viewport_y_known || cs->viewport_y_flipped != neg_h) {
                    y_flipped_changed = true;
                }
                cs->viewport_y_known = true;
                cs->viewport_y_flipped = neg_h;
                new_y_flipped_val = neg_h;
            }
        }
        device = cs->device != VK_NULL_HANDLE ? cs->device : Device(cmd).device;
        if (cs->scene_snapshot.valid && SceneSnapshotEnabled()) {
            has_snap_jitter = true;
            snap_jitter[0] = cs->scene_snapshot.cur_jitter[0];
            snap_jitter[1] = cs->scene_snapshot.cur_jitter[1];
            snap_scene_id = cs->scene_snapshot.scene_id;
            obj_mv_rw = cs->scene_snapshot.render_extent.width;
            obj_mv_rh = cs->scene_snapshot.render_extent.height;
        } else {
            obj_mv_rw = cs->pass_render_w;
            obj_mv_rh = cs->pass_render_h;
        }
        if (y_flipped_changed) {
            std::shared_lock state_guard{state.mutex};
            ComputeLayerJitterPushLocked(state, device, *cs, &sync_layer_jitter,
                                         &layer_jitter_active, &layer_jx_ndc, &layer_jy_ndc);
        }
        cs->vp_sc_dirty = false;
        RecomputeDrawFastState(*cs);
        in_drs = cs->in_drs_pass;
        is_3d_scene = cs->pass_is_3d_scene;
        jitter_suppressed = cs->jitter_suppressed;
        want_jitter = in_drs && is_3d_scene && !jitter_suppressed &&
                      !cs->bound_pipe_depth_test_off &&
                      FramePipeline::Synthesized::ViewportJitterInjection();
        eff_frame = cs->recorded_jitter_frame;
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
        RecomputeDrawFastState(*cs);
    }
    if (y_flipped_changed && device != VK_NULL_HANDLE && snap_scene_id != 0 && obj_mv_rw != 0 &&
        obj_mv_rh != 0) {
        DrsHeap::WriteSceneObjectMvInfo(device, snap_scene_id, obj_mv_rw, obj_mv_rh,
                                        new_y_flipped_val);
        if (DrsPerf::StateSyncFixR5()) {
            GlobalState& state = State();
            std::scoped_lock guard{state.mutex};
            DeviceFrameState& ds = FrameStateForLocked(state, device);
            ds.written_scene_info_id = snap_scene_id;
            ds.written_scene_info_w = obj_mv_rw;
            ds.written_scene_info_h = obj_mv_rh;
            ds.written_scene_info_yflip = new_y_flipped_val;
            ds.viewport_y_known_in_frame = true;
            ds.viewport_y_flipped_in_frame = new_y_flipped_val;
        }
    }
    if (sync_layer_jitter) {
        if (CommandState* jcs_ = RecordingCommandStateFast(State(), cmd)) { jcs_->cached_jitter_push_active = layer_jitter_active; jcs_->cached_jitter_ndc[0] = layer_jitter_active ? layer_jx_ndc : 0.0f; jcs_->cached_jitter_ndc[1] = layer_jitter_active ? layer_jy_ndc : 0.0f; RecomputeDrawFastState(*jcs_); }
        DrsHeap::SetLayerJitterPush(cmd, layer_jitter_active, layer_jx_ndc, layer_jy_ndc,
                                    !DrsProfile::ForceOff());
    }
    if (!in_drs) {
        if (d.cmd_set_viewport != nullptr) {
            d.cmd_set_viewport(cmd, first, count, viewports);
        }
        return;
    }
    if (need_resolve) {
        GlobalState& state = State();
        {
            std::shared_lock guard{state.mutex};
            ResolveExtentsLocked(state, display_w, display_h, &render_w, &render_h, &display_w,
                                 &display_h, &scale_x, &scale_y);
        }
        const bool applied = want_jitter && render_w != 0 && display_w != 0;
        if (CommandState* cs = RecordingCommandStateFast(state, cmd); cs != nullptr) {
            cs->viewport_jitter_applied = applied;
            RecomputeDrawFastState(*cs);
        }
    }
    float jitter[2] = {0.0f, 0.0f};
    float prev_jitter[2] = {0.0f, 0.0f};
    if (want_jitter && render_w != 0 && display_w != 0) {
        if (has_snap_jitter) {
            jitter[0] = snap_jitter[0];
            jitter[1] = snap_jitter[1];
        } else {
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
                const bool prev_dirty = cs->vp_sc_dirty;
                cs->vp_sc_dirty = false;
                if (prev_dirty) {
                    RecomputeDrawFastState(*cs);
                }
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
        CommandState* cs = RecordingCommandStateFast(state, cmd, /*create_if_missing=*/true);
        if (cs->app_scissors.size() < first + count) {
            cs->app_scissors.resize(first + count);
            cs->app_scissor_set.resize(first + count, false);
        }
        for (uint32_t i = 0; i < count; ++i) {
            cs->app_scissors[first + i] = scissors[i];
            cs->app_scissor_set[first + i] = true;
        }
        cs->vp_sc_dirty = false;
        RecomputeDrawFastState(*cs);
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
    bool has_snap_jitter = false;
    float snap_jitter[2] = {0.0f, 0.0f};
    uint64_t snap_scene_id = 0;
    uint32_t obj_mv_rw = 0, obj_mv_rh = 0;
    bool new_y_flipped_val = false;
    bool y_flipped_changed = false;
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
        CommandState* cs = RecordingCommandStateFast(state, cmd, /*create_if_missing=*/true);
        cs->last_vp_used_with_count = true;
        cs->app_viewports_with_count.assign(viewports, viewports + count);
        cs->viewport_with_count_ext = ext;
        const bool neg_h = viewports[0].height < 0.0f;
        cs->app_viewport_neg_height = neg_h;
        if (cs->in_temporal_pass && cs->pass_is_3d_scene) {
            if (!cs->viewport_y_known || cs->viewport_y_flipped != neg_h) {
                y_flipped_changed = true;
            }
            cs->viewport_y_known = true;
            cs->viewport_y_flipped = neg_h;
            new_y_flipped_val = neg_h;
        }
        device = cs->device != VK_NULL_HANDLE ? cs->device : Device(cmd).device;
        if (cs->scene_snapshot.valid && SceneSnapshotEnabled()) {
            has_snap_jitter = true;
            snap_jitter[0] = cs->scene_snapshot.cur_jitter[0];
            snap_jitter[1] = cs->scene_snapshot.cur_jitter[1];
            snap_scene_id = cs->scene_snapshot.scene_id;
            obj_mv_rw = cs->scene_snapshot.render_extent.width;
            obj_mv_rh = cs->scene_snapshot.render_extent.height;
        } else {
            obj_mv_rw = cs->pass_render_w;
            obj_mv_rh = cs->pass_render_h;
        }
        if (y_flipped_changed) {
            std::shared_lock state_guard{state.mutex};
            ComputeLayerJitterPushLocked(state, device, *cs, &sync_layer_jitter,
                                         &layer_jitter_active, &layer_jx_ndc, &layer_jy_ndc);
        }
        cs->vp_sc_dirty = false;
        RecomputeDrawFastState(*cs);
        in_drs = cs->in_drs_pass;
        is_3d_scene = cs->pass_is_3d_scene;
        jitter_suppressed = cs->jitter_suppressed;
        want_jitter = in_drs && is_3d_scene && !jitter_suppressed &&
                      !cs->bound_pipe_depth_test_off &&
                      FramePipeline::Synthesized::ViewportJitterInjection();
        eff_frame = cs->recorded_jitter_frame;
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
        RecomputeDrawFastState(*cs);
    }
    if (y_flipped_changed && device != VK_NULL_HANDLE && snap_scene_id != 0 && obj_mv_rw != 0 &&
        obj_mv_rh != 0) {
        DrsHeap::WriteSceneObjectMvInfo(device, snap_scene_id, obj_mv_rw, obj_mv_rh,
                                        new_y_flipped_val);
        if (DrsPerf::StateSyncFixR5()) {
            GlobalState& state = State();
            std::scoped_lock guard{state.mutex};
            DeviceFrameState& ds = FrameStateForLocked(state, device);
            ds.written_scene_info_id = snap_scene_id;
            ds.written_scene_info_w = obj_mv_rw;
            ds.written_scene_info_h = obj_mv_rh;
            ds.written_scene_info_yflip = new_y_flipped_val;
            ds.viewport_y_known_in_frame = true;
            ds.viewport_y_flipped_in_frame = new_y_flipped_val;
        }
    }
    if (sync_layer_jitter) {
        if (CommandState* jcs_ = RecordingCommandStateFast(State(), cmd)) { jcs_->cached_jitter_push_active = layer_jitter_active; jcs_->cached_jitter_ndc[0] = layer_jitter_active ? layer_jx_ndc : 0.0f; jcs_->cached_jitter_ndc[1] = layer_jitter_active ? layer_jy_ndc : 0.0f; RecomputeDrawFastState(*jcs_); }
        DrsHeap::SetLayerJitterPush(cmd, layer_jitter_active, layer_jx_ndc, layer_jy_ndc,
                                    !DrsProfile::ForceOff());
    }
    if (!in_drs) {
        if (fn != nullptr) {
            fn(cmd, count, viewports);
        }
        return;
    }
    if (need_resolve) {
        GlobalState& state = State();
        {
            std::shared_lock guard{state.mutex};
            ResolveExtentsLocked(state, display_w, display_h, &render_w, &render_h, &display_w,
                                 &display_h, &scale_x, &scale_y);
        }
        const bool applied = want_jitter && render_w != 0 && display_w != 0;
        if (CommandState* cs = RecordingCommandStateFast(state, cmd); cs != nullptr) {
            cs->viewport_jitter_applied = applied;
            RecomputeDrawFastState(*cs);
        }
    }
    float jitter[2] = {0.0f, 0.0f};
    float prev_jitter[2] = {0.0f, 0.0f};
    if (want_jitter && render_w != 0 && display_w != 0) {
        if (has_snap_jitter) {
            jitter[0] = snap_jitter[0];
            jitter[1] = snap_jitter[1];
        } else {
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
        CommandState* cs = RecordingCommandStateFast(state, cmd, /*create_if_missing=*/true);
        cs->app_scissors_with_count.assign(scissors, scissors + count);
        cs->scissor_with_count_ext = ext;
        cs->vp_sc_dirty = false;
        RecomputeDrawFastState(*cs);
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

static void ProbeHeapDrawUbosFastImpl(VkCommandBuffer cmd, CommandState& cs,
                                      const GlobalState& state,
                                      const DrsHeap::InlineHeapCmdState* known_chs) noexcept {
    const uint64_t pseq =
        (known_chs != nullptr) ? known_chs->push_seq : DrsHeap::GetCommandPushSeq(cmd);
    if (pseq == cs.last_probed_push_seq && cs.last_probed_pipe == cs.bound_graphics) {
        cs.inline_same_pipe_probed = true;
        cs.inline_last_probed_seq = static_cast<uint32_t>(pseq);
        return;
    }
    cs.last_probed_push_seq = pseq;
    cs.last_probed_pipe = cs.bound_graphics;
    cs.inline_same_pipe_probed = true;
    cs.inline_last_probed_seq = static_cast<uint32_t>(pseq);
    if (cs.bound_pipe_push_ubos_ptr == nullptr ||
        cs.bound_pipe_epoch != state.pipe_epoch.load(std::memory_order_acquire)) {
        cs.draw_fast_mode = kDrawFastSlow;
        return;
    }
    const std::vector<PushAddressUboBinding>& active_push_ubos = *cs.bound_pipe_push_ubos_ptr;
    if (active_push_ubos.empty()) {
        RecomputeDrawFastState(cs);
        return;
    }
    const bool need_obj_mv_probe =
        ObjectMvEnabled() && cs.pass_is_3d_scene && !cs.bound_pipe_depth_write_off &&
        !cs.bound_pipe_depth_test_off && !cs.bound_pipe_is_ui && !cs.bound_pipe_skip_non_drs &&
        ((!cs.bound_pipe_probed_in_cb && !cs.bound_pipe_obj_mv_probed) ||
         (DrsProjJitter::KinematicHistoryEnabled() && cs.bound_pipe_needs_kinematic));
    const bool cpu_jitter = FramePipeline::Synthesized::ProjectionCpuJitterInjection();
    const bool camera_only_mode = !cpu_jitter;
    const DrsProjJitter::CameraProbeHint& cam = cs.proj_jitter_camera;
    const bool key_filter_enabled = !cpu_jitter && !need_obj_mv_probe;
    const bool cam_key_usable = key_filter_enabled && cam.key_fresh && cam.key.valid;
    const uint32_t probe_cap =
        (camera_only_mode && !need_obj_mv_probe) ? DrsProjJitter::kMaxCameraProbeRefs : UINT32_MAX;

    if (need_obj_mv_probe) {
        if (!DrsPerf::StateSyncFixR5()) {
            InlineInsertObjMvPipe(cs, HandleToU64(cs.bound_graphics));
            cs.bound_pipe_probed_in_cb = true;
        } else if (!cs.bound_pipe_needs_kinematic &&
                   InlineRecordObjMvPipeDraw(cs, HandleToU64(cs.bound_graphics))) {
            cs.bound_pipe_probed_in_cb = true;
        }
    }
    constexpr size_t kMaxPassUniforms = 32;
    std::array<uint32_t, kMaxPassUniforms> heap_offsets{};
    std::array<uint32_t, kMaxPassUniforms> push_offsets{};
    std::array<uint32_t, kMaxPassUniforms> push_indices{};
    size_t heap_n = 0;
    size_t push_n = 0;
    for (const PushAddressUboBinding& u : active_push_ubos) {
        if (cam_key_usable && (u.set != cam.key.set || u.binding != cam.key.binding)) {
            continue;
        }
        if (u.kind == PushAddressMappingKind::kHeapPushIndex) {
            if (heap_n < kMaxPassUniforms) {
                heap_offsets[heap_n++] = static_cast<uint32_t>(&u - active_push_ubos.data());
            }
        } else if (u.kind == PushAddressMappingKind::kPushAddress) {
            if (push_n < kMaxPassUniforms) {
                push_offsets[push_n++] = static_cast<uint32_t>(&u - active_push_ubos.data());
            }
        }
    }
    const bool use_snapshot = SceneSnapshotEnabled() && cs.scene_snapshot.valid;
    const uint32_t jitter_rw = use_snapshot ? cs.scene_snapshot.render_extent.width : cs.pass_render_w;
    const uint32_t jitter_rh = use_snapshot ? cs.scene_snapshot.render_extent.height : cs.pass_render_h;
    const uint32_t jitter_dw = use_snapshot ? cs.scene_snapshot.scene_extent.width : cs.pass_display_w;
    const size_t prev_refs = cs.proj_jitter_refs.size();
    if (heap_n > 0) {
        std::array<uint32_t, kMaxPassUniforms> raw_push_offsets{};
        for (size_t i = 0; i < heap_n; ++i) {
            raw_push_offsets[i] = active_push_ubos[heap_offsets[i]].push_offset;
        }
        uint64_t heap_base = 0;
        uint64_t heap_size = 0;
        DrsHeap::ReadHeapPushOffsetsKnown(known_chs, cmd, raw_push_offsets.data(), heap_n,
                                          &heap_base, &heap_size, push_indices.data());
        if (heap_base != 0) {
            for (size_t i = 0; i < heap_n; ++i) {
                if (cs.proj_jitter_refs.size() >= probe_cap) {
                    break;
                }
                const PushAddressUboBinding& u = active_push_ubos[heap_offsets[i]];
                const uint64_t byte_off =
                    static_cast<uint64_t>(push_indices[i]) * u.heap_index_stride + u.heap_offset;
                const bool fresh_slice =
                    (heap_size == 0 || byte_off < heap_size) &&
                    InlineInsertSeenHeapSlice(cs, DrsProjJitter::SliceKey{heap_base, byte_off});
                if ((heap_size == 0 || byte_off < heap_size) &&
                    (fresh_slice || (DrsPerf::StateSyncFixR5() && need_obj_mv_probe))) {
                    DrsProjJitter::DrawUboRef ref;
                    ref.pipeline = cs.bound_graphics;
                    ref.set = u.set;
                    ref.binding = u.binding;
                    ref.is_heap_push = true;
                    ref.heap_base = heap_base;
                    ref.heap_byte_offset = byte_off;
                    ref.render_w = jitter_rw;
                    ref.render_h = jitter_rh;
                    ref.display_w = jitter_dw;
                    ref.y_flipped = cs.viewport_y_flipped;
                    ref.for_object_mv_probe = need_obj_mv_probe;
                    ref.scene_frame = cs.recorded_frame;
                    cs.proj_jitter_refs.push_back(ref);
                }
            }
        }
    }
    if (push_n > 0) {
        std::array<uint32_t, kMaxPassUniforms> raw_push_offsets{};
        std::array<uint64_t, kMaxPassUniforms> addrs{};
        for (size_t i = 0; i < push_n; ++i) {
            raw_push_offsets[i] = active_push_ubos[push_offsets[i]].push_offset;
        }
        DrsHeap::ReadPushAddressesKnown(known_chs, cmd, raw_push_offsets.data(), push_n,
                                        addrs.data());
        for (size_t i = 0; i < push_n; ++i) {
            if (cs.proj_jitter_refs.size() >= probe_cap) {
                break;
            }
            const bool fresh_addr = addrs[i] != 0 && InlineInsertSeenPushAddr(cs, addrs[i]);
            if (addrs[i] != 0 &&
                (fresh_addr || (DrsPerf::StateSyncFixR5() && need_obj_mv_probe))) {
                const PushAddressUboBinding& u = active_push_ubos[push_offsets[i]];
                DrsProjJitter::DrawUboRef ref;
                ref.pipeline = cs.bound_graphics;
                ref.set = u.set;
                ref.binding = u.binding;
                ref.is_heap_push = false;
                ref.push_addr = addrs[i];
                ref.render_w = jitter_rw;
                ref.render_h = jitter_rh;
                ref.display_w = jitter_dw;
                ref.y_flipped = cs.viewport_y_flipped;
                ref.for_object_mv_probe = need_obj_mv_probe;
                ref.scene_frame = cs.recorded_frame;
                cs.proj_jitter_refs.push_back(ref);
                if (!need_obj_mv_probe) {
                    ++cs.cam_key_probe_refs;
                }
            }
        }
    }
    if (need_obj_mv_probe || cs.proj_jitter_refs.size() >= probe_cap ||
        (DrsPerf::ProjJitterFastR4() && cs.cam_key_probe_refs >= 4u) ||
        (prev_refs == 0 && !cs.proj_jitter_refs.empty())) {
        RecomputeDrawFastState(cs);
    }
}

static void ProbeHeapDrawUbosFast(VkCommandBuffer cmd, CommandState& cs, const GlobalState& state) {
    ProbeHeapDrawUbosFastImpl(cmd, cs, state, nullptr);
}

static inline void ApplyFastDrawInPass(CommandState& cs) noexcept {
    if (DrsPerf::DrawFastR4()) {
        cs.ApplyInPassFast();
        return;
    }
    cs.current_pass_has_draws = true;
    cs.current_pass_depth_writes += cs.fast_draw_depth_inc;
    cs.current_pass_scene_color_writes += cs.fast_draw_color_inc;
    cs.current_pass_draws += cs.fast_draw_3d_inc;
    cs.saw_transparent_drs_draws |= cs.fast_draw_transparent;
    if (cs.fast_jitter_req_inc != 0) {
        cs.scene_jitter.variants_requested += cs.fast_jitter_req_inc;
        cs.scene_jitter.position_rewrite_installed += cs.fast_jitter_inst_inc;
        cs.scene_jitter.bound_and_pushed_draws += cs.fast_jitter_push_inc;
        if (cs.fast_jitter_apply) {
            cs.scene_jitter.applied_in_scene = true;
            cs.scene_jitter.applied_jitter_px[0] = cs.fast_jitter_px[0];
            cs.scene_jitter.applied_jitter_px[1] = cs.fast_jitter_px[1];
            cs.scene_jitter.applied_ndc[0] = cs.fast_jitter_ndc[0];
            cs.scene_jitter.applied_ndc[1] = cs.fast_jitter_ndc[1];
            cs.scene_jitter.applied_y_flipped = cs.fast_jitter_y_flip;
        }
    }
}

static void BeforeDrawSlow(VkCommandBuffer cmd);

void ProbeHeapDrawInlineKnownCmd(VkCommandBuffer cmd, InlineDrawState* known_cs,
                                 const DrsHeap::InlineHeapCmdState* known_chs) noexcept {
    if (__builtin_expect(known_cs == nullptr, 0)) {
        return;
    }
    CommandState& cs = *static_cast<CommandState*>(known_cs);
    ProbeHeapDrawUbosFastImpl(cmd, cs, State(), known_chs);
    if (__builtin_expect(cs.draw_fast_mode != kDrawFastSlow, 1)) {
        cs.ApplyInPassFast();
        return;
    }
    BeforeDrawSlow(cmd);
}

void BeforeDraw(VkCommandBuffer cmd) {
    if (!Active()) {
        return;
    }
    DrsProfile::Scope prof_scope{DrsProfile::kDraw};
    GlobalState& fast_state = State();
    CommandState* fast_cs = RecordingCommandStateFast(fast_state, cmd);
    if (fast_cs == nullptr) {
        return;
    }
    if (!DeviceFrameState::post_diag_any_pending.load(std::memory_order_relaxed) &&
        !Verdict::AnyVetoedFast() && !DrsProfile::ForceOff()) {
        const uint8_t mode = fast_cs->draw_fast_mode;
        if (mode == kDrawFastInPass) {
            ApplyFastDrawInPass(*fast_cs);
            return;
        }
        if (mode == kDrawFastOutsidePass) {
            return;
        }
        if (mode == kDrawFastHeapProbe) {
            ProbeHeapDrawUbosFast(cmd, *fast_cs, fast_state);
            if (fast_cs->draw_fast_mode != kDrawFastSlow) {
                ApplyFastDrawInPass(*fast_cs);
                return;
            }
        }
    }
    BeforeDrawSlow(cmd);
}

bool BeforeDrawAndCheckSkip(VkCommandBuffer cmd) {
    DrsProfile::Scope prof_scope{DrsProfile::kDraw};
    GlobalState& fast_state = State();
    CommandState* fast_cs = RecordingCommandStateFast(fast_state, cmd);
    if (fast_cs == nullptr) {
        return false;
    }
    const bool fast_skip = DrsPerf::FastActive();
    if (!DeviceFrameState::post_diag_any_pending.load(std::memory_order_relaxed) &&
        !Verdict::AnyVetoedFast() && !DrsProfile::ForceOff()) {
        const uint8_t mode = fast_cs->draw_fast_mode;
        if (mode == kDrawFastInPass) {
            ApplyFastDrawInPass(*fast_cs);
            return fast_skip ? SkipDrawFast(cmd)
                             : (DrsProfile::SkipActive() ? SkipDraw(cmd) : false);
        }
        if (mode == kDrawFastOutsidePass) {
            return fast_skip ? SkipDrawFast(cmd)
                             : (DrsProfile::SkipActive() ? SkipDraw(cmd) : false);
        }
        if (mode == kDrawFastHeapProbe) {
            ProbeHeapDrawUbosFast(cmd, *fast_cs, fast_state);
            if (fast_cs->draw_fast_mode != kDrawFastSlow) {
                ApplyFastDrawInPass(*fast_cs);
                return fast_skip ? SkipDrawFast(cmd)
                                 : (DrsProfile::SkipActive() ? SkipDraw(cmd) : false);
            }
        }
    }
    BeforeDrawSlow(cmd);
    return fast_skip ? SkipDrawFast(cmd)
                     : (DrsProfile::SkipActive() ? SkipDraw(cmd) : false);
}

static void BeforeDrawSlow(VkCommandBuffer cmd) {
    constexpr size_t kMaxPassUniforms = 32;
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
        GlobalState& state = State();
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
        if (cs == nullptr) {
            return;
        }
        if (cs->native_fs_pending) {
            cmd_guard.unlock();
            ResolveNativeFsPass(cmd, true);
            cs = LockCommandState(state, cmd, &cmd_guard, false);
            if (cs == nullptr) {
                return;
            }
        }
        if (TraceEnabled() && cs->in_pass) {
            RecordPassDrawDiag(*cs);
        }
        if (cs->in_pass && DeviceFrameState::post_diag_any_pending.load(std::memory_order_acquire) &&
            cs->device != VK_NULL_HANDLE) {
            const VkDevice diag_dev = cs->device;
            const bool cmd_upscaled = cs->upscaled_in_cmd;
            bool check_post_diag = false;
            VkDevice post_diag_dev = VK_NULL_HANDLE;
            uint64_t post_diag_frame = 0;
            Frames::FrameImage post_diag_color_src{};
            cmd_guard.unlock();
            {
                std::scoped_lock guard{state.mutex};
                DeviceFrameState& ds_diag = FrameStateForLocked(state, diag_dev);
                if (ds_diag.post_diag_pending_sample &&
                    (cmd_upscaled || ds_diag.upscaled_in_current_frame)) {
                    ds_diag.post_diag_pending_sample = false;
                    if (DeviceFrameState::post_diag_any_pending.exchange(
                            false, std::memory_order_acq_rel)) {
                        DrsPerf::InvalidateInlineFastGuard();
                    }
                    check_post_diag = true;
                    post_diag_dev = diag_dev;
                    post_diag_frame = ds_diag.current_frame;
                    post_diag_color_src = ds_diag.post_diag_color_src;
                }
            }
            if (check_post_diag) {
                std::vector<Frames::FrameImage> diag_sampled;
                std::vector<Frames::FrameImage> diag_storage;
                std::vector<Frames::FrameUniform> diag_uniforms;
                Frames::QueryBoundResources(cmd, false, &diag_sampled, &diag_storage, &diag_uniforms,
                                            nullptr, nullptr);
                Frames::FrameImage sample_img = post_diag_color_src;
                if (!diag_sampled.empty()) {
                    sample_img = diag_sampled[0];
                    for (const Frames::FrameImage& s : diag_sampled) {
                        if (s.image == post_diag_color_src.image) {
                            sample_img = s;
                            break;
                        }
                    }
                }
                uint64_t desc_hash = 0;
                float sx = 1.0f;
                float sy = 1.0f;
                DrsHeap::QueryPostTableDiag(post_diag_dev, sample_img.image, &desc_hash, &sx, &sy);
                Log("bine-shader-mods: drs_post_diag: frame=%llu first_post_sample (draw) "
                    "img=0x%llx view=0x%llx hash=0x%016llx eff_uv_scale=(%.4f,%.4f)\n",
                    static_cast<unsigned long long>(post_diag_frame),
                    HandleBits(sample_img.image), HandleBits(sample_img.view),
                    static_cast<unsigned long long>(desc_hash), static_cast<double>(sx),
                    static_cast<double>(sy));
            }
            cs = LockCommandState(state, cmd, &cmd_guard, false);
            if (cs == nullptr) {
                return;
            }
        }
        if (cs->in_pass && !cs->bound_pipe_is_ui) {
            if (cs->current_pass_depth_eligible && cs->current_pass_depth.image != VK_NULL_HANDLE &&
                !cs->bound_pipe_depth_test_off && !cs->bound_pipe_depth_write_off) {
                ++cs->current_pass_depth_writes;
            }
            if (cs->in_temporal_pass && cs->pass_is_3d_scene && !cs->current_pass_is_mrt &&
                cs->current_pass_color0.image != VK_NULL_HANDLE && !cs->bound_pipe_depth_test_off) {
                ++cs->current_pass_scene_color_writes;
            }
        }
        if (cs->in_pass && cs->in_temporal_pass && cs->bound_pipe_blend0_on &&
            cs->bound_pipe_depth_write_off && !cs->bound_pipe_is_ui) {
            cs->saw_transparent_drs_draws = true;
        }
        const bool maybe_ui_split = !DrsProfile::UiSplitOff() && cs->in_pass &&
                                    cs->in_temporal_pass && cs->bound_pipe_is_ui &&
                                    !cs->debug_skip && !cs->upscaled_in_cmd;
        if (maybe_ui_split) {
            if (!cs->in_dynamic_rendering) {
                static std::atomic<bool> logged_rp_split{false};
                if (!logged_rp_split.exchange(true, std::memory_order_relaxed)) {
                    Log("bine-shader-mods: drs_viewport: UI pass split skipped (classic render pass)\n");
                }
            } else if (cs->has_saved_rendering_info && cs->SavedColorAttachmentsSize() > 0) {
                const bool split_has_depth =
                    cs->saved_has_depth_attachment || cs->saved_has_stencil_attachment;
                bool split_has_load = false;
                const uint32_t saved_col_n = cs->SavedColorAttachmentsSize();
                const VkRenderingAttachmentInfo* saved_col_p = cs->SavedColorAttachmentsPtr();
                for (uint32_t sci = 0; sci < saved_col_n; ++sci) {
                    const VkRenderingAttachmentInfo& att = saved_col_p[sci];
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
                SplitDepthTarget split_depth{};
                if (cs->saved_has_depth_attachment &&
                    cs->saved_depth_attachment.imageView != VK_NULL_HANDLE) {
                    split_depth.image =
                        Frames::LookupView(cs->saved_depth_attachment.imageView, 0,
                                           cs->saved_depth_attachment.imageLayout);
                    split_depth.subresource =
                        Frames::LookupViewSubresource(cs->saved_depth_attachment.imageView);
                }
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
                bool split_is_native_aa = false;
                {
                    std::shared_lock<std::shared_mutex> guard{state.mutex};
                    CommandState* cs_check = LockCommandState(state, cmd, &cmd_guard, false);
                    if (cs_check != nullptr && cs_check->device != VK_NULL_HANDLE) {
                        split_is_native_aa =
                            cs_check->pass_is_native_aa ||
                            (cs_check->scene_snapshot.valid && cs_check->scene_snapshot.is_native_aa);
                        has_depth_writes_in_frame = cs_check->current_pass_depth_writes > 0;
                        if (!has_depth_writes_in_frame) {
                            for (const DepthCandidate& c : cs_check->drs_depth_candidates) {
                                if (c.depth_writes > 0) {
                                    has_depth_writes_in_frame = true;
                                    break;
                                }
                            }
                        }
                        if (!has_depth_writes_in_frame && DrsPerf::StateSyncFixR5()) {
                            for (const DepthCandidate& c : cs_check->unflushed_depth_cands) {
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
                auto reopen_shrunk_ui_pass_if_needed =
                    [&](VkDevice off_dev, const std::vector<VkImage>& off_non_drs_written,
                        bool need_reopen_dyn, VkRenderingFlags ro_flags, VkRect2D ro_area,
                        uint32_t ro_layers, uint32_t ro_view_mask,
                        std::vector<VkRenderingAttachmentInfo>& ro_colors, bool ro_has_depth,
                        VkRenderingAttachmentInfo& ro_depth, bool ro_has_stencil,
                        VkRenderingAttachmentInfo& ro_stencil) {
                        if (!DrsPerf::StateSyncFixR5()) {
                            return;
                        }
                        if (off_dev != VK_NULL_HANDLE && !off_non_drs_written.empty() &&
                            DrsHeap::HeapMode(off_dev)) {
                            DrsHeap::NoteNonDrsImageWrites(off_dev, off_non_drs_written);
                        }
                        const DeviceData& d_off = Device(cmd);
                        const PFN_vkCmdEndRendering end_off =
                            d_off.cmd_end_rendering != nullptr ? d_off.cmd_end_rendering
                                                               : d_off.cmd_end_rendering_khr;
                        const PFN_vkCmdBeginRendering begin_off =
                            d_off.cmd_begin_rendering != nullptr ? d_off.cmd_begin_rendering
                                                                 : d_off.cmd_begin_rendering_khr;
                        if (need_reopen_dyn && end_off != nullptr && begin_off != nullptr &&
                            !ro_colors.empty()) {
                            end_off(cmd);
                            if (off_dev != VK_NULL_HANDLE && DrsHeap::HeapMode(off_dev)) {
                                DrsHeap::SyncTablesToCmd(cmd, off_dev, d_off.cmd_update_buffer,
                                                         d_off.cmd_pipeline_barrier);
                                if (CommandState* cs_s = RecordingCommandStateFast(state, cmd);
                                    cs_s != nullptr) {
                                    cs_s->synced_heap_rebuild_seq = DrsHeap::TableRebuildSeq();
                                }
                            }
                            VkRenderingInfo ri{};
                            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
                            ri.flags = ro_flags;
                            ri.renderArea = ro_area;
                            ri.layerCount = ro_layers;
                            ri.viewMask = ro_view_mask;
                            ri.colorAttachmentCount = static_cast<uint32_t>(ro_colors.size());
                            ri.pColorAttachments = ro_colors.data();
                            ri.pDepthAttachment = ro_has_depth ? &ro_depth : nullptr;
                            ri.pStencilAttachment = ro_has_stencil ? &ro_stencil : nullptr;
                            begin_off(cmd, &ri);
                        }
                        AfterBeginRenderPass(cmd);
                    };
                if (!already_upscaled && !is_scene_color_candidate) {
                    VkDevice off_dev = VK_NULL_HANDLE;
                    std::vector<VkImage> off_non_drs_written;
                    bool need_reopen_dyn = false;
                    VkRenderingFlags ro_flags = 0;
                    VkRect2D ro_area{};
                    uint32_t ro_layers = 1;
                    uint32_t ro_view_mask = 0;
                    std::vector<VkRenderingAttachmentInfo> ro_colors;
                    bool ro_has_depth = false;
                    VkRenderingAttachmentInfo ro_depth{};
                    bool ro_has_stencil = false;
                    VkRenderingAttachmentInfo ro_stencil{};
                    {
                        std::scoped_lock guard{state.mutex};
                        CommandState* cs_off = LockCommandState(state, cmd, &cmd_guard, false);
                        if (cs_off != nullptr) {
                            const bool fix_r5 = DrsPerf::StateSyncFixR5();
                            cs_off->in_drs_pass = false;
                            cs_off->in_temporal_pass = false;
                            cs_off->pass_is_native_aa = false;
                            cs_off->pass_is_3d_scene = false;
                            cs_off->cached_pass_scales_ready = false;
                            cs_off->cached_pass_jitter_ready = false;
                            cs_off->vp_sc_dirty = true;
                            if (fix_r5) {
                                cs_off->pass_render_w = cs_off->pass_display_w;
                                cs_off->pass_render_h = cs_off->pass_display_h;
                                ++cs_off->pass_pipe_cache_gen;
                                cs_off->current_pipe_fast = nullptr;
                                cs_off->graphics_bound_outside_pass = true;
                            }
                            if (cs_off->drs_passes > 0) {
                                --cs_off->drs_passes;
                            }
                            for (VkImage img : cs_off->current_pass_attachments) {
                                if (img != VK_NULL_HANDLE &&
                                    img != cs_off->current_pass_depth.image) {
                                    cs_off->drs_scaled_images.erase(img);
                                    if (fix_r5) {
                                        off_non_drs_written.push_back(img);
                                    }
                                }
                            }
                            const DeviceFrameState* ds_ptr = nullptr;
                            if (cs_off->device != VK_NULL_HANDLE) {
                                off_dev = cs_off->device;
                                const auto ds_it = state.device_frames.find(cs_off->device);
                                if (ds_it != state.device_frames.end()) {
                                    ds_ptr = &ds_it->second;
                                    if (ds_it->second.drs_passes_in_frame > 0) {
                                        --ds_it->second.drs_passes_in_frame;
                                    }
                                    FramePipeline::Synthesized::SetDrsPassesInFrame(
                                        ds_it->second.drs_passes_in_frame, cs_off->device);
                                    for (VkImage img : cs_off->current_pass_attachments) {
                                        if (img != VK_NULL_HANDLE &&
                                            img != cs_off->current_pass_depth.image) {
                                            if (ds_it->second.drs_scaled_images.erase(img) > 0 &&
                                                fix_r5) {
                                                ds_it->second.synced_heap_table_img_count = 0;
                                            }
                                            ds_it->second.fullres_images.insert(img);
                                        }
                                    }
                                    const bool learn_ui_target =
                                        split_color.image != VK_NULL_HANDLE &&
                                        (!split_has_depth ||
                                         (fix_r5 && cs_off->current_pass_depth_writes == 0 &&
                                          !IsHdrFormat(static_cast<uint32_t>(split_color.format))));
                                    if (learn_ui_target) {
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
                            if (fix_r5) {
                                RefreshCommandPassFastState(ds_ptr, *cs_off);
                                const bool area_shrunk =
                                    cs_off->entered_render_area.offset.x !=
                                        cs_off->saved_render_area.offset.x ||
                                    cs_off->entered_render_area.offset.y !=
                                        cs_off->saved_render_area.offset.y ||
                                    cs_off->entered_render_area.extent.width !=
                                        cs_off->saved_render_area.extent.width ||
                                    cs_off->entered_render_area.extent.height !=
                                        cs_off->saved_render_area.extent.height;
                                if (cs_off->in_dynamic_rendering &&
                                    cs_off->has_saved_rendering_info &&
                                    cs_off->SavedColorAttachmentsSize() > 0 &&
                                    (area_shrunk || !off_non_drs_written.empty())) {
                                    need_reopen_dyn = true;
                                    ro_flags = cs_off->saved_rendering_flags &
                                               ~VK_RENDERING_SUSPENDING_BIT;
                                    ro_area = cs_off->saved_render_area;
                                    cs_off->entered_render_area = ro_area;
                                    ro_layers = cs_off->saved_layer_count;
                                    ro_view_mask = cs_off->saved_view_mask;
                                    ro_colors.assign(
                                        cs_off->SavedColorAttachmentsPtr(),
                                        cs_off->SavedColorAttachmentsPtr() +
                                            cs_off->SavedColorAttachmentsSize());
                                    if (!at_draw_zero) {
                                        for (VkRenderingAttachmentInfo& att : ro_colors) {
                                            if (att.imageView != VK_NULL_HANDLE) {
                                                att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                                            }
                                        }
                                    }
                                    ro_has_depth = cs_off->saved_has_depth_attachment;
                                    if (ro_has_depth) {
                                        ro_depth = cs_off->saved_depth_attachment;
                                        if (!at_draw_zero) {
                                            ro_depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                                        }
                                    }
                                    ro_has_stencil = cs_off->saved_has_stencil_attachment;
                                    if (ro_has_stencil) {
                                        ro_stencil = cs_off->saved_stencil_attachment;
                                        if (!at_draw_zero) {
                                            ro_stencil.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                                        }
                                    }
                                }
                            }
                        }
                        if (cmd_guard.owns_lock()) {
                            cmd_guard.unlock();
                        }
                    }
                    reopen_shrunk_ui_pass_if_needed(
                        off_dev, off_non_drs_written, need_reopen_dyn, ro_flags, ro_area,
                        ro_layers, ro_view_mask, ro_colors, ro_has_depth, ro_depth, ro_has_stencil,
                        ro_stencil);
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
                           (!has_depth_writes_in_frame ||
                            (!split_color_was_shrunk && !split_is_native_aa))) {
                    if (!has_depth_writes_in_frame) {
                        VkDevice off_dev = VK_NULL_HANDLE;
                        std::vector<VkImage> off_non_drs_written;
                        bool need_reopen_dyn = false;
                        VkRenderingFlags ro_flags = 0;
                        VkRect2D ro_area{};
                        uint32_t ro_layers = 1;
                        uint32_t ro_view_mask = 0;
                        std::vector<VkRenderingAttachmentInfo> ro_colors;
                        bool ro_has_depth = false;
                        VkRenderingAttachmentInfo ro_depth{};
                        bool ro_has_stencil = false;
                        VkRenderingAttachmentInfo ro_stencil{};
                        {
                            std::scoped_lock guard{state.mutex};
                            CommandState* cs_off = LockCommandState(state, cmd, &cmd_guard, false);
                            if (cs_off != nullptr) {
                                const bool fix_r5 = DrsPerf::StateSyncFixR5();
                                cs_off->in_drs_pass = false;
                                cs_off->in_temporal_pass = false;
                                cs_off->pass_is_native_aa = false;
                                cs_off->pass_is_3d_scene = false;
                                cs_off->cached_pass_scales_ready = false;
                                cs_off->cached_pass_jitter_ready = false;
                                cs_off->vp_sc_dirty = true;
                                if (fix_r5) {
                                    cs_off->pass_render_w = cs_off->pass_display_w;
                                    cs_off->pass_render_h = cs_off->pass_display_h;
                                    ++cs_off->pass_pipe_cache_gen;
                                    cs_off->current_pipe_fast = nullptr;
                                    cs_off->graphics_bound_outside_pass = true;
                                    for (VkImage img : cs_off->current_pass_attachments) {
                                        if (img != VK_NULL_HANDLE &&
                                            img != cs_off->current_pass_depth.image) {
                                            cs_off->drs_scaled_images.erase(img);
                                            off_non_drs_written.push_back(img);
                                        }
                                    }
                                }
                                if (cs_off->drs_passes > 0) {
                                    --cs_off->drs_passes;
                                }
                                const DeviceFrameState* ds_ptr = nullptr;
                                if (cs_off->device != VK_NULL_HANDLE) {
                                    off_dev = cs_off->device;
                                    const auto ds_it = state.device_frames.find(cs_off->device);
                                    if (ds_it != state.device_frames.end()) {
                                        ds_ptr = &ds_it->second;
                                        if (ds_it->second.drs_passes_in_frame > 0) {
                                            --ds_it->second.drs_passes_in_frame;
                                        }
                                        FramePipeline::Synthesized::SetDrsPassesInFrame(
                                            ds_it->second.drs_passes_in_frame, cs_off->device);
                                        if (fix_r5) {
                                            for (VkImage img : off_non_drs_written) {
                                                if (ds_it->second.drs_scaled_images.erase(img) >
                                                    0) {
                                                    ds_it->second.synced_heap_table_img_count = 0;
                                                }
                                                ds_it->second.fullres_images.insert(img);
                                            }
                                        }
                                    }
                                }
                                if (fix_r5) {
                                    RefreshCommandPassFastState(ds_ptr, *cs_off);
                                    const bool area_shrunk =
                                        cs_off->entered_render_area.offset.x !=
                                            cs_off->saved_render_area.offset.x ||
                                        cs_off->entered_render_area.offset.y !=
                                            cs_off->saved_render_area.offset.y ||
                                        cs_off->entered_render_area.extent.width !=
                                            cs_off->saved_render_area.extent.width ||
                                        cs_off->entered_render_area.extent.height !=
                                            cs_off->saved_render_area.extent.height;
                                    if (cs_off->in_dynamic_rendering &&
                                        cs_off->has_saved_rendering_info &&
                                        cs_off->SavedColorAttachmentsSize() > 0 &&
                                        (area_shrunk || !off_non_drs_written.empty())) {
                                        need_reopen_dyn = true;
                                        ro_flags = cs_off->saved_rendering_flags &
                                                   ~VK_RENDERING_SUSPENDING_BIT;
                                        ro_area = cs_off->saved_render_area;
                                        cs_off->entered_render_area = ro_area;
                                        ro_layers = cs_off->saved_layer_count;
                                        ro_view_mask = cs_off->saved_view_mask;
                                        ro_colors.assign(
                                            cs_off->SavedColorAttachmentsPtr(),
                                            cs_off->SavedColorAttachmentsPtr() +
                                                cs_off->SavedColorAttachmentsSize());
                                        if (!at_draw_zero) {
                                            for (VkRenderingAttachmentInfo& att : ro_colors) {
                                                if (att.imageView != VK_NULL_HANDLE) {
                                                    att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                                                }
                                            }
                                        }
                                        ro_has_depth = cs_off->saved_has_depth_attachment;
                                        if (ro_has_depth) {
                                            ro_depth = cs_off->saved_depth_attachment;
                                            if (!at_draw_zero) {
                                                ro_depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                                            }
                                        }
                                        ro_has_stencil = cs_off->saved_has_stencil_attachment;
                                        if (ro_has_stencil) {
                                            ro_stencil = cs_off->saved_stencil_attachment;
                                            if (!at_draw_zero) {
                                                ro_stencil.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                                            }
                                        }
                                    }
                                }
                            }
                            if (cmd_guard.owns_lock()) {
                                cmd_guard.unlock();
                            }
                        }
                        reopen_shrunk_ui_pass_if_needed(
                            off_dev, off_non_drs_written, need_reopen_dyn, ro_flags, ro_area,
                            ro_layers, ro_view_mask, ro_colors, ro_has_depth, ro_depth,
                            ro_has_stencil, ro_stencil);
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
                        if (!at_draw_zero) {
                            std::scoped_lock guard{state.mutex};
                            CommandState* cs_pre = LockCommandState(state, cmd, &cmd_guard, false);
                            if (cs_pre != nullptr && cs_pre->device != VK_NULL_HANDLE &&
                                cs_pre->scene_jitter.applied_in_scene) {
                                DeviceFrameState& ds_pre =
                                    FrameStateForLocked(state, cs_pre->device);
                                MergeSceneJitterTelemetry(&ds_pre.scene_jitter,
                                                          cs_pre->scene_jitter);
                            }
                            if (cmd_guard.owns_lock()) {
                                cmd_guard.unlock();
                            }
                        }
                        bool depth_blitted = false;
                        if (split_at_clear_draw0) {
                            if (has_prior_scene_color && has_depth_writes_in_frame) {
                                TryRunSynthesizedUpscalerBeforeUi(cmd, false, nullptr);
                            }
                        } else {
                            TryRunSynthesizedUpscalerBeforeUi(
                                cmd, split_has_depth && !split_is_native_aa, &split_color,
                                split_depth.image.image != VK_NULL_HANDLE ? &split_depth
                                                                          : nullptr,
                                &depth_blitted);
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
                                rebegin_full_res =
                                    split_at_clear_draw0 || upscaled_now || split_is_native_aa;
                                if (rebegin_full_res) {
                                    cs_after->in_drs_pass = false;
                                    cs_after->in_temporal_pass = false;
                                    cs_after->pass_is_native_aa = false;
                                    cs_after->cached_pass_scales_ready = false;
                                    cs_after->cached_pass_jitter_ready = false;
                                    if (split_is_native_aa) {
                                        cs_after->upscaled_in_cmd = true;
                                    }
                                    if (DrsPerf::StateSyncFixR5()) {
                                        cs_after->pass_is_3d_scene = false;
                                        cs_after->pass_render_w = cs_after->pass_display_w;
                                        cs_after->pass_render_h = cs_after->pass_display_h;
                                        cs_after->entered_render_area =
                                            cs_after->saved_render_area;
                                        ++cs_after->pass_pipe_cache_gen;
                                        cs_after->current_pipe_fast = nullptr;
                                        cs_after->ds_upscaled_in_frame_cached =
                                            cs_after->upscaled_in_cmd || upscaled_now;
                                        RefreshCommandPassFastState(
                                            ds_it != state.device_frames.end() ? &ds_it->second
                                                                               : nullptr,
                                            *cs_after);
                                    }
                                    cs_after->vp_sc_dirty = true;
                                    cs_after->graphics_bound_outside_pass = true;
                                    dev_for_heap = cs_after->device;
                                    if (DrsHeap::HeapMode(dev_for_heap) &&
                                        DrsCbvCensus::IsCapturing(dev_for_heap, eff_frame)) {
                                        DrsCbvCensus::PassCapture split_cap;
                                        split_cap.is_compute = false;
                                        split_cap.width = cs_after->saved_render_area.extent.width;
                                        split_cap.height = cs_after->saved_render_area.extent.height;
                                        split_cap.flags = DrsCbvCensus::kFlagUiSplit;
                                        cs_after->census_passes.push_back(std::move(split_cap));
                                    }
                                    if (!split_is_native_aa) {
                                        if (split_at_clear_draw0) {
                                            for (VkImage img : cs_after->current_pass_attachments) {
                                                if (img != VK_NULL_HANDLE) {
                                                    non_drs_written.push_back(img);
                                                }
                                            }
                                        } else {
                                            if (split_color.image != VK_NULL_HANDLE) {
                                                cs_after->drs_scaled_images.erase(split_color.image);
                                            }
                                            if (depth_blitted &&
                                                split_depth.image.image != VK_NULL_HANDLE) {
                                                cs_after->drs_scaled_images.erase(
                                                    split_depth.image.image);
                                                split_upscaled_attachments.push_back(
                                                    split_depth.image.image);
                                            }
                                        }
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
                                            cs_after->had_temporal_scene = false;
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
                                                if (ds_it->second.had_drs_scene_in_frame) {
                                                    state.frame_state_epoch.fetch_add(
                                                        1, std::memory_order_acq_rel);
                                                }
                                                ds_it->second.had_drs_scene_in_frame = false;
                                                ds_it->second.had_temporal_scene_in_frame = false;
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
                                r_colors.assign(
                                    cs_after->SavedColorAttachmentsPtr(),
                                    cs_after->SavedColorAttachmentsPtr() +
                                        cs_after->SavedColorAttachmentsSize());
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
                            DrsHeap::SyncTablesToCmd(cmd, dev_for_heap, d.cmd_update_buffer,
                                                     d.cmd_pipeline_barrier);
                            if (DrsPerf::StateSyncFixR5()) {
                                if (CommandState* cs_s = RecordingCommandStateFast(state, cmd);
                                    cs_s != nullptr) {
                                    cs_s->synced_heap_rebuild_seq = DrsHeap::TableRebuildSeq();
                                }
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
        if (cs->in_temporal_pass && cs->pass_is_3d_scene) {
            ++cs->current_pass_draws;
        }
        if (!heap_mode && cs->bound_graphics != VK_NULL_HANDLE) {
            if (cs->in_temporal_pass && cs->pass_is_3d_scene && !cs->captured_pass_uniforms) {
                need_uniforms = true;
            }
            if (cs->in_drs_pass) {
                if (cs->bound_pipe_has_sampled_images && cs->has_samplable_drs_images) {
                    need_sampled = !cs->mask_cache_valid ||
                                   cs->mask_cache_pipeline != cs->bound_graphics ||
                                   cs->mask_cache_generation != cs->descriptor_generation;
                }
            } else if (!cs->pass_is_native_aa && !cs->bound_pipe_skip_non_drs &&
                       cs->bound_pipe_has_sampled_images &&
                       (cs->had_drs_scene || cs->ds_had_drs_scene_cached)) {
                need_sampled = !cs->mask_cache_valid ||
                               cs->mask_cache_pipeline != cs->bound_graphics ||
                               cs->mask_cache_generation != cs->descriptor_generation;
            }
        } else if (heap_mode && cs->bound_graphics != VK_NULL_HANDLE &&
                   cs->in_temporal_pass && cs->pass_is_3d_scene && !cs->captured_pass_uniforms &&
                   cs->bound_pipe_has_push_ubos &&
                   !(DrsPerf::HeapFast() && cs->cached_have_heap_camera &&
                     !DrsCbvCensus::IsCapturingFast())) {
            need_heap_uniforms = true;
            heap_uniform_dev = cs->device;
            heap_uniform_pipe = cs->bound_graphics;
        }
        const bool need_obj_mv_probe =
            heap_mode && ObjectMvEnabled() && cs->in_temporal_pass && cs->pass_is_3d_scene &&
            !cs->bound_pipe_depth_write_off && !cs->bound_pipe_depth_test_off &&
            !cs->bound_pipe_is_ui && !cs->bound_pipe_skip_non_drs &&
            cs->bound_graphics != VK_NULL_HANDLE &&
            ((!InlineHasObjMvPipe(*cs, HandleToU64(cs->bound_graphics)) &&
              !DrsProjJitter::IsObjectMvProbed(cs->device, cs->bound_graphics)) ||
             (DrsProjJitter::KinematicHistoryEnabled() &&
              DrsProjJitter::NeedsKinematicHistoryFeed(cs->device, cs->bound_graphics)));
        const bool camera_only_mode =
            !FramePipeline::Synthesized::ProjectionCpuJitterInjection();
        const DrsProjJitter::CameraProbeHint& cam = cs->proj_jitter_camera;
        const bool key_filter_enabled =
            !FramePipeline::Synthesized::ProjectionCpuJitterInjection() && !need_obj_mv_probe;
        const bool cam_key_usable = key_filter_enabled && cam.key_fresh && cam.key.valid;
        const bool cam_pipeline_matches =
            !cam_key_usable || HandleToU64(cs->bound_graphics) == cam.key.pipeline;
        const bool record_proj_ubos =
            FramePipeline::Synthesized::ProjectionCpuJitterInjection() ||
            !cs->pass_is_3d_scene || cs->bound_pipe_depth_test_off || need_obj_mv_probe ||
            (cam_key_usable ? cam_pipeline_matches : !cam.found_this_frame);
        const uint32_t probe_cap =
            (camera_only_mode && !need_obj_mv_probe) ? DrsProjJitter::kMaxCameraProbeRefs
                                                     : UINT32_MAX;
        const std::vector<PushAddressUboBinding>& active_push_ubos =
            (cs->bound_pipe_push_ubos_ptr != nullptr &&
             cs->bound_pipe_epoch == state.pipe_epoch.load(std::memory_order_acquire))
                ? *cs->bound_pipe_push_ubos_ptr
                : cs->bound_pipe_push_ubos;
        if (heap_mode && record_proj_ubos &&
            (!(camera_only_mode && cam.found_this_frame) || need_obj_mv_probe) &&
            (!(cam_key_usable && !cam_pipeline_matches) || need_obj_mv_probe) &&
            !DrsProfile::ForceOff() &&
            cs->in_temporal_pass && cs->bound_graphics != VK_NULL_HANDLE &&
            !active_push_ubos.empty() && cs->pass_render_w != 0 &&
            cs->pass_render_h != 0 && cs->pass_display_w != 0) {
            if (need_obj_mv_probe) {
                if (!DrsPerf::StateSyncFixR5()) {
                    InlineInsertObjMvPipe(*cs, HandleToU64(cs->bound_graphics));
                } else if (!cs->bound_pipe_needs_kinematic &&
                           InlineRecordObjMvPipeDraw(*cs, HandleToU64(cs->bound_graphics))) {
                    cs->bound_pipe_probed_in_cb = true;
                }
            }
            std::array<uint32_t, kMaxPassUniforms> heap_offsets{};
            std::array<uint32_t, kMaxPassUniforms> push_offsets{};
            std::array<uint32_t, kMaxPassUniforms> push_indices{};
            size_t heap_n = 0;
            size_t push_n = 0;
            for (const PushAddressUboBinding& u : active_push_ubos) {
                if (cam_key_usable && (u.set != cam.key.set || u.binding != cam.key.binding)) {
                    continue;
                }
                if (u.kind == PushAddressMappingKind::kHeapPushIndex) {
                    if (heap_n < kMaxPassUniforms) {
                        heap_offsets[heap_n++] = static_cast<uint32_t>(&u - active_push_ubos.data());
                    }
                } else if (u.kind == PushAddressMappingKind::kPushAddress) {
                    if (push_n < kMaxPassUniforms) {
                        push_offsets[push_n++] = static_cast<uint32_t>(&u - active_push_ubos.data());
                    }
                }
            }
            const bool use_snapshot = SceneSnapshotEnabled() && cs->scene_snapshot.valid;
            const uint32_t jitter_rw = use_snapshot ? cs->scene_snapshot.render_extent.width
                                                    : cs->pass_render_w;
            const uint32_t jitter_rh = use_snapshot ? cs->scene_snapshot.render_extent.height
                                                    : cs->pass_render_h;
            const uint32_t jitter_dw = use_snapshot ? cs->scene_snapshot.scene_extent.width
                                                    : cs->pass_display_w;
            if (heap_n > 0) {
                std::array<uint32_t, kMaxPassUniforms> raw_push_offsets{};
                for (size_t i = 0; i < heap_n; ++i) {
                    raw_push_offsets[i] = active_push_ubos[heap_offsets[i]].push_offset;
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
                        const PushAddressUboBinding& u = active_push_ubos[heap_offsets[i]];
                        const uint64_t byte_off =
                            static_cast<uint64_t>(push_indices[i]) * u.heap_index_stride +
                            u.heap_offset;
                        if (heap_size == 0 || byte_off < heap_size) {
                            const bool fresh_slice = InlineInsertSeenHeapSlice(
                                *cs, DrsProjJitter::SliceKey{heap_base, byte_off});
                            if (fresh_slice ||
                                (DrsPerf::StateSyncFixR5() && need_obj_mv_probe)) {
                                DrsProjJitter::DrawUboRef ref;
                                ref.pipeline = cs->bound_graphics;
                                ref.set = u.set;
                                ref.binding = u.binding;
                                ref.is_heap_push = true;
                                ref.heap_base = heap_base;
                                ref.heap_byte_offset = byte_off;
                                ref.render_w = jitter_rw;
                                ref.render_h = jitter_rh;
                                ref.display_w = jitter_dw;
                                ref.y_flipped = cs->viewport_y_flipped;
                                ref.for_object_mv_probe = need_obj_mv_probe;
                                ref.scene_frame = cs->recorded_frame;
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
                    raw_push_offsets[i] = active_push_ubos[push_offsets[i]].push_offset;
                }
                DrsHeap::ReadPushAddresses(cmd, raw_push_offsets.data(), push_n, addrs.data());
                for (size_t i = 0; i < push_n; ++i) {
                    if (cs->proj_jitter_refs.size() >= probe_cap) {
                        break;
                    }
                    const bool fresh_addr =
                        addrs[i] != 0 && InlineInsertSeenPushAddr(*cs, addrs[i]);
                    if (addrs[i] != 0 &&
                        (fresh_addr || (DrsPerf::StateSyncFixR5() && need_obj_mv_probe))) {
                        const PushAddressUboBinding& u = active_push_ubos[push_offsets[i]];
                        DrsProjJitter::DrawUboRef ref;
                        ref.pipeline = cs->bound_graphics;
                        ref.set = u.set;
                        ref.binding = u.binding;
                        ref.is_heap_push = false;
                        ref.push_addr = addrs[i];
                        ref.render_w = jitter_rw;
                        ref.render_h = jitter_rh;
                        ref.display_w = jitter_dw;
                        ref.y_flipped = cs->viewport_y_flipped;
                        ref.for_object_mv_probe = need_obj_mv_probe;
                        ref.scene_frame = cs->recorded_frame;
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

    auto resolve_vp_y_fast = [&](GlobalState& st, const CommandState& c) -> bool {
        if (c.viewport_y_known) {
            return c.viewport_y_flipped;
        }
        if (c.current_pipe_fast != nullptr && c.current_pipe_fast->app_pipe == c.bound_graphics &&
            c.current_pipe_fast->pipe_epoch == st.pipe_epoch.load(std::memory_order_acquire) &&
            c.current_pipe_fast->has_static_vp0) {
            return c.current_pipe_fast->static_vp0_neg_h;
        }
        std::shared_lock state_guard{st.mutex};
        const VkDevice dev = c.device != VK_NULL_HANDLE ? c.device : Device(cmd).device;
        const auto ds_it =
            dev != VK_NULL_HANDLE ? st.device_frames.find(dev) : st.device_frames.end();
        const DeviceFrameState* ds = ds_it != st.device_frames.end() ? &ds_it->second : nullptr;
        return ResolveCommandViewportYFlippedLocked(st, c, ds);
    };
    auto record_3d_draw_jitter_telemetry_for = [&](GlobalState& st, CommandState* cs) {
        if (cs == nullptr || !cs->in_pass || !cs->in_temporal_pass || !cs->pass_is_3d_scene ||
            cs->bound_pipe_is_ui || cs->bound_pipe_depth_test_off || cs->debug_skip ||
            DrsProfile::ForceOff()) {
            return;
        }
        const uint32_t rw = (cs->scene_snapshot.valid && cs->scene_snapshot.render_extent.width != 0)
                                ? cs->scene_snapshot.render_extent.width
                                : cs->pass_render_w;
        const uint32_t rh = (cs->scene_snapshot.valid && cs->scene_snapshot.render_extent.height != 0)
                                ? cs->scene_snapshot.render_extent.height
                                : cs->pass_render_h;
        const uint32_t dw = (cs->scene_snapshot.valid && cs->scene_snapshot.scene_extent.width != 0)
                                ? cs->scene_snapshot.scene_extent.width
                                : cs->pass_display_w;
        if (rw == 0 || rh == 0 || dw == 0) {
            return;
        }
        if (FramePipeline::Synthesized::ConfiguredProjectionVsJitter()) {
            ++cs->scene_jitter.variants_requested;
            if (cs->active_hw_has_vs_jitter) {
                ++cs->scene_jitter.position_rewrite_installed;
                bool push_active = false;
                float push_jx = 0.0f;
                float push_jy = 0.0f;
                if (!cs->jitter_suppressed &&
                    DrsHeap::GetCommandLayerJitterPush(cmd, &push_active, &push_jx, &push_jy) &&
                    push_active &&
                    (std::fabs(push_jx) > 1e-8f || std::fabs(push_jy) > 1e-8f)) {
                    const bool y_flip = resolve_vp_y_fast(st, *cs);
                    ++cs->scene_jitter.bound_and_pushed_draws;
                    cs->scene_jitter.applied_in_scene = true;
                    cs->scene_jitter.applied_jitter_px[0] = 0.5f * push_jx * static_cast<float>(rw);
                    cs->scene_jitter.applied_jitter_px[1] =
                        (y_flip ? -0.5f : 0.5f) * push_jy * static_cast<float>(rh);
                    cs->scene_jitter.applied_ndc[0] = push_jx;
                    cs->scene_jitter.applied_ndc[1] = push_jy;
                    cs->scene_jitter.applied_y_flipped = y_flip;
                }
            }
        } else if (FramePipeline::Synthesized::ViewportJitterInjection()) {
            ++cs->scene_jitter.variants_requested;
            if (cs->in_drs_pass && cs->viewport_jitter_applied && !cs->jitter_suppressed) {
                ++cs->scene_jitter.position_rewrite_installed;
                ++cs->scene_jitter.bound_and_pushed_draws;
                float jpx[2] = {0.0f, 0.0f};
                if (cs->scene_snapshot.valid) {
                    jpx[0] = cs->scene_snapshot.cur_jitter[0];
                    jpx[1] = cs->scene_snapshot.cur_jitter[1];
                } else {
                    const uint32_t ph = FramePipeline::Synthesized::JitterPhases(rw, dw);
                    const uint64_t jf = cs->recorded_jitter_frame;
                    float prev_j[2] = {0.0f, 0.0f};
                    FramePipeline::Synthesized::JitterPixels(jf, ph, jpx, prev_j);
                }
                if (std::fabs(jpx[0]) > 1e-8f || std::fabs(jpx[1]) > 1e-8f) {
                    cs->scene_jitter.applied_in_scene = true;
                    cs->scene_jitter.applied_jitter_px[0] = jpx[0];
                    cs->scene_jitter.applied_jitter_px[1] = jpx[1];
                    cs->scene_jitter.applied_y_flipped = resolve_vp_y_fast(st, *cs);
                }
            }
        } else if (FramePipeline::Synthesized::ProjectionCpuJitterInjection() &&
                   !DrsProfile::JitterCbvOff()) {
            ++cs->scene_jitter.variants_requested;
            if (!cs->jitter_suppressed && !cs->proj_jitter_refs.empty()) {
                ++cs->scene_jitter.position_rewrite_installed;
                ++cs->scene_jitter.bound_and_pushed_draws;
                float jpx[2] = {0.0f, 0.0f};
                if (cs->scene_snapshot.valid) {
                    jpx[0] = cs->scene_snapshot.cur_jitter[0];
                    jpx[1] = cs->scene_snapshot.cur_jitter[1];
                } else {
                    const uint32_t ph = FramePipeline::Synthesized::JitterPhases(rw, dw);
                    const uint64_t jf = cs->recorded_jitter_frame;
                    float prev_j[2] = {0.0f, 0.0f};
                    FramePipeline::Synthesized::JitterPixels(jf, ph, jpx, prev_j);
                }
                if (std::fabs(jpx[0]) > 1e-8f || std::fabs(jpx[1]) > 1e-8f) {
                    cs->scene_jitter.applied_in_scene = true;
                    cs->scene_jitter.applied_jitter_px[0] = jpx[0];
                    cs->scene_jitter.applied_jitter_px[1] = jpx[1];
                    cs->scene_jitter.applied_y_flipped = resolve_vp_y_fast(st, *cs);
                }
            }
        }
    };
    auto record_3d_draw_jitter_telemetry = [&]() {
        GlobalState& st = State();
        record_3d_draw_jitter_telemetry_for(st, RecordingCommandStateFast(st, cmd));
    };

    if (!need_uniforms && !need_sampled && !need_heap_uniforms && !need_census_ubos) {
        if (apply_vp_sc) {
            ApplyActiveViewportScissor(cmd);
        }
        record_3d_draw_jitter_telemetry();
        if (CommandState* fcs = RecordingCommandStateFast(State(), cmd)) {
            RecomputeDrawFastState(*fcs);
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
            if (cs->in_temporal_pass && cs->pass_is_3d_scene) {
                cs->attempted_pass_uniforms_pipe = cs->bound_graphics;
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
                const auto pit = state.graphics_pipelines.find(cs->bound_graphics);
                if (variant != cs->active_hw_graphics) {
                    cs->active_hw_graphics = variant;
                    cs->active_hw_has_vs_jitter =
                        pit != state.graphics_pipelines.end() &&
                        pit->second.HasVsJitterVariant(variant);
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
                    cs->active_hw_has_vs_jitter = pit->second.HasVsJitterVariant(desired);
                    if (!has_dyn_vp_sc) {
                        cs->vp_sc_dirty = true;
                    }
                    rebind = desired;
                }
            } else if (!cs->in_drs_pass && !cs->pass_is_native_aa &&
                       pit != state.graphics_pipelines.end() &&
                       cs->active_hw_graphics != pit->second.original &&
                       pit->second.original != VK_NULL_HANDLE) {
                cs->active_hw_graphics = pit->second.original;
                cs->active_hw_has_vs_jitter = false;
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
    record_3d_draw_jitter_telemetry();
    if (CommandState* fcs = RecordingCommandStateFast(State(), cmd)) {
        RecomputeDrawFastState(*fcs);
    }
}

bool AdjustDispatch(VkCommandBuffer cmd, uint32_t* group_x, uint32_t* group_y,
                    uint32_t* group_z) {
    return AdjustDispatchFast(cmd, group_x, group_y, group_z, nullptr);
}

bool AdjustDispatchFast(VkCommandBuffer cmd, uint32_t* group_x, uint32_t* group_y,
                        uint32_t* group_z, bool* out_need_restore) {
    DrsProfile::Scope prof_scope{DrsProfile::kDispatch};
    if (!Active() || group_x == nullptr || group_y == nullptr) {
        if (out_need_restore != nullptr) {
            *out_need_restore = false;
        }
        return false;
    }
    CommandState* fcs = RecordingCommandStateFast(State(), cmd);
    return AdjustDispatchKnownCmd(cmd, static_cast<InlineDrawState*>(fcs), group_x, group_y,
                                  group_z, out_need_restore, nullptr);
}

void EnsureAppComputeForIndirect(VkCommandBuffer cmd, InlineDrawState* known_cs,
                                 const DeviceData* known_dev) {
    if (!DrsPerf::DispatchFastR5() || !Active() || cmd == VK_NULL_HANDLE) {
        return;
    }
    CommandState* cs =
        known_cs != nullptr ? static_cast<CommandState*>(known_cs)
                            : RecordingCommandStateFast(State(), cmd);
    if (cs == nullptr || cs->bound_compute == VK_NULL_HANDLE ||
        cs->active_hw_compute == cs->bound_compute) {
        return;
    }
    const DeviceData& d = known_dev != nullptr ? *known_dev : Device(cmd);
    if (d.cmd_bind_pipeline != nullptr) {
        d.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cs->bound_compute);
    }
    cs->active_hw_compute = cs->bound_compute;
    cs->compute_variant_bound = false;
}

bool AdjustDispatchKnownCmd(VkCommandBuffer cmd, InlineDrawState* known_cs, uint32_t* group_x,
                            uint32_t* group_y, uint32_t* /*group_z*/, bool* out_need_restore,
                            const DeviceData* known_dev) {
    if (out_need_restore != nullptr) {
        *out_need_restore = false;
    }
    if (__builtin_expect(group_x == nullptr || group_y == nullptr, 0)) {
        return false;
    }
    const bool disp_r4 = DrsPerf::DispatchFastR4();
    const bool disp_r5 = DrsPerf::DispatchFastR5();
    auto ensure_app_comp = [&](CommandState* cs_p) {
        if (disp_r5 && cs_p != nullptr && cs_p->bound_compute != VK_NULL_HANDLE &&
            cs_p->active_hw_compute != cs_p->bound_compute) {
            const DeviceData& d = known_dev != nullptr ? *known_dev : Device(cmd);
            if (d.cmd_bind_pipeline != nullptr) {
                d.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cs_p->bound_compute);
            }
            cs_p->active_hw_compute = cs_p->bound_compute;
            cs_p->compute_variant_bound = false;
        }
    };
    {
        GlobalState& fstate = State();
        CommandState* fcs = static_cast<CommandState*>(known_cs);
        if (disp_r4 && fcs != nullptr && fcs->recorded_frame == 0 &&
            fcs->began_device_frame != 0 && !fcs->began_after_swapchain &&
            fcs->began_present_epoch == fstate.present_epoch.load(std::memory_order_acquire) &&
            fcs->began_frame_state_epoch ==
                fstate.frame_state_epoch.load(std::memory_order_acquire)) {
            fcs->recorded_frame = fcs->began_device_frame;
        }
        if (fcs != nullptr && fcs->cached_heap_mode && fcs->device != VK_NULL_HANDLE &&
            fcs->recorded_frame != 0 && !fcs->began_after_swapchain &&
            fcs->pending_persistent_image == VK_NULL_HANDLE &&
            fcs->synced_destroy_seq == fstate.destroy_seq.load(std::memory_order_acquire) &&
            !DeviceFrameState::post_diag_any_pending.load(std::memory_order_relaxed) &&
            !Verdict::AnyVetoedFast() && !DrsProfile::ForceOff() &&
            !DrsCbvCensus::IsCapturingFast() && !TraceEnabled()) {
            if (fcs->in_pass || (!DrsPerf::StateSyncFixR5() && fcs->upscaled_in_cmd)) {
                ensure_app_comp(fcs);
                return false;
            }
            const bool already_upscaled = fcs->upscaled_in_cmd || fcs->ds_upscaled_in_frame_cached;
            const bool had_drs_scene = fcs->had_drs_scene || fcs->ds_had_drs_scene_cached;
            const uint32_t base_display_w = fcs->cached_base_display_w;
            const uint32_t base_display_h = fcs->cached_base_display_h;
            const uint32_t eff_scene_w = fcs->scene_display_w;
            const uint32_t eff_scene_h = fcs->scene_display_h;
            const uint32_t display_w = eff_scene_w != 0 ? eff_scene_w : base_display_w;
            const uint32_t display_h = eff_scene_h != 0 ? eff_scene_h : base_display_h;
            const uint32_t render_w =
                eff_scene_w != 0
                    ? FramePipeline::Synthesized::ScaledEven(display_w, fcs->cached_scale_x)
                    : fcs->cached_base_render_w;
            const uint32_t render_h =
                eff_scene_h != 0
                    ? FramePipeline::Synthesized::ScaledEven(display_h, fcs->cached_scale_y)
                    : fcs->cached_base_render_h;
            if (display_w == 0 || display_h == 0 ||
                (render_w >= display_w && render_h >= display_h)) {
                fcs->had_pass_or_dispatch = true;
                ensure_app_comp(fcs);
                return false;
            }
            if (fcs->bound_compute == VK_NULL_HANDLE) {
                fcs->had_pass_or_dispatch = true;
                return false;
            }
            const uint64_t cur_pipe_ep = fstate.pipe_epoch.load(std::memory_order_acquire);
            bool have_cslot = false;
            bool c_known = false;
            bool c_is_heap = false;
            bool c_has_sampled = false;
            bool c_var_attempted = false;
            bool c_post_attempted = false;
            uint32_t lx = 0;
            uint32_t ly = 0;
            VkPipeline c_var = VK_NULL_HANDLE;
            VkPipeline c_post_var = VK_NULL_HANDLE;
            if (disp_r4 && fcs->cached_comp_app_pipe == fcs->bound_compute &&
                fcs->cached_comp_pipe_epoch == cur_pipe_ep) {
                have_cslot = true;
                c_known = fcs->cached_comp_known;
                c_is_heap = fcs->cached_comp_is_heap;
                c_has_sampled = fcs->cached_comp_has_sampled;
                c_var_attempted = fcs->cached_comp_var_attempted;
                c_post_attempted = fcs->cached_comp_post_attempted;
                lx = fcs->cached_comp_local_x;
                ly = fcs->cached_comp_local_y;
                c_var = fcs->cached_comp_heap_var;
                c_post_var = fcs->cached_comp_heap_post_var;
            } else {
                TlsPipeCache* tcache = GetTlsPipeCache();
                TlsComputePipeSlot* cbucket = tcache->comp[CompPipeBucket(fcs->bound_compute)];
                const int cways = disp_r4 ? static_cast<int>(TlsPipeCache::kCompWays) : 2;
                for (int w = 0; w < cways; ++w) {
                    if (cbucket[w].pipe_epoch == cur_pipe_ep &&
                        cbucket[w].app_pipe == fcs->bound_compute) {
                        have_cslot = true;
                        c_known = cbucket[w].known;
                        c_is_heap = cbucket[w].is_descriptor_heap;
                        c_has_sampled = cbucket[w].has_sampled_image_bindings;
                        c_var_attempted = cbucket[w].heap_variant_attempted;
                        c_post_attempted = cbucket[w].heap_post_attempted;
                        lx = cbucket[w].local_x;
                        ly = cbucket[w].local_y;
                        c_var = cbucket[w].heap_variant;
                        c_post_var = cbucket[w].heap_post_variant;
                        if (disp_r4) {
                            fcs->cached_comp_app_pipe = fcs->bound_compute;
                            fcs->cached_comp_pipe_epoch = cur_pipe_ep;
                            fcs->cached_comp_known = c_known;
                            fcs->cached_comp_is_heap = c_is_heap;
                            fcs->cached_comp_has_sampled = c_has_sampled;
                            fcs->cached_comp_var_attempted = c_var_attempted;
                            fcs->cached_comp_post_attempted = c_post_attempted;
                            fcs->cached_comp_local_x = lx;
                            fcs->cached_comp_local_y = ly;
                            fcs->cached_comp_heap_var = c_var;
                            fcs->cached_comp_heap_post_var = c_post_var;
                        }
                        break;
                    }
                }
            }
            if (have_cslot) {
                if (!c_known) {
                    fcs->had_pass_or_dispatch = true;
                    ensure_app_comp(fcs);
                    return false;
                }
                const bool screen_sized =
                    lx > 0 && ly > 0 && (*group_x * lx >= display_w) &&
                    (*group_y * ly >= display_h) &&
                    (base_display_w == 0 || *group_x * lx <= base_display_w + lx) &&
                    (base_display_h == 0 || *group_y * ly <= base_display_h + ly);
                if (disp_r4 && !already_upscaled && had_drs_scene && screen_sized &&
                    ((c_is_heap && c_var_attempted) || (disp_r5 && !c_is_heap))) {
                    *group_x = (render_w + lx - 1) / lx;
                    *group_y = (render_h + ly - 1) / ly;
                    fcs->had_pass_or_dispatch = true;
                    ++fcs->drs_passes;
                    ++fcs->unmerged_drs_dispatches;
                    const VkPipeline target_hw =
                        (c_is_heap && c_var != VK_NULL_HANDLE) ? c_var : fcs->bound_compute;
                    if (c_is_heap && c_var != VK_NULL_HANDLE) {
                        const uint64_t tseq = DrsHeap::TableRebuildSeq();
                        if (fcs->synced_heap_rebuild_seq != tseq) {
                            const DeviceData& d = known_dev != nullptr ? *known_dev : Device(cmd);
                            DrsHeap::SyncTablesToCmd(cmd, fcs->device, d.cmd_update_buffer,
                                                     d.cmd_pipeline_barrier);
                            fcs->synced_heap_rebuild_seq = tseq;
                        }
                    }
                    if (disp_r5) {
                        if (target_hw != VK_NULL_HANDLE && fcs->active_hw_compute != target_hw) {
                            const DeviceData& d = known_dev != nullptr ? *known_dev : Device(cmd);
                            if (d.cmd_bind_pipeline != nullptr) {
                                d.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, target_hw);
                            }
                            fcs->active_hw_compute = target_hw;
                        }
                        fcs->compute_variant_bound = (target_hw != fcs->bound_compute);
                    } else {
                        if (c_var != VK_NULL_HANDLE) {
                            const DeviceData& d = known_dev != nullptr ? *known_dev : Device(cmd);
                            if (d.cmd_bind_pipeline != nullptr) {
                                fcs->compute_variant_bound = true;
                                d.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c_var);
                            }
                        }
                        if (out_need_restore != nullptr) {
                            *out_need_restore = true;
                        }
                    }
                    return true;
                }
                if (!(!already_upscaled && had_drs_scene && screen_sized)) {
                    const bool in_drs_window = had_drs_scene && !already_upscaled;
                    const bool want_heap_var =
                        c_is_heap && (in_drs_window || already_upscaled) && c_has_sampled;
                    if (!want_heap_var) {
                        fcs->had_pass_or_dispatch = true;
                        ensure_app_comp(fcs);
                        return false;
                    }
                    const bool attempted = already_upscaled ? c_post_attempted : c_var_attempted;
                    if (attempted) {
                        fcs->had_pass_or_dispatch = true;
                        const VkPipeline vpipe = already_upscaled ? c_post_var : c_var;
                        if (vpipe != VK_NULL_HANDLE) {
                            const DeviceData& d = known_dev != nullptr ? *known_dev : Device(cmd);
                            if (disp_r4) {
                                const uint64_t tseq = DrsHeap::TableRebuildSeq();
                                if (fcs->synced_heap_rebuild_seq != tseq) {
                                    DrsHeap::SyncTablesToCmd(cmd, fcs->device, d.cmd_update_buffer,
                                                             d.cmd_pipeline_barrier);
                                    fcs->synced_heap_rebuild_seq = tseq;
                                }
                            } else {
                                DrsHeap::SyncTablesToCmd(cmd, fcs->device, d.cmd_update_buffer,
                                                         d.cmd_pipeline_barrier);
                            }
                            if (disp_r5) {
                                if (fcs->active_hw_compute != vpipe) {
                                    if (d.cmd_bind_pipeline != nullptr) {
                                        d.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                            vpipe);
                                    }
                                    fcs->active_hw_compute = vpipe;
                                }
                                fcs->compute_variant_bound = (vpipe != fcs->bound_compute);
                            } else if (d.cmd_bind_pipeline != nullptr) {
                                fcs->compute_variant_bound = true;
                                d.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vpipe);
                                if (out_need_restore != nullptr) {
                                    *out_need_restore = true;
                                }
                            }
                        } else {
                            ensure_app_comp(fcs);
                        }
                        return false;
                    }
                }
            }
        }
    }
    bool heap_mode = false;
    VkDevice dispatch_dev = VK_NULL_HANDLE;
    {
        GlobalState& state = State();
        CommandState* cs = RecordingCommandStateFast(state, cmd);
        const VkDevice dev =
            (cs != nullptr && cs->device != VK_NULL_HANDLE) ? cs->device : Device(cmd).device;
        dispatch_dev = dev;
        if (cs != nullptr && cs->upscaled_in_cmd && !cs->in_pass && dev != VK_NULL_HANDLE &&
            DeviceFrameState::post_diag_any_pending.load(std::memory_order_acquire)) {
            bool do_diag = false;
            uint64_t diag_frame = 0;
            Frames::FrameImage color_src_diag{};
            {
                std::scoped_lock guard{state.mutex};
                DeviceFrameState& ds_diag = FrameStateForLocked(state, dev);
                if (ds_diag.post_diag_pending_sample) {
                    ds_diag.post_diag_pending_sample = false;
                    if (DeviceFrameState::post_diag_any_pending.exchange(
                            false, std::memory_order_acq_rel)) {
                        DrsPerf::InvalidateInlineFastGuard();
                    }
                    do_diag = true;
                    diag_frame = ds_diag.current_frame;
                    color_src_diag = ds_diag.post_diag_color_src;
                }
            }
            if (do_diag) {
                std::vector<Frames::FrameImage> diag_sampled;
                std::vector<Frames::FrameImage> diag_storage;
                std::vector<Frames::FrameUniform> diag_uniforms;
                Frames::QueryBoundResources(cmd, true, &diag_sampled, &diag_storage, &diag_uniforms,
                                            nullptr, nullptr);
                Frames::FrameImage sample_img = color_src_diag;
                if (!diag_sampled.empty()) {
                    sample_img = diag_sampled[0];
                    for (const Frames::FrameImage& s : diag_sampled) {
                        if (s.image == color_src_diag.image) {
                            sample_img = s;
                            break;
                        }
                    }
                }
                uint64_t desc_hash = 0;
                float sx = 1.0f;
                float sy = 1.0f;
                DrsHeap::QueryPostTableDiag(dev, sample_img.image, &desc_hash, &sx, &sy);
                Log("bine-shader-mods: drs_post_diag: frame=%llu first_post_sample (dispatch) "
                    "img=0x%llx view=0x%llx hash=0x%016llx eff_uv_scale=(%.4f,%.4f)\n",
                    static_cast<unsigned long long>(diag_frame),
                    HandleBits(sample_img.image), HandleBits(sample_img.view),
                    static_cast<unsigned long long>(desc_hash), static_cast<double>(sx),
                    static_cast<double>(sy));
            }
            cs = RecordingCommandStateFast(state, cmd);
        }
        heap_mode = DrsHeap::HeapMode(dev);
        if (cs != nullptr &&
            (cs->in_pass ||
             ((!DrsPerf::StateSyncFixR5() || !heap_mode) && cs->upscaled_in_cmd) ||
             Verdict::Vetoed(cs->device))) {
            ensure_app_comp(cs);
            return false;
        }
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
    bool restore_app_and_return_false = false;
    CommandState* cs_mut = nullptr;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        std::unique_lock<std::mutex> cmd_guard;
        CommandState& cs = *LockCommandState(state, cmd, &cmd_guard, true);
        cs_mut = &cs;
        if (cs.device == VK_NULL_HANDLE) {
            cs.device = Device(cmd).device;
        }
        const VkDevice device = cs.device;
        DeviceFrameState& ds = FrameStateForLocked(state, device);
        SyncFrameNumberLocked(ds, device);
        AdoptCurrentFrameLocked(cs, ds);
        ReconcileCommandDestroyedHandlesLocked(state, cs);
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
        do {
        if (cs.in_pass || (!heap_mode && already_upscaled)) {
            restore_app_and_return_false = true;
            break;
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
            restore_app_and_return_false = true;
            break;
        }
        for (const Frames::FrameImage& img : storage) {
            if (base_display_w != 0 && base_display_h != 0 &&
                (img.width > base_display_w || img.height > base_display_h)) {
                restore_app_and_return_false = true;
                break;
            }
        }
        if (restore_app_and_return_false) {
            break;
        }
        uint32_t local_x = 0;
        uint32_t local_y = 0;
        if (cs.bound_compute != VK_NULL_HANDLE) {
            const uint64_t cur_pipe_ep = state.pipe_epoch.load(std::memory_order_acquire);
            TlsPipeCache* tcache = GetTlsPipeCache();
            TlsComputePipeSlot* cbucket = tcache->comp[CompPipeBucket(cs.bound_compute)];
            const auto cit = state.compute_pipelines.find(cs.bound_compute);
            TlsComputePipeSlot cs_slot{};
            cs_slot.app_pipe = cs.bound_compute;
            cs_slot.pipe_epoch = cur_pipe_ep;
            if (cit != state.compute_pipelines.end()) {
                local_x = cit->second.local_size[0];
                local_y = cit->second.local_size[1];
                cs_slot.known = true;
                cs_slot.local_x = local_x;
                cs_slot.local_y = local_y;
                cs_slot.is_descriptor_heap = cit->second.is_descriptor_heap;
                cs_slot.has_sampled_image_bindings = cit->second.has_sampled_image_bindings;
                cs_slot.heap_variant = cit->second.heap_variant.Load(&cs_slot.heap_variant_attempted);
                cs_slot.heap_post_variant =
                    cit->second.heap_post_variant.Load(&cs_slot.heap_post_attempted);
            }
            if (DrsPerf::DispatchFastR4()) {
                bool placed = false;
                for (size_t w = 0; w < TlsPipeCache::kCompWays; ++w) {
                    if (cbucket[w].pipe_epoch != cur_pipe_ep ||
                        cbucket[w].app_pipe == cs.bound_compute) {
                        cbucket[w] = cs_slot;
                        placed = true;
                        break;
                    }
                }
                if (!placed) {
                    for (size_t w = TlsPipeCache::kCompWays - 1; w > 0; --w) {
                        cbucket[w] = cbucket[w - 1];
                    }
                    cbucket[0] = cs_slot;
                }
            } else {
                const int dst_w = (cbucket[0].pipe_epoch != cur_pipe_ep) ? 0 : 1;
                if (dst_w == 1 && cbucket[1].pipe_epoch == cur_pipe_ep) {
                    cbucket[0] = cbucket[1];
                }
                cbucket[dst_w] = cs_slot;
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
                    if (state.GetImageLayout(img.image) == VK_IMAGE_LAYOUT_UNDEFINED) {
                        state.SetImageLayout(img.image, VK_IMAGE_LAYOUT_GENERAL);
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
                    const AtomicPipelineSlot& cslot =
                        post_upscale ? cit->second.heap_post_variant : cit->second.heap_variant;
                    bool attempted = false;
                    const VkPipeline cached = cslot.Load(&attempted);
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
        } while (false);
    }
    if (restore_app_and_return_false) {
        ensure_app_comp(cs_mut);
        return false;
    }

    if (heap_compute_pipeline != VK_NULL_HANDLE) {
        const VkPipeline variant =
            GetOrCreateHeapComputeVariant(heap_compute_pipeline, heap_compute_post_upscale);
        if (variant != VK_NULL_HANDLE) {
            drs_pipe = variant;
        }
        TlsPipeCache* tcache = GetTlsPipeCache();
        TlsComputePipeSlot* cbucket = tcache->comp[CompPipeBucket(heap_compute_pipeline)];
        for (size_t w = 0; w < TlsPipeCache::kCompWays; ++w) {
            cbucket[w].pipe_epoch = 0;
        }
        if (CommandState* c_inv = RecordingCommandStateFast(State(), cmd); c_inv != nullptr) {
            c_inv->cached_comp_pipe_epoch = 0;
        }
    } else if (should_scale && compute_mask_pipeline != VK_NULL_HANDLE) {
        const VkPipeline variant =
            GetOrCreateMaskedComputeVariant(compute_mask_pipeline, compute_mask);
        if (variant != VK_NULL_HANDLE) {
            drs_pipe = variant;
        }
    }
    const DeviceData& slow_d = known_dev != nullptr ? *known_dev : Device(cmd);
    if (drs_pipe != VK_NULL_HANDLE && slow_d.cmd_bind_pipeline != nullptr) {
        CommandState* cs = RecordingCommandStateFast(State(), cmd);
        const bool need_heap_sync =
            DrsPerf::StateSyncFixR5()
                ? (heap_mode && dispatch_dev != VK_NULL_HANDLE &&
                   (heap_compute_pipeline != VK_NULL_HANDLE || !DrsPerf::DispatchFastR4() ||
                    cs == nullptr ||
                    cs->synced_heap_rebuild_seq != DrsHeap::TableRebuildSeq()))
                : (heap_compute_pipeline != VK_NULL_HANDLE && dispatch_dev != VK_NULL_HANDLE);
        if (need_heap_sync) {
            DrsHeap::SyncTablesToCmd(cmd, dispatch_dev, slow_d.cmd_update_buffer,
                                     slow_d.cmd_pipeline_barrier);
            if (cs != nullptr) {
                cs->synced_heap_rebuild_seq = DrsHeap::TableRebuildSeq();
            }
        }
        if (disp_r5 && heap_mode && cs != nullptr) {
            if (cs->active_hw_compute != drs_pipe) {
                slow_d.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, drs_pipe);
                cs->active_hw_compute = drs_pipe;
            }
            cs->compute_variant_bound = (drs_pipe != cs->bound_compute);
        } else {
            if (cs != nullptr) {
                cs->compute_variant_bound = true;
                cs->active_hw_compute = drs_pipe;
            }
            slow_d.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, drs_pipe);
            if (out_need_restore != nullptr) {
                *out_need_restore = true;
            }
        }
    } else if (disp_r5) {
        if (CommandState* cs = RecordingCommandStateFast(State(), cmd); cs != nullptr) {
            ensure_app_comp(cs);
        }
    }
    if (should_scale && out_need_restore != nullptr && !(disp_r5 && heap_mode)) {
        *out_need_restore = true;
    }
    return should_scale;
}

void AfterDispatch(VkCommandBuffer cmd, bool was_drs) {
    if (!Active()) {
        return;
    }
    CommandState* cs = RecordingCommandStateFast(State(), cmd);
    if (cs == nullptr || (!was_drs && !cs->compute_variant_bound)) {
        return;
    }
    cs->compute_variant_bound = false;
    const VkPipeline orig = cs->bound_compute;
    cs->active_hw_compute = orig;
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
        DrsPerf::InvalidateInlineFastGuard();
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
    if (cs_mut->has_unflushed_pass_stats) {
        FlushUnmergedPassStatsLocked(*cs_mut, ds);
    }
    if (cs_mut->unmerged_drs_dispatches > 0) {
        const uint32_t unmerged = cs_mut->unmerged_drs_dispatches;
        cs_mut->unmerged_drs_dispatches = 0;
        if (cs.recorded_frame == 0 || cs.recorded_frame == ds.current_frame) {
            ds.drs_passes_in_frame += unmerged;
            FramePipeline::Synthesized::SetDrsPassesInFrame(ds.drs_passes_in_frame, device);
        }
    }
    if (!cs.proj_jitter_refs.empty() && !DrsProfile::ForceOff()) {
        const bool apply_patch = FramePipeline::Synthesized::ProjectionCpuJitterInjection() &&
                                 !DrsProfile::JitterCbvOff() && !cs.jitter_suppressed;
        const uint64_t eff_scene_frame =
            cs.recorded_frame != 0 ? cs.recorded_frame : ds.current_frame;
        bool any_obj_mv_probe = false;
        if (!apply_patch && ds.shared_heap_camera.valid &&
            ds.shared_heap_camera.scene_frame == eff_scene_frame) {
            for (const DrsProjJitter::DrawUboRef& r : cs.proj_jitter_refs) {
                if (r.for_object_mv_probe) {
                    any_obj_mv_probe = true;
                    break;
                }
            }
        }
        const bool skip_duplicate_submit_cam =
            !apply_patch && !any_obj_mv_probe && ds.shared_heap_camera.valid &&
            ds.shared_heap_camera.scene_frame == eff_scene_frame;
        if (!skip_duplicate_submit_cam) {
            const bool shared_only =
                FramePipeline::Synthesized::ProjectionVsJitterInjection() || !apply_patch;
            DrsProjJitter::SharedCameraSnapshot shared_cam;
            {
                DrsProfile::Scope prof_proj{DrsProfile::kProjJitter};
                const uint64_t patch_frame =
                    cs.scene_snapshot.valid
                        ? cs.scene_snapshot.jitter_index
                        : (cs.recorded_jitter_frame != 0 ? cs.recorded_jitter_frame
                                                         : ds.scene_jitter_index);
                const bool cmd_y_flipped =
                    cs.viewport_y_known
                        ? cs.viewport_y_flipped
                        : (ds.viewport_y_known_in_frame ? ds.viewport_y_flipped_in_frame
                                                        : cs.viewport_y_flipped);
                if (DrsPerf::ProjJitterFastR4() && !apply_patch && ds.shared_heap_camera.valid &&
                    ds.shared_heap_camera.scene_frame == eff_scene_frame) {
                    ds.proj_jitter_state.frame = patch_frame;
                    ds.proj_jitter_state.camera_found = true;
                }
                DrsProjJitter::SubmitAndPatch(device, patch_frame, cs.proj_jitter_refs,
                                              cmd_y_flipped, &ds.proj_jitter_state, shared_only,
                                              apply_patch, &shared_cam);
            }
            if (shared_cam.valid &&
                (cs.recorded_frame == 0 || cs.recorded_frame == ds.current_frame)) {
                shared_cam.scene_frame = eff_scene_frame;
                ds.shared_heap_camera = shared_cam;
            }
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
    MergeSceneJitterTelemetry(&ds.scene_jitter, cs.scene_jitter);
    if (cs.upscaled_in_cmd) {
        const bool frame_state_changed =
            !ds.upscaled_in_current_frame || ds.had_drs_scene_in_frame ||
            (cs.scene_display_w != 0 &&
             (ds.scene_display_w_in_frame != cs.scene_display_w ||
              ds.scene_display_h_in_frame != cs.scene_display_h));
        ds.upscaled_in_current_frame = true;
        ds.upscaled_frame = ds.current_frame;
        ds.upscaled_submitted_in_frame = true;
        ds.had_drs_scene_in_frame = false;
        ds.had_temporal_scene_in_frame = false;
        ds.drs_passes_in_frame = cs.drs_passes;
        if (cs.scene_display_w != 0) {
            ds.scene_display_w_in_frame = cs.scene_display_w;
            ds.scene_display_h_in_frame = cs.scene_display_h;
        }
        ds.drs_scaled_images.clear();
        ds.synced_heap_table_img_count = 0;
        if (frame_state_changed) {
            State().frame_state_epoch.fetch_add(1, std::memory_order_acq_rel);
        }
    } else if (cs.had_drs_scene || cs.had_temporal_scene) {
        const bool next_had_drs_scene = ds.had_drs_scene_in_frame || cs.had_drs_scene;
        const bool frame_state_changed =
            (next_had_drs_scene != ds.had_drs_scene_in_frame) ||
            (ds.scene_display_w_in_frame != cs.scene_display_w) ||
            (ds.scene_display_h_in_frame != cs.scene_display_h);
        ds.had_drs_scene_in_frame = next_had_drs_scene;
        ds.had_temporal_scene_in_frame =
            ds.had_temporal_scene_in_frame || cs.had_temporal_scene || cs.had_drs_scene;
        if (!ds.active_scene_snapshot.valid && cs.scene_snapshot.valid) {
            ds.active_scene_snapshot = cs.scene_snapshot;
        }
        ds.had_hdr_in_frame = ds.had_hdr_in_frame || cs.had_hdr;
        ds.drs_passes_in_frame = std::max(ds.drs_passes_in_frame, cs.drs_passes);
        ds.scene_display_w_in_frame = cs.scene_display_w;
        ds.scene_display_h_in_frame = cs.scene_display_h;
        if (frame_state_changed) {
            State().frame_state_epoch.fetch_add(1, std::memory_order_acq_rel);
        }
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
        if (cs.last_drs_normals.image != VK_NULL_HANDLE) {
            ds.last_drs_normals = cs.last_drs_normals;
        }
        if (cs.has_translator_camera && !ds.has_translator_camera) {
            ds.has_translator_camera = true;
            ds.translator_camera_set = cs.translator_camera_set;
            ds.translator_camera_binding = cs.translator_camera_binding;
            ds.translator_camera_offset = cs.translator_camera_offset;
        }
        if (!cs.learned_offscreen_ui_in_cb.empty()) {
            ds.offscreen_ui_images.insert(cs.learned_offscreen_ui_in_cb.begin(),
                                          cs.learned_offscreen_ui_in_cb.end());
        }
        if (cs.saw_transparent_drs_draws) {
            ds.saw_transparent_drs_draws = true;
        }
        if (cs.reactive_wrote_in_cb) {
            ds.reactive_wrote_in_frame = true;
        }
        if (cs.obj_mv_wrote_in_cb) {
            ds.obj_mv_wrote_in_frame = true;
        }
        if (cs.obj_mv_cleared_in_cb) {
            ds.obj_mv_cleared_in_frame = true;
        }
        if (cs.reactive_cleared_in_cb) {
            ds.reactive_cleared_in_frame = true;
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
        if (cs.viewport_y_known) {
            ds.viewport_y_flipped_in_frame = cs.viewport_y_flipped;
            ds.viewport_y_known_in_frame = true;
        } else if (cs.viewport_y_flipped) {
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
    if (!heap_candidates.empty() && cs.device != VK_NULL_HANDLE) {
        const uint32_t cand_draws = !cs.pending_heap_ubos.empty() ? cs.pending_heap_ubos_draws
                                                                  : cs.current_pass_draws;
        const bool cand_mrt = !cs.pending_heap_ubos.empty() ? cs.pending_heap_ubos_mrt
                                                            : cs.current_pass_is_mrt;
        const bool shared_cam_ready =
            ds.shared_heap_camera.valid && ds.shared_heap_camera.scene_frame == ds.current_frame &&
            !ds.prev_heap_scene_uniforms.empty();
        const bool better_heap =
            !shared_cam_ready &&
            (ds.prev_heap_scene_uniforms.empty() ||
             (cand_mrt && !ds.best_heap_scene_uniforms_mrt && cand_draws >= 4) ||
             (cand_mrt == ds.best_heap_scene_uniforms_mrt &&
              cand_draws >= ds.best_heap_scene_uniforms_draws));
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
    VkExtent2D completed_render_ext{};
    VkExtent2D completed_scene_ext{};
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
            if (ds.upscaled_in_current_frame && ds.has_completed_scene) {
                completed_render_ext = ds.prev_completed_render_extent;
                completed_scene_ext = ds.prev_completed_scene_extent;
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
            state.present_epoch.fetch_add(1, std::memory_order_acq_rel);
        }
        if (device != VK_NULL_HANDLE && !called_for_device) {
            Verdict::OnPresent(device, false, false);
        }
        if (display_w == 0 && scene_w != 0) {
            display_w = scene_w;
            display_h = scene_h;
        }
        if (completed_render_ext.width != 0 && completed_scene_ext.width != 0) {
            render_w = completed_render_ext.width;
            render_h = completed_render_ext.height;
            display_w = completed_scene_ext.width;
            display_h = completed_scene_ext.height;
        } else if (display_w != 0 && display_h != 0) {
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
    if (!TrackingActive() || device == VK_NULL_HANDLE) {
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
        auto push_unique_pipe = [&](VkPipeline pipe, VkPipeline orig) {
            if (pipe == VK_NULL_HANDLE || pipe == orig) {
                return;
            }
            if (std::find(pipes_to_destroy.begin(), pipes_to_destroy.end(), pipe) ==
                pipes_to_destroy.end()) {
                pipes_to_destroy.push_back(pipe);
            }
        };
        for (auto it = state.graphics_pipelines.begin(); it != state.graphics_pipelines.end();) {
            if (it->second.device == device) {
                const VkPipeline orig = it->second.original;
                for (const auto& entry : it->second.scaled_variants) {
                    push_unique_pipe(entry.second, orig);
                }
                for (const auto& entry : it->second.unscaled_variants) {
                    push_unique_pipe(entry.second, orig);
                }
                push_unique_pipe(it->second.drs_viewport_only, orig);
                for (const HeapVariantEntry& hv : it->second.heap_variants) {
                    push_unique_pipe(hv.pipeline, orig);
                }
                push_unique_pipe(it->second.native_aa_jitter.LoadVariant(), orig);
                for (VkPipeline lib : it->second.owned_libraries) {
                    push_unique_pipe(lib, orig);
                }
                for (VkShaderModule m : it->second.drs_modules) {
                    if (m != VK_NULL_HANDLE) {
                        mods_to_destroy.push_back(m);
                    }
                }
                state.pipe_epoch.fetch_add(1, std::memory_order_acq_rel);
                it = state.graphics_pipelines.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = state.compute_pipelines.begin(); it != state.compute_pipelines.end();) {
            if (it->second.device == device) {
                const VkPipeline orig = it->second.original;
                for (const auto& entry : it->second.variants) {
                    push_unique_pipe(entry.second, orig);
                }
                push_unique_pipe(it->second.heap_variant.LoadVariant(), orig);
                push_unique_pipe(it->second.heap_post_variant.LoadVariant(), orig);
                for (VkShaderModule m : it->second.drs_modules) {
                    if (m != VK_NULL_HANDLE) {
                        mods_to_destroy.push_back(m);
                    }
                }
                state.pipe_epoch.fetch_add(1, std::memory_order_acq_rel);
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
                state.EraseImageLayout(it->first);
                it = state.images.erase(it);
            } else {
                ++it;
            }
        }
        state.device_frames.erase(device);
        state.pipe_epoch.fetch_add(1, std::memory_order_acq_rel);
        state.rec_cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
        DrsPerf::InvalidateInlineFastGuard();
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
    detail::g_tracking_active_cache.store(0, std::memory_order_release);
    detail::g_skip_draw_state.store(0, std::memory_order_release);
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    state.devices.clear();
    state.images.clear();
    state.render_passes.clear();
    state.shader_modules.clear();
    state.drs_module_cache.clear();
    state.pipe_epoch.fetch_add(1, std::memory_order_acq_rel);
    state.graphics_pipelines.clear();
    state.destroyed_images.clear();
    state.destroyed_views.clear();
    state.compute_pipelines.clear();
    for (size_t i = 0; i < kDrsCmdShardCount; ++i) {
        std::scoped_lock shard_guard{state.cmd_shards[i].mutex};
        if (!state.cmd_shards[i].commands.empty()) {
            state.cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
            state.cmd_shards[i].commands.clear();
        }
    }
    state.rec_cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
        DrsPerf::InvalidateInlineFastGuard();
    {
        std::scoped_lock pool_guard{state.pool_mutex};
        state.command_pool_buffers.clear();
    }
    state.ClearImageLayouts();
    state.device_frames.clear();
    state.largest_color_w = 0;
    state.largest_color_h = 0;
    state.last_swapchain_w = 0;
    state.last_swapchain_h = 0;
    FramePipeline::Synthesized::SetDrsUpscaledInFrame(false, UINT64_MAX, VK_NULL_HANDLE);
    FramePipeline::Synthesized::SetDrsPassesInFrame(0, VK_NULL_HANDLE);
    g_any_force_eager_depth_snap.store(false, std::memory_order_release);
    patched_shaders.store(0, std::memory_order_relaxed);
    detail::g_diagnostics_interval.store(-1, std::memory_order_release);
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
        CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
        if (cs == nullptr) {
            return;
        }
        gfx = cs->active_hw_graphics != VK_NULL_HANDLE ? cs->active_hw_graphics
                                                       : cs->bound_graphics;
        comp = cs->bound_compute;
        cs->active_hw_compute = comp;
        cs->compute_variant_bound = false;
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
    const CommandState* cs = RecordingCommandStateFast(state, cmd);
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
