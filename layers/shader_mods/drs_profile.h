// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: CPU cost profile of the layer's per-command hooks (`drs_profile=1` /
// BINE_DRS_PROFILE=1) and a runtime DRS kill switch for A/B measurements in one session.
//
// The hooks run synchronously on the application's recording thread (DXVK: dxvk-cs), so their
// summed time is the layer's direct CPU cost per frame. Totals are reported in the drs_viewport
// status line every 120 presents.

#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>

namespace BineShaderMods::DrsProfile {

enum Slot : uint32_t {
    kPushTemplate = 0,  // vkCmdPushDescriptorSetWithTemplate*: layer work before the driver call
    kPushSet,           // vkCmdPushDescriptorSet*
    kBindSets,          // vkCmdBindDescriptorSets*
    kBindPipeline,      // vkCmdBindPipeline: layer work around the driver call
    kDraw,              // vkCmdDraw*: DrsViewport::BeforeDraw + frame capture hook
    kDrawSlow,          // BeforeDraw calls that queried bound resources (count + time)
    kQueryBound,        // Frames::QueryBoundResources from BeforeDraw / dispatch / pass entry
    kDispatch,          // vkCmdDispatch*: AdjustDispatch + capture
    kPass,              // vkCmdBeginRenderPass*/vkCmdBeginRendering*: pass entry
    kViewport,          // vkCmdSetViewport*/vkCmdSetScissor*
    kProjJitter,        // vkQueueSubmit: projection-matrix jitter resolution & patching
    kSlotCount,
};

struct alignas(64) Counter {
    std::atomic<uint64_t> ns{0};
    std::atomic<uint64_t> calls{0};
};

namespace detail {
extern std::atomic<int8_t> g_enabled; ///< -1 not read yet, 0/1 the cached BINE_DRS_PROFILE
extern std::atomic<bool> g_skip_active; ///< skip_pass > 0 or skip_fs non-empty
inline std::atomic<bool> g_force_off{false};
inline std::atomic<bool> g_ui_split_off{false};
inline std::atomic<bool> g_jitter_off{false};
inline std::atomic<bool> g_jitter_cbv_off{false};
extern std::atomic<int8_t> g_has_native_fs;
extern Counter g_counters[kSlotCount];
bool HasNativeFsSlow();
[[gnu::noinline]] uint64_t StartScopeSlow() noexcept;
[[gnu::noinline]] void FinishScopeSlow(Slot slot, uint64_t start_ns) noexcept;
} // namespace detail

bool EnabledSlow();

/// BINE_DRS_PROFILE, read once; when disabled (0), compiles to a single predicted byte check.
inline bool Enabled() {
    const int8_t cached = detail::g_enabled.load(std::memory_order_relaxed);
    if (__builtin_expect(cached == 0, 1)) {
        return false;
    }
    return cached > 0 ? true : EnabledSlow();
}

/// True while a debug skip switch (skip_pass / skip_fs) is armed; one atomic load otherwise.
inline bool SkipActive() { return detail::g_skip_active.load(std::memory_order_relaxed); }

inline Counter& At(Slot slot) { return detail::g_counters[slot]; }

inline uint64_t NowNs() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count());
}

/// Adds the scope's duration to `slot`; 1 predicted branch and zero clock/atomic inlining when off.
class Scope {
public:
    explicit Scope(Slot slot) noexcept : slot_(slot), start_(0) {
        const int8_t en = detail::g_enabled.load(std::memory_order_relaxed);
        if (__builtin_expect(en != 0, 0)) {
            start_ = detail::StartScopeSlow();
        }
    }
    ~Scope() noexcept {
        if (__builtin_expect(start_ != 0, 0)) {
            detail::FinishScopeSlow(slot_, start_);
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    Slot slot_;
    uint64_t start_;
};

/// Called once per present: frame time and the per-frame divisor for the summary.
void NotePresent();
/// "layer_us/frame=... draw=.../... frame_ms=..." for the frames since the previous call; resets.
std::string TakeSummary();

/// Runtime kill switch: while `$XDG_RUNTIME_DIR/bine/drs_force_off` exists, DRS is vetoed
/// (full-resolution frames, hooks keep tracking). Polled on present, at most every 250 ms.
inline bool ForceOff() { return detail::g_force_off.load(std::memory_order_relaxed); }
/// Debug: 1-based pass index within the frame whose draws are dropped (file skip_pass), -1 = none.
int32_t SkipPass();
/// Debug: file ui_split_off disables the UI pass split at runtime.
inline bool UiSplitOff() { return detail::g_ui_split_off.load(std::memory_order_relaxed); }
/// Debug: file jitter_off disables viewport jitter injection at runtime.
inline bool JitterOff() { return detail::g_jitter_off.load(std::memory_order_relaxed); }
bool DepthSnapOff();
inline bool JitterCbvOff() { return detail::g_jitter_cbv_off.load(std::memory_order_relaxed); }
bool ClearPassthrough();
/// Debug: mip_bias_set file holds a float that replaces the computed DRS mip LOD bias (NaN = none).
float MipBiasOverride();
/// Debug: jitter_debug file (-1 none, 0..99 fixed Halton phase, 100 zero offset).
int32_t JitterDebug();
/// Debug: true when `$XDG_RUNTIME_DIR/bine/skip_fs` contains at least one fragment-shader hash.
bool HasSkipFs();
/// Debug: true when `fs_hash` is listed in `skip_fs`.
bool MatchesSkipFs(uint64_t fs_hash);
/// True when `fs_hash` is listed in profile key `ui_fragment_shaders` / `BINE_DRS_UI_FRAGMENT_SHADERS`.
bool IsUiFragmentShader(uint64_t fs_hash);
inline bool HasNativeFs() {
    const int8_t v = detail::g_has_native_fs.load(std::memory_order_relaxed);
    return __builtin_expect(v == 0, 1) ? false : (v > 0 ? true : detail::HasNativeFsSlow());
}
bool IsNativeFs(uint64_t fs_hash);
void PollForceOff();
std::string RuntimeFilePath(const char* filename);

} // namespace BineShaderMods::DrsProfile
