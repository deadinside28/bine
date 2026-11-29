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

namespace detail {
extern std::atomic<int8_t> g_enabled; ///< -1 not read yet, 0/1 the cached BINE_DRS_PROFILE
extern std::atomic<bool> g_skip_active; ///< skip_pass > 0 or skip_fs non-empty
} // namespace detail

bool EnabledSlow();

/// BINE_DRS_PROFILE, read once; the hot scope/scope-check path only loads g_enabled.
inline bool Enabled() {
    const int8_t cached = detail::g_enabled.load(std::memory_order_relaxed);
    if (cached >= 0) {
        return cached != 0;
    }
    return EnabledSlow();
}

/// True while a debug skip switch (skip_pass / skip_fs) is armed; one atomic load otherwise.
inline bool SkipActive() { return detail::g_skip_active.load(std::memory_order_relaxed); }

struct Counter {
    std::atomic<uint64_t> ns{0};
    std::atomic<uint64_t> calls{0};
};
Counter& At(Slot slot);

inline uint64_t NowNs() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count());
}

/// Adds the scope's duration to `slot`; free when profiling is off.
class Scope {
public:
    explicit Scope(Slot slot) : slot_(slot), start_(Enabled() ? NowNs() : 0) {}
    ~Scope() {
        if (start_ != 0) {
            Counter& c = At(slot_);
            c.ns.fetch_add(NowNs() - start_, std::memory_order_relaxed);
            c.calls.fetch_add(1, std::memory_order_relaxed);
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
bool ForceOff();
/// Debug: 1-based pass index within the frame whose draws are dropped (file skip_pass), -1 = none.
int32_t SkipPass();
/// Debug: file ui_split_off disables the UI pass split at runtime.
bool UiSplitOff();
/// Debug: file jitter_off disables viewport jitter injection at runtime.
bool JitterOff();
bool DepthSnapOff();
bool JitterCbvOff();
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
void PollForceOff();
std::string RuntimeFilePath(const char* filename);

} // namespace BineShaderMods::DrsProfile
