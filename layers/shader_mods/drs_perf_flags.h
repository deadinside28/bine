// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// Perf Round 3, Perf Round 4 & Perf Round 5 universal DRS CPU optimization flags.
// All flags default to 1 (enabled); setting any flag to "0" (or setting the umbrella flags
// BINE_DRS_PERF_R3=0 / BINE_DRS_PERF_R4=0 / BINE_DRS_PERF_R5=0) cleanly rolls back to the
// pre-Round-3 / pre-Round-4 / pre-Round-5 code paths.

#pragma once

#include "implicit_profile.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace BineShaderMods::ImplicitProfile {
[[gnu::weak]] const char* Lookup(const char* env_name, const char* profile_key);
} // namespace BineShaderMods::ImplicitProfile

namespace BineShaderMods::DrsPerf {

inline const char* LookupSetting(const char* env_name, const char* profile_key) {
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Waddress"
#endif
    if (&ImplicitProfile::Lookup != nullptr) {
        return ImplicitProfile::Lookup(env_name, profile_key);
    }
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
    return std::getenv(env_name);
}

inline bool ParseFlagDefaultOn(const char* env_name, const char* profile_key) {
    const char* specific = LookupSetting(env_name, profile_key);
    if (specific != nullptr && specific[0] != '\0') {
        return std::strcmp(specific, "0") != 0;
    }
    const char* master = LookupSetting("BINE_DRS_PERF_R3", "drs_perf_r3");
    if (master != nullptr && master[0] != '\0') {
        return std::strcmp(master, "0") != 0;
    }
    return true;
}

inline bool ParseFlagDefaultOnR4(const char* env_name, const char* profile_key) {
    const char* specific = LookupSetting(env_name, profile_key);
    if (specific != nullptr && specific[0] != '\0') {
        return std::strcmp(specific, "0") != 0;
    }
    const char* master = LookupSetting("BINE_DRS_PERF_R4", "drs_perf_r4");
    if (master != nullptr && master[0] != '\0') {
        return std::strcmp(master, "0") != 0;
    }
    const char* r3 = LookupSetting("BINE_DRS_PERF_R3", "drs_perf_r3");
    if (r3 != nullptr && r3[0] != '\0' && std::strcmp(r3, "0") == 0) {
        return false;
    }
    return true;
}

inline bool ParseFlagDefaultOnR5(const char* env_name, const char* profile_key) {
    const char* specific = LookupSetting(env_name, profile_key);
    if (specific != nullptr && specific[0] != '\0') {
        return std::strcmp(specific, "0") != 0;
    }
    const char* master = LookupSetting("BINE_DRS_PERF_R5", "drs_perf_r5");
    if (master != nullptr && master[0] != '\0') {
        return std::strcmp(master, "0") != 0;
    }
    const char* r4 = LookupSetting("BINE_DRS_PERF_R4", "drs_perf_r4");
    if (r4 != nullptr && r4[0] != '\0' && std::strcmp(r4, "0") == 0) {
        return false;
    }
    const char* r3 = LookupSetting("BINE_DRS_PERF_R3", "drs_perf_r3");
    if (r3 != nullptr && r3[0] != '\0' && std::strcmp(r3, "0") == 0) {
        return false;
    }
    return true;
}

inline bool ParseFixFlagDefaultOn(const char* env_name, const char* profile_key) {
    const char* specific = LookupSetting(env_name, profile_key);
    if (specific != nullptr && specific[0] != '\0') {
        return std::strcmp(specific, "0") != 0;
    }
    return true;
}

namespace detail {

enum PerfBit : uint32_t {
    kFastActive        = 1u << 0,
    kFramesSkipUnused  = 1u << 1,
    kCmdRecordFast     = 1u << 2,
    kPipeFast          = 1u << 3,
    kHeapFast          = 1u << 4,
    // Perf Round 4 flags (default 1; instant rollback via BINE_DRS_PERF_R4=0):
    kPerfR4            = 1u << 5,
    kDrawFastR4        = 1u << 6,
    kProjJitterFastR4  = 1u << 7,
    kDispatchFastR4    = 1u << 8,
    kBindPassFastR4    = 1u << 9,
    // Perf Round 5 flags (default 1; instant rollback via BINE_DRS_PERF_R5=0):
    kPerfR5            = 1u << 10,
    kDispatchFastR5    = 1u << 11,
    kDepthSnapFastR5   = 1u << 12,
    kDrawFastR5        = 1u << 13,
    kBindPassFastR5    = 1u << 14,
    kInitialized       = 1u << 15,
    // Universal R5 state-sync / post-upscale compute / HUD / ObjectMv fix gate (default 1):
    kStateSyncFixR5    = 1u << 16,
};

inline std::atomic<uint32_t> g_perf_mask{0};

/// Published 3-state fast guard epoch for the single-branch inline recording fast path
/// (CmdDraw* / CmdBindPipeline / CmdDispatch / CmdPushDataEXT / CmdBeginRendering / CmdEndRendering):
///   bits [1:0] == 0b00: invalidated / unprobed since last state transition
///   bits [1:0] == 0b01: active ((guard & 1ull) != 0)
///   bits [1:0] == 0b10: probed & known-disabled until next InvalidateInlineFastGuard()
///   bits [63:2]       : strictly monotonic epoch
/// Kept header-inline so standalone unit tests that link overlay_model / drs_profile /
/// shader_frames without drs_viewport never acquire extra link dependencies.
inline std::atomic<uint64_t> g_inline_fast_guard{0};

[[gnu::noinline]] inline uint32_t InitPerfMaskSlow() {
    uint32_t m = kInitialized;
    if (ParseFlagDefaultOn("BINE_DRS_FAST_ACTIVE", "drs_fast_active")) {
        m |= kFastActive;
    }
    if (ParseFlagDefaultOn("BINE_DRS_FRAMES_SKIP_UNUSED", "drs_frames_skip_unused")) {
        m |= kFramesSkipUnused;
    }
    if (ParseFlagDefaultOn("BINE_DRS_CMD_RECORD_FAST", "drs_cmd_record_fast")) {
        m |= kCmdRecordFast;
    }
    if (ParseFlagDefaultOn("BINE_DRS_PIPE_FAST", "drs_pipe_fast")) {
        m |= kPipeFast;
    }
    if (ParseFlagDefaultOn("BINE_DRS_HEAP_FAST", "drs_heap_fast")) {
        m |= kHeapFast;
    }
    if (ParseFlagDefaultOnR4("BINE_DRS_PERF_R4", "drs_perf_r4")) {
        m |= kPerfR4;
    }
    if (ParseFlagDefaultOnR4("BINE_DRS_DRAW_FAST_R4", "drs_draw_fast_r4")) {
        m |= kDrawFastR4;
    }
    if (ParseFlagDefaultOnR4("BINE_DRS_PROJ_JITTER_FAST_R4", "drs_proj_jitter_fast_r4")) {
        m |= kProjJitterFastR4;
    }
    if (ParseFlagDefaultOnR4("BINE_DRS_DISPATCH_FAST_R4", "drs_dispatch_fast_r4")) {
        m |= kDispatchFastR4;
    }
    if (ParseFlagDefaultOnR4("BINE_DRS_BIND_PASS_FAST_R4", "drs_bind_pass_fast_r4")) {
        m |= kBindPassFastR4;
    }
    if (ParseFlagDefaultOnR5("BINE_DRS_PERF_R5", "drs_perf_r5")) {
        m |= kPerfR5;
    }
    if (ParseFlagDefaultOnR5("BINE_DRS_DISPATCH_FAST_R5", "drs_dispatch_fast_r5")) {
        m |= kDispatchFastR5;
    }
    if (ParseFlagDefaultOnR5("BINE_DRS_DEPTH_SNAP_FAST_R5", "drs_depth_snap_fast_r5")) {
        m |= kDepthSnapFastR5;
    }
    if (ParseFlagDefaultOnR5("BINE_DRS_DRAW_FAST_R5", "drs_draw_fast_r5")) {
        m |= kDrawFastR5;
    }
    if (ParseFlagDefaultOnR5("BINE_DRS_BIND_PASS_FAST_R5", "drs_bind_pass_fast_r5")) {
        m |= kBindPassFastR5;
    }
    if (ParseFixFlagDefaultOn("BINE_DRS_R5_STATE_SYNC_FIX", "drs_r5_state_sync_fix")) {
        m |= kStateSyncFixR5;
    }
    g_perf_mask.store(m, std::memory_order_release);
    return m;
}

inline uint32_t Mask() {
    const uint32_t m = g_perf_mask.load(std::memory_order_relaxed);
    return __builtin_expect((m & kInitialized) != 0, 1) ? m : InitPerfMaskSlow();
}

} // namespace detail

inline void InvalidateInlineFastGuard() noexcept {
    uint64_t cur = detail::g_inline_fast_guard.load(std::memory_order_relaxed);
    for (;;) {
        const uint64_t next = (cur + 4ull) & ~3ull; // strictly larger, low 2 state bits cleared
        if (detail::g_inline_fast_guard.compare_exchange_weak(
                cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return;
        }
    }
}

inline void ResetForTest() {
    detail::g_perf_mask.store(0, std::memory_order_release);
    InvalidateInlineFastGuard();
}

inline bool FastActive() { return (detail::Mask() & detail::kFastActive) != 0; }
inline bool FramesSkipUnused() { return (detail::Mask() & detail::kFramesSkipUnused) != 0; }
inline bool CmdRecordFast() { return (detail::Mask() & detail::kCmdRecordFast) != 0; }
inline bool PipeFast() { return (detail::Mask() & detail::kPipeFast) != 0; }
inline bool HeapFast() { return (detail::Mask() & detail::kHeapFast) != 0; }

inline bool PerfR4() { return (detail::Mask() & detail::kPerfR4) != 0; }
inline bool DrawFastR4() { return (detail::Mask() & detail::kDrawFastR4) != 0; }
inline bool ProjJitterFastR4() { return (detail::Mask() & detail::kProjJitterFastR4) != 0; }
inline bool DispatchFastR4() { return (detail::Mask() & detail::kDispatchFastR4) != 0; }
inline bool BindPassFastR4() { return (detail::Mask() & detail::kBindPassFastR4) != 0; }

inline bool PerfR5() { return (detail::Mask() & detail::kPerfR5) != 0; }
inline bool DispatchFastR5() { return (detail::Mask() & detail::kDispatchFastR5) != 0; }
inline bool DepthSnapFastR5() { return (detail::Mask() & detail::kDepthSnapFastR5) != 0; }
inline bool DrawFastR5() { return (detail::Mask() & detail::kDrawFastR5) != 0; }
inline bool BindPassFastR5() { return (detail::Mask() & detail::kBindPassFastR5) != 0; }
inline bool StateSyncFixR5() { return (detail::Mask() & detail::kStateSyncFixR5) != 0; }

} // namespace BineShaderMods::DrsPerf
