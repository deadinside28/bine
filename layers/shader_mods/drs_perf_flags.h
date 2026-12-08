// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// Perf Round 3 universal DRS CPU optimization flags.
// All flags default to 1 (enabled); setting any flag to "0" (or setting the umbrella flag
// BINE_DRS_PERF_R3=0) cleanly rolls back to the pre-Round-3 code path.

#pragma once

#include "implicit_profile.h"

#include <atomic>
#include <cstdint>
#include <cstring>

namespace BineShaderMods::DrsPerf {

inline bool ParseFlagDefaultOn(const char* env_name, const char* profile_key) {
    const char* specific = ImplicitProfile::Lookup(env_name, profile_key);
    if (specific != nullptr && specific[0] != '\0') {
        return std::strcmp(specific, "0") != 0;
    }
    const char* master = ImplicitProfile::Lookup("BINE_DRS_PERF_R3", "drs_perf_r3");
    if (master != nullptr && master[0] != '\0') {
        return std::strcmp(master, "0") != 0;
    }
    return true;
}

namespace detail {

enum PerfBit : uint8_t {
    kFastActive       = 1u << 0,
    kFramesSkipUnused = 1u << 1,
    kCmdRecordFast    = 1u << 2,
    kPipeFast         = 1u << 3,
    kHeapFast         = 1u << 4,
    kInitialized      = 1u << 7,
};

inline std::atomic<uint8_t> g_perf_mask{0};

[[gnu::noinline]] inline uint8_t InitPerfMaskSlow() {
    uint8_t m = kInitialized;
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
    g_perf_mask.store(m, std::memory_order_release);
    return m;
}

inline uint8_t Mask() {
    const uint8_t m = g_perf_mask.load(std::memory_order_relaxed);
    return (m & kInitialized) != 0 ? m : InitPerfMaskSlow();
}

} // namespace detail

inline void ResetForTest() {
    detail::g_perf_mask.store(0, std::memory_order_release);
}

inline bool FastActive() { return (detail::Mask() & detail::kFastActive) != 0; }
inline bool FramesSkipUnused() { return (detail::Mask() & detail::kFramesSkipUnused) != 0; }
inline bool CmdRecordFast() { return (detail::Mask() & detail::kCmdRecordFast) != 0; }
inline bool PipeFast() { return (detail::Mask() & detail::kPipeFast) != 0; }
inline bool HeapFast() { return (detail::Mask() & detail::kHeapFast) != 0; }

} // namespace BineShaderMods::DrsPerf
