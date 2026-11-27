// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT

#include "drs_profile.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>

#include "implicit_profile.h"
#include "layer_state.h"

namespace BineShaderMods::DrsProfile {
namespace {

std::array<Counter, kSlotCount>& Counters() {
    static std::array<Counter, kSlotCount> counters;
    return counters;
}

std::atomic<uint64_t> g_frames{0};
std::atomic<uint64_t> g_frame_ns{0};
std::atomic<uint64_t> g_last_present_ns{0};
std::atomic<bool> g_force_off{false};
std::atomic<uint64_t> g_last_poll_ns{0};

const char* SlotName(uint32_t slot) {
    static constexpr const char* kNames[kSlotCount] = {
        "push_tmpl", "push_set", "bind_sets", "bind_pipe", "draw",
        "draw_slow", "query",    "dispatch",  "pass",      "vp_sc",
    };
    return slot < kSlotCount ? kNames[slot] : "?";
}

} // namespace

std::string RuntimeFilePath(const char* filename) {
    if (const char* value = std::getenv("XDG_RUNTIME_DIR"); value != nullptr && value[0] != '\0') {
        return std::string{value} + "/bine/" + filename;
    }
    if (const char* value = std::getenv("HOME"); value != nullptr && value[0] != '\0') {
        return std::string{value} + "/.cache/bine/" + filename;
    }
    return std::string{"/tmp/bine-overlay/"} + filename;
}

bool Enabled() {
    static const bool enabled = [] {
        const char* value = ImplicitProfile::Lookup("BINE_DRS_PROFILE", "drs_profile");
        return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

Counter& At(Slot slot) { return Counters()[slot]; }

void NotePresent() {
    if (!Enabled()) {
        return;
    }
    const uint64_t now = NowNs();
    const uint64_t last = g_last_present_ns.exchange(now, std::memory_order_relaxed);
    if (last != 0) {
        g_frame_ns.fetch_add(now - last, std::memory_order_relaxed);
        g_frames.fetch_add(1, std::memory_order_relaxed);
    }
}

std::string TakeSummary() {
    if (!Enabled()) {
        return {};
    }
    const uint64_t frames = std::max<uint64_t>(1, g_frames.exchange(0, std::memory_order_relaxed));
    const uint64_t frame_ns = g_frame_ns.exchange(0, std::memory_order_relaxed);
    std::array<uint64_t, kSlotCount> ns{};
    std::array<uint64_t, kSlotCount> calls{};
    uint64_t total_ns = 0;
    for (uint32_t i = 0; i < kSlotCount; ++i) {
        ns[i] = Counters()[i].ns.exchange(0, std::memory_order_relaxed);
        calls[i] = Counters()[i].calls.exchange(0, std::memory_order_relaxed);
        // draw_slow and query are nested inside draw / dispatch / pass: not added twice.
        if (i != kDrawSlow && i != kQueryBound) {
            total_ns += ns[i];
        }
    }
    char buf[700];
    int pos = std::snprintf(buf, sizeof(buf), "prof force_off=%d frame_ms=%.2f layer_us=%.0f",
                            ForceOff() ? 1 : 0,
                            static_cast<double>(frame_ns) / 1e6 / static_cast<double>(frames),
                            static_cast<double>(total_ns) / 1e3 / static_cast<double>(frames));
    for (uint32_t i = 0; i < kSlotCount && pos > 0 && static_cast<size_t>(pos) < sizeof(buf);
         ++i) {
        // Per frame: microseconds / calls.
        pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos), " %s=%.0f/%.0f",
                             SlotName(i),
                             static_cast<double>(ns[i]) / 1e3 / static_cast<double>(frames),
                             static_cast<double>(calls[i]) / static_cast<double>(frames));
    }
    return buf;
}

std::atomic<int32_t> g_skip_pass{-1};
int32_t SkipPass() { return g_skip_pass.load(std::memory_order_relaxed); }

bool ForceOff() { return g_force_off.load(std::memory_order_relaxed); }

void PollForceOff() {
    const uint64_t now = NowNs();
    const uint64_t last = g_last_poll_ns.load(std::memory_order_relaxed);
    if (last != 0 && now - last < 250000000ull) {
        return;
    }
    g_last_poll_ns.store(now, std::memory_order_relaxed);
    static const std::string path = RuntimeFilePath("drs_force_off");
    struct stat st {};
    const bool off = ::stat(path.c_str(), &st) == 0;
    if (g_force_off.exchange(off, std::memory_order_relaxed) != off) {
        Log("bine-shader-mods: drs_viewport: runtime DRS %s (%s)\n", off ? "forced off" : "restored",
            path.c_str());
    }
    // Debug: skip_pass holds a 1-based pass index within the frame whose draws are dropped.
    static const std::string skip_path = RuntimeFilePath("skip_pass");
    int32_t skip = -1;
    if (FILE* f = std::fopen(skip_path.c_str(), "r"); f != nullptr) {
        if (std::fscanf(f, "%d", &skip) != 1) {
            skip = -1;
        }
        std::fclose(f);
    }
    if (g_skip_pass.exchange(skip, std::memory_order_relaxed) != skip) {
        Log("bine-shader-mods: drs_viewport: debug skip_pass=%d\n", skip);
    }
}

} // namespace BineShaderMods::DrsProfile
