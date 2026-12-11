// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT

#include "drs_profile.h"
#include "drs_perf_flags.h"

#include <cmath>
#include <limits>
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sys/stat.h>
#include <vector>

#include "implicit_profile.h"
#include "layer_state.h"

namespace BineShaderMods::DrsProfile {
namespace {

std::atomic<uint64_t> g_frames{0};
std::atomic<uint64_t> g_frame_ns{0};
std::atomic<uint64_t> g_last_present_ns{0};
std::atomic<uint64_t> g_last_poll_ns{0};

const char* SlotName(uint32_t slot) {
    static constexpr const char* kNames[kSlotCount] = {
        "push_tmpl", "push_set", "bind_sets", "bind_pipe", "draw",
        "draw_slow", "query",    "dispatch",  "pass",      "vp_sc",
        "proj_jitter",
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

namespace detail {
std::atomic<int8_t> g_enabled{-1};
std::atomic<bool> g_skip_active{false};

std::atomic<int8_t> g_has_native_fs{-1};
Counter g_counters[kSlotCount]{};

[[gnu::noinline]] uint64_t StartScopeSlow() noexcept {
    return Enabled() ? NowNs() : 0;
}

[[gnu::noinline]] void FinishScopeSlow(Slot slot, uint64_t start_ns) noexcept {
    const uint64_t end_ns = NowNs();
    Counter& c = At(slot);
    if (end_ns > start_ns) {
        c.ns.fetch_add(end_ns - start_ns, std::memory_order_relaxed);
    }
    c.calls.fetch_add(1, std::memory_order_relaxed);
}
} // namespace detail

using detail::g_force_off;
using detail::g_ui_split_off;
using detail::g_jitter_off;
using detail::g_jitter_cbv_off;

bool EnabledSlow() {
    static const bool enabled = [] {
        const char* value = ImplicitProfile::Lookup("BINE_DRS_PROFILE", "drs_profile");
        return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
    }();
    detail::g_enabled.store(enabled ? 1 : 0, std::memory_order_release);
    if (enabled) {
        DrsPerf::InvalidateInlineFastGuard();
    }
    return enabled;
}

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
        ns[i] = detail::g_counters[i].ns.exchange(0, std::memory_order_relaxed);
        calls[i] = detail::g_counters[i].calls.exchange(0, std::memory_order_relaxed);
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

std::atomic<int32_t> g_jitter_debug{-1};
int32_t JitterDebug() { return g_jitter_debug.load(std::memory_order_relaxed); }
std::atomic<bool> g_depth_snap_off{false};
bool DepthSnapOff() { return g_depth_snap_off.load(std::memory_order_relaxed); }
std::atomic<bool> g_clear_passthrough{false};
bool ClearPassthrough() { return g_clear_passthrough.load(std::memory_order_relaxed); }
std::atomic<float> g_mip_bias_override{std::numeric_limits<float>::quiet_NaN()};
float MipBiasOverride() { return g_mip_bias_override.load(std::memory_order_relaxed); }
std::atomic<int32_t> g_skip_pass{-1};
int32_t SkipPass() { return g_skip_pass.load(std::memory_order_relaxed); }

std::vector<uint64_t> ParseHexHashList(const char* text) {
    std::vector<uint64_t> out;
    if (text == nullptr || text[0] == '\0') {
        return out;
    }
    const char* p = text;
    while (*p != '\0') {
        while (*p != '\0' && (std::isspace(static_cast<unsigned char>(*p)) != 0 || *p == ',' ||
                              *p == ';')) {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        char* end = nullptr;
        const unsigned long long val = std::strtoull(p, &end, 16);
        if (end != p && (*end == '\0' || std::isspace(static_cast<unsigned char>(*end)) != 0 ||
                         *end == ',' || *end == ';')) {
            if (val != 0) {
                out.push_back(static_cast<uint64_t>(val));
            }
            p = end;
        } else {
            while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p)) == 0 && *p != ',' &&
                   *p != ';') {
                ++p;
            }
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::mutex g_skip_fs_mutex;
std::vector<uint64_t> g_skip_fs;
std::atomic<bool> g_has_skip_fs{false};

bool HasSkipFs() { return g_has_skip_fs.load(std::memory_order_relaxed); }

bool MatchesSkipFs(uint64_t fs_hash) {
    if (fs_hash == 0 || !HasSkipFs()) {
        return false;
    }
    std::scoped_lock guard{g_skip_fs_mutex};
    return std::binary_search(g_skip_fs.begin(), g_skip_fs.end(), fs_hash);
}

bool IsUiFragmentShader(uint64_t fs_hash) {
    if (fs_hash == 0) {
        return false;
    }
    static const std::vector<uint64_t> kUiFsHashes = []() {
        const char* val =
            ImplicitProfile::Lookup("BINE_DRS_UI_FRAGMENT_SHADERS", "ui_fragment_shaders");
        std::vector<uint64_t> list = ParseHexHashList(val);
        if (!list.empty()) {
            Log("bine-shader-mods: drs_viewport: ui_fragment_shaders loaded %zu hash(es)\n",
                list.size());
        }
        return list;
    }();
    return std::binary_search(kUiFsHashes.begin(), kUiFsHashes.end(), fs_hash);
}

static const std::vector<uint64_t>& NativeFsHashes() {
    static const std::vector<uint64_t> hashes = [] {
        auto list = ParseHexHashList(ImplicitProfile::Lookup("BINE_DRS_NATIVE_FS", "drs_native_fs"));
        if (!list.empty()) {
            Log("bine-shader-mods: drs_viewport: drs_native_fs loaded %zu hash(es)\n", list.size());
        }
        return list;
    }();
    return hashes;
}

namespace detail {
bool HasNativeFsSlow() {
    const bool has = !NativeFsHashes().empty();
    g_has_native_fs.store(has ? 1 : 0, std::memory_order_relaxed);
    return has;
}
} // namespace detail

bool IsNativeFs(uint64_t fs_hash) {
    if (!HasNativeFs()) {
        return false;
    }
    const auto& hashes = NativeFsHashes();
    return std::binary_search(hashes.begin(), hashes.end(), fs_hash);
}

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
    if (g_force_off.exchange(off, std::memory_order_acq_rel) != off) {
        DrsPerf::InvalidateInlineFastGuard();
        Log("bine-shader-mods: drs_viewport: runtime DRS %s (%s)\n", off ? "forced off" : "restored",
            path.c_str());
    }
    {
        {
            {
                // Debug: jitter_debug = N: N in 0..99 -> fixed Halton phase N every frame; 100 -> zero offset
                // (jitter code path active); absent -> normal sequence.
                static const std::string jd_path = RuntimeFilePath("jitter_debug");
                int32_t jd = -1;
                struct stat jdst {};
                if (::stat(jd_path.c_str(), &jdst) == 0)
                if (FILE* f = std::fopen(jd_path.c_str(), "r"); f != nullptr) {
                    if (std::fscanf(f, "%d", &jd) != 1) {
                        jd = -1;
                    }
                    std::fclose(f);
                }
                if (g_jitter_debug.exchange(jd, std::memory_order_relaxed) != jd) {
                    Log("bine-shader-mods: drs_viewport: debug jitter_debug=%d\n", jd);
                }
            }
            {
                {
                    {
                        static const std::string mbs_path = RuntimeFilePath("mip_bias_set");
                        float mbs = std::numeric_limits<float>::quiet_NaN();
                        struct stat mbsst {};
                        if (::stat(mbs_path.c_str(), &mbsst) == 0)
                        if (FILE* f = std::fopen(mbs_path.c_str(), "r"); f != nullptr) {
                            if (std::fscanf(f, "%f", &mbs) != 1) {
                                mbs = std::numeric_limits<float>::quiet_NaN();
                            }
                            std::fclose(f);
                        }
                        const float prev = g_mip_bias_override.exchange(mbs, std::memory_order_relaxed);
                        if (!(std::isnan(prev) && std::isnan(mbs)) && prev != mbs) {
                            Log("bine-shader-mods: drs_viewport: debug mip_bias_set=%.3f\n", static_cast<double>(mbs));
                        }
                    }
                    {
                        static const std::string cpt_path = RuntimeFilePath("clear_passthrough");
                        struct stat cpst {};
                        const bool cpt = ::stat(cpt_path.c_str(), &cpst) == 0;
                        if (g_clear_passthrough.exchange(cpt, std::memory_order_relaxed) != cpt) {
                            Log("bine-shader-mods: drs_viewport: debug clear_passthrough=%d\n", cpt ? 1 : 0);
                        }
                    }
                    static const std::string jco_path = RuntimeFilePath("jitter_cbv_off");
                    struct stat jcst {};
                    const bool jco = ::stat(jco_path.c_str(), &jcst) == 0;
                    if (g_jitter_cbv_off.exchange(jco, std::memory_order_relaxed) != jco) {
                        Log("bine-shader-mods: drs_viewport: debug jitter_cbv_off=%d\n", jco ? 1 : 0);
                    }
                }
                static const std::string dso_path = RuntimeFilePath("depth_snap_off");
                struct stat dst {};
                const bool dso = ::stat(dso_path.c_str(), &dst) == 0;
                if (g_depth_snap_off.exchange(dso, std::memory_order_relaxed) != dso) {
                    Log("bine-shader-mods: drs_viewport: debug depth_snap_off=%d\n", dso ? 1 : 0);
                }
            }
            static const std::string jitter_off_path = RuntimeFilePath("jitter_off");
            struct stat jst {};
            const bool jo = ::stat(jitter_off_path.c_str(), &jst) == 0;
            if (g_jitter_off.exchange(jo, std::memory_order_relaxed) != jo) {
                Log("bine-shader-mods: drs_viewport: debug jitter_off=%d\n", jo ? 1 : 0);
            }
        }
        static const std::string split_off_path = RuntimeFilePath("ui_split_off");
        struct stat sst {};
        const bool so = ::stat(split_off_path.c_str(), &sst) == 0;
        if (g_ui_split_off.exchange(so, std::memory_order_relaxed) != so) {
            Log("bine-shader-mods: drs_viewport: debug ui_split_off=%d\n", so ? 1 : 0);
        }
    }
    // Debug: skip_pass holds a 1-based pass index within the frame whose draws are dropped.
    static const std::string skip_path = RuntimeFilePath("skip_pass");
    int32_t skip = -1;
    struct stat skst {};
    if (::stat(skip_path.c_str(), &skst) == 0)
    if (FILE* f = std::fopen(skip_path.c_str(), "r"); f != nullptr) {
        if (std::fscanf(f, "%d", &skip) != 1) {
            skip = -1;
        }
        std::fclose(f);
    }
    // Debug: skip_fs holds whitespace-separated hex fragment-shader hashes whose draws are dropped.
    static const std::string skip_fs_path = RuntimeFilePath("skip_fs");
    std::vector<uint64_t> next_fs;
    struct stat skfsst {};
    if (::stat(skip_fs_path.c_str(), &skfsst) == 0)
    if (FILE* f = std::fopen(skip_fs_path.c_str(), "r"); f != nullptr) {
        char buf[4096];
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        buf[n] = '\0';
        std::fclose(f);
        next_fs = ParseHexHashList(buf);
    }
    // Publish the combined flag before the individual switches: a draw must never see skip_pass
    // already set while SkipDraw() still short-circuits on SkipActive() == false.
    const bool next_skip_active = skip > 0 || !next_fs.empty();
    if (detail::g_skip_active.exchange(next_skip_active, std::memory_order_acq_rel) !=
        next_skip_active) {
        DrsPerf::InvalidateInlineFastGuard();
    }
    if (g_skip_pass.exchange(skip, std::memory_order_relaxed) != skip) {
        Log("bine-shader-mods: drs_viewport: debug skip_pass=%d\n", skip);
    }
    bool fs_changed = false;
    {
        std::scoped_lock guard{g_skip_fs_mutex};
        if (g_skip_fs != next_fs) {
            g_skip_fs = std::move(next_fs);
            g_has_skip_fs.store(!g_skip_fs.empty(), std::memory_order_relaxed);
            fs_changed = true;
        }
    }
    if (fs_changed) {
        Log("bine-shader-mods: drs_viewport: debug skip_fs count=%zu\n",
            g_has_skip_fs.load(std::memory_order_relaxed) ? g_skip_fs.size() : 0);
    }
}

} // namespace BineShaderMods::DrsProfile
