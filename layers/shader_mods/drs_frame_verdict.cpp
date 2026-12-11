// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT

#include "drs_frame_verdict.h"
#include "drs_perf_flags.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "drs_profile.h"
#include "layer_state.h"

namespace BineShaderMods::DrsViewport::Verdict {
namespace {

constexpr uint32_t kDefaultInitialVetoFrames = 60;
constexpr uint32_t kDefaultMaxVetoFrames = 480;
constexpr uint32_t kCleanStreakToResetBackoff = 8;

uint32_t ParsePositiveEnv(const char* name, uint32_t fallback) {
    const char* env = std::getenv(name);
    if (env == nullptr || *env == '\0') {
        return fallback;
    }
    char* end = nullptr;
    const unsigned long val = std::strtoul(env, &end, 10);
    if (end == env || val == 0 || val > 1000000ul) {
        return fallback;
    }
    return static_cast<uint32_t>(val);
}

uint32_t InitialVetoFrames() {
    static const uint32_t val =
        ParsePositiveEnv("BINE_DRS_VETO_INITIAL_FRAMES", kDefaultInitialVetoFrames);
    return val;
}

uint32_t MaxVetoFrames() {
    static const uint32_t val = std::max(
        InitialVetoFrames(), ParsePositiveEnv("BINE_DRS_VETO_MAX_FRAMES", kDefaultMaxVetoFrames));
    return val;
}

struct DeviceVerdictState {
    bool has_unresolved = false;
    Reason reason = Reason::MrtBoundary;
    uint32_t reason_w = 0;
    uint32_t reason_h = 0;
    VkFormat reason_fmt = VK_FORMAT_UNDEFINED;
    Reason last_veto_reason = Reason::MrtBoundary;
    Reason last_logged_reason = Reason::MrtBoundary;
    bool veto_logged = false;
    uint32_t logged_mask = 0;

    bool permanent_veto = false;
    uint32_t veto_remaining = 0;
    uint32_t next_veto_duration = 0;
    uint32_t clean_upscaled_streak = 0;
    uint32_t swapchain_w = 0;
    uint32_t swapchain_h = 0;
    /// MixedResolution veto: a frame still sampled a persistent full-resolution scene image.
    bool mixed_persistent_seen = false;
    uint32_t mixed_clean_frames = 0;
};

/// Consecutive frames without a persistent full-resolution scene image that end a
/// MixedResolution veto early (the game is rendering its full scene again).
constexpr uint32_t kMixedCleanFramesToClear = 2;

struct VerdictStore {
    std::mutex mutex;
    std::unordered_map<VkDevice, DeviceVerdictState> devices;
};

// Published in detail::g_vetoed_device_count for inline Vetoed() fast path.

void UpdateVetoedCountLocked(const VerdictStore& store) {
    uint32_t count = 0;
    for (const auto& [dev, st] : store.devices) {
        if (dev != VK_NULL_HANDLE && (st.permanent_veto || st.veto_remaining > 0)) {
            ++count;
        }
    }
    if (detail::g_vetoed_device_count.exchange(count, std::memory_order_acq_rel) != count) {
        DrsPerf::InvalidateInlineFastGuard();
    }
}

VerdictStore& Store() {
    static VerdictStore store;
    return store;
}

bool VetoEnabled() {
    // Read once: Vetoed() runs on every draw.
    static const bool enabled = [] {
        const char* env = std::getenv("BINE_DRS_UNRESOLVED_VETO");
        return env == nullptr || std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

const char* ReasonName(Reason reason) {
    switch (reason) {
    case Reason::MrtBoundary:
        return "mrt_boundary";
    case Reason::IneligibleChainBreak:
        return "ineligible_chain_break";
    case Reason::BlindConsumer:
        return "blind_consumer";
    case Reason::BoundaryFailed:
        return "boundary_failed";
    case Reason::MixedResolution:
        return "mixed_resolution";
    case Reason::HeapUnsupported:
        return "heap_unsupported";
    }
    return "unknown";
}

} // namespace

void NotePermanentDisable(VkDevice device, Reason reason, uint32_t arg0, uint32_t arg1) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    bool should_log = false;
    {
        VerdictStore& store = Store();
        std::scoped_lock guard{store.mutex};
        DeviceVerdictState& st = store.devices[device];
        if (!st.permanent_veto || st.last_veto_reason != reason) {
            st.permanent_veto = true;
            st.last_veto_reason = reason;
            st.veto_remaining = 0;
            should_log = true;
        }
        UpdateVetoedCountLocked(store);
    }
    if (should_log) {
        Log("bine-shader-mods: drs_viewport: disabling DRS permanently for device=%p "
            "(reason=%s, source=%u, heapIndexStride=%u)\n",
            static_cast<void*>(device), ReasonName(reason), arg0, arg1);
    }
}

void NoteUnresolved(VkDevice device, Reason reason, uint32_t w, uint32_t h, VkFormat fmt) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    bool should_log = false;
    {
        VerdictStore& store = Store();
        std::scoped_lock guard{store.mutex};
        DeviceVerdictState& st = store.devices[device];
        if (!st.has_unresolved) {
            st.has_unresolved = true;
            st.reason = reason;
            st.reason_w = w;
            st.reason_h = h;
            st.reason_fmt = fmt;
        }
        const uint32_t bit = 1u << static_cast<uint32_t>(reason);
        if ((st.logged_mask & bit) == 0) {
            st.logged_mask |= bit;
            should_log = true;
        }
    }
    if (should_log) {
        Log("bine-shader-mods: drs_viewport: unresolved frame condition reason=%s %ux%u fmt=%d\n",
            ReasonName(reason), w, h, static_cast<int>(fmt));
    }
}

namespace detail {
std::atomic<uint32_t> g_vetoed_device_count{0};
} // namespace detail

bool VetoedForMixed(VkDevice device) {
    if (device == VK_NULL_HANDLE ||
        detail::g_vetoed_device_count.load(std::memory_order_acquire) == 0 ||
        !VetoEnabled()) {
        return false;
    }
    VerdictStore& store = Store();
    std::scoped_lock guard{store.mutex};
    const auto it = store.devices.find(device);
    return it != store.devices.end() && it->second.veto_remaining > 0 &&
           it->second.last_veto_reason == Reason::MixedResolution;
}

void NoteMixedPersistentSeen(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    VerdictStore& store = Store();
    std::scoped_lock guard{store.mutex};
    store.devices[device].mixed_persistent_seen = true;
}

namespace detail {
bool VetoedSlow(VkDevice device) {
    if (!VetoEnabled()) {
        return false;
    }
    VerdictStore& store = Store();
    std::scoped_lock guard{store.mutex};
    const auto it = store.devices.find(device);
    return it != store.devices.end() &&
           (it->second.permanent_veto || it->second.veto_remaining > 0);
}
} // namespace detail

void OnPresent(VkDevice device, bool upscaled, bool had_drs_scene, uint32_t last_w,
               uint32_t last_h, VkFormat last_fmt, bool passive_3d_scene_returned) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    bool log_enabled = false;
    bool log_expired = false;
    bool log_cleared_on_scene = false;
    uint32_t enabled_frames = 0;
    Reason enabled_reason = Reason::MrtBoundary;
    uint32_t enabled_w = 0;
    uint32_t enabled_h = 0;
    VkFormat enabled_fmt = VK_FORMAT_UNDEFINED;

    {
        VerdictStore& store = Store();
        std::scoped_lock guard{store.mutex};
        DeviceVerdictState& st = store.devices[device];
        const uint32_t initial_frames = InitialVetoFrames();
        const uint32_t max_frames = MaxVetoFrames();
        if (st.next_veto_duration < initial_frames) {
            st.next_veto_duration = initial_frames;
        }
        const bool unresolved = st.has_unresolved || (had_drs_scene && !upscaled);
        const Reason reason = st.has_unresolved ? st.reason : Reason::BoundaryFailed;
        const uint32_t w = st.has_unresolved ? st.reason_w : last_w;
        const uint32_t h = st.has_unresolved ? st.reason_h : last_h;
        const VkFormat fmt = st.has_unresolved ? st.reason_fmt : last_fmt;

        st.has_unresolved = false;
        st.reason_w = 0;
        st.reason_h = 0;
        st.reason_fmt = VK_FORMAT_UNDEFINED;

        if (st.permanent_veto) {
            UpdateVetoedCountLocked(store);
            return;
        }

        if (!VetoEnabled()) {
            st.veto_remaining = 0;
            UpdateVetoedCountLocked(store);
            return;
        }

        const bool persistent_seen = st.mixed_persistent_seen;
        st.mixed_persistent_seen = false;
        if (st.veto_remaining > 0 && st.last_veto_reason == Reason::MixedResolution) {
            // Hold the veto while the game keeps compositing a persistent full-resolution scene
            // image (re-enabling DRS there shows a zoomed corner); end it as soon as the game
            // renders frames without it.
            if (persistent_seen) {
                st.mixed_clean_frames = 0;
                st.veto_remaining = std::max(st.veto_remaining, initial_frames);
            } else if (++st.mixed_clean_frames >= kMixedCleanFramesToClear) {
                st.mixed_clean_frames = 0;
                st.veto_remaining = 0;
                st.veto_logged = false;
                log_cleared_on_scene = true;
            } else {
                --st.veto_remaining;
                if (st.veto_remaining == 0) {
                    log_expired = true;
                }
            }
        } else if (st.veto_remaining > 0) {
            const bool menu_like_veto = st.last_veto_reason == Reason::MrtBoundary ||
                                        st.last_veto_reason == Reason::BoundaryFailed;
            if (menu_like_veto && passive_3d_scene_returned) {
                st.veto_remaining = 0;
                st.veto_logged = false;
                log_cleared_on_scene = true;
            } else {
                --st.veto_remaining;
                if (st.veto_remaining == 0) {
                    log_expired = true;
                }
            }
        } else if (unresolved) {
            st.veto_remaining = st.next_veto_duration;
            st.last_veto_reason = reason;
            st.next_veto_duration = std::min<uint32_t>(st.next_veto_duration * 2u, max_frames);
            st.clean_upscaled_streak = 0;
            if (!st.veto_logged || st.last_logged_reason != reason) {
                st.veto_logged = true;
                st.last_logged_reason = reason;
                log_enabled = true;
                enabled_frames = st.veto_remaining;
                enabled_reason = reason;
                enabled_w = w;
                enabled_h = h;
                enabled_fmt = fmt;
            }
        } else if (upscaled) {
            st.veto_logged = false;
            ++st.clean_upscaled_streak;
            if (st.clean_upscaled_streak >= kCleanStreakToResetBackoff &&
                st.next_veto_duration > initial_frames) {
                st.next_veto_duration = initial_frames;
                st.logged_mask = 0;
            }
        }
        UpdateVetoedCountLocked(store);
    }

    if (log_enabled) {
        Log("bine-shader-mods: drs_viewport: drs veto enabled for %u frames (reason=%s, %ux%u fmt=%d)\n",
            enabled_frames, ReasonName(enabled_reason), enabled_w, enabled_h,
            static_cast<int>(enabled_fmt));
    } else if (log_cleared_on_scene) {
        Log("bine-shader-mods: drs_viewport: drs veto cleared on 3D scene return\n");
    } else if (log_expired) {
        Log("bine-shader-mods: drs_viewport: drs veto expired, resuming DRS\n");
    }
}

void OnSwapchainChanged(VkDevice device, uint32_t width, uint32_t height) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    bool cleared_veto = false;
    {
        VerdictStore& store = Store();
        std::scoped_lock guard{store.mutex};
        DeviceVerdictState& st = store.devices[device];
        const bool same_extent =
            st.swapchain_w != 0 && st.swapchain_h != 0 && st.swapchain_w == width &&
            st.swapchain_h == height;
        if (width != 0 && height != 0) {
            st.swapchain_w = width;
            st.swapchain_h = height;
        }
        // Always clear active veto/backoff on swapchain recreation or resize so scene/menu/mode
        // transitions immediately re-probe DRS cleanly instead of waiting out a stale veto.
        if (st.permanent_veto) {
            UpdateVetoedCountLocked(store);
            return;
        }
        if (st.veto_remaining > 0) {
            cleared_veto = true;
        }
        st.veto_remaining = 0;
        st.next_veto_duration = InitialVetoFrames();
        st.clean_upscaled_streak = 0;
        st.veto_logged = false;
        if (!same_extent) {
            st.logged_mask = 0;
        }
        st.has_unresolved = false;
        UpdateVetoedCountLocked(store);
    }
    if (cleared_veto) {
        Log("bine-shader-mods: drs_viewport: drs veto reset on swapchain change (%ux%u)\n", width,
            height);
    }
}

void GetSummary(VkDevice device, bool* out_vetoed, uint32_t* out_veto_remaining,
                uint32_t* out_next_duration, const char** out_reason) {
    if (out_vetoed != nullptr) {
        *out_vetoed = false;
    }
    if (out_veto_remaining != nullptr) {
        *out_veto_remaining = 0;
    }
    if (out_next_duration != nullptr) {
        *out_next_duration = InitialVetoFrames();
    }
    if (out_reason != nullptr) {
        *out_reason = "none";
    }
    VerdictStore& store = Store();
    std::scoped_lock guard{store.mutex};
    auto it = device != VK_NULL_HANDLE ? store.devices.find(device) : store.devices.begin();
    if (it == store.devices.end()) {
        return;
    }
    const DeviceVerdictState& st = it->second;
    const bool vetoed = st.permanent_veto || (VetoEnabled() && st.veto_remaining > 0);
    if (out_vetoed != nullptr) {
        *out_vetoed = vetoed;
    }
    if (out_veto_remaining != nullptr) {
        *out_veto_remaining = st.permanent_veto ? 0u : st.veto_remaining;
    }
    if (out_next_duration != nullptr) {
        *out_next_duration =
            st.next_veto_duration != 0 ? st.next_veto_duration : InitialVetoFrames();
    }
    if (out_reason != nullptr && vetoed) {
        *out_reason = ReasonName(st.last_veto_reason);
    }
}

void ClearDevice(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    VerdictStore& store = Store();
    std::scoped_lock guard{store.mutex};
    store.devices.erase(device);
    UpdateVetoedCountLocked(store);
}

} // namespace BineShaderMods::DrsViewport::Verdict
