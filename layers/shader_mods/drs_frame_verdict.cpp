// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT

#include "drs_frame_verdict.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "layer_state.h"

namespace BineShaderMods::DrsViewport::Verdict {
namespace {

constexpr uint32_t kInitialVetoFrames = 300;
constexpr uint32_t kMaxVetoFrames = 3600;

struct DeviceVerdictState {
    bool has_unresolved = false;
    Reason reason = Reason::MrtBoundary;
    uint32_t reason_w = 0;
    uint32_t reason_h = 0;
    VkFormat reason_fmt = VK_FORMAT_UNDEFINED;
    uint32_t logged_mask = 0;

    uint32_t veto_remaining = 0;
    uint32_t next_veto_duration = kInitialVetoFrames;
};

struct VerdictStore {
    std::mutex mutex;
    std::unordered_map<VkDevice, DeviceVerdictState> devices;
};

VerdictStore& Store() {
    static VerdictStore store;
    return store;
}

bool VetoEnabled() {
    const char* env = std::getenv("BINE_DRS_UNRESOLVED_VETO");
    return env == nullptr || std::strcmp(env, "0") != 0;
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
    }
    return "unknown";
}

} // namespace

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

bool Vetoed(VkDevice device) {
    if (device == VK_NULL_HANDLE || !VetoEnabled()) {
        return false;
    }
    VerdictStore& store = Store();
    std::scoped_lock guard{store.mutex};
    const auto it = store.devices.find(device);
    return it != store.devices.end() && it->second.veto_remaining > 0;
}

void OnPresent(VkDevice device, bool upscaled, bool had_drs_scene) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    bool log_enabled = false;
    bool log_expired = false;
    uint32_t enabled_frames = 0;
    Reason enabled_reason = Reason::MrtBoundary;
    uint32_t enabled_w = 0;
    uint32_t enabled_h = 0;
    VkFormat enabled_fmt = VK_FORMAT_UNDEFINED;

    {
        VerdictStore& store = Store();
        std::scoped_lock guard{store.mutex};
        DeviceVerdictState& st = store.devices[device];
        const bool unresolved = st.has_unresolved || (had_drs_scene && !upscaled);
        const Reason reason =
            st.has_unresolved ? st.reason : Reason::BoundaryFailed;
        const uint32_t w = st.reason_w;
        const uint32_t h = st.reason_h;
        const VkFormat fmt = st.reason_fmt;

        st.has_unresolved = false;
        st.reason_w = 0;
        st.reason_h = 0;
        st.reason_fmt = VK_FORMAT_UNDEFINED;

        if (!VetoEnabled()) {
            st.veto_remaining = 0;
            return;
        }

        if (st.veto_remaining > 0) {
            --st.veto_remaining;
            if (st.veto_remaining == 0) {
                log_expired = true;
            }
        } else if (unresolved) {
            st.veto_remaining = st.next_veto_duration;
            st.next_veto_duration = std::min<uint32_t>(st.next_veto_duration * 2u, kMaxVetoFrames);
            log_enabled = true;
            enabled_frames = st.veto_remaining;
            enabled_reason = reason;
            enabled_w = w;
            enabled_h = h;
            enabled_fmt = fmt;
        }
    }

    if (log_enabled) {
        Log("bine-shader-mods: drs_viewport: drs veto enabled for %u frames (reason=%s, %ux%u fmt=%d)\n",
            enabled_frames, ReasonName(enabled_reason), enabled_w, enabled_h,
            static_cast<int>(enabled_fmt));
    } else if (log_expired) {
        Log("bine-shader-mods: drs_viewport: drs veto expired, resuming DRS\n");
    }
}

void ClearDevice(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    VerdictStore& store = Store();
    std::scoped_lock guard{store.mutex};
    store.devices.erase(device);
}

} // namespace BineShaderMods::DrsViewport::Verdict
