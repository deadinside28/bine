// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "upscale/upscaler_hints.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>

#include "shader/v2/plan/upscale_hints.h"
#include "shim/bb_env.h"

namespace BineCore::Upscale::UpscalerHints {

using GcnV2::Plan::PsMaterialClass;
using GcnV2::Plan::VsRole;

bool Enabled() {
    static const bool on = !bb_env_off("BB_V2_UPSCALE_HINTS");
    return on;
}

bool SmartMipBias() {
    static const bool on = !bb_env_off("BB_V2_SMART_MIP_BIAS");
    return on;
}

u32 ClassifySceneDraw(const BineUpscaleStageHints* vs, const BineUpscaleStageHints* fs,
                      const BineUpscaleDrawStateDesc& state) {
    const bool old_blended = (state.blend != 0) && (state.depth_write == 0) &&
                             (state.small_draw == 0);
    const u32 old_result = old_blended ? BINE_SCENE_DRAW_BLENDED
                           : (state.small_draw != 0) ? BINE_SCENE_DRAW_COMPOSITE
                                                     : BINE_SCENE_DRAW_NONE;
    if (!Enabled() || vs == nullptr ||
        static_cast<VsRole>(vs->vs_role) == VsRole::Unknown) {
        return old_result;
    }
    switch (static_cast<VsRole>(vs->vs_role)) {
    case VsRole::Skybox:
        return BINE_SCENE_DRAW_NONE;
    case VsRole::FullscreenPass:
        return BINE_SCENE_DRAW_COMPOSITE;
    case VsRole::Scene3D: {
        const bool translucent =
            fs != nullptr &&
            static_cast<PsMaterialClass>(fs->ps_class) == PsMaterialClass::TranslucentOrRefractive;
        if (state.depth_write == 0 && ((state.blend != 0) || translucent)) {
            return BINE_SCENE_DRAW_BLENDED;
        }
        return (state.small_draw != 0 && state.blend == 0) ? BINE_SCENE_DRAW_COMPOSITE
                                                           : BINE_SCENE_DRAW_NONE;
    }
    default:
        return old_result;
    }
}

namespace {

struct Counters {
    std::atomic<u64> draws{0};
    std::array<std::atomic<u64>, 5> vs_role{};
    std::array<std::atomic<u64>, 3> ps_class{};
    std::atomic<u64> screen_sampling{0};
    std::atomic<u64> samplers_biased{0};
    std::atomic<u64> samplers_kept_off{0};
};

Counters& State() {
    static Counters counters;
    return counters;
}

bool StatsOn() {
    static const bool on = [] {
        const char* val = bb_env("BB_V2_UPSCALE_HINTS");
        return val != nullptr && std::strcmp(val, "stats") == 0;
    }();
    return on;
}

} // namespace

void NoteDraw(const BineUpscaleStageHints* vs, const BineUpscaleStageHints* fs) {
    if (!StatsOn()) {
        return;
    }
    auto& s = State();
    if (vs != nullptr && vs->vs_role < s.vs_role.size()) {
        s.vs_role[vs->vs_role].fetch_add(1, std::memory_order_relaxed);
    }
    if (fs != nullptr && fs->ps_class < s.ps_class.size()) {
        s.ps_class[fs->ps_class].fetch_add(1, std::memory_order_relaxed);
        s.screen_sampling.fetch_add(fs->screen_sampling ? 1u : 0u, std::memory_order_relaxed);
    }
    if (s.draws.fetch_add(1, std::memory_order_relaxed) % 20000 != 19999) {
        return;
    }
    const auto get = [](const std::atomic<u64>& v) {
        return static_cast<unsigned long long>(v.load(std::memory_order_relaxed));
    };
    std::printf("UpscaleHints: %llu draws; vs Unknown=%llu Scene3D=%llu Skybox=%llu "
                "Fullscreen=%llu Ui2D=%llu; ps Opaque=%llu AlphaTest=%llu Translucent=%llu "
                "screen-sampling=%llu; G-buffer samplers biased=%llu kept at 0=%llu\n",
                get(s.draws), get(s.vs_role[0]), get(s.vs_role[1]), get(s.vs_role[2]),
                get(s.vs_role[3]), get(s.vs_role[4]), get(s.ps_class[0]), get(s.ps_class[1]),
                get(s.ps_class[2]), get(s.screen_sampling), get(s.samplers_biased),
                get(s.samplers_kept_off));
}

void NoteSampler(bool biased) {
    if (!StatsOn()) {
        return;
    }
    (biased ? State().samplers_biased : State().samplers_kept_off)
        .fetch_add(1, std::memory_order_relaxed);
}

} // namespace BineCore::Upscale::UpscalerHints
