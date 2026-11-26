// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: where a recorded pass meets the frame pipeline. shader_frames.cpp records the
// pass (roles, attachments, bound descriptor images) and calls Intercept() once for a graphics
// pass and once per compute dispatch; this file chooses the scenario from the frame history,
// builds the contract (frame_contract.h), asks the plugin (frame_plugin_host.h) and, when the
// catalog file is open, writes the frame_contract line to BINE_SHADER_CATALOG.
//
// The scenario is a per-frame heuristic, not a promise: the first denoiser/upscaler pass makes the
// frame GAME_UPSCALER, a same-resolution temporal pass without one makes it GAME_TAA, translator
// metadata overrides both, and a legacy frame without any of those roles is SYNTHESIZED_LAYER.
// A pass earlier in the same frame can therefore be logged with the scenario the frame had before
// the later role appeared.

#include "frame_intercept.h"

#include <mutex>
#include <string>

#include "frame_contract.h"
#include "frame_plugin_host.h"
#include "overlay_model.h"
#include "overlay_render.h"
#include "shader_catalog.h"
#include "synthesized_upscale.h"

namespace BineShaderMods::FramePipeline {

namespace {

struct ScenarioTracker {
    std::mutex mutex;
    uint64_t frame = 0;
    bool saw_upscaler = false;
    bool saw_denoiser = false;
    bool saw_taa = false;
    bool executed_in_frame = false;
};

ScenarioTracker& Tracker() {
    static ScenarioTracker tracker;
    return tracker;
}

bine_frame_scenario_t NextScenario(uint64_t frame, bine_frame_role_bits_t role) {
    const bine_frame_scenario_t hinted = ScenarioFromEnv();
    if (hinted != BINE_FRAME_SCENARIO_UNKNOWN) {
        return hinted;
    }
    if (TranslatorMetadata()) {
        return BINE_FRAME_SCENARIO_TRANSLATOR_AUGMENTED;
    }
    if (Synthesized::IsDrsPreUiInsertion() ||
        (Synthesized::Active() &&
         Synthesized::GetScaleMode() == Synthesized::ScaleMode::kDrsViewport)) {
        return BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER;
    }
    ScenarioTracker& tracker = Tracker();
    std::scoped_lock guard{tracker.mutex};
    if (tracker.frame != frame) {
        tracker.frame = frame;
        tracker.saw_upscaler = false;
        tracker.saw_denoiser = false;
        tracker.saw_taa = false;
        tracker.executed_in_frame = false;
    }
    const bool upscaler = (role & BINE_FRAME_ROLE_UPSCALER) != 0;
    const bool denoiser = (role & BINE_FRAME_ROLE_DENOISER) != 0;
    const bool taa = (role & BINE_FRAME_ROLE_TAA) != 0;
    tracker.saw_upscaler = tracker.saw_upscaler || upscaler;
    tracker.saw_denoiser = tracker.saw_denoiser || denoiser;
    tracker.saw_taa = tracker.saw_taa || taa;
    if (tracker.saw_upscaler || tracker.saw_denoiser) {
        return BINE_FRAME_SCENARIO_GAME_UPSCALER;
    }
    if (tracker.saw_taa) {
        return BINE_FRAME_SCENARIO_GAME_TAA;
    }
    return BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER;
}

/// The strongest role of the pass, and the role bit the plugin would claim (0 when the pass is
/// not an upscaler/TAA/denoiser candidate).
const char* PickRole(const Frames::FrameInterceptInput& input, bine_frame_role_bits_t* bits) {
    *bits = BINE_FRAME_ROLE_NONE;
    if (input.roles.empty()) {
        return "";
    }
    for (const RoleVerdict& verdict : input.roles) {
        const bine_frame_role_bits_t bit = RoleBit(verdict.role);
        if (bit != BINE_FRAME_ROLE_NONE) {
            *bits = bit;
            return verdict.role.c_str();
        }
    }
    return input.roles[0].role.c_str();
}

} // namespace

namespace {

bool InterceptImpl(const Frames::FrameInterceptInput& input, VkCommandBuffer command_buffer,
                   bool allow_deferred) {
    if (!input.valid) {
        return false;
    }
    if (!Catalog::FileEnabled() && !Requested()) {
        return false;
    }
    bine_frame_role_bits_t role_bits = BINE_FRAME_ROLE_NONE;
    const char* role = PickRole(input, &role_bits);
    const bine_frame_scenario_t scenario = NextScenario(input.frame, role_bits);
    // Scenario 4: a legacy frame with a split resolution has no upscaler pass of its own. A
    // full-screen compute pass (or a graphics composite whose commands the layer executes after
    // the pass) that reads the low-res colour and writes the display-sized target becomes the
    // insertion point (never a ui_2d/final/swapchain pass). The scenario is decided above with
    // the original role, so the synthesized pass does not promote the frame to GAME_UPSCALER.
    if (scenario == BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER && role_bits == BINE_FRAME_ROLE_NONE &&
        (allow_deferred ? Synthesized::GraphicsCompositeCandidate(input)
                        : Synthesized::IsInsertionPoint(input))) {
        role = "upscaler";
        role_bits = BINE_FRAME_ROLE_UPSCALER;
    }
    Synthesized::NotePass(input);
    const bool role_allowed = RoleAllowed(role_bits);
    const bool write_catalog = Catalog::FileEnabled() && Frames::CapturingContract(input.frame);
    if (!role_allowed && !write_catalog) {
        const HostStatus status = Requested() ? HostStatus::kNotTarget : HostStatus::kOff;
        bool report_status = true;
        {
            ScenarioTracker& tracker = Tracker();
            std::scoped_lock guard{tracker.mutex};
            if (tracker.frame != input.frame) {
                tracker.frame = input.frame;
                tracker.saw_upscaler = false;
                tracker.saw_denoiser = false;
                tracker.saw_taa = false;
                tracker.executed_in_frame = false;
            }
            if (status == HostStatus::kNotTarget && tracker.executed_in_frame) {
                report_status = false;
            }
        }
        if (report_status) {
            Overlay::NotePluginStatus(static_cast<int>(status));
        }
        if (scenario == BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER &&
            status == HostStatus::kNotTarget) {
            Synthesized::LogRejection(input, StatusName(status));
        }
        return false;
    }

    const BuiltContract built = Build(input, role, scenario);

    HostResult result;
    // The menu's "upscaler off" disables the layer's own upscaler plugin through
    // Overlay::SuppressFramePlugin(), not every third-party plugin that happens to claim the
    // upscaler role: a profile's denoiser/custom plugin keeps its roles.
    if (role_allowed) {
        result = Evaluate(input.device, command_buffer, built.contract);
    } else {
        result.status = Requested() ? HostStatus::kNotTarget : HostStatus::kOff;
    }
    bool report_status = true;
    {
        ScenarioTracker& tracker = Tracker();
        std::scoped_lock guard{tracker.mutex};
        if (tracker.frame != input.frame) {
            tracker.frame = input.frame;
            tracker.saw_upscaler = false;
            tracker.saw_denoiser = false;
            tracker.saw_taa = false;
            tracker.executed_in_frame = false;
        }
        if (result.status == HostStatus::kExecuted) {
            tracker.executed_in_frame = true;
        } else if (result.status == HostStatus::kNotTarget && tracker.executed_in_frame) {
            report_status = false;
        }
    }
    if (report_status) {
        Overlay::NotePluginStatus(static_cast<int>(result.status));
    }
    if (result.replace && scenario == BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER) {
        // One synthesized upscale per frame: every later pass reads its output, not the scene.
        Synthesized::NoteUpscaleExecuted(input.frame, input.owner_command_buffer);
    }
    if (Catalog::FileEnabled() && Frames::CapturingContract(input.frame)) {
        Catalog::AppendLine(ContractJson(built, input, role, ModeName(), result.plugin.c_str(),
                                         StatusName(result.status), result.replace));
    }
    if (scenario == BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER &&
        (result.status == HostStatus::kNotTarget || result.status == HostStatus::kSkipChannels)) {
        Synthesized::LogRejection(input, StatusName(result.status));
    }
    return result.replace;
}

} // namespace

bool Intercept(const Frames::FrameInterceptInput& input) {
    return InterceptImpl(input, input.command_buffer, false);
}

bool InterceptDeferred(const Frames::FrameInterceptInput& input, VkCommandBuffer deferred) {
    Frames::FrameInterceptInput copy = input;
    copy.deferred = true;
    copy.command_buffer = deferred;
    return InterceptImpl(copy, deferred, true);
}

void Reset() {
    ScenarioTracker& tracker = Tracker();
    {
        std::scoped_lock guard{tracker.mutex};
        tracker.frame = 0;
        tracker.saw_upscaler = false;
        tracker.saw_denoiser = false;
        tracker.saw_taa = false;
    }
    ResetPlugin();
}

} // namespace BineShaderMods::FramePipeline
