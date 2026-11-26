// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: the frame contract builder (frame_pipeline_sdk.h, shader_frames.h). It turns a
// recorded pass/dispatch, its roles, attachments and bound descriptor images into one
// bine_frame_contract_t, chooses the frame scenario (GAME_UPSCALER, GAME_TAA,
// TRANSLATOR_AUGMENTED or SYNTHESIZED_LAYER) and fills every channel with the quality the layer
// can honestly claim: EXACT for a resource the game/translator really bound, ESTIMATED for a
// layer heuristic (jitter, history, camera), MISSING for what is not there.
//
// The mapping is deliberately transparent: a resource is EXACT only when its VkImage has a view
// that the pass (or an earlier pass of the same frame) bound; no image is invented. Translator
// metadata (BINE_FRAME_CAMERA_META) can raise the scalar/matrix channels to EXACT.

#pragma once

#include <string>
#include <vector>

#include "bine/frame_pipeline_sdk.h"
#include "shader_frames.h"

namespace BineShaderMods::FramePipeline {

struct ChannelQuality {
    const char* name = nullptr;
    bine_channel_quality_t quality = BINE_CHANNEL_MISSING;
};

/// The contract plus what the JSON log needs that is not part of the ABI struct.
struct BuiltContract {
    bine_frame_contract_t contract{};
    std::vector<ChannelQuality> channels; ///< image channels that are present
    bine_channel_quality_t jitter = BINE_CHANNEL_MISSING;
    bine_channel_quality_t camera = BINE_CHANNEL_MISSING;
    uint32_t exact = 0;
    uint32_t estimated = 0;
    uint32_t missing = 0;
};

/// BINE_FRAME_SCENARIO_HINT, or UNKNOWN when the layer should derive the scenario from the frame.
bine_frame_scenario_t ScenarioFromEnv();

/// Whether translator metadata is configured (the hint or BINE_FRAME_CAMERA_META).
bool TranslatorMetadata();

/// Bit of a role name from shader_roles.h ("denoiser", "taa", "compute_upscaler", "upscaler").
bine_frame_role_bits_t RoleBit(const std::string& role);

const char* RoleName(bine_frame_role_bits_t role);
const char* ScenarioName(bine_frame_scenario_t scenario);
const char* ChannelName(bine_frame_channel_t channel);

/// Fills the contract from the recorded pass. `active_role` is the strongest role of the bound
/// pipeline (empty when unknown); `scenario` comes from the frame tracker.
BuiltContract Build(const Frames::FrameInterceptInput& input, const char* active_role,
                    bine_frame_scenario_t scenario);

/// One JSONL line for BINE_SHADER_CATALOG (check_json.py-compatible): the scenario, the active
/// role, the per-channel qualities and what the plugin did with the pass.
std::string ContractJson(const BuiltContract& built, const Frames::FrameInterceptInput& input,
                         const char* active_role, const char* mode, const char* plugin,
                         const char* status, bool replace);

} // namespace BineShaderMods::FramePipeline
