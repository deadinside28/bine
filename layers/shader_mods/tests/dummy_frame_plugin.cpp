// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// dummy_frame_plugin: the frame pipeline SDK test plugin (frame_pipeline_sdk.h). It claims the
// upscaler/denoiser/TAA roles, validates the contract the bine layer hands it and either
//   BINE_DUMMY_PLUGIN_MODE=executed  clears the role's output image to a marker (42 denoiser,
//                                    43 upscaler, 44 TAA) and returns EXECUTED, or
//   BINE_DUMMY_PLUGIN_MODE=fallback  returns FALLBACK_NATIVE and writes nothing.
// The test client reads the output image back: 42/43/44 proves the layer suppressed the game's
// dispatch, the native shader's value (7.0) proves it ran. BINE_DUMMY_PLUGIN_LOG appends one line
// per evaluate(); BINE_DUMMY_PLUGIN_REQUIRE=channel,... makes query_caps require channels, so the
// layer's "not enough channels -> fallback" path can be tested too.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#include <vulkan/vulkan.h>

#include "bine/frame_pipeline_sdk.h"

namespace {

struct PluginState {
    const bine_frame_host_v1_t* host = nullptr;
    PFN_vkCmdClearColorImage cmd_clear = nullptr;
};

PluginState& State() {
    static PluginState state;
    return state;
}

const char* RoleName(bine_frame_role_bits_t role) {
    switch (role) {
    case BINE_FRAME_ROLE_UPSCALER:
        return "upscaler";
    case BINE_FRAME_ROLE_DENOISER:
        return "denoiser";
    case BINE_FRAME_ROLE_TAA:
        return "taa";
    case BINE_FRAME_ROLE_FRAME_GEN:
        return "frame_gen";
    default:
        return "none";
    }
}

const char* ScenarioName(bine_frame_scenario_t scenario) {
    switch (scenario) {
    case BINE_FRAME_SCENARIO_GAME_UPSCALER:
        return "game_upscaler";
    case BINE_FRAME_SCENARIO_GAME_TAA:
        return "game_taa";
    case BINE_FRAME_SCENARIO_TRANSLATOR_AUGMENTED:
        return "translator_augmented";
    case BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER:
        return "synthesized_layer";
    default:
        return "unknown";
    }
}

void LogLine(const std::string& line) {
    const char* path = std::getenv("BINE_DUMMY_PLUGIN_LOG");
    if (path == nullptr || path[0] == '\0') {
        return;
    }
    std::ofstream file(path, std::ios::app);
    file << line << '\n';
}

bine_frame_channel_t ChannelBit(const std::string& name) {
    if (name == "depth") {
        return BINE_FRAME_CHANNEL_DEPTH;
    }
    if (name == "color_unresolved") {
        return BINE_FRAME_CHANNEL_COLOR_UNRESOLVED;
    }
    if (name == "output_color") {
        return BINE_FRAME_CHANNEL_OUTPUT_COLOR;
    }
    if (name == "denoised_output") {
        return BINE_FRAME_CHANNEL_DENOISED_OUTPUT;
    }
    if (name == "exposure") {
        return BINE_FRAME_CHANNEL_EXPOSURE;
    }
    if (name == "history_color") {
        return BINE_FRAME_CHANNEL_HISTORY_COLOR;
    }
    if (name == "motion_vectors") {
        return BINE_FRAME_CHANNEL_MOTION_VECTORS;
    }
    if (name == "normals_roughness") {
        return BINE_FRAME_CHANNEL_NORMALS_ROUGHNESS;
    }
    return BINE_FRAME_CHANNEL_COUNT;
}

uint32_t CountQuality(const bine_frame_contract_t* contract, bine_channel_quality_t quality) {
    uint32_t count = 0;
    for (uint32_t channel = 0; channel < BINE_FRAME_CHANNEL_IMAGE_COUNT; ++channel) {
        if (bine_frame_contract_quality(contract, static_cast<bine_frame_channel_t>(channel)) ==
            quality) {
            ++count;
        }
    }
    return count;
}

uint64_t RequiredChannels() {
    const char* value = std::getenv("BINE_DUMMY_PLUGIN_REQUIRE");
    if (value == nullptr || value[0] == '\0') {
        return 0;
    }
    uint64_t mask = 0;
    std::string text = value;
    size_t begin = 0;
    while (begin <= text.size()) {
        const size_t comma = text.find(',', begin);
        const std::string name =
            text.substr(begin, comma == std::string::npos ? std::string::npos : comma - begin);
        const bine_frame_channel_t bit = ChannelBit(name);
        if (bit != BINE_FRAME_CHANNEL_COUNT) {
            mask |= bine_frame_channel_bit(bit);
        }
        if (comma == std::string::npos) {
            break;
        }
        begin = comma + 1;
    }
    return mask;
}

const char* Mode() {
    const char* mode = std::getenv("BINE_DUMMY_PLUGIN_MODE");
    return mode != nullptr && mode[0] != '\0' ? mode : "executed";
}

VkResult QueryCaps(bine_frame_plugin_caps_t* out_caps) {
    if (out_caps == nullptr || out_caps->struct_size < BINE_FRAME_PLUGIN_CAPS_MIN_V1_SIZE ||
        out_caps->abi_version != BINE_FRAME_PIPELINE_SDK_VERSION) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // The host passes sizeof(bine_frame_plugin_caps_t) as the buffer capacity; a newer host may
    // pass more, an older/newer plugin must never write past it.
    const uint32_t capacity = out_caps->struct_size;
    const uint32_t reported = capacity < sizeof(*out_caps) ? capacity : sizeof(*out_caps);
    bine_frame_zero(out_caps, reported);
    out_caps->struct_size = reported;
    out_caps->abi_version = BINE_FRAME_PIPELINE_SDK_VERSION;
    out_caps->roles = BINE_FRAME_ROLE_UPSCALER | BINE_FRAME_ROLE_DENOISER | BINE_FRAME_ROLE_TAA;
    out_caps->required_channels = RequiredChannels();
    out_caps->desired_channels = bine_frame_channel_bit(BINE_FRAME_CHANNEL_DEPTH) |
                                 bine_frame_channel_bit(BINE_FRAME_CHANNEL_HISTORY_COLOR);
    out_caps->accept_estimated = 1;
    // Negative-test hooks: the host must reject mismatched ABI/struct_size and run the native pass.
    if (const char* abi = std::getenv("BINE_DUMMY_PLUGIN_CAPS_ABI"); abi != nullptr && *abi != '\0') {
        out_caps->abi_version = static_cast<uint32_t>(std::strtoul(abi, nullptr, 10));
    }
    if (const char* size = std::getenv("BINE_DUMMY_PLUGIN_CAPS_SIZE");
        size != nullptr && *size != '\0') {
        out_caps->struct_size = static_cast<uint32_t>(std::strtoul(size, nullptr, 10));
    }
    if (const char* unknown = std::getenv("BINE_DUMMY_PLUGIN_CAPS_UNKNOWN");
        unknown != nullptr && *unknown != '\0') {
        // A channel bit this SDK does not know: the host must reject the caps, not read past the
        // table (bine_frame_channel_bit clamps at 64).
        const unsigned long bit = std::strtoul(unknown, nullptr, 10);
        if (bit < 64) {
            out_caps->required_channels |= (static_cast<uint64_t>(1u) << bit);
        }
    }
    return VK_SUCCESS;
}

VkResult InitPlugin(const bine_frame_host_v1_t* host, void** user_ctx) {
    if (host == nullptr || user_ctx == nullptr ||
        host->struct_size < sizeof(bine_frame_host_v1_t) ||
        host->abi_version != BINE_FRAME_PIPELINE_SDK_VERSION || host->device == VK_NULL_HANDLE ||
        host->get_device_proc_addr == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    PluginState& state = State();
    state.host = host;
    state.cmd_clear = reinterpret_cast<PFN_vkCmdClearColorImage>(
        host->get_device_proc_addr(host->device, "vkCmdClearColorImage"));
    if (state.cmd_clear == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *user_ctx = &state;
    LogLine("init abi=1 struct_size=ok mode=" + std::string(Mode()));
    return VK_SUCCESS;
}

void ShutdownPlugin(void* /*user_ctx*/) { LogLine("shutdown"); }

bine_frame_eval_status_t Evaluate(void* user_ctx, VkCommandBuffer cmd,
                                  const bine_frame_contract_t* contract) {
    PluginState* state = static_cast<PluginState*>(user_ctx);
    if (state == nullptr || contract == nullptr ||
        contract->struct_size < sizeof(bine_frame_contract_t) ||
        contract->abi_version != BINE_FRAME_PIPELINE_SDK_VERSION) {
        LogLine("evaluate invalid_contract");
        return BINE_FRAME_EVAL_ERROR;
    }
    const bine_frame_channel_t output =
        contract->active_role == BINE_FRAME_ROLE_DENOISER ? BINE_FRAME_CHANNEL_DENOISED_OUTPUT
                                                          : BINE_FRAME_CHANNEL_OUTPUT_COLOR;
    const bool has_output = bine_frame_contract_has_channel(contract, output) != 0;
    const bool has_depth = bine_frame_contract_has_channel(contract, BINE_FRAME_CHANNEL_DEPTH) != 0;
    if (!has_output) {
        LogLine("evaluate missing_output role=" + std::string(RoleName(contract->active_role)));
        return BINE_FRAME_EVAL_ERROR;
    }
    if (contract->active_role == BINE_FRAME_ROLE_DENOISER && !has_depth) {
        LogLine("evaluate missing_depth");
        return BINE_FRAME_EVAL_ERROR;
    }

    std::string line = "evaluate role=" + std::string(RoleName(contract->active_role)) +
                       " frame=" + std::to_string(contract->frame_index) +
                       " scenario=" + std::string(ScenarioName(
                                        static_cast<bine_frame_scenario_t>(contract->scenario))) +
                       " exact=" + std::to_string(CountQuality(contract, BINE_CHANNEL_EXACT)) +
                       " estimated=" +
                       std::to_string(CountQuality(contract, BINE_CHANNEL_ESTIMATED)) +
                       " missing=" +
                       std::to_string(CountQuality(contract, BINE_CHANNEL_MISSING));
    if (std::strcmp(Mode(), "fallback") == 0) {
        LogLine(line + " status=fallback");
        return BINE_FRAME_EVAL_FALLBACK_NATIVE;
    }

    const bine_frame_image_slot_t* slot = bine_frame_contract_channel_const(contract, output);
    if (slot == nullptr || slot->struct_size < sizeof(*slot) ||
        slot->abi_version != BINE_FRAME_PIPELINE_SDK_VERSION) {
        LogLine("evaluate invalid_output_slot");
        return BINE_FRAME_EVAL_ERROR;
    }
    if ((contract->flags & BINE_FRAME_CONTRACT_IN_RENDER_PASS) != 0u) {
        // vkCmdClearColorImage is illegal inside a render pass; this test plugin only knows the
        // compute path, so it declines instead of recording an invalid command.
        LogLine(line + " status=fallback reason=in_render_pass");
        return BINE_FRAME_EVAL_FALLBACK_NATIVE;
    }
    VkClearColorValue color{};
    const float marker = contract->active_role == BINE_FRAME_ROLE_DENOISER ? 42.0f
                         : contract->active_role == BINE_FRAME_ROLE_TAA    ? 44.0f
                                                                           : 43.0f;
    color.float32[0] = marker;
    color.float32[1] = marker;
    color.float32[2] = marker;
    color.float32[3] = 1.0f;
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    const VkImageLayout layout = slot->layout_before != VK_IMAGE_LAYOUT_UNDEFINED
                                     ? slot->layout_before
                                     : VK_IMAGE_LAYOUT_GENERAL;
    state->cmd_clear(cmd, slot->image, layout, &color, 1, &range);
    LogLine(line + " status=executed marker=" + std::to_string(static_cast<int>(marker)));
    return BINE_FRAME_EVAL_EXECUTED;
}

const bine_frame_plugin_v1_t kPlugin = {
    sizeof(bine_frame_plugin_v1_t),
    BINE_FRAME_PIPELINE_SDK_VERSION,
    "dummy_frame_plugin",
    1,
    0,
    QueryCaps,
    InitPlugin,
    ShutdownPlugin,
    Evaluate,
};

} // namespace

extern "C" __attribute__((visibility("default"))) const bine_frame_plugin_v1_t*
bine_frame_plugin_get_v1(void) {
    return &kPlugin;
}
