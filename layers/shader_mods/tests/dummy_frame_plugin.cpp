// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: MIT
//
// dummy_frame_plugin: the frame plugin ABI test plugin (frame_plugin.h). It claims the
// upscaler/denoiser/TAA roles, validates the dispatch descriptor the bine layer hands it and:
//   BINE_DUMMY_PLUGIN_MODE=executed  clears the role's output image to a marker (42 denoiser,
//                                    43 upscaler, 44 TAA) and returns EXECUTED, or
//   BINE_DUMMY_PLUGIN_MODE=fallback  returns FALLBACK_NATIVE and writes nothing.
// The test client reads the output image back: 42/43/44 proves the layer suppressed the game's
// dispatch, the native shader's value (7.0) proves it ran. BINE_DUMMY_PLUGIN_LOG appends one line
// per dispatch_*(); BINE_DUMMY_PLUGIN_REQUIRE=channel,... makes query_caps require channels.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#include <vulkan/vulkan.h>

#include "bine/frame_plugin.h"

namespace {

struct PluginState {
    BineFrameHostInfo host_copy{};
    const BineFrameHostInfo* host = nullptr;
    PFN_vkCmdClearColorImage cmd_clear = nullptr;
};

PluginState& State() {
    static PluginState state;
    return state;
}

const char* TierScenarioName(uint32_t tier) {
    switch (tier) {
    case BINE_INPUT_TIER_NATIVE_UPSCALER:
        return "game_upscaler";
    case BINE_INPUT_TIER_TAA_REPLACE:
        return "game_taa";
    case BINE_INPUT_TIER_PARTIAL_SYNTH:
        return "translator_augmented";
    case BINE_INPUT_TIER_SYNTHESIZED_DRS:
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

BineFrameChannel ChannelBit(const std::string& name) {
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
        const BineFrameChannel bit = ChannelBit(name);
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

int32_t QueryCaps(BineFramePluginCaps* out_caps) {
    if (out_caps == nullptr || out_caps->struct_size < BINE_FRAME_PLUGIN_CAPS_MIN_V1_SIZE ||
        out_caps->abi_version != BINE_FRAME_PLUGIN_ABI_VERSION) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    const uint32_t capacity = out_caps->struct_size;
    const uint32_t reported = capacity < sizeof(*out_caps) ? capacity : (uint32_t)sizeof(*out_caps);
    bine_frame_zero(out_caps, reported);
    out_caps->struct_size = reported;
    out_caps->abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
    out_caps->roles = BINE_FRAME_ROLE_UPSCALER | BINE_FRAME_ROLE_RT_DENOISER | BINE_FRAME_ROLE_TAA;
    out_caps->supported_tiers_mask = (1u << BINE_INPUT_TIER_NATIVE_UPSCALER) |
                                     (1u << BINE_INPUT_TIER_TAA_REPLACE) |
                                     (1u << BINE_INPUT_TIER_PARTIAL_SYNTH) |
                                     (1u << BINE_INPUT_TIER_SYNTHESIZED_DRS);
    out_caps->required_channels = RequiredChannels();
    out_caps->desired_channels = bine_frame_channel_bit(BINE_FRAME_CHANNEL_DEPTH) |
                                 bine_frame_channel_bit(BINE_FRAME_CHANNEL_HISTORY_COLOR);
    out_caps->accept_estimated = 1;
    if (const char* abi = std::getenv("BINE_DUMMY_PLUGIN_CAPS_ABI"); abi != nullptr && *abi != '\0') {
        out_caps->abi_version = static_cast<uint32_t>(std::strtoul(abi, nullptr, 10));
    }
    if (const char* size = std::getenv("BINE_DUMMY_PLUGIN_CAPS_SIZE");
        size != nullptr && *size != '\0') {
        out_caps->struct_size = static_cast<uint32_t>(std::strtoul(size, nullptr, 10));
    }
    if (const char* unknown = std::getenv("BINE_DUMMY_PLUGIN_CAPS_UNKNOWN");
        unknown != nullptr && *unknown != '\0') {
        const unsigned long bit = std::strtoul(unknown, nullptr, 10);
        if (bit < 64) {
            out_caps->required_channels |= (static_cast<uint64_t>(1u) << bit);
        }
    }
    return static_cast<int32_t>(VK_SUCCESS);
}

int32_t InitPlugin(const BineFrameHostInfo* host, void** user_ctx) {
    if (host == nullptr || user_ctx == nullptr ||
        host->struct_size < offsetof(BineFrameHostInfo, user_data) + sizeof(host->user_data) ||
        host->abi_version != BINE_FRAME_PLUGIN_ABI_VERSION || host->device == VK_NULL_HANDLE ||
        host->get_device_proc_addr == nullptr) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    PluginState& state = State();
    state.host_copy = BineFrameHostInfo{};
    const size_t copy_size =
        host->struct_size < sizeof(state.host_copy) ? host->struct_size : sizeof(state.host_copy);
    std::memcpy(&state.host_copy, host, copy_size);
    state.host = &state.host_copy;
    state.cmd_clear = reinterpret_cast<PFN_vkCmdClearColorImage>(
        host->get_device_proc_addr(host->device, "vkCmdClearColorImage"));
    if (state.cmd_clear == nullptr) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    *user_ctx = &state;
    LogLine("init abi=1 struct_size=ok mode=" + std::string(Mode()));
    return static_cast<int32_t>(VK_SUCCESS);
}

void ShutdownPlugin(void* /*user_ctx*/) { LogLine("shutdown"); }

BineFrameEvalStatus ClearOutput(PluginState* state, VkCommandBuffer cmd,
                                const BineFrameImage& output, uint32_t flags,
                                const std::string& line, float marker) {
    if (std::strcmp(Mode(), "fallback") == 0) {
        LogLine(line + " status=fallback");
        return BINE_FRAME_EVAL_FALLBACK_NATIVE;
    }
    if ((flags & BINE_FRAME_DISPATCH_IN_RENDER_PASS) != 0u) {
        LogLine(line + " status=fallback reason=in_render_pass");
        return BINE_FRAME_EVAL_FALLBACK_NATIVE;
    }
    VkClearColorValue color{};
    color.float32[0] = marker;
    color.float32[1] = marker;
    color.float32[2] = marker;
    color.float32[3] = 1.0f;
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    const VkImageLayout layout =
        static_cast<VkImageLayout>(output.layout_before) != VK_IMAGE_LAYOUT_UNDEFINED
            ? static_cast<VkImageLayout>(output.layout_before)
            : VK_IMAGE_LAYOUT_GENERAL;
    state->cmd_clear(cmd, output.image, layout, &color, 1, &range);
    LogLine(line + " status=executed marker=" + std::to_string(static_cast<int>(marker)));
    return BINE_FRAME_EVAL_EXECUTED;
}

BineFrameEvalStatus DispatchUpscaler(void* user_ctx, const BineUpscalerDispatchDesc* desc) {
    PluginState* state = static_cast<PluginState*>(user_ctx);
    if (state == nullptr || desc == nullptr ||
        desc->struct_size < sizeof(BineUpscalerDispatchDesc) ||
        desc->abi_version != BINE_FRAME_PLUGIN_ABI_VERSION ||
        desc->inputs.struct_size < sizeof(BineUpscalerInputs) ||
        desc->inputs.abi_version != BINE_FRAME_PLUGIN_ABI_VERSION) {
        LogLine("evaluate invalid_contract");
        return BINE_FRAME_EVAL_ERROR;
    }
    if (bine_frame_image_usable(&desc->output_colour) == 0) {
        LogLine("evaluate missing_output role=upscaler");
        return BINE_FRAME_EVAL_ERROR;
    }
    const std::string line =
        "evaluate role=upscaler frame=" + std::to_string(desc->frame_index) +
        " scenario=" + std::string(TierScenarioName(desc->tier));
    return ClearOutput(state, desc->command_buffer, desc->output_colour, desc->inputs.flags,
                       line, 43.0f);
}

BineFrameEvalStatus DispatchDenoiser(void* user_ctx, const BineRtDenoiserDispatchDesc* desc) {
    PluginState* state = static_cast<PluginState*>(user_ctx);
    if (state == nullptr || desc == nullptr ||
        desc->struct_size < sizeof(BineRtDenoiserDispatchDesc) ||
        desc->abi_version != BINE_FRAME_PLUGIN_ABI_VERSION ||
        desc->inputs.struct_size < sizeof(BineRtDenoiserInputs) ||
        desc->inputs.abi_version != BINE_FRAME_PLUGIN_ABI_VERSION) {
        LogLine("evaluate invalid_contract");
        return BINE_FRAME_EVAL_ERROR;
    }
    if (bine_frame_image_usable(&desc->denoised_out) == 0) {
        LogLine("evaluate missing_output role=denoiser");
        return BINE_FRAME_EVAL_ERROR;
    }
    if (bine_frame_image_usable(&desc->inputs.depth) == 0) {
        LogLine("evaluate missing_depth");
        return BINE_FRAME_EVAL_ERROR;
    }
    const std::string line =
        "evaluate role=denoiser frame=" + std::to_string(desc->frame_index) +
        " scenario=" + std::string(TierScenarioName(desc->tier));
    return ClearOutput(state, desc->command_buffer, desc->denoised_out, desc->inputs.flags,
                       line, 42.0f);
}

const BineFramePluginVtable& Vtable() {
    static const BineFramePluginVtable vtable = [] {
        BineFramePluginVtable v{};
        v.struct_size = sizeof(v);
        v.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
        v.name = "dummy_frame_plugin";
        v.plugin_version = 1;
        v.init = InitPlugin;
        v.shutdown = ShutdownPlugin;
        v.query_caps = QueryCaps;
        v.dispatch_upscaler = DispatchUpscaler;
        v.dispatch_denoiser = DispatchDenoiser;
        return v;
    }();
    return vtable;
}

} // namespace

extern "C" BINE_FRAME_PLUGIN_EXPORT const BineFramePluginVtable* BineFramePluginGetVtable(void) {
    return &Vtable();
}
