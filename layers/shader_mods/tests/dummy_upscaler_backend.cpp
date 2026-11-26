// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// test-only external upscaler backend for the open bine ABI (include/bine/upscaler_backend_abi.h).
// It records one compute dispatch that encodes the plugin-synthesized motion/reactive channels into
// the output, and appends the ABI arguments (assets dir, jitter, extents, formats) to
// BINE_DUMMY_LOG so the shell test can prove what crossed the bridge.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "bine/upscaler_backend_abi.h"

#if defined(_WIN32)
#define BINE_BACKEND_EXPORT extern "C" __declspec(dllexport)
#else
#define BINE_BACKEND_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

struct State {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    std::string log_path;
    std::string assets;
};

State& GetState() {
    static State state;
    return state;
}

template <typename T>
T GetDevice(const State& state, const char* name) {
    return reinterpret_cast<T>(state.gdpa(state.device, name));
}

void LogLine(const bine_upscaler_dispatch_t* dispatch, const State& /*state*/) {
    const char* path = std::getenv("BINE_DUMMY_LOG");
    if (path == nullptr || path[0] == '\0') {
        return;
    }
    FILE* file = std::fopen(path, "a");
    if (file == nullptr) {
        return;
    }
    std::fprintf(file,
                 "assets=%s jitter=%.4f,%.4f render=%ux%u display=%ux%u color=%d depth=%d "
                 "motion=%d reactive=%d output=%d flags=0x%x reset=%u frame=%llu\n",
                 dispatch->assets_dir != nullptr ? dispatch->assets_dir : "",
                 dispatch->jitter_px[0], dispatch->jitter_px[1], dispatch->render_width,
                 dispatch->render_height, dispatch->display_width, dispatch->display_height,
                 static_cast<int>(dispatch->color.format),
                 static_cast<int>(dispatch->depth.format),
                 static_cast<int>(dispatch->motion.format),
                 static_cast<int>(dispatch->reactive.format),
                 static_cast<int>(dispatch->output.format), dispatch->flags, dispatch->reset,
                 static_cast<unsigned long long>(bine_upscaler_dispatch_frame_index(dispatch)));
    std::fclose(file);
}

bool LoadSpirv(const char* path, std::vector<uint32_t>* words) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return false;
    }
    const std::streamsize bytes = file.tellg();
    if (bytes <= 0 || bytes % 4 != 0) {
        return false;
    }
    words->resize(static_cast<size_t>(bytes) / 4);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(words->data()), bytes);
    return true;
}

VkResult Init(const bine_upscaler_host_v1_t* host, const char* assets_dir, void** user_ctx) {
    if (host == nullptr || user_ctx == nullptr || host->device == VK_NULL_HANDLE ||
        host->abi_version != BINE_UPSCALER_BACKEND_ABI_VERSION ||
        host->struct_size < sizeof(bine_upscaler_host_v1_t)) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    State& state = GetState();
    state.instance = host->instance;
    state.physical = host->physical_device;
    state.device = host->device;
    state.queue = host->queue;
    state.gipa = host->get_instance_proc_addr;
    state.gdpa = host->get_device_proc_addr;
    state.assets = assets_dir != nullptr ? assets_dir : "";
    const char* spirv_path = std::getenv("BINE_DUMMY_SPV");
    std::vector<uint32_t> spirv;
    if (spirv_path == nullptr || !LoadSpirv(spirv_path, &spirv)) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkShaderModuleCreateInfo module_info{};
    module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    module_info.codeSize = spirv.size() * sizeof(uint32_t);
    module_info.pCode = spirv.data();
    const auto create_module =
        GetDevice<PFN_vkCreateShaderModule>(state, "vkCreateShaderModule");
    const auto destroy_module =
        GetDevice<PFN_vkDestroyShaderModule>(state, "vkDestroyShaderModule");
    VkShaderModule module = VK_NULL_HANDLE;
    if (create_module == nullptr ||
        create_module(state.device, &module_info, nullptr, &module) != VK_SUCCESS) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const VkDescriptorSetLayoutBinding bindings[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout_info.bindingCount = 3;
    layout_info.pBindings = bindings;
    const auto create_layout =
        GetDevice<PFN_vkCreateDescriptorSetLayout>(state, "vkCreateDescriptorSetLayout");
    if (create_layout == nullptr ||
        create_layout(state.device, &layout_info, nullptr, &state.set_layout) != VK_SUCCESS) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkPipelineLayoutCreateInfo pipeline_layout_info{};
    pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &state.set_layout;
    const auto create_pipeline_layout =
        GetDevice<PFN_vkCreatePipelineLayout>(state, "vkCreatePipelineLayout");
    if (create_pipeline_layout == nullptr ||
        create_pipeline_layout(state.device, &pipeline_layout_info, nullptr,
                               &state.pipeline_layout) != VK_SUCCESS) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkComputePipelineCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_info.stage.module = module;
    pipeline_info.stage.pName = "main";
    pipeline_info.layout = state.pipeline_layout;
    const auto create_pipeline =
        GetDevice<PFN_vkCreateComputePipelines>(state, "vkCreateComputePipelines");
    const VkResult pipeline_result =
        create_pipeline != nullptr
            ? create_pipeline(state.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr,
                              &state.pipeline)
            : VK_ERROR_INITIALIZATION_FAILED;
    if (destroy_module != nullptr) {
        destroy_module(state.device, module, nullptr);
    }
    if (pipeline_result != VK_SUCCESS) {
        return pipeline_result;
    }
    const VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2},
    };
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 2;
    pool_info.pPoolSizes = pool_sizes;
    const auto create_pool =
        GetDevice<PFN_vkCreateDescriptorPool>(state, "vkCreateDescriptorPool");
    const auto allocate =
        GetDevice<PFN_vkAllocateDescriptorSets>(state, "vkAllocateDescriptorSets");
    if (create_pool == nullptr || allocate == nullptr ||
        create_pool(state.device, &pool_info, nullptr, &state.pool) != VK_SUCCESS) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDescriptorSetAllocateInfo allocate_info{};
    allocate_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocate_info.descriptorPool = state.pool;
    allocate_info.descriptorSetCount = 1;
    allocate_info.pSetLayouts = &state.set_layout;
    if (allocate(state.device, &allocate_info, &state.set) != VK_SUCCESS) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // The synthesized channels are sampled through combined image samplers: a null sampler is not a
    // valid descriptor and makes some drivers fault inside UpdateDescriptorSets.
    const auto create_sampler = GetDevice<PFN_vkCreateSampler>(state, "vkCreateSampler");
    VkSamplerCreateInfo sampler_info{};
    sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampler_info.magFilter = VK_FILTER_LINEAR;
    sampler_info.minFilter = VK_FILTER_LINEAR;
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (create_sampler == nullptr ||
        create_sampler(state.device, &sampler_info, nullptr, &state.sampler) != VK_SUCCESS) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *user_ctx = &state;
    return VK_SUCCESS;
}

void Shutdown(void* /*user_ctx*/) {
    State& state = GetState();
    if (state.device != VK_NULL_HANDLE) {
        const auto destroy_pipeline = GetDevice<PFN_vkDestroyPipeline>(state, "vkDestroyPipeline");
        const auto destroy_pipeline_layout =
            GetDevice<PFN_vkDestroyPipelineLayout>(state, "vkDestroyPipelineLayout");
        const auto destroy_layout =
            GetDevice<PFN_vkDestroyDescriptorSetLayout>(state, "vkDestroyDescriptorSetLayout");
        const auto destroy_pool =
            GetDevice<PFN_vkDestroyDescriptorPool>(state, "vkDestroyDescriptorPool");
        const auto destroy_sampler = GetDevice<PFN_vkDestroySampler>(state, "vkDestroySampler");
        if (destroy_sampler != nullptr && state.sampler != VK_NULL_HANDLE) {
            destroy_sampler(state.device, state.sampler, nullptr);
        }
        if (destroy_pipeline != nullptr && state.pipeline != VK_NULL_HANDLE) {
            destroy_pipeline(state.device, state.pipeline, nullptr);
        }
        if (destroy_pool != nullptr && state.pool != VK_NULL_HANDLE) {
            destroy_pool(state.device, state.pool, nullptr);
        }
        if (destroy_pipeline_layout != nullptr && state.pipeline_layout != VK_NULL_HANDLE) {
            destroy_pipeline_layout(state.device, state.pipeline_layout, nullptr);
        }
        if (destroy_layout != nullptr && state.set_layout != VK_NULL_HANDLE) {
            destroy_layout(state.device, state.set_layout, nullptr);
        }
    }
    state = State{};
}

bine_upscaler_result_t Dispatch(void* user_ctx, const bine_upscaler_dispatch_t* dispatch) {
    State& state = *static_cast<State*>(user_ctx != nullptr ? user_ctx : &GetState());
    if (dispatch == nullptr || dispatch->abi_version != BINE_UPSCALER_BACKEND_ABI_VERSION ||
        dispatch->struct_size < sizeof(bine_upscaler_dispatch_t) ||
        dispatch->command_buffer == VK_NULL_HANDLE ||
        !bine_upscaler_image_usable(&dispatch->motion) ||
        !bine_upscaler_image_usable(&dispatch->reactive) ||
        !bine_upscaler_image_usable(&dispatch->output)) {
        return BINE_UPSCALER_RESULT_FALLBACK;
    }
    LogLine(dispatch, state);
    const VkDescriptorImageInfo motion_info{state.sampler, dispatch->motion.view,
                                            VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo reactive_info{state.sampler, dispatch->reactive.view,
                                              VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo output_info{VK_NULL_HANDLE, dispatch->output.view,
                                            VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet writes[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = state.set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = i == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                          : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[i].pImageInfo = i == 0 ? &motion_info : (i == 1 ? &reactive_info : &output_info);
    }
    const auto update = GetDevice<PFN_vkUpdateDescriptorSets>(state, "vkUpdateDescriptorSets");
    const auto bind_pipeline =
        GetDevice<PFN_vkCmdBindPipeline>(state, "vkCmdBindPipeline");
    const auto bind_sets =
        GetDevice<PFN_vkCmdBindDescriptorSets>(state, "vkCmdBindDescriptorSets");
    const auto cmd_dispatch = GetDevice<PFN_vkCmdDispatch>(state, "vkCmdDispatch");
    if (update == nullptr || bind_pipeline == nullptr || bind_sets == nullptr ||
        cmd_dispatch == nullptr) {
        return BINE_UPSCALER_RESULT_ERROR;
    }
    update(state.device, 3, writes, 0, nullptr);
    bind_pipeline(dispatch->command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, state.pipeline);
    bind_sets(dispatch->command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, state.pipeline_layout, 0,
              1, &state.set, 0, nullptr);
    cmd_dispatch(dispatch->command_buffer, (dispatch->display_width + 7) / 8,
                 (dispatch->display_height + 7) / 8, 1);
    return BINE_UPSCALER_RESULT_EXECUTED;
}

const bine_upscaler_backend_v1_t kBackend = {
    sizeof(bine_upscaler_backend_v1_t),
    BINE_UPSCALER_BACKEND_ABI_VERSION,
    "dummy_fsr4_backend",
    1,
    BINE_UPSCALER_BACKEND_READY,
    Init,
    Shutdown,
    Dispatch,
};

} // namespace

BINE_BACKEND_EXPORT const bine_upscaler_backend_v1_t* bine_upscaler_backend_get_v1(void) {
    return &kBackend;
}
