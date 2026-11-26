// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine RT denoiser: a cross-vendor Vulkan compute frame plugin (bine_frame_plugin_v1_t).
//
// It claims BINE_FRAME_ROLE_DENOISER and runs two passes without any vendor extension:
//   1. rt_denoise_temporal.comp  reprojects the previous denoised buffer and luminance moments,
//      rejects disocclusions by depth and the normal angle, and computes the local 3x3 variance;
//   2. rt_denoise_atrous.comp     three 5x5 a-trous iterations (step 1, 2, 4) with depth, normal,
//      luminance/variance and roughness edge stopping.
// The final iteration writes the game's DENOISED_OUTPUT (or OUTPUT_COLOR) and the plugin's history
// buffer. Camera cut or missing motion vectors reset the history (pure spatial pass).
//
// Every failure before recording a command returns BINE_FRAME_EVAL_FALLBACK_NATIVE, so the layer
// runs the game's own pass. The plugin only uses Vulkan 1.1/1.2 core features and the formats the
// contract declares; it never asks for descriptor indexing or a vendor extension.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include <vulkan/vulkan.h>

#include "bine/frame_pipeline_sdk.h"
#include "rt_denoiser_spirv.h"

#if defined(_WIN32)
#define BINE_PLUGIN_EXPORT extern "C" __declspec(dllexport)
#else
#define BINE_PLUGIN_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr uint32_t kFramesInFlight = 4;

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct FrameResources {
    Image ping;
    Image pong;
    Image history_color;
    Image moments;
    Image history_moments;
    Image variance;
    Image history_depth;
    Image history_normals;
    bool depth_copy = false;
    bool normals_copy = false;
    bool first_use = true;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct State {
    // The host struct is copied: the layer may pass a stack-allocated bine_frame_host_v1_t and the
    // plugin outlives the init() call.
    bine_frame_host_v1_t host_copy{};
    const bine_frame_host_v1_t* host = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout temporal_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout atrous_layout = VK_NULL_HANDLE;
    VkPipelineLayout temporal_pipeline_layout = VK_NULL_HANDLE;
    VkPipelineLayout atrous_pipeline_layout = VK_NULL_HANDLE;
    VkPipeline temporal_pipeline = VK_NULL_HANDLE;
    VkPipeline atrous_pipelines[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet temporal_sets[kFramesInFlight]{};
    VkDescriptorSet atrous_sets[kFramesInFlight][3]{};
    std::unique_ptr<FrameResources> frame;
    std::vector<std::unique_ptr<FrameResources>> retired;
    uint64_t frame_index = 0;
    bool initialized = false;
    bool failed = false; // a partial init stays failed until Shutdown; no per-frame retry/leak
    bool history_valid = false;

    PFN_vkDestroySampler destroy_sampler = nullptr;
    PFN_vkCreateImage create_image = nullptr;
    PFN_vkDestroyImage destroy_image = nullptr;
    PFN_vkGetImageMemoryRequirements get_image_memory_requirements = nullptr;
    PFN_vkAllocateMemory allocate_memory = nullptr;
    PFN_vkFreeMemory free_memory = nullptr;
    PFN_vkBindImageMemory bind_image_memory = nullptr;
    PFN_vkCreateImageView create_image_view = nullptr;
    PFN_vkDestroyImageView destroy_image_view = nullptr;
    PFN_vkCreateShaderModule create_shader_module = nullptr;
    PFN_vkDestroyShaderModule destroy_shader_module = nullptr;
    PFN_vkDestroyDescriptorSetLayout destroy_descriptor_set_layout = nullptr;
    PFN_vkDestroyPipelineLayout destroy_pipeline_layout = nullptr;
    PFN_vkDestroyPipeline destroy_pipeline = nullptr;
    PFN_vkDestroyDescriptorPool destroy_descriptor_pool = nullptr;
    PFN_vkUpdateDescriptorSets update_descriptor_sets = nullptr;
    PFN_vkCmdPipelineBarrier cmd_pipeline_barrier = nullptr;
    PFN_vkCmdBindPipeline cmd_bind_pipeline = nullptr;
    PFN_vkCmdBindDescriptorSets cmd_bind_descriptor_sets = nullptr;
    PFN_vkCmdPushConstants cmd_push_constants = nullptr;
    PFN_vkCmdDispatch cmd_dispatch = nullptr;
    PFN_vkCmdCopyImage cmd_copy_image = nullptr;
};

State& GetState() {
    static State state;
    return state;
}

void Log(const State& state, const char* message) {
    if (state.host != nullptr && state.host->log_fn != nullptr) {
        state.host->log_fn(state.host->user_data, 0, message);
    }
}

template <typename T>
T GetDeviceProc(const State& state, const char* name) {
    return reinterpret_cast<T>(state.host->get_device_proc_addr(state.host->device, name));
}

bool IsDepthFormat(VkFormat format) {
    switch (format) {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
        return true;
    default:
        return false;
    }
}

bool SupportedColor(VkFormat format) {
    return format == VK_FORMAT_R16G16B16A16_SFLOAT || format == VK_FORMAT_R32G32B32A32_SFLOAT ||
           format == VK_FORMAT_R8G8B8A8_UNORM;
}

bool SupportedDepth(VkFormat format) {
    return format == VK_FORMAT_D32_SFLOAT || format == VK_FORMAT_D16_UNORM ||
           format == VK_FORMAT_R32_SFLOAT;
}

bool SupportedNormals(VkFormat format) {
    return format == VK_FORMAT_R16G16B16A16_SFLOAT || format == VK_FORMAT_R32G32B32A32_SFLOAT ||
           format == VK_FORMAT_R8G8B8A8_UNORM;
}

bool SupportedMotion(VkFormat format) {
    return format == VK_FORMAT_R16G16_SFLOAT || format == VK_FORMAT_R32G32_SFLOAT ||
           format == VK_FORMAT_R16G16B16A16_SFLOAT;
}

int OutputVariant(const State& state, VkFormat format) {
    if (format == VK_FORMAT_R16G16B16A16_SFLOAT && state.atrous_pipelines[0] != VK_NULL_HANDLE) {
        return 0;
    }
    if (format == VK_FORMAT_R32G32B32A32_SFLOAT && state.atrous_pipelines[1] != VK_NULL_HANDLE) {
        return 1;
    }
    if (format == VK_FORMAT_R8G8B8A8_UNORM && state.atrous_pipelines[2] != VK_NULL_HANDLE) {
        return 2;
    }
    return -1;
}

uint32_t MemoryType(const State& state, uint32_t bits, VkMemoryPropertyFlags flags) {
    VkPhysicalDeviceMemoryProperties properties{};
    // vkGetPhysicalDeviceMemoryProperties is an instance-level command; the host gives us the
    // instance proc address below the layer.
    if (state.host == nullptr || state.host->get_instance_proc_addr == nullptr) {
        return UINT32_MAX;
    }
    const auto get = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        state.host->get_instance_proc_addr(state.host->instance,
                                           "vkGetPhysicalDeviceMemoryProperties"));
    if (get == nullptr) {
        return UINT32_MAX;
    }
    get(state.physical, &properties);
    for (uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0 &&
            (properties.memoryTypes[i].propertyFlags & flags) == flags) {
            return i;
        }
    }
    return UINT32_MAX;
}

void DestroyImage(State* state, Image* image) {
    if (image->view != VK_NULL_HANDLE) {
        state->destroy_image_view(state->device, image->view, nullptr);
    }
    if (image->image != VK_NULL_HANDLE) {
        state->destroy_image(state->device, image->image, nullptr);
    }
    if (image->memory != VK_NULL_HANDLE) {
        state->free_memory(state->device, image->memory, nullptr);
    }
    *image = Image{};
}

bool CreateImage(State* state, VkFormat format, VkImageAspectFlags aspect, uint32_t width,
                 uint32_t height, VkImageUsageFlags usage, Image* out) {
    VkImageCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {width, height, 1};
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (state->create_image(state->device, &info, nullptr, &out->image) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements requirements{};
    state->get_image_memory_requirements(state->device, out->image, &requirements);
    VkMemoryAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex =
        MemoryType(*state, requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (allocate.memoryTypeIndex == UINT32_MAX ||
        state->allocate_memory(state->device, &allocate, nullptr, &out->memory) != VK_SUCCESS) {
        DestroyImage(state, out);
        return false;
    }
    if (state->bind_image_memory(state->device, out->image, out->memory, 0) != VK_SUCCESS) {
        DestroyImage(state, out);
        return false;
    }
    VkImageViewCreateInfo view{};
    view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view.image = out->image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange = {aspect, 0, 1, 0, 1};
    if (state->create_image_view(state->device, &view, nullptr, &out->view) != VK_SUCCESS) {
        DestroyImage(state, out);
        return false;
    }
    out->format = format;
    out->width = width;
    out->height = height;
    return true;
}

void DestroyFrame(State* state, FrameResources* frame) {
    DestroyImage(state, &frame->ping);
    DestroyImage(state, &frame->pong);
    DestroyImage(state, &frame->history_color);
    DestroyImage(state, &frame->moments);
    DestroyImage(state, &frame->history_moments);
    DestroyImage(state, &frame->variance);
    DestroyImage(state, &frame->history_depth);
    DestroyImage(state, &frame->history_normals);
}

std::unique_ptr<FrameResources> CreateFrame(State* state, VkFormat depth_format,
                                            VkFormat normals_format, uint32_t width,
                                            uint32_t height, const char** error) {
    auto frame = std::make_unique<FrameResources>();
    frame->width = width;
    frame->height = height;
    const VkImageUsageFlags storage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                      VK_IMAGE_USAGE_STORAGE_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkImageUsageFlags sampled = VK_IMAGE_USAGE_SAMPLED_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!CreateImage(state, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, width,
                     height, storage, &frame->ping) ||
        !CreateImage(state, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, width,
                     height, storage, &frame->pong) ||
        !CreateImage(state, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, width,
                     height, storage, &frame->history_color) ||
        !CreateImage(state, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, width,
                     height, storage, &frame->moments) ||
        !CreateImage(state, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, width,
                     height, sampled, &frame->history_moments) ||
        !CreateImage(state, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, width,
                     height, storage, &frame->variance)) {
        DestroyFrame(state, frame.get());
        *error = "internal image allocation failed";
        return nullptr;
    }
    const VkImageAspectFlags depth_aspect =
        IsDepthFormat(depth_format) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    if (!CreateImage(state, depth_format, depth_aspect, width, height, sampled,
                     &frame->history_depth)) {
        DestroyFrame(state, frame.get());
        *error = "depth history allocation failed";
        return nullptr;
    }
    frame->depth_copy = depth_format == VK_FORMAT_D32_SFLOAT ||
                        depth_format == VK_FORMAT_D16_UNORM ||
                        depth_format == VK_FORMAT_R32_SFLOAT;
    if (!CreateImage(state, normals_format,
                     VK_IMAGE_ASPECT_COLOR_BIT, width, height, sampled,
                     &frame->history_normals)) {
        DestroyFrame(state, frame.get());
        *error = "normal history allocation failed";
        return nullptr;
    }
    frame->normals_copy = true;
    return frame;
}

bool LoadFunctions(State* state) {
    const char* names[] = {
        "vkDestroySampler",     "vkCreateImage",        "vkDestroyImage",
        "vkGetImageMemoryRequirements", "vkAllocateMemory", "vkFreeMemory",
        "vkBindImageMemory",    "vkCreateImageView",    "vkDestroyImageView",
        "vkCreateShaderModule", "vkDestroyShaderModule", "vkDestroyDescriptorSetLayout",
        "vkDestroyPipelineLayout", "vkDestroyPipeline", "vkDestroyDescriptorPool",
        "vkUpdateDescriptorSets", "vkCmdPipelineBarrier", "vkCmdBindPipeline",
        "vkCmdBindDescriptorSets", "vkCmdPushConstants", "vkCmdDispatch", "vkCmdCopyImage",
    };
    PFN_vkVoidFunction* slots[] = {
        reinterpret_cast<PFN_vkVoidFunction*>(&state->destroy_sampler),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->create_image),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->destroy_image),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->get_image_memory_requirements),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->allocate_memory),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->free_memory),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->bind_image_memory),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->create_image_view),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->destroy_image_view),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->create_shader_module),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->destroy_shader_module),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->destroy_descriptor_set_layout),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->destroy_pipeline_layout),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->destroy_pipeline),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->destroy_descriptor_pool),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->update_descriptor_sets),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->cmd_pipeline_barrier),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->cmd_bind_pipeline),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->cmd_bind_descriptor_sets),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->cmd_push_constants),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->cmd_dispatch),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->cmd_copy_image),
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        *slots[i] = state->host->get_device_proc_addr(state->host->device, names[i]);
        if (*slots[i] == nullptr) {
            Log(*state, "rt_denoiser: missing Vulkan command");
            return false;
        }
    }
    return true;
}

VkShaderModule MakeModule(State& state, const uint32_t* code, uint32_t size) {
    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = size;
    info.pCode = code;
    VkShaderModule module = VK_NULL_HANDLE;
    if (state.create_shader_module(state.device, &info, nullptr, &module) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return module;
}

bool CreatePipelineLayout(State* state, VkDescriptorSetLayout descriptor_layout,
                          VkPipelineLayout* pipeline_layout) {
    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &descriptor_layout;
    const VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 48};
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &range;
    const auto create_layout = reinterpret_cast<PFN_vkCreatePipelineLayout>(
        state->host->get_device_proc_addr(state->host->device, "vkCreatePipelineLayout"));
    return create_layout != nullptr &&
           create_layout(state->device, &layout_info, nullptr, pipeline_layout) == VK_SUCCESS;
}

bool CreatePipeline(State* state, VkPipelineLayout pipeline_layout, const uint32_t* code,
                    uint32_t size, VkPipeline* pipeline) {
    VkShaderModule module = MakeModule(*state, code, size);
    if (module == VK_NULL_HANDLE) {
        return false;
    }
    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    info.layout = pipeline_layout;
    const auto create_pipeline = reinterpret_cast<PFN_vkCreateComputePipelines>(
        state->host->get_device_proc_addr(state->host->device, "vkCreateComputePipelines"));
    const bool ok =
        create_pipeline != nullptr &&
        create_pipeline(state->device, VK_NULL_HANDLE, 1, &info, nullptr, pipeline) == VK_SUCCESS;
    state->destroy_shader_module(state->device, module, nullptr);
    return ok;
}

bool CreateDescriptorLayout(State* state, uint32_t binding_count, bool atrous,
                            VkDescriptorSetLayout* out) {
    std::vector<VkDescriptorSetLayoutBinding> bindings(binding_count);
    for (uint32_t i = 0; i < binding_count; ++i) {
        VkDescriptorSetLayoutBinding& binding = bindings[i];
        binding.binding = i;
        binding.descriptorCount = 1;
        binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        if (atrous) {
            binding.descriptorType = i == 4 || i == 5 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                       : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        } else {
            binding.descriptorType = i >= 8 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                            : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        }
    }
    VkDescriptorSetLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    info.bindingCount = binding_count;
    info.pBindings = bindings.data();
    const auto create = reinterpret_cast<PFN_vkCreateDescriptorSetLayout>(
        state->host->get_device_proc_addr(state->host->device, "vkCreateDescriptorSetLayout"));
    return create != nullptr &&
           create(state->device, &info, nullptr, out) == VK_SUCCESS;
}

bool CreateSampler(State* state) {
    const auto create = reinterpret_cast<PFN_vkCreateSampler>(
        state->host->get_device_proc_addr(state->host->device, "vkCreateSampler"));
    if (create == nullptr) {
        return false;
    }
    VkSamplerCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    info.magFilter = VK_FILTER_NEAREST;
    info.minFilter = VK_FILTER_NEAREST;
    info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    info.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    return create(state->device, &info, nullptr, &state->sampler) == VK_SUCCESS;
}

bool CreateDescriptorPool(State* state) {
    const auto create = reinterpret_cast<PFN_vkCreateDescriptorPool>(
        state->host->get_device_proc_addr(state->host->device, "vkCreateDescriptorPool"));
    if (create == nullptr) {
        return false;
    }
    const VkDescriptorPoolSize sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 512},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 256},
    };
    VkDescriptorPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    info.maxSets = 64;
    info.poolSizeCount = 2;
    info.pPoolSizes = sizes;
    return create(state->device, &info, nullptr, &state->pool) == VK_SUCCESS;
}

bool CreateDescriptors(State* state) {
    if (!CreateDescriptorLayout(state, 11, false, &state->temporal_layout) ||
        !CreateDescriptorLayout(state, 6, true, &state->atrous_layout) ||
        !CreateDescriptorPool(state)) {
        return false;
    }
    const auto allocate = reinterpret_cast<PFN_vkAllocateDescriptorSets>(
        state->host->get_device_proc_addr(state->host->device, "vkAllocateDescriptorSets"));
    if (allocate == nullptr) {
        return false;
    }
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        VkDescriptorSetAllocateInfo temporal{};
        temporal.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        temporal.descriptorPool = state->pool;
        temporal.descriptorSetCount = 1;
        temporal.pSetLayouts = &state->temporal_layout;
        if (allocate(state->device, &temporal, &state->temporal_sets[i]) != VK_SUCCESS) {
            return false;
        }
        for (uint32_t variant = 0; variant < 3; ++variant) {
            VkDescriptorSetAllocateInfo atrous{};
            atrous.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            atrous.descriptorPool = state->pool;
            atrous.descriptorSetCount = 1;
            atrous.pSetLayouts = &state->atrous_layout;
            if (allocate(state->device, &atrous, &state->atrous_sets[i][variant]) != VK_SUCCESS) {
                return false;
            }
        }
    }
    return true;
}

bool Initialize(State* state) {
    if (state->initialized) {
        return true;
    }
    if (state->failed) {
        return false;
    }
    if (state->host == nullptr || !LoadFunctions(state)) {
        state->failed = true;
        return false;
    }
    state->device = state->host->device;
    state->physical = state->host->physical_device;
    if (!CreateSampler(state) || !CreateDescriptors(state)) {
        state->failed = true;
        return false;
    }
    if (!CreatePipelineLayout(state, state->temporal_layout, &state->temporal_pipeline_layout) ||
        !CreatePipelineLayout(state, state->atrous_layout, &state->atrous_pipeline_layout) ||
        !CreatePipeline(state, state->temporal_pipeline_layout, BineRtDenoiser::kTemporalSpirv.data,
                        BineRtDenoiser::kTemporalSpirv.size, &state->temporal_pipeline) ||
        !CreatePipeline(state, state->atrous_pipeline_layout, BineRtDenoiser::kAtrous16Spirv.data,
                        BineRtDenoiser::kAtrous16Spirv.size, &state->atrous_pipelines[0]) ||
        !CreatePipeline(state, state->atrous_pipeline_layout, BineRtDenoiser::kAtrous32Spirv.data,
                        BineRtDenoiser::kAtrous32Spirv.size, &state->atrous_pipelines[1]) ||
        !CreatePipeline(state, state->atrous_pipeline_layout, BineRtDenoiser::kAtrous8Spirv.data,
                        BineRtDenoiser::kAtrous8Spirv.size, &state->atrous_pipelines[2])) {
        state->failed = true;
        return false;
    }
    state->initialized = true;
    Log(*state, "rt_denoiser: initialized (temporal + 3 a-trous iterations)");
    return true;
}

bool UpdateDescriptors(State* state, FrameResources* frame, const bine_frame_image_slot_t& color,
                       const bine_frame_image_slot_t& depth,
                       const bine_frame_image_slot_t& normals,
                       const bine_frame_image_slot_t& motion, bool has_motion,
                       const bine_frame_image_slot_t& output, uint32_t slot) {
    const VkDescriptorImageInfo color_info{state->sampler, color.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo depth_info{state->sampler, depth.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo normals_info{state->sampler, normals.view,
                                             VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo motion_info{state->sampler,
                                            has_motion ? motion.view : normals.view,
                                            VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo history_color_info{state->sampler, frame->history_color.view,
                                                   VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo history_moments_info{state->sampler, frame->history_moments.view,
                                                     VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo history_depth_info{state->sampler, frame->history_depth.view,
                                                   VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo history_normals_info{state->sampler, frame->history_normals.view,
                                                     VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo ping_info{state->sampler, frame->ping.view,
                                          VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo pong_info{state->sampler, frame->pong.view,
                                          VK_IMAGE_LAYOUT_GENERAL};
    // Storage descriptors ignore VkDescriptorImageInfo::sampler; keep it null so a driver never
    // sees a sampler handle in a storage write.
    const VkDescriptorImageInfo ping_storage{VK_NULL_HANDLE, frame->ping.view,
                                             VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo pong_storage{VK_NULL_HANDLE, frame->pong.view,
                                             VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo history_storage{VK_NULL_HANDLE, frame->history_color.view,
                                                VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo moments_info{VK_NULL_HANDLE, frame->moments.view,
                                             VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo variance_storage{VK_NULL_HANDLE, frame->variance.view,
                                                 VK_IMAGE_LAYOUT_GENERAL};
    // The atrous pass samples variance through a combined sampler, so this write must carry the
    // real sampler; a null handle there makes lavapipe dereference NULL inside
    // vkUpdateDescriptorSets.
    const VkDescriptorImageInfo variance_info{state->sampler, frame->variance.view,
                                              VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo output_info{VK_NULL_HANDLE, output.view, VK_IMAGE_LAYOUT_GENERAL};
    std::vector<VkWriteDescriptorSet> writes;
    const auto write = [&](VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                           const VkDescriptorImageInfo* info) {
        VkWriteDescriptorSet entry{};
        entry.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        entry.dstSet = set;
        entry.dstBinding = binding;
        entry.descriptorCount = 1;
        entry.descriptorType = type;
        entry.pImageInfo = info;
        writes.push_back(entry);
    };
    const VkDescriptorSet temporal = state->temporal_sets[slot];
    write(temporal, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &color_info);
    write(temporal, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depth_info);
    write(temporal, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normals_info);
    write(temporal, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &motion_info);
    write(temporal, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &history_color_info);
    write(temporal, 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &history_moments_info);
    write(temporal, 6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &history_depth_info);
    write(temporal, 7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &history_normals_info);
    write(temporal, 8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ping_storage);
    write(temporal, 9, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &moments_info);
    write(temporal, 10, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &variance_storage);
    for (uint32_t iteration = 0; iteration < 3; ++iteration) {
        // atrous_sets[slot][iteration] are the three per-iteration sets (ping->pong, pong->ping,
        // ping->output), not per-format variants; all three pipelines exist or Evaluate() already
        // fell back before recording anything.
        const VkDescriptorSet atrous = state->atrous_sets[slot][iteration];
        write(atrous, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depth_info);
        write(atrous, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normals_info);
        write(atrous, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &variance_info);
        write(atrous, 5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &history_storage);
        // The source/destination pair differs per iteration; iteration 0 is ping->pong,
        // iteration 1 pong->ping, iteration 2 ping->output.
        const VkDescriptorImageInfo* source = iteration == 1 ? &pong_info : &ping_info;
        const VkDescriptorImageInfo* destination =
            iteration == 0 ? &pong_storage : iteration == 1 ? &ping_storage : &output_info;
        write(atrous, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, source);
        write(atrous, 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, destination);
    }
    state->update_descriptor_sets(state->device, static_cast<uint32_t>(writes.size()),
                                  writes.data(), 0, nullptr);
    return true;
}

void Barrier(State* state, VkCommandBuffer cmd,
             const std::vector<VkImageMemoryBarrier>& image_barriers,
             VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
             VkAccessFlags src_access, VkAccessFlags dst_access) {
    VkMemoryBarrier memory{};
    memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    memory.srcAccessMask = src_access;
    memory.dstAccessMask = dst_access;
    state->cmd_pipeline_barrier(cmd, src_stage, dst_stage, 0, 1, &memory, 0, nullptr,
                                static_cast<uint32_t>(image_barriers.size()),
                                image_barriers.data());
}

VkImageMemoryBarrier ImageBarrier(VkImage image, VkImageAspectFlags aspect,
                                  VkImageLayout old_layout, VkImageLayout new_layout,
                                  VkAccessFlags src_access, VkAccessFlags dst_access) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = src_access;
    barrier.dstAccessMask = dst_access;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {aspect, 0, 1, 0, 1};
    return barrier;
}

VkImageAspectFlags AspectOf(VkFormat format) {
    return IsDepthFormat(format) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
}

const bine_frame_image_slot_t* Channel(const bine_frame_contract_t* contract,
                                       bine_frame_channel_t channel) {
    if (!bine_frame_contract_has_channel(contract, channel)) {
        return nullptr;
    }
    return bine_frame_contract_channel_const(contract, channel);
}

bine_frame_eval_status_t Fallback(State& state, const char* reason) {
    char message[256];
    std::snprintf(message, sizeof(message), "rt_denoiser: fallback: %s", reason);
    Log(state, message);
    return BINE_FRAME_EVAL_FALLBACK_NATIVE;
}

bool EnsureFrame(State* state, const bine_frame_image_slot_t& depth,
                 const bine_frame_image_slot_t& normals, uint32_t width, uint32_t height) {
    if (state->frame != nullptr && state->frame->width == width &&
        state->frame->height == height &&
        state->frame->history_depth.format == depth.format &&
        state->frame->history_normals.format == normals.format) {
        return true;
    }
    const char* error = nullptr;
    std::unique_ptr<FrameResources> created =
        CreateFrame(state, depth.format, normals.format, width, height, &error);
    if (created == nullptr) {
        // The previous frame (another resolution/format) stays in `frame`: reporting success here
        // would let Evaluate() copy a B-width image into an A-sized history, out of bounds.
        Log(*state, error != nullptr ? error : "rt_denoiser: frame allocation failed");
        return false;
    }
    if (state->frame != nullptr) {
        // A previous resolution/format stays alive until shutdown: a submitted frame may still
        // read it and the SDK gives no fence to know when it retires.
        state->retired.push_back(std::move(state->frame));
    }
    state->frame = std::move(created);
    state->history_valid = false;
    return true;
}

const char* kName = "bine_rt_denoiser";

VkResult QueryCaps(bine_frame_plugin_caps_t* caps) {
    if (caps == nullptr || caps->struct_size < BINE_FRAME_PLUGIN_CAPS_MIN_V1_SIZE) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // A v1 host may pass the 36-byte prefix; never write past the capacity it declares.
    const uint32_t capacity = caps->struct_size;
    const uint32_t filled = capacity < sizeof(*caps) ? capacity : (uint32_t)sizeof(*caps);
    bine_frame_zero(caps, filled);
    caps->struct_size = filled;
    caps->abi_version = BINE_FRAME_PIPELINE_SDK_VERSION;
    caps->roles = BINE_FRAME_ROLE_DENOISER;
    // Depth and normals are always needed; colour and output accept either name (the SDK has no
    // OR in required_channels, so Evaluate checks them and falls back before recording anything).
    caps->required_channels = bine_frame_channel_bit(BINE_FRAME_CHANNEL_DEPTH) |
                              bine_frame_channel_bit(BINE_FRAME_CHANNEL_NORMALS_ROUGHNESS);
    caps->desired_channels = bine_frame_channel_bit(BINE_FRAME_CHANNEL_NOISY_DIFFUSE) |
                             bine_frame_channel_bit(BINE_FRAME_CHANNEL_COLOR_UNRESOLVED) |
                             bine_frame_channel_bit(BINE_FRAME_CHANNEL_DENOISED_OUTPUT) |
                             bine_frame_channel_bit(BINE_FRAME_CHANNEL_OUTPUT_COLOR) |
                             bine_frame_channel_bit(BINE_FRAME_CHANNEL_MOTION_VECTORS);
    caps->accept_estimated = 0;
    return VK_SUCCESS;
}

VkResult Init(const bine_frame_host_v1_t* host, void** user_ctx) {
    if (host == nullptr || user_ctx == nullptr ||
        host->abi_version != BINE_FRAME_PIPELINE_SDK_VERSION ||
        host->struct_size < sizeof(bine_frame_host_v1_t) || host->device == VK_NULL_HANDLE ||
        host->get_instance_proc_addr == nullptr || host->get_device_proc_addr == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    State& state = GetState();
    state.host_copy = *host;
    state.host = &state.host_copy;
    *user_ctx = &state;
    return VK_SUCCESS;
}

void Shutdown(void* /*user_ctx*/) {
    State& state = GetState();
    if (state.device != VK_NULL_HANDLE) {
        if (state.frame != nullptr) {
            DestroyFrame(&state, state.frame.get());
            state.frame.reset();
        }
        for (auto& frame : state.retired) {
            DestroyFrame(&state, frame.get());
        }
        state.retired.clear();
        for (VkPipeline& pipeline : state.atrous_pipelines) {
            if (pipeline != VK_NULL_HANDLE) {
                state.destroy_pipeline(state.device, pipeline, nullptr);
                pipeline = VK_NULL_HANDLE;
            }
        }
        if (state.temporal_pipeline != VK_NULL_HANDLE) {
            state.destroy_pipeline(state.device, state.temporal_pipeline, nullptr);
        }
        if (state.temporal_pipeline_layout != VK_NULL_HANDLE) {
            state.destroy_pipeline_layout(state.device, state.temporal_pipeline_layout, nullptr);
        }
        if (state.atrous_pipeline_layout != VK_NULL_HANDLE) {
            state.destroy_pipeline_layout(state.device, state.atrous_pipeline_layout, nullptr);
        }
        if (state.temporal_layout != VK_NULL_HANDLE) {
            state.destroy_descriptor_set_layout(state.device, state.temporal_layout, nullptr);
        }
        if (state.atrous_layout != VK_NULL_HANDLE) {
            state.destroy_descriptor_set_layout(state.device, state.atrous_layout, nullptr);
        }
        if (state.pool != VK_NULL_HANDLE) {
            state.destroy_descriptor_pool(state.device, state.pool, nullptr);
        }
        if (state.sampler != VK_NULL_HANDLE) {
            state.destroy_sampler(state.device, state.sampler, nullptr);
        }
    }
    state = State{};
}

bine_frame_eval_status_t Evaluate(void* user_ctx, VkCommandBuffer cmd,
                                  const bine_frame_contract_t* contract) {
    State& state = *static_cast<State*>(user_ctx != nullptr ? user_ctx : &GetState());
    if (contract == nullptr || cmd == VK_NULL_HANDLE ||
        contract->abi_version != BINE_FRAME_PIPELINE_SDK_VERSION ||
        contract->struct_size < sizeof(bine_frame_contract_t)) {
        return BINE_FRAME_EVAL_FALLBACK_NATIVE;
    }
    if ((contract->flags & BINE_FRAME_CONTRACT_IN_RENDER_PASS) != 0u) {
        return Fallback(state, "inside a render pass");
    }
    if (!Initialize(&state)) {
        return Fallback(state, "initialization failed");
    }
    // All pipelines are created by Initialize or not at all; check before the first barrier so a
    // fallback never happens after commands were recorded.
    if (state.temporal_pipeline == VK_NULL_HANDLE || state.atrous_pipelines[0] == VK_NULL_HANDLE ||
        state.atrous_pipelines[1] == VK_NULL_HANDLE || state.atrous_pipelines[2] == VK_NULL_HANDLE) {
        return Fallback(state, "missing a pipeline");
    }
    const bine_frame_image_slot_t* color = Channel(contract, BINE_FRAME_CHANNEL_NOISY_DIFFUSE);
    if (color == nullptr) {
        color = Channel(contract, BINE_FRAME_CHANNEL_COLOR_UNRESOLVED);
    }
    const bine_frame_image_slot_t* depth = Channel(contract, BINE_FRAME_CHANNEL_DEPTH);
    const bine_frame_image_slot_t* normals = Channel(contract, BINE_FRAME_CHANNEL_NORMALS_ROUGHNESS);
    const bine_frame_image_slot_t* output = Channel(contract, BINE_FRAME_CHANNEL_DENOISED_OUTPUT);
    if (output == nullptr) {
        output = Channel(contract, BINE_FRAME_CHANNEL_OUTPUT_COLOR);
    }
    if (color == nullptr || depth == nullptr || normals == nullptr || output == nullptr) {
        return Fallback(state, "missing colour/depth/normals/output channel");
    }
    if (!SupportedColor(color->format) || !SupportedDepth(depth->format) ||
        !SupportedNormals(normals->format)) {
        return Fallback(state, "unsupported input format");
    }
    const int variant = OutputVariant(state, output->format);
    if (variant < 0) {
        return Fallback(state, "unsupported output format");
    }
    const uint32_t width = color->width != 0 ? color->width : contract->render_width;
    const uint32_t height = color->height != 0 ? color->height : contract->render_height;
    if (width == 0 || height == 0 || depth->width != width || depth->height != height ||
        normals->width != width || normals->height != height || output->width != width ||
        output->height != height) {
        return Fallback(state, "inconsistent channel extents");
    }
    const bine_frame_image_slot_t* motion = Channel(contract, BINE_FRAME_CHANNEL_MOTION_VECTORS);
    const bool has_motion = motion != nullptr && SupportedMotion(motion->format) &&
                            motion->width == width && motion->height == height;
    if (!EnsureFrame(&state, *depth, *normals, width, height)) {
        return Fallback(state, "internal frame allocation failed");
    }
    if (!state.frame->depth_copy) {
        return Fallback(state, "depth history format is not copyable");
    }
    const uint32_t slot = static_cast<uint32_t>(state.frame_index % kFramesInFlight);
    if (!UpdateDescriptors(&state, state.frame.get(), *color, *depth, *normals,
                           motion != nullptr ? *motion : *normals, has_motion, *output, slot)) {
        return Fallback(state, "descriptor update failed");
    }

    FrameResources& frame = *state.frame;
    const bool camera_cut = (contract->flags & BINE_FRAME_FLAG_CAMERA_CUT) != 0u;
    const bool reset = !state.history_valid || camera_cut || !has_motion;
    std::vector<VkImageMemoryBarrier> barriers;
    const auto add = [&](VkImage image, VkImageAspectFlags aspect, VkImageLayout old_layout,
                         VkImageLayout new_layout, VkAccessFlags src, VkAccessFlags dst) {
        // The contract may name the same image under two channels (in-place colour -> output);
        // two oldLayout -> GENERAL transitions for one VkImage in one barrier batch are invalid.
        for (const VkImageMemoryBarrier& existing : barriers) {
            if (existing.image == image) {
                return;
            }
        }
        barriers.push_back(ImageBarrier(image, aspect, old_layout, new_layout, src, dst));
    };
    for (const bine_frame_image_slot_t* input : {color, depth, normals, output}) {
        if (input->layout_before == VK_IMAGE_LAYOUT_UNDEFINED) {
            add(input->image, AspectOf(input->format), VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL, 0,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        } else if (input->layout_before != VK_IMAGE_LAYOUT_GENERAL) {
            add(input->image, AspectOf(input->format), input->layout_before,
                VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_READ_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
    }
    if (has_motion) {
        // An unusable motion channel is not sampled (the descriptor falls back to normals), so
        // leave its image untouched; only sampled motion is transitioned and later restored.
        if (motion->layout_before != VK_IMAGE_LAYOUT_GENERAL) {
            add(motion->image, AspectOf(motion->format), motion->layout_before,
                VK_IMAGE_LAYOUT_GENERAL,
                motion->layout_before == VK_IMAGE_LAYOUT_UNDEFINED ? 0
                                                                   : VK_ACCESS_SHADER_READ_BIT,
                VK_ACCESS_SHADER_READ_BIT);
        }
    }
    for (Image* internal : {&frame.ping, &frame.pong, &frame.history_color, &frame.moments,
                            &frame.history_moments, &frame.variance, &frame.history_depth,
                            &frame.history_normals}) {
        add(internal->image, AspectOf(internal->format),
            frame.first_use ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_GENERAL, frame.first_use ? 0 : VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    Barrier(&state, cmd, barriers, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    struct Push {
        float p0[4];
        float p1[4];
        float p2[4];
    };
    Push temporal_push{};
    temporal_push.p0[0] = static_cast<float>(width);
    temporal_push.p0[1] = static_cast<float>(height);
    temporal_push.p0[2] = has_motion ? 1.0f : 0.0f;
    temporal_push.p0[3] = reset ? 1.0f : 0.0f;
    temporal_push.p1[0] = 0.12f;
    temporal_push.p1[1] = 0.05f;
    temporal_push.p1[2] = 64.0f;
    temporal_push.p2[0] = 32.0f;
    temporal_push.p2[1] = contract->mv_scale[0] != 0.0f ? contract->mv_scale[0] : 1.0f;
    temporal_push.p2[2] = contract->mv_scale[1] != 0.0f ? contract->mv_scale[1] : 1.0f;
    // z: the contract says the motion vectors are already pixel offsets (the shader multiplies by
    // the resolution only when this is 0, i.e. for UV-space vectors in [0, 1]).
    temporal_push.p2[3] =
        (contract->flags & BINE_FRAME_FLAG_MV_IS_PIXEL_SPACE) != 0u ? 1.0f : 0.0f;

    const uint32_t groups_x = (width + 7) / 8;
    const uint32_t groups_y = (height + 7) / 8;
    state.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, state.temporal_pipeline);
    state.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   state.temporal_pipeline_layout, 0, 1,
                                   &state.temporal_sets[slot], 0, nullptr);
    state.cmd_push_constants(cmd, state.temporal_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                             sizeof(Push), &temporal_push);
    state.cmd_dispatch(cmd, groups_x, groups_y, 1);

    Push atrous_push{};
    atrous_push.p0[0] = static_cast<float>(width);
    atrous_push.p0[1] = static_cast<float>(height);
    atrous_push.p1[0] = 0.02f;
    atrous_push.p1[1] = 64.0f;
    atrous_push.p1[2] = 2.0f;
    const int steps[3] = {1, 2, 4};
    const VkDescriptorSet* sets[3] = {&state.atrous_sets[slot][0], &state.atrous_sets[slot][1],
                                      &state.atrous_sets[slot][2]};
    for (int iteration = 0; iteration < 3; ++iteration) {
        // Iterations 0 and 1 ping-pong between the two rgba16f images; only the final iteration
        // writes the game's output, whose format selects the pipeline variant.
        const int pipeline_variant = iteration == 2 ? variant : 0;
        VkPipeline pipeline = state.atrous_pipelines[pipeline_variant];
        VkMemoryBarrier memory{};
        memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        memory.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        state.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &memory, 0,
                                   nullptr, 0, nullptr);
        atrous_push.p0[2] = static_cast<float>(steps[iteration]);
        atrous_push.p0[3] = iteration == 2 ? 1.0f : 0.0f;
        state.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        state.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                       state.atrous_pipeline_layout, 0, 1, sets[iteration], 0,
                                       nullptr);
        state.cmd_push_constants(cmd, state.atrous_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                 sizeof(Push), &atrous_push);
        state.cmd_dispatch(cmd, groups_x, groups_y, 1);
    }

    // Depth/normal history for the next frame; the colour history was written by the final
    // a-trous iteration. Both copies need TRANSFER_SRC on the game images.
    VkImageCopy copy{};
    copy.srcSubresource = {AspectOf(depth->format), 0, 0, 1};
    copy.dstSubresource = {AspectOf(depth->format), 0, 0, 1};
    copy.extent = {width, height, 1};
    {
        VkMemoryBarrier memory{};
        memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        // The a-trous pass wrote the final colour (SHADER_WRITE); the copies read depth, normals
        // and moments, so TRANSFER_READ must be included or the shader writes are not made visible
        // to the transfer stage (SYNC-HAZARD-READ-AFTER-WRITE).
        memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        memory.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        state.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &memory, 0, nullptr, 0,
                                   nullptr);
    }
    state.cmd_copy_image(cmd, depth->image, VK_IMAGE_LAYOUT_GENERAL, frame.history_depth.image,
                         VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    copy.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    copy.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    state.cmd_copy_image(cmd, normals->image, VK_IMAGE_LAYOUT_GENERAL,
                         frame.history_normals.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    copy.extent = {width, height, 1};
    state.cmd_copy_image(cmd, frame.moments.image, VK_IMAGE_LAYOUT_GENERAL,
                         frame.history_moments.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    {
        VkMemoryBarrier memory{};
        memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        memory.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        memory.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        state.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &memory, 0,
                                   nullptr, 0, nullptr);
    }

    // Return the game's images to the layouts the contract declared.
    std::vector<VkImageMemoryBarrier> restore;
    const auto add_restore = [&](VkImage image, VkImageAspectFlags aspect,
                                 VkImageLayout layout_after, VkAccessFlags src) {
        // Same in-place image under two channels: one transition back is enough.
        for (const VkImageMemoryBarrier& existing : restore) {
            if (existing.image == image) {
                return;
            }
        }
        restore.push_back(ImageBarrier(image, aspect, VK_IMAGE_LAYOUT_GENERAL, layout_after, src, 0));
    };
    for (const bine_frame_image_slot_t* image : {color, depth, normals, output}) {
        if (image->layout_before != VK_IMAGE_LAYOUT_GENERAL &&
            image->layout_before != VK_IMAGE_LAYOUT_UNDEFINED &&
            image->layout_after != VK_IMAGE_LAYOUT_UNDEFINED) {
            add_restore(image->image, AspectOf(image->format), image->layout_after,
                        VK_ACCESS_SHADER_WRITE_BIT);
        } else if (image == output && image->layout_after != VK_IMAGE_LAYOUT_UNDEFINED &&
                   image->layout_after != VK_IMAGE_LAYOUT_GENERAL) {
            add_restore(image->image, AspectOf(image->format), image->layout_after,
                        VK_ACCESS_SHADER_WRITE_BIT);
        }
    }
    // Motion vectors are transitioned above only when they are actually sampled; the game expects
    // its declared layout back just like the other inputs.
    if (has_motion && motion->layout_before != VK_IMAGE_LAYOUT_GENERAL &&
        motion->layout_before != VK_IMAGE_LAYOUT_UNDEFINED &&
        motion->layout_after != VK_IMAGE_LAYOUT_UNDEFINED) {
        add_restore(motion->image, AspectOf(motion->format), motion->layout_after,
                    VK_ACCESS_SHADER_READ_BIT);
    }
    if (!restore.empty()) {
        VkMemoryBarrier memory{};
        memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        // The copies above read depth/normals at TRANSFER stage before this layout transition.
        // A layout transition is a write: a later game pass that reads the image without its own
        // barrier (legal for read-only layouts) still needs visibility, so the dependency reaches
        // all later commands instead of ending at BOTTOM_OF_PIPE.
        memory.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        memory.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        state.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &memory, 0,
                                   nullptr, static_cast<uint32_t>(restore.size()),
                                   restore.data());
    }
    frame.first_use = false;
    state.history_valid = true;
    ++state.frame_index;
    return BINE_FRAME_EVAL_EXECUTED;
}

const bine_frame_plugin_v1_t kPlugin = {
    sizeof(bine_frame_plugin_v1_t),
    BINE_FRAME_PIPELINE_SDK_VERSION,
    kName,
    1,
    0,
    QueryCaps,
    Init,
    Shutdown,
    Evaluate,
};

} // namespace

BINE_PLUGIN_EXPORT const bine_frame_plugin_v1_t* bine_frame_plugin_get_v1(void) {
    return &kPlugin;
}
