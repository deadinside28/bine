// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine open upscaler: a cross-vendor Vulkan frame plugin (bine_frame_plugin_v1_t) for Scenario 4.
//
// It claims BINE_FRAME_ROLE_UPSCALER and turns a split-resolution pass (render-sized colour/depth
// written into a display-sized target) into:
//   1. camera_mv.comp      pixel-space motion vectors from depth + inv/prev view-projection when
//                          the game has no motion buffer (for external temporal backends);
//   2. reactive_mask.comp  R8 mask from colour/depth gradients and skinning/cel-shading hints
//                          (for external temporal backends);
//   3. an external backend loaded through include/bine/upscaler_backend_abi.h (default: fsr3 /
//      libbine_upscaler_fsr3.so when camera/motion is available; FSR4 later via the same ABI);
//   4. spatial_upscale.comp Catmull-Rom + RCAS spatial fallback when no temporal backend runs.
//
// Every check (render pass, formats, extents, required channels, ABI struct_size) runs before the
// first barrier or command; any failure returns BINE_FRAME_EVAL_FALLBACK_NATIVE with nothing
// recorded, so the game's own pass runs. The plugin allocates its images itself and only touches
// the game's layouts between GENERAL and the layout the contract declared.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include <dlfcn.h>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <vulkan/vulkan.h>

#include "bine/frame_plugin.h"
#include "bine/upscaler_backend_abi.h"
#include "fsr_capture.h"
#include "upscaler_spirv.h"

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
    Image motion;
    Image reactive;
    bool first_use = true;
    bool aux_initialized = false;
    bool backend_history_valid = false;
    uint32_t render_width = 0;
    uint32_t render_height = 0;
    uint32_t display_width = 0;
    uint32_t display_height = 0;
    VkFormat color_format = VK_FORMAT_UNDEFINED;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    VkFormat output_format = VK_FORMAT_UNDEFINED;
};

struct RetiredFrame {
    std::unique_ptr<FrameResources> resources;
    uint64_t retire_frame = 0;
};

struct CameraBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
};

enum class BackendFailure {
    kNone = 0,
    kDisabled,
    kLoadFailed,
    kInitFailed,
};

struct Backend {
    void* library = nullptr;
    const bine_upscaler_backend_v1_t* api = nullptr;
    const char* (*last_error_fn)(void*) = nullptr;
    void* context = nullptr;
    bool tried = false;
    bool usable = false;
    bool fell_back_from_fsr4 = false;
    std::string dispatch_fallback_reason;
    uint32_t fb_render_w = 0;
    uint32_t fb_render_h = 0;
    uint32_t fb_out_w = 0;
    uint32_t fb_out_h = 0;
    VkFormat fb_color_fmt = VK_FORMAT_UNDEFINED;
    VkFormat fb_depth_fmt = VK_FORMAT_UNDEFINED;
    VkFormat fb_out_fmt = VK_FORMAT_UNDEFINED;
    BackendFailure failure = BackendFailure::kNone;
    std::string fsr4_fallback_reason;
    std::string init_error;
    std::string override_spec;
    bool has_override_spec = false;
    std::string path;
    std::string assets;
};

struct State {
    BineFrameHostInfo host_copy{};
    const BineFrameHostInfo* host = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkSampler sampler_linear = VK_NULL_HANDLE;
    VkSampler sampler_nearest = VK_NULL_HANDLE;
    VkDescriptorSetLayout camera_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout reactive_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout spatial_layout = VK_NULL_HANDLE;
    VkPipelineLayout camera_pipeline_layout = VK_NULL_HANDLE;
    VkPipelineLayout reactive_pipeline_layout = VK_NULL_HANDLE;
    VkPipelineLayout spatial_pipeline_layout = VK_NULL_HANDLE;
    VkPipeline camera_pipeline = VK_NULL_HANDLE;
    VkPipeline reactive_pipeline = VK_NULL_HANDLE;
    VkPipeline spatial_pipelines[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet camera_sets[kFramesInFlight]{};
    VkDescriptorSet reactive_sets[kFramesInFlight]{};
    VkDescriptorSet spatial_sets[kFramesInFlight]{};
    CameraBuffer cameras[kFramesInFlight]{};
    std::unique_ptr<FrameResources> frame;
    std::vector<RetiredFrame> retired;
    uint64_t frame_index = 0;
    bool initialized = false;
    bool failed = false;
    bool external_ran = false;
    bool backend_region_warned = false;
    uint32_t device_caps = 0;
    bool has_device_caps = false;
    char active_path[128]{};
    // Fallback reasons repeat every frame; log each distinct one once.
    std::unordered_set<std::string> logged_fallbacks;
    Backend backend;

    PFN_vkCreateSampler create_sampler = nullptr;
    PFN_vkDestroySampler destroy_sampler = nullptr;
    PFN_vkCreateImage create_image = nullptr;
    PFN_vkDestroyImage destroy_image = nullptr;
    PFN_vkGetImageMemoryRequirements get_image_memory_requirements = nullptr;
    PFN_vkAllocateMemory allocate_memory = nullptr;
    PFN_vkFreeMemory free_memory = nullptr;
    PFN_vkBindImageMemory bind_image_memory = nullptr;
    PFN_vkCreateImageView create_image_view = nullptr;
    PFN_vkDestroyImageView destroy_image_view = nullptr;
    PFN_vkCreateBuffer create_buffer = nullptr;
    PFN_vkDestroyBuffer destroy_buffer = nullptr;
    PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements = nullptr;
    PFN_vkBindBufferMemory bind_buffer_memory = nullptr;
    PFN_vkMapMemory map_memory = nullptr;
    PFN_vkUnmapMemory unmap_memory = nullptr;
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
    PFN_vkCmdCopyImageToBuffer cmd_copy_image_to_buffer = nullptr;
    PFN_vkCmdUpdateBuffer cmd_update_buffer = nullptr;
    PFN_vkQueueWaitIdle queue_wait_idle = nullptr;
    PFN_vkDeviceWaitIdle device_wait_idle = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props = nullptr;
    BineUpscalerCapture::CaptureState* EnsureCapture() {
        if (!capture) {
            capture = std::make_unique<BineUpscalerCapture::CaptureState>();
        }
        return capture.get();
    }
    std::unique_ptr<BineUpscalerCapture::CaptureState> capture;
};

void Log(const State& state, const char* message) {
    if (state.host != nullptr && state.host->log_fn != nullptr) {
        state.host->log_fn(state.host->user_data, 0, message);
    }
}

void Logf(const State& state, const char* format, const char* argument) {
    char message[512];
    std::snprintf(message, sizeof(message), format, argument != nullptr ? argument : "");
    Log(state, message);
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
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return true;
    default:
        return false;
    }
}

bool SupportedColor(VkFormat format) {
    switch (format) {
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        return true;
    default:
        return false;
    }
}

bool SupportedDepth(VkFormat format) {
    switch (format) {
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R16_UNORM:
        return true;
    default:
        return false;
    }
}

bool SupportedMotion(VkFormat format) {
    return format == VK_FORMAT_R16G16_SFLOAT || format == VK_FORMAT_R32G32_SFLOAT ||
           format == VK_FORMAT_R16G16_SNORM;
}

bool SupportedReactive(VkFormat format) {
    return format == VK_FORMAT_R8_UNORM || format == VK_FORMAT_R16_UNORM ||
           format == VK_FORMAT_R16_SFLOAT || format == VK_FORMAT_R32_SFLOAT;
}

int OutputVariant(const State& state, VkFormat format) {
    // The storage-image format qualifier of each pipeline must match the output view: rgba16f
    // cannot imageStore into R32G32B32A32_SFLOAT and rgba8 cannot into A2B10G10R10_UNORM_PACK32,
    // so those formats are left to an external backend or fall back to the game's own pass.
    if (format == VK_FORMAT_R16G16B16A16_SFLOAT && state.spatial_pipelines[0] != VK_NULL_HANDLE) {
        return 0;
    }
    // Only R8G8B8A8_UNORM: the SPIR-V `rgba8` qualifier does not match B8G8R8A8_UNORM views.
    if (format == VK_FORMAT_R8G8B8A8_UNORM && state.spatial_pipelines[1] != VK_NULL_HANDLE) {
        return 1;
    }
    return -1;
}

uint32_t MemoryType(const State& state, uint32_t bits, VkMemoryPropertyFlags flags) {
    if (state.host == nullptr || state.host->get_instance_proc_addr == nullptr) {
        return UINT32_MAX;
    }
    const auto get = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        state.host->get_instance_proc_addr(state.host->instance,
                                           "vkGetPhysicalDeviceMemoryProperties"));
    if (get == nullptr) {
        return UINT32_MAX;
    }
    VkPhysicalDeviceMemoryProperties properties{};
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
    DestroyImage(state, &frame->motion);
    DestroyImage(state, &frame->reactive);
}

std::unique_ptr<FrameResources> CreateFrame(State* state, uint32_t render_width,
                                            uint32_t render_height, uint32_t display_width,
                                            uint32_t display_height, VkFormat color_format,
                                            VkFormat depth_format, VkFormat output_format) {
    auto frame = std::make_unique<FrameResources>();
    frame->render_width = render_width;
    frame->render_height = render_height;
    frame->display_width = display_width;
    frame->display_height = display_height;
    frame->color_format = color_format;
    frame->depth_format = depth_format;
    frame->output_format = output_format;
    const VkImageUsageFlags storage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!CreateImage(state, VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, render_width,
                     render_height, storage, &frame->motion) ||
        !CreateImage(state, VK_FORMAT_R8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, render_width,
                     render_height, storage, &frame->reactive)) {
        DestroyFrame(state, frame.get());
        return nullptr;
    }
    return frame;
}

bool CreateCameraBuffer(State* state, CameraBuffer* camera) {
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = 160; // two mat4 (128) + vec4 params (16) + padding
    info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (state->create_buffer(state->device, &info, nullptr, &camera->buffer) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements requirements{};
    state->get_buffer_memory_requirements(state->device, camera->buffer, &requirements);
    VkMemoryAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = MemoryType(*state, requirements.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (allocate.memoryTypeIndex == UINT32_MAX ||
        state->allocate_memory(state->device, &allocate, nullptr, &camera->memory) != VK_SUCCESS ||
        state->bind_buffer_memory(state->device, camera->buffer, camera->memory, 0) != VK_SUCCESS ||
        state->map_memory(state->device, camera->memory, 0, VK_WHOLE_SIZE, 0, &camera->mapped) !=
            VK_SUCCESS) {
        if (camera->buffer != VK_NULL_HANDLE) {
            state->destroy_buffer(state->device, camera->buffer, nullptr);
        }
        if (camera->memory != VK_NULL_HANDLE) {
            state->free_memory(state->device, camera->memory, nullptr);
        }
        *camera = CameraBuffer{};
        return false;
    }
    return true;
}

void DestroyCameraBuffer(State* state, CameraBuffer* camera) {
    if (camera->buffer != VK_NULL_HANDLE) {
        state->destroy_buffer(state->device, camera->buffer, nullptr);
    }
    if (camera->memory != VK_NULL_HANDLE) {
        state->free_memory(state->device, camera->memory, nullptr);
    }
    *camera = CameraBuffer{};
}

bool LoadFunctions(State* state) {
    const char* names[] = {
        "vkCreateSampler",        "vkDestroySampler",      "vkCreateImage",
        "vkDestroyImage",         "vkGetImageMemoryRequirements", "vkAllocateMemory",
        "vkFreeMemory",           "vkBindImageMemory",     "vkCreateImageView",
        "vkDestroyImageView",     "vkCreateBuffer",        "vkDestroyBuffer",
        "vkGetBufferMemoryRequirements", "vkBindBufferMemory", "vkMapMemory",
        "vkUnmapMemory",          "vkCreateShaderModule",  "vkDestroyShaderModule",
        "vkDestroyDescriptorSetLayout", "vkDestroyPipelineLayout", "vkDestroyPipeline",
        "vkDestroyDescriptorPool", "vkUpdateDescriptorSets", "vkCmdPipelineBarrier",
        "vkCmdBindPipeline",      "vkCmdBindDescriptorSets", "vkCmdPushConstants",
        "vkCmdDispatch",          "vkCmdCopyImageToBuffer", "vkCmdUpdateBuffer",
        "vkQueueWaitIdle",        "vkDeviceWaitIdle",
    };
    PFN_vkVoidFunction* slots[] = {
        reinterpret_cast<PFN_vkVoidFunction*>(&state->create_sampler),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->destroy_sampler),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->create_image),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->destroy_image),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->get_image_memory_requirements),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->allocate_memory),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->free_memory),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->bind_image_memory),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->create_image_view),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->destroy_image_view),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->create_buffer),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->destroy_buffer),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->get_buffer_memory_requirements),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->bind_buffer_memory),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->map_memory),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->unmap_memory),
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
        reinterpret_cast<PFN_vkVoidFunction*>(&state->cmd_copy_image_to_buffer),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->cmd_update_buffer),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->queue_wait_idle),
        reinterpret_cast<PFN_vkVoidFunction*>(&state->device_wait_idle),
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        *slots[i] = state->host->get_device_proc_addr(state->host->device, names[i]);
        if (*slots[i] == nullptr) {
            Logf(*state, "bine_upscaler: missing Vulkan command %s", names[i]);
            return false;
        }
    }
    return true;
}

VkShaderModule MakeModule(State& state, const BineUpscaler::Spirv& code) {
    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = code.size;
    info.pCode = code.data;
    VkShaderModule module = VK_NULL_HANDLE;
    if (state.create_shader_module(state.device, &info, nullptr, &module) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return module;
}

bool CreatePipeline(State* state, VkPipelineLayout layout, const BineUpscaler::Spirv& code,
                    VkPipeline* pipeline) {
    VkShaderModule module = MakeModule(*state, code);
    if (module == VK_NULL_HANDLE) {
        return false;
    }
    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    info.layout = layout;
    const auto create = reinterpret_cast<PFN_vkCreateComputePipelines>(
        state->host->get_device_proc_addr(state->host->device, "vkCreateComputePipelines"));
    const bool ok =
        create != nullptr &&
        create(state->device, VK_NULL_HANDLE, 1, &info, nullptr, pipeline) == VK_SUCCESS;
    state->destroy_shader_module(state->device, module, nullptr);
    return ok;
}

bool CreateDescriptorLayout(State* state, uint32_t binding_count,
                            const VkDescriptorType* types, VkDescriptorSetLayout* out) {
    std::vector<VkDescriptorSetLayoutBinding> bindings(binding_count);
    for (uint32_t i = 0; i < binding_count; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorCount = 1;
        bindings[i].descriptorType = types[i];
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    info.bindingCount = binding_count;
    info.pBindings = bindings.data();
    const auto create = reinterpret_cast<PFN_vkCreateDescriptorSetLayout>(
        state->host->get_device_proc_addr(state->host->device, "vkCreateDescriptorSetLayout"));
    return create != nullptr && create(state->device, &info, nullptr, out) == VK_SUCCESS;
}

bool CreatePipelineLayout(State* state, VkDescriptorSetLayout set_layout, uint32_t push_size,
                          VkPipelineLayout* layout) {
    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = 1;
    info.pSetLayouts = &set_layout;
    const VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size};
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &range;
    const auto create = reinterpret_cast<PFN_vkCreatePipelineLayout>(
        state->host->get_device_proc_addr(state->host->device, "vkCreatePipelineLayout"));
    return create != nullptr && create(state->device, &info, nullptr, layout) == VK_SUCCESS;
}

bool CreateSampler(State* state, VkFilter filter, VkSampler* sampler) {
    VkSamplerCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    info.magFilter = filter;
    info.minFilter = filter;
    info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    info.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    return state->create_sampler(state->device, &info, nullptr, sampler) == VK_SUCCESS;
}

bool CreateDescriptorPool(State* state) {
    const auto create = reinterpret_cast<PFN_vkCreateDescriptorPool>(
        state->host->get_device_proc_addr(state->host->device, "vkCreateDescriptorPool"));
    if (create == nullptr) {
        return false;
    }
    const VkDescriptorPoolSize sizes[3] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 512},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 256},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16},
    };
    VkDescriptorPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    info.maxSets = 64;
    info.poolSizeCount = 3;
    info.pPoolSizes = sizes;
    return create(state->device, &info, nullptr, &state->pool) == VK_SUCCESS;
}

bool CreateDescriptors(State* state) {
    const VkDescriptorType camera_types[4] = {
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
    };
    const VkDescriptorType reactive_types[4] = {
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
    };
    const VkDescriptorType spatial_types[2] = {
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    };
    if (!CreateDescriptorLayout(state, 4, camera_types, &state->camera_layout) ||
        !CreateDescriptorLayout(state, 4, reactive_types, &state->reactive_layout) ||
        !CreateDescriptorLayout(state, 2, spatial_types, &state->spatial_layout) ||
        !CreateDescriptorPool(state)) {
        return false;
    }
    const auto allocate = reinterpret_cast<PFN_vkAllocateDescriptorSets>(
        state->host->get_device_proc_addr(state->host->device, "vkAllocateDescriptorSets"));
    if (allocate == nullptr) {
        return false;
    }
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        const VkDescriptorSetLayout layouts[3] = {state->camera_layout, state->reactive_layout,
                                                  state->spatial_layout};
        VkDescriptorSet* sets[3] = {&state->camera_sets[i], &state->reactive_sets[i],
                                    &state->spatial_sets[i]};
        for (uint32_t s = 0; s < 3; ++s) {
            VkDescriptorSetAllocateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            info.descriptorPool = state->pool;
            info.descriptorSetCount = 1;
            info.pSetLayouts = &layouts[s];
            if (allocate(state->device, &info, sets[s]) != VK_SUCCESS) {
                return false;
            }
        }
        if (!CreateCameraBuffer(state, &state->cameras[i])) {
            return false;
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
    if (!CreateSampler(state, VK_FILTER_LINEAR, &state->sampler_linear) ||
        !CreateSampler(state, VK_FILTER_NEAREST, &state->sampler_nearest) ||
        !CreateDescriptors(state)) {
        state->failed = true;
        return false;
    }
    if (!CreatePipelineLayout(state, state->camera_layout, 16, &state->camera_pipeline_layout) ||
        !CreatePipelineLayout(state, state->reactive_layout, 32,
                              &state->reactive_pipeline_layout) ||
        !CreatePipelineLayout(state, state->spatial_layout, 48,
                              &state->spatial_pipeline_layout) ||
        !CreatePipeline(state, state->camera_pipeline_layout, BineUpscaler::kCameraMvSpirv,
                        &state->camera_pipeline) ||
        !CreatePipeline(state, state->reactive_pipeline_layout, BineUpscaler::kReactiveMaskSpirv,
                        &state->reactive_pipeline) ||
        !CreatePipeline(state, state->spatial_pipeline_layout, BineUpscaler::kSpatial16Spirv,
                        &state->spatial_pipelines[0]) ||
        !CreatePipeline(state, state->spatial_pipeline_layout, BineUpscaler::kSpatial8Spirv,
                        &state->spatial_pipelines[1])) {
        state->failed = true;
        return false;
    }
    state->initialized = true;
    Log(*state, "bine_upscaler: initialized (camera_mv + reactive_mask + spatial)");
    return true;
}

// --- external backend --------------------------------------------------------

bool EqualsNoCase(const char* left, const char* right) {
    if (left == nullptr || right == nullptr) {
        return false;
    }
    while (*left != '\0' && *right != '\0') {
        char a = *left++;
        char b = *right++;
        if (a >= 'A' && a <= 'Z') {
            a = static_cast<char>(a - 'A' + 'a');
        }
        if (b >= 'A' && b <= 'Z') {
            b = static_cast<char>(b - 'A' + 'a');
        }
        if (a != b) {
            return false;
        }
    }
    return *left == '\0' && *right == '\0';
}

const char* HostBackendPath(const State& state) {
    const char* spec = nullptr;
    if (state.backend.has_override_spec) {
        spec = state.backend.override_spec.c_str();
    } else if (state.host != nullptr &&
        state.host->struct_size >= offsetof(BineFrameHostInfo, upscaler_backend) +
                                      sizeof(state.host->upscaler_backend) &&
        state.host->upscaler_backend != nullptr) {
        spec = state.host->upscaler_backend;
    } else {
        spec = std::getenv("BINE_UPSCALER_BACKEND");
    }
    if (spec == nullptr) {
        return "fsr3";
    }
    if (spec[0] == '\0' || EqualsNoCase(spec, "none") || EqualsNoCase(spec, "off") ||
        EqualsNoCase(spec, "spatial")) {
        return nullptr;
    }
    return spec;
}

int32_t QueryCaps(BineFramePluginCaps* caps);

std::string ResolveSiblingLibrary(const char* so_name) {
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&QueryCaps), &info) != 0 &&
        info.dli_fname != nullptr) {
        std::string dir(info.dli_fname);
        const size_t slash = dir.find_last_of('/');
        if (slash != std::string::npos) {
            return dir.substr(0, slash + 1) + so_name;
        }
    }
    return so_name;
}

bool SpecRefersToFsr4(const char* spec) {
    if (spec == nullptr) {
        return false;
    }
    if (EqualsNoCase(spec, "fsr4")) {
        return true;
    }
    for (const char* p = spec; *p != '\0'; ++p) {
        if ((p[0] == 'f' || p[0] == 'F') && (p[1] == 's' || p[1] == 'S') &&
            (p[2] == 'r' || p[2] == 'R') && p[3] == '4') {
            return true;
        }
    }
    return false;
}

std::string ResolveBackendLibraryPath(const char* spec) {
    if (spec == nullptr || spec[0] == '\0') {
        return {};
    }
    if (EqualsNoCase(spec, "fsr3")) {
        return ResolveSiblingLibrary("libbine_upscaler_fsr3.so");
    }
    if (EqualsNoCase(spec, "fsr4")) {
        return ResolveSiblingLibrary("libbine_upscaler_fsr4.so");
    }
#if !defined(_WIN32)
    if (std::strchr(spec, '/') == nullptr && std::strchr(spec, '\\') == nullptr &&
        access(spec, R_OK) != 0) {
        const std::string sibling = ResolveSiblingLibrary(spec);
        if (access(sibling.c_str(), R_OK) == 0) {
            return sibling;
        }
    }
#endif
    return spec;
}

const char* HostAssetsDir(const State& state) {
    if (state.host != nullptr &&
        state.host->struct_size >= offsetof(BineFrameHostInfo, upscaler_assets_dir) +
                                      sizeof(state.host->upscaler_assets_dir) &&
        state.host->upscaler_assets_dir != nullptr && state.host->upscaler_assets_dir[0] != '\0') {
        return state.host->upscaler_assets_dir;
    }
    const char* environment = std::getenv("BINE_FSR4_ASSETS_DIR");
    return environment != nullptr && environment[0] != '\0' ? environment : nullptr;
}

bool TryLoadBackendSpec(State* state, const char* path_spec) {
    Backend& backend = state->backend;
    backend.path = ResolveBackendLibraryPath(path_spec);
    backend.last_error_fn = nullptr;
    backend.init_error.clear();
    const char* assets = HostAssetsDir(*state);
    backend.assets = assets != nullptr ? assets : "";
    backend.library = dlopen(backend.path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (backend.library == nullptr) {
        backend.failure = BackendFailure::kLoadFailed;
        backend.init_error = SpecRefersToFsr4(path_spec) ? "libbine_upscaler_fsr4.so missing"
                                                         : "backend dlopen failed";
        Logf(*state, "bine_upscaler: backend dlopen failed: %s", dlerror());
        return false;
    }
    const auto get = reinterpret_cast<bine_upscaler_backend_get_v1_fn_t>(
        reinterpret_cast<void (*)()>(dlsym(backend.library, BINE_UPSCALER_BACKEND_ENTRY_POINT)));
    if (get == nullptr) {
        backend.failure = BackendFailure::kLoadFailed;
        backend.init_error = "missing entry point";
        Logf(*state, "bine_upscaler: backend missing entry point: %s",
             BINE_UPSCALER_BACKEND_ENTRY_POINT);
        dlclose(backend.library);
        backend.library = nullptr;
        return false;
    }
    backend.api = get();
    if (!bine_upscaler_backend_usable(backend.api)) {
        backend.failure = BackendFailure::kLoadFailed;
        backend.init_error = "incompatible backend ABI";
        Logf(*state, "bine_upscaler: backend '%s' is not usable (ABI/status)", path_spec);
        dlclose(backend.library);
        backend.library = nullptr;
        backend.api = nullptr;
        return false;
    }
    if (state->has_device_caps) {
        const auto note_caps = reinterpret_cast<void (*)(VkDevice, uint32_t)>(
            reinterpret_cast<void (*)()>(
                dlsym(backend.library, "bine_upscaler_backend_note_device_caps_v1")));
        if (note_caps != nullptr) {
            note_caps(state->host->device, state->device_caps);
        }
    }
    backend.last_error_fn = reinterpret_cast<const char* (*)(void*)>(
        reinterpret_cast<void (*)()>(
            dlsym(backend.library, "bine_upscaler_backend_last_error_v1")));
    const auto last_init_err_fn = reinterpret_cast<const char* (*)()>(
        reinterpret_cast<void (*)()>(
            dlsym(backend.library, "bine_upscaler_backend_last_init_error_v1")));

    bine_upscaler_host_v1_t host{};
    host.struct_size = static_cast<uint32_t>(sizeof(host));
    host.abi_version = BINE_UPSCALER_BACKEND_ABI_VERSION;
    host.instance = state->host->instance;
    host.physical_device = state->host->physical_device;
    host.device = state->host->device;
    host.queue = state->host->queue;
    host.queue_family_index = state->host->queue_family_index;
    host.get_instance_proc_addr = state->host->get_instance_proc_addr;
    host.get_device_proc_addr = state->host->get_device_proc_addr;
    host.log_fn = state->host->log_fn;
    host.user_data = state->host->user_data;
    const VkResult result = backend.api->init(&host, backend.assets.c_str(), &backend.context);
    if (result != VK_SUCCESS) {
        backend.failure = BackendFailure::kInitFailed;
        const char* detail = last_init_err_fn != nullptr ? last_init_err_fn() : nullptr;
        backend.init_error = (detail != nullptr && detail[0] != '\0') ? detail : "init failed";
        char msg[320];
        std::snprintf(msg, sizeof(msg), "bine_upscaler: backend '%s' init failed (%s)",
                      path_spec != nullptr ? path_spec : "", backend.init_error.c_str());
        Log(*state, msg);
        dlclose(backend.library);
        backend.library = nullptr;
        backend.api = nullptr;
        backend.last_error_fn = nullptr;
        backend.context = nullptr;
        return false;
    }
    backend.usable = true;
    backend.failure = BackendFailure::kNone;
    Logf(*state, "bine_upscaler: external backend loaded: %s",
         backend.api->name != nullptr ? backend.api->name : "unnamed");
    return true;
}

bool EnsureBackend(State* state) {
    Backend& backend = state->backend;
    if (backend.tried) {
        return backend.usable;
    }
    backend.tried = true;
    const char* path_spec = HostBackendPath(*state);
    if (path_spec == nullptr) {
        backend.failure = BackendFailure::kDisabled;
        return false;
    }
    if (TryLoadBackendSpec(state, path_spec)) {
        return true;
    }
    if (SpecRefersToFsr4(path_spec)) {
        backend.fell_back_from_fsr4 = true;
        backend.fsr4_fallback_reason =
            backend.init_error.empty() ? "unavailable" : backend.init_error;
        Logf(*state, "bine_upscaler: FSR 4 unavailable (%s), falling back to FSR 3.1",
             backend.fsr4_fallback_reason.c_str());
        if (TryLoadBackendSpec(state, "fsr3")) {
            return true;
        }
    }
    Log(*state, "bine_upscaler: spatial fallback runs");
    return false;
}

void ShutdownBackend(State* state) {
    Backend& backend = state->backend;
    if (backend.usable && backend.api != nullptr && backend.api->shutdown != nullptr) {
        backend.api->shutdown(backend.context);
    }
    if (backend.library != nullptr) {
        dlclose(backend.library);
    }
    const bool keep_override = backend.has_override_spec;
    const std::string override_val = backend.override_spec;
    backend = Backend{};
    backend.has_override_spec = keep_override;
    backend.override_spec = override_val;
}

// --- command recording -------------------------------------------------------

void Barrier(State* state, VkCommandBuffer cmd,
             const std::vector<VkImageMemoryBarrier>& barriers, VkPipelineStageFlags src_stage,
             VkPipelineStageFlags dst_stage, VkAccessFlags src_access, VkAccessFlags dst_access) {
    if (barriers.empty()) {
        return;
    }
    VkMemoryBarrier memory{};
    memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    memory.srcAccessMask = src_access;
    memory.dstAccessMask = dst_access;
    state->cmd_pipeline_barrier(cmd, src_stage, dst_stage, 0, 1, &memory, 0, nullptr,
                                static_cast<uint32_t>(barriers.size()), barriers.data());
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

// Image memory barriers on a combined depth-stencil image must name both aspects
// (VUID-VkImageMemoryBarrier-image-03320); sampled views of it keep DEPTH only and are created by
// the host, never here.
VkImageAspectFlags AspectOf(VkFormat format) {
    if (format == VK_FORMAT_D24_UNORM_S8_UINT || format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
        return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    return IsDepthFormat(format) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
}

const BineFrameImage* UsableImage(const BineFrameImage& image) {
    return bine_frame_image_usable(&image) != 0 ? &image : nullptr;
}

BineFrameEvalStatus Fallback(State& state, const char* reason) {
    char message[256];
    std::snprintf(message, sizeof(message), "bine_upscaler: fallback: %s", reason);
    bool log = state.logged_fallbacks.insert(reason != nullptr ? reason : "").second;
    if (log) {
        Log(state, message);
    }
    return BINE_FRAME_EVAL_FALLBACK_NATIVE;
}

bool UpdateReactiveSet(State* state, uint32_t slot, const BineFrameImage& color,
                       const BineFrameImage& depth, const BineFrameImage* transparency,
                       Image* reactive) {
    const VkDescriptorImageInfo color_info{state->sampler_nearest, color.view,
                                           VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo depth_info{state->sampler_nearest, depth.view,
                                           VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo mask_info{VK_NULL_HANDLE, reactive->view,
                                          VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo trans_info{
        state->sampler_nearest, transparency != nullptr ? transparency->view : color.view,
        VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet writes[4]{};
    for (uint32_t i = 0; i < 4; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = state->reactive_sets[slot];
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
    }
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &color_info;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].pImageInfo = &depth_info;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[2].pImageInfo = &mask_info;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[3].pImageInfo = &trans_info;
    state->update_descriptor_sets(state->device, 4, writes, 0, nullptr);
    return true;
}

bool UpdateSpatialSet(State* state, uint32_t slot, const BineFrameImage& color,
                      const BineFrameImage& output) {
    const VkDescriptorImageInfo color_info{state->sampler_linear, color.view,
                                           VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo output_info{VK_NULL_HANDLE, output.view,
                                            VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = state->spatial_sets[slot];
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &color_info;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = state->spatial_sets[slot];
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[1].pImageInfo = &output_info;
    state->update_descriptor_sets(state->device, 2, writes, 0, nullptr);
    return true;
}

struct SpatialPush {
    float p0[4]; // display_w, display_h, render_w, render_h
    float p1[4]; // jitter_x, jitter_y, rcas_strength, jitter_in_ndc
    // x/y: output-region origin; z/w: output-region extent.
    float p2[4];
};

void CollectRetiredFrames(State* state) {
    auto& retired = state->retired;
    size_t write = 0;
    for (size_t i = 0; i < retired.size(); ++i) {
        if (state->frame_index >= retired[i].retire_frame + kFramesInFlight + 4) {
            DestroyFrame(state, retired[i].resources.get());
        } else {
            if (write != i) {
                retired[write] = std::move(retired[i]);
            }
            ++write;
        }
    }
    retired.resize(write);
}

bool EnsureFrame(State* state, uint32_t render_width, uint32_t render_height,
                 uint32_t display_width, uint32_t display_height, VkFormat color_format,
                 VkFormat depth_format, VkFormat output_format) {
    FrameResources* frame = state->frame.get();
    if (frame != nullptr && frame->render_width == render_width &&
        frame->render_height == render_height && frame->display_width == display_width &&
        frame->display_height == display_height && frame->color_format == color_format &&
        frame->depth_format == depth_format && frame->output_format == output_format) {
        return true;
    }
    std::unique_ptr<FrameResources> created =
        CreateFrame(state, render_width, render_height, display_width, display_height,
                    color_format, depth_format, output_format);
    if (created == nullptr) {
        Log(*state, "bine_upscaler: internal image allocation failed");
        return false;
    }
    if (state->frame != nullptr) {
        // A submitted frame may still read the old images; the SDK has no retirement fence.
        state->retired.push_back(RetiredFrame{std::move(state->frame), state->frame_index});
    }
    state->frame = std::move(created);
    return true;
}

bine_upscaler_image_t ToBackendImage(const BineFrameImage& slot, uint32_t flags) {
    bine_upscaler_image_t image;
    bine_upscaler_image_init(&image);
    image.image = slot.image;
    image.view = slot.view;
    image.format = static_cast<VkFormat>(slot.format);
    image.width = slot.width;
    image.height = slot.height;
    image.layout = VK_IMAGE_LAYOUT_GENERAL;
    image.flags = flags;
    return image;
}

/// A contract slot for an image the plugin owns (motion/reactive synthesized this frame).
BineFrameImage MakeInternalSlot(const Image& image, uint32_t width, uint32_t height) {
    BineFrameImage slot;
    bine_frame_image_init(&slot);
    slot.image = image.image;
    slot.view = image.view;
    slot.format = static_cast<uint32_t>(image.format);
    slot.width = width;
    slot.height = height;
    slot.layout_before = static_cast<uint32_t>(VK_IMAGE_LAYOUT_UNDEFINED);
    slot.layout_after = static_cast<uint32_t>(VK_IMAGE_LAYOUT_GENERAL);
    slot.quality = BINE_CHANNEL_QUALITY_ESTIMATED;
    slot.slot_flags = BINE_FRAME_IMAGE_READ;
    return slot;
}

BineUpscalerCapture::VulkanFns MakeCaptureFns(State& state) {
    BineUpscalerCapture::VulkanFns fns{};
    if (state.host != nullptr) {
        fns.physical_device = state.host->physical_device;
        fns.queue = state.host->queue;
        fns.log_fn = state.host->log_fn;
        fns.log_user_data = state.host->user_data;
        if (state.get_mem_props == nullptr && state.host->get_instance_proc_addr != nullptr) {
            state.get_mem_props = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
                state.host->get_instance_proc_addr(state.host->instance,
                                                   "vkGetPhysicalDeviceMemoryProperties"));
        }
    }
    fns.device = state.device;
    fns.get_mem_props = state.get_mem_props;
    fns.create_buffer = state.create_buffer;
    fns.destroy_buffer = state.destroy_buffer;
    fns.get_buffer_memory_requirements = state.get_buffer_memory_requirements;
    fns.allocate_memory = state.allocate_memory;
    fns.free_memory = state.free_memory;
    fns.bind_buffer_memory = state.bind_buffer_memory;
    fns.map_memory = state.map_memory;
    fns.unmap_memory = state.unmap_memory;
    fns.cmd_pipeline_barrier = state.cmd_pipeline_barrier;
    fns.cmd_copy_image_to_buffer = state.cmd_copy_image_to_buffer;
    fns.cmd_update_buffer = state.cmd_update_buffer;
    fns.queue_wait_idle = state.queue_wait_idle;
    fns.device_wait_idle = state.device_wait_idle;
    return fns;
}

const char* kName = "bine_upscaler";

int32_t QueryCaps(BineFramePluginCaps* caps) {
    if (caps == nullptr || caps->struct_size < BINE_FRAME_PLUGIN_CAPS_MIN_V1_SIZE) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    const uint32_t capacity = caps->struct_size;
    const uint32_t filled = capacity < sizeof(*caps) ? capacity : (uint32_t)sizeof(*caps);
    bine_frame_zero(caps, filled);
    caps->struct_size = filled;
    caps->abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
    caps->roles = BINE_FRAME_ROLE_UPSCALER;
    caps->supported_tiers_mask = (1u << BINE_INPUT_TIER_NATIVE_UPSCALER) |
                                 (1u << BINE_INPUT_TIER_TAA_REPLACE) |
                                 (1u << BINE_INPUT_TIER_PARTIAL_SYNTH) |
                                 (1u << BINE_INPUT_TIER_SYNTHESIZED_DRS);
    caps->required_channels = bine_frame_channel_bit(BINE_FRAME_CHANNEL_COLOR_UNRESOLVED) |
                              bine_frame_channel_bit(BINE_FRAME_CHANNEL_DEPTH) |
                              bine_frame_channel_bit(BINE_FRAME_CHANNEL_OUTPUT_COLOR);
    caps->desired_channels = bine_frame_channel_bit(BINE_FRAME_CHANNEL_MOTION_VECTORS) |
                             bine_frame_channel_bit(BINE_FRAME_CHANNEL_REACTIVE_MASK);
    // Camera matrices recovered from a bound UBO are an exact observation; an ESTIMATED matrix is
    // still usable for the depth reprojection (the plugin verifies the inversion itself).
    caps->accept_estimated = 1;
    return static_cast<int32_t>(VK_SUCCESS);
}

int32_t Init(const BineFrameHostInfo* host, void** user_ctx) {
    if (host == nullptr || user_ctx == nullptr ||
        host->abi_version != BINE_FRAME_PLUGIN_ABI_VERSION ||
        host->struct_size < offsetof(BineFrameHostInfo, user_data) + sizeof(host->user_data) ||
        host->device == VK_NULL_HANDLE ||
        host->get_instance_proc_addr == nullptr || host->get_device_proc_addr == nullptr) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    auto* state_ptr = new (std::nothrow) State{};
    if (state_ptr == nullptr) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
    State& state = *state_ptr;
    state.host_copy = BineFrameHostInfo{};
    const size_t copy_size =
        host->struct_size < sizeof(state.host_copy) ? host->struct_size : sizeof(state.host_copy);
    std::memcpy(&state.host_copy, host, copy_size);
    state.host = &state.host_copy;
    *user_ctx = state_ptr;
    return static_cast<int32_t>(VK_SUCCESS);
}

void Shutdown(void* user_ctx) {
    if (user_ctx == nullptr) {
        return;
    }
    auto* state_ptr = static_cast<State*>(user_ctx);
    State& state = *state_ptr;
    if (state.device != VK_NULL_HANDLE) {
        const BineUpscalerCapture::VulkanFns cap_fns = MakeCaptureFns(state);
        if (state.capture) {
            state.capture->FlushPending(cap_fns);
            state.capture->Destroy(cap_fns);
        }
        ShutdownBackend(&state);
        if (state.frame != nullptr) {
            DestroyFrame(&state, state.frame.get());
            state.frame.reset();
        }
        for (auto& entry : state.retired) {
            DestroyFrame(&state, entry.resources.get());
        }
        state.retired.clear();
        for (CameraBuffer& camera : state.cameras) {
            DestroyCameraBuffer(&state, &camera);
        }
        for (VkPipeline& pipeline : state.spatial_pipelines) {
            if (pipeline != VK_NULL_HANDLE) {
                state.destroy_pipeline(state.device, pipeline, nullptr);
            }
        }
        if (state.camera_pipeline != VK_NULL_HANDLE) {
            state.destroy_pipeline(state.device, state.camera_pipeline, nullptr);
        }
        if (state.reactive_pipeline != VK_NULL_HANDLE) {
            state.destroy_pipeline(state.device, state.reactive_pipeline, nullptr);
        }
        if (state.spatial_pipeline_layout != VK_NULL_HANDLE) {
            state.destroy_pipeline_layout(state.device, state.spatial_pipeline_layout, nullptr);
        }
        if (state.reactive_pipeline_layout != VK_NULL_HANDLE) {
            state.destroy_pipeline_layout(state.device, state.reactive_pipeline_layout, nullptr);
        }
        if (state.camera_pipeline_layout != VK_NULL_HANDLE) {
            state.destroy_pipeline_layout(state.device, state.camera_pipeline_layout, nullptr);
        }
        if (state.spatial_layout != VK_NULL_HANDLE) {
            state.destroy_descriptor_set_layout(state.device, state.spatial_layout, nullptr);
        }
        if (state.reactive_layout != VK_NULL_HANDLE) {
            state.destroy_descriptor_set_layout(state.device, state.reactive_layout, nullptr);
        }
        if (state.camera_layout != VK_NULL_HANDLE) {
            state.destroy_descriptor_set_layout(state.device, state.camera_layout, nullptr);
        }
        if (state.pool != VK_NULL_HANDLE) {
            state.destroy_descriptor_pool(state.device, state.pool, nullptr);
        }
        if (state.sampler_linear != VK_NULL_HANDLE) {
            state.destroy_sampler(state.device, state.sampler_linear, nullptr);
        }
        if (state.sampler_nearest != VK_NULL_HANDLE) {
            state.destroy_sampler(state.device, state.sampler_nearest, nullptr);
        }
    }
    delete state_ptr;
}

BineFrameEvalStatus DispatchUpscaler(void* user_ctx, const BineUpscalerDispatchDesc* desc) {
    if (user_ctx == nullptr) {
        return BINE_FRAME_EVAL_ERROR;
    }
    State& state = *static_cast<State*>(user_ctx);
    // Test hook: return FALLBACK_NATIVE before any recording so the layer's vkCmdBlitImage safety
    // path can be exercised in isolation (no compute commands may reach the command buffer).
    if (const char* forced = std::getenv("BINE_UPSCALER_TEST_FORCE_FALLBACK");
        forced != nullptr && std::strcmp(forced, "1") == 0) {
        return Fallback(state, "forced fallback (test)");
    }
    if (desc == nullptr || desc->command_buffer == VK_NULL_HANDLE ||
        desc->abi_version != BINE_FRAME_PLUGIN_ABI_VERSION ||
        desc->struct_size < sizeof(BineUpscalerDispatchDesc) ||
        desc->inputs.abi_version != BINE_FRAME_PLUGIN_ABI_VERSION ||
        desc->inputs.struct_size < sizeof(BineUpscalerInputs)) {
        return BINE_FRAME_EVAL_FALLBACK_NATIVE;
    }
    const BineUpscalerInputs& inputs = desc->inputs;
    const VkCommandBuffer cmd = desc->command_buffer;
    if ((inputs.flags & BINE_FRAME_DISPATCH_IN_RENDER_PASS) != 0u) {
        return Fallback(state, "inside a render pass");
    }
    const BineFrameImage* color = UsableImage(inputs.colour);
    const BineFrameImage* depth = UsableImage(inputs.depth);
    const BineFrameImage* output = UsableImage(desc->output_colour);
    if (color == nullptr || depth == nullptr || output == nullptr) {
        return Fallback(state, "missing colour/depth/output channel");
    }
    const VkFormat color_format = static_cast<VkFormat>(color->format);
    const VkFormat depth_format = static_cast<VkFormat>(depth->format);
    const VkFormat output_format = static_cast<VkFormat>(output->format);
    if (!SupportedColor(color_format) || !SupportedDepth(depth_format)) {
        return Fallback(state, "unsupported input format");
    }
    const uint32_t render_width = color->width != 0 ? color->width : inputs.render_width;
    const uint32_t render_height = color->height != 0 ? color->height : inputs.render_height;
    if (render_width == 0 || render_height == 0 || depth->width != render_width ||
        depth->height != render_height) {
        return Fallback(state, "inconsistent render extents");
    }
    if (output->width < render_width || output->height < render_height) {
        return Fallback(state, "output is not display-sized");
    }
    uint32_t output_x = 0;
    uint32_t output_y = 0;
    uint32_t output_width = output->width;
    uint32_t output_height = output->height;
    if ((inputs.flags & BINE_FRAME_DISPATCH_OUTPUT_REGION) != 0u &&
        desc->output_region_width != 0 && desc->output_region_height != 0) {
        if (desc->output_region_x >= output->width ||
            desc->output_region_y >= output->height ||
            desc->output_region_width > output->width - desc->output_region_x ||
            desc->output_region_height > output->height - desc->output_region_y) {
            return Fallback(state, "output region outside the target");
        }
        output_x = desc->output_region_x;
        output_y = desc->output_region_y;
        output_width = desc->output_region_width;
        output_height = desc->output_region_height;
    }
    if (!Initialize(&state)) {
        return Fallback(state, "initialization failed");
    }
    CollectRetiredFrames(&state);
    if (state.camera_pipeline == VK_NULL_HANDLE || state.reactive_pipeline == VK_NULL_HANDLE) {
        return Fallback(state, "missing a pipeline");
    }

    BineFrameImage motion_slot{};
    const BineFrameImage* motion = UsableImage(inputs.motion_vectors);
    const bool has_motion = motion != nullptr &&
                            SupportedMotion(static_cast<VkFormat>(motion->format)) &&
                            motion->width == render_width && motion->height == render_height;
    const bool motion_3d =
        has_motion && (inputs.flags & BINE_FRAME_DISPATCH_MV_IS_3D) != 0u;
    const bool motion_object_override =
        has_motion && (inputs.flags & BINE_FRAME_DISPATCH_MV_OBJECT_OVERRIDE) != 0u;
    const bool use_game_motion = has_motion && !motion_3d && !motion_object_override;
    const bool has_camera = inputs.camera_quality != static_cast<uint32_t>(BINE_CHANNEL_QUALITY_MISSING);
    const bool spatial_only = !use_game_motion && !has_camera;
    const bool has_resolution_split =
        render_width < output->width || render_height < output->height;
    if (spatial_only && !has_resolution_split) {
        return Fallback(state, "no usable 2D motion vectors and no camera matrices");
    }
    BineFrameImage reactive_slot{};
    const BineFrameImage* reactive = UsableImage(inputs.reactive_mask);
    const bool has_reactive = reactive != nullptr &&
                              SupportedReactive(static_cast<VkFormat>(reactive->format)) &&
                              reactive->width == render_width &&
                              reactive->height == render_height;
    const BineFrameImage* exposure = UsableImage(inputs.exposure);
    const bool has_exposure = exposure != nullptr;
    const BineFrameImage* transparency =
        desc->struct_size >=
                offsetof(BineUpscalerDispatchDesc, transparency_compose_mask) +
                    sizeof(BineFrameImage)
            ? UsableImage(desc->transparency_compose_mask)
            : nullptr;
    const bool has_transparency = transparency != nullptr &&
                                  SupportedReactive(static_cast<VkFormat>(transparency->format)) &&
                                  transparency->width == render_width &&
                                  transparency->height == render_height;
    const int variant = OutputVariant(state, output_format);
    const bool partial_region = output_x != 0 || output_y != 0 ||
                                output_width != output->width ||
                                output_height != output->height;
    bool backend = false;
    std::string spatial_reason_buf;
    const char* spatial_reason = nullptr;
    if (spatial_only) {
        spatial_reason = "no camera";
    } else if (partial_region) {
        if (!state.backend_region_warned) {
            state.backend_region_warned = true;
            Logf(state, "bine_upscaler: external backend skipped for a partial output region "
                        "(built-in spatial honours output_region)%s", "");
        }
        spatial_reason = "partial region";
    } else if (!EnsureBackend(&state)) {
        if (!state.backend.fsr4_fallback_reason.empty()) {
            spatial_reason_buf = "FSR4 fallback: " + state.backend.fsr4_fallback_reason;
            spatial_reason = spatial_reason_buf.c_str();
        } else {
            switch (state.backend.failure) {
            case BackendFailure::kDisabled:
                spatial_reason = "upscaler_backend=none";
                break;
            case BackendFailure::kLoadFailed:
                spatial_reason = "backend load failed";
                break;
            case BackendFailure::kInitFailed:
                if (!state.backend.init_error.empty()) {
                    spatial_reason_buf = "backend init: " + state.backend.init_error;
                    spatial_reason = spatial_reason_buf.c_str();
                } else {
                    spatial_reason = "backend init failed";
                }
                break;
            default:
                spatial_reason = "no backend";
                break;
            }
        }
    } else if (!state.backend.dispatch_fallback_reason.empty() &&
               state.backend.fb_render_w == render_width &&
               state.backend.fb_render_h == render_height &&
               state.backend.fb_out_w == output->width &&
               state.backend.fb_out_h == output->height &&
               state.backend.fb_color_fmt == color_format &&
               state.backend.fb_depth_fmt == depth_format &&
               state.backend.fb_out_fmt == output_format) {
        spatial_reason = state.backend.dispatch_fallback_reason.c_str();
    } else {
        backend = true;
    }
    if (!has_resolution_split && (!backend || !state.backend.usable)) {
        return Fallback(state, "output is not display-sized");
    }
    if (!backend && variant < 0) {
        return Fallback(state, "unsupported output format");
    }
    if (!EnsureFrame(&state, render_width, render_height, output->width, output->height,
                     color_format, depth_format, output_format)) {
        return Fallback(state, "frame allocation failed");
    }
    const uint32_t slot = static_cast<uint32_t>(state.frame_index % kFramesInFlight);
    FrameResources& frame = *state.frame;
    if (!use_game_motion) {
        motion_slot = MakeInternalSlot(frame.motion, render_width, render_height);
        motion = &motion_slot;
    }
    if (!has_reactive) {
        reactive_slot = MakeInternalSlot(frame.reactive, render_width, render_height);
        reactive = &reactive_slot;
    }
    const bool run_aux_passes = backend && state.backend.usable;
    if (run_aux_passes) {
        std::memcpy(state.cameras[slot].mapped, inputs.inv_view_proj,
                    sizeof(inputs.inv_view_proj));
        std::memcpy(static_cast<unsigned char*>(state.cameras[slot].mapped) + 64,
                    inputs.prev_view_proj, sizeof(inputs.prev_view_proj));
        const bool jitter_in_ndc = (inputs.flags & BINE_FRAME_DISPATCH_JITTER_IN_NDC) != 0u;
        float* camera_params =
            reinterpret_cast<float*>(static_cast<unsigned char*>(state.cameras[slot].mapped) + 128);
        camera_params[0] = static_cast<float>(render_width);
        camera_params[1] = static_cast<float>(render_height);
        camera_params[2] = (inputs.flags & BINE_FRAME_DISPATCH_REVERSED_Z) != 0u ? 1.0f : 0.0f;
        camera_params[3] = motion_object_override ? 1.0f : 0.0f;
        camera_params[4] = jitter_in_ndc ? 0.0f : inputs.jitter_x;
        camera_params[5] = jitter_in_ndc ? 0.0f : inputs.jitter_y;
        camera_params[6] = jitter_in_ndc ? 0.0f : inputs.prev_jitter_x;
        camera_params[7] = jitter_in_ndc ? 0.0f : inputs.prev_jitter_y;
        if (!use_game_motion) {
            const VkDescriptorImageInfo depth_info{state.sampler_nearest, depth->view,
                                                   VK_IMAGE_LAYOUT_GENERAL};
            const VkDescriptorBufferInfo camera_info{state.cameras[slot].buffer, 0, VK_WHOLE_SIZE};
            const VkDescriptorImageInfo motion_info{VK_NULL_HANDLE, frame.motion.view,
                                                    VK_IMAGE_LAYOUT_GENERAL};
            const VkDescriptorImageInfo obj_mv_info{
                state.sampler_nearest,
                motion_object_override ? inputs.motion_vectors.view : depth->view,
                VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet writes[4]{};
            writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[0].dstSet = state.camera_sets[slot];
            writes[0].dstBinding = 0;
            writes[0].descriptorCount = 1;
            writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[0].pImageInfo = &depth_info;
            writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[1].dstSet = state.camera_sets[slot];
            writes[1].dstBinding = 1;
            writes[1].descriptorCount = 1;
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[1].pBufferInfo = &camera_info;
            writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[2].dstSet = state.camera_sets[slot];
            writes[2].dstBinding = 2;
            writes[2].descriptorCount = 1;
            writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[2].pImageInfo = &motion_info;
            writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[3].dstSet = state.camera_sets[slot];
            writes[3].dstBinding = 3;
            writes[3].descriptorCount = 1;
            writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[3].pImageInfo = &obj_mv_info;
            state.update_descriptor_sets(state.device, 4, writes, 0, nullptr);
        }
        if (!has_reactive &&
            !UpdateReactiveSet(&state, slot, *color, *depth,
                               has_transparency ? transparency : nullptr, &frame.reactive)) {
            return Fallback(state, "reactive descriptor update failed");
        }
    }
    const bool reset = spatial_only || !frame.backend_history_valid || inputs.reset != 0u ||
                       (inputs.flags & BINE_FRAME_DISPATCH_CAMERA_CUT) != 0u;
    const auto restore_game_layouts = [&]() {
        std::vector<VkImageMemoryBarrier> restore;
        const auto add_restore = [&](VkImage image, VkImageAspectFlags aspect,
                                     VkImageLayout layout_after) {
            for (const VkImageMemoryBarrier& existing : restore) {
                if (existing.image == image) {
                    return;
                }
            }
            if (layout_after == VK_IMAGE_LAYOUT_UNDEFINED ||
                layout_after == VK_IMAGE_LAYOUT_GENERAL) {
                return;
            }
            restore.push_back(ImageBarrier(image, aspect, VK_IMAGE_LAYOUT_GENERAL, layout_after,
                                           VK_ACCESS_SHADER_WRITE_BIT,
                                           VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT));
        };
        for (const BineFrameImage* input : {color, depth, output}) {
            add_restore(input->image, AspectOf(static_cast<VkFormat>(input->format)),
                        static_cast<VkImageLayout>(input->layout_after));
        }
        if (use_game_motion) {
            add_restore(motion->image, AspectOf(static_cast<VkFormat>(motion->format)),
                        static_cast<VkImageLayout>(motion->layout_after));
        } else if (motion_object_override) {
            add_restore(inputs.motion_vectors.image,
                        AspectOf(static_cast<VkFormat>(inputs.motion_vectors.format)),
                        static_cast<VkImageLayout>(inputs.motion_vectors.layout_after));
        }
        if (has_reactive) {
            add_restore(reactive->image, AspectOf(static_cast<VkFormat>(reactive->format)),
                        static_cast<VkImageLayout>(reactive->layout_after));
        }
        if (has_exposure) {
            add_restore(exposure->image, AspectOf(static_cast<VkFormat>(exposure->format)),
                        static_cast<VkImageLayout>(exposure->layout_after));
        }
        if (has_transparency) {
            add_restore(transparency->image, AspectOf(static_cast<VkFormat>(transparency->format)),
                        static_cast<VkImageLayout>(transparency->layout_after));
        }
        Barrier(&state, cmd, restore, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    };
    std::vector<VkImageMemoryBarrier> barriers;
    const auto add = [&](VkImage image, VkImageAspectFlags aspect, VkImageLayout old_layout,
                         VkImageLayout new_layout, VkAccessFlags src, VkAccessFlags dst) {
        for (const VkImageMemoryBarrier& existing : barriers) {
            if (existing.image == image) {
                return;
            }
        }
        barriers.push_back(ImageBarrier(image, aspect, old_layout, new_layout, src, dst));
    };
    for (const BineFrameImage* input : {color, depth, output}) {
        const VkImageLayout layout_before = static_cast<VkImageLayout>(input->layout_before);
        if (layout_before == VK_IMAGE_LAYOUT_UNDEFINED) {
            add(input->image, AspectOf(static_cast<VkFormat>(input->format)),
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        } else if (layout_before != VK_IMAGE_LAYOUT_GENERAL) {
            add(input->image, AspectOf(static_cast<VkFormat>(input->format)),
                layout_before, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_READ_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
    }
    if (use_game_motion && static_cast<VkImageLayout>(motion->layout_before) != VK_IMAGE_LAYOUT_GENERAL) {
        const VkImageLayout motion_before = static_cast<VkImageLayout>(motion->layout_before);
        add(motion->image, AspectOf(static_cast<VkFormat>(motion->format)), motion_before,
            VK_IMAGE_LAYOUT_GENERAL,
            motion_before == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_SHADER_READ_BIT,
            VK_ACCESS_SHADER_READ_BIT);
    } else if (motion_object_override &&
               static_cast<VkImageLayout>(inputs.motion_vectors.layout_before) !=
                   VK_IMAGE_LAYOUT_GENERAL) {
        const VkImageLayout motion_before =
            static_cast<VkImageLayout>(inputs.motion_vectors.layout_before);
        add(inputs.motion_vectors.image,
            AspectOf(static_cast<VkFormat>(inputs.motion_vectors.format)), motion_before,
            VK_IMAGE_LAYOUT_GENERAL,
            motion_before == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_SHADER_READ_BIT,
            VK_ACCESS_SHADER_READ_BIT);
    }
    if (has_reactive && static_cast<VkImageLayout>(reactive->layout_before) != VK_IMAGE_LAYOUT_GENERAL) {
        const VkImageLayout reactive_before = static_cast<VkImageLayout>(reactive->layout_before);
        add(reactive->image, AspectOf(static_cast<VkFormat>(reactive->format)),
            reactive_before, VK_IMAGE_LAYOUT_GENERAL,
            reactive_before == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_SHADER_READ_BIT,
            VK_ACCESS_SHADER_READ_BIT);
    }
    if (has_exposure && static_cast<VkImageLayout>(exposure->layout_before) != VK_IMAGE_LAYOUT_GENERAL) {
        const VkImageLayout exposure_before = static_cast<VkImageLayout>(exposure->layout_before);
        add(exposure->image, AspectOf(static_cast<VkFormat>(exposure->format)),
            exposure_before, VK_IMAGE_LAYOUT_GENERAL,
            exposure_before == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_SHADER_READ_BIT,
            VK_ACCESS_SHADER_READ_BIT);
    }
    if (has_transparency &&
        static_cast<VkImageLayout>(transparency->layout_before) != VK_IMAGE_LAYOUT_GENERAL) {
        const VkImageLayout trans_before = static_cast<VkImageLayout>(transparency->layout_before);
        add(transparency->image, AspectOf(static_cast<VkFormat>(transparency->format)),
            trans_before, VK_IMAGE_LAYOUT_GENERAL,
            trans_before == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_SHADER_READ_BIT,
            VK_ACCESS_SHADER_READ_BIT);
    }
    if (run_aux_passes) {
        for (Image* internal : {&frame.motion, &frame.reactive}) {
            add(internal->image, VK_IMAGE_ASPECT_COLOR_BIT,
                !frame.aux_initialized ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_GENERAL, !frame.aux_initialized ? 0 : VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
        frame.aux_initialized = true;
    }
    Barrier(&state, cmd, barriers, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    if (run_aux_passes) {
        const uint32_t render_groups_x = (render_width + 7) / 8;
        const uint32_t render_groups_y = (render_height + 7) / 8;
        if (!use_game_motion) {
            state.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, state.camera_pipeline);
            state.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                           state.camera_pipeline_layout, 0, 1,
                                           &state.camera_sets[slot], 0, nullptr);
            struct CameraPush {
                float params[4];
            } camera_push{};
            camera_push.params[0] = static_cast<float>(render_width);
            camera_push.params[1] = static_cast<float>(render_height);
            camera_push.params[2] =
                (inputs.flags & BINE_FRAME_DISPATCH_REVERSED_Z) != 0u ? 1.0f : 0.0f;
            state.cmd_push_constants(cmd, state.camera_pipeline_layout,
                                     VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(camera_push),
                                     &camera_push);
            state.cmd_dispatch(cmd, render_groups_x, render_groups_y, 1);
        }
        if (!has_reactive) {
            struct ReactivePush {
                float p0[4];
                float p1[4];
            } reactive_push{};
            reactive_push.p0[0] = static_cast<float>(render_width);
            reactive_push.p0[1] = static_cast<float>(render_height);
            reactive_push.p0[2] =
                (inputs.flags & BINE_FRAME_DISPATCH_SKINNING_HINT) != 0u ? 0.2f : 0.0f;
            reactive_push.p0[3] = 1.0f;
            reactive_push.p1[0] = 0.6f;
            reactive_push.p1[1] = 0.8f;
            reactive_push.p1[2] =
                ((inputs.flags & BINE_FRAME_DISPATCH_SKINNING_HINT) != 0u ? 1.0f : 0.0f) +
                ((inputs.flags & BINE_FRAME_DISPATCH_CEL_SHADING_HINT) != 0u ? 2.0f : 0.0f);
            reactive_push.p1[3] = has_transparency ? 1.0f : 0.0f;
            state.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, state.reactive_pipeline);
            state.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                           state.reactive_pipeline_layout, 0, 1,
                                           &state.reactive_sets[slot], 0, nullptr);
            state.cmd_push_constants(cmd, state.reactive_pipeline_layout,
                                     VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(reactive_push),
                                     &reactive_push);
            state.cmd_dispatch(cmd, render_groups_x, render_groups_y, 1);
            VkMemoryBarrier memory{};
            memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            memory.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            state.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &memory, 0,
                                       nullptr, 0, nullptr);
        }

        {
            VkMemoryBarrier memory{};
            memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            memory.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            state.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &memory, 0,
                                       nullptr, 0, nullptr);
        }
    }

    // Pre-UI RCAS strength: BINE_UPSCALER_RCAS overrides (0 disables); otherwise use inputs.sharpness
    // if positive, or default to 0.35 when upscaling so 3D scenes stay crisp without touching UI.
    float rcas_strength = (render_width < output_width) ? 0.35f : 0.0f;
    if (inputs.sharpness > 0.0f) {
        rcas_strength = std::clamp(inputs.sharpness, 0.0f, 1.0f);
    }
    static const struct RcasEnvCache {
        bool has = false;
        float val = 0.0f;
    } rcas_cached = [] {
        RcasEnvCache out;
        if (const char* rcas_env = std::getenv("BINE_UPSCALER_RCAS");
            rcas_env != nullptr && rcas_env[0] != '\0') {
            char* end = nullptr;
            const float parsed = std::strtof(rcas_env, &end);
            if (end != rcas_env) {
                out.has = true;
                out.val = std::clamp(parsed, 0.0f, 1.0f);
            }
        }
        return out;
    }();
    if (rcas_cached.has) {
        rcas_strength = rcas_cached.val;
    }

    if (backend && state.backend.usable) {
        bine_upscaler_dispatch_t dispatch;
        bine_upscaler_dispatch_init(&dispatch);
        dispatch.command_buffer = cmd;
        dispatch.color = ToBackendImage(*color, BINE_UPSCALER_IMAGE_READ);
        dispatch.depth = ToBackendImage(*depth, BINE_UPSCALER_IMAGE_READ | BINE_UPSCALER_IMAGE_DEPTH);
        dispatch.motion = ToBackendImage(*motion, BINE_UPSCALER_IMAGE_READ);
        // A reactive mask generated by the layer (blend contribution of transparent scene draws)
        // is passed through to the backend. The built-in heuristic remains an opt-in fallback.
        static const bool reactive_heuristic = [] {
            const char* v = std::getenv("BINE_UPSCALER_REACTIVE");
            return v != nullptr && v[0] == '1';
        }();
        if (has_reactive || reactive_heuristic) {
            dispatch.reactive = ToBackendImage(*reactive, BINE_UPSCALER_IMAGE_READ);
        }
        if (has_exposure) {
            dispatch.exposure = ToBackendImage(*exposure, BINE_UPSCALER_IMAGE_READ);
        }
        if (has_transparency) {
            dispatch.transparency_compose = ToBackendImage(*transparency, BINE_UPSCALER_IMAGE_READ);
        }
        dispatch.output = ToBackendImage(*output, BINE_UPSCALER_IMAGE_WRITE);
        dispatch.render_width = render_width;
        dispatch.render_height = render_height;
        dispatch.display_width = output->width;
        dispatch.display_height = output->height;
        dispatch.output_x = output_x;
        dispatch.output_y = output_y;
        dispatch.output_width = output_width;
        dispatch.output_height = output_height;
        dispatch.jitter_px[0] = inputs.jitter_x;
        dispatch.jitter_px[1] = inputs.jitter_y;
        dispatch.prev_jitter_px[0] = inputs.prev_jitter_x;
        dispatch.prev_jitter_px[1] = inputs.prev_jitter_y;
        dispatch.mv_scale[0] = use_game_motion ? inputs.mv_scale_x : 1.0f;
        dispatch.mv_scale[1] = use_game_motion ? inputs.mv_scale_y : 1.0f;
        dispatch.flags = 0u;
        if ((inputs.flags & BINE_FRAME_DISPATCH_REVERSED_Z) != 0u) {
            dispatch.flags |= BINE_UPSCALER_FLAG_REVERSED_Z;
        }
        if ((inputs.flags & BINE_FRAME_DISPATCH_HDR) != 0u) {
            dispatch.flags |= BINE_UPSCALER_FLAG_HDR;
        }
        if ((inputs.flags & BINE_FRAME_DISPATCH_JITTER_IN_NDC) != 0u) {
            dispatch.flags |= BINE_UPSCALER_FLAG_JITTER_IN_NDC;
        }
        if ((inputs.flags & BINE_FRAME_DISPATCH_MV_PIXEL_SPACE) != 0u || !use_game_motion) {
            dispatch.flags |= BINE_UPSCALER_FLAG_MV_IS_PIXEL_SPACE;
        }
        if ((inputs.flags & BINE_FRAME_DISPATCH_CAMERA_CUT) != 0u) {
            dispatch.flags |= BINE_UPSCALER_FLAG_CAMERA_CUT;
        }
        if ((inputs.flags & BINE_FRAME_DISPATCH_SKINNING_HINT) != 0u) {
            dispatch.flags |= BINE_UPSCALER_FLAG_SKINNING_HINT;
        }
        if ((inputs.flags & BINE_FRAME_DISPATCH_CEL_SHADING_HINT) != 0u) {
            dispatch.flags |= BINE_UPSCALER_FLAG_CEL_SHADING_HINT;
        }
        if ((inputs.flags & BINE_FRAME_DISPATCH_DUPLICATE_FRAME) != 0u) {
            dispatch.flags |= BINE_UPSCALER_FLAG_DUPLICATE_FRAME;
        }
        dispatch.reset = reset ? 1u : 0u;
        dispatch.assets_dir = state.backend.assets.c_str();
        dispatch.frame_index = static_cast<uint32_t>(state.frame_index);
        dispatch.frame_index_u64 = state.frame_index;
        dispatch.frame_time_ms =
            (desc->dt_seconds > 0.0f && std::isfinite(desc->dt_seconds))
                ? desc->dt_seconds * 1000.0f
                : 16.6667f;
        dispatch.pre_exposure =
            (desc->pre_exposure > 0.0f && std::isfinite(desc->pre_exposure))
                ? desc->pre_exposure
                : 1.0f;
        dispatch.sharpness = rcas_strength;
        dispatch.backend_flags =
            has_exposure ? 0u : static_cast<uint32_t>(BINE_UPSCALER_BACKEND_FLAG_AUTO_EXPOSURE);
        if (rcas_strength > 0.0f) {
            dispatch.backend_flags |= BINE_UPSCALER_BACKEND_FLAG_ENABLE_SHARPENING;
        }
        float cam_near = (desc->near_plane > 0.0f && std::isfinite(desc->near_plane))
                             ? desc->near_plane
                             : 0.1f;
        float cam_far = (desc->far_plane > 0.0f && std::isfinite(desc->far_plane))
                            ? desc->far_plane
                            : 1000.0f;
        float cam_fov_v = 0.0f;
        bool depth_infinite = false;
        bool reversed_z = (inputs.flags & BINE_FRAME_DISPATCH_REVERSED_Z) != 0u;
        if (has_camera) {
            const float* p = inputs.camera_proj;
            const bool is_identity =
                std::fabs(p[0] - 1.0f) < 1e-5f && std::fabs(p[5] - 1.0f) < 1e-5f &&
                std::fabs(p[10] - 1.0f) < 1e-5f && std::fabs(p[14]) < 1e-5f;
            if (!is_identity && std::isfinite(p[5]) && std::fabs(p[5]) > 1e-4f) {
                cam_fov_v = std::clamp(2.0f * std::atan(1.0f / std::fabs(p[5])), 0.01f, 3.13f);
                const bool p_rev_z =
                    std::fabs(p[10]) < 0.5f && (p[10] * p[11] <= 1e-4f) && p[14] > 0.0f &&
                    std::fabs(p[11]) > 0.5f;
                if (p_rev_z) {
                    reversed_z = true;
                    dispatch.flags |= BINE_UPSCALER_FLAG_REVERSED_Z;
                }
                if (reversed_z) {
                    const float abs_p10 = std::fabs(p[10]);
                    if (abs_p10 < 1e-5f && std::fabs(p[11]) > 0.5f && p[14] > 0.0f) {
                        cam_near = p[14];
                        depth_infinite = true;
                    } else if (abs_p10 >= 1e-5f && p[14] > 0.0f) {
                        const float n = p[14] / (1.0f + abs_p10);
                        const float f = p[14] / abs_p10;
                        if (std::isfinite(n) && std::isfinite(f) && n > 0.0f && f > n) {
                            cam_near = n;
                            cam_far = f;
                        }
                    }
                } else if (std::fabs(p[10]) >= 1.0f - 1e-4f && p[14] < 0.0f &&
                           std::fabs(p[11]) > 0.5f) {
                    const float abs_p10 = std::fabs(p[10]);
                    const float n = std::fabs(p[14]) / abs_p10;
                    if (abs_p10 <= 1.0f + 1e-5f && std::isfinite(n) && n > 0.0f) {
                        cam_near = n;
                        depth_infinite = true;
                    } else {
                        const float f = std::fabs(p[14]) / (abs_p10 - 1.0f);
                        if (std::isfinite(n) && std::isfinite(f) && n > 0.0f && f > n) {
                            cam_near = n;
                            cam_far = f;
                        }
                    }
                }
            }
        }
        if (cam_fov_v <= 0.0f) {
            cam_fov_v = 1.0f;
            depth_infinite = true;
        }
        if (!depth_infinite && cam_far <= cam_near) {
            depth_infinite = true;
        }
        if (depth_infinite) {
            dispatch.backend_flags |= BINE_UPSCALER_BACKEND_FLAG_DEPTH_INFINITE;
        }
        dispatch.camera_near = cam_near;
        dispatch.camera_far = cam_far;
        dispatch.camera_fov_v_rad = cam_fov_v;
        if (state.backend.api->dispatch(state.backend.context, &dispatch) ==
            BINE_UPSCALER_RESULT_EXECUTED) {
            state.backend.dispatch_fallback_reason.clear();
            state.external_ran = true;
            frame.backend_history_valid = true;
            frame.first_use = false;
            const char* bname = state.backend.api->name;
            if (bname != nullptr && std::strncmp(bname, "fsr4", 4) == 0) {
                std::snprintf(state.active_path, sizeof(state.active_path), "FSR 4");
            } else if (bname != nullptr && std::strncmp(bname, "fsr3", 4) == 0) {
                if (state.backend.fell_back_from_fsr4) {
                    if (!state.backend.fsr4_fallback_reason.empty()) {
                        std::snprintf(state.active_path, sizeof(state.active_path),
                                      "FSR 3.1 (FSR4 fallback: %s)",
                                      state.backend.fsr4_fallback_reason.c_str());
                    } else {
                        std::snprintf(state.active_path, sizeof(state.active_path),
                                      "FSR 3.1 (FSR4 fallback)");
                    }
                } else {
                    std::snprintf(state.active_path, sizeof(state.active_path), "FSR 3.1");
                }
            } else {
                std::snprintf(state.active_path, sizeof(state.active_path), "%s",
                              bname != nullptr && bname[0] != '\0' ? bname : "external backend");
            }
            state.EnsureCapture()->RecordIfArmed(MakeCaptureFns(state), cmd, state.frame_index,
                                                  inputs, dispatch, use_game_motion,
                                                  has_transparency);
            restore_game_layouts();
            ++state.frame_index;
            return BINE_FRAME_EVAL_EXECUTED;
        }
        frame.backend_history_valid = false;
        const char* bname = state.backend.api->name;
        const bool is_fsr4 = bname != nullptr && std::strncmp(bname, "fsr4", 4) == 0;
        const char* b_err = state.backend.last_error_fn != nullptr
                                ? state.backend.last_error_fn(state.backend.context)
                                : nullptr;
        if (!has_resolution_split) {
            restore_game_layouts();
            if (is_fsr4 && b_err != nullptr && b_err[0] != '\0') {
                spatial_reason_buf = std::string("FSR4 declined native AA: ") + b_err;
                return Fallback(state, spatial_reason_buf.c_str());
            }
            return Fallback(state, "backend declined native AA");
        }
        if (is_fsr4) {
            spatial_reason_buf =
                std::string("FSR4 fallback: ") +
                ((b_err != nullptr && b_err[0] != '\0') ? b_err : "dispatch failed");
        } else if (state.backend.fell_back_from_fsr4 &&
                   !state.backend.fsr4_fallback_reason.empty()) {
            spatial_reason_buf = "FSR4 fallback: " + state.backend.fsr4_fallback_reason;
        } else if (b_err != nullptr && b_err[0] != '\0') {
            spatial_reason_buf = std::string("backend fallback: ") + b_err;
        } else {
            spatial_reason_buf = "backend fallback";
        }
        spatial_reason = spatial_reason_buf.c_str();
        if (state.logged_fallbacks.insert(spatial_reason_buf).second) {
            Logf(state, "bine_upscaler: %s, built-in spatial upscaler runs",
                 spatial_reason_buf.c_str());
        }
        state.backend.dispatch_fallback_reason = spatial_reason_buf;
        state.backend.fb_render_w = render_width;
        state.backend.fb_render_h = render_height;
        state.backend.fb_out_w = output->width;
        state.backend.fb_out_h = output->height;
        state.backend.fb_color_fmt = color_format;
        state.backend.fb_depth_fmt = depth_format;
        state.backend.fb_out_fmt = output_format;
    }

    if (variant < 0) {
        std::snprintf(state.active_path, sizeof(state.active_path),
                      "spatial (unsupported format)");
        restore_game_layouts();
        return Fallback(state, "unsupported output format");
    }
    if (!UpdateSpatialSet(&state, slot, *color, *output)) {
        restore_game_layouts();
        return Fallback(state, "spatial descriptor update failed");
    }
    SpatialPush push{};
    push.p0[0] = static_cast<float>(output->width);
    push.p0[1] = static_cast<float>(output->height);
    push.p0[2] = static_cast<float>(render_width);
    push.p0[3] = static_cast<float>(render_height);
    push.p1[0] = inputs.jitter_x;
    push.p1[1] = inputs.jitter_y;
    push.p1[2] = rcas_strength;
    push.p1[3] = (inputs.flags & BINE_FRAME_DISPATCH_JITTER_IN_NDC) != 0u ? 1.0f : 0.0f;
    push.p2[0] = static_cast<float>(output_x);
    push.p2[1] = static_cast<float>(output_y);
    push.p2[2] = static_cast<float>(output_width);
    push.p2[3] = static_cast<float>(output_height);
    const uint32_t display_groups_x = (output_width + 7) / 8;
    const uint32_t display_groups_y = (output_height + 7) / 8;
    state.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, state.spatial_pipelines[variant]);
    state.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   state.spatial_pipeline_layout, 0, 1,
                                   &state.spatial_sets[slot], 0, nullptr);
    state.cmd_push_constants(cmd, state.spatial_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                             sizeof(push), &push);
    state.cmd_dispatch(cmd, display_groups_x, display_groups_y, 1);

    if (spatial_reason != nullptr) {
        std::snprintf(state.active_path, sizeof(state.active_path), "spatial (%s)", spatial_reason);
    } else {
        std::snprintf(state.active_path, sizeof(state.active_path), "spatial");
    }
    restore_game_layouts();

    frame.first_use = false;
    frame.backend_history_valid = false;
    ++state.frame_index;
    return BINE_FRAME_EVAL_EXECUTED;
}

int32_t QueryRequiredVkExtensions(BineFramePluginVkExtensions* out_extensions) {
    if (out_extensions == nullptr ||
        out_extensions->struct_size < sizeof(BineFramePluginVkExtensions) ||
        out_extensions->abi_version != BINE_FRAME_PLUGIN_ABI_VERSION) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    static const char* const kDeviceExts[] = {
        "VK_KHR_compute_shader_derivatives",
    };
    out_extensions->instance_extension_count = 0;
    out_extensions->device_extension_count = 1;
    if (out_extensions->device_extensions != nullptr) {
        out_extensions->device_extensions[0] = kDeviceExts[0];
    }
    return static_cast<int32_t>(VK_SUCCESS);
}

const BineFramePluginVtable& Vtable() {
    static const BineFramePluginVtable vtable = [] {
        BineFramePluginVtable v{};
        v.struct_size = sizeof(v);
        v.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
        v.name = kName;
        v.plugin_version = 1;
        v.init = Init;
        v.shutdown = Shutdown;
        v.query_caps = QueryCaps;
        v.dispatch_upscaler = DispatchUpscaler;
        v.query_required_vk_extensions = QueryRequiredVkExtensions;
        return v;
    }();
    return vtable;
}

} // namespace

extern "C" BINE_FRAME_PLUGIN_EXPORT const BineFramePluginVtable* BineFramePluginGetVtable(void) {
    return &Vtable();
}

extern "C" BINE_FRAME_PLUGIN_EXPORT const char* BineUpscalerActivePath(void* user_ctx) {
    if (user_ctx == nullptr) {
        return nullptr;
    }
    const State& state = *static_cast<const State*>(user_ctx);
    return state.active_path[0] != '\0' ? state.active_path : nullptr;
}

extern "C" BINE_FRAME_PLUGIN_EXPORT void BineUpscalerSetBackend(void* user_ctx,
                                                                 const char* backend_spec) {
    if (user_ctx == nullptr) {
        return;
    }
    State& state = *static_cast<State*>(user_ctx);
    if (state.device_wait_idle != nullptr && state.device != VK_NULL_HANDLE) {
        state.device_wait_idle(state.device);
    }
    ShutdownBackend(&state);
    if (backend_spec != nullptr) {
        state.backend.has_override_spec = true;
        state.backend.override_spec = backend_spec;
    } else {
        state.backend.has_override_spec = false;
        state.backend.override_spec.clear();
    }
    if (state.frame) {
        state.frame->backend_history_valid = false;
        state.frame->first_use = true;
    }
    state.active_path[0] = '\0';
}

extern "C" BINE_FRAME_PLUGIN_EXPORT void BineUpscalerOnPresent(void* user_ctx) {
    if (user_ctx == nullptr) {
        return;
    }
    State& state = *static_cast<State*>(user_ctx);
    if (state.device != VK_NULL_HANDLE && state.capture) {
        state.capture->FlushPending(MakeCaptureFns(state));
    }
}

extern "C" BINE_FRAME_PLUGIN_EXPORT void BineUpscalerSetCaptureMeta(
    void* user_ctx, float vs_jitter_ndc_x, float vs_jitter_ndc_y, float vs_jitter_px_x,
    float vs_jitter_px_y, const char* jitter_mode, const char* camera_source, uint32_t y_flipped) {
    if (user_ctx == nullptr) {
        return;
    }
    State& state = *static_cast<State*>(user_ctx);
    state.EnsureCapture()->SetMeta(vs_jitter_ndc_x, vs_jitter_ndc_y, vs_jitter_px_x,
                                   vs_jitter_px_y, jitter_mode, camera_source, y_flipped);
}

extern "C" BINE_FRAME_PLUGIN_EXPORT void BineUpscalerNoteDeviceCaps(void* user_ctx,
                                                                    uint32_t caps) {
    if (user_ctx == nullptr) {
        return;
    }
    State& state = *static_cast<State*>(user_ctx);
    state.device_caps = caps;
    state.has_device_caps = true;
    if (state.backend.library != nullptr && state.host != nullptr &&
        state.host->device != VK_NULL_HANDLE) {
        const auto note_caps = reinterpret_cast<void (*)(VkDevice, uint32_t)>(
            reinterpret_cast<void (*)()>(
                dlsym(state.backend.library, "bine_upscaler_backend_note_device_caps_v1")));
        if (note_caps != nullptr) {
            note_caps(state.host->device, caps);
        }
    }
}
