// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// test_rt_denoiser: headless Vulkan client for the RT denoiser plugin.
//
// e2e       four synthetic RT frames (two flat surfaces, opposite normals, strong per-frame Monte
//           Carlo noise) through the real bine layer and libbine_rt_denoiser.so. The client reads
//           back the last noisy input and the denoised output and asserts that the per-region
//           spatial stddev drops by at least 4x while the step contrast keeps >= 80%.
// fallback  the same frames with a depth format the plugin does not accept (D24_UNORM_S8_UINT).
//           evaluate() must return FALLBACK_NATIVE, the layer runs the game's own denoiser and the
//           readback is its 7.0 marker.
// direct    no layer: the plugin is called directly (dlopen) with hand-built contracts to prove
//           that BINE_FRAME_FLAG_CAMERA_CUT resets the history without ghosting and that a
//           contract without normals_roughness returns FALLBACK_NATIVE.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "bine/frame_pipeline_sdk.h"

namespace {

constexpr uint32_t kWidth = 64;
constexpr uint32_t kHeight = 64;
constexpr float kNoise = 0.35f;

int Fail(const char* what, VkResult result) {
    std::fprintf(stderr, "test_rt_denoiser: %s -> %d\n", what, static_cast<int>(result));
    return 1;
}

int FailMessage(const std::string& message) {
    std::fprintf(stderr, "test_rt_denoiser: %s\n", message.c_str());
    return 1;
}

std::vector<uint32_t> ReadSpirv(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return {};
    }
    const std::streamsize bytes = file.tellg();
    if (bytes <= 0 || bytes % 4 != 0) {
        return {};
    }
    std::vector<uint32_t> words(static_cast<size_t>(bytes) / 4);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(words.data()), bytes);
    return words;
}

uint32_t MemoryType(VkPhysicalDevice physical, uint32_t bits, VkMemoryPropertyFlags flags) {
    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(physical, &memory);
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0 && (memory.memoryTypes[i].propertyFlags & flags) == flags) {
            return i;
        }
    }
    return UINT32_MAX;
}

uint16_t FloatToHalf(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xffu) - 127;
    uint32_t mantissa = bits & 0x7fffffu;
    if (exponent == 128) {
        return static_cast<uint16_t>(sign | 0x7c00u | (mantissa != 0 ? 0x200u : 0u));
    }
    if (exponent > 15) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (exponent < -14) {
        if (exponent < -24) {
            return static_cast<uint16_t>(sign);
        }
        mantissa |= 0x800000u;
        const int shift = -exponent - 14;
        const uint32_t rounded = (mantissa + (1u << (shift + 12))) >> (shift + 13);
        return static_cast<uint16_t>(sign | rounded);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent + 15) << 10) |
                                 ((mantissa + 0x1000u) >> 13));
}

float HalfToFloat(uint16_t value) {
    const uint32_t sign = (value >> 15) & 1u;
    const uint32_t exponent = (value >> 10) & 0x1fu;
    const uint32_t mantissa = value & 0x3ffu;
    float result = 0.0f;
    if (exponent == 0) {
        result = mantissa != 0 ? std::ldexp(static_cast<float>(mantissa), -24) : 0.0f;
    } else if (exponent == 0x1f) {
        result = mantissa != 0 ? 0.0f : 1.0f;
    } else {
        result = std::ldexp(static_cast<float>(mantissa + 1024), static_cast<int>(exponent) - 25);
    }
    return sign != 0 ? -result : result;
}

struct Context {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = UINT32_MAX;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    uint32_t width = 0;
    uint32_t height = 0;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
};

int CreateContext(Context* context, bool enable_layer) {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_2;
    const char* layers[] = {"VK_LAYER_BINE_shader_mods"};
    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app;
    if (enable_layer) {
        instance_info.enabledLayerCount = 1;
        instance_info.ppEnabledLayerNames = layers;
    }
    VkResult result = vkCreateInstance(&instance_info, nullptr, &context->instance);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateInstance", result);
    }
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(context->instance, &count, nullptr);
    if (count == 0) {
        return Fail("vkEnumeratePhysicalDevices", VK_ERROR_INITIALIZATION_FAILED);
    }
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(context->instance, &count, devices.data());
    context->physical = devices[0];
    for (VkPhysicalDevice candidate : devices) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(candidate, &properties);
        if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            context->physical = candidate;
            break;
        }
    }
    uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(context->physical, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(context->physical, &family_count, families.data());
    for (uint32_t i = 0; i < family_count; ++i) {
        if ((families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
            context->queue_family = i;
            break;
        }
    }
    if (context->queue_family == UINT32_MAX) {
        return Fail("no compute queue", VK_ERROR_INITIALIZATION_FAILED);
    }
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = context->queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    result = vkCreateDevice(context->physical, &device_info, nullptr, &context->device);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateDevice", result);
    }
    vkGetDeviceQueue(context->device, context->queue_family, 0, &context->queue);
    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = context->queue_family;
    result = vkCreateCommandPool(context->device, &pool_info, nullptr, &context->pool);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateCommandPool", result);
    }
    VkCommandBufferAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc.commandPool = context->pool;
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount = 1;
    result = vkAllocateCommandBuffers(context->device, &alloc, &context->cmd);
    if (result != VK_SUCCESS) {
        return Fail("vkAllocateCommandBuffers", result);
    }
    return 0;
}

void DestroyContext(Context* context) {
    if (context->device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(context->device);
        if (context->pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(context->device, context->pool, nullptr);
        }
        vkDestroyDevice(context->device, nullptr);
    }
    if (context->instance != VK_NULL_HANDLE) {
        vkDestroyInstance(context->instance, nullptr);
    }
}

Image CreateImage(Context& context, VkFormat format, uint32_t width, uint32_t height,
                  VkImageUsageFlags usage, VkImageAspectFlags aspect) {
    Image result;
    result.format = format;
    result.aspect = aspect;
    result.width = width;
    result.height = height;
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
    if (vkCreateImage(context.device, &info, nullptr, &result.image) != VK_SUCCESS) {
        return Image{};
    }
    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(context.device, result.image, &requirements);
    uint32_t type = MemoryType(context.physical, requirements.memoryTypeBits,
                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type == UINT32_MAX) {
        type = MemoryType(context.physical, requirements.memoryTypeBits, 0);
    }
    VkMemoryAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = type;
    if (vkAllocateMemory(context.device, &allocate, nullptr, &result.memory) != VK_SUCCESS ||
        vkBindImageMemory(context.device, result.image, result.memory, 0) != VK_SUCCESS) {
        return Image{};
    }
    VkImageViewCreateInfo view{};
    view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view.image = result.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange = {aspect, 0, 1, 0, 1};
    if (vkCreateImageView(context.device, &view, nullptr, &result.view) != VK_SUCCESS) {
        return Image{};
    }
    return result;
}

void DestroyImage(Context& context, Image* image) {
    if (image->view != VK_NULL_HANDLE) {
        vkDestroyImageView(context.device, image->view, nullptr);
    }
    if (image->image != VK_NULL_HANDLE) {
        vkDestroyImage(context.device, image->image, nullptr);
    }
    if (image->memory != VK_NULL_HANDLE) {
        vkFreeMemory(context.device, image->memory, nullptr);
    }
    *image = Image{};
}

Buffer CreateBuffer(Context& context, VkDeviceSize size, const void* data) {
    Buffer result;
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(context.device, &info, nullptr, &result.buffer) != VK_SUCCESS) {
        return Buffer{};
    }
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(context.device, result.buffer, &requirements);
    const uint32_t type =
        MemoryType(context.physical, requirements.memoryTypeBits,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = type;
    if (type == UINT32_MAX ||
        vkAllocateMemory(context.device, &allocate, nullptr, &result.memory) != VK_SUCCESS ||
        vkBindBufferMemory(context.device, result.buffer, result.memory, 0) != VK_SUCCESS) {
        return Buffer{};
    }
    if (data != nullptr) {
        void* mapped = nullptr;
        if (vkMapMemory(context.device, result.memory, 0, size, 0, &mapped) == VK_SUCCESS) {
            std::memcpy(mapped, data, static_cast<size_t>(size));
            vkUnmapMemory(context.device, result.memory);
        }
    }
    return result;
}

void DestroyBuffer(Context& context, Buffer* buffer) {
    if (buffer->buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(context.device, buffer->buffer, nullptr);
    }
    if (buffer->memory != VK_NULL_HANDLE) {
        vkFreeMemory(context.device, buffer->memory, nullptr);
    }
    *buffer = Buffer{};
}

void ImageBarrier(VkCommandBuffer cmd, const Image& image, VkImageLayout old_layout,
                  VkImageLayout new_layout, VkPipelineStageFlags src_stage,
                  VkPipelineStageFlags dst_stage, VkAccessFlags src_access,
                  VkAccessFlags dst_access) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = src_access;
    barrier.dstAccessMask = dst_access;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image.image;
    barrier.subresourceRange = {image.aspect, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

int SubmitAndWait(Context& context) {
    if (vkEndCommandBuffer(context.cmd) != VK_SUCCESS) {
        return FailMessage("vkEndCommandBuffer");
    }
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &context.cmd;
    const VkResult result = vkQueueSubmit(context.queue, 1, &submit, VK_NULL_HANDLE);
    if (result != VK_SUCCESS) {
        return Fail("vkQueueSubmit", result);
    }
    vkQueueWaitIdle(context.queue);
    return 0;
}

int BeginCommand(Context& context) {
    vkResetCommandBuffer(context.cmd, 0);
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    const VkResult result = vkBeginCommandBuffer(context.cmd, &begin);
    return result == VK_SUCCESS ? 0 : Fail("vkBeginCommandBuffer", result);
}

void UploadImage(Context& context, Image* image, const void* data, VkDeviceSize bytes) {
    Buffer staging = CreateBuffer(context, bytes, data);
    if (staging.buffer == VK_NULL_HANDLE) {
        return;
    }
    BeginCommand(context);
    ImageBarrier(context.cmd, *image, image->layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                 VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {image->aspect, 0, 0, 1};
    copy.imageExtent = {image->width, image->height, 1};
    vkCmdCopyBufferToImage(context.cmd, staging.buffer, image->image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    ImageBarrier(context.cmd, *image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_ACCESS_SHADER_READ_BIT);
    SubmitAndWait(context);
    DestroyBuffer(context, &staging);
    image->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

void ClearDepth(Context& context, Image* image) {
    BeginCommand(context);
    ImageBarrier(context.cmd, *image, image->layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                 VK_ACCESS_TRANSFER_WRITE_BIT);
    VkClearDepthStencilValue clear{1.0f, 0};
    VkImageSubresourceRange range{image->aspect, 0, 1, 0, 1};
    vkCmdClearDepthStencilImage(context.cmd, image->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                &clear, 1, &range);
    ImageBarrier(context.cmd, *image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_ACCESS_SHADER_READ_BIT);
    SubmitAndWait(context);
    image->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

/// Reads an rgba16f image (four components per pixel). The image is left in
/// VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL unless `restore` is not UNDEFINED.
std::vector<float> ReadColor(Context& context, Image* image, VkImageLayout restore) {
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(image->width) * image->height * 8;
    Buffer staging = CreateBuffer(context, bytes, nullptr);
    if (staging.buffer == VK_NULL_HANDLE) {
        return {};
    }
    BeginCommand(context);
    ImageBarrier(context.cmd, *image, image->layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {image->width, image->height, 1};
    vkCmdCopyImageToBuffer(context.cmd, image->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           staging.buffer, 1, &copy);
    if (restore != VK_IMAGE_LAYOUT_UNDEFINED) {
        ImageBarrier(context.cmd, *image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, restore,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                     VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT);
    }
    if (SubmitAndWait(context) != 0) {
        DestroyBuffer(context, &staging);
        return {};
    }
    std::vector<float> result(static_cast<size_t>(image->width) * image->height * 4, 0.0f);
    void* mapped = nullptr;
    if (vkMapMemory(context.device, staging.memory, 0, bytes, 0, &mapped) == VK_SUCCESS) {
        const uint16_t* half = static_cast<const uint16_t*>(mapped);
        for (size_t i = 0; i < result.size(); ++i) {
            result[i] = HalfToFloat(half[i]);
        }
        vkUnmapMemory(context.device, staging.memory);
    }
    DestroyBuffer(context, &staging);
    image->layout = restore != VK_IMAGE_LAYOUT_UNDEFINED ? restore
                                                         : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    return result;
}

struct Stats {
    double mean = 0.0;
    double stddev = 0.0;
};

Stats RegionStats(const std::vector<float>& pixels, uint32_t width, uint32_t x0, uint32_t x1,
                  uint32_t y0, uint32_t y1) {
    Stats stats;
    double sum = 0.0;
    double sum2 = 0.0;
    size_t count = 0;
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = x0; x < x1; ++x) {
            const size_t index = (static_cast<size_t>(y) * width + x) * 4;
            const double luma = 0.2126 * pixels[index] + 0.7152 * pixels[index + 1] +
                                0.0722 * pixels[index + 2];
            sum += luma;
            sum2 += luma * luma;
            ++count;
        }
    }
    if (count != 0) {
        stats.mean = sum / static_cast<double>(count);
        const double variance = sum2 / static_cast<double>(count) - stats.mean * stats.mean;
        stats.stddev = std::sqrt(variance > 0.0 ? variance : 0.0);
    }
    return stats;
}

Stats ImageStats(const std::vector<float>& pixels, uint32_t width, uint32_t height) {
    return RegionStats(pixels, width, 0, width, 0, height);
}

// --- E2E: the real layer ----------------------------------------------------

struct Pipeline {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
};

void DestroyPipeline(Context& context, Pipeline* pipeline) {
    if (pipeline->pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(context.device, pipeline->pipeline, nullptr);
    }
    if (pipeline->layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(context.device, pipeline->layout, nullptr);
    }
    if (pipeline->set_layout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(context.device, pipeline->set_layout, nullptr);
    }
    *pipeline = Pipeline{};
}

Pipeline CreateComputePipeline(Context& context, const std::vector<uint32_t>& code,
                               const std::vector<VkDescriptorSetLayoutBinding>& bindings,
                               uint32_t push_bytes) {
    Pipeline result;
    VkDescriptorSetLayoutCreateInfo set_info{};
    set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    set_info.bindingCount = static_cast<uint32_t>(bindings.size());
    set_info.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(context.device, &set_info, nullptr, &result.set_layout) !=
        VK_SUCCESS) {
        return Pipeline{};
    }
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &result.set_layout;
    layout_info.pushConstantRangeCount = push_bytes != 0 ? 1 : 0;
    layout_info.pPushConstantRanges = push_bytes != 0 ? &range : nullptr;
    if (vkCreatePipelineLayout(context.device, &layout_info, nullptr, &result.layout) !=
        VK_SUCCESS) {
        return Pipeline{};
    }
    VkShaderModuleCreateInfo module_info{};
    module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    module_info.codeSize = code.size() * 4;
    module_info.pCode = code.data();
    VkShaderModule module = VK_NULL_HANDLE;
    if (code.empty() ||
        vkCreateShaderModule(context.device, &module_info, nullptr, &module) != VK_SUCCESS) {
        return Pipeline{};
    }
    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    info.layout = result.layout;
    const VkResult created =
        vkCreateComputePipelines(context.device, VK_NULL_HANDLE, 1, &info, nullptr,
                                 &result.pipeline);
    vkDestroyShaderModule(context.device, module, nullptr);
    if (created != VK_SUCCESS) {
        return Pipeline{};
    }
    return result;
}

VkDescriptorSet CreateSet(Context& context, VkDescriptorPool pool, VkDescriptorSetLayout layout) {
    VkDescriptorSetAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocate.descriptorPool = pool;
    allocate.descriptorSetCount = 1;
    allocate.pSetLayouts = &layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    return vkAllocateDescriptorSets(context.device, &allocate, &set) == VK_SUCCESS ? set
                                                                                  : VK_NULL_HANDLE;
}

VkDescriptorSetLayoutBinding Binding(uint32_t binding, VkDescriptorType type) {
    VkDescriptorSetLayoutBinding result{};
    result.binding = binding;
    result.descriptorType = type;
    result.descriptorCount = 1;
    result.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    return result;
}

void WriteImage(Context& context, VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                VkImageView view, VkImageLayout layout, VkSampler sampler) {
    VkDescriptorImageInfo info{};
    info.sampler = type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ? sampler : VK_NULL_HANDLE;
    info.imageView = view;
    info.imageLayout = layout;
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set;
    write.dstBinding = binding;
    write.descriptorCount = 1;
    write.descriptorType = type;
    write.pImageInfo = &info;
    vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
}

struct PushScene {
    float p0[4];
};

struct PushDenoiser {
    float p0[4];
};

std::vector<uint16_t> UniformColor(uint32_t width, uint32_t height, float value) {
    std::vector<uint16_t> half(static_cast<size_t>(width) * height * 4);
    for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
        half[i * 4 + 0] = FloatToHalf(value);
        half[i * 4 + 1] = FloatToHalf(value);
        half[i * 4 + 2] = FloatToHalf(value);
        half[i * 4 + 3] = FloatToHalf(1.0f);
    }
    return half;
}

std::vector<uint16_t> UniformNormals(uint32_t width, uint32_t height) {
    std::vector<uint16_t> half(static_cast<size_t>(width) * height * 4);
    for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
        half[i * 4 + 0] = FloatToHalf(0.5f);
        half[i * 4 + 1] = FloatToHalf(0.5f);
        half[i * 4 + 2] = FloatToHalf(1.0f);
        half[i * 4 + 3] = FloatToHalf(0.2f);
    }
    return half;
}

int RunDirect(Context& context, const char* plugin_path) {
    using GetPlugin = const bine_frame_plugin_v1_t* (*)();
    void* handle = dlopen(plugin_path, RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        return FailMessage(std::string("dlopen: ") + (dlerror() != nullptr ? dlerror() : "?"));
    }
    GetPlugin get_plugin = reinterpret_cast<GetPlugin>(dlsym(handle, BINE_FRAME_PLUGIN_ENTRY_POINT));
    if (get_plugin == nullptr) {
        dlclose(handle);
        return FailMessage("bine_frame_plugin_get_v1 not found");
    }
    const bine_frame_plugin_v1_t* plugin = get_plugin();
    if (plugin == nullptr || plugin->query_caps == nullptr || plugin->init == nullptr ||
        plugin->evaluate == nullptr) {
        dlclose(handle);
        return FailMessage("plugin interface is incomplete");
    }
    bine_frame_plugin_caps_t caps;
    caps.struct_size = sizeof(caps);
    caps.abi_version = BINE_FRAME_PIPELINE_SDK_VERSION;
    if (plugin->query_caps(&caps) != VK_SUCCESS || (caps.roles & BINE_FRAME_ROLE_DENOISER) == 0 ||
        (caps.required_channels & bine_frame_channel_bit(BINE_FRAME_CHANNEL_NORMALS_ROUGHNESS)) ==
            0) {
        dlclose(handle);
        return FailMessage("plugin caps do not claim the denoiser role and normals_roughness");
    }
    bine_frame_host_v1_t host{};
    host.struct_size = sizeof(host);
    host.abi_version = BINE_FRAME_PIPELINE_SDK_VERSION;
    host.instance = context.instance;
    host.physical_device = context.physical;
    host.device = context.device;
    host.queue = context.queue;
    host.queue_family_index = context.queue_family;
    host.get_instance_proc_addr = &vkGetInstanceProcAddr;
    host.get_device_proc_addr = &vkGetDeviceProcAddr;
    void* user = nullptr;
    if (plugin->init(&host, &user) != VK_SUCCESS) {
        dlclose(handle);
        return FailMessage("plugin init failed");
    }

    const VkImageUsageFlags sampled = VK_IMAGE_USAGE_SAMPLED_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    Image color = CreateImage(context, VK_FORMAT_R16G16B16A16_SFLOAT, 32, 32, sampled,
                              VK_IMAGE_ASPECT_COLOR_BIT);
    Image depth = CreateImage(context, VK_FORMAT_D32_SFLOAT, 32, 32, sampled,
                              VK_IMAGE_ASPECT_DEPTH_BIT);
    Image normals = CreateImage(context, VK_FORMAT_R16G16B16A16_SFLOAT, 32, 32, sampled,
                                VK_IMAGE_ASPECT_COLOR_BIT);
    Image motion = CreateImage(context, VK_FORMAT_R16G16_SFLOAT, 32, 32, sampled,
                               VK_IMAGE_ASPECT_COLOR_BIT);
    Image output = CreateImage(context, VK_FORMAT_R16G16B16A16_SFLOAT, 32, 32,
                               VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                               VK_IMAGE_ASPECT_COLOR_BIT);
    if (color.image == VK_NULL_HANDLE || depth.image == VK_NULL_HANDLE ||
        normals.image == VK_NULL_HANDLE || motion.image == VK_NULL_HANDLE ||
        output.image == VK_NULL_HANDLE) {
        dlclose(handle);
        return FailMessage("direct images");
    }
    std::vector<float> depth_values(32 * 32, 2.0f);
    std::vector<uint16_t> normals_half = UniformNormals(32, 32);
    std::vector<uint16_t> motion_half(32 * 32 * 2, FloatToHalf(0.0f));

    auto make_contract = [&](VkImageLayout output_layout, bool camera_cut, bool with_normals) {
        bine_frame_contract_t contract;
        bine_frame_contract_init(&contract);
        contract.active_role = BINE_FRAME_ROLE_DENOISER;
        contract.render_width = 32;
        contract.render_height = 32;
        contract.mv_scale[0] = 1.0f;
        contract.mv_scale[1] = 1.0f;
        if (camera_cut) {
            contract.flags |= BINE_FRAME_FLAG_CAMERA_CUT;
        }
        auto fill = [&](bine_frame_image_slot_t* slot, const Image& image,
                        VkImageLayout layout, uint32_t flags) {
            slot->image = image.image;
            slot->view = image.view;
            slot->format = image.format;
            slot->width = image.width;
            slot->height = image.height;
            slot->layout_before = layout;
            slot->layout_after = layout;
            slot->quality = BINE_CHANNEL_EXACT;
            slot->slot_flags = flags;
        };
        fill(bine_frame_contract_channel(&contract, BINE_FRAME_CHANNEL_NOISY_DIFFUSE), color,
             color.layout, BINE_FRAME_SLOT_READ);
        fill(bine_frame_contract_channel(&contract, BINE_FRAME_CHANNEL_DEPTH), depth,
             depth.layout, BINE_FRAME_SLOT_READ);
        if (with_normals) {
            fill(bine_frame_contract_channel(&contract, BINE_FRAME_CHANNEL_NORMALS_ROUGHNESS),
                 normals, normals.layout, BINE_FRAME_SLOT_READ);
        }
        fill(bine_frame_contract_channel(&contract, BINE_FRAME_CHANNEL_MOTION_VECTORS), motion,
             motion.layout, BINE_FRAME_SLOT_READ);
        fill(bine_frame_contract_channel(&contract, BINE_FRAME_CHANNEL_DENOISED_OUTPUT), output,
             output_layout, BINE_FRAME_SLOT_WRITE);
        return contract;
    };

    auto upload_inputs = [&](float value) {
        std::vector<uint16_t> color_half = UniformColor(32, 32, value);
        Buffer color_buffer = CreateBuffer(context, color_half.size() * 2, color_half.data());
        Buffer depth_buffer =
            CreateBuffer(context, depth_values.size() * 4, depth_values.data());
        Buffer normals_buffer =
            CreateBuffer(context, normals_half.size() * 2, normals_half.data());
        Buffer motion_buffer =
            CreateBuffer(context, motion_half.size() * 2, motion_half.data());
        BeginCommand(context);
        auto upload = [&](Image* image, const Buffer& staging) {
            ImageBarrier(context.cmd, *image, image->layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         VK_ACCESS_TRANSFER_WRITE_BIT);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {image->aspect, 0, 0, 1};
            copy.imageExtent = {image->width, image->height, 1};
            vkCmdCopyBufferToImage(context.cmd, staging.buffer, image->image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
            ImageBarrier(context.cmd, *image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            image->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        };
        upload(&color, color_buffer);
        upload(&depth, depth_buffer);
        upload(&normals, normals_buffer);
        upload(&motion, motion_buffer);
        SubmitAndWait(context);
        DestroyBuffer(context, &color_buffer);
        DestroyBuffer(context, &depth_buffer);
        DestroyBuffer(context, &normals_buffer);
        DestroyBuffer(context, &motion_buffer);
    };

    struct Step {
        float value;
        bool camera_cut;
        const char* name;
    };
    const Step steps[4] = {{0.2f, true, "reset-a"}, {0.2f, false, "history-a"},
                           {0.9f, true, "camera-cut-b"}, {0.9f, false, "after-cut-b"}};
    for (const Step& step : steps) {
        upload_inputs(step.value);
        bine_frame_contract_t contract =
            make_contract(output.layout, step.camera_cut, true);
        BeginCommand(context);
        const bine_frame_eval_status_t status = plugin->evaluate(user, context.cmd, &contract);
        if (status != BINE_FRAME_EVAL_EXECUTED) {
            SubmitAndWait(context);
            dlclose(handle);
            return FailMessage(std::string(step.name) + ": plugin did not execute");
        }
        if (SubmitAndWait(context) != 0) {
            dlclose(handle);
            return 1;
        }
        output.layout = VK_IMAGE_LAYOUT_GENERAL;
        const std::vector<float> readback = ReadColor(context, &output, VK_IMAGE_LAYOUT_GENERAL);
        if (readback.empty()) {
            dlclose(handle);
            return FailMessage("direct readback");
        }
        const Stats stats = ImageStats(readback, 32, 32);
        std::printf("direct %s: mean=%.4f stddev=%.4f\n", step.name, stats.mean, stats.stddev);
        if (std::fabs(stats.mean - step.value) > 0.12 || stats.stddev > 0.08) {
            dlclose(handle);
            return FailMessage(std::string(step.name) + ": unexpected direct output");
        }
        if (step.camera_cut && step.value > 0.5f && stats.mean < 0.7) {
            dlclose(handle);
            return FailMessage("camera cut kept the old history");
        }
    }

    // Missing normals_roughness: the plugin must decline before recording anything.
    upload_inputs(0.9f);
    bine_frame_contract_t fallback = make_contract(VK_IMAGE_LAYOUT_GENERAL, false, false);
    BeginCommand(context);
    const bine_frame_eval_status_t fallback_status =
        plugin->evaluate(user, context.cmd, &fallback);
    if (fallback_status != BINE_FRAME_EVAL_FALLBACK_NATIVE) {
        SubmitAndWait(context);
        dlclose(handle);
        return FailMessage("missing normals did not return FALLBACK_NATIVE");
    }
    if (SubmitAndWait(context) != 0) {
        dlclose(handle);
        return 1;
    }
    const std::vector<float> unchanged = ReadColor(context, &output, VK_IMAGE_LAYOUT_GENERAL);
    const Stats unchanged_stats = ImageStats(unchanged, 32, 32);
    output.layout = VK_IMAGE_LAYOUT_GENERAL;
    std::printf("direct fallback: recorded nothing, output mean=%.4f\n", unchanged_stats.mean);
    if (std::fabs(unchanged_stats.mean - 0.9) > 0.12) {
        dlclose(handle);
        return FailMessage("fallback changed the output");
    }

    if (plugin->shutdown != nullptr) {
        plugin->shutdown(user);
    }
    DestroyImage(context, &color);
    DestroyImage(context, &depth);
    DestroyImage(context, &normals);
    DestroyImage(context, &motion);
    DestroyImage(context, &output);
    dlclose(handle);
    return 0;
}

// --- E2E through the layer -------------------------------------------------

int RunLayer(Context& context, const char* scene_path, const char* denoiser_path, bool fallback) {
    const std::vector<uint32_t> scene_code = ReadSpirv(scene_path);
    const std::vector<uint32_t> denoiser_code = ReadSpirv(denoiser_path);
    if (scene_code.empty() || denoiser_code.empty()) {
        return FailMessage("cannot read the scene/denoiser SPIR-V");
    }
    const VkImageUsageFlags storage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    Image color = CreateImage(context, VK_FORMAT_R16G16B16A16_SFLOAT, kWidth, kHeight, storage,
                              VK_IMAGE_ASPECT_COLOR_BIT);
    Image normals = CreateImage(context, VK_FORMAT_R16G16B16A16_SFLOAT, kWidth, kHeight, storage,
                                VK_IMAGE_ASPECT_COLOR_BIT);
    Image motion = CreateImage(context, VK_FORMAT_R16G16_SFLOAT, kWidth, kHeight, storage,
                               VK_IMAGE_ASPECT_COLOR_BIT);
    const VkFormat depth_format =
        fallback ? VK_FORMAT_D24_UNORM_S8_UINT : VK_FORMAT_D32_SFLOAT;
    const VkImageAspectFlags depth_aspect =
        fallback ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
                 : VK_IMAGE_ASPECT_DEPTH_BIT;
    Image depth = CreateImage(context, depth_format, kWidth, kHeight,
                              VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                              depth_aspect);
    Image history = CreateImage(
        context, VK_FORMAT_R16G16B16A16_SFLOAT, kWidth, kHeight,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    Image hit = CreateImage(context, VK_FORMAT_R32_SFLOAT, kWidth, kHeight,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            VK_IMAGE_ASPECT_COLOR_BIT);
    Image output = CreateImage(context, VK_FORMAT_R16G16B16A16_SFLOAT, kWidth, kHeight,
                               VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                               VK_IMAGE_ASPECT_COLOR_BIT);
    if (color.image == VK_NULL_HANDLE || normals.image == VK_NULL_HANDLE ||
        motion.image == VK_NULL_HANDLE || depth.image == VK_NULL_HANDLE ||
        history.image == VK_NULL_HANDLE || hit.image == VK_NULL_HANDLE ||
        output.image == VK_NULL_HANDLE) {
        return FailMessage("E2E images");
    }

    if (fallback) {
        ClearDepth(context, &depth);
    } else {
        std::vector<float> depth_values(static_cast<size_t>(kWidth) * kHeight, 2.0f);
        for (uint32_t y = 0; y < kHeight; ++y) {
            for (uint32_t x = kWidth / 2; x < kWidth; ++x) {
                depth_values[static_cast<size_t>(y) * kWidth + x] = 8.0f;
            }
        }
        UploadImage(context, &depth, depth_values.data(), depth_values.size() * 4);
    }
    std::vector<uint16_t> zeros(static_cast<size_t>(kWidth) * kHeight * 4, 0);
    UploadImage(context, &history, zeros.data(), zeros.size() * 2);
    std::vector<float> hit_zeros(static_cast<size_t>(kWidth) * kHeight, 0.0f);
    UploadImage(context, &hit, hit_zeros.data(), hit_zeros.size() * 4);
    history.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    hit.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    const VkSamplerCreateInfo sampler_info{
        VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0, VK_FILTER_NEAREST, VK_FILTER_NEAREST,
        VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 0.0f,
        VK_FALSE, 1.0f, VK_FALSE, VK_COMPARE_OP_NEVER, 0.0f, 0.0f,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, VK_FALSE};
    VkSampler sampler = VK_NULL_HANDLE;
    if (vkCreateSampler(context.device, &sampler_info, nullptr, &sampler) != VK_SUCCESS) {
        return FailMessage("sampler");
    }
    std::vector<VkDescriptorSetLayoutBinding> scene_bindings = {
        Binding(0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        Binding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        Binding(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)};
    std::vector<VkDescriptorSetLayoutBinding> denoiser_bindings = {
        Binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
        Binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
        Binding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
        Binding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
        Binding(4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
        Binding(5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
        Binding(6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)};
    Pipeline scene = CreateComputePipeline(context, scene_code, scene_bindings, 16);
    Pipeline denoiser = CreateComputePipeline(context, denoiser_code, denoiser_bindings, 16);
    if (scene.pipeline == VK_NULL_HANDLE || denoiser.pipeline == VK_NULL_HANDLE) {
        return FailMessage("pipelines");
    }
    VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16},
                                     {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16}};
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 8;
    pool_info.poolSizeCount = 2;
    pool_info.pPoolSizes = sizes;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &pool) != VK_SUCCESS) {
        return FailMessage("descriptor pool");
    }
    VkDescriptorSet scene_set = CreateSet(context, pool, scene.set_layout);
    VkDescriptorSet denoiser_set = CreateSet(context, pool, denoiser.set_layout);
    if (scene_set == VK_NULL_HANDLE || denoiser_set == VK_NULL_HANDLE) {
        return FailMessage("descriptor sets");
    }
    WriteImage(context, scene_set, 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, color.view,
               VK_IMAGE_LAYOUT_GENERAL, sampler);
    WriteImage(context, scene_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, normals.view,
               VK_IMAGE_LAYOUT_GENERAL, sampler);
    WriteImage(context, scene_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, motion.view,
               VK_IMAGE_LAYOUT_GENERAL, sampler);
    WriteImage(context, denoiser_set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, depth.view,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, sampler);
    WriteImage(context, denoiser_set, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, normals.view,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, sampler);
    WriteImage(context, denoiser_set, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, color.view,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, sampler);
    WriteImage(context, denoiser_set, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, motion.view,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, sampler);
    WriteImage(context, denoiser_set, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, history.view,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, sampler);
    WriteImage(context, denoiser_set, 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, hit.view,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, sampler);
    WriteImage(context, denoiser_set, 6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, output.view,
               VK_IMAGE_LAYOUT_GENERAL, sampler);

    for (uint32_t frame = 0; frame < 4; ++frame) {
        if (BeginCommand(context) != 0) {
            return 1;
        }
        for (Image* image : {&color, &normals, &motion}) {
            const VkImageLayout old = image->layout == VK_IMAGE_LAYOUT_UNDEFINED
                                          ? VK_IMAGE_LAYOUT_UNDEFINED
                                          : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            ImageBarrier(context.cmd, *image, old, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                         VK_ACCESS_SHADER_WRITE_BIT);
            image->layout = VK_IMAGE_LAYOUT_GENERAL;
        }
        vkCmdBindPipeline(context.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, scene.pipeline);
        vkCmdBindDescriptorSets(context.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, scene.layout, 0, 1,
                                &scene_set, 0, nullptr);
        PushScene scene_push{};
        scene_push.p0[0] = static_cast<float>(kWidth);
        scene_push.p0[1] = static_cast<float>(kHeight);
        scene_push.p0[2] = static_cast<float>(frame + 1);
        vkCmdPushConstants(context.cmd, scene.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(scene_push), &scene_push);
        vkCmdDispatch(context.cmd, (kWidth + 7) / 8, (kHeight + 7) / 8, 1);
        for (Image* image : {&color, &normals, &motion}) {
            ImageBarrier(context.cmd, *image, VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
            image->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        vkCmdBindPipeline(context.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, denoiser.pipeline);
        vkCmdBindDescriptorSets(context.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, denoiser.layout, 0,
                                1, &denoiser_set, 0, nullptr);
        PushDenoiser denoiser_push{};
        denoiser_push.p0[0] = 1.0f;
        denoiser_push.p0[1] = 0.02f;
        denoiser_push.p0[2] = 32.0f;
        denoiser_push.p0[3] = 0.1f;
        vkCmdPushConstants(context.cmd, denoiser.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(denoiser_push), &denoiser_push);
        vkCmdDispatch(context.cmd, (kWidth + 7) / 8, (kHeight + 7) / 8, 1);
        if (SubmitAndWait(context) != 0) {
            return 1;
        }
        output.layout = VK_IMAGE_LAYOUT_GENERAL;
    }

    const std::vector<float> input = ReadColor(context, &color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    const std::vector<float> denoised = ReadColor(context, &output, VK_IMAGE_LAYOUT_UNDEFINED);
    if (input.empty() || denoised.empty()) {
        return FailMessage("readback");
    }
    const Stats out_left = RegionStats(denoised, kWidth, 8, kWidth / 2 - 8, 8, kHeight - 8);
    const Stats out_right = RegionStats(denoised, kWidth, kWidth / 2 + 8, kWidth - 8, 8,
                                        kHeight - 8);
    const Stats out_all = ImageStats(denoised, kWidth, kHeight);
    std::printf("e2e output: left_mean=%.4f right_mean=%.4f stddev=%.4f\n", out_left.mean,
                out_right.mean, out_all.stddev);
    if (fallback) {
        if (std::fabs(out_all.mean - 7.0) > 0.05 || out_all.stddev > 0.05) {
            return FailMessage("FALLBACK_NATIVE did not run the game denoiser (expected 7.0)");
        }
        std::printf("fallback: native denoiser marker=%.4f stddev=%.4f\n", out_all.mean,
                    out_all.stddev);
    } else {
        const Stats in_left = RegionStats(input, kWidth, 8, kWidth / 2 - 8, 8, kHeight - 8);
        const Stats in_right = RegionStats(input, kWidth, kWidth / 2 + 8, kWidth - 8, 8,
                                           kHeight - 8);
        const double contrast_in = std::fabs(in_left.mean - in_right.mean);
        const double contrast_out = std::fabs(out_left.mean - out_right.mean);
        std::printf("e2e noise: left_in=%.4f left_out=%.4f right_in=%.4f right_out=%.4f\n",
                    in_left.stddev, out_left.stddev, in_right.stddev, out_right.stddev);
        std::printf("e2e contrast: in=%.4f out=%.4f ratio=%.3f\n", contrast_in, contrast_out,
                    contrast_in > 1e-5 ? contrast_out / contrast_in : 0.0);
        if (in_left.stddev <= 0.0 || out_left.stddev > in_left.stddev * 0.25 ||
            out_right.stddev > in_right.stddev * 0.25) {
            return FailMessage("noise reduction is below 4x");
        }
        if (contrast_out < contrast_in * 0.8) {
            return FailMessage("edge contrast is below 80%");
        }
    }

    vkDeviceWaitIdle(context.device);
    vkDestroyDescriptorPool(context.device, pool, nullptr);
    DestroyPipeline(context, &scene);
    DestroyPipeline(context, &denoiser);
    vkDestroySampler(context.device, sampler, nullptr);
    DestroyImage(context, &color);
    DestroyImage(context, &normals);
    DestroyImage(context, &motion);
    DestroyImage(context, &depth);
    DestroyImage(context, &history);
    DestroyImage(context, &hit);
    DestroyImage(context, &output);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr,
                     "usage: %s e2e|fallback|direct <scene.spv> <denoiser.spv> <plugin.so>\n",
                     argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    if (mode != "e2e" && mode != "fallback" && mode != "direct") {
        std::fprintf(stderr, "test_rt_denoiser: unknown mode %s\n", mode.c_str());
        return 2;
    }
    const char* layer_setting = std::getenv("BINE_TEST_LAYER");
    const std::string layer = layer_setting != nullptr ? std::string{layer_setting}
                                                       : std::string{"VK_LAYER_BINE_shader_mods"};
    const bool enable_layer = mode != "direct" && layer != "none" && layer != "implicit";
    Context context;
    if (CreateContext(&context, enable_layer) != 0) {
        return 1;
    }
    int result = 0;
    if (mode == "direct") {
        result = RunDirect(context, argv[4]);
    } else {
        result = RunLayer(context, argv[2], argv[3], mode == "fallback");
    }
    DestroyContext(&context);
    if (result == 0) {
        std::printf("test_rt_denoiser: %s OK\n", mode.c_str());
    }
    return result;
}
