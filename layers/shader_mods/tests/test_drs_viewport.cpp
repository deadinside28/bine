// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// test_drs_viewport: end-to-end test for Wave 5.3 universal DRS modes (`scale_mode=drs_viewport`
// and `scale_mode=swapchain_upscale`) through the real Vulkan loader.
//
// The client has NO built-in render scale: every image, framebuffer, renderArea, VkViewport,
// VkScissor and compute dispatch is authored at native 640x360 display resolution:
//   Pass 1   3D scene pass (640x360 R16G16B16A16_SFLOAT + D32_SFLOAT depth + camera UBO)
//   Pass 2a  Graphics post-FX pass (640x360 R16G16B16A16_SFLOAT, OpImageSampleImplicitLod +
//            OpImageQuerySizeLod on scene_color, plus a 3D LUT and 2D shadow Dref map)
//   Pass 2b  Compute post-FX pass (dispatched at 640/8 x 360/8, OpImageSampleExplicitLod +
//            OpImageQuerySizeLod on postfx_color -> imageStore into 640x360 compute_color)
//   Pass 3   ui_2d pass (640x360 B8G8R8A8_UNORM, samples compute_color and draws crisp 1-pixel UI
//            lines at x=48 and y=48 plus a HUD rectangle)
//   Pass 4   Ground-truth reference pass (640x360 R16G16B16A16_SFLOAT at 1:1 native resolution)

#include "../drs_spirv.h"
#include "../drs_scene_target.h"

#include <vulkan/vulkan.h>

#include <limits>
#include <thread>
#include <vector>
#include <string>
#include <fstream>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <algorithm>
#include <array>

namespace {

constexpr uint32_t kRenderWidth = 320;
constexpr uint32_t kRenderHeight = 180;
constexpr uint32_t kDisplayWidth = 640;
constexpr uint32_t kDisplayHeight = 360;
constexpr float kHudX = 40.0f / kDisplayWidth;
constexpr float kHudY = 40.0f / kDisplayHeight;
constexpr float kHudW = 40.0f / kDisplayWidth;
constexpr float kHudH = 32.0f / kDisplayHeight;

constexpr float kPanViewDx = 0.02f;
constexpr float kProjX = 1.7320508f / (320.0f / 180.0f);

float PanShiftPx(float depth) {
    const float z_view = 0.1001f / (depth - 1.001f);
    return kProjX * kPanViewDx / -z_view * (static_cast<float>(kRenderWidth) * 0.5f);
}

int Fail(const char* what, VkResult result) {
    std::fprintf(stderr, "test_drs_viewport: %s -> %d\n", what, static_cast<int>(result));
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

VkShaderModule CreateModule(VkDevice device, const std::vector<uint32_t>& code) {
    if (code.empty()) {
        return VK_NULL_HANDLE;
    }
    const VkShaderModuleCreateInfo info{
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size() * 4, code.data()};
    VkShaderModule module = VK_NULL_HANDLE;
    return vkCreateShaderModule(device, &info, nullptr, &module) == VK_SUCCESS ? module
                                                                               : VK_NULL_HANDLE;
}

VkPipelineShaderStageCreateInfo Stage(VkShaderStageFlagBits stage, VkShaderModule module) {
    VkPipelineShaderStageCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage = stage;
    info.module = module;
    info.pName = "main";
    return info;
}

uint32_t MemoryType(VkPhysicalDevice physical, uint32_t bits, VkMemoryPropertyFlags properties) {
    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(physical, &memory);
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0 &&
            (memory.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    return UINT32_MAX;
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth_dim = 1;
};

Image CreateImage2D(VkDevice device, VkPhysicalDevice physical, VkFormat format, uint32_t width,
                    uint32_t height, VkImageUsageFlags usage, bool is_depth) {
    Image result;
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
    if (vkCreateImage(device, &info, nullptr, &result.image) != VK_SUCCESS) {
        return Image{};
    }
    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(device, result.image, &requirements);
    uint32_t type =
        MemoryType(physical, requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type == UINT32_MAX) {
        type = MemoryType(physical, requirements.memoryTypeBits, 0);
    }
    VkMemoryAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = type;
    if (vkAllocateMemory(device, &allocate, nullptr, &result.memory) != VK_SUCCESS ||
        vkBindImageMemory(device, result.image, result.memory, 0) != VK_SUCCESS) {
        return Image{};
    }
    VkImageViewCreateInfo view{};
    view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view.image = result.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange = {
        is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(device, &view, nullptr, &result.view) != VK_SUCCESS) {
        return Image{};
    }
    result.format = format;
    result.width = width;
    result.height = height;
    result.depth_dim = 1;
    return result;
}

Image CreateImage3D(VkDevice device, VkPhysicalDevice physical, VkFormat format, uint32_t width,
                    uint32_t height, uint32_t depth_dim, VkImageUsageFlags usage) {
    Image result;
    VkImageCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.imageType = VK_IMAGE_TYPE_3D;
    info.format = format;
    info.extent = {width, height, depth_dim};
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device, &info, nullptr, &result.image) != VK_SUCCESS) {
        return Image{};
    }
    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(device, result.image, &requirements);
    uint32_t type =
        MemoryType(physical, requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type == UINT32_MAX) {
        type = MemoryType(physical, requirements.memoryTypeBits, 0);
    }
    VkMemoryAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = type;
    if (vkAllocateMemory(device, &allocate, nullptr, &result.memory) != VK_SUCCESS ||
        vkBindImageMemory(device, result.image, result.memory, 0) != VK_SUCCESS) {
        return Image{};
    }
    VkImageViewCreateInfo view{};
    view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view.image = result.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_3D;
    view.format = format;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(device, &view, nullptr, &result.view) != VK_SUCCESS) {
        return Image{};
    }
    result.format = format;
    result.width = width;
    result.height = height;
    result.depth_dim = depth_dim;
    return result;
}

void DestroyImage(VkDevice device, Image* image) {
    if (image->view != VK_NULL_HANDLE) {
        vkDestroyImageView(device, image->view, nullptr);
    }
    if (image->image != VK_NULL_HANDLE) {
        vkDestroyImage(device, image->image, nullptr);
    }
    if (image->memory != VK_NULL_HANDLE) {
        vkFreeMemory(device, image->memory, nullptr);
    }
    *image = Image{};
}

VkRenderPass CreateRenderPass(
    VkDevice device, VkFormat color, VkFormat depth,
    VkImageLayout final_color_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
    VkAttachmentDescription attachments[2]{};
    uint32_t count = 0;
    attachments[count].format = color;
    attachments[count].samples = VK_SAMPLE_COUNT_1_BIT;
    attachments[count].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachments[count].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachments[count].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachments[count].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[count].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    attachments[count].finalLayout = final_color_layout;
    ++count;
    if (depth != VK_FORMAT_UNDEFINED) {
        attachments[count].format = depth;
        attachments[count].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[count].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachments[count].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachments[count].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[count].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[count].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        attachments[count].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        ++count;
    }
    VkAttachmentReference color_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference depth_ref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color_ref;
    if (depth != VK_FORMAT_UNDEFINED) {
        subpass.pDepthStencilAttachment = &depth_ref;
    }
    VkSubpassDependency dependency{};
    dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
    dependency.dstSubpass = 0;
    dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                              VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                              VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dependency.srcAccessMask = 0;
    dependency.dstAccessMask =
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
        (depth != VK_FORMAT_UNDEFINED
             ? static_cast<VkAccessFlags>(VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
             : 0u);
    VkRenderPassCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    info.attachmentCount = count;
    info.pAttachments = attachments;
    info.subpassCount = 1;
    info.pSubpasses = &subpass;
    info.dependencyCount = 1;
    info.pDependencies = &dependency;
    VkRenderPass pass = VK_NULL_HANDLE;
    return vkCreateRenderPass(device, &info, nullptr, &pass) == VK_SUCCESS ? pass : VK_NULL_HANDLE;
}

VkFramebuffer CreateFramebuffer(VkDevice device, VkRenderPass pass, const Image& color,
                                const Image* depth) {
    const VkImageView views[2] = {color.view, depth != nullptr ? depth->view : VK_NULL_HANDLE};
    VkFramebufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    info.renderPass = pass;
    info.attachmentCount = depth != nullptr ? 2u : 1u;
    info.pAttachments = views;
    info.width = color.width;
    info.height = color.height;
    info.layers = 1;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    return vkCreateFramebuffer(device, &info, nullptr, &framebuffer) == VK_SUCCESS ? framebuffer
                                                                                   : VK_NULL_HANDLE;
}

VkPipeline CreateGraphics(VkDevice device, VkPipelineLayout layout, VkRenderPass pass,
                          VkShaderModule vertex, VkShaderModule fragment, bool depth_test,
                          bool dynamic_vp_sc, bool blend_enable = false) {
    const VkPipelineShaderStageCreateInfo stages[2] = {
        Stage(VK_SHADER_STAGE_VERTEX_BIT, vertex), Stage(VK_SHADER_STAGE_FRAGMENT_BIT, fragment)};
    const VkViewport viewport{0.0f, 0.0f, static_cast<float>(kDisplayWidth),
                              static_cast<float>(kDisplayHeight), 0.0f, 1.0f};
    const VkRect2D scissor{{0, 0}, {kDisplayWidth, kDisplayHeight}};
    const VkPipelineVertexInputStateCreateInfo vertex_input{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
    };
    const VkPipelineInputAssemblyStateCreateInfo assembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    const VkPipelineViewportStateCreateInfo viewport_state{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .pViewports = &viewport,
        .scissorCount = 1,
        .pScissors = &scissor,
    };
    const VkPipelineRasterizationStateCreateInfo raster{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    const VkPipelineMultisampleStateCreateInfo multisample{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    const VkBool32 depth_flag = depth_test ? VK_TRUE : VK_FALSE;
    const VkPipelineDepthStencilStateCreateInfo depth{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = depth_flag,
        .depthWriteEnable = depth_flag,
        .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
    };
    const VkPipelineColorBlendAttachmentState blend{
        .blendEnable = blend_enable ? VK_TRUE : VK_FALSE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
        .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .colorBlendOp = VK_BLEND_OP_ADD,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
        .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
        .alphaBlendOp = VK_BLEND_OP_ADD,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    const VkPipelineColorBlendStateCreateInfo blend_state{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &blend,
    };
    const VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    const VkPipelineDynamicStateCreateInfo dyn_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2,
        .pDynamicStates = dyn_states,
    };

    const VkGraphicsPipelineCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vertex_input,
        .pInputAssemblyState = &assembly,
        .pViewportState = &viewport_state,
        .pRasterizationState = &raster,
        .pMultisampleState = &multisample,
        .pDepthStencilState = &depth,
        .pColorBlendState = &blend_state,
        .pDynamicState = dynamic_vp_sc ? &dyn_info : nullptr,
        .layout = layout,
        .renderPass = pass,
    };
    VkPipeline pipeline = VK_NULL_HANDLE;
    return vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline) ==
                   VK_SUCCESS
               ? pipeline
               : VK_NULL_HANDLE;
}

VkPipeline CreateCompute(VkDevice device, VkPipelineLayout layout, VkShaderModule module) {
    const VkComputePipelineCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = Stage(VK_SHADER_STAGE_COMPUTE_BIT, module),
        .layout = layout,
        .basePipelineIndex = -1,
    };
    VkPipeline pipeline = VK_NULL_HANDLE;
    return vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline) ==
                   VK_SUCCESS
               ? pipeline
               : VK_NULL_HANDLE;
}

void Barrier(VkCommandBuffer cmd, const std::vector<VkImageMemoryBarrier>& barriers) {
    if (!barriers.empty()) {
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr,
                             static_cast<uint32_t>(barriers.size()), barriers.data());
    }
}

void Barrier2(VkCommandBuffer cmd, const std::vector<VkImageMemoryBarrier>& barriers,
              bool sync2_supported) {
    if (!sync2_supported) {
        Barrier(cmd, barriers);
        return;
    }
    if (barriers.empty()) {
        return;
    }
    std::vector<VkImageMemoryBarrier2> barriers2;
    barriers2.reserve(barriers.size());
    for (const VkImageMemoryBarrier& src : barriers) {
        barriers2.push_back(VkImageMemoryBarrier2{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            .srcAccessMask = src.srcAccessMask,
            .dstStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            .dstAccessMask = src.dstAccessMask,
            .oldLayout = src.oldLayout,
            .newLayout = src.newLayout,
            .srcQueueFamilyIndex = src.srcQueueFamilyIndex,
            .dstQueueFamilyIndex = src.dstQueueFamilyIndex,
            .image = src.image,
            .subresourceRange = src.subresourceRange,
        });
    }
    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.imageMemoryBarrierCount = static_cast<uint32_t>(barriers2.size());
    dependency.pImageMemoryBarriers = barriers2.data();
    vkCmdPipelineBarrier2(cmd, &dependency);
}

VkImageMemoryBarrier ImageBarrier(VkImage image, VkFormat format, VkImageLayout old_layout,
                                  VkImageLayout new_layout) {
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    if (format == VK_FORMAT_D32_SFLOAT) {
        aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    } else if (format == VK_FORMAT_D32_SFLOAT_S8_UINT || format == VK_FORMAT_D24_UNORM_S8_UINT) {
        aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.image = image;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.subresourceRange.aspectMask = aspect;
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.layerCount = 1;
    return barrier;
}

float HalfToFloat(uint16_t raw) {
    const bool neg = (raw & 0x8000u) != 0;
    const int exp = static_cast<int>((raw >> 10) & 0x1fu);
    const int frac = static_cast<int>(raw & 0x3ffu);
    float mag = 0.0f;
    if (exp == 0) {
        mag = std::ldexp(static_cast<float>(frac), -24);
    } else if (exp == 31) {
        return frac ? std::numeric_limits<float>::quiet_NaN()
                    : (neg ? -std::numeric_limits<float>::infinity()
                           : std::numeric_limits<float>::infinity());
    } else {
        mag = std::ldexp(static_cast<float>(frac + 1024), exp - 25);
    }
    return neg ? -mag : mag;
}

struct ImageData {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<float> rgba;
    std::vector<unsigned char> bytes;
};

double Psnr(const ImageData& actual, const ImageData& reference) {
    if (actual.rgba.size() != reference.rgba.size() || actual.rgba.empty()) {
        return 0.0;
    }
    double mse = 0.0;
    size_t count = 0;
    for (size_t i = 0; i < actual.rgba.size(); i += 4) {
        for (int c = 0; c < 3; ++c) {
            const double delta = static_cast<double>(actual.rgba[i + c]) - reference.rgba[i + c];
            mse += delta * delta;
            ++count;
        }
    }
    mse /= static_cast<double>(count);
    return mse <= 1e-12 ? 99.0 : 10.0 * std::log10(1.0 / mse);
}

ImageData CropSubregion(const ImageData& full, uint32_t crop_w, uint32_t crop_h) {
    ImageData out;
    out.width = crop_w;
    out.height = crop_h;
    out.rgba.resize(static_cast<size_t>(crop_w) * crop_h * 4);
    for (uint32_t y = 0; y < crop_h; ++y) {
        for (uint32_t x = 0; x < crop_w; ++x) {
            for (int c = 0; c < 4; ++c) {
                out.rgba[(static_cast<size_t>(y) * crop_w + x) * 4 + c] =
                    full.rgba[(static_cast<size_t>(y) * full.width + x) * 4 + c];
            }
        }
    }
    return out;
}

ImageData Bilinear(const ImageData& low, uint32_t width, uint32_t height) {
    ImageData result;
    result.width = width;
    result.height = height;
    result.rgba.resize(static_cast<size_t>(width) * height * 4);
    const float scale_x = static_cast<float>(low.width) / static_cast<float>(width);
    const float scale_y = static_cast<float>(low.height) / static_cast<float>(height);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const float sx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            const float sy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
            const int x0 = static_cast<int>(std::floor(sx));
            const int y0 = static_cast<int>(std::floor(sy));
            const float fx = sx - static_cast<float>(x0);
            const float fy = sy - static_cast<float>(y0);
            for (int c = 0; c < 4; ++c) {
                const auto sample = [&](int px, int py) {
                    px = std::clamp(px, 0, static_cast<int>(low.width) - 1);
                    py = std::clamp(py, 0, static_cast<int>(low.height) - 1);
                    return low.rgba[(static_cast<size_t>(py) * low.width + px) * 4 + c];
                };
                const float top = sample(x0, y0) * (1.0f - fx) + sample(x0 + 1, y0) * fx;
                const float bottom =
                    sample(x0, y0 + 1) * (1.0f - fx) + sample(x0 + 1, y0 + 1) * fx;
                result.rgba[(static_cast<size_t>(y) * width + x) * 4 + c] =
                    top * (1.0f - fy) + bottom * fy;
            }
        }
    }
    return result;
}

int RunSwapchainSmokeTest(const char* vert_path, const char* frag_path) {
    const VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr,
                                     "bine-swapchain-upscale", 1, nullptr, 0, VK_API_VERSION_1_3};
    const char* inst_exts[] = {VK_KHR_SURFACE_EXTENSION_NAME, "VK_EXT_headless_surface"};
    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app_info;
    instance_info.enabledExtensionCount = 2;
    instance_info.ppEnabledExtensionNames = inst_exts;

    std::vector<const char*> enabled_layers;
    if (const char* val = std::getenv("BINE_ENABLE_VALIDATION");
        val != nullptr && std::strcmp(val, "1") == 0) {
        enabled_layers.push_back("VK_LAYER_KHRONOS_validation");
    }
    if (!enabled_layers.empty()) {
        instance_info.enabledLayerCount = static_cast<uint32_t>(enabled_layers.size());
        instance_info.ppEnabledLayerNames = enabled_layers.data();
    }

    VkInstance instance = VK_NULL_HANDLE;
    VkResult res = vkCreateInstance(&instance_info, nullptr, &instance);
    if (res != VK_SUCCESS) {
        return Fail("swapchain vkCreateInstance", res);
    }

    auto create_headless = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(
        vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT"));
    if (create_headless == nullptr) {
        return Fail("vkCreateHeadlessSurfaceEXT missing", VK_ERROR_EXTENSION_NOT_PRESENT);
    }
    VkHeadlessSurfaceCreateInfoEXT surface_info{};
    surface_info.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    res = create_headless(instance, &surface_info, nullptr, &surface);
    if (res != VK_SUCCESS) {
        return Fail("vkCreateHeadlessSurfaceEXT", res);
    }

    uint32_t physical_count = 0;
    vkEnumeratePhysicalDevices(instance, &physical_count, nullptr);
    std::vector<VkPhysicalDevice> physicals(physical_count);
    vkEnumeratePhysicalDevices(instance, &physical_count, physicals.data());
    VkPhysicalDevice physical = physicals[0];
    for (VkPhysicalDevice candidate : physicals) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(candidate, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            physical = candidate;
            break;
        }
    }

    uint32_t dev_ext_count = 0;
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &dev_ext_count, nullptr);
    std::vector<VkExtensionProperties> dev_ext_props(dev_ext_count);
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &dev_ext_count, dev_ext_props.data());
    bool has_mutable_swapchain = false;
    for (const VkExtensionProperties& ep : dev_ext_props) {
        if (std::strcmp(ep.extensionName, "VK_KHR_swapchain_mutable_format") == 0) {
            has_mutable_swapchain = true;
            break;
        }
    }

    const float q_prio = 1.0f;
    const VkDeviceQueueCreateInfo q_ci{
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &q_prio,
    };
    std::vector<const char*> dev_exts = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    if (has_mutable_swapchain) {
        dev_exts.push_back("VK_KHR_swapchain_mutable_format");
    }
    VkPhysicalDeviceSynchronization2Features sync2_query{};
    sync2_query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
    VkPhysicalDeviceFeatures2 features2{};
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features2.pNext = &sync2_query;
    vkGetPhysicalDeviceFeatures2(physical, &features2);
    VkPhysicalDeviceSynchronization2Features sync2_enable{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
        .pNext = nullptr,
        .synchronization2 = sync2_query.synchronization2,
    };
    const VkDeviceCreateInfo device_info{
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = sync2_enable.synchronization2 ? &sync2_enable : nullptr,
        .flags = 0,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &q_ci,
        .enabledLayerCount = 0,
        .ppEnabledLayerNames = nullptr,
        .enabledExtensionCount = static_cast<uint32_t>(dev_exts.size()),
        .ppEnabledExtensionNames = dev_exts.data(),
        .pEnabledFeatures = nullptr,
    };

    VkDevice device = VK_NULL_HANDLE;
    res = vkCreateDevice(physical, &device_info, nullptr, &device);
    if (res != VK_SUCCESS) {
        return Fail("swapchain vkCreateDevice", res);
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, 0, 0, &queue);
    const bool has_sync2 = sync2_enable.synchronization2 == VK_TRUE;

    VkBool32 supported = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(physical, 0, surface, &supported);
    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps);

    const VkFormat format_list_formats[2] = {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB};
    const VkImageFormatListCreateInfo format_list{
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
        .pNext = nullptr,
        .viewFormatCount = 2,
        .pViewFormats = format_list_formats,
    };

    VkSwapchainCreateInfoKHR sc_info{
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .pNext = has_mutable_swapchain ? &format_list : nullptr,
        .flags = has_mutable_swapchain ? VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR : 0u,
        .surface = surface,
        .minImageCount = caps.minImageCount > 0 ? caps.minImageCount : 4,
        .imageFormat = VK_FORMAT_B8G8R8A8_UNORM,
        .imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
        .imageExtent = {kDisplayWidth, kDisplayHeight},
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = VK_PRESENT_MODE_FIFO_KHR,
        .clipped = VK_TRUE,
        .oldSwapchain = VK_NULL_HANDLE,
    };

    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    res = vkCreateSwapchainKHR(device, &sc_info, nullptr, &swapchain);
    if (res != VK_SUCCESS) {
        return Fail("vkCreateSwapchainKHR", res);
    }

    uint32_t sc_count = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, nullptr);
    std::vector<VkImage> sc_images(sc_count);
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, sc_images.data());
    if (sc_count == 0) {
        return Fail("vkGetSwapchainImagesKHR count==0", VK_ERROR_INITIALIZATION_FAILED);
    }
    std::vector<bool> presented(sc_count, false);

    // Standard Vulkan swapchain render pass with finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
    // SwapchainUpscale intercepts vkCreateRenderPass, rewrites finalLayout to
    // COLOR_ATTACHMENT_OPTIMAL, and tracks the virtual image layout at vkCmdEndRenderPass.
    VkRenderPass pass = CreateRenderPass(device, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_UNDEFINED,
                                         VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    std::vector<VkImageView> views(sc_count, VK_NULL_HANDLE);
    std::vector<VkFramebuffer> fbs(sc_count, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < sc_count; ++i) {
        const VkImageViewCreateInfo view_info{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .image = sc_images[i],
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_B8G8R8A8_UNORM,
            .components = {},
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        vkCreateImageView(device, &view_info, nullptr, &views[i]);

        // Pass display width/height (640x360) as an unmodified game would; SwapchainUpscale clamps
        // the framebuffer and renderArea to the virtual 320x180 swapchain image extent.
        const VkFramebufferCreateInfo fb_info{
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .renderPass = pass,
            .attachmentCount = 1,
            .pAttachments = &views[i],
            .width = kDisplayWidth,
            .height = kDisplayHeight,
            .layers = 1,
        };
        res = vkCreateFramebuffer(device, &fb_info, nullptr, &fbs[i]);
        if (res != VK_SUCCESS) {
            return Fail("swapchain vkCreateFramebuffer", res);
        }
    }

    VkShaderModule vert = CreateModule(device, ReadSpirv(vert_path));
    VkShaderModule frag = CreateModule(device, ReadSpirv(frag_path));
    VkDescriptorSetLayoutBinding bind0{
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dsl_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &bind0,
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &dsl_info, nullptr, &dsl);
    VkPushConstantRange push_range{
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = 16,
    };
    VkPipelineLayoutCreateInfo pl_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &push_range,
    };
    VkPipelineLayout pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &pl_info, nullptr, &pl);
    VkPipeline pipe = CreateGraphics(device, pl, pass, vert, frag, false, true, false);

    Image dummy_tex = CreateImage2D(device, physical, VK_FORMAT_R8G8B8A8_UNORM, kRenderWidth,
                                    kRenderHeight,
                                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                    false);
    VkSamplerCreateInfo samp_info{};
    samp_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samp_info.magFilter = VK_FILTER_LINEAR;
    samp_info.minFilter = VK_FILTER_LINEAR;
    samp_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samp_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samp_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samp_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samp_info.maxAnisotropy = 1.0f;
    samp_info.compareOp = VK_COMPARE_OP_NEVER;
    samp_info.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    VkSampler sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &samp_info, nullptr, &sampler);
    VkDescriptorPoolSize pool_size{
        .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = 2,
    };
    VkDescriptorPoolCreateInfo dp_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 2,
        .poolSizeCount = 1,
        .pPoolSizes = &pool_size,
    };
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &dp_info, nullptr, &dp);
    VkDescriptorSetAllocateInfo ds_alloc{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dp,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    VkDescriptorSet ds = VK_NULL_HANDLE;
    vkAllocateDescriptorSets(device, &ds_alloc, &ds);
    VkDescriptorImageInfo di{
        .sampler = sampler,
        .imageView = dummy_tex.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkWriteDescriptorSet dw{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = ds,
        .dstBinding = 0,
        .dstArrayElement = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &di,
    };
    vkUpdateDescriptorSets(device, 1, &dw, 0, nullptr);

    VkCommandPoolCreateInfo cp_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0,
    };
    VkCommandPool cp = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &cp_info, nullptr, &cp);
    VkCommandBufferAllocateInfo cb_alloc{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cp,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &cb_alloc, &cmd);

    VkSemaphoreCreateInfo sem_info{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore acquire_sem = VK_NULL_HANDLE;
    VkSemaphore render_sem = VK_NULL_HANDLE;
    vkCreateSemaphore(device, &sem_info, nullptr, &acquire_sem);
    vkCreateSemaphore(device, &sem_info, nullptr, &render_sem);

    for (uint32_t frame = 0; frame < 2; ++frame) {
        uint32_t img_idx = 0;
        res = vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, acquire_sem, VK_NULL_HANDLE,
                                    &img_idx);
        if (res != VK_SUCCESS && res != VK_SUBOPTIMAL_KHR) {
            return Fail("vkAcquireNextImageKHR", res);
        }
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0,
                                       nullptr};
        vkBeginCommandBuffer(cmd, &begin);
        if (frame == 0) {
            Barrier(cmd, {ImageBarrier(dummy_tex.image, dummy_tex.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
            Barrier(cmd, {ImageBarrier(sc_images[img_idx], VK_FORMAT_B8G8R8A8_UNORM,
                                       VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
        } else {
            // The second image index was never presented: UNDEFINED is its actual layout. For an
            // already presented image, the layer restores the tracked layout after its present-time
            // blit, so COLOR_ATTACHMENT_OPTIMAL is correct. Uses vkCmdPipelineBarrier2 to cover the
            // layer's synchronization2 path.
            Barrier2(cmd, {ImageBarrier(sc_images[img_idx], VK_FORMAT_B8G8R8A8_UNORM,
                                        presented[img_idx]
                                            ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                                            : VK_IMAGE_LAYOUT_UNDEFINED,
                                        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)},
                     has_sync2);
        }
        VkClearValue clear{{{0.1f, 0.2f, 0.4f, 1.0f}}};
        VkRenderPassBeginInfo rp_begin{};
        rp_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rp_begin.renderPass = pass;
        rp_begin.framebuffer = fbs[img_idx];
        rp_begin.renderArea = {{0, 0}, {kDisplayWidth, kDisplayHeight}};
        rp_begin.clearValueCount = 1;
        rp_begin.pClearValues = &clear;
        vkCmdBeginRenderPass(cmd, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
        // Pass display_w x display_h (640x360) to vkCmdSetViewport / vkCmdSetScissor as an
        // unmodified game would; SwapchainUpscale scales them down to 320x180 for the virtual
        // swapchain pass so the full frame (and HUD) is rendered into the 320x180 virtual target.
        const VkViewport vp{0.0f, 0.0f, static_cast<float>(kDisplayWidth),
                            static_cast<float>(kDisplayHeight), 0.0f, 1.0f};
        const VkRect2D sc_rect{{0, 0}, {kDisplayWidth, kDisplayHeight}};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc_rect);
        const float hud[4] = {kHudX, kHudY, kHudW, kHudH};
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(hud), hud);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRenderPass(cmd);
        vkEndCommandBuffer(cmd);

        const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        const VkSubmitInfo submit{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &acquire_sem,
            .pWaitDstStageMask = &wait_stage,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmd,
            .signalSemaphoreCount = frame == 0 ? 1u : 0u,
            .pSignalSemaphores = frame == 0 ? &render_sem : nullptr,
        };
        res = vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
        if (res != VK_SUCCESS) {
            return Fail("swapchain vkQueueSubmit", res);
        }
        if (frame == 1) {
            vkQueueWaitIdle(queue);
        }

        const VkPresentInfoKHR present{
            .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
            .waitSemaphoreCount = frame == 0 ? 1u : 0u,
            .pWaitSemaphores = frame == 0 ? &render_sem : nullptr,
            .swapchainCount = 1,
            .pSwapchains = &swapchain,
            .pImageIndices = &img_idx,
        };
        res = vkQueuePresentKHR(queue, &present);
        if (res != VK_SUCCESS && res != VK_SUBOPTIMAL_KHR) {
            return Fail("vkQueuePresentKHR", res);
        }
        presented[img_idx] = true;
        vkQueueWaitIdle(queue);

        if (frame == 0) {
            // Read back the 320x180 virtual swapchain image to verify that the 640x360 viewport
            // was scaled to 320x180 (HUD center at (30, 28) in 320x180 is red).
            VkBuffer rb_buf = VK_NULL_HANDLE;
            VkDeviceMemory rb_mem = VK_NULL_HANDLE;
            const VkBufferCreateInfo binfo{
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = static_cast<VkDeviceSize>(kRenderWidth) * kRenderHeight * 4,
                .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            };
            vkCreateBuffer(device, &binfo, nullptr, &rb_buf);
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(device, rb_buf, &req);
            const VkMemoryAllocateInfo alloc{
                .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                .allocationSize = req.size,
                .memoryTypeIndex = MemoryType(physical, req.memoryTypeBits,
                                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
            };
            vkAllocateMemory(device, &alloc, nullptr, &rb_mem);
            vkBindBufferMemory(device, rb_buf, rb_mem, 0);
            vkBeginCommandBuffer(cmd, &begin);
            Barrier(cmd, {ImageBarrier(sc_images[img_idx], VK_FORMAT_B8G8R8A8_UNORM,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)});
            const VkBufferImageCopy copy{
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .imageExtent = {kRenderWidth, kRenderHeight, 1},
            };
            vkCmdCopyImageToBuffer(cmd, sc_images[img_idx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   rb_buf, 1, &copy);
            Barrier(cmd, {ImageBarrier(sc_images[img_idx], VK_FORMAT_B8G8R8A8_UNORM,
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
            vkEndCommandBuffer(cmd);
            const VkSubmitInfo rb_sub{
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .commandBufferCount = 1,
                .pCommandBuffers = &cmd,
            };
            vkQueueSubmit(queue, 1, &rb_sub, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue);
            void* mapped = nullptr;
            vkMapMemory(device, rb_mem, 0, VK_WHOLE_SIZE, 0, &mapped);
            const auto* bytes = static_cast<const unsigned char*>(mapped);
            const uint32_t scaled_hud_cx =
                static_cast<uint32_t>((kHudX + kHudW * 0.5f) * kRenderWidth);
            const uint32_t scaled_hud_cy =
                static_cast<uint32_t>((kHudY + kHudH * 0.5f) * kRenderHeight);
            const size_t hud_off =
                (static_cast<size_t>(scaled_hud_cy) * kRenderWidth + scaled_hud_cx) * 4;
            const bool hud_scaled_ok = bytes[hud_off + 0] == 0 && bytes[hud_off + 1] == 0 &&
                                       bytes[hud_off + 2] == 255 && bytes[hud_off + 3] == 255;
            vkUnmapMemory(device, rb_mem);
            vkDestroyBuffer(device, rb_buf, nullptr);
            vkFreeMemory(device, rb_mem, nullptr);
            if (!hud_scaled_ok) {
                return Fail("swapchain viewport scaling verification failed",
                            VK_ERROR_VALIDATION_FAILED_EXT);
            }
        }
    }

    vkDeviceWaitIdle(device);
    vkDestroySemaphore(device, acquire_sem, nullptr);
    vkDestroySemaphore(device, render_sem, nullptr);
    vkDestroyCommandPool(device, cp, nullptr);
    vkDestroyDescriptorPool(device, dp, nullptr);
    vkDestroySampler(device, sampler, nullptr);
    DestroyImage(device, &dummy_tex);
    vkDestroyPipeline(device, pipe, nullptr);
    vkDestroyPipelineLayout(device, pl, nullptr);
    vkDestroyDescriptorSetLayout(device, dsl, nullptr);
    vkDestroyShaderModule(device, vert, nullptr);
    vkDestroyShaderModule(device, frag, nullptr);
    for (uint32_t i = 0; i < sc_count; ++i) {
        vkDestroyFramebuffer(device, fbs[i], nullptr);
        vkDestroyImageView(device, views[i], nullptr);
    }
    vkDestroyRenderPass(device, pass, nullptr);
    vkDestroySwapchainKHR(device, swapchain, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);
    std::printf("swapchain_upscale: presented 2 frames (320x180 -> 640x360) OK\n");
    return 0;
}

int RunEdgeCasesTest(const char* vert_path, const char* scene_frag_path,
                     const char* postfx_frag_path, const char* ui_frag_path) {
    // 1. Test DrsSpirv::Rewrite with 16-bit float (OpTypeFloat 16 / f16vec2) sample coordinates
    //    and dump the patched SPIR-V so spirv-val validates it.
    {
        // Minimal valid SPIR-V 1.3 fragment shader with OpCapability Float16, OpTypeFloat 16,
        // OpTypeVector %f16 2, and OpImageSampleImplicitLod taking an f16vec2 coordinate.
        const uint32_t f16_spirv[] = {
            0x07230203u, 0x00010000u, 0x00000000u, 20u,         0x00000000u,
            (2u << 16) | 17u, 1u,                                             // OpCapability Shader
            (2u << 16) | 17u, 9u,                                             // OpCapability Float16
            (3u << 16) | 14u, 0u, 1u,                                         // OpMemoryModel Logical GLSL450
            (6u << 16) | 15u, 4u, 1u, 0x6e69616du, 0x00000000u, 3u,           // OpEntryPoint Fragment %1 "main" %3
            (3u << 16) | 16u, 1u, 7u,                                         // OpExecutionMode %1 OriginUpperLeft
            (4u << 16) | 71u, 3u, 30u, 0u,                                    // OpDecorate %3 Location 0
            (4u << 16) | 71u, 4u, 34u, 0u,                                    // OpDecorate %4 DescriptorSet 0
            (4u << 16) | 71u, 4u, 33u, 0u,                                    // OpDecorate %4 Binding 0
            (2u << 16) | 19u, 5u,                                             // %5 = OpTypeVoid
            (3u << 16) | 33u, 6u, 5u,                                         // %6 = OpTypeFunction %5
            (3u << 16) | 22u, 7u, 32u,                                        // %7 = OpTypeFloat 32
            (4u << 16) | 23u, 8u, 7u, 4u,                                     // %8 = OpTypeVector %7 4
            (3u << 16) | 22u, 9u, 16u,                                        // %9 = OpTypeFloat 16
            (4u << 16) | 23u, 10u, 9u, 2u,                                    // %10 = OpTypeVector %9 2
            (4u << 16) | 32u, 11u, 3u, 8u,                                    // %11 = OpTypePointer Output %8
            (4u << 16) | 59u, 11u, 3u, 3u,                                    // %3 = OpVariable %11 Output
            (9u << 16) | 25u, 12u, 7u, 1u, 0u, 0u, 0u, 1u, 0u,                // %12 = OpTypeImage %7 2D 0 0 0 1 Unknown
            (3u << 16) | 27u, 13u, 12u,                                       // %13 = OpTypeSampledImage %12
            (4u << 16) | 32u, 14u, 0u, 13u,                                   // %14 = OpTypePointer UniformConstant %13
            (4u << 16) | 59u, 14u, 4u, 0u,                                    // %4 = OpVariable %14 UniformConstant
            (4u << 16) | 43u, 9u, 15u, 0x00003800u,                           // %15 = OpConstant %9 0.5
            (5u << 16) | 44u, 10u, 16u, 15u, 15u,                             // %16 = OpConstantComposite %10 %15 %15
            (5u << 16) | 54u, 5u, 1u, 0u, 6u,                                 // %1 = OpFunction %5 None %6
            (2u << 16) | 248u, 17u,                                           // %17 = OpLabel
            (4u << 16) | 61u, 13u, 18u, 4u,                                   // %18 = OpLoad %13 %4
            (5u << 16) | 87u, 8u, 19u, 18u, 16u,                              // %19 = OpImageSampleImplicitLod %8 %18 %16
            (3u << 16) | 62u, 3u, 19u,                                        // OpStore %3 %19
            (1u << 16) | 253u,                                                // OpReturn
            (1u << 16) | 56u,                                                 // OpFunctionEnd
        };
        const BineShaderMods::DrsSpirv::RewriteResult rw =
            BineShaderMods::DrsSpirv::Rewrite(f16_spirv, sizeof(f16_spirv), 0.5f, 0.5f);
        if (!rw.modified || rw.patched_samples != 1 || rw.words.empty()) {
            return Fail("DrsSpirv f16vec2 rewrite failed", VK_ERROR_VALIDATION_FAILED_EXT);
        }
        if (const char* dump_dir = std::getenv("BINE_F16_DUMP_DIR");
            dump_dir != nullptr && dump_dir[0] != '\0') {
            char path[512];
            std::snprintf(path, sizeof(path), "%s/drs_patched_f16_coord.spv", dump_dir);
            if (std::FILE* f = std::fopen(path, "wb")) {
                std::fwrite(rw.words.data(), sizeof(uint32_t), rw.words.size(), f);
                std::fclose(f);
            }
        }

        // 1b. OpImageFetch (texelFetch) with gl_FragCoord: scaled when !frag_coord_is_render_space,
        //     left untouched when frag_coord_is_render_space.
        const uint32_t fetch_fc_spirv[] = {
            0x07230203u, 0x00010000u, 0x00000000u, 26u,         0x00000000u,
            (2u << 16) | 17u, 1u,                                             // OpCapability Shader
            (3u << 16) | 14u, 0u, 1u,                                         // OpMemoryModel Logical GLSL450
            (7u << 16) | 15u, 4u, 1u, 0x6e69616du, 0x00000000u, 3u, 5u,       // OpEntryPoint Fragment %1 "main" %3 %5
            (3u << 16) | 16u, 1u, 7u,                                         // OpExecutionMode %1 OriginUpperLeft
            (4u << 16) | 71u, 3u, 30u, 0u,                                    // OpDecorate %3 Location 0
            (4u << 16) | 71u, 4u, 34u, 0u,                                    // OpDecorate %4 DescriptorSet 0
            (4u << 16) | 71u, 4u, 33u, 0u,                                    // OpDecorate %4 Binding 0
            (4u << 16) | 71u, 5u, 11u, 15u,                                   // OpDecorate %5 BuiltIn FragCoord
            (2u << 16) | 19u, 6u,                                             // %6 = OpTypeVoid
            (3u << 16) | 33u, 7u, 6u,                                         // %7 = OpTypeFunction %6
            (3u << 16) | 22u, 8u, 32u,                                        // %8 = OpTypeFloat 32
            (4u << 16) | 23u, 9u, 8u, 4u,                                     // %9 = OpTypeVector %8 4
            (4u << 16) | 23u, 10u, 8u, 2u,                                    // %10 = OpTypeVector %8 2
            (4u << 16) | 21u, 11u, 32u, 1u,                                   // %11 = OpTypeInt 32 1
            (4u << 16) | 23u, 12u, 11u, 2u,                                   // %12 = OpTypeVector %11 2
            (4u << 16) | 32u, 13u, 3u, 9u,                                    // %13 = OpTypePointer Output %9
            (4u << 16) | 59u, 13u, 3u, 3u,                                    // %3 = OpVariable %13 Output
            (4u << 16) | 32u, 14u, 1u, 9u,                                    // %14 = OpTypePointer Input %9
            (4u << 16) | 59u, 14u, 5u, 1u,                                    // %5 = OpVariable %14 Input
            (9u << 16) | 25u, 15u, 8u, 1u, 0u, 0u, 0u, 1u, 0u,                // %15 = OpTypeImage %8 2D 0 0 0 1 Unknown
            (4u << 16) | 32u, 16u, 0u, 15u,                                   // %16 = OpTypePointer UniformConstant %15
            (4u << 16) | 59u, 16u, 4u, 0u,                                    // %4 = OpVariable %16 UniformConstant
            (4u << 16) | 43u, 11u, 17u, 0u,                                   // %17 = OpConstant %11 0
            (5u << 16) | 54u, 6u, 1u, 0u, 7u,                                 // %1 = OpFunction %6 None %7
            (2u << 16) | 248u, 18u,                                           // %18 = OpLabel
            (4u << 16) | 61u, 15u, 19u, 4u,                                   // %19 = OpLoad %15 %4
            (4u << 16) | 61u, 9u, 20u, 5u,                                    // %20 = OpLoad %9 %5 (FragCoord)
            (7u << 16) | 79u, 10u, 21u, 20u, 20u, 0u, 1u,                     // %21 = OpVectorShuffle %10 %20 %20 0 1
            (4u << 16) | 110u, 12u, 22u, 21u,                                 // %22 = OpConvertFToS %12 %21
            (7u << 16) | 95u, 9u, 23u, 19u, 22u, 2u, 17u,                     // %23 = OpImageFetch %9 %19 %22 Lod %17
            (3u << 16) | 62u, 3u, 23u,                                        // OpStore %3 %23
            (1u << 16) | 253u,                                                // OpReturn
            (1u << 16) | 56u,                                                 // OpFunctionEnd
        };
        const std::vector<uint64_t> drs_b0{0ull};
        const auto rw_fetch_in_drs = BineShaderMods::DrsSpirv::Rewrite(
            fetch_fc_spirv, sizeof(fetch_fc_spirv), 0.5f, 0.5f, &drs_b0, true);
        if (rw_fetch_in_drs.modified) {
            return Fail("DrsSpirv OpImageFetch(FragCoord) in DRS pass should not be scaled",
                        VK_ERROR_VALIDATION_FAILED_EXT);
        }
        const auto rw_fetch_unscaled = BineShaderMods::DrsSpirv::Rewrite(
            fetch_fc_spirv, sizeof(fetch_fc_spirv), 0.5f, 0.5f, &drs_b0, false);
        if (!rw_fetch_unscaled.modified || rw_fetch_unscaled.patched_samples != 1) {
            return Fail("DrsSpirv OpImageFetch(FragCoord) in non-DRS pass should be scaled",
                        VK_ERROR_VALIDATION_FAILED_EXT);
        }

        // 1c. gl_FragCoord.xy / vec2(textureSize(drs_img, 0)) inside a DRS pass:
        //     OpImageQuerySizeLod is scaled, so the scale factors cancel and the sample UV must
        //     still be scaled (not skipped as frag_derived).
        const uint32_t fc_div_qsize_spirv[] = {
            0x07230203u, 0x00010000u, 0x00000000u, 30u,         0x00000000u,
            (2u << 16) | 17u, 1u,                                             // OpCapability Shader
            (3u << 16) | 14u, 0u, 1u,                                         // OpMemoryModel Logical GLSL450
            (7u << 16) | 15u, 4u, 1u, 0x6e69616du, 0x00000000u, 3u, 5u,       // OpEntryPoint Fragment %1 "main" %3 %5
            (3u << 16) | 16u, 1u, 7u,                                         // OpExecutionMode %1 OriginUpperLeft
            (4u << 16) | 71u, 3u, 30u, 0u,                                    // OpDecorate %3 Location 0
            (4u << 16) | 71u, 4u, 34u, 0u,                                    // OpDecorate %4 DescriptorSet 0
            (4u << 16) | 71u, 4u, 33u, 0u,                                    // OpDecorate %4 Binding 0
            (4u << 16) | 71u, 5u, 11u, 15u,                                   // OpDecorate %5 BuiltIn FragCoord
            (2u << 16) | 19u, 6u,                                             // %6 = OpTypeVoid
            (3u << 16) | 33u, 7u, 6u,                                         // %7 = OpTypeFunction %6
            (3u << 16) | 22u, 8u, 32u,                                        // %8 = OpTypeFloat 32
            (4u << 16) | 23u, 9u, 8u, 4u,                                     // %9 = OpTypeVector %8 4
            (4u << 16) | 23u, 10u, 8u, 2u,                                    // %10 = OpTypeVector %8 2
            (4u << 16) | 21u, 11u, 32u, 1u,                                   // %11 = OpTypeInt 32 1
            (4u << 16) | 23u, 12u, 11u, 2u,                                   // %12 = OpTypeVector %11 2
            (4u << 16) | 32u, 13u, 3u, 9u,                                    // %13 = OpTypePointer Output %9
            (4u << 16) | 59u, 13u, 3u, 3u,                                    // %3 = OpVariable %13 Output
            (4u << 16) | 32u, 14u, 1u, 9u,                                    // %14 = OpTypePointer Input %9
            (4u << 16) | 59u, 14u, 5u, 1u,                                    // %5 = OpVariable %14 Input
            (9u << 16) | 25u, 15u, 8u, 1u, 0u, 0u, 0u, 1u, 0u,                // %15 = OpTypeImage %8 2D 0 0 0 1 Unknown
            (3u << 16) | 27u, 16u, 15u,                                       // %16 = OpTypeSampledImage %15
            (4u << 16) | 32u, 17u, 0u, 16u,                                   // %17 = OpTypePointer UniformConstant %16
            (4u << 16) | 59u, 17u, 4u, 0u,                                    // %4 = OpVariable %17 UniformConstant
            (4u << 16) | 43u, 11u, 18u, 0u,                                   // %18 = OpConstant %11 0
            (5u << 16) | 54u, 6u, 1u, 0u, 7u,                                 // %1 = OpFunction %6 None %7
            (2u << 16) | 248u, 19u,                                           // %19 = OpLabel
            (4u << 16) | 61u, 16u, 20u, 4u,                                   // %20 = OpLoad %16 %4
            (4u << 16) | 100u, 15u, 21u, 20u,                                 // %21 = OpImage %15 %20
            (5u << 16) | 103u, 12u, 22u, 21u, 18u,                            // %22 = OpImageQuerySizeLod %12 %21 %18
            (4u << 16) | 111u, 10u, 23u, 22u,                                 // %23 = OpConvertSToF %10 %22
            (4u << 16) | 61u, 9u, 24u, 5u,                                    // %24 = OpLoad %9 %5 (FragCoord)
            (7u << 16) | 79u, 10u, 25u, 24u, 24u, 0u, 1u,                     // %25 = OpVectorShuffle %10 %24 %24 0 1
            (5u << 16) | 136u, 10u, 26u, 25u, 23u,                            // %26 = OpFDiv %10 %25 %23
            (5u << 16) | 87u, 9u, 27u, 20u, 26u,                              // %27 = OpImageSampleImplicitLod %9 %20 %26
            (3u << 16) | 62u, 3u, 27u,                                        // OpStore %3 %27
            (1u << 16) | 253u,                                                // OpReturn
            (1u << 16) | 56u,                                                 // OpFunctionEnd
        };
        const auto rw_fc_q = BineShaderMods::DrsSpirv::Rewrite(
            fc_div_qsize_spirv, sizeof(fc_div_qsize_spirv), 0.5f, 0.5f, &drs_b0, true);
        if (!rw_fc_q.modified || rw_fc_q.patched_queries != 1 || rw_fc_q.patched_samples != 1) {
            return Fail("DrsSpirv FragCoord/textureSize(drs) should patch both query and sample",
                        VK_ERROR_VALIDATION_FAILED_EXT);
        }

        // 1d. OpImageGather on a DRS binding must be scaled.
        const uint32_t gather_spirv[] = {
            0x07230203u, 0x00010000u, 0x00000000u, 22u,         0x00000000u,
            (2u << 16) | 17u, 1u,                                             // OpCapability Shader
            (3u << 16) | 14u, 0u, 1u,                                         // OpMemoryModel Logical GLSL450
            (6u << 16) | 15u, 4u, 1u, 0x6e69616du, 0x00000000u, 3u,           // OpEntryPoint Fragment %1 "main" %3
            (3u << 16) | 16u, 1u, 7u,                                         // OpExecutionMode %1 OriginUpperLeft
            (4u << 16) | 71u, 3u, 30u, 0u,                                    // OpDecorate %3 Location 0
            (4u << 16) | 71u, 4u, 34u, 0u,                                    // OpDecorate %4 DescriptorSet 0
            (4u << 16) | 71u, 4u, 33u, 0u,                                    // OpDecorate %4 Binding 0
            (2u << 16) | 19u, 5u,                                             // %5 = OpTypeVoid
            (3u << 16) | 33u, 6u, 5u,                                         // %6 = OpTypeFunction %5
            (3u << 16) | 22u, 7u, 32u,                                        // %7 = OpTypeFloat 32
            (4u << 16) | 23u, 8u, 7u, 4u,                                     // %8 = OpTypeVector %7 4
            (4u << 16) | 23u, 9u, 7u, 2u,                                     // %9 = OpTypeVector %7 2
            (4u << 16) | 21u, 10u, 32u, 1u,                                   // %10 = OpTypeInt 32 1
            (4u << 16) | 32u, 11u, 3u, 8u,                                    // %11 = OpTypePointer Output %8
            (4u << 16) | 59u, 11u, 3u, 3u,                                    // %3 = OpVariable %11 Output
            (9u << 16) | 25u, 12u, 7u, 1u, 0u, 0u, 0u, 1u, 0u,                // %12 = OpTypeImage %7 2D 0 0 0 1 Unknown
            (3u << 16) | 27u, 13u, 12u,                                       // %13 = OpTypeSampledImage %12
            (4u << 16) | 32u, 14u, 0u, 13u,                                   // %14 = OpTypePointer UniformConstant %13
            (4u << 16) | 59u, 14u, 4u, 0u,                                    // %4 = OpVariable %14 UniformConstant
            (4u << 16) | 43u, 7u, 15u, 0x3f000000u,                           // %15 = OpConstant %7 0.5
            (5u << 16) | 44u, 9u, 16u, 15u, 15u,                              // %16 = OpConstantComposite %9 %15 %15
            (4u << 16) | 43u, 10u, 17u, 0u,                                   // %17 = OpConstant %10 0
            (5u << 16) | 54u, 5u, 1u, 0u, 6u,                                 // %1 = OpFunction %5 None %6
            (2u << 16) | 248u, 18u,                                           // %18 = OpLabel
            (4u << 16) | 61u, 13u, 19u, 4u,                                   // %19 = OpLoad %13 %4
            (6u << 16) | 96u, 8u, 20u, 19u, 16u, 17u,                         // %20 = OpImageGather %8 %19 %16 %17
            (3u << 16) | 62u, 3u, 20u,                                        // OpStore %3 %20
            (1u << 16) | 253u,                                                // OpReturn
            (1u << 16) | 56u,                                                 // OpFunctionEnd
        };
        const auto rw_gather = BineShaderMods::DrsSpirv::Rewrite(
            gather_spirv, sizeof(gather_spirv), 0.5f, 0.5f, &drs_b0, true);
        if (!rw_gather.modified || rw_gather.patched_samples != 1) {
            return Fail("DrsSpirv OpImageGather should be scaled", VK_ERROR_VALIDATION_FAILED_EXT);
        }
        if (const char* dump_dir = std::getenv("BINE_F16_DUMP_DIR");
            dump_dir != nullptr && dump_dir[0] != '\0') {
            auto dump_spv = [&](const char* name, const std::vector<uint32_t>& words) {
                char path[512];
                std::snprintf(path, sizeof(path), "%s/%s", dump_dir, name);
                if (std::FILE* f = std::fopen(path, "wb")) {
                    std::fwrite(words.data(), sizeof(uint32_t), words.size(), f);
                    std::fclose(f);
                }
            };
            dump_spv("drs_patched_fetch_fc.spv", rw_fetch_unscaled.words);
            dump_spv("drs_patched_fc_div_qsize.spv", rw_fc_q.words);
            dump_spv("drs_patched_gather.spv", rw_gather.words);
        }
    }

    // 2. End-to-end Vulkan test with 2560x1080 swapchain, 1920x1080 letterbox 3D HDR +
    //    D32_SFLOAT_S8_UINT targets, vkCmdBeginRendering, TRANSIENT_ATTACHMENT_BIT, DXVK Y-flipped
    //    negative viewport height (-1080.0f), WithCount -> static pipeline transitions, 0x0 and
    //    0x7fffffff scissors, HDR LOAD_OP_LOAD pass, and multi-frame-in-flight command recording.
    constexpr uint32_t kSwapW = 2560;
    constexpr uint32_t kSwapH = 1080;
    constexpr uint32_t kSceneW = 1920;
    constexpr uint32_t kSceneH = 1080;

    const VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr,
                                     "bine-drs-edge", 1, nullptr, 0, VK_API_VERSION_1_3};
    const char* inst_exts[] = {VK_KHR_SURFACE_EXTENSION_NAME, "VK_EXT_headless_surface"};
    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app_info;
    instance_info.enabledExtensionCount = 2;
    instance_info.ppEnabledExtensionNames = inst_exts;

    std::vector<const char*> enabled_layers;
    if (const char* val = std::getenv("BINE_ENABLE_VALIDATION");
        val != nullptr && std::strcmp(val, "1") == 0) {
        enabled_layers.push_back("VK_LAYER_KHRONOS_validation");
    }
    if (!enabled_layers.empty()) {
        instance_info.enabledLayerCount = static_cast<uint32_t>(enabled_layers.size());
        instance_info.ppEnabledLayerNames = enabled_layers.data();
    }

    VkInstance instance = VK_NULL_HANDLE;
    VkResult res = vkCreateInstance(&instance_info, nullptr, &instance);
    if (res != VK_SUCCESS) {
        return Fail("edge vkCreateInstance", res);
    }

    auto create_headless = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(
        vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT"));
    if (create_headless == nullptr) {
        return Fail("vkCreateHeadlessSurfaceEXT missing", VK_ERROR_EXTENSION_NOT_PRESENT);
    }
    const VkHeadlessSurfaceCreateInfoEXT surface_info{
        .sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT,
    };
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    res = create_headless(instance, &surface_info, nullptr, &surface);
    if (res != VK_SUCCESS) {
        return Fail("edge vkCreateHeadlessSurfaceEXT", res);
    }

    uint32_t physical_count = 0;
    vkEnumeratePhysicalDevices(instance, &physical_count, nullptr);
    std::vector<VkPhysicalDevice> physicals(physical_count);
    vkEnumeratePhysicalDevices(instance, &physical_count, physicals.data());
    VkPhysicalDevice physical = physicals.front();
    for (VkPhysicalDevice candidate : physicals) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(candidate, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            physical = candidate;
            break;
        }
    }

    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT ext_dyn_query{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT,
    };
    VkPhysicalDeviceVulkan13Features v13_query{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = &ext_dyn_query,
    };
    VkPhysicalDeviceFeatures2 features2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &v13_query,
    };
    vkGetPhysicalDeviceFeatures2(physical, &features2);

    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT ext_dyn_enable{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT,
        .extendedDynamicState = ext_dyn_query.extendedDynamicState,
    };
    VkPhysicalDeviceVulkan13Features v13_enable{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = &ext_dyn_enable,
        .subgroupSizeControl = v13_query.subgroupSizeControl,
        .synchronization2 = v13_query.synchronization2,
        .dynamicRendering = v13_query.dynamicRendering,
    };

    const float priority = 1.0f;
    const VkDeviceQueueCreateInfo queue_info{
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };
    const char* const dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    const VkDeviceCreateInfo device_info{
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &v13_enable,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queue_info,
        .enabledExtensionCount = 1,
        .ppEnabledExtensionNames = dev_exts,
    };

    VkDevice device = VK_NULL_HANDLE;
    res = vkCreateDevice(physical, &device_info, nullptr, &device);
    if (res != VK_SUCCESS) {
        return Fail("edge vkCreateDevice", res);
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, 0, 0, &queue);

    // Create a 2560x1080 ultrawide swapchain so SwapchainExtent is 2560x1080 while the 3D scene
    // renders to 1920x1080 letterboxed targets.
    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps);
    VkSwapchainCreateInfoKHR sc_info{};
    sc_info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sc_info.surface = surface;
    sc_info.minImageCount = caps.minImageCount > 0 ? caps.minImageCount : 4;
    sc_info.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
    sc_info.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sc_info.imageExtent = {kSwapW, kSwapH};
    sc_info.imageArrayLayers = 1;
    sc_info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    sc_info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sc_info.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sc_info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sc_info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sc_info.clipped = VK_TRUE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    res = vkCreateSwapchainKHR(device, &sc_info, nullptr, &swapchain);
    if (res != VK_SUCCESS) {
        return Fail("edge vkCreateSwapchainKHR", res);
    }
    uint32_t sc_count = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, nullptr);
    std::vector<VkImage> sc_images(sc_count);
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, sc_images.data());

    // Verify VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT does not trigger VUID-VkImageCreateInfo-usage-00963.
    {
        VkImageCreateInfo trans_info{};
        trans_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        trans_info.imageType = VK_IMAGE_TYPE_2D;
        trans_info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        trans_info.extent = {kSceneW, kSceneH, 1};
        trans_info.mipLevels = 1;
        trans_info.arrayLayers = 1;
        trans_info.samples = VK_SAMPLE_COUNT_1_BIT;
        trans_info.tiling = VK_IMAGE_TILING_OPTIMAL;
        trans_info.usage =
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
        trans_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        trans_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage trans_img = VK_NULL_HANDLE;
        res = vkCreateImage(device, &trans_info, nullptr, &trans_img);
        if (res != VK_SUCCESS) {
            return Fail("edge transient vkCreateImage", res);
        }
        vkDestroyImage(device, trans_img, nullptr);
    }

    // Create 2 frames' worth of 1920x1080 letterbox targets (R16G16B16A16_SFLOAT + D32_SFLOAT_S8_UINT).
    Image scene_color[2];
    Image scene_depth[2];
    Image postfx_color[2];
    Image ui_color[2];
    for (int f = 0; f < 2; ++f) {
        scene_color[f] = CreateImage2D(
            device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kSceneW, kSceneH,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            false);
        scene_depth[f] = CreateImage2D(
            device, physical, VK_FORMAT_D32_SFLOAT_S8_UINT, kSceneW, kSceneH,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            true);
        postfx_color[f] = CreateImage2D(
            device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kSceneW, kSceneH,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            false);
        ui_color[f] = CreateImage2D(
            device, physical, VK_FORMAT_B8G8R8A8_UNORM, kSceneW, kSceneH,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            false);
    }
    Image lut_3d = CreateImage3D(
        device, physical, VK_FORMAT_R8G8B8A8_UNORM, 4, 4, 4,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    Image shadow_map = CreateImage2D(
        device, physical, VK_FORMAT_D32_SFLOAT, 64, 64,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, true);

    VkBuffer init_buffer = VK_NULL_HANDLE;
    VkDeviceMemory init_memory = VK_NULL_HANDLE;
    {
        const VkDeviceSize lut_bytes = 4 * 4 * 4 * 4;
        const VkDeviceSize shadow_bytes = 64 * 64 * sizeof(float);
        VkBufferCreateInfo binfo{};
        binfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        binfo.size = lut_bytes + shadow_bytes;
        binfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        vkCreateBuffer(device, &binfo, nullptr, &init_buffer);
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, init_buffer, &req);
        VkMemoryAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = MemoryType(physical, req.memoryTypeBits,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(device, &alloc, nullptr, &init_memory);
        vkBindBufferMemory(device, init_buffer, init_memory, 0);
        void* mapped = nullptr;
        vkMapMemory(device, init_memory, 0, VK_WHOLE_SIZE, 0, &mapped);
        auto* lut_ptr = static_cast<unsigned char*>(mapped);
        std::memset(lut_ptr, 255, lut_bytes);
        auto* sh_ptr = reinterpret_cast<float*>(lut_ptr + lut_bytes);
        for (uint32_t i = 0; i < 64 * 64; ++i) {
            sh_ptr[i] = 1.0f;
        }
        vkUnmapMemory(device, init_memory);
    }

    const VkDeviceSize camera_size = 256;
    VkBuffer camera_buffer = VK_NULL_HANDLE;
    VkDeviceMemory camera_memory = VK_NULL_HANDLE;
    void* camera_mapped = nullptr;
    {
        VkBufferCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size = camera_size;
        info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        vkCreateBuffer(device, &info, nullptr, &camera_buffer);
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, camera_buffer, &req);
        VkMemoryAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = MemoryType(physical, req.memoryTypeBits,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(device, &alloc, nullptr, &camera_memory);
        vkBindBufferMemory(device, camera_buffer, camera_memory, 0);
        vkMapMemory(device, camera_memory, 0, VK_WHOLE_SIZE, 0, &camera_mapped);
        float* view = static_cast<float*>(camera_mapped);
        std::memset(camera_mapped, 0, camera_size);
        view[0] = 1.0f;
        view[5] = 1.0f;
        view[10] = 1.0f;
        view[15] = 1.0f;
        float* proj = view + 16;
        const float f = 1.0f / std::tan(0.5f * 1.04719755f);
        proj[0] = f / (static_cast<float>(kSceneW) / kSceneH);
        proj[5] = f;
        proj[10] = -1.001f;
        proj[11] = -1.0f;
        proj[14] = -0.1001f;
    }

    VkShaderModule scene_vert = CreateModule(device, ReadSpirv(vert_path));
    VkShaderModule scene_frag = CreateModule(device, ReadSpirv(scene_frag_path));
    VkShaderModule postfx_frag = CreateModule(device, ReadSpirv(postfx_frag_path));
    VkShaderModule ui_frag = CreateModule(device, ReadSpirv(ui_frag_path));

    const VkDescriptorSetLayoutBinding scene_ubo_bind{
        5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo scene_dsl_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_ubo_bind};
    VkDescriptorSetLayout scene_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &scene_dsl_info, nullptr, &scene_dsl);

    const VkDescriptorSetLayoutBinding postfx_binds[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo postfx_dsl_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, postfx_binds};
    VkDescriptorSetLayout postfx_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &postfx_dsl_info, nullptr, &postfx_dsl);

    const VkDescriptorSetLayoutBinding ui_bind{
        0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo ui_dsl_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &ui_bind};
    VkDescriptorSetLayout ui_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &ui_dsl_info, nullptr, &ui_dsl);

    const VkPushConstantRange scene_push_range{
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo scene_pl_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_dsl, 1,
        &scene_push_range};
    VkPipelineLayout scene_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &scene_pl_info, nullptr, &scene_pl);

    VkPipelineLayoutCreateInfo postfx_pl_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &postfx_dsl, 0, nullptr};
    VkPipelineLayout postfx_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &postfx_pl_info, nullptr, &postfx_pl);

    const VkPushConstantRange ui_push_range{
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
    VkPipelineLayoutCreateInfo ui_pl_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &ui_dsl, 1, &ui_push_range};
    VkPipelineLayout ui_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &ui_pl_info, nullptr, &ui_pl);

    // Helper for dynamic-rendering pipelines (testing negative static viewport height, WithCount,
    // static viewport/scissor, and stage.pNext preservation).
    const auto create_dyn_rendering_pipe = [&](VkPipelineLayout layout, VkShaderModule frag,
                                               VkFormat color_fmt, VkFormat depth_fmt,
                                               bool use_with_count, bool neg_static_height) {
        VkPipelineShaderStageCreateInfo stages[2] = {
            Stage(VK_SHADER_STAGE_VERTEX_BIT, scene_vert),
            Stage(VK_SHADER_STAGE_FRAGMENT_BIT, frag),
        };
        VkPipelineVertexInputStateCreateInfo vertex_input{};
        vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        VkPipelineInputAssemblyStateCreateInfo assembly{};
        assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        const VkViewport static_vp{
            0.0f, neg_static_height ? static_cast<float>(kSceneH) : 0.0f,
            static_cast<float>(kSceneW),
            neg_static_height ? -static_cast<float>(kSceneH) : static_cast<float>(kSceneH), 0.0f,
            1.0f};
        const VkRect2D static_sc{{0, 0}, {kSceneW, kSceneH}};
        VkPipelineViewportStateCreateInfo vp_state{};
        vp_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp_state.viewportCount = use_with_count ? 0u : 1u;
        vp_state.pViewports = use_with_count ? nullptr : &static_vp;
        vp_state.scissorCount = use_with_count ? 0u : 1u;
        vp_state.pScissors = use_with_count ? nullptr : &static_sc;
        VkPipelineRasterizationStateCreateInfo raster{};
        raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo multisample{};
        multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo depth{};
        depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        depth.depthTestEnable = depth_fmt != VK_FORMAT_UNDEFINED ? VK_TRUE : VK_FALSE;
        depth.depthWriteEnable = depth_fmt != VK_FORMAT_UNDEFINED ? VK_TRUE : VK_FALSE;
        depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        VkPipelineColorBlendAttachmentState blend{};
        blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                               VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo blend_state{};
        blend_state.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        blend_state.attachmentCount = 1;
        blend_state.pAttachments = &blend;
        const VkDynamicState dyn_with_count[2] = {VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
                                                  VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT};
        VkPipelineDynamicStateCreateInfo dyn_info{};
        dyn_info.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn_info.dynamicStateCount = 2;
        dyn_info.pDynamicStates = dyn_with_count;

        VkPipelineRenderingCreateInfo rendering_info{};
        rendering_info.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rendering_info.colorAttachmentCount = 1;
        rendering_info.pColorAttachmentFormats = &color_fmt;
        rendering_info.depthAttachmentFormat = depth_fmt;

        VkGraphicsPipelineCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        info.pNext = &rendering_info;
        info.stageCount = 2;
        info.pStages = stages;
        info.pVertexInputState = &vertex_input;
        info.pInputAssemblyState = &assembly;
        info.pViewportState = &vp_state;
        info.pRasterizationState = &raster;
        info.pMultisampleState = &multisample;
        info.pDepthStencilState = &depth;
        info.pColorBlendState = &blend_state;
        info.pDynamicState = use_with_count ? &dyn_info : nullptr;
        info.layout = layout;
        VkPipeline pipe = VK_NULL_HANDLE;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipe);
        return pipe;
    };

    // scene_pipe uses VIEWPORT_WITH_COUNT / SCISSOR_WITH_COUNT;
    // neg_static_pipe tests negative static viewport height (-1080.0f) in NoteGraphicsPipelines;
    // hdr_load_pipe uses static viewport/scissor right after scene_pipe's WithCount!
    VkPipeline scene_pipe = create_dyn_rendering_pipe(
        scene_pl, scene_frag, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT_S8_UINT, true,
        false);
    VkPipeline neg_static_pipe = create_dyn_rendering_pipe(
        postfx_pl, postfx_frag, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_UNDEFINED, false, true);
    VkPipeline hdr_load_pipe = create_dyn_rendering_pipe(
        postfx_pl, postfx_frag, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_UNDEFINED, false, false);
    VkPipeline ui_pipe = create_dyn_rendering_pipe(ui_pl, ui_frag, VK_FORMAT_B8G8R8A8_UNORM,
                                                   VK_FORMAT_UNDEFINED, false, false);
    if (scene_pipe == VK_NULL_HANDLE || neg_static_pipe == VK_NULL_HANDLE ||
        hdr_load_pipe == VK_NULL_HANDLE || ui_pipe == VK_NULL_HANDLE) {
        return Fail("edge dynamic-rendering pipeline creation", VK_ERROR_INITIALIZATION_FAILED);
    }

    VkSamplerCreateInfo sampler_info{
        VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0, VK_FILTER_LINEAR, VK_FILTER_LINEAR,
        VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 0.0f,
        VK_FALSE, 1.0f, VK_FALSE, VK_COMPARE_OP_NEVER, 0.0f, 0.0f,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, VK_FALSE};
    VkSampler sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &sampler_info, nullptr, &sampler);

    VkSamplerCreateInfo shadow_sampler_info = sampler_info;
    shadow_sampler_info.magFilter = VK_FILTER_NEAREST;
    shadow_sampler_info.minFilter = VK_FILTER_NEAREST;
    shadow_sampler_info.compareEnable = VK_TRUE;
    shadow_sampler_info.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkSampler shadow_sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &shadow_sampler_info, nullptr, &shadow_sampler);

    const VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4},
    };
    VkDescriptorPoolCreateInfo dp_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 8, 2, pool_sizes};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &dp_info, nullptr, &dp);

    VkDescriptorSet scene_ds = VK_NULL_HANDLE;
    VkDescriptorSet postfx_ds[2] = {};
    VkDescriptorSet ui_ds[2] = {};
    {
        const VkDescriptorSetLayout layouts[5] = {scene_dsl, postfx_dsl, postfx_dsl, ui_dsl,
                                                  ui_dsl};
        VkDescriptorSet all_sets[5] = {};
        VkDescriptorSetAllocateInfo alloc{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 5, layouts};
        vkAllocateDescriptorSets(device, &alloc, all_sets);
        scene_ds = all_sets[0];
        postfx_ds[0] = all_sets[1];
        postfx_ds[1] = all_sets[2];
        ui_ds[0] = all_sets[3];
        ui_ds[1] = all_sets[4];
    }

    const VkDescriptorBufferInfo cam_buf_info{camera_buffer, 0, camera_size};
    const VkDescriptorImageInfo lut_img_info{sampler, lut_3d.view,
                                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo shadow_img_info{shadow_sampler, shadow_map.view,
                                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = scene_ds;
        w.dstBinding = 5;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo = &cam_buf_info;
        vkUpdateDescriptorSets(device, 1, &w, 0, nullptr);
    }
    for (int f = 0; f < 2; ++f) {
        const VkDescriptorImageInfo scene_img{sampler, scene_color[f].view,
                                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo postfx_img{sampler, postfx_color[f].view,
                                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet writes[4]{};
        for (int i = 0; i < 4; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        }
        writes[0].dstSet = postfx_ds[f];
        writes[0].dstBinding = 0;
        writes[0].pImageInfo = &scene_img;
        writes[1].dstSet = postfx_ds[f];
        writes[1].dstBinding = 1;
        writes[1].pImageInfo = &lut_img_info;
        writes[2].dstSet = postfx_ds[f];
        writes[2].dstBinding = 2;
        writes[2].pImageInfo = &shadow_img_info;
        writes[3].dstSet = ui_ds[f];
        writes[3].dstBinding = 0;
        writes[3].pImageInfo = &postfx_img;
        vkUpdateDescriptorSets(device, 4, writes, 0, nullptr);
    }

    VkCommandPoolCreateInfo cp_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0};
    VkCommandPool cp = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &cp_info, nullptr, &cp);
    VkCommandBuffer cmds[2] = {};
    VkCommandBufferAllocateInfo cb_alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                         cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 2};
    vkAllocateCommandBuffers(device, &cb_alloc, cmds);

    const auto record_clear_and_pass1 = [&](VkCommandBuffer cmd, int f) {
        if (f == 0) {
            Barrier(cmd, {ImageBarrier(lut_3d.image, lut_3d.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                          ImageBarrier(shadow_map.image, shadow_map.format,
                                       VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)});
            VkBufferImageCopy lut_copy{};
            lut_copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            lut_copy.imageExtent = {4, 4, 4};
            vkCmdCopyBufferToImage(cmd, init_buffer, lut_3d.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &lut_copy);
            VkBufferImageCopy sh_copy{};
            sh_copy.bufferOffset = 4 * 4 * 4 * 4;
            sh_copy.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
            sh_copy.imageExtent = {64, 64, 1};
            vkCmdCopyBufferToImage(cmd, init_buffer, shadow_map.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &sh_copy);
            Barrier(cmd, {ImageBarrier(lut_3d.image, lut_3d.format,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                          ImageBarrier(shadow_map.image, shadow_map.format,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
        }
        Barrier(cmd, {ImageBarrier(scene_color[f].image, scene_color[f].format,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                      ImageBarrier(postfx_color[f].image, postfx_color[f].format,
                                   VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)});
        const VkClearColorValue zero_clear{{0.0f, 0.0f, 0.0f, 0.0f}};
        const VkImageSubresourceRange color_range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, scene_color[f].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             &zero_clear, 1, &color_range);
        vkCmdClearColorImage(cmd, postfx_color[f].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             &zero_clear, 1, &color_range);

        // Pass 1: 1920x1080 letterbox 3D scene pass via vkCmdBeginRendering with
        // D32_SFLOAT_S8_UINT depth, DXVK Y-flipped negative viewport height (-1080.0f), and
        // WithCount 0x0 / 0x7fffffff scissors.
        Barrier(cmd, {ImageBarrier(scene_color[f].image, scene_color[f].format,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                      ImageBarrier(scene_depth[f].image, scene_depth[f].format,
                                   VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
        VkRenderingAttachmentInfo col_att{};
        col_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        col_att.imageView = scene_color[f].view;
        col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        col_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        col_att.clearValue.color = {{0.0f, 0.0f, 0.0f, 1.0f}};

        VkRenderingAttachmentInfo dep_att{};
        dep_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        dep_att.imageView = scene_depth[f].view;
        dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        dep_att.clearValue.depthStencil = {1.0f, 0};

        VkRenderingInfo rinfo{};
        rinfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        rinfo.renderArea = {{0, 0}, {kSceneW, kSceneH}};
        rinfo.layerCount = 1;
        rinfo.colorAttachmentCount = 1;
        rinfo.pColorAttachments = &col_att;
        rinfo.pDepthAttachment = &dep_att;
        vkCmdBeginRendering(cmd, &rinfo);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1, &scene_ds, 0,
                                nullptr);
        const VkViewport yflip_vp{0.0f, static_cast<float>(kSceneH), static_cast<float>(kSceneW),
                                  -static_cast<float>(kSceneH), 0.0f, 1.0f};
        const VkRect2D zero_sc{{0, 0}, {0, 0}};
        const VkRect2D huge_sc{{0, 0}, {0x7fffffff, 0x7fffffff}};
        vkCmdSetViewportWithCount(cmd, 1, &yflip_vp);
        vkCmdSetScissorWithCount(cmd, 1, &zero_sc);
        vkCmdSetScissorWithCount(cmd, 1, &huge_sc);
        const float push[8] = {0.4f + 0.1f * f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        vkCmdPushConstants(cmd, scene_pl,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(push), push);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    };

    const auto record_pass2_and_pass3 = [&](VkCommandBuffer cmd, int f, uint32_t sc_idx) {
        // Pass 2: HDR post-FX pass on 1920x1080 postfx_color[f] with loadOp = LOAD_OP_LOAD and NO
        // depth attachment, binding hdr_load_pipe (which has STATIC viewport/scissor right after
        // Pass 1 used VIEWPORT_WITH_COUNT). Because the target is HDR (R16G16B16A16_SFLOAT),
        // LOAD_OP_LOAD must NOT trigger is_ui_boundary and must compress to 960x540!
        Barrier(cmd, {ImageBarrier(scene_color[f].image, scene_color[f].format,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                      ImageBarrier(scene_depth[f].image, scene_depth[f].format,
                                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                      ImageBarrier(postfx_color[f].image, postfx_color[f].format,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
        {
            VkRenderingAttachmentInfo col_att{};
            col_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            col_att.imageView = postfx_color[f].view;
            col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            col_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

            VkRenderingInfo rinfo{};
            rinfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            rinfo.renderArea = {{0, 0}, {kSceneW, kSceneH}};
            rinfo.layerCount = 1;
            rinfo.colorAttachmentCount = 1;
            rinfo.pColorAttachments = &col_att;
            vkCmdBeginRendering(cmd, &rinfo);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, hdr_load_pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, postfx_pl, 0, 1,
                                    &postfx_ds[f], 0, nullptr);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
        }

        // Pass 3: SDR ui_2d pass on 1920x1080 ui_color[f] via vkCmdBeginRendering.
        // Triggers the pre-UI upscaler to copy (0..960, 0..540) of postfx_color[f] +
        // D32_SFLOAT_S8_UINT scene_depth[f] and upscale strictly into (0..1920, 0..1080) of
        // postfx_color[f].
        Barrier(cmd, {ImageBarrier(postfx_color[f].image, postfx_color[f].format,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                      ImageBarrier(ui_color[f].image, ui_color[f].format,
                                   VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
        {
            VkRenderingAttachmentInfo col_att{};
            col_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            col_att.imageView = ui_color[f].view;
            col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            col_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            col_att.clearValue.color = {{0.0f, 0.0f, 0.0f, 1.0f}};

            VkRenderingInfo rinfo{};
            rinfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            rinfo.renderArea = {{0, 0}, {kSceneW, kSceneH}};
            rinfo.layerCount = 1;
            rinfo.colorAttachmentCount = 1;
            rinfo.pColorAttachments = &col_att;
            vkCmdBeginRendering(cmd, &rinfo);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pl, 0, 1, &ui_ds[f], 0,
                                    nullptr);
            const float hud[4] = {kHudX, kHudY, kHudW, kHudH};
            vkCmdPushConstants(cmd, ui_pl,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(hud), hud);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
        }
        Barrier(cmd, {ImageBarrier(sc_images[sc_idx], VK_FORMAT_B8G8R8A8_UNORM,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)});
    };

    VkFence acq_fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    vkCreateFence(device, &fence_info, nullptr, &acq_fence);
    VkSemaphore render_sem[2] = {};
    VkSemaphoreCreateInfo sem_info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0};
    vkCreateSemaphore(device, &sem_info, nullptr, &render_sem[0]);
    vkCreateSemaphore(device, &sem_info, nullptr, &render_sem[1]);
    uint32_t sc_idx0 = 0;
    vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, VK_NULL_HANDLE, acq_fence, &sc_idx0);
    vkWaitForFences(device, 1, &acq_fence, VK_TRUE, UINT64_MAX);
    vkResetFences(device, 1, &acq_fence);

    // Multi-frame-in-flight + cross-CB interleaving:
    // 1. Frame 1 (cmds[0]): record all passes of Frame 1 and submit it.
    VkCommandBufferBeginInfo begin_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0,
                                        nullptr};
    vkBeginCommandBuffer(cmds[0], &begin_info);
    record_clear_and_pass1(cmds[0], 0);
    record_pass2_and_pass3(cmds[0], 0, sc_idx0);
    vkEndCommandBuffer(cmds[0]);
    {
        VkSubmitInfo sub0{};
        sub0.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sub0.commandBufferCount = 1;
        sub0.pCommandBuffers = &cmds[0];
        sub0.signalSemaphoreCount = 1;
        sub0.pSignalSemaphores = &render_sem[0];
        res = vkQueueSubmit(queue, 1, &sub0, VK_NULL_HANDLE);
        if (res != VK_SUCCESS) {
            return Fail("edge vkQueueSubmit cmds[0]", res);
        }
    }

    // 2. Begin cmds[1] (Frame 2) and record Pass 1 BEFORE Frame 1's vkQueuePresentKHR. This is the
    //    multi-frame-in-flight case: the layer must recognise the fresh command buffer as frame
    //    N+1 and still start DRS instead of blocking it as "already upscaled".
    vkBeginCommandBuffer(cmds[1], &begin_info);
    record_clear_and_pass1(cmds[1], 1);

    // 3. Present Frame 1 right in the middle of recording cmds[1] (closing Frame 1 and expiring
    //    the shader_frames=1:1 catalog window while cmds[1] is mid-recording)!
    {
        VkPresentInfoKHR pres0{};
        pres0.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pres0.waitSemaphoreCount = 1;
        pres0.pWaitSemaphores = &render_sem[0];
        pres0.swapchainCount = 1;
        pres0.pSwapchains = &swapchain;
        pres0.pImageIndices = &sc_idx0;
        vkQueuePresentKHR(queue, &pres0);
    }

    // 4. Continue recording Pass 2 and Pass 3 of cmds[1] (Frame 2, now outside shader_frames=1:1),
    //    then submit and present cmds[1]!
    uint32_t sc_idx1 = 0;
    vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, VK_NULL_HANDLE, acq_fence, &sc_idx1);
    vkWaitForFences(device, 1, &acq_fence, VK_TRUE, UINT64_MAX);
    vkDestroyFence(device, acq_fence, nullptr);
    record_pass2_and_pass3(cmds[1], 1, sc_idx1);
    vkEndCommandBuffer(cmds[1]);
    {
        VkSubmitInfo sub1{};
        sub1.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sub1.commandBufferCount = 1;
        sub1.pCommandBuffers = &cmds[1];
        sub1.signalSemaphoreCount = 1;
        sub1.pSignalSemaphores = &render_sem[1];
        res = vkQueueSubmit(queue, 1, &sub1, VK_NULL_HANDLE);
        if (res != VK_SUCCESS) {
            return Fail("edge vkQueueSubmit cmds[1]", res);
        }
        VkPresentInfoKHR pres1{};
        pres1.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pres1.waitSemaphoreCount = 1;
        pres1.pWaitSemaphores = &render_sem[1];
        pres1.swapchainCount = 1;
        pres1.pSwapchains = &swapchain;
        pres1.pImageIndices = &sc_idx1;
        vkQueuePresentKHR(queue, &pres1);
    }
    vkQueueWaitIdle(queue);
    vkDestroySemaphore(device, render_sem[0], nullptr);
    vkDestroySemaphore(device, render_sem[1], nullptr);

    // Verify both frames' 1920x1080 scene_color (compressed to 960x540) and postfx_color
    // (upscaled in-place to full 1920x1080 before ui_2d).
    const auto verify_half_image = [&](const Image& img, bool expect_subregion_only) -> bool {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkBufferCreateInfo binfo{};
        binfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        binfo.size = static_cast<VkDeviceSize>(kSceneW) * kSceneH * 8;
        binfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        vkCreateBuffer(device, &binfo, nullptr, &buf);
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, buf, &req);
        VkMemoryAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = MemoryType(physical, req.memoryTypeBits,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(device, &alloc, nullptr, &mem);
        vkBindBufferMemory(device, buf, mem, 0);

        vkResetCommandBuffer(cmds[0], 0);
        vkBeginCommandBuffer(cmds[0], &begin_info);
        Barrier(cmds[0], {ImageBarrier(img.image, img.format,
                                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)});
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {kSceneW, kSceneH, 1};
        vkCmdCopyImageToBuffer(cmds[0], img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1,
                               &copy);
        Barrier(cmds[0], {ImageBarrier(img.image, img.format, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
        vkEndCommandBuffer(cmds[0]);
        VkSubmitInfo sub{};
        sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sub.commandBufferCount = 1;
        sub.pCommandBuffers = &cmds[0];
        vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);

        void* mapped = nullptr;
        vkMapMemory(device, mem, 0, VK_WHOLE_SIZE, 0, &mapped);
        const auto* half = static_cast<const uint16_t*>(mapped);
        bool ok = true;
        const auto pixel_sum = [&](uint32_t x, uint32_t y) {
            const size_t idx = (static_cast<size_t>(y) * kSceneW + x) * 4;
            return HalfToFloat(half[idx + 0]) + HalfToFloat(half[idx + 1]) +
                   HalfToFloat(half[idx + 2]);
        };
        const auto pixel_alpha = [&](uint32_t x, uint32_t y) {
            const size_t idx = (static_cast<size_t>(y) * kSceneW + x) * 4;
            return HalfToFloat(half[idx + 3]);
        };
        if (expect_subregion_only) {
            // Inside (0..960, 0..540) must be rendered; outside must be untouched 0.
            if (pixel_sum(480, 270) < 0.05f || std::fabs(pixel_alpha(480, 270) - 1.0f) > 1e-2f ||
                pixel_sum(1440, 270) != 0.0f || pixel_alpha(1440, 270) != 0.0f ||
                pixel_sum(480, 810) != 0.0f || pixel_alpha(480, 810) != 0.0f ||
                pixel_sum(1440, 810) != 0.0f || pixel_alpha(1440, 810) != 0.0f) {
                ok = false;
            }
        } else {
            // Upscaled full 1920x1080 image must have reconstructed pixels in all quadrants.
            if (pixel_sum(480, 270) < 0.05f || pixel_sum(1440, 270) < 0.05f ||
                pixel_sum(480, 810) < 0.05f || pixel_sum(1440, 810) < 0.05f) {
                ok = false;
            }
        }
        vkUnmapMemory(device, mem);
        vkDestroyBuffer(device, buf, nullptr);
        vkFreeMemory(device, mem, nullptr);
        return ok;
    };

    const bool f0_scene_ok = verify_half_image(scene_color[0], true);
    const bool f0_upscaled_ok = verify_half_image(postfx_color[0], false);
    const bool f1_scene_ok = verify_half_image(scene_color[1], true);
    const bool f1_upscaled_ok = verify_half_image(postfx_color[1], false);

    // Exercise vkResetCommandPool before vkDestroyCommandPool.
    vkResetCommandPool(device, cp, 0);

    vkDeviceWaitIdle(device);
    vkDestroyCommandPool(device, cp, nullptr);
    vkDestroyDescriptorPool(device, dp, nullptr);
    vkDestroySampler(device, sampler, nullptr);
    vkDestroySampler(device, shadow_sampler, nullptr);
    vkDestroyPipeline(device, scene_pipe, nullptr);
    vkDestroyPipeline(device, neg_static_pipe, nullptr);
    vkDestroyPipeline(device, hdr_load_pipe, nullptr);
    vkDestroyPipeline(device, ui_pipe, nullptr);
    vkDestroyPipelineLayout(device, scene_pl, nullptr);
    vkDestroyPipelineLayout(device, postfx_pl, nullptr);
    vkDestroyPipelineLayout(device, ui_pl, nullptr);
    vkDestroyDescriptorSetLayout(device, scene_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, postfx_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, ui_dsl, nullptr);
    vkDestroyShaderModule(device, scene_vert, nullptr);
    vkDestroyShaderModule(device, scene_frag, nullptr);
    vkDestroyShaderModule(device, postfx_frag, nullptr);
    vkDestroyShaderModule(device, ui_frag, nullptr);
    for (int f = 0; f < 2; ++f) {
        DestroyImage(device, &scene_color[f]);
        DestroyImage(device, &scene_depth[f]);
        DestroyImage(device, &postfx_color[f]);
        DestroyImage(device, &ui_color[f]);
    }
    DestroyImage(device, &lut_3d);
    DestroyImage(device, &shadow_map);
    vkDestroyBuffer(device, init_buffer, nullptr);
    vkFreeMemory(device, init_memory, nullptr);
    vkUnmapMemory(device, camera_memory);
    vkDestroyBuffer(device, camera_buffer, nullptr);
    vkFreeMemory(device, camera_memory, nullptr);
    vkDestroySwapchainKHR(device, swapchain, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);

    if (!f0_scene_ok || !f0_upscaled_ok || !f1_scene_ok || !f1_upscaled_ok) {
        std::fprintf(stderr,
                     "edge verification failed: f0_scene=%d f0_up=%d f1_scene=%d f1_up=%d\n",
                     f0_scene_ok, f0_upscaled_ok, f1_scene_ok, f1_upscaled_ok);
        return 1;
    }
    std::printf("drs_viewport edge: multi-frame-in-flight + letterbox 1920x1080 in 2560x1080 + "
                "D32S8 + BeginRendering + Y-flip + WithCount->static + HDR LOAD_OP_LOAD + f16 OK\n");
    return 0;
}

int RunMetaphorFixesTest(const char* vert_path, const char* scene_frag_path,
                         const char* postfx_frag_path, const char* ui_frag_path) {
    // End-to-end test for Wave 5.3c real DXVK-game DRS fixes (Metaphor: ReFantazio):
    //   (a) Depth-only Z-prepass (colorAttachmentCount == 0, D32_SFLOAT_S8_UINT, depth_load=CLEAR)
    //       followed by HDR color+depth pass (R16G16B16A16_SFLOAT + D32_SFLOAT_S8_UINT,
    //       depth_load=LOAD, depthCompareOp=VK_COMPARE_OP_EQUAL, depthWriteEnable=VK_FALSE).
    //       Both passes must scale identically to (0..320, 0..180) so VK_COMPARE_OP_EQUAL passes
    //       across the entire scene without missing geometry or depth mismatch artifacts.
    //   (b) No camera_ubo and no 2D motion vectors (camera_quality="missing"): libbine_upscaler.so
    //       executes its spatial compute upscale and returns EXECUTED (or, when plugin_mode=observe,
    //       drs_viewport's safety vkCmdBlitImage fallback scales the scene to full 640x360),
    //       beating bilinear PSNR, keeping 1-pixel UI lines 1:1 exact, with 0 VUID.
    //   (c) Cross-CB: 3D DRS scene (Z-prepass + HDR pass + post-FX) in cb1, ui_2d + post-UI pass in
    //       cb2 -> pre-UI upscale executes once before ui_2d in cb2, and post-UI passes never
    //       re-enter DRS or re-trigger before_ui_2d. Also verifies an oversized 1280x720 pass on
    //       the 640x360 swapchain is rejected from DRS and never pollutes display_extent.
    //   (d) shader_frames=2:2 over 4 presented frames -> frame_contract lines are emitted only for
    //       frames 2 and 3.
    //   (e) Creating multiple pipelines sharing the same postfx_frag VkShaderModule reuses the
    //       cached patched VkShaderModule and increments drs_patched_shaders only once.
    constexpr uint32_t kOversizedW = 1280;
    constexpr uint32_t kOversizedH = 720;

    const VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr,
                                     "bine-drs-metaphor", 1, nullptr, 0, VK_API_VERSION_1_3};
    const char* inst_exts[] = {VK_KHR_SURFACE_EXTENSION_NAME, "VK_EXT_headless_surface"};
    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app_info;
    instance_info.enabledExtensionCount = 2;
    instance_info.ppEnabledExtensionNames = inst_exts;

    std::vector<const char*> enabled_layers;
    if (const char* val = std::getenv("BINE_ENABLE_VALIDATION");
        val != nullptr && std::strcmp(val, "1") == 0) {
        enabled_layers.push_back("VK_LAYER_KHRONOS_validation");
    }
    if (!enabled_layers.empty()) {
        instance_info.enabledLayerCount = static_cast<uint32_t>(enabled_layers.size());
        instance_info.ppEnabledLayerNames = enabled_layers.data();
    }

    VkInstance instance = VK_NULL_HANDLE;
    VkResult res = vkCreateInstance(&instance_info, nullptr, &instance);
    if (res != VK_SUCCESS) {
        return Fail("metaphor vkCreateInstance", res);
    }

    auto create_headless = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(
        vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT"));
    if (create_headless == nullptr) {
        return Fail("vkCreateHeadlessSurfaceEXT missing", VK_ERROR_EXTENSION_NOT_PRESENT);
    }
    VkHeadlessSurfaceCreateInfoEXT surface_info{};
    surface_info.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    res = create_headless(instance, &surface_info, nullptr, &surface);
    if (res != VK_SUCCESS) {
        return Fail("metaphor vkCreateHeadlessSurfaceEXT", res);
    }

    uint32_t physical_count = 0;
    vkEnumeratePhysicalDevices(instance, &physical_count, nullptr);
    std::vector<VkPhysicalDevice> physicals(physical_count);
    vkEnumeratePhysicalDevices(instance, &physical_count, physicals.data());
    VkPhysicalDevice physical = physicals[0];
    for (VkPhysicalDevice candidate : physicals) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(candidate, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            physical = candidate;
            break;
        }
    }

    VkPhysicalDeviceVulkan13Features v13_query{};
    v13_query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceFeatures2 features2{};
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features2.pNext = &v13_query;
    vkGetPhysicalDeviceFeatures2(physical, &features2);

    VkPhysicalDeviceVulkan13Features v13_enable{};
    v13_enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    v13_enable.dynamicRendering = v13_query.dynamicRendering;
    v13_enable.synchronization2 = v13_query.synchronization2;
    v13_enable.subgroupSizeControl = v13_query.subgroupSizeControl;

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = 0;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    const char* dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.pNext = &v13_enable;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    device_info.enabledExtensionCount = 1;
    device_info.ppEnabledExtensionNames = dev_exts;

    VkDevice device = VK_NULL_HANDLE;
    res = vkCreateDevice(physical, &device_info, nullptr, &device);
    if (res != VK_SUCCESS) {
        return Fail("metaphor vkCreateDevice", res);
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, 0, 0, &queue);

    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps);
    VkSwapchainCreateInfoKHR sc_info{};
    sc_info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sc_info.surface = surface;
    sc_info.minImageCount = caps.minImageCount > 0 ? caps.minImageCount : 4;
    sc_info.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
    sc_info.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sc_info.imageExtent = {kDisplayWidth, kDisplayHeight};
    sc_info.imageArrayLayers = 1;
    sc_info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    sc_info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sc_info.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sc_info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sc_info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sc_info.clipped = VK_TRUE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    res = vkCreateSwapchainKHR(device, &sc_info, nullptr, &swapchain);
    if (res != VK_SUCCESS) {
        return Fail("metaphor vkCreateSwapchainKHR", res);
    }
    uint32_t sc_count = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, nullptr);
    std::vector<VkImage> sc_images(sc_count);
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, sc_images.data());

    Image oversized_color = CreateImage2D(
        device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kOversizedW, kOversizedH,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        false);
    Image scene_color = CreateImage2D(
        device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kDisplayWidth, kDisplayHeight,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        false);
    Image scene_depth = CreateImage2D(
        device, physical, VK_FORMAT_D32_SFLOAT_S8_UINT, kDisplayWidth, kDisplayHeight,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        true);
    Image postfx_color = CreateImage2D(
        device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kDisplayWidth, kDisplayHeight,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        false);
    Image present = CreateImage2D(
        device, physical, VK_FORMAT_B8G8R8A8_UNORM, kDisplayWidth, kDisplayHeight,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        false);
    Image ground_truth = CreateImage2D(
        device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kDisplayWidth, kDisplayHeight,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        false);
    Image lut_3d = CreateImage3D(
        device, physical, VK_FORMAT_R8G8B8A8_UNORM, 4, 4, 4,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    Image shadow_map = CreateImage2D(
        device, physical, VK_FORMAT_D32_SFLOAT, 64, 64,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, true);

    VkBuffer init_buffer = VK_NULL_HANDLE;
    VkDeviceMemory init_memory = VK_NULL_HANDLE;
    {
        const VkDeviceSize lut_bytes = 4 * 4 * 4 * 4;
        const VkDeviceSize shadow_bytes = 64 * 64 * sizeof(float);
        VkBufferCreateInfo binfo{};
        binfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        binfo.size = lut_bytes + shadow_bytes;
        binfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        vkCreateBuffer(device, &binfo, nullptr, &init_buffer);
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, init_buffer, &req);
        VkMemoryAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = MemoryType(physical, req.memoryTypeBits,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(device, &alloc, nullptr, &init_memory);
        vkBindBufferMemory(device, init_buffer, init_memory, 0);
        void* mapped = nullptr;
        vkMapMemory(device, init_memory, 0, VK_WHOLE_SIZE, 0, &mapped);
        auto* lut_ptr = static_cast<unsigned char*>(mapped);
        for (uint32_t z = 0; z < 4; ++z) {
            for (uint32_t y = 0; y < 4; ++y) {
                for (uint32_t x = 0; x < 4; ++x) {
                    const bool upper = (x >= 2 && y >= 2 && z >= 2);
                    const size_t idx = ((z * 4 + y) * 4 + x) * 4;
                    lut_ptr[idx + 0] = upper ? 255 : 0;
                    lut_ptr[idx + 1] = upper ? 255 : 0;
                    lut_ptr[idx + 2] = upper ? 255 : 0;
                    lut_ptr[idx + 3] = 255;
                }
            }
        }
        auto* sh_ptr = reinterpret_cast<float*>(lut_ptr + lut_bytes);
        for (uint32_t y = 0; y < 64; ++y) {
            for (uint32_t x = 0; x < 64; ++x) {
                sh_ptr[y * 64 + x] = (x >= 32 && y >= 32) ? 1.0f : 0.0f;
            }
        }
        vkUnmapMemory(device, init_memory);
    }

    // Zero-filled UBO (no valid view/projection matrices -> camera_quality="missing") so binding 5
    // is valid for VVL while testing the spatial compute upscale path without camera matrices.
    const VkDeviceSize zero_ubo_size = 256;
    VkBuffer zero_ubo_buffer = VK_NULL_HANDLE;
    VkDeviceMemory zero_ubo_memory = VK_NULL_HANDLE;
    {
        VkBufferCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size = zero_ubo_size;
        info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        vkCreateBuffer(device, &info, nullptr, &zero_ubo_buffer);
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, zero_ubo_buffer, &req);
        VkMemoryAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = MemoryType(physical, req.memoryTypeBits,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(device, &alloc, nullptr, &zero_ubo_memory);
        vkBindBufferMemory(device, zero_ubo_buffer, zero_ubo_memory, 0);
        void* mapped = nullptr;
        vkMapMemory(device, zero_ubo_memory, 0, VK_WHOLE_SIZE, 0, &mapped);
        std::memset(mapped, 0, zero_ubo_size);
        vkUnmapMemory(device, zero_ubo_memory);
    }

    VkShaderModule scene_vert = CreateModule(device, ReadSpirv(vert_path));
    VkShaderModule scene_frag = CreateModule(device, ReadSpirv(scene_frag_path));
    VkShaderModule postfx_frag = CreateModule(device, ReadSpirv(postfx_frag_path));
    VkShaderModule ui_frag = CreateModule(device, ReadSpirv(ui_frag_path));

    const VkDescriptorSetLayoutBinding scene_ubo_bind{
        5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo scene_dsl_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_ubo_bind};
    VkDescriptorSetLayout scene_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &scene_dsl_info, nullptr, &scene_dsl);

    const VkDescriptorSetLayoutBinding postfx_binds[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo postfx_dsl_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, postfx_binds};
    VkDescriptorSetLayout postfx_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &postfx_dsl_info, nullptr, &postfx_dsl);

    const VkDescriptorSetLayoutBinding ui_bind{
        0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo ui_dsl_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &ui_bind};
    VkDescriptorSetLayout ui_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &ui_dsl_info, nullptr, &ui_dsl);

    const VkPushConstantRange scene_push_range{
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo scene_pl_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_dsl, 1,
        &scene_push_range};
    VkPipelineLayout scene_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &scene_pl_info, nullptr, &scene_pl);

    VkPipelineLayoutCreateInfo postfx_pl_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &postfx_dsl, 0, nullptr};
    VkPipelineLayout postfx_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &postfx_pl_info, nullptr, &postfx_pl);

    const VkPushConstantRange ui_push_range{
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
    VkPipelineLayoutCreateInfo ui_pl_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &ui_dsl, 1, &ui_push_range};
    VkPipelineLayout ui_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &ui_pl_info, nullptr, &ui_pl);

    const auto create_dyn_pipe = [&](VkPipelineLayout layout, VkShaderModule frag,
                                     VkFormat color_fmt, VkFormat depth_fmt, bool depth_test,
                                     bool depth_write, VkCompareOp depth_op, bool blend_en,
                                     bool dynamic_vp_sc = true) {
        VkPipelineShaderStageCreateInfo stages[2] = {
            Stage(VK_SHADER_STAGE_VERTEX_BIT, scene_vert),
            Stage(VK_SHADER_STAGE_FRAGMENT_BIT, frag),
        };
        VkPipelineVertexInputStateCreateInfo vertex_input{};
        vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        VkPipelineInputAssemblyStateCreateInfo assembly{};
        assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        const VkViewport static_vp{0.0f, 0.0f, static_cast<float>(kDisplayWidth),
                                   static_cast<float>(kDisplayHeight), 0.0f, 1.0f};
        const VkRect2D static_sc{{0, 0}, {kDisplayWidth, kDisplayHeight}};
        VkPipelineViewportStateCreateInfo vp_state{};
        vp_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp_state.viewportCount = 1;
        vp_state.pViewports = &static_vp;
        vp_state.scissorCount = 1;
        vp_state.pScissors = &static_sc;
        VkPipelineRasterizationStateCreateInfo raster{};
        raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo multisample{};
        multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo depth{};
        depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        depth.depthTestEnable = depth_test ? VK_TRUE : VK_FALSE;
        depth.depthWriteEnable = depth_write ? VK_TRUE : VK_FALSE;
        depth.depthCompareOp = depth_op;
        VkPipelineColorBlendAttachmentState blend{};
        blend.blendEnable = blend_en ? VK_TRUE : VK_FALSE;
        blend.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        blend.colorBlendOp = VK_BLEND_OP_ADD;
        blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        blend.alphaBlendOp = VK_BLEND_OP_ADD;
        blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                               VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo blend_state{};
        blend_state.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        blend_state.attachmentCount = color_fmt != VK_FORMAT_UNDEFINED ? 1u : 0u;
        blend_state.pAttachments = color_fmt != VK_FORMAT_UNDEFINED ? &blend : nullptr;
        const VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn_info{};
        dyn_info.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn_info.dynamicStateCount = dynamic_vp_sc ? 2u : 0u;
        dyn_info.pDynamicStates = dyn_info.dynamicStateCount != 0u ? dyn_states : nullptr;

        VkPipelineRenderingCreateInfo rendering_info{};
        rendering_info.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rendering_info.colorAttachmentCount = color_fmt != VK_FORMAT_UNDEFINED ? 1u : 0u;
        rendering_info.pColorAttachmentFormats =
            color_fmt != VK_FORMAT_UNDEFINED ? &color_fmt : nullptr;
        rendering_info.depthAttachmentFormat = depth_fmt;
        if (depth_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT || depth_fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
            rendering_info.stencilAttachmentFormat = depth_fmt;
        }

        VkGraphicsPipelineCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        info.pNext = &rendering_info;
        info.stageCount = 2;
        info.pStages = stages;
        info.pVertexInputState = &vertex_input;
        info.pInputAssemblyState = &assembly;
        info.pViewportState = &vp_state;
        info.pRasterizationState = &raster;
        info.pMultisampleState = &multisample;
        info.pDepthStencilState = &depth;
        info.pColorBlendState = &blend_state;
        info.pDynamicState = &dyn_info;
        info.layout = layout;
        VkPipeline pipe = VK_NULL_HANDLE;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipe);
        return pipe;
    };

    // Depth-only Z-prepass pipeline (colorAttachmentCount = 0, depthWrite = true, LESS_OR_EQUAL)
    // with STATIC pViewports/pScissors: the layer must build drs_viewport_only with scaled static
    // viewport/scissor plus VK_DYNAMIC_STATE_VIEWPORT/SCISSOR for the clone.
    VkPipeline zprepass_pipe =
        create_dyn_pipe(scene_pl, scene_frag, VK_FORMAT_UNDEFINED, VK_FORMAT_D32_SFLOAT_S8_UINT,
                        true, true, VK_COMPARE_OP_LESS_OR_EQUAL, false, false);
    // HDR color+depth pipeline (depth_load = LOAD, depthWrite = false, VK_COMPARE_OP_EQUAL!).
    VkPipeline hdr_equal_pipe = create_dyn_pipe(
        scene_pl, scene_frag, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT_S8_UINT, true,
        false, VK_COMPARE_OP_EQUAL, false);
    // Three post-FX pipelines sharing the exact same `postfx_frag` VkShaderModule (tests Fix 5
    // module cache: drs_patched_shaders must be 1, not 3!).
    VkPipeline postfx_pipe1 =
        create_dyn_pipe(postfx_pl, postfx_frag, VK_FORMAT_R16G16B16A16_SFLOAT,
                        VK_FORMAT_UNDEFINED, false, false, VK_COMPARE_OP_ALWAYS, false);
    VkPipeline postfx_pipe2 =
        create_dyn_pipe(postfx_pl, postfx_frag, VK_FORMAT_R16G16B16A16_SFLOAT,
                        VK_FORMAT_UNDEFINED, false, false, VK_COMPARE_OP_ALWAYS, false);
    VkPipeline postfx_pipe3 =
        create_dyn_pipe(postfx_pl, postfx_frag, VK_FORMAT_R16G16B16A16_SFLOAT,
                        VK_FORMAT_UNDEFINED, false, false, VK_COMPARE_OP_ALWAYS, true);
    VkPipeline ui_pipe = create_dyn_pipe(ui_pl, ui_frag, VK_FORMAT_B8G8R8A8_UNORM,
                                         VK_FORMAT_UNDEFINED, false, false, VK_COMPARE_OP_ALWAYS,
                                         true);
    VkPipeline gt_pipe = create_dyn_pipe(scene_pl, scene_frag, VK_FORMAT_R16G16B16A16_SFLOAT,
                                         VK_FORMAT_UNDEFINED, false, false, VK_COMPARE_OP_ALWAYS,
                                         false);
    if (zprepass_pipe == VK_NULL_HANDLE || hdr_equal_pipe == VK_NULL_HANDLE ||
        postfx_pipe1 == VK_NULL_HANDLE || postfx_pipe2 == VK_NULL_HANDLE ||
        postfx_pipe3 == VK_NULL_HANDLE || ui_pipe == VK_NULL_HANDLE || gt_pipe == VK_NULL_HANDLE) {
        return Fail("metaphor pipeline creation", VK_ERROR_INITIALIZATION_FAILED);
    }

    VkSamplerCreateInfo sampler_info{
        VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0, VK_FILTER_LINEAR, VK_FILTER_LINEAR,
        VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 0.0f,
        VK_FALSE, 1.0f, VK_FALSE, VK_COMPARE_OP_NEVER, 0.0f, 0.0f,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, VK_FALSE};
    VkSampler sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &sampler_info, nullptr, &sampler);

    VkSamplerCreateInfo shadow_sampler_info = sampler_info;
    shadow_sampler_info.magFilter = VK_FILTER_NEAREST;
    shadow_sampler_info.minFilter = VK_FILTER_NEAREST;
    shadow_sampler_info.compareEnable = VK_TRUE;
    shadow_sampler_info.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkSampler shadow_sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &shadow_sampler_info, nullptr, &shadow_sampler);

    const VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4},
    };
    VkDescriptorPoolCreateInfo dp_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 8, 2, pool_sizes};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &dp_info, nullptr, &dp);

    const VkDescriptorSetLayout layouts[3] = {scene_dsl, postfx_dsl, ui_dsl};
    VkDescriptorSet sets[3] = {};
    VkDescriptorSetAllocateInfo ds_alloc{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 3, layouts};
    vkAllocateDescriptorSets(device, &ds_alloc, sets);

    const VkDescriptorBufferInfo zero_buf_info{zero_ubo_buffer, 0, zero_ubo_size};
    const VkDescriptorImageInfo scene_img{sampler, scene_color.view,
                                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo lut_img{sampler, lut_3d.view,
                                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo shadow_img{shadow_sampler, shadow_map.view,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo postfx_img{sampler, postfx_color.view,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    VkWriteDescriptorSet writes[5]{};
    for (int i = 0; i < 5; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].descriptorCount = 1;
    }
    writes[0].dstSet = sets[0];
    writes[0].dstBinding = 5;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[0].pBufferInfo = &zero_buf_info;

    writes[1].dstSet = sets[1];
    writes[1].dstBinding = 0;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].pImageInfo = &scene_img;

    writes[2].dstSet = sets[1];
    writes[2].dstBinding = 1;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[2].pImageInfo = &lut_img;

    writes[3].dstSet = sets[1];
    writes[3].dstBinding = 2;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[3].pImageInfo = &shadow_img;

    writes[4].dstSet = sets[2];
    writes[4].dstBinding = 0;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[4].pImageInfo = &postfx_img;
    vkUpdateDescriptorSets(device, 5, writes, 0, nullptr);

    VkCommandPoolCreateInfo cp_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0};
    VkCommandPool cp = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &cp_info, nullptr, &cp);
    VkCommandBuffer cmds[2] = {};
    VkCommandBufferAllocateInfo cb_alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                         cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 2};
    vkAllocateCommandBuffers(device, &cb_alloc, cmds);

    VkFence acq_fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    vkCreateFence(device, &fence_info, nullptr, &acq_fence);

    VkCommandBufferBeginInfo begin_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0,
                                        nullptr};

    // Present 4 frames: each frame splits 3D scene (Z-prepass + HDR depth_load=LOAD + post-FX +
    // oversized 1280x720 non-DRS pass) in cmds[0] (cb1) and ui_2d + post-UI ground-truth in
    // cmds[1] (cb2).
    for (uint32_t frame = 0; frame < 4; ++frame) {
        uint32_t sc_idx = 0;
        vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, VK_NULL_HANDLE, acq_fence, &sc_idx);
        vkWaitForFences(device, 1, &acq_fence, VK_TRUE, UINT64_MAX);
        vkResetFences(device, 1, &acq_fence);

        const float time = 0.4f + 0.1f * static_cast<float>(frame);
        const float push_low[8] = {time, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const float push_gt[8] = {time, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        // Begin BOTH cb1 and cb2 up front before cb1 records any 3D scene pass!
        vkResetCommandBuffer(cmds[0], 0);
        vkResetCommandBuffer(cmds[1], 0);
        vkBeginCommandBuffer(cmds[0], &begin_info);
        vkBeginCommandBuffer(cmds[1], &begin_info);

        if (frame == 0) {
            Barrier(cmds[0],
                    {ImageBarrier(lut_3d.image, lut_3d.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                     ImageBarrier(shadow_map.image, shadow_map.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)});
            VkBufferImageCopy lut_copy{};
            lut_copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            lut_copy.imageExtent = {4, 4, 4};
            vkCmdCopyBufferToImage(cmds[0], init_buffer, lut_3d.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &lut_copy);
            VkBufferImageCopy sh_copy{};
            sh_copy.bufferOffset = 4 * 4 * 4 * 4;
            sh_copy.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
            sh_copy.imageExtent = {64, 64, 1};
            vkCmdCopyBufferToImage(cmds[0], init_buffer, shadow_map.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &sh_copy);
            Barrier(cmds[0],
                    {ImageBarrier(lut_3d.image, lut_3d.format,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                     ImageBarrier(shadow_map.image, shadow_map.format,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
        }

        // Clear oversized_color, scene_color and postfx_color to {0, 0, 0, 0}.
        Barrier(cmds[0],
                {ImageBarrier(oversized_color.image, oversized_color.format,
                              VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                 ImageBarrier(scene_color.image, scene_color.format, VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                 ImageBarrier(postfx_color.image, postfx_color.format, VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)});
        const VkClearColorValue zero_clear{{0.0f, 0.0f, 0.0f, 0.0f}};
        const VkImageSubresourceRange color_range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmds[0], oversized_color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             &zero_clear, 1, &color_range);
        vkCmdClearColorImage(cmds[0], scene_color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             &zero_clear, 1, &color_range);
        vkCmdClearColorImage(cmds[0], postfx_color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             &zero_clear, 1, &color_range);

        // Pass 0 in cb1: Oversized 1280x720 (> 640x360 swapchain) pass; must be rejected from DRS.
        Barrier(cmds[0], {ImageBarrier(oversized_color.image, oversized_color.format,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
        {
            VkRenderingAttachmentInfo col_att{};
            col_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            col_att.imageView = oversized_color.view;
            col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            col_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo rinfo{};
            rinfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            rinfo.renderArea = {{0, 0}, {kOversizedW, kOversizedH}};
            rinfo.layerCount = 1;
            rinfo.colorAttachmentCount = 1;
            rinfo.pColorAttachments = &col_att;
            vkCmdBeginRendering(cmds[0], &rinfo);
            vkCmdBindPipeline(cmds[0], VK_PIPELINE_BIND_POINT_GRAPHICS, gt_pipe);
            vkCmdBindDescriptorSets(cmds[0], VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1,
                                    &sets[0], 0, nullptr);
            const VkViewport over_vp{0.0f, 0.0f, static_cast<float>(kOversizedW),
                                     static_cast<float>(kOversizedH), 0.0f, 1.0f};
            const VkRect2D over_sc{{0, 0}, {kOversizedW, kOversizedH}};
            vkCmdSetViewport(cmds[0], 0, 1, &over_vp);
            vkCmdSetScissor(cmds[0], 0, 1, &over_sc);
            vkCmdPushConstants(cmds[0], scene_pl,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(push_gt), push_gt);
            vkCmdDraw(cmds[0], 3, 1, 0, 0);
            vkCmdEndRendering(cmds[0]);
        }

        // Pass 1a in cb1: Depth-only Z-prepass (colorAttachmentCount = 0, D32_SFLOAT_S8_UINT,
        // depth_load = CLEAR). Must scale to (0..320, 0..180)!
        Barrier(cmds[0], {ImageBarrier(scene_depth.image, scene_depth.format,
                                       VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
        {
            VkRenderingAttachmentInfo dep_att{};
            dep_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            dep_att.imageView = scene_depth.view;
            dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            dep_att.clearValue.depthStencil = {1.0f, 0};

            VkRenderingInfo rinfo{};
            rinfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            rinfo.renderArea = {{0, 0}, {kDisplayWidth, kDisplayHeight}};
            rinfo.layerCount = 1;
            rinfo.colorAttachmentCount = 0;
            rinfo.pColorAttachments = nullptr;
            rinfo.pDepthAttachment = &dep_att;
            rinfo.pStencilAttachment = &dep_att;
            vkCmdBeginRendering(cmds[0], &rinfo);
            vkCmdBindPipeline(cmds[0], VK_PIPELINE_BIND_POINT_GRAPHICS, zprepass_pipe);
            vkCmdBindDescriptorSets(cmds[0], VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1,
                                    &sets[0], 0, nullptr);
            // Static viewport/scissor pipeline: a real application must not call
            // vkCmdSetViewport/vkCmdSetScissor (VUID-vkCmdDraw-None-08608). The layer has to
            // bind its drs_viewport_only clone, which adds VK_DYNAMIC_STATE_VIEWPORT/SCISSOR and
            // sets the scaled static 320x180 viewport itself.
            vkCmdPushConstants(cmds[0], scene_pl,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(push_low), push_low);
            vkCmdDraw(cmds[0], 3, 1, 0, 0);
            vkCmdEndRendering(cmds[0]);
        }

        // Pass 1b in cb1: HDR color+depth pass with depth_load = LOAD and VK_COMPARE_OP_EQUAL!
        // Succeeds only if Pass 1a (depth-only Z-prepass) and Pass 1b scaled 1:1 identically.
        Barrier(cmds[0], {ImageBarrier(scene_color.image, scene_color.format,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                          ImageBarrier(scene_depth.image, scene_depth.format,
                                       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
        {
            VkRenderingAttachmentInfo col_att{};
            col_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            col_att.imageView = scene_color.view;
            col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            col_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

            VkRenderingAttachmentInfo dep_att{};
            dep_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            dep_att.imageView = scene_depth.view;
            dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

            VkRenderingInfo rinfo{};
            rinfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            rinfo.renderArea = {{0, 0}, {kDisplayWidth, kDisplayHeight}};
            rinfo.layerCount = 1;
            rinfo.colorAttachmentCount = 1;
            rinfo.pColorAttachments = &col_att;
            rinfo.pDepthAttachment = &dep_att;
            rinfo.pStencilAttachment = &dep_att;
            vkCmdBeginRendering(cmds[0], &rinfo);
            vkCmdBindPipeline(cmds[0], VK_PIPELINE_BIND_POINT_GRAPHICS, hdr_equal_pipe);
            vkCmdBindDescriptorSets(cmds[0], VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1,
                                    &sets[0], 0, nullptr);
            const VkViewport full_vp{0.0f, 0.0f, static_cast<float>(kDisplayWidth),
                                     static_cast<float>(kDisplayHeight), 0.0f, 1.0f};
            const VkRect2D full_sc{{0, 0}, {kDisplayWidth, kDisplayHeight}};
            vkCmdSetViewport(cmds[0], 0, 1, &full_vp);
            vkCmdSetScissor(cmds[0], 0, 1, &full_sc);
            vkCmdPushConstants(cmds[0], scene_pl,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(push_low), push_low);
            vkCmdDraw(cmds[0], 3, 1, 0, 0);
            vkCmdEndRendering(cmds[0]);
        }

        // Pass 2 in cb1: Post-FX sampling pass on postfx_color.
        Barrier(cmds[0], {ImageBarrier(scene_color.image, scene_color.format,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                          ImageBarrier(scene_depth.image, scene_depth.format,
                                       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                          ImageBarrier(postfx_color.image, postfx_color.format,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
        {
            VkRenderingAttachmentInfo col_att{};
            col_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            col_att.imageView = postfx_color.view;
            col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            col_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

            VkRenderingInfo rinfo{};
            rinfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            rinfo.renderArea = {{0, 0}, {kDisplayWidth, kDisplayHeight}};
            rinfo.layerCount = 1;
            rinfo.colorAttachmentCount = 1;
            rinfo.pColorAttachments = &col_att;
            vkCmdBeginRendering(cmds[0], &rinfo);
            vkCmdBindPipeline(cmds[0], VK_PIPELINE_BIND_POINT_GRAPHICS,
                              (frame % 2 == 0) ? postfx_pipe1 : postfx_pipe2);
            vkCmdBindDescriptorSets(cmds[0], VK_PIPELINE_BIND_POINT_GRAPHICS, postfx_pl, 0, 1,
                                    &sets[1], 0, nullptr);
            const VkViewport full_vp{0.0f, 0.0f, static_cast<float>(kDisplayWidth),
                                     static_cast<float>(kDisplayHeight), 0.0f, 1.0f};
            const VkRect2D full_sc{{0, 0}, {kDisplayWidth, kDisplayHeight}};
            vkCmdSetViewport(cmds[0], 0, 1, &full_vp);
            vkCmdSetScissor(cmds[0], 0, 1, &full_sc);
            vkCmdDraw(cmds[0], 3, 1, 0, 0);
            vkCmdEndRendering(cmds[0]);
        }
        Barrier(cmds[0], {ImageBarrier(postfx_color.image, postfx_color.format,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
        vkEndCommandBuffer(cmds[0]);

        // Pass 3 in cb2 (cmds[1]): ui_2d pass in a DIFFERENT VkCommandBuffer of the same frame!
        // Must pick up postfx_color + scene_depth from cb1 and execute pre-UI upscaler once.
        Barrier(cmds[1], {ImageBarrier(present.image, present.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
        {
            VkRenderingAttachmentInfo col_att{};
            col_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            col_att.imageView = present.view;
            col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            col_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            col_att.clearValue.color = {{0.0f, 0.0f, 0.0f, 1.0f}};

            VkRenderingInfo rinfo{};
            rinfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            rinfo.renderArea = {{0, 0}, {kDisplayWidth, kDisplayHeight}};
            rinfo.layerCount = 1;
            rinfo.colorAttachmentCount = 1;
            rinfo.pColorAttachments = &col_att;
            vkCmdBeginRendering(cmds[1], &rinfo);
            vkCmdBindPipeline(cmds[1], VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
            vkCmdBindDescriptorSets(cmds[1], VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pl, 0, 1, &sets[2],
                                    0, nullptr);
            const VkViewport full_vp{0.0f, 0.0f, static_cast<float>(kDisplayWidth),
                                     static_cast<float>(kDisplayHeight), 0.0f, 1.0f};
            const VkRect2D full_sc{{0, 0}, {kDisplayWidth, kDisplayHeight}};
            vkCmdSetViewport(cmds[1], 0, 1, &full_vp);
            vkCmdSetScissor(cmds[1], 0, 1, &full_sc);
            const float hud[4] = {kHudX, kHudY, kHudW, kHudH};
            vkCmdPushConstants(cmds[1], ui_pl,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(hud), hud);
            vkCmdDraw(cmds[1], 3, 1, 0, 0);
            vkCmdEndRendering(cmds[1]);
        }

        // Pass 4 in cb2 (cmds[1]): Post-UI ground-truth pass at 640x360. Because pre-UI upscale
        // already executed in this frame, DRS must stay OFF (1:1 640x360) and before_ui_2d must
        // not re-trigger.
        Barrier(cmds[1], {ImageBarrier(ground_truth.image, ground_truth.format,
                                       VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                          ImageBarrier(sc_images[sc_idx], VK_FORMAT_B8G8R8A8_UNORM,
                                       VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)});
        {
            VkRenderingAttachmentInfo col_att{};
            col_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            col_att.imageView = ground_truth.view;
            col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            col_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            col_att.clearValue.color = {{0.0f, 0.0f, 0.0f, 1.0f}};

            VkRenderingInfo rinfo{};
            rinfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            rinfo.renderArea = {{0, 0}, {kDisplayWidth, kDisplayHeight}};
            rinfo.layerCount = 1;
            rinfo.colorAttachmentCount = 1;
            rinfo.pColorAttachments = &col_att;
            vkCmdBeginRendering(cmds[1], &rinfo);
            vkCmdBindPipeline(cmds[1], VK_PIPELINE_BIND_POINT_GRAPHICS, gt_pipe);
            vkCmdBindDescriptorSets(cmds[1], VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1,
                                    &sets[0], 0, nullptr);
            const VkViewport full_vp{0.0f, 0.0f, static_cast<float>(kDisplayWidth),
                                     static_cast<float>(kDisplayHeight), 0.0f, 1.0f};
            const VkRect2D full_sc{{0, 0}, {kDisplayWidth, kDisplayHeight}};
            vkCmdSetViewport(cmds[1], 0, 1, &full_vp);
            vkCmdSetScissor(cmds[1], 0, 1, &full_sc);
            vkCmdPushConstants(cmds[1], scene_pl,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(push_gt), push_gt);
            vkCmdDraw(cmds[1], 3, 1, 0, 0);
            vkCmdEndRendering(cmds[1]);
        }
        vkEndCommandBuffer(cmds[1]);

        VkSubmitInfo sub{};
        sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sub.commandBufferCount = 2;
        sub.pCommandBuffers = cmds;
        res = vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE);
        if (res != VK_SUCCESS) {
            return Fail("metaphor vkQueueSubmit", res);
        }
        vkQueueWaitIdle(queue);

        VkPresentInfoKHR pres{};
        pres.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pres.swapchainCount = 1;
        pres.pSwapchains = &swapchain;
        pres.pImageIndices = &sc_idx;
        vkQueuePresentKHR(queue, &pres);
        vkQueueWaitIdle(queue);
    }

    const auto read_img = [&](const Image& image, VkImageLayout current, ImageData* out) {
        VkBufferCreateInfo buffer_info{};
        buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buffer_info.size = static_cast<VkDeviceSize>(image.width) * image.height *
                           (image.format == VK_FORMAT_B8G8R8A8_UNORM ? 4u : 8u);
        buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer buffer = VK_NULL_HANDLE;
        vkCreateBuffer(device, &buffer_info, nullptr, &buffer);
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, buffer, &req);
        VkMemoryAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = MemoryType(physical, req.memoryTypeBits,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkDeviceMemory memory = VK_NULL_HANDLE;
        vkAllocateMemory(device, &alloc, nullptr, &memory);
        vkBindBufferMemory(device, buffer, memory, 0);
        vkResetCommandBuffer(cmds[0], 0);
        vkBeginCommandBuffer(cmds[0], &begin_info);
        Barrier(cmds[0], {ImageBarrier(image.image, image.format, current,
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)});
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {image.width, image.height, 1};
        vkCmdCopyImageToBuffer(cmds[0], image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer,
                               1, &copy);
        Barrier(cmds[0], {ImageBarrier(image.image, image.format,
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, current)});
        vkEndCommandBuffer(cmds[0]);
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmds[0];
        vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        void* mapped = nullptr;
        vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapped);
        out->width = image.width;
        out->height = image.height;
        const size_t pixels = static_cast<size_t>(image.width) * image.height;
        if (image.format == VK_FORMAT_B8G8R8A8_UNORM) {
            out->bytes.resize(pixels * 4);
            std::memcpy(out->bytes.data(), mapped, out->bytes.size());
        } else {
            out->rgba.resize(pixels * 4);
            const auto* half = static_cast<const uint16_t*>(mapped);
            for (size_t i = 0; i < pixels; ++i) {
                for (uint32_t c = 0; c < 4; ++c) {
                    out->rgba[i * 4 + c] = HalfToFloat(half[i * 4 + c]);
                }
            }
        }
        vkUnmapMemory(device, memory);
        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, memory, nullptr);
    };

    ImageData oversized_data;
    ImageData scene_data;
    ImageData upscaled_data;
    ImageData truth_data;
    ImageData present_data;
    read_img(oversized_color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, &oversized_data);
    read_img(scene_color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, &scene_data);
    read_img(postfx_color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, &upscaled_data);
    read_img(ground_truth, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, &truth_data);
    read_img(present, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, &present_data);

    // 1. Oversized 1280x720 pass must NOT have been compressed by DRS: bottom-right quadrant
    //    (960, 540) must have rendered pixels.
    const size_t over_br = (static_cast<size_t>(540) * kOversizedW + 960) * 4;
    const bool oversized_ok =
        (oversized_data.rgba[over_br + 0] + oversized_data.rgba[over_br + 1] +
         oversized_data.rgba[over_br + 2]) > 0.05f &&
        std::fabs(oversized_data.rgba[over_br + 3] - 1.0f) < 1e-2f;

    // 2. Z-prepass + HDR VK_COMPARE_OP_EQUAL pass must have rendered every pixel in (0..320,0..180)
    //    and left (x >= 320 || y >= 180) untouched 0.
    bool zprepass_equal_ok = true;
    for (uint32_t y = 0; y < kDisplayHeight; ++y) {
        for (uint32_t x = 0; x < kDisplayWidth; ++x) {
            const size_t idx = (static_cast<size_t>(y) * kDisplayWidth + x) * 4;
            const float r = scene_data.rgba[idx + 0];
            const float g = scene_data.rgba[idx + 1];
            const float b = scene_data.rgba[idx + 2];
            const float a = scene_data.rgba[idx + 3];
            if (x < kRenderWidth && y < kRenderHeight) {
                if (std::fabs(a - 1.0f) > 1e-2f || (r + g + b) < 0.02f) {
                    zprepass_equal_ok = false;
                }
            } else {
                if (r != 0.0f || g != 0.0f || b != 0.0f || a != 0.0f) {
                    zprepass_equal_ok = false;
                }
            }
        }
    }

    // 3. Spatial compute upscale PSNR vs CPU bilinear.
    const ImageData low_crop = CropSubregion(scene_data, kRenderWidth, kRenderHeight);
    const ImageData bilinear = Bilinear(low_crop, kDisplayWidth, kDisplayHeight);
    const double spatial_psnr = Psnr(upscaled_data, truth_data);
    const double bilinear_psnr = Psnr(bilinear, truth_data);

    // 4. 1-pixel UI lines and HUD in present (cb2).
    const auto is_exact_red = [&](uint32_t px, uint32_t py) {
        const size_t off = (static_cast<size_t>(py) * kDisplayWidth + px) * 4;
        const unsigned char* p = present_data.bytes.data() + off;
        return p[0] == 0 && p[1] == 0 && p[2] == 255 && p[3] == 255;
    };
    const uint32_t hud_cx = static_cast<uint32_t>((kHudX + kHudW * 0.5f) * kDisplayWidth);
    const uint32_t hud_cy = static_cast<uint32_t>((kHudY + kHudH * 0.5f) * kDisplayHeight);
    bool hud_ok = is_exact_red(hud_cx, hud_cy);
    bool ui_line_1px_ok = true;
    for (uint32_t y = 120; y < 300; ++y) {
        if (!is_exact_red(48, y) || is_exact_red(47, y) || is_exact_red(49, y)) {
            ui_line_1px_ok = false;
        }
    }
    for (uint32_t x = 120; x < 580; ++x) {
        if (!is_exact_red(x, 48) || is_exact_red(x, 47) || is_exact_red(x, 49)) {
            ui_line_1px_ok = false;
        }
    }

    vkDeviceWaitIdle(device);
    vkDestroyFence(device, acq_fence, nullptr);
    vkDestroyCommandPool(device, cp, nullptr);
    vkDestroyDescriptorPool(device, dp, nullptr);
    vkDestroySampler(device, sampler, nullptr);
    vkDestroySampler(device, shadow_sampler, nullptr);
    vkDestroyPipeline(device, zprepass_pipe, nullptr);
    vkDestroyPipeline(device, hdr_equal_pipe, nullptr);
    vkDestroyPipeline(device, postfx_pipe1, nullptr);
    vkDestroyPipeline(device, postfx_pipe2, nullptr);
    vkDestroyPipeline(device, postfx_pipe3, nullptr);
    vkDestroyPipeline(device, ui_pipe, nullptr);
    vkDestroyPipeline(device, gt_pipe, nullptr);
    vkDestroyPipelineLayout(device, scene_pl, nullptr);
    vkDestroyPipelineLayout(device, postfx_pl, nullptr);
    vkDestroyPipelineLayout(device, ui_pl, nullptr);
    vkDestroyDescriptorSetLayout(device, scene_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, postfx_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, ui_dsl, nullptr);
    vkDestroyShaderModule(device, scene_vert, nullptr);
    vkDestroyShaderModule(device, scene_frag, nullptr);
    vkDestroyShaderModule(device, postfx_frag, nullptr);
    vkDestroyShaderModule(device, ui_frag, nullptr);
    DestroyImage(device, &oversized_color);
    DestroyImage(device, &scene_color);
    DestroyImage(device, &scene_depth);
    DestroyImage(device, &postfx_color);
    DestroyImage(device, &present);
    DestroyImage(device, &ground_truth);
    DestroyImage(device, &lut_3d);
    DestroyImage(device, &shadow_map);
    vkDestroyBuffer(device, init_buffer, nullptr);
    vkFreeMemory(device, init_memory, nullptr);
    vkDestroyBuffer(device, zero_ubo_buffer, nullptr);
    vkFreeMemory(device, zero_ubo_memory, nullptr);
    vkDestroySwapchainKHR(device, swapchain, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);

    std::printf("drs_viewport metaphor: zprepass_equal=%s oversized_skip=%s hud=%s ui_1px_line=%s "
                "spatial_psnr=%.3f bilinear_psnr=%.3f\n",
                zprepass_equal_ok ? "ok" : "bad", oversized_ok ? "ok" : "bad",
                hud_ok ? "ok" : "bad", ui_line_1px_ok ? "ok" : "bad", spatial_psnr, bilinear_psnr);
    if (!zprepass_equal_ok || !oversized_ok || !hud_ok || !ui_line_1px_ok) {
        return 1;
    }
    return 0;
}

// Synthetic regression scenarios derived from the Neon Metaphor capture, without any game-specific
// code:
//   Frame 0 (multi-submit, DXVK-style): 3D scene + an SDR full-screen composite into an offscreen
//     target in submit 1 (pre-UI upscale fires there), then a second 3D pass of the SAME frame in
//     submit 2 before any swapchain pass. The second submit must not be mistaken for frame N+1:
//     the late pass must render at 1:1 display size (a reset would compress it into the top-left
//     quadrant) and before_ui_2d must fire exactly once per frame.
//   Frame 1 (MRT G-buffer + separate lighting/tonemap): the 4-colour + depth G-buffer is
//     compressed but must never become the in-place pre-UI source; the single-target tonemap pass
//     is the source and the boundary opens only before ui_2d (drs_passes == 2).
//   Frame 2 (half-resolution bloom + material alpha mask): 160x90 effect passes sample the
//     compressed scene. Only the DRS binding gets the UV scale: bloom at u=0.75 must see scene
//     content (an unscaled sample reads the cleared right half) and the alpha mask at u=0.75 must
//     stay in the opaque half of the atlas (a scaled mask would black out the pixel).
//   Frame 3 (blended no-depth-write pass mid-3D): a blended full-screen pass between two 3D passes
//     stays inside the compressed scene without opening a pre-UI boundary: all three passes are
//     compressed (drs_passes == 3) and ui_2d still gets one upscale and crisp 1-pixel lines.
//   Frame 4 (MRT after a single-target scene): the last scene target becomes a multi-attachment
//     G-buffer. The stale single-target colour must not be upscaled in place at the next UI
//     boundary: the boundary is skipped (logged once) and the earlier colour keeps its cleared
//     right/bottom half instead of being stretched to display size.
int RunSyntheticScenariosTest(const char* vert_path, const char* scene_frag_path,
                              const char* mrt_frag_path, const char* tonemap_frag_path,
                              const char* bloom_frag_path, const char* alpha_frag_path,
                              const char* blend2d_frag_path, const char* ui_frag_path) {
    const VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr,
                                     "bine-drs-synthetic", 1, nullptr, 0, VK_API_VERSION_1_3};
    const char* inst_exts[] = {VK_KHR_SURFACE_EXTENSION_NAME, "VK_EXT_headless_surface"};
    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app_info;
    instance_info.enabledExtensionCount = 2;
    instance_info.ppEnabledExtensionNames = inst_exts;

    std::vector<const char*> enabled_layers;
    if (const char* val = std::getenv("BINE_ENABLE_VALIDATION");
        val != nullptr && std::strcmp(val, "1") == 0) {
        enabled_layers.push_back("VK_LAYER_KHRONOS_validation");
    }
    if (!enabled_layers.empty()) {
        instance_info.enabledLayerCount = static_cast<uint32_t>(enabled_layers.size());
        instance_info.ppEnabledLayerNames = enabled_layers.data();
    }

    VkInstance instance = VK_NULL_HANDLE;
    VkResult res = vkCreateInstance(&instance_info, nullptr, &instance);
    if (res != VK_SUCCESS) {
        return Fail("synthetic vkCreateInstance", res);
    }

    auto create_headless = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(
        vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT"));
    if (create_headless == nullptr) {
        return Fail("vkCreateHeadlessSurfaceEXT missing", VK_ERROR_EXTENSION_NOT_PRESENT);
    }
    VkHeadlessSurfaceCreateInfoEXT surface_info{};
    surface_info.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    res = create_headless(instance, &surface_info, nullptr, &surface);
    if (res != VK_SUCCESS) {
        return Fail("synthetic vkCreateHeadlessSurfaceEXT", res);
    }

    uint32_t physical_count = 0;
    vkEnumeratePhysicalDevices(instance, &physical_count, nullptr);
    std::vector<VkPhysicalDevice> physicals(physical_count);
    vkEnumeratePhysicalDevices(instance, &physical_count, physicals.data());
    VkPhysicalDevice physical = physicals[0];
    for (VkPhysicalDevice candidate : physicals) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(candidate, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            physical = candidate;
            break;
        }
    }

    VkPhysicalDeviceVulkan13Features v13_query{};
    v13_query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceFeatures2 features2{};
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features2.pNext = &v13_query;
    vkGetPhysicalDeviceFeatures2(physical, &features2);

    VkPhysicalDeviceVulkan13Features v13_enable{};
    v13_enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    v13_enable.dynamicRendering = v13_query.dynamicRendering;
    v13_enable.synchronization2 = v13_query.synchronization2;

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = 0;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> ext_props(ext_count);
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &ext_count, ext_props.data());
    bool has_push_descriptor = false;
    bool has_maintenance6 = false;
    for (const VkExtensionProperties& ep : ext_props) {
        has_push_descriptor =
            has_push_descriptor ||
            std::strcmp(ep.extensionName, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) == 0;
        has_maintenance6 =
            has_maintenance6 ||
            std::strcmp(ep.extensionName, VK_KHR_MAINTENANCE_6_EXTENSION_NAME) == 0;
    }
    std::vector<const char*> dev_exts = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    if (has_push_descriptor) {
        dev_exts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    }
    if (has_maintenance6) {
        dev_exts.push_back(VK_KHR_MAINTENANCE_6_EXTENSION_NAME);
    }
    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.pNext = &v13_enable;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    device_info.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
    device_info.ppEnabledExtensionNames = dev_exts.data();

    VkDevice device = VK_NULL_HANDLE;
    res = vkCreateDevice(physical, &device_info, nullptr, &device);
    if (res != VK_SUCCESS) {
        return Fail("synthetic vkCreateDevice", res);
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, 0, 0, &queue);

    PFN_vkCmdPushDescriptorSetWithTemplateKHR push_template_khr =
        has_push_descriptor ? reinterpret_cast<PFN_vkCmdPushDescriptorSetWithTemplateKHR>(
                                  vkGetDeviceProcAddr(device,
                                                      "vkCmdPushDescriptorSetWithTemplateKHR"))
                            : nullptr;
    PFN_vkCmdPushDescriptorSetWithTemplate2KHR push_template_2khr =
        has_maintenance6 ? reinterpret_cast<PFN_vkCmdPushDescriptorSetWithTemplate2KHR>(
                               vkGetDeviceProcAddr(device,
                                                   "vkCmdPushDescriptorSetWithTemplate2KHR"))
                         : nullptr;
    const bool push_template_supported =
        push_template_khr != nullptr || push_template_2khr != nullptr;

    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps);
    VkSwapchainCreateInfoKHR sc_info{};
    sc_info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sc_info.surface = surface;
    sc_info.minImageCount = caps.minImageCount > 0 ? caps.minImageCount : 4;
    sc_info.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
    sc_info.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sc_info.imageExtent = {kDisplayWidth, kDisplayHeight};
    sc_info.imageArrayLayers = 1;
    sc_info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    sc_info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sc_info.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sc_info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sc_info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sc_info.clipped = VK_TRUE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    res = vkCreateSwapchainKHR(device, &sc_info, nullptr, &swapchain);
    if (res != VK_SUCCESS) {
        return Fail("synthetic vkCreateSwapchainKHR", res);
    }
    uint32_t sc_count = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, nullptr);
    std::vector<VkImage> sc_images(sc_count);
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, sc_images.data());

    const VkImageUsageFlags kColorUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                          VK_IMAGE_USAGE_SAMPLED_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const VkImageUsageFlags kDepthUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                          VK_IMAGE_USAGE_SAMPLED_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    constexpr uint32_t kEffectWidth = kDisplayWidth / 4;
    constexpr uint32_t kEffectHeight = kDisplayHeight / 4;
    Image scene_color =
        CreateImage2D(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kDisplayWidth,
                      kDisplayHeight, kColorUsage, false);
    Image scene_depth = CreateImage2D(device, physical, VK_FORMAT_D32_SFLOAT_S8_UINT,
                                      kDisplayWidth, kDisplayHeight, kDepthUsage, true);
    Image late_color =
        CreateImage2D(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kDisplayWidth,
                      kDisplayHeight, kColorUsage, false);
    Image late_depth = CreateImage2D(device, physical, VK_FORMAT_D32_SFLOAT_S8_UINT,
                                     kDisplayWidth, kDisplayHeight, kDepthUsage, true);
    Image mrt_last_color =
        CreateImage2D(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kDisplayWidth,
                      kDisplayHeight, kColorUsage, false);
    Image mrt_last_depth = CreateImage2D(device, physical, VK_FORMAT_D32_SFLOAT_S8_UINT,
                                         kDisplayWidth, kDisplayHeight, kDepthUsage, true);
    Image ui_color = CreateImage2D(device, physical, VK_FORMAT_B8G8R8A8_UNORM, kDisplayWidth,
                                   kDisplayHeight, kColorUsage, false);
    Image present_proxy = CreateImage2D(device, physical, VK_FORMAT_B8G8R8A8_UNORM, kDisplayWidth,
                                        kDisplayHeight, kColorUsage, false);
    Image mrt0 = CreateImage2D(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kDisplayWidth,
                               kDisplayHeight, kColorUsage, false);
    Image mrt1 = CreateImage2D(device, physical, VK_FORMAT_R8G8B8A8_UNORM, kDisplayWidth,
                               kDisplayHeight, kColorUsage, false);
    Image mrt2 = CreateImage2D(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kDisplayWidth,
                               kDisplayHeight, kColorUsage, false);
    Image mrt3 = CreateImage2D(device, physical, VK_FORMAT_R32_SFLOAT, kDisplayWidth,
                               kDisplayHeight, kColorUsage, false);
    Image mrt_depth = CreateImage2D(device, physical, VK_FORMAT_D32_SFLOAT_S8_UINT,
                                    kDisplayWidth, kDisplayHeight, kDepthUsage, true);
    Image tonemap = CreateImage2D(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT,
                                  kDisplayWidth, kDisplayHeight, kColorUsage, false);
    Image bloom = CreateImage2D(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kEffectWidth,
                                kEffectHeight, kColorUsage, false);
    Image alpha_out = CreateImage2D(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kEffectWidth,
                                    kEffectHeight, kColorUsage, false);
    Image mask = CreateImage2D(device, physical, VK_FORMAT_R8G8B8A8_UNORM, 64, 64,
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               false);

    VkBuffer init_buffer = VK_NULL_HANDLE;
    VkDeviceMemory init_memory = VK_NULL_HANDLE;
    {
        const VkDeviceSize mask_bytes = 64 * 64 * 4;
        VkBufferCreateInfo binfo{};
        binfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        binfo.size = mask_bytes;
        binfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        vkCreateBuffer(device, &binfo, nullptr, &init_buffer);
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, init_buffer, &req);
        VkMemoryAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = MemoryType(physical, req.memoryTypeBits,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(device, &alloc, nullptr, &init_memory);
        vkBindBufferMemory(device, init_buffer, init_memory, 0);
        void* mapped = nullptr;
        vkMapMemory(device, init_memory, 0, VK_WHOLE_SIZE, 0, &mapped);
        auto* pixels = static_cast<unsigned char*>(mapped);
        // Transparent left half, opaque right half: an unscaled mask lookup at u=0.75 keeps the
        // pixel, while a wrongly scaled lookup (u=0.375) falls into the transparent half.
        for (uint32_t y = 0; y < 64; ++y) {
            for (uint32_t x = 0; x < 64; ++x) {
                const bool opaque = x >= 32;
                const size_t idx = (static_cast<size_t>(y) * 64 + x) * 4;
                pixels[idx + 0] = opaque ? 255 : 0;
                pixels[idx + 1] = opaque ? 255 : 0;
                pixels[idx + 2] = opaque ? 255 : 0;
                pixels[idx + 3] = 255;
            }
        }
        vkUnmapMemory(device, init_memory);
    }

    const VkDeviceSize zero_ubo_size = 256;
    VkBuffer zero_ubo_buffer = VK_NULL_HANDLE;
    VkDeviceMemory zero_ubo_memory = VK_NULL_HANDLE;
    {
        VkBufferCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size = zero_ubo_size;
        info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        vkCreateBuffer(device, &info, nullptr, &zero_ubo_buffer);
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, zero_ubo_buffer, &req);
        VkMemoryAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = MemoryType(physical, req.memoryTypeBits,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(device, &alloc, nullptr, &zero_ubo_memory);
        vkBindBufferMemory(device, zero_ubo_buffer, zero_ubo_memory, 0);
        void* mapped = nullptr;
        vkMapMemory(device, zero_ubo_memory, 0, VK_WHOLE_SIZE, 0, &mapped);
        std::memset(mapped, 0, zero_ubo_size);
        vkUnmapMemory(device, zero_ubo_memory);
    }

    const VkShaderModule scene_vert = CreateModule(device, ReadSpirv(vert_path));
    const VkShaderModule scene_frag = CreateModule(device, ReadSpirv(scene_frag_path));
    const VkShaderModule mrt_frag = CreateModule(device, ReadSpirv(mrt_frag_path));
    const VkShaderModule tonemap_frag = CreateModule(device, ReadSpirv(tonemap_frag_path));
    const VkShaderModule bloom_frag = CreateModule(device, ReadSpirv(bloom_frag_path));
    const VkShaderModule alpha_frag = CreateModule(device, ReadSpirv(alpha_frag_path));
    const VkShaderModule blend2d_frag = CreateModule(device, ReadSpirv(blend2d_frag_path));
    const VkShaderModule ui_frag = CreateModule(device, ReadSpirv(ui_frag_path));

    const VkDescriptorSetLayoutBinding scene_ubo_bind{
        5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo scene_dsl_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_ubo_bind};
    VkDescriptorSetLayout scene_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &scene_dsl_info, nullptr, &scene_dsl);

    const VkDescriptorSetLayoutBinding sampler_bind{
        0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo sampler_dsl_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &sampler_bind};
    VkDescriptorSetLayout sampler_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &sampler_dsl_info, nullptr, &sampler_dsl);

    const VkDescriptorSetLayoutBinding alpha_binds[2] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo alpha_dsl_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, alpha_binds};
    VkDescriptorSetLayout alpha_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &alpha_dsl_info, nullptr, &alpha_dsl);

    // DXVK pushes descriptors through an update template (vkCmdPushDescriptorSetWithTemplate2KHR),
    // not through vkUpdateDescriptorSets. The alpha pass below uses that path when the device has
    // VK_KHR_push_descriptor, so a regression in the layer's push-template tracking shows up as a
    // shifted alpha mask instead of a green test.
    VkDescriptorSetLayout alpha_push_dsl = VK_NULL_HANDLE;
    if (push_template_supported) {
        VkDescriptorSetLayoutCreateInfo push_dsl_info{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
            VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, 2, alpha_binds};
        vkCreateDescriptorSetLayout(device, &push_dsl_info, nullptr, &alpha_push_dsl);
    }

    const VkPushConstantRange scene_push_range{
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo scene_pl_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_dsl, 1,
        &scene_push_range};
    VkPipelineLayout scene_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &scene_pl_info, nullptr, &scene_pl);

    VkPipelineLayoutCreateInfo sampler_pl_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &sampler_dsl, 0, nullptr};
    VkPipelineLayout sampler_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &sampler_pl_info, nullptr, &sampler_pl);

    const VkPushConstantRange ui_push_range{
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
    VkPipelineLayoutCreateInfo ui_pl_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &sampler_dsl, 1,
        &ui_push_range};
    VkPipelineLayout ui_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &ui_pl_info, nullptr, &ui_pl);

    VkPipelineLayoutCreateInfo alpha_pl_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &alpha_dsl, 0, nullptr};
    VkPipelineLayout alpha_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &alpha_pl_info, nullptr, &alpha_pl);

    VkPipelineLayout alpha_push_pl = VK_NULL_HANDLE;
    if (alpha_push_dsl != VK_NULL_HANDLE) {
        VkPipelineLayoutCreateInfo push_pl_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                                nullptr, 0, 1, &alpha_push_dsl, 0, nullptr};
        vkCreatePipelineLayout(device, &push_pl_info, nullptr, &alpha_push_pl);
    }

    VkPipelineLayoutCreateInfo mrt_pl_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 0, nullptr};
    VkPipelineLayout mrt_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &mrt_pl_info, nullptr, &mrt_pl);

    const auto make_pipe = [&](VkPipelineLayout layout, VkShaderModule frag,
                               const std::vector<VkFormat>& color_fmts, VkFormat depth_fmt,
                               bool depth_test, bool depth_write, bool blend_en) {
        VkPipelineShaderStageCreateInfo stages[2] = {
            Stage(VK_SHADER_STAGE_VERTEX_BIT, scene_vert),
            Stage(VK_SHADER_STAGE_FRAGMENT_BIT, frag),
        };
        VkPipelineVertexInputStateCreateInfo vertex_input{};
        vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        VkPipelineInputAssemblyStateCreateInfo assembly{};
        assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        const VkViewport static_vp{0.0f, 0.0f, static_cast<float>(kDisplayWidth),
                                   static_cast<float>(kDisplayHeight), 0.0f, 1.0f};
        const VkRect2D static_sc{{0, 0}, {kDisplayWidth, kDisplayHeight}};
        VkPipelineViewportStateCreateInfo vp_state{};
        vp_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp_state.viewportCount = 1;
        vp_state.pViewports = &static_vp;
        vp_state.scissorCount = 1;
        vp_state.pScissors = &static_sc;
        VkPipelineRasterizationStateCreateInfo raster{};
        raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo multisample{};
        multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo depth{};
        depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        depth.depthTestEnable = depth_test ? VK_TRUE : VK_FALSE;
        depth.depthWriteEnable = depth_write ? VK_TRUE : VK_FALSE;
        depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        std::vector<VkPipelineColorBlendAttachmentState> blend(color_fmts.size());
        for (VkPipelineColorBlendAttachmentState& state : blend) {
            state.blendEnable = blend_en ? VK_TRUE : VK_FALSE;
            state.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            state.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            state.colorBlendOp = VK_BLEND_OP_ADD;
            state.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            state.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            state.alphaBlendOp = VK_BLEND_OP_ADD;
            state.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                   VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        }
        VkPipelineColorBlendStateCreateInfo blend_state{};
        blend_state.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        blend_state.attachmentCount = static_cast<uint32_t>(blend.size());
        blend_state.pAttachments = blend.data();
        const VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT,
                                              VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn_info{};
        dyn_info.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn_info.dynamicStateCount = 2;
        dyn_info.pDynamicStates = dyn_states;

        VkPipelineRenderingCreateInfo rendering_info{};
        rendering_info.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rendering_info.colorAttachmentCount = static_cast<uint32_t>(color_fmts.size());
        rendering_info.pColorAttachmentFormats = color_fmts.data();
        rendering_info.depthAttachmentFormat = depth_fmt;
        if (depth_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT ||
            depth_fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
            rendering_info.stencilAttachmentFormat = depth_fmt;
        }

        VkGraphicsPipelineCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        info.pNext = &rendering_info;
        info.stageCount = 2;
        info.pStages = stages;
        info.pVertexInputState = &vertex_input;
        info.pInputAssemblyState = &assembly;
        info.pViewportState = &vp_state;
        info.pRasterizationState = &raster;
        info.pMultisampleState = &multisample;
        info.pDepthStencilState = &depth;
        info.pColorBlendState = &blend_state;
        info.pDynamicState = &dyn_info;
        info.layout = layout;
        VkPipeline pipe = VK_NULL_HANDLE;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipe);
        return pipe;
    };

    const VkPipeline scene_pipe =
        make_pipe(scene_pl, scene_frag, {VK_FORMAT_R16G16B16A16_SFLOAT},
                  VK_FORMAT_D32_SFLOAT_S8_UINT, true, true, false);
    const VkPipeline mrt_pipe =
        make_pipe(mrt_pl, mrt_frag,
                  {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32_SFLOAT},
                  VK_FORMAT_D32_SFLOAT_S8_UINT, false, false, false);
    const VkPipeline tonemap_pipe =
        make_pipe(sampler_pl, tonemap_frag, {VK_FORMAT_R16G16B16A16_SFLOAT},
                  VK_FORMAT_UNDEFINED, false, false, false);
    const VkPipeline bloom_pipe = make_pipe(sampler_pl, bloom_frag,
                                            {VK_FORMAT_R16G16B16A16_SFLOAT},
                                            VK_FORMAT_UNDEFINED, false, false, false);
    const VkPipeline alpha_pipe = make_pipe(alpha_pl, alpha_frag,
                                            {VK_FORMAT_R16G16B16A16_SFLOAT},
                                            VK_FORMAT_UNDEFINED, false, false, false);
    const VkPipeline alpha_push_pipe =
        alpha_push_pl != VK_NULL_HANDLE
            ? make_pipe(alpha_push_pl, alpha_frag, {VK_FORMAT_R16G16B16A16_SFLOAT},
                        VK_FORMAT_UNDEFINED, false, false, false)
            : VK_NULL_HANDLE;
    const VkPipeline blend_pipe = make_pipe(mrt_pl, blend2d_frag,
                                            {VK_FORMAT_R16G16B16A16_SFLOAT},
                                            VK_FORMAT_UNDEFINED, false, false, true);
    const VkPipeline ui_pipe = make_pipe(ui_pl, ui_frag, {VK_FORMAT_B8G8R8A8_UNORM},
                                         VK_FORMAT_UNDEFINED, false, false, false);
    const VkPipeline composite_pipe = make_pipe(sampler_pl, tonemap_frag,
                                                {VK_FORMAT_B8G8R8A8_UNORM},
                                                VK_FORMAT_UNDEFINED, false, false, false);
    if (scene_pipe == VK_NULL_HANDLE || mrt_pipe == VK_NULL_HANDLE ||
        tonemap_pipe == VK_NULL_HANDLE || bloom_pipe == VK_NULL_HANDLE ||
        alpha_pipe == VK_NULL_HANDLE || blend_pipe == VK_NULL_HANDLE ||
        ui_pipe == VK_NULL_HANDLE || composite_pipe == VK_NULL_HANDLE ||
        (push_template_supported && alpha_push_pipe == VK_NULL_HANDLE)) {
        return Fail("synthetic pipeline creation", VK_ERROR_INITIALIZATION_FAILED);
    }
    const bool use_push_alpha = alpha_push_pipe != VK_NULL_HANDLE;

    VkSamplerCreateInfo sampler_info{
        VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0, VK_FILTER_LINEAR, VK_FILTER_LINEAR,
        VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 0.0f,
        VK_FALSE, 1.0f, VK_FALSE, VK_COMPARE_OP_NEVER, 0.0f, 0.0f,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, VK_FALSE};
    VkSampler sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &sampler_info, nullptr, &sampler);

    const VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4},
    };
    VkDescriptorPoolCreateInfo dp_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 8, 2, pool_sizes};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &dp_info, nullptr, &dp);

    VkDescriptorSet scene_set = VK_NULL_HANDLE;
    VkDescriptorSet set_scene = VK_NULL_HANDLE;
    VkDescriptorSet set_mrt0 = VK_NULL_HANDLE;
    VkDescriptorSet set_tonemap = VK_NULL_HANDLE;
    VkDescriptorSet set_ui_color = VK_NULL_HANDLE;
    VkDescriptorSet alpha_set = VK_NULL_HANDLE;
    {
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr,
                                          dp, 1, &scene_dsl};
        vkAllocateDescriptorSets(device, &alloc, &scene_set);
        VkDescriptorSetAllocateInfo sampler_alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                                  nullptr, dp, 1, &sampler_dsl};
        vkAllocateDescriptorSets(device, &sampler_alloc, &set_scene);
        vkAllocateDescriptorSets(device, &sampler_alloc, &set_mrt0);
        vkAllocateDescriptorSets(device, &sampler_alloc, &set_tonemap);
        vkAllocateDescriptorSets(device, &sampler_alloc, &set_ui_color);
        VkDescriptorSetAllocateInfo alpha_alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                                nullptr, dp, 1, &alpha_dsl};
        vkAllocateDescriptorSets(device, &alpha_alloc, &alpha_set);
    }

    const VkDescriptorBufferInfo zero_buf_info{zero_ubo_buffer, 0, zero_ubo_size};
    const VkDescriptorImageInfo scene_img{sampler, scene_color.view,
                                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo mrt0_img{sampler, mrt0.view,
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo tonemap_img{sampler, tonemap.view,
                                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo ui_color_img{sampler, ui_color.view,
                                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo mask_img{sampler, mask.view,
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    struct AlphaPushData {
        VkDescriptorImageInfo scene;
        VkDescriptorImageInfo mask;
    };
    const AlphaPushData alpha_push_data{scene_img, mask_img};
    VkDescriptorUpdateTemplate alpha_push_template = VK_NULL_HANDLE;
    if (use_push_alpha) {
        const VkDescriptorUpdateTemplateEntry entries[2] = {
            {0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
             offsetof(AlphaPushData, scene), sizeof(VkDescriptorImageInfo)},
            {1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
             offsetof(AlphaPushData, mask), sizeof(VkDescriptorImageInfo)},
        };
        VkDescriptorUpdateTemplateCreateInfo template_info{};
        template_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO;
        template_info.descriptorUpdateEntryCount = 2;
        template_info.pDescriptorUpdateEntries = entries;
        template_info.templateType =
            VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS_KHR;
        template_info.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        template_info.pipelineLayout = alpha_push_pl;
        template_info.set = 0;
        vkCreateDescriptorUpdateTemplate(device, &template_info, nullptr, &alpha_push_template);
    }
    {
        VkWriteDescriptorSet writes[7]{};
        for (VkWriteDescriptorSet& write : writes) {
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.descriptorCount = 1;
        }
        writes[0].dstSet = scene_set;
        writes[0].dstBinding = 5;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        writes[0].pBufferInfo = &zero_buf_info;
        const auto image_write = [](VkWriteDescriptorSet* write_set, VkDescriptorSet set,
                                    uint32_t binding, const VkDescriptorImageInfo* image) {
            write_set->dstSet = set;
            write_set->dstBinding = binding;
            write_set->descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            write_set->pImageInfo = image;
        };
        image_write(&writes[1], set_scene, 0, &scene_img);
        image_write(&writes[2], set_mrt0, 0, &mrt0_img);
        image_write(&writes[3], set_tonemap, 0, &tonemap_img);
        image_write(&writes[4], set_ui_color, 0, &ui_color_img);
        image_write(&writes[5], alpha_set, 0, &scene_img);
        image_write(&writes[6], alpha_set, 1, &mask_img);
        vkUpdateDescriptorSets(device, 7, writes, 0, nullptr);
    }

    VkCommandPoolCreateInfo cp_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0};
    VkCommandPool cp = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &cp_info, nullptr, &cp);
    VkCommandBuffer cmds[3] = {};
    VkCommandBufferAllocateInfo cb_alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                         cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 3};
    vkAllocateCommandBuffers(device, &cb_alloc, cmds);
    VkFence acq_fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    vkCreateFence(device, &fence_info, nullptr, &acq_fence);

    const VkCommandBufferBeginInfo begin_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                              0, nullptr};
    const VkViewport full_vp{0.0f, 0.0f, static_cast<float>(kDisplayWidth),
                             static_cast<float>(kDisplayHeight), 0.0f, 1.0f};
    const VkRect2D full_sc{{0, 0}, {kDisplayWidth, kDisplayHeight}};
    const VkViewport effect_vp{0.0f, 0.0f, static_cast<float>(kEffectWidth),
                               static_cast<float>(kEffectHeight), 0.0f, 1.0f};
    const VkRect2D effect_sc{{0, 0}, {kEffectWidth, kEffectHeight}};
    const float push_scene[8] = {0.5f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float push_ui[4] = {kHudX, kHudY, kHudW, kHudH};

    const auto make_attachment = [](const Image& image, VkAttachmentLoadOp load,
                                    VkClearValue clear) {
        VkRenderingAttachmentInfo att{};
        att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        att.imageView = image.view;
        att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att.loadOp = load;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.clearValue = clear;
        return att;
    };
    const auto record_scene_pass = [&](VkCommandBuffer cmd, const Image& color, const Image& depth,
                                       VkAttachmentLoadOp color_load,
                                       VkAttachmentLoadOp depth_load) {
        VkRenderingAttachmentInfo color_att = make_attachment(
            color, color_load, VkClearValue{{{0.0f, 0.0f, 0.0f, 0.0f}}});
        VkRenderingAttachmentInfo depth_att{};
        depth_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        depth_att.imageView = depth.view;
        depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depth_att.loadOp = depth_load;
        depth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth_att.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo rinfo{};
        rinfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        rinfo.renderArea = full_sc;
        rinfo.layerCount = 1;
        rinfo.colorAttachmentCount = 1;
        rinfo.pColorAttachments = &color_att;
        rinfo.pDepthAttachment = &depth_att;
        rinfo.pStencilAttachment = &depth_att;
        vkCmdBeginRendering(cmd, &rinfo);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1, &scene_set,
                                0, nullptr);
        vkCmdSetViewport(cmd, 0, 1, &full_vp);
        vkCmdSetScissor(cmd, 0, 1, &full_sc);
        vkCmdPushConstants(cmd, scene_pl,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(push_scene), push_scene);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    };
    const auto record_mrt_pass = [&](VkCommandBuffer cmd) {
        Barrier(cmd, {ImageBarrier(mrt0.image, mrt0.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                      ImageBarrier(mrt1.image, mrt1.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                      ImageBarrier(mrt2.image, mrt2.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                      ImageBarrier(mrt3.image, mrt3.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                      ImageBarrier(mrt_depth.image, mrt_depth.format,
                                   VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
        VkRenderingAttachmentInfo color_atts[4];
        color_atts[0] = make_attachment(mrt0, VK_ATTACHMENT_LOAD_OP_CLEAR,
                                        VkClearValue{{{0.0f, 0.0f, 0.0f, 0.0f}}});
        color_atts[1] = make_attachment(mrt1, VK_ATTACHMENT_LOAD_OP_CLEAR,
                                        VkClearValue{{{0.0f, 0.0f, 0.0f, 0.0f}}});
        color_atts[2] = make_attachment(mrt2, VK_ATTACHMENT_LOAD_OP_CLEAR,
                                        VkClearValue{{{0.0f, 0.0f, 0.0f, 0.0f}}});
        color_atts[3] = make_attachment(mrt3, VK_ATTACHMENT_LOAD_OP_CLEAR,
                                        VkClearValue{{{0.0f, 0.0f, 0.0f, 0.0f}}});
        VkRenderingAttachmentInfo depth_att{};
        depth_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        depth_att.imageView = mrt_depth.view;
        depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth_att.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo rinfo{};
        rinfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        rinfo.renderArea = full_sc;
        rinfo.layerCount = 1;
        rinfo.colorAttachmentCount = 4;
        rinfo.pColorAttachments = color_atts;
        rinfo.pDepthAttachment = &depth_att;
        rinfo.pStencilAttachment = &depth_att;
        vkCmdBeginRendering(cmd, &rinfo);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mrt_pipe);
        vkCmdSetViewport(cmd, 0, 1, &full_vp);
        vkCmdSetScissor(cmd, 0, 1, &full_sc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    };
    const auto record_ui_pass = [&](VkCommandBuffer cmd, VkDescriptorSet set) {
        VkRenderingAttachmentInfo color_att = make_attachment(
            present_proxy, VK_ATTACHMENT_LOAD_OP_CLEAR,
            VkClearValue{{{0.0f, 0.0f, 0.0f, 1.0f}}});
        VkRenderingInfo rinfo{};
        rinfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        rinfo.renderArea = full_sc;
        rinfo.layerCount = 1;
        rinfo.colorAttachmentCount = 1;
        rinfo.pColorAttachments = &color_att;
        vkCmdBeginRendering(cmd, &rinfo);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pl, 0, 1, &set, 0,
                                nullptr);
        vkCmdSetViewport(cmd, 0, 1, &full_vp);
        vkCmdSetScissor(cmd, 0, 1, &full_sc);
        vkCmdPushConstants(cmd, ui_pl,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(push_ui), push_ui);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    };
    const auto record_fullscreen_pass = [&](VkCommandBuffer cmd, const Image& target,
                                            VkPipeline pipe, VkPipelineLayout layout,
                                            VkDescriptorSet set, const VkViewport& vp,
                                            const VkRect2D& sc, VkAttachmentLoadOp load) {
        VkRenderingAttachmentInfo color_att =
            make_attachment(target, load, VkClearValue{{{0.0f, 0.0f, 0.0f, 0.0f}}});
        VkRenderingInfo rinfo{};
        rinfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        rinfo.renderArea = sc;
        rinfo.layerCount = 1;
        rinfo.colorAttachmentCount = 1;
        rinfo.pColorAttachments = &color_att;
        vkCmdBeginRendering(cmd, &rinfo);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        if (set != VK_NULL_HANDLE) {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0,
                                    nullptr);
        }
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    };
    const auto record_alpha_push_pass = [&](VkCommandBuffer cmd) {
        VkRenderingAttachmentInfo color_att = make_attachment(
            alpha_out, VK_ATTACHMENT_LOAD_OP_CLEAR, VkClearValue{{{0.0f, 0.0f, 0.0f, 0.0f}}});
        VkRenderingInfo rinfo{};
        rinfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        rinfo.renderArea = effect_sc;
        rinfo.layerCount = 1;
        rinfo.colorAttachmentCount = 1;
        rinfo.pColorAttachments = &color_att;
        vkCmdBeginRendering(cmd, &rinfo);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, alpha_push_pipe);
        if (push_template_2khr != nullptr) {
            VkPushDescriptorSetWithTemplateInfo push_info{};
            push_info.sType = VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_WITH_TEMPLATE_INFO;
            push_info.descriptorUpdateTemplate = alpha_push_template;
            push_info.layout = alpha_push_pl;
            push_info.set = 0;
            push_info.pData = &alpha_push_data;
            push_template_2khr(cmd, &push_info);
        } else {
            push_template_khr(cmd, alpha_push_template, alpha_push_pl, 0, &alpha_push_data);
        }
        vkCmdSetViewport(cmd, 0, 1, &effect_vp);
        vkCmdSetScissor(cmd, 0, 1, &effect_sc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    };
    const auto submit_one = [&](VkCommandBuffer cmd) {
        VkSubmitInfo sub{};
        sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sub.commandBufferCount = 1;
        sub.pCommandBuffers = &cmd;
        return vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE);
    };

    for (uint32_t frame = 0; frame < 5; ++frame) {
        uint32_t sc_idx = 0;
        vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, VK_NULL_HANDLE, acq_fence, &sc_idx);
        vkWaitForFences(device, 1, &acq_fence, VK_TRUE, UINT64_MAX);
        vkResetFences(device, 1, &acq_fence);

        if (frame == 0) {
            vkResetCommandBuffer(cmds[0], 0);
            vkBeginCommandBuffer(cmds[0], &begin_info);
            Barrier(cmds[0], {ImageBarrier(mask.image, mask.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)});
            {
                VkBufferImageCopy mask_copy{};
                mask_copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                mask_copy.imageExtent = {64, 64, 1};
                vkCmdCopyBufferToImage(cmds[0], init_buffer, mask.image,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &mask_copy);
            }
            Barrier(cmds[0], {ImageBarrier(mask.image, mask.format,
                                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
            Barrier(cmds[0], {ImageBarrier(scene_color.image, scene_color.format,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                              ImageBarrier(scene_depth.image, scene_depth.format,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
            record_scene_pass(cmds[0], scene_color, scene_depth, VK_ATTACHMENT_LOAD_OP_CLEAR,
                              VK_ATTACHMENT_LOAD_OP_CLEAR);
            Barrier(cmds[0], {ImageBarrier(scene_color.image, scene_color.format,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                              ImageBarrier(scene_depth.image, scene_depth.format,
                                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                              ImageBarrier(ui_color.image, ui_color.format,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
            record_fullscreen_pass(cmds[0], ui_color, ui_pipe, ui_pl, set_scene, full_vp, full_sc,
                                   VK_ATTACHMENT_LOAD_OP_CLEAR);
            Barrier(cmds[0], {ImageBarrier(ui_color.image, ui_color.format,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
            vkEndCommandBuffer(cmds[0]);
            res = submit_one(cmds[0]);
            if (res != VK_SUCCESS) {
                return Fail("synthetic multi-submit cb0", res);
            }

            // Same frame, submit 2: a 3D pass with depth before any swapchain pass.
            vkResetCommandBuffer(cmds[1], 0);
            vkBeginCommandBuffer(cmds[1], &begin_info);
            Barrier(cmds[1], {ImageBarrier(late_color.image, late_color.format,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                              ImageBarrier(late_depth.image, late_depth.format,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
            record_scene_pass(cmds[1], late_color, late_depth, VK_ATTACHMENT_LOAD_OP_CLEAR,
                              VK_ATTACHMENT_LOAD_OP_CLEAR);
            Barrier(cmds[1], {ImageBarrier(late_color.image, late_color.format,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                              ImageBarrier(late_depth.image, late_depth.format,
                                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
            vkEndCommandBuffer(cmds[1]);
            res = submit_one(cmds[1]);
            if (res != VK_SUCCESS) {
                return Fail("synthetic multi-submit cb1", res);
            }

            vkResetCommandBuffer(cmds[2], 0);
            vkBeginCommandBuffer(cmds[2], &begin_info);
            Barrier(cmds[2], {ImageBarrier(present_proxy.image, present_proxy.format,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                              ImageBarrier(sc_images[sc_idx], VK_FORMAT_B8G8R8A8_UNORM,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)});
            record_fullscreen_pass(cmds[2], present_proxy, composite_pipe, sampler_pl,
                                   set_ui_color, full_vp, full_sc, VK_ATTACHMENT_LOAD_OP_CLEAR);
            vkEndCommandBuffer(cmds[2]);
            res = submit_one(cmds[2]);
            if (res != VK_SUCCESS) {
                return Fail("synthetic multi-submit cb2", res);
            }
        } else if (frame == 1) {
            vkResetCommandBuffer(cmds[0], 0);
            vkBeginCommandBuffer(cmds[0], &begin_info);
            record_mrt_pass(cmds[0]);
            Barrier(cmds[0], {ImageBarrier(mrt0.image, mrt0.format,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                              ImageBarrier(tonemap.image, tonemap.format,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
            record_fullscreen_pass(cmds[0], tonemap, tonemap_pipe, sampler_pl, set_mrt0, full_vp,
                                   full_sc, VK_ATTACHMENT_LOAD_OP_CLEAR);
            Barrier(cmds[0], {ImageBarrier(tonemap.image, tonemap.format,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                              ImageBarrier(mrt_depth.image, mrt_depth.format,
                                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
            vkEndCommandBuffer(cmds[0]);
            res = submit_one(cmds[0]);
            if (res != VK_SUCCESS) {
                return Fail("synthetic mrt cb0", res);
            }
            vkResetCommandBuffer(cmds[1], 0);
            vkBeginCommandBuffer(cmds[1], &begin_info);
            Barrier(cmds[1], {ImageBarrier(present_proxy.image, present_proxy.format,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                              ImageBarrier(sc_images[sc_idx], VK_FORMAT_B8G8R8A8_UNORM,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)});
            record_ui_pass(cmds[1], set_tonemap);
            vkEndCommandBuffer(cmds[1]);
            res = submit_one(cmds[1]);
            if (res != VK_SUCCESS) {
                return Fail("synthetic mrt cb1", res);
            }
        } else if (frame == 2) {
            vkResetCommandBuffer(cmds[0], 0);
            vkBeginCommandBuffer(cmds[0], &begin_info);
            Barrier(cmds[0], {ImageBarrier(scene_color.image, scene_color.format,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                              ImageBarrier(scene_depth.image, scene_depth.format,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
            record_scene_pass(cmds[0], scene_color, scene_depth, VK_ATTACHMENT_LOAD_OP_CLEAR,
                              VK_ATTACHMENT_LOAD_OP_CLEAR);
            Barrier(cmds[0], {ImageBarrier(scene_color.image, scene_color.format,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                              ImageBarrier(scene_depth.image, scene_depth.format,
                                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                              ImageBarrier(bloom.image, bloom.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                              ImageBarrier(alpha_out.image, alpha_out.format,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
            record_fullscreen_pass(cmds[0], bloom, bloom_pipe, sampler_pl, set_scene, effect_vp,
                                   effect_sc, VK_ATTACHMENT_LOAD_OP_CLEAR);
            if (use_push_alpha) {
                record_alpha_push_pass(cmds[0]);
            } else {
                record_fullscreen_pass(cmds[0], alpha_out, alpha_pipe, alpha_pl, alpha_set,
                                       effect_vp, effect_sc, VK_ATTACHMENT_LOAD_OP_CLEAR);
            }
            vkEndCommandBuffer(cmds[0]);
            res = submit_one(cmds[0]);
            if (res != VK_SUCCESS) {
                return Fail("synthetic bloom cb0", res);
            }
            vkResetCommandBuffer(cmds[1], 0);
            vkBeginCommandBuffer(cmds[1], &begin_info);
            Barrier(cmds[1], {ImageBarrier(present_proxy.image, present_proxy.format,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                              ImageBarrier(sc_images[sc_idx], VK_FORMAT_B8G8R8A8_UNORM,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)});
            record_ui_pass(cmds[1], set_scene);
            vkEndCommandBuffer(cmds[1]);
            res = submit_one(cmds[1]);
            if (res != VK_SUCCESS) {
                return Fail("synthetic bloom cb1", res);
            }
        } else if (frame == 3) {
            vkResetCommandBuffer(cmds[0], 0);
            vkBeginCommandBuffer(cmds[0], &begin_info);
            Barrier(cmds[0], {ImageBarrier(scene_color.image, scene_color.format,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                              ImageBarrier(scene_depth.image, scene_depth.format,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
            record_scene_pass(cmds[0], scene_color, scene_depth, VK_ATTACHMENT_LOAD_OP_CLEAR,
                              VK_ATTACHMENT_LOAD_OP_CLEAR);
            // Blended, depth-write-disabled pass in the middle of the 3D scene.
            record_fullscreen_pass(cmds[0], scene_color, blend_pipe, mrt_pl, VK_NULL_HANDLE,
                                   full_vp, full_sc, VK_ATTACHMENT_LOAD_OP_LOAD);
            record_scene_pass(cmds[0], scene_color, scene_depth, VK_ATTACHMENT_LOAD_OP_LOAD,
                              VK_ATTACHMENT_LOAD_OP_LOAD);
            Barrier(cmds[0], {ImageBarrier(scene_color.image, scene_color.format,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                              ImageBarrier(scene_depth.image, scene_depth.format,
                                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
            vkEndCommandBuffer(cmds[0]);
            res = submit_one(cmds[0]);
            if (res != VK_SUCCESS) {
                return Fail("synthetic blended cb0", res);
            }
            vkResetCommandBuffer(cmds[1], 0);
            vkBeginCommandBuffer(cmds[1], &begin_info);
            Barrier(cmds[1], {ImageBarrier(present_proxy.image, present_proxy.format,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                              ImageBarrier(sc_images[sc_idx], VK_FORMAT_B8G8R8A8_UNORM,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)});
            record_ui_pass(cmds[1], set_scene);
            vkEndCommandBuffer(cmds[1]);
            res = submit_one(cmds[1]);
            if (res != VK_SUCCESS) {
                return Fail("synthetic blended cb1", res);
            }
        } else {
            // Frame 4: a single-target scene, then an MRT G-buffer, then UI. The MRT pass
            // invalidates the earlier single-target colour as an upscale source; the UI boundary
            // must skip the in-place upscale (the other MRT attachments/depth keep render size).
            vkResetCommandBuffer(cmds[0], 0);
            vkBeginCommandBuffer(cmds[0], &begin_info);
            Barrier(cmds[0], {ImageBarrier(mrt_last_color.image, mrt_last_color.format,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                              ImageBarrier(mrt_last_depth.image, mrt_last_depth.format,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
            record_scene_pass(cmds[0], mrt_last_color, mrt_last_depth,
                              VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_LOAD_OP_CLEAR);
            record_mrt_pass(cmds[0]);
            Barrier(cmds[0], {ImageBarrier(mrt0.image, mrt0.format,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
            vkEndCommandBuffer(cmds[0]);
            res = submit_one(cmds[0]);
            if (res != VK_SUCCESS) {
                return Fail("synthetic mrt boundary cb0", res);
            }
            vkResetCommandBuffer(cmds[1], 0);
            vkBeginCommandBuffer(cmds[1], &begin_info);
            Barrier(cmds[1], {ImageBarrier(present_proxy.image, present_proxy.format,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                              ImageBarrier(sc_images[sc_idx], VK_FORMAT_B8G8R8A8_UNORM,
                                           VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)});
            record_ui_pass(cmds[1], set_mrt0);
            vkEndCommandBuffer(cmds[1]);
            res = submit_one(cmds[1]);
            if (res != VK_SUCCESS) {
                return Fail("synthetic mrt boundary cb1", res);
            }
        }
        vkQueueWaitIdle(queue);
        VkPresentInfoKHR pres{};
        pres.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pres.swapchainCount = 1;
        pres.pSwapchains = &swapchain;
        pres.pImageIndices = &sc_idx;
        vkQueuePresentKHR(queue, &pres);
        vkQueueWaitIdle(queue);
    }

    const auto read_img = [&](const Image& image, VkImageLayout current, ImageData* out) {
        VkBufferCreateInfo buffer_info{};
        buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buffer_info.size = static_cast<VkDeviceSize>(image.width) * image.height *
                           (image.format == VK_FORMAT_B8G8R8A8_UNORM ? 4u : 8u);
        buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer buffer = VK_NULL_HANDLE;
        vkCreateBuffer(device, &buffer_info, nullptr, &buffer);
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, buffer, &req);
        VkMemoryAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = MemoryType(physical, req.memoryTypeBits,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkDeviceMemory memory = VK_NULL_HANDLE;
        vkAllocateMemory(device, &alloc, nullptr, &memory);
        vkBindBufferMemory(device, buffer, memory, 0);
        vkResetCommandBuffer(cmds[0], 0);
        vkBeginCommandBuffer(cmds[0], &begin_info);
        Barrier(cmds[0], {ImageBarrier(image.image, image.format, current,
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)});
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {image.width, image.height, 1};
        vkCmdCopyImageToBuffer(cmds[0], image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer,
                               1, &copy);
        Barrier(cmds[0], {ImageBarrier(image.image, image.format,
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, current)});
        vkEndCommandBuffer(cmds[0]);
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmds[0];
        vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        void* mapped = nullptr;
        vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapped);
        out->width = image.width;
        out->height = image.height;
        const size_t pixels = static_cast<size_t>(image.width) * image.height;
        if (image.format == VK_FORMAT_B8G8R8A8_UNORM) {
            out->bytes.resize(pixels * 4);
            std::memcpy(out->bytes.data(), mapped, out->bytes.size());
        } else {
            out->rgba.resize(pixels * 4);
            const auto* half = static_cast<const uint16_t*>(mapped);
            for (size_t i = 0; i < pixels; ++i) {
                for (uint32_t c = 0; c < 4; ++c) {
                    out->rgba[i * 4 + c] = HalfToFloat(half[i * 4 + c]);
                }
            }
        }
        vkUnmapMemory(device, memory);
        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, memory, nullptr);
    };

    ImageData late_data;
    ImageData tonemap_data;
    ImageData bloom_data;
    ImageData alpha_data;
    ImageData ui_data;
    ImageData scene_data;
    ImageData mrt_last_data;
    read_img(late_color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, &late_data);
    read_img(tonemap, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, &tonemap_data);
    read_img(bloom, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, &bloom_data);
    read_img(alpha_out, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, &alpha_data);
    read_img(ui_color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, &ui_data);
    read_img(scene_color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, &scene_data);
    read_img(mrt_last_color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, &mrt_last_data);
    ImageData present_data;
    read_img(present_proxy, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, &present_data);

    const auto rgb_sum = [](const ImageData& data, uint32_t x, uint32_t y) {
        const size_t idx = (static_cast<size_t>(y) * data.width + x) * 4;
        return data.rgba[idx + 0] + data.rgba[idx + 1] + data.rgba[idx + 2];
    };
    const auto bgra_pixel = [](const ImageData& data, uint32_t x, uint32_t y) {
        return data.bytes.data() + (static_cast<size_t>(y) * data.width + x) * 4;
    };
    const bool multi_submit_ok = rgb_sum(late_data, 480, 270) > 0.05f;
    const bool mrt_tonemap_ok = rgb_sum(tonemap_data, 480, 270) > 0.05f;
    const bool bloom_ok = rgb_sum(bloom_data, 120, 45) > 0.02f;
    const bool alpha_mask_ok =
        rgb_sum(alpha_data, 120, 45) > 0.02f &&
        alpha_data.rgba[(static_cast<size_t>(45) * alpha_data.width + 120) * 4 + 3] > 0.5f;
    const bool blended_mid3d_ok = rgb_sum(scene_data, 480, 270) > 0.05f;
    // The last single-target scene was followed by an MRT pass: (480,270) lies outside the
    // compressed 320x180 scene subregion, so it stays cleared unless the stale single-target
    // colour was upscaled in place at the UI boundary.
    const bool mrt_boundary_ok = rgb_sum(mrt_last_data, 480, 270) < 0.01f;
    const unsigned char* line = bgra_pixel(ui_data, 48, 200);
    const unsigned char* left = bgra_pixel(ui_data, 47, 200);
    const bool ui_line_ok = line[0] == 0 && line[1] == 0 && line[2] == 255 && line[3] == 255 &&
                            !(left[0] == 0 && left[1] == 0 && left[2] == 255 && left[3] == 255);
    // The ui_2d pass after the skipped MRT boundary must still run at 1:1 display size: the crisp
    // line at y == 200 exists only when the pass was not compressed into the 320x180 quadrant.
    const unsigned char* mrt_line = bgra_pixel(present_data, 48, 200);
    const bool ui_after_mrt_ok = mrt_line[0] == 0 && mrt_line[1] == 0 && mrt_line[2] == 255 &&
                                 mrt_line[3] == 255;

    vkDeviceWaitIdle(device);
    vkDestroyFence(device, acq_fence, nullptr);
    vkDestroyCommandPool(device, cp, nullptr);
    vkDestroyDescriptorPool(device, dp, nullptr);
    vkDestroySampler(device, sampler, nullptr);
    vkDestroyPipeline(device, scene_pipe, nullptr);
    vkDestroyPipeline(device, mrt_pipe, nullptr);
    vkDestroyPipeline(device, tonemap_pipe, nullptr);
    vkDestroyPipeline(device, bloom_pipe, nullptr);
    vkDestroyPipeline(device, alpha_pipe, nullptr);
    vkDestroyPipeline(device, blend_pipe, nullptr);
    vkDestroyPipeline(device, ui_pipe, nullptr);
    vkDestroyPipeline(device, composite_pipe, nullptr);
    if (alpha_push_pipe != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, alpha_push_pipe, nullptr);
    }
    if (alpha_push_template != VK_NULL_HANDLE) {
        vkDestroyDescriptorUpdateTemplate(device, alpha_push_template, nullptr);
    }
    if (alpha_push_pl != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, alpha_push_pl, nullptr);
    }
    if (alpha_push_dsl != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device, alpha_push_dsl, nullptr);
    }
    vkDestroyPipelineLayout(device, scene_pl, nullptr);
    vkDestroyPipelineLayout(device, sampler_pl, nullptr);
    vkDestroyPipelineLayout(device, ui_pl, nullptr);
    vkDestroyPipelineLayout(device, alpha_pl, nullptr);
    vkDestroyPipelineLayout(device, mrt_pl, nullptr);
    vkDestroyDescriptorSetLayout(device, scene_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, sampler_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, alpha_dsl, nullptr);
    vkDestroyShaderModule(device, scene_vert, nullptr);
    vkDestroyShaderModule(device, scene_frag, nullptr);
    vkDestroyShaderModule(device, mrt_frag, nullptr);
    vkDestroyShaderModule(device, tonemap_frag, nullptr);
    vkDestroyShaderModule(device, bloom_frag, nullptr);
    vkDestroyShaderModule(device, alpha_frag, nullptr);
    vkDestroyShaderModule(device, blend2d_frag, nullptr);
    vkDestroyShaderModule(device, ui_frag, nullptr);
    DestroyImage(device, &scene_color);
    DestroyImage(device, &scene_depth);
    DestroyImage(device, &late_color);
    DestroyImage(device, &late_depth);
    DestroyImage(device, &mrt_last_color);
    DestroyImage(device, &mrt_last_depth);
    DestroyImage(device, &ui_color);
    DestroyImage(device, &present_proxy);
    DestroyImage(device, &mrt0);
    DestroyImage(device, &mrt1);
    DestroyImage(device, &mrt2);
    DestroyImage(device, &mrt3);
    DestroyImage(device, &mrt_depth);
    DestroyImage(device, &tonemap);
    DestroyImage(device, &bloom);
    DestroyImage(device, &alpha_out);
    DestroyImage(device, &mask);
    vkDestroyBuffer(device, init_buffer, nullptr);
    vkFreeMemory(device, init_memory, nullptr);
    vkDestroyBuffer(device, zero_ubo_buffer, nullptr);
    vkFreeMemory(device, zero_ubo_memory, nullptr);
    vkDestroySwapchainKHR(device, swapchain, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);

    std::printf("drs_viewport synthetic: multi_submit=%s mrt_tonemap=%s bloom=%s alpha_mask=%s "
                "blended_mid3d=%s mrt_boundary=%s ui_after_mrt=%s ui_1px=%s "
                "push_template=%s\n",
                multi_submit_ok ? "ok" : "bad", mrt_tonemap_ok ? "ok" : "bad",
                bloom_ok ? "ok" : "bad", alpha_mask_ok ? "ok" : "bad",
                blended_mid3d_ok ? "ok" : "bad", mrt_boundary_ok ? "ok" : "bad",
                ui_after_mrt_ok ? "ok" : "bad", ui_line_ok ? "ok" : "bad",
                use_push_alpha ? "ok" : "skip");
    if (!multi_submit_ok || !mrt_tonemap_ok || !bloom_ok || !alpha_mask_ok ||
        !blended_mid3d_ok || !mrt_boundary_ok || !ui_after_mrt_ok || !ui_line_ok) {
        return 1;
    }
    return 0;
}
// Unit coverage for the DRS pass-extent predicate: a game may render its 3D scene below the
// display resolution (Metaphor: ReFantazio renders 1280x720 inside a 1920x1080 window) and
// upscale it later; such passes must still be compressed, while shadow maps, oversized buffers
// and probes must not.
int RunSceneTargetUnitTest() {
    using BineShaderMods::DrsViewport::IsFullSceneTargetExtent;
    int failures = 0;
    const auto check = [&](const char* name, bool actual, bool expected) {
        if (actual != expected) {
            std::fprintf(stderr, "scene_target: %s -> %s (expected %s)\n", name,
                         actual ? "true" : "false", expected ? "true" : "false");
            ++failures;
        }
    };
    // Exact display and letterboxed/pillarboxed scenes.
    check("exact 1920x1080", IsFullSceneTargetExtent(1920, 1080, 1920, 1080, 0, 0, false, false),
          true);
    check("letterbox 1920x1080 in 2560x1080",
          IsFullSceneTargetExtent(1920, 1080, 2560, 1080, 0, 0, true, false), true);
    check("letterbox needs depth/hdr",
          IsFullSceneTargetExtent(1920, 1080, 2560, 1080, 0, 0, false, false), false);
    // Scene-sized internal target (the live Metaphor capture): 1280x720 in 1920x1080.
    check("scene 1280x720 in 1920x1080",
          IsFullSceneTargetExtent(1280, 720, 1920, 1080, 0, 0, true, true), true);
    check("scene needs depth allow",
          IsFullSceneTargetExtent(1280, 720, 1920, 1080, 0, 0, true, false), false);
    check("scene needs depth/hdr",
          IsFullSceneTargetExtent(1280, 720, 1920, 1080, 0, 0, false, true), false);
    check("recorded scene extent", IsFullSceneTargetExtent(1280, 720, 1920, 1080, 1280, 720,
                                                           false, false),
          true);
    check("display-sized target rejected when scene differs from display",
          IsFullSceneTargetExtent(2560, 1080, 2560, 1080, 1920, 1080, false, false), false);
    check("display-sized target with depth rejected when scene differs from display",
          IsFullSceneTargetExtent(2560, 1080, 2560, 1080, 1920, 1080, true, false), false);
    // Post-FX pass at an unrecorded scene extent must not bootstrap the scene size.
    check("unrecorded postfx 1280x720",
          IsFullSceneTargetExtent(1280, 720, 1920, 1080, 0, 0, true, false), false);
    // Rejections: oversized, square, tiny/probe and wrong aspect.
    check("oversized 3840x2160", IsFullSceneTargetExtent(3840, 2160, 2560, 1080, 0, 0, true, true),
          false);
    check("square shadow map", IsFullSceneTargetExtent(2048, 2048, 2560, 1080, 0, 0, true, true),
          false);
    check("tiny 320x180", IsFullSceneTargetExtent(320, 180, 1920, 1080, 0, 0, true, true), false);
    check("2:1 shadow atlas 1280x640",
          IsFullSceneTargetExtent(1280, 640, 1920, 1080, 0, 0, true, true), false);
    if (failures == 0) {
        std::printf("drs_viewport scene_target: exact, letterbox, scene-sized 1280x720 in "
                    "1920x1080 and rejection cases OK\n");
    }
    return failures == 0 ? 0 : 1;
}

int RunDxvkGenericFixesTest(const char* vert_path, const char* scene_frag_path,
                            const char* mrt_frag_path, const char* tonemap_frag_path,
                            const char* alpha_frag_path, const char* blend2d_frag_path,
                            const char* ui_frag_path, const char* sep_sampler_frag_path) {
    const VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr,
                                     "bine-drs-dxvk-generic", 1, nullptr, 0, VK_API_VERSION_1_3};
    const char* inst_exts[] = {VK_KHR_SURFACE_EXTENSION_NAME, "VK_EXT_headless_surface"};
    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app_info;
    instance_info.enabledExtensionCount = 2;
    instance_info.ppEnabledExtensionNames = inst_exts;

    std::vector<const char*> enabled_layers;
    if (const char* val = std::getenv("BINE_ENABLE_VALIDATION");
        val != nullptr && std::strcmp(val, "1") == 0) {
        enabled_layers.push_back("VK_LAYER_KHRONOS_validation");
    }
    if (!enabled_layers.empty()) {
        instance_info.enabledLayerCount = static_cast<uint32_t>(enabled_layers.size());
        instance_info.ppEnabledLayerNames = enabled_layers.data();
    }

    VkInstance instance = VK_NULL_HANDLE;
    VkResult res = vkCreateInstance(&instance_info, nullptr, &instance);
    if (res != VK_SUCCESS) {
        return Fail("dxvk_generic vkCreateInstance", res);
    }

    auto create_headless = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(
        vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT"));
    if (create_headless == nullptr) {
        return Fail("vkCreateHeadlessSurfaceEXT missing", VK_ERROR_EXTENSION_NOT_PRESENT);
    }
    VkHeadlessSurfaceCreateInfoEXT surface_info{};
    surface_info.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    res = create_headless(instance, &surface_info, nullptr, &surface);
    if (res != VK_SUCCESS) {
        return Fail("dxvk_generic vkCreateHeadlessSurfaceEXT", res);
    }

    uint32_t physical_count = 0;
    vkEnumeratePhysicalDevices(instance, &physical_count, nullptr);
    std::vector<VkPhysicalDevice> physicals(physical_count);
    vkEnumeratePhysicalDevices(instance, &physical_count, physicals.data());
    VkPhysicalDevice physical = physicals[0];
    for (VkPhysicalDevice candidate : physicals) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(candidate, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            physical = candidate;
            break;
        }
    }

    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> dev_exts(ext_count);
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &ext_count, dev_exts.data());
    auto has_dev_ext = [&](const char* name) {
        for (const auto& ext : dev_exts) {
            if (std::strcmp(ext.extensionName, name) == 0) {
                return true;
            }
        }
        return false;
    };
    const bool has_gpl = has_dev_ext(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME) &&
                         has_dev_ext(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
    const bool has_push_desc = has_dev_ext(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    const bool has_m5 = has_dev_ext(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);

    uint32_t queue_family = 0;
    uint32_t q_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &q_count, nullptr);
    std::vector<VkQueueFamilyProperties> q_props(q_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &q_count, q_props.data());
    for (uint32_t i = 0; i < q_count; ++i) {
        if ((q_props[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            queue_family = i;
            break;
        }
    }

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &prio;

    std::vector<const char*> enabled_dev_exts = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    if (has_gpl) {
        enabled_dev_exts.push_back(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
        enabled_dev_exts.push_back(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME);
    }
    if (has_push_desc) {
        enabled_dev_exts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    }
    if (has_m5) {
        enabled_dev_exts.push_back(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
    }
    VkPhysicalDevicePipelineCreationCacheControlFeatures pccc_feat{};
    pccc_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES;
    pccc_feat.pipelineCreationCacheControl = VK_TRUE;

    VkPhysicalDeviceMaintenance5FeaturesKHR m5_feat{};
    m5_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
    m5_feat.maintenance5 = VK_TRUE;
    m5_feat.pNext = &pccc_feat;

    VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl_feat{};
    gpl_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT;
    gpl_feat.graphicsPipelineLibrary = VK_TRUE;
    gpl_feat.pNext = has_m5 ? &m5_feat : nullptr;

    VkPhysicalDeviceDynamicRenderingFeatures dyn_feat{};
    dyn_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
    dyn_feat.dynamicRendering = VK_TRUE;
    dyn_feat.pNext = has_gpl ? &gpl_feat : (has_m5 ? static_cast<void*>(&m5_feat) : nullptr);

    VkDeviceCreateInfo dev_info{};
    dev_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_info.pNext = &dyn_feat;
    dev_info.queueCreateInfoCount = 1;
    dev_info.pQueueCreateInfos = &queue_info;
    dev_info.enabledExtensionCount = static_cast<uint32_t>(enabled_dev_exts.size());
    dev_info.ppEnabledExtensionNames = enabled_dev_exts.data();

    VkDevice device = VK_NULL_HANDLE;
    res = vkCreateDevice(physical, &dev_info, nullptr, &device);
    if (res != VK_SUCCESS) {
        return Fail("dxvk_generic vkCreateDevice", res);
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, queue_family, 0, &queue);

    constexpr uint32_t kW = 640;
    constexpr uint32_t kH = 360;

    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps);
    VkSwapchainCreateInfoKHR sc_info{};
    sc_info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sc_info.surface = surface;
    sc_info.minImageCount = caps.minImageCount;
    sc_info.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
    sc_info.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sc_info.imageExtent = {kW, kH};
    sc_info.imageArrayLayers = 1;
    sc_info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    sc_info.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sc_info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sc_info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sc_info.clipped = VK_TRUE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    res = vkCreateSwapchainKHR(device, &sc_info, nullptr, &swapchain);
    if (res != VK_SUCCESS) {
        return Fail("dxvk_generic vkCreateSwapchainKHR", res);
    }
    uint32_t sc_count = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, nullptr);
    std::vector<VkImage> sc_images(sc_count);
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, sc_images.data());

    const VkImageUsageFlags color_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                          VK_IMAGE_USAGE_SAMPLED_BIT |
                                          VK_IMAGE_USAGE_STORAGE_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkImageUsageFlags depth_usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                          VK_IMAGE_USAGE_SAMPLED_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    Image neg_vp_color = CreateImage2D(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kW, kH,
                                       color_usage, false);
    Image mrt0 = CreateImage2D(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kW, kH,
                               color_usage, false);
    Image mrt1 = CreateImage2D(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kW, kH,
                               color_usage, false);
    Image mrt2 = CreateImage2D(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kW, kH,
                               color_usage, false);
    Image mrt3 = CreateImage2D(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kW, kH,
                               color_usage, false);
    Image scene_depth = CreateImage2D(device, physical, VK_FORMAT_D32_SFLOAT, kW, kH, depth_usage,
                                      true);
    Image tonemap_color = CreateImage2D(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kW, kH,
                                        color_usage, false);
    Image gpl_out = CreateImage2D(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kW, kH,
                                  color_usage, false);
    Image m5_out = CreateImage2D(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kW, kH,
                                 color_usage, false);
    Image ui_color = CreateImage2D(device, physical, VK_FORMAT_B8G8R8A8_UNORM, kW, kH,
                                   color_usage, false);
    Image lut_mask = CreateImage2D(
        device, physical, VK_FORMAT_R8G8B8A8_UNORM, 64, 64,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, false);

    // Zero UBO for drs_scene.vert (frame=0..1, no jitter).
    VkBuffer zero_ubo_buffer = VK_NULL_HANDLE;
    VkDeviceMemory zero_ubo_memory = VK_NULL_HANDLE;
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = 256;
        bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        vkCreateBuffer(device, &bci, nullptr, &zero_ubo_buffer);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, zero_ubo_buffer, &mr);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = MemoryType(
            physical, mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(device, &mai, nullptr, &zero_ubo_memory);
        vkBindBufferMemory(device, zero_ubo_buffer, zero_ubo_memory, 0);
        void* mapped = nullptr;
        vkMapMemory(device, zero_ubo_memory, 0, 256, 0, &mapped);
        std::memset(mapped, 0, 256);
        vkUnmapMemory(device, zero_ubo_memory);
    }

    // Upload LUT/mask: top half (y < 32) = 0, bottom half (y >= 32) = 255.
    // At UV (0.75, 0.75) (or (120, 45) -> y_uv = 45/360 = 0.125 vs 0.0625 — wait: put 0 for
    // y < 12 and 255 for y >= 12 so y=45/360=0.125*64=8? Let's put 0 for y < 6 (v < 0.09375)
    // and 255 for y >= 6 (v >= 0.09375): at y=45/360=0.125, unscaled reads y=8 (255), scaled
    // by 0.5 reads y=4 (0)!).
    VkBuffer init_buffer = VK_NULL_HANDLE;
    VkDeviceMemory init_memory = VK_NULL_HANDLE;
    {
        std::vector<uint8_t> bytes(64 * 64 * 4, 0);
        for (uint32_t y = 0; y < 64; ++y) {
            const uint8_t val = y >= 6 ? 255 : 0;
            for (uint32_t x = 0; x < 64; ++x) {
                const size_t idx = (static_cast<size_t>(y) * 64 + x) * 4;
                bytes[idx + 0] = val;
                bytes[idx + 1] = val;
                bytes[idx + 2] = val;
                bytes[idx + 3] = 255;
            }
        }
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = bytes.size();
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        vkCreateBuffer(device, &bci, nullptr, &init_buffer);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, init_buffer, &mr);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = MemoryType(
            physical, mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(device, &mai, nullptr, &init_memory);
        vkBindBufferMemory(device, init_buffer, init_memory, 0);
        void* mapped = nullptr;
        vkMapMemory(device, init_memory, 0, bytes.size(), 0, &mapped);
        std::memcpy(mapped, bytes.data(), bytes.size());
        vkUnmapMemory(device, init_memory);
    }

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &sci, nullptr, &sampler);

    // Descriptor layouts and sets.
    VkDescriptorSetLayoutBinding scene_b{
        5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo scene_dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_b};
    VkDescriptorSetLayout scene_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &scene_dsl_ci, nullptr, &scene_dsl);

    VkDescriptorSetLayoutBinding one_b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                       VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo one_dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &one_b};
    VkDescriptorSetLayout one_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &one_dsl_ci, nullptr, &one_dsl);

    VkDescriptorSetLayoutBinding two_b[2] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo two_dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, two_b};
    VkDescriptorSetLayout two_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &two_dsl_ci, nullptr, &two_dsl);

    VkPushConstantRange pc_range{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1,
                                     &scene_dsl, 1, &pc_range};
    VkPipelineLayout scene_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &pl_ci, nullptr, &scene_pl);
    pl_ci.pSetLayouts = &one_dsl;
    VkPipelineLayout one_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &pl_ci, nullptr, &one_pl);
    pl_ci.pSetLayouts = &two_dsl;
    pl_ci.pushConstantRangeCount = 0;
    pl_ci.pPushConstantRanges = nullptr;
    VkPipelineLayout two_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &pl_ci, nullptr, &two_pl);
    pl_ci.setLayoutCount = 0;
    pl_ci.pSetLayouts = nullptr;
    VkPipelineLayout empty_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &pl_ci, nullptr, &empty_pl);

    // Push-descriptor layout + update template for separate SAMPLED_IMAGE + SAMPLER.
    VkDescriptorSetLayout push_dsl = VK_NULL_HANDLE;
    VkPipelineLayout push_pl = VK_NULL_HANDLE;
    VkDescriptorUpdateTemplate push_tmpl = VK_NULL_HANDLE;
    auto push_with_tmpl_fn = reinterpret_cast<PFN_vkCmdPushDescriptorSetWithTemplateKHR>(
        vkGetDeviceProcAddr(device, "vkCmdPushDescriptorSetWithTemplateKHR"));
    if (has_push_desc && push_with_tmpl_fn != nullptr) {
        VkDescriptorSetLayoutBinding push_b[4] = {
            {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo push_dsl_ci{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
            VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, 4, push_b};
        vkCreateDescriptorSetLayout(device, &push_dsl_ci, nullptr, &push_dsl);
        VkPipelineLayoutCreateInfo push_pl_ci{
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &push_dsl, 0, nullptr};
        vkCreatePipelineLayout(device, &push_pl_ci, nullptr, &push_pl);
        VkDescriptorUpdateTemplateEntry tmpl_entries[3] = {
            {0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 0, sizeof(VkDescriptorImageInfo)},
            {1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLER, sizeof(VkDescriptorImageInfo),
             sizeof(VkDescriptorImageInfo)},
            {2, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2 * sizeof(VkDescriptorImageInfo),
             sizeof(VkDescriptorImageInfo)},
        };
        VkDescriptorUpdateTemplateCreateInfo tmpl_ci{
            VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
            nullptr,
            0,
            3,
            tmpl_entries,
            VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS_KHR,
            push_dsl,
            VK_PIPELINE_BIND_POINT_GRAPHICS,
            push_pl,
            0};
        vkCreateDescriptorUpdateTemplate(device, &tmpl_ci, nullptr, &push_tmpl);
    }

    VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
    };
    VkDescriptorPoolCreateInfo dp_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 8, 2,
                                     pool_sizes};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &dp_ci, nullptr, &dp);

    VkDescriptorSet scene_set = VK_NULL_HANDLE;
    VkDescriptorSet mrt0_set = VK_NULL_HANDLE;
    VkDescriptorSet tonemap_set = VK_NULL_HANDLE;
    VkDescriptorSet gpl_set = VK_NULL_HANDLE;
    auto alloc_set = [&](VkDescriptorSetLayout dsl) {
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp,
                                        1, &dsl};
        VkDescriptorSet s = VK_NULL_HANDLE;
        vkAllocateDescriptorSets(device, &dai, &s);
        return s;
    };
    scene_set = alloc_set(scene_dsl);
    mrt0_set = alloc_set(one_dsl);
    tonemap_set = alloc_set(one_dsl);
    gpl_set = alloc_set(two_dsl);

    VkDescriptorBufferInfo ubo_info{zero_ubo_buffer, 0, 256};
    VkDescriptorImageInfo mrt0_ii{sampler, mrt0.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo tonemap_ii{sampler, tonemap_color.view,
                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo lut_ii{sampler, lut_mask.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet writes[5]{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_set, 5, 0, 1,
                 VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &ubo_info, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mrt0_set, 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &mrt0_ii, nullptr, nullptr};
    writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, tonemap_set, 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &tonemap_ii, nullptr, nullptr};
    writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, gpl_set, 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &tonemap_ii, nullptr, nullptr};
    writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, gpl_set, 1, 0, 1,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lut_ii, nullptr, nullptr};
    vkUpdateDescriptorSets(device, 5, writes, 0, nullptr);

    VkShaderModule vert_mod = CreateModule(device, ReadSpirv(vert_path));
    VkShaderModule scene_frag = CreateModule(device, ReadSpirv(scene_frag_path));
    VkShaderModule mrt_frag = CreateModule(device, ReadSpirv(mrt_frag_path));
    VkShaderModule tonemap_frag = CreateModule(device, ReadSpirv(tonemap_frag_path));
    VkShaderModule alpha_frag = CreateModule(device, ReadSpirv(alpha_frag_path));
    VkShaderModule blend2d_frag = CreateModule(device, ReadSpirv(blend2d_frag_path));
    VkShaderModule ui_frag = CreateModule(device, ReadSpirv(ui_frag_path));

    const VkFormat hdr_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkFormat bgra_fmt = VK_FORMAT_B8G8R8A8_UNORM;
    const VkFormat d32_fmt = VK_FORMAT_D32_SFLOAT;

    auto make_pipe = [&](VkShaderModule fs, const VkFormat* colors, uint32_t color_count,
                         VkFormat depth_fmt, bool depth_test, bool depth_write, bool blend,
                         VkPipelineLayout layout) {
        VkPipelineShaderStageCreateInfo st[2]{};
        st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        st[0].module = vert_mod;
        st[0].pName = "main";
        st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        st[1].module = fs;
        st[1].pName = "main";
        VkPipelineVertexInputStateCreateInfo vi{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkPipelineViewportStateCreateInfo vp{
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1,
            nullptr};
        VkPipelineRasterizationStateCreateInfo rs{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = depth_test ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = depth_write ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        std::vector<VkPipelineColorBlendAttachmentState> cbas(color_count);
        for (auto& cba : cbas) {
            cba.blendEnable = blend ? VK_TRUE : VK_FALSE;
            cba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            cba.dstColorBlendFactor = blend ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ZERO;
            cba.colorBlendOp = VK_BLEND_OP_ADD;
            cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            cba.alphaBlendOp = VK_BLEND_OP_ADD;
            cba.colorWriteMask = 0xf;
        }
        VkPipelineColorBlendStateCreateInfo cb{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE,
            VK_LOGIC_OP_COPY, color_count, cbas.data()};
        VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{
            VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyn_states};
        VkPipelineRenderingCreateInfo rend{
            VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, color_count, colors,
            depth_fmt, VK_FORMAT_UNDEFINED};
        VkGraphicsPipelineCreateInfo gp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rend};
        gp.stageCount = 2;
        gp.pStages = st;
        gp.pVertexInputState = &vi;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vp;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pDepthStencilState = &ds;
        gp.pColorBlendState = &cb;
        gp.pDynamicState = &dyn;
        gp.layout = layout;
        VkPipeline pipe = VK_NULL_HANDLE;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp, nullptr, &pipe);
        return pipe;
    };

    const VkFormat mrt_fmts[4] = {hdr_fmt, hdr_fmt, hdr_fmt, hdr_fmt};
    VkPipeline scene_pipe = make_pipe(scene_frag, &hdr_fmt, 1, d32_fmt, true, true, false, scene_pl);
    VkPipeline mrt_pipe = make_pipe(mrt_frag, mrt_fmts, 4, d32_fmt, true, true, false, empty_pl);
    VkPipeline mid3d_blend_pipe =
        make_pipe(blend2d_frag, &hdr_fmt, 1, d32_fmt, false, false, true, empty_pl);
    VkPipeline tonemap_pipe =
        make_pipe(tonemap_frag, &hdr_fmt, 1, d32_fmt, false, false, false, one_pl);
    VkPipeline ui_pipe = make_pipe(ui_frag, &bgra_fmt, 1, VK_FORMAT_UNDEFINED, false, false, true,
                                   one_pl);

    // Optional GPL-linked pipeline (vertex lib + fragment lib + fragment output lib).
    VkPipeline gpl_vi_lib = VK_NULL_HANDLE;
    VkPipeline gpl_pre_lib = VK_NULL_HANDLE;
    VkPipeline gpl_fs_lib = VK_NULL_HANDLE;
    VkPipeline gpl_fo_lib = VK_NULL_HANDLE;
    VkPipeline gpl_linked_pipe = VK_NULL_HANDLE;
    VkPipeline gpl_m5_pre_lib = VK_NULL_HANDLE;
    VkPipeline gpl_m5_fs_lib = VK_NULL_HANDLE;
    VkPipeline gpl_m5_linked_pipe = VK_NULL_HANDLE;
    std::vector<uint32_t> sep_sampler_words;
    if (sep_sampler_frag_path != nullptr && has_gpl && has_m5 && push_tmpl != VK_NULL_HANDLE) {
        sep_sampler_words = ReadSpirv(sep_sampler_frag_path);
    }
    if (has_gpl) {
        VkGraphicsPipelineLibraryCreateInfoEXT vi_gpl{
            VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, nullptr,
            VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT};
        VkPipelineVertexInputStateCreateInfo vi{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkGraphicsPipelineCreateInfo vi_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &vi_gpl};
        vi_ci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
        vi_ci.pVertexInputState = &vi;
        vi_ci.pInputAssemblyState = &ia;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &vi_ci, nullptr, &gpl_vi_lib);

        VkGraphicsPipelineLibraryCreateInfoEXT pre_gpl{
            VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, nullptr,
            VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT};
        VkPipelineShaderStageCreateInfo vs_st{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
            VK_SHADER_STAGE_VERTEX_BIT, vert_mod, "main"};
        VkPipelineViewportStateCreateInfo vp{
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1,
            nullptr};
        VkPipelineRasterizationStateCreateInfo rs{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{
            VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyn_states};
        VkGraphicsPipelineCreateInfo pre_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                                            &pre_gpl};
        pre_ci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
        pre_ci.stageCount = 1;
        pre_ci.pStages = &vs_st;
        pre_ci.pViewportState = &vp;
        pre_ci.pRasterizationState = &rs;
        pre_ci.pDynamicState = &dyn;
        pre_ci.layout = two_pl;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pre_ci, nullptr, &gpl_pre_lib);

        VkGraphicsPipelineLibraryCreateInfoEXT fs_gpl{
            VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, nullptr,
            VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT};
        VkPipelineShaderStageCreateInfo fs_st{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
            VK_SHADER_STAGE_FRAGMENT_BIT, alpha_frag, "main"};
        VkPipelineMultisampleStateCreateInfo ms{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkGraphicsPipelineCreateInfo fs_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &fs_gpl};
        fs_ci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
        fs_ci.stageCount = 1;
        fs_ci.pStages = &fs_st;
        fs_ci.pMultisampleState = &ms;
        fs_ci.pDepthStencilState = &ds;
        fs_ci.layout = two_pl;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &fs_ci, nullptr, &gpl_fs_lib);

        VkPipelineRenderingCreateInfo rend{
            VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, 1, &hdr_fmt,
            VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED};
        VkGraphicsPipelineLibraryCreateInfoEXT fo_gpl{
            VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, &rend,
            VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT};
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xf;
        VkPipelineColorBlendStateCreateInfo cb{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE,
            VK_LOGIC_OP_COPY, 1, &cba};
        VkGraphicsPipelineCreateInfo fo_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &fo_gpl};
        fo_ci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
        fo_ci.pMultisampleState = &ms;
        fo_ci.pColorBlendState = &cb;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &fo_ci, nullptr, &gpl_fo_lib);

        VkPipeline libs[4] = {gpl_vi_lib, gpl_pre_lib, gpl_fs_lib, gpl_fo_lib};
        VkPipelineLibraryCreateInfoKHR link_info{
            VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR, nullptr, 4, libs};
        VkGraphicsPipelineCreateInfo link_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                                             &link_info};
        link_ci.layout = two_pl;
        if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &link_ci, nullptr,
                                      &gpl_linked_pipe) != VK_SUCCESS) {
            gpl_linked_pipe = VK_NULL_HANDLE;
        }
        if (!sep_sampler_words.empty()) {
            VkGraphicsPipelineCreateInfo m5_pre_ci = pre_ci;
            m5_pre_ci.layout = push_pl;
            vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &m5_pre_ci, nullptr,
                                      &gpl_m5_pre_lib);
            VkShaderModuleCreateInfo inline_sm{
                VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                sep_sampler_words.size() * 4, sep_sampler_words.data()};
            VkPipelineShaderStageCreateInfo m5_fs_st{
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &inline_sm, 0,
                VK_SHADER_STAGE_FRAGMENT_BIT, VK_NULL_HANDLE, "main"};
            VkGraphicsPipelineCreateInfo m5_fs_ci = fs_ci;
            m5_fs_ci.pStages = &m5_fs_st;
            m5_fs_ci.layout = push_pl;
            if (gpl_m5_pre_lib != VK_NULL_HANDLE &&
                vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &m5_fs_ci, nullptr,
                                          &gpl_m5_fs_lib) == VK_SUCCESS) {
                VkPipeline m5_libs[4] = {gpl_vi_lib, gpl_m5_pre_lib, gpl_m5_fs_lib, gpl_fo_lib};
                VkPipelineLibraryCreateInfoKHR m5_link_info{
                    VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR, nullptr, 4, m5_libs};
                VkGraphicsPipelineCreateInfo m5_link_ci{
                    VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &m5_link_info};
                m5_link_ci.layout = push_pl;
                if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &m5_link_ci, nullptr,
                                              &gpl_m5_linked_pipe) != VK_SUCCESS) {
                    gpl_m5_linked_pipe = VK_NULL_HANDLE;
                }
            }
        }
    }

    VkCommandPoolCreateInfo cp_ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                  VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queue_family};
    VkCommandPool cp = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &cp_ci, nullptr, &cp);
    VkCommandBufferAllocateInfo cba_i{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp,
                                      VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &cba_i, &cmd);

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence acq_fence = VK_NULL_HANDLE;
    vkCreateFence(device, &fci, nullptr, &acq_fence);

    // Upload LUT mask once.
    {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd, &bi);
        Barrier(cmd, {ImageBarrier(lut_mask.image, lut_mask.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)});
        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {64, 64, 1};
        vkCmdCopyBufferToImage(cmd, init_buffer, lut_mask.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
        Barrier(cmd, {ImageBarrier(lut_mask.image, lut_mask.format,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
    }

    // DXVK negative viewport height: y = kH, height = -kH.
    const VkViewport neg_vp{0.0f, static_cast<float>(kH), static_cast<float>(kW),
                            -static_cast<float>(kH), 0.0f, 1.0f};
    const VkViewport full_vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f,
                             1.0f};
    const VkRect2D full_sc{{0, 0}, {kW, kH}};

    uint32_t sc_idx = 0;
    vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, VK_NULL_HANDLE, acq_fence, &sc_idx);
    vkWaitForFences(device, 1, &acq_fence, VK_TRUE, UINT64_MAX);
    vkResetFences(device, 1, &acq_fence);

    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cmd, &bi);
    Barrier(cmd, {
        ImageBarrier(neg_vp_color.image, neg_vp_color.format, VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        ImageBarrier(mrt0.image, mrt0.format, VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        ImageBarrier(mrt1.image, mrt1.format, VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        ImageBarrier(mrt2.image, mrt2.format, VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        ImageBarrier(mrt3.image, mrt3.format, VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        ImageBarrier(scene_depth.image, scene_depth.format, VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ImageBarrier(tonemap_color.image, tonemap_color.format, VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        ImageBarrier(gpl_out.image, gpl_out.format, VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        ImageBarrier(m5_out.image, m5_out.format, VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        ImageBarrier(ui_color.image, ui_color.format, VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        ImageBarrier(sc_images[sc_idx], VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
    });

    // Pass 1: 3D scene with DXVK negative viewport height (y=360, h=-360).
    {
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = neg_vp_color.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        da.imageView = scene_depth.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil = {0.5f, 0};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, full_sc, 1, 0, 1, &ca, &da};
        vkCmdBeginRendering(cmd, &ri);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1, &scene_set, 0,
                                nullptr);
        const float pc_zero[8] = {};
        vkCmdPushConstants(cmd, scene_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pc_zero);
        vkCmdSetViewport(cmd, 0, 1, &neg_vp);
        vkCmdSetScissor(cmd, 0, 1, &full_sc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    }

    // Pass 2: MRT G-buffer (4 color attachments + depth).
    {
        VkRenderingAttachmentInfo cas[4]{};
        const VkImageView mrt_views[4] = {mrt0.view, mrt1.view, mrt2.view, mrt3.view};
        for (int i = 0; i < 4; ++i) {
            cas[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            cas[i].imageView = mrt_views[i];
            cas[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            cas[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            cas[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        }
        VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        da.imageView = scene_depth.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, full_sc, 1, 0, 4, cas, &da};
        vkCmdBeginRendering(cmd, &ri);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mrt_pipe);
        vkCmdSetViewport(cmd, 0, 1, &neg_vp);
        vkCmdSetScissor(cmd, 0, 1, &full_sc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    }

    // Pass 3: ui_2d-like blended pass WITH depth attachment right after MRT G-buffer.
    // Must NOT trigger pre-UI / MRT skip or break DRS compression for Pass 4.
    {
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = mrt0.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        da.imageView = scene_depth.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, full_sc, 1, 0, 1, &ca, &da};
        vkCmdBeginRendering(cmd, &ri);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mid3d_blend_pipe);
        vkCmdSetViewport(cmd, 0, 1, &neg_vp);
        vkCmdSetScissor(cmd, 0, 1, &full_sc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    }

    Barrier(cmd, {ImageBarrier(mrt0.image, mrt0.format, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});

    // Pass 4: single-target 3D tonemap/composite pass with depth=1 -> MUST stay compressed (320x180)
    // and become last_drs_color.
    {
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = tonemap_color.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        da.imageView = scene_depth.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, full_sc, 1, 0, 1, &ca, &da};
        vkCmdBeginRendering(cmd, &ri);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, tonemap_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, one_pl, 0, 1, &mrt0_set, 0,
                                nullptr);
        vkCmdSetViewport(cmd, 0, 1, &neg_vp);
        vkCmdSetScissor(cmd, 0, 1, &full_sc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    }

    Barrier(cmd,
            {ImageBarrier(tonemap_color.image, tonemap_color.format,
                          VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});

    // Optional Pass 4b: GPL-linked pipeline sampling DRS RT (binding 0) + non-DRS LUT (binding 1).
    if (gpl_linked_pipe != VK_NULL_HANDLE) {
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = gpl_out.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, full_sc, 1, 0, 1, &ca,
                           nullptr};
        vkCmdBeginRendering(cmd, &ri);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gpl_linked_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, two_pl, 0, 1, &gpl_set, 0,
                                nullptr);
        vkCmdSetViewport(cmd, 0, 1, &full_vp);
        vkCmdSetScissor(cmd, 0, 1, &full_sc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    }

    // Optional Pass 4c: GPL + maintenance5 inline VkShaderModuleCreateInfo + separate
    // SAMPLED_IMAGE/SAMPLER + vkCmdPushDescriptorSetWithTemplateKHR (plus UBO-only push template
    // on the same compatible layout between draws to verify UBO-only updates do not break or
    // invalidate the image mask cache).
    VkDescriptorUpdateTemplate ubo_push_tmpl = VK_NULL_HANDLE;
    if (has_push_desc && push_with_tmpl_fn != nullptr && push_dsl != VK_NULL_HANDLE &&
        push_pl != VK_NULL_HANDLE) {
        VkDescriptorUpdateTemplateEntry ubo_entry{3, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 0,
                                                  sizeof(VkDescriptorBufferInfo)};
        VkDescriptorUpdateTemplateCreateInfo tmpl_ci{
            VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
            nullptr,
            0,
            1,
            &ubo_entry,
            VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS_KHR,
            push_dsl,
            VK_PIPELINE_BIND_POINT_GRAPHICS,
            push_pl,
            0};
        vkCreateDescriptorUpdateTemplate(device, &tmpl_ci, nullptr, &ubo_push_tmpl);
    }
    if (gpl_m5_linked_pipe != VK_NULL_HANDLE) {
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = m5_out.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, full_sc, 1, 0, 1, &ca,
                           nullptr};
        vkCmdBeginRendering(cmd, &ri);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gpl_m5_linked_pipe);
        VkDescriptorImageInfo push_imgs[3] = {
            {VK_NULL_HANDLE, tonemap_color.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED},
            {VK_NULL_HANDLE, lut_mask.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        };
        push_with_tmpl_fn(cmd, push_tmpl, push_pl, 0, push_imgs);
        vkCmdSetViewport(cmd, 0, 1, &full_vp);
        vkCmdSetScissor(cmd, 0, 1, &full_sc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        if (ubo_push_tmpl != VK_NULL_HANDLE) {
            VkDescriptorBufferInfo ubo_push_info{zero_ubo_buffer, 0, 256};
            push_with_tmpl_fn(cmd, ubo_push_tmpl, push_pl, 0, &ubo_push_info);
            vkCmdDraw(cmd, 3, 1, 0, 0);
        }
        vkCmdEndRendering(cmd);
    }
    if (ubo_push_tmpl != VK_NULL_HANDLE) {
        vkDestroyDescriptorUpdateTemplate(device, ubo_push_tmpl, nullptr);
    }

    Barrier(cmd, {ImageBarrier(scene_depth.image, scene_depth.format,
                               VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});

    // Pass 5: real ui_2d pass (no depth) -> triggers pre-UI upscaler on tonemap_color!
    {
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = ui_color.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO, nullptr, 0, full_sc, 1, 0, 1, &ca,
                           nullptr};
        vkCmdBeginRendering(cmd, &ri);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, one_pl, 0, 1, &tonemap_set,
                                0, nullptr);
        const float pc_zero[8] = {};
        vkCmdPushConstants(cmd, one_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pc_zero);
        vkCmdSetViewport(cmd, 0, 1, &full_vp);
        vkCmdSetScissor(cmd, 0, 1, &full_sc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    }

    vkEndCommandBuffer(cmd);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
    res = vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    if (res != VK_SUCCESS) {
        return Fail("dxvk_generic submit", res);
    }
    vkQueueWaitIdle(queue);

    VkPresentInfoKHR pres{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, nullptr, 0, nullptr, 1, &swapchain,
                          &sc_idx, nullptr};
    vkQueuePresentKHR(queue, &pres);
    vkQueueWaitIdle(queue);

    auto read_img = [&](const Image& img, VkImageLayout layout, ImageData* out) {
        const VkDeviceSize size = static_cast<VkDeviceSize>(img.width) * img.height * 8;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size,
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        vkCreateBuffer(device, &bci, nullptr, &buffer);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, buffer, &mr);
        VkMemoryAllocateInfo mai{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            MemoryType(physical, mr.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        vkAllocateMemory(device, &mai, nullptr, &memory);
        vkBindBufferMemory(device, buffer, memory, 0);

        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo rbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd, &rbi);
        Barrier(cmd, {ImageBarrier(img.image, img.format, layout,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)});
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {img.width, img.height, 1};
        vkCmdCopyImageToBuffer(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1,
                               &region);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo rsi{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
        vkQueueSubmit(queue, 1, &rsi, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);

        void* mapped = nullptr;
        vkMapMemory(device, memory, 0, size, 0, &mapped);
        out->width = img.width;
        out->height = img.height;
        const size_t pixels = static_cast<size_t>(img.width) * img.height;
        out->rgba.resize(pixels * 4);
        const auto* half = static_cast<const uint16_t*>(mapped);
        for (size_t i = 0; i < pixels * 4; ++i) {
            out->rgba[i] = HalfToFloat(half[i]);
        }
        vkUnmapMemory(device, memory);
        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, memory, nullptr);
    };

    ImageData neg_data;
    ImageData tonemap_data;
    ImageData gpl_data;
    ImageData m5_data;
    read_img(neg_vp_color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, &neg_data);
    read_img(tonemap_color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, &tonemap_data);
    if (gpl_linked_pipe != VK_NULL_HANDLE) {
        read_img(gpl_out, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, &gpl_data);
    }
    if (gpl_m5_linked_pipe != VK_NULL_HANDLE) {
        read_img(m5_out, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, &m5_data);
    }

    const auto rgb_sum = [](const ImageData& data, uint32_t x, uint32_t y) {
        const size_t idx = (static_cast<size_t>(y) * data.width + x) * 4;
        return data.rgba[idx + 0] + data.rgba[idx + 1] + data.rgba[idx + 2];
    };
    const bool neg_vp_ok =
        rgb_sum(neg_data, 120, 45) > 0.05f && rgb_sum(neg_data, 480, 270) < 0.01f;
    const bool mid3d_depth_ok =
        gpl_m5_linked_pipe != VK_NULL_HANDLE
            ? (rgb_sum(m5_data, 480, 270) > 0.02f && rgb_sum(tonemap_data, 120, 45) > 0.05f)
            : (gpl_linked_pipe != VK_NULL_HANDLE
                   ? (rgb_sum(gpl_data, 480, 270) > 0.02f &&
                      rgb_sum(tonemap_data, 120, 45) > 0.05f)
                   : (rgb_sum(tonemap_data, 480, 270) > 0.05f));
    bool gpl_ok = true;
    if (gpl_linked_pipe != VK_NULL_HANDLE) {
        gpl_ok = rgb_sum(gpl_data, 120, 45) > 0.02f &&
                 gpl_data.rgba[(static_cast<size_t>(45) * gpl_data.width + 120) * 4 + 3] > 0.5f;
    }
    bool m5_ok = true;
    if (gpl_m5_linked_pipe != VK_NULL_HANDLE) {
        m5_ok = rgb_sum(m5_data, 120, 45) > 0.02f &&
                m5_data.rgba[(static_cast<size_t>(45) * m5_data.width + 120) * 4 + 3] > 0.5f;
    }

    vkDeviceWaitIdle(device);
    vkDestroyFence(device, acq_fence, nullptr);
    vkDestroyCommandPool(device, cp, nullptr);
    vkDestroyDescriptorPool(device, dp, nullptr);
    vkDestroySampler(device, sampler, nullptr);
    if (push_tmpl != VK_NULL_HANDLE) {
        vkDestroyDescriptorUpdateTemplate(device, push_tmpl, nullptr);
    }
    if (push_pl != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, push_pl, nullptr);
    }
    if (push_dsl != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device, push_dsl, nullptr);
    }
    if (gpl_m5_linked_pipe != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, gpl_m5_linked_pipe, nullptr);
    }
    if (gpl_m5_fs_lib != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, gpl_m5_fs_lib, nullptr);
    }
    if (gpl_m5_pre_lib != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, gpl_m5_pre_lib, nullptr);
    }
    if (gpl_linked_pipe != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, gpl_linked_pipe, nullptr);
    }
    if (gpl_vi_lib != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, gpl_vi_lib, nullptr);
    }
    if (gpl_pre_lib != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, gpl_pre_lib, nullptr);
    }
    if (gpl_fs_lib != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, gpl_fs_lib, nullptr);
    }
    if (gpl_fo_lib != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, gpl_fo_lib, nullptr);
    }
    vkDestroyPipeline(device, scene_pipe, nullptr);
    vkDestroyPipeline(device, mrt_pipe, nullptr);
    vkDestroyPipeline(device, mid3d_blend_pipe, nullptr);
    vkDestroyPipeline(device, tonemap_pipe, nullptr);
    vkDestroyPipeline(device, ui_pipe, nullptr);
    vkDestroyPipelineLayout(device, scene_pl, nullptr);
    vkDestroyPipelineLayout(device, one_pl, nullptr);
    vkDestroyPipelineLayout(device, two_pl, nullptr);
    vkDestroyPipelineLayout(device, empty_pl, nullptr);
    vkDestroyDescriptorSetLayout(device, scene_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, one_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, two_dsl, nullptr);
    vkDestroyShaderModule(device, vert_mod, nullptr);
    vkDestroyShaderModule(device, scene_frag, nullptr);
    vkDestroyShaderModule(device, mrt_frag, nullptr);
    vkDestroyShaderModule(device, tonemap_frag, nullptr);
    vkDestroyShaderModule(device, alpha_frag, nullptr);
    vkDestroyShaderModule(device, blend2d_frag, nullptr);
    vkDestroyShaderModule(device, ui_frag, nullptr);
    DestroyImage(device, &neg_vp_color);
    DestroyImage(device, &mrt0);
    DestroyImage(device, &mrt1);
    DestroyImage(device, &mrt2);
    DestroyImage(device, &mrt3);
    DestroyImage(device, &scene_depth);
    DestroyImage(device, &tonemap_color);
    DestroyImage(device, &gpl_out);
    DestroyImage(device, &m5_out);
    DestroyImage(device, &ui_color);
    DestroyImage(device, &lut_mask);
    vkDestroyBuffer(device, init_buffer, nullptr);
    vkFreeMemory(device, init_memory, nullptr);
    vkDestroyBuffer(device, zero_ubo_buffer, nullptr);
    vkFreeMemory(device, zero_ubo_memory, nullptr);
    vkDestroySwapchainKHR(device, swapchain, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);

    std::printf(
        "drs_viewport dxvk_generic: neg_vp=%s mid3d_depth_mrt=%s gpl_lut=%s m5_push_tmpl=%s\n",
        neg_vp_ok ? "ok" : "bad", mid3d_depth_ok ? "ok" : "bad",
        gpl_linked_pipe == VK_NULL_HANDLE ? "skip" : (gpl_ok ? "ok" : "bad"),
        gpl_m5_linked_pipe == VK_NULL_HANDLE ? "skip" : (m5_ok ? "ok" : "bad"));
    return (neg_vp_ok && mid3d_depth_ok && gpl_ok && m5_ok) ? 0 : 1;
}

bool InitHeadlessDeviceInstance(const char* app_name, VkInstance* out_instance,
                                VkPhysicalDevice* out_physical, VkSurfaceKHR* out_surface,
                                uint32_t* out_queue_family, bool* out_desc_heap_hidden,
                                bool* out_desc_buffer_hidden) {
    const VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, app_name, 1,
                                     nullptr, 0, VK_API_VERSION_1_3};
    const char* inst_exts[] = {VK_KHR_SURFACE_EXTENSION_NAME, "VK_EXT_headless_surface"};
    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app_info;
    instance_info.enabledExtensionCount = 2;
    instance_info.ppEnabledExtensionNames = inst_exts;

    std::vector<const char*> enabled_layers;
    if (const char* val = std::getenv("BINE_ENABLE_VALIDATION");
        val != nullptr && std::strcmp(val, "1") == 0) {
        enabled_layers.push_back("VK_LAYER_KHRONOS_validation");
    }
    if (!enabled_layers.empty()) {
        instance_info.enabledLayerCount = static_cast<uint32_t>(enabled_layers.size());
        instance_info.ppEnabledLayerNames = enabled_layers.data();
    }

    VkInstance instance = VK_NULL_HANDLE;
    VkResult res = vkCreateInstance(&instance_info, nullptr, &instance);
    if (res != VK_SUCCESS) {
        Fail("verdict vkCreateInstance", res);
        return false;
    }
    auto create_headless = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(
        vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT"));
    if (create_headless == nullptr) {
        Fail("verdict vkCreateHeadlessSurfaceEXT missing", VK_ERROR_EXTENSION_NOT_PRESENT);
        vkDestroyInstance(instance, nullptr);
        return false;
    }
    VkHeadlessSurfaceCreateInfoEXT surface_info{};
    surface_info.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    res = create_headless(instance, &surface_info, nullptr, &surface);
    if (res != VK_SUCCESS) {
        Fail("verdict vkCreateHeadlessSurfaceEXT", res);
        vkDestroyInstance(instance, nullptr);
        return false;
    }

    uint32_t physical_count = 0;
    vkEnumeratePhysicalDevices(instance, &physical_count, nullptr);
    std::vector<VkPhysicalDevice> physicals(physical_count);
    vkEnumeratePhysicalDevices(instance, &physical_count, physicals.data());
    VkPhysicalDevice physical = physicals[0];
    for (VkPhysicalDevice candidate : physicals) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(candidate, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            physical = candidate;
            break;
        }
    }

    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> dev_exts(ext_count);
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &ext_count, dev_exts.data());
    bool desc_heap_hidden = true;
    bool desc_buffer_hidden = true;
    for (const auto& ext : dev_exts) {
        if (std::strcmp(ext.extensionName, "VK_EXT_descriptor_heap") == 0) {
            desc_heap_hidden = false;
        }
        if (std::strcmp(ext.extensionName, "VK_EXT_descriptor_buffer") == 0) {
            desc_buffer_hidden = false;
        }
    }

    uint32_t queue_family = 0;
    uint32_t q_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &q_count, nullptr);
    std::vector<VkQueueFamilyProperties> q_props(q_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &q_count, q_props.data());
    for (uint32_t i = 0; i < q_count; ++i) {
        if ((q_props[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            queue_family = i;
            break;
        }
    }

    *out_instance = instance;
    *out_physical = physical;
    *out_surface = surface;
    *out_queue_family = queue_family;
    if (out_desc_heap_hidden != nullptr) {
        *out_desc_heap_hidden = desc_heap_hidden;
    }
    if (out_desc_buffer_hidden != nullptr) {
        *out_desc_buffer_hidden = desc_buffer_hidden;
    }
    return true;
}

int RunVerdictTest(const char* vert_path, const char* scene_frag_path, const char* mrt_frag_path,
                   const char* ui_frag_path, bool expect_veto) {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    bool desc_heap_hidden = true;
    bool desc_buffer_hidden = true;
    if (!InitHeadlessDeviceInstance("bine-drs-verdict", &instance, &physical, &surface,
                                    &queue_family, &desc_heap_hidden, &desc_buffer_hidden)) {
        return 1;
    }
    // BINE_DRS_HIDE_DESCRIPTOR_BUFFER is still 1 by default (VK_EXT_descriptor_heap is no longer
    // hidden by default).
    (void)desc_heap_hidden;

    constexpr uint32_t kW = 640;
    constexpr uint32_t kH = 360;
    const auto vert_code = ReadSpirv(vert_path);
    const auto scene_frag_code = ReadSpirv(scene_frag_path);
    const auto mrt_frag_code = ReadSpirv(mrt_frag_path);
    const auto ui_frag_code = ReadSpirv(ui_frag_path);

    auto run_device_scenario = [&](bool check_pre_swapchain, bool use_format_break,
                                   bool* out_pre_sc_ok, bool* out_post_veto_full) -> bool {
        const float prio = 1.0f;
        VkDeviceQueueCreateInfo queue_info{};
        queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queue_info.queueFamilyIndex = queue_family;
        queue_info.queueCount = 1;
        queue_info.pQueuePriorities = &prio;
        const char* enabled_dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
        VkPhysicalDeviceDynamicRenderingFeatures dyn_feat{};
        dyn_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
        dyn_feat.dynamicRendering = VK_TRUE;
        VkDeviceCreateInfo dev_info{};
        dev_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dev_info.pNext = &dyn_feat;
        dev_info.queueCreateInfoCount = 1;
        dev_info.pQueueCreateInfos = &queue_info;
        dev_info.enabledExtensionCount = 1;
        dev_info.ppEnabledExtensionNames = enabled_dev_exts;

        VkDevice device = VK_NULL_HANDLE;
        if (vkCreateDevice(physical, &dev_info, nullptr, &device) != VK_SUCCESS) {
            return false;
        }
        VkQueue queue = VK_NULL_HANDLE;
        vkGetDeviceQueue(device, queue_family, 0, &queue);

        VkCommandPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                        VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                        queue_family};
        VkCommandPool pool = VK_NULL_HANDLE;
        vkCreateCommandPool(device, &pool_ci, nullptr, &pool);
        VkCommandBufferAllocateInfo cmd_ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                           pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        vkAllocateCommandBuffers(device, &cmd_ai, &cmd);

        VkShaderModule vert_mod = CreateModule(device, vert_code);
        VkShaderModule scene_frag = CreateModule(device, scene_frag_code);
        VkShaderModule mrt_frag = CreateModule(device, mrt_frag_code);
        VkShaderModule ui_frag = CreateModule(device, ui_frag_code);

        VkBuffer ubo_buf = VK_NULL_HANDLE;
        VkDeviceMemory ubo_mem = VK_NULL_HANDLE;
        {
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 256,
                                   VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE,
                                   0, nullptr};
            vkCreateBuffer(device, &bci, nullptr, &ubo_buf);
            VkMemoryRequirements mr{};
            vkGetBufferMemoryRequirements(device, ubo_buf, &mr);
            VkMemoryAllocateInfo mai{
                VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                MemoryType(physical, mr.memoryTypeBits,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            vkAllocateMemory(device, &mai, nullptr, &ubo_mem);
            vkBindBufferMemory(device, ubo_buf, ubo_mem, 0);
            void* p = nullptr;
            vkMapMemory(device, ubo_mem, 0, 256, 0, &p);
            std::memset(p, 0, 256);
            vkUnmapMemory(device, ubo_mem);
        }

        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_NEAREST;
        sci.minFilter = VK_FILTER_NEAREST;
        VkSampler sampler = VK_NULL_HANDLE;
        vkCreateSampler(device, &sci, nullptr, &sampler);

        VkDescriptorSetLayoutBinding scene_b{
            5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo scene_dsl_ci{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_b};
        VkDescriptorSetLayout scene_dsl = VK_NULL_HANDLE;
        vkCreateDescriptorSetLayout(device, &scene_dsl_ci, nullptr, &scene_dsl);

        VkDescriptorSetLayoutBinding ui_b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                          VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ui_dsl_ci{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &ui_b};
        VkDescriptorSetLayout ui_dsl = VK_NULL_HANDLE;
        vkCreateDescriptorSetLayout(device, &ui_dsl_ci, nullptr, &ui_dsl);

        VkPushConstantRange scene_pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
        VkPipelineLayoutCreateInfo scene_pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                               nullptr, 0, 1, &scene_dsl, 1, &scene_pcr};
        VkPipelineLayout scene_pl = VK_NULL_HANDLE;
        vkCreatePipelineLayout(device, &scene_pl_ci, nullptr, &scene_pl);

        VkPipelineLayoutCreateInfo mrt_pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        VkPipelineLayout mrt_pl = VK_NULL_HANDLE;
        vkCreatePipelineLayout(device, &mrt_pl_ci, nullptr, &mrt_pl);

        VkPushConstantRange ui_pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
        VkPipelineLayoutCreateInfo ui_pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr,
                                            0, 1, &ui_dsl, 1, &ui_pcr};
        VkPipelineLayout ui_pl = VK_NULL_HANDLE;
        vkCreatePipelineLayout(device, &ui_pl_ci, nullptr, &ui_pl);

        VkDescriptorPoolSize pool_sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
                                             {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2}};
        VkDescriptorPoolCreateInfo dp_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0,
                                         4, 2, pool_sizes};
        VkDescriptorPool dp = VK_NULL_HANDLE;
        vkCreateDescriptorPool(device, &dp_ci, nullptr, &dp);

        VkDescriptorSet scene_ds = VK_NULL_HANDLE;
        VkDescriptorSet ui_ds = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr,
                                          dp, 1, &scene_dsl};
        vkAllocateDescriptorSets(device, &ds_ai, &scene_ds);
        ds_ai.pSetLayouts = &ui_dsl;
        vkAllocateDescriptorSets(device, &ds_ai, &ui_ds);

        VkDescriptorBufferInfo dbi{ubo_buf, 0, 256};
        VkWriteDescriptorSet w_ubo{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                   nullptr,
                                   scene_ds,
                                   5,
                                   0,
                                   1,
                                   VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                   nullptr,
                                   &dbi,
                                   nullptr};
        vkUpdateDescriptorSets(device, 1, &w_ubo, 0, nullptr);

        auto make_pipe = [&](VkShaderModule frag, VkPipelineLayout layout,
                             const VkFormat* color_fmts, uint32_t color_count,
                             VkFormat depth_fmt) {
            VkPipelineShaderStageCreateInfo stages[2]{};
            stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = vert_mod;
            stages[0].pName = "main";
            stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = frag;
            stages[1].pName = "main";

            VkPipelineVertexInputStateCreateInfo vi{
                VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{
                VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
                VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
            VkPipelineViewportStateCreateInfo vp{
                VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1,
                nullptr};
            VkPipelineRasterizationStateCreateInfo rs{
                VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL;
            rs.cullMode = VK_CULL_MODE_NONE;
            rs.lineWidth = 1.0f;
            VkPipelineMultisampleStateCreateInfo ms{
                VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
            ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
            VkPipelineDepthStencilStateCreateInfo ds{
                VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            ds.depthTestEnable = depth_fmt != VK_FORMAT_UNDEFINED ? VK_TRUE : VK_FALSE;
            ds.depthWriteEnable = depth_fmt != VK_FORMAT_UNDEFINED ? VK_TRUE : VK_FALSE;
            ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
            std::vector<VkPipelineColorBlendAttachmentState> cbas(color_count);
            for (auto& cba : cbas) {
                cba.colorWriteMask = 0xF;
            }
            VkPipelineColorBlendStateCreateInfo cb{
                VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE,
                VK_LOGIC_OP_COPY, color_count, cbas.data()};
            VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
            VkPipelineDynamicStateCreateInfo dyn{
                VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyn_states};
            VkPipelineRenderingCreateInfo rend_ci{
                VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, color_count,
                color_fmts, depth_fmt, VK_FORMAT_UNDEFINED};
            VkGraphicsPipelineCreateInfo gp_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gp_ci.pNext = &rend_ci;
            gp_ci.stageCount = 2;
            gp_ci.pStages = stages;
            gp_ci.pVertexInputState = &vi;
            gp_ci.pInputAssemblyState = &ia;
            gp_ci.pViewportState = &vp;
            gp_ci.pRasterizationState = &rs;
            gp_ci.pMultisampleState = &ms;
            gp_ci.pDepthStencilState = &ds;
            gp_ci.pColorBlendState = &cb;
            gp_ci.pDynamicState = &dyn;
            gp_ci.layout = layout;
            VkPipeline pipe = VK_NULL_HANDLE;
            vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp_ci, nullptr, &pipe);
            return pipe;
        };

        const VkFormat rgba16f = VK_FORMAT_R16G16B16A16_SFLOAT;
        const VkFormat mrt_fmts[2] = {rgba16f, rgba16f};
        const VkFormat unsupported_fmt = VK_FORMAT_R5G6B5_UNORM_PACK16;
        const VkFormat sc_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkPipeline scene_pipe =
            make_pipe(scene_frag, scene_pl, &rgba16f, 1, VK_FORMAT_D32_SFLOAT);
        VkPipeline mrt_pipe = make_pipe(mrt_frag, mrt_pl, mrt_fmts, 2, VK_FORMAT_D32_SFLOAT);
        VkPipeline bad_pipe =
            make_pipe(scene_frag, scene_pl, &unsupported_fmt, 1, VK_FORMAT_UNDEFINED);
        VkPipeline ui_pipe = make_pipe(ui_frag, ui_pl, &sc_fmt, 1, VK_FORMAT_UNDEFINED);

        Image pre_sc_color = CreateImage2D(
            device, physical, rgba16f, kW, kH,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            false);
        Image scene_color = CreateImage2D(
            device, physical, rgba16f, kW, kH,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            false);
        Image mrt0 = CreateImage2D(
            device, physical, rgba16f, kW, kH,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            false);
        Image mrt1 = CreateImage2D(device, physical, rgba16f, kW, kH,
                                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                   false);
        Image bad_color = CreateImage2D(
            device, physical, unsupported_fmt, kW, kH,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, false);
        Image depth = CreateImage2D(device, physical, VK_FORMAT_D32_SFLOAT, kW, kH,
                                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, true);

        VkDescriptorImageInfo dii{sampler, scene_color.view,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet w_ui{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                  nullptr,
                                  ui_ds,
                                  0,
                                  0,
                                  1,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  &dii,
                                  nullptr,
                                  nullptr};
        vkUpdateDescriptorSets(device, 1, &w_ui, 0, nullptr);

        auto read_alpha_at_500_300 = [&](const Image& img, VkImageLayout layout) -> float {
            const VkDeviceSize size = static_cast<VkDeviceSize>(img.width) * img.height * 8;
            VkBuffer buf = VK_NULL_HANDLE;
            VkDeviceMemory mem = VK_NULL_HANDLE;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size,
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE,
                                   0, nullptr};
            vkCreateBuffer(device, &bci, nullptr, &buf);
            VkMemoryRequirements mr{};
            vkGetBufferMemoryRequirements(device, buf, &mr);
            VkMemoryAllocateInfo mai{
                VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                MemoryType(physical, mr.memoryTypeBits,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            vkAllocateMemory(device, &mai, nullptr, &mem);
            vkBindBufferMemory(device, buf, mem, 0);

            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cmd, &bi);
            Barrier(cmd, {ImageBarrier(img.image, img.format, layout,
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)});
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {img.width, img.height, 1};
            vkCmdCopyImageToBuffer(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1,
                                   &region);
            vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
            vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue);

            void* mapped = nullptr;
            vkMapMemory(device, mem, 0, size, 0, &mapped);
            const auto* half = static_cast<const uint16_t*>(mapped);
            const size_t idx = (static_cast<size_t>(300) * img.width + 500) * 4 + 3;
            const float alpha = HalfToFloat(half[idx]);
            vkUnmapMemory(device, mem);
            vkDestroyBuffer(device, buf, nullptr);
            vkFreeMemory(device, mem, nullptr);
            return alpha;
        };

        auto begin_draw_scene = [&](VkImage img, VkImageView view, VkFormat fmt,
                                    VkPipeline pipe, bool with_depth) {
            Barrier(cmd, {ImageBarrier(img, fmt, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
            if (with_depth) {
                Barrier(cmd,
                        {ImageBarrier(depth.image, depth.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                      VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
            }
            VkRenderingAttachmentInfo col_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            col_att.imageView = view;
            col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            col_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingAttachmentInfo dep_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            dep_att.imageView = depth.view;
            dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            dep_att.clearValue.depthStencil = {1.0f, 0};
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, {kW, kH}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &col_att;
            ri.pDepthAttachment = with_depth ? &dep_att : nullptr;
            vkCmdBeginRendering(cmd, &ri);
            VkViewport vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {kW, kH}};
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1,
                                    &scene_ds, 0, nullptr);
            const float pc[8] = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            vkCmdPushConstants(cmd, scene_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), pc);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
        };

        // Case 3: Before swapchain creation, DRS must be inactive (full 640x360 drawn).
        if (check_pre_swapchain) {
            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cmd, &bi);
            begin_draw_scene(pre_sc_color.image, pre_sc_color.view, rgba16f, scene_pipe, true);
            vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
            vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue);
            const float a =
                read_alpha_at_500_300(pre_sc_color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            *out_pre_sc_ok = a > 0.9f;
        }

        // Create 640x360 swapchain.
        VkSurfaceCapabilitiesKHR caps{};
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps);
        VkSwapchainCreateInfoKHR sc_ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
        sc_ci.surface = surface;
        sc_ci.minImageCount = std::max<uint32_t>(2u, caps.minImageCount);
        sc_ci.imageFormat = sc_fmt;
        sc_ci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        sc_ci.imageExtent = {kW, kH};
        sc_ci.imageArrayLayers = 1;
        sc_ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        sc_ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        sc_ci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
        sc_ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        sc_ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
        sc_ci.clipped = VK_TRUE;
        VkSwapchainKHR swapchain = VK_NULL_HANDLE;
        vkCreateSwapchainKHR(device, &sc_ci, nullptr, &swapchain);
        uint32_t sc_count = 0;
        vkGetSwapchainImagesKHR(device, swapchain, &sc_count, nullptr);
        std::vector<VkImage> sc_imgs(sc_count);
        vkGetSwapchainImagesKHR(device, swapchain, &sc_count, sc_imgs.data());
        std::vector<VkImageView> sc_views(sc_count, VK_NULL_HANDLE);
        for (uint32_t i = 0; i < sc_count; ++i) {
            VkImageViewCreateInfo iv_ci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                                        nullptr,
                                        0,
                                        sc_imgs[i],
                                        VK_IMAGE_VIEW_TYPE_2D,
                                        sc_fmt,
                                        {},
                                        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            vkCreateImageView(device, &iv_ci, nullptr, &sc_views[i]);
        }

        auto present_ui = [&](bool need_scene_ro) {
            uint32_t img_idx = 0;
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            VkFence acq_fence = VK_NULL_HANDLE;
            vkCreateFence(device, &fci, nullptr, &acq_fence);
            vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, VK_NULL_HANDLE, acq_fence,
                                  &img_idx);
            vkWaitForFences(device, 1, &acq_fence, VK_TRUE, UINT64_MAX);
            vkDestroyFence(device, acq_fence, nullptr);

            if (need_scene_ro) {
                Barrier(cmd, {ImageBarrier(scene_color.image, rgba16f,
                                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
            }
            Barrier(cmd, {ImageBarrier(sc_imgs[img_idx], sc_fmt, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
            VkRenderingAttachmentInfo ui_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            ui_att.imageView = sc_views[img_idx];
            ui_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            ui_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            ui_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo ui_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ui_ri.renderArea = {{0, 0}, {kW, kH}};
            ui_ri.layerCount = 1;
            ui_ri.colorAttachmentCount = 1;
            ui_ri.pColorAttachments = &ui_att;
            vkCmdBeginRendering(cmd, &ui_ri);
            VkViewport vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {kW, kH}};
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pl, 0, 1, &ui_ds, 0,
                                    nullptr);
            const float hud[4] = {0.75f, 0.75f, 0.1f, 0.1f};
            vkCmdPushConstants(cmd, ui_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(hud), hud);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
            Barrier(cmd, {ImageBarrier(sc_imgs[img_idx], sc_fmt,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                       VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)});
            vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
            vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue);
            VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                                nullptr,
                                0,
                                nullptr,
                                1,
                                &swapchain,
                                &img_idx,
                                nullptr};
            vkQueuePresentKHR(queue, &pi);
        };

        // Frame 1: trigger unresolved condition (either MRT boundary or unsupported format break).
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd, &bi);
        if (!use_format_break) {
            Barrier(cmd, {ImageBarrier(mrt0.image, rgba16f, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                          ImageBarrier(mrt1.image, rgba16f, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                          ImageBarrier(depth.image, depth.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
            VkRenderingAttachmentInfo mrt_atts[2]{};
            mrt_atts[0].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            mrt_atts[0].imageView = mrt0.view;
            mrt_atts[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            mrt_atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            mrt_atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            mrt_atts[1] = mrt_atts[0];
            mrt_atts[1].imageView = mrt1.view;
            VkRenderingAttachmentInfo dep_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            dep_att.imageView = depth.view;
            dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            dep_att.clearValue.depthStencil = {1.0f, 0};
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, {kW, kH}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 2;
            ri.pColorAttachments = mrt_atts;
            ri.pDepthAttachment = &dep_att;
            vkCmdBeginRendering(cmd, &ri);
            VkViewport vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {kW, kH}};
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mrt_pipe);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
            // Prepare scene_color in SHADER_READ_ONLY_OPTIMAL for UI shader.
            Barrier(cmd, {ImageBarrier(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
            present_ui(false);
        } else {
            begin_draw_scene(scene_color.image, scene_color.view, rgba16f, scene_pipe, true);
            begin_draw_scene(bad_color.image, bad_color.view, unsupported_fmt, bad_pipe, false);
            present_ui(true);
        }

        // Frame 2: single-target 3D scene pass; if veto is active, renderArea is NOT compressed.
        vkResetCommandBuffer(cmd, 0);
        vkBeginCommandBuffer(cmd, &bi);
        begin_draw_scene(scene_color.image, scene_color.view, rgba16f, scene_pipe, true);
        vkEndCommandBuffer(cmd);
        {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
            vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue);
        }
        const float f2_alpha =
            read_alpha_at_500_300(scene_color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        *out_post_veto_full = f2_alpha > 0.9f;
        vkResetCommandBuffer(cmd, 0);
        vkBeginCommandBuffer(cmd, &bi);
        Barrier(cmd, {ImageBarrier(scene_color.image, rgba16f,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
        present_ui(true);

        vkDeviceWaitIdle(device);
        for (VkImageView v : sc_views) {
            vkDestroyImageView(device, v, nullptr);
        }
        vkDestroySwapchainKHR(device, swapchain, nullptr);
        DestroyImage(device, &pre_sc_color);
        DestroyImage(device, &scene_color);
        DestroyImage(device, &mrt0);
        DestroyImage(device, &mrt1);
        DestroyImage(device, &bad_color);
        DestroyImage(device, &depth);
        vkDestroyPipeline(device, scene_pipe, nullptr);
        vkDestroyPipeline(device, mrt_pipe, nullptr);
        vkDestroyPipeline(device, bad_pipe, nullptr);
        vkDestroyPipeline(device, ui_pipe, nullptr);
        vkDestroyDescriptorPool(device, dp, nullptr);
        vkDestroyPipelineLayout(device, scene_pl, nullptr);
        vkDestroyPipelineLayout(device, mrt_pl, nullptr);
        vkDestroyPipelineLayout(device, ui_pl, nullptr);
        vkDestroyDescriptorSetLayout(device, scene_dsl, nullptr);
        vkDestroyDescriptorSetLayout(device, ui_dsl, nullptr);
        vkDestroySampler(device, sampler, nullptr);
        vkDestroyBuffer(device, ubo_buf, nullptr);
        vkFreeMemory(device, ubo_mem, nullptr);
        vkDestroyShaderModule(device, vert_mod, nullptr);
        vkDestroyShaderModule(device, scene_frag, nullptr);
        vkDestroyShaderModule(device, mrt_frag, nullptr);
        vkDestroyShaderModule(device, ui_frag, nullptr);
        vkDestroyCommandPool(device, pool, nullptr);
        vkDestroyDevice(device, nullptr);
        return true;
    };

    bool pre_sc_ok = false;
    bool mrt_post_full = false;
    if (!run_device_scenario(true, false, &pre_sc_ok, &mrt_post_full)) {
        return 1;
    }
    bool fmt_post_full = false;
    if (expect_veto && !run_device_scenario(false, true, nullptr, &fmt_post_full)) {
        return 1;
    }

    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);

    const bool mrt_ok = expect_veto ? mrt_post_full : !mrt_post_full;
    const bool fmt_ok = !expect_veto || fmt_post_full;
    std::printf("drs_viewport verdict: desc_buffer_hidden=%s pre_swapchain=%s mrt_veto=%s "
                "fmt_veto=%s\n",
                desc_buffer_hidden ? "ok" : "bad", pre_sc_ok ? "ok" : "bad",
                mrt_ok ? "ok" : "bad", fmt_ok ? "ok" : "bad");
    return (desc_buffer_hidden && pre_sc_ok && mrt_ok && fmt_ok) ? 0 : 1;
}

int RunMetaphorFormatsTest(const char* vert_path, const char* scene_frag_path,
                           const char* mrt_frag_path, const char* ui_frag_path) {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    if (!InitHeadlessDeviceInstance("bine-drs-metaphor-formats", &instance, &physical, &surface,
                                    &queue_family, nullptr, nullptr)) {
        return 1;
    }

    constexpr uint32_t kW = 640;
    constexpr uint32_t kH = 360;
    const auto vert_code = ReadSpirv(vert_path);
    const auto scene_frag_code = ReadSpirv(scene_frag_path);
    const auto mrt_frag_code = ReadSpirv(mrt_frag_path);
    const auto ui_frag_code = ReadSpirv(ui_frag_path);

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &prio;
    const char* enabled_dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkPhysicalDeviceDynamicRenderingFeatures dyn_feat{};
    dyn_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
    dyn_feat.dynamicRendering = VK_TRUE;
    VkDeviceCreateInfo dev_info{};
    dev_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_info.pNext = &dyn_feat;
    dev_info.queueCreateInfoCount = 1;
    dev_info.pQueueCreateInfos = &queue_info;
    dev_info.enabledExtensionCount = 1;
    dev_info.ppEnabledExtensionNames = enabled_dev_exts;

    VkDevice device = VK_NULL_HANDLE;
    if (vkCreateDevice(physical, &dev_info, nullptr, &device) != VK_SUCCESS) {
        return 1;
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, queue_family, 0, &queue);

    VkCommandPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queue_family};
    VkCommandPool pool = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &pool_ci, nullptr, &pool);
    VkCommandBufferAllocateInfo cmd_ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                       pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &cmd_ai, &cmd);

    VkShaderModule vert_mod = CreateModule(device, vert_code);
    VkShaderModule scene_frag = CreateModule(device, scene_frag_code);
    VkShaderModule mrt_frag = CreateModule(device, mrt_frag_code);
    VkShaderModule ui_frag = CreateModule(device, ui_frag_code);

    VkBuffer ubo_buf = VK_NULL_HANDLE;
    VkDeviceMemory ubo_mem = VK_NULL_HANDLE;
    {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 256,
                               VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0,
                               nullptr};
        vkCreateBuffer(device, &bci, nullptr, &ubo_buf);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, ubo_buf, &mr);
        VkMemoryAllocateInfo mai{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            MemoryType(physical, mr.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        vkAllocateMemory(device, &mai, nullptr, &ubo_mem);
        vkBindBufferMemory(device, ubo_buf, ubo_mem, 0);
        void* p = nullptr;
        vkMapMemory(device, ubo_mem, 0, 256, 0, &p);
        std::memset(p, 0, 256);
        vkUnmapMemory(device, ubo_mem);
    }

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.maxLod = 1.0f;
    VkSampler sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &sci, nullptr, &sampler);

    VkDescriptorSetLayoutBinding scene_b{5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                                         VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo scene_dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_b};
    VkDescriptorSetLayout scene_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &scene_dsl_ci, nullptr, &scene_dsl);

    VkDescriptorSetLayoutBinding ui_b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                      VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo ui_dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                              nullptr, 0, 1, &ui_b};
    VkDescriptorSetLayout ui_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &ui_dsl_ci, nullptr, &ui_dsl);

    VkPushConstantRange pc_scene{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo scene_pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                           nullptr, 0, 1, &scene_dsl, 1, &pc_scene};
    VkPipelineLayout scene_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &scene_pl_ci, nullptr, &scene_pl);

    VkPipelineLayoutCreateInfo mrt_pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                                         0, nullptr, 0, nullptr};
    VkPipelineLayout mrt_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &mrt_pl_ci, nullptr, &mrt_pl);

    VkPushConstantRange pc_ui{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
    VkPipelineLayoutCreateInfo ui_pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                                        1, &ui_dsl, 1, &pc_ui};
    VkPipelineLayout ui_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &ui_pl_ci, nullptr, &ui_pl);

    VkDescriptorPoolSize pool_sizes[2] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
                                          {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2}};
    VkDescriptorPoolCreateInfo dp_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 4,
                                     2, pool_sizes};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &dp_ci, nullptr, &dp);

    VkDescriptorSet scene_ds = VK_NULL_HANDLE;
    VkDescriptorSet ui_ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp,
                                      1, &scene_dsl};
    vkAllocateDescriptorSets(device, &ds_ai, &scene_ds);
    ds_ai.pSetLayouts = &ui_dsl;
    vkAllocateDescriptorSets(device, &ds_ai, &ui_ds);
    VkDescriptorBufferInfo dbi{ubo_buf, 0, 256};
    VkWriteDescriptorSet w_ubo{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_ds, 5, 0, 1,
                               VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dbi, nullptr};
    vkUpdateDescriptorSets(device, 1, &w_ubo, 0, nullptr);

    auto make_pipe = [&](VkShaderModule frag, VkPipelineLayout layout, const VkFormat* color_fmts,
                         uint32_t color_count, VkFormat depth_fmt) {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vert_mod;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = frag;
        stages[1].pName = "main";
        VkPipelineVertexInputStateCreateInfo vi{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                                             nullptr, 0, 1, nullptr, 1, nullptr};
        VkPipelineRasterizationStateCreateInfo rs{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = depth_fmt != VK_FORMAT_UNDEFINED ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = depth_fmt != VK_FORMAT_UNDEFINED ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        std::vector<VkPipelineColorBlendAttachmentState> cbas(color_count);
        for (auto& cba : cbas) {
            cba.colorWriteMask = 0xF;
        }
        VkPipelineColorBlendStateCreateInfo cb{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE,
            VK_LOGIC_OP_COPY, color_count, cbas.data()};
        VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                             nullptr, 0, 2, dyn_states};
        VkPipelineRenderingCreateInfo rend_ci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                                              nullptr, 0, color_count, color_fmts, depth_fmt,
                                              VK_FORMAT_UNDEFINED};
        VkGraphicsPipelineCreateInfo gp_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gp_ci.pNext = &rend_ci;
        gp_ci.stageCount = 2;
        gp_ci.pStages = stages;
        gp_ci.pVertexInputState = &vi;
        gp_ci.pInputAssemblyState = &ia;
        gp_ci.pViewportState = &vp;
        gp_ci.pRasterizationState = &rs;
        gp_ci.pMultisampleState = &ms;
        gp_ci.pDepthStencilState = &ds;
        gp_ci.pColorBlendState = &cb;
        gp_ci.pDynamicState = &dyn;
        gp_ci.layout = layout;
        VkPipeline pipe = VK_NULL_HANDLE;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp_ci, nullptr, &pipe);
        return pipe;
    };

    const VkFormat rgba16f = VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkFormat rg16f = VK_FORMAT_R16G16_SFLOAT;
    const VkFormat srgb8 = VK_FORMAT_R8G8B8A8_SRGB;
    const VkFormat sc_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    const VkFormat mrt_fmts[2] = {rgba16f, rgba16f};

    VkPipeline scene_pipe = make_pipe(scene_frag, scene_pl, &rgba16f, 1, VK_FORMAT_D32_SFLOAT);
    VkPipeline vel_pipe = make_pipe(scene_frag, scene_pl, &rg16f, 1, VK_FORMAT_UNDEFINED);
    VkPipeline srgb_pipe = make_pipe(scene_frag, scene_pl, &srgb8, 1, VK_FORMAT_D32_SFLOAT);
    VkPipeline mrt_pipe = make_pipe(mrt_frag, mrt_pl, mrt_fmts, 2, VK_FORMAT_D32_SFLOAT);
    VkPipeline ui_pipe = make_pipe(ui_frag, ui_pl, &sc_fmt, 1, VK_FORMAT_UNDEFINED);

    Image scene_color = CreateImage2D(device, physical, rgba16f, kW, kH,
                                       VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                           VK_IMAGE_USAGE_SAMPLED_BIT |
                                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                       false);
    Image vel_color = CreateImage2D(device, physical, rg16f, kW, kH,
                                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                         VK_IMAGE_USAGE_SAMPLED_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                     false);
    Image srgb_color = CreateImage2D(device, physical, srgb8, kW, kH,
                                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                          VK_IMAGE_USAGE_SAMPLED_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                      false);
    Image mrt0 = CreateImage2D(device, physical, rgba16f, kW, kH,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                false);
    Image mrt1 = CreateImage2D(device, physical, rgba16f, kW, kH,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                false);
    Image depth = CreateImage2D(device, physical, VK_FORMAT_D32_SFLOAT, kW, kH,
                                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, true);

    auto read_rgba16f_pixel = [&](const Image& img, VkImageLayout layout, uint32_t x, uint32_t y,
                                  uint32_t bpp, float* out_r, float* out_a) {
        const VkDeviceSize size = static_cast<VkDeviceSize>(img.width) * img.height * bpp;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size,
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0,
                               nullptr};
        vkCreateBuffer(device, &bci, nullptr, &buf);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, buf, &mr);
        VkMemoryAllocateInfo mai{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            MemoryType(physical, mr.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        vkAllocateMemory(device, &mai, nullptr, &mem);
        vkBindBufferMemory(device, buf, mem, 0);

        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd, &bi);
        Barrier(cmd, {ImageBarrier(img.image, img.format, layout,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)});
        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {img.width, img.height, 1};
        vkCmdCopyImageToBuffer(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &reg);
        Barrier(cmd, {ImageBarrier(img.image, img.format,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, layout)});
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);

        void* mapped = nullptr;
        vkMapMemory(device, mem, 0, size, 0, &mapped);
        const size_t px = static_cast<size_t>(y) * img.width + x;
        if (bpp == 8) {
            const auto* half = static_cast<const uint16_t*>(mapped);
            *out_r = HalfToFloat(half[px * 4 + 0]);
            *out_a = HalfToFloat(half[px * 4 + 3]);
        } else if (bpp == 4 && img.format == rg16f) {
            const auto* half = static_cast<const uint16_t*>(mapped);
            *out_r = HalfToFloat(half[px * 2 + 0]);
            *out_a = HalfToFloat(half[px * 2 + 1]);
        } else {
            const auto* bytes = static_cast<const unsigned char*>(mapped);
            *out_r = bytes[px * 4 + 0] / 255.0f;
            *out_a = bytes[px * 4 + 3] / 255.0f;
        }
        vkUnmapMemory(device, mem);
        vkDestroyBuffer(device, buf, nullptr);
        vkFreeMemory(device, mem, nullptr);
    };

    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps);
    auto create_sc = [&](VkSwapchainKHR old_sc, std::vector<VkImage>* imgs,
                         std::vector<VkImageView>* views) {
        VkSwapchainCreateInfoKHR sc_ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
        sc_ci.surface = surface;
        sc_ci.minImageCount = std::max<uint32_t>(2u, caps.minImageCount);
        sc_ci.imageFormat = sc_fmt;
        sc_ci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        sc_ci.imageExtent = {kW, kH};
        sc_ci.imageArrayLayers = 1;
        sc_ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        sc_ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        sc_ci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
        sc_ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        sc_ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
        sc_ci.clipped = VK_TRUE;
        sc_ci.oldSwapchain = old_sc;
        VkSwapchainKHR sc = VK_NULL_HANDLE;
        vkCreateSwapchainKHR(device, &sc_ci, nullptr, &sc);
        uint32_t sc_count = 0;
        vkGetSwapchainImagesKHR(device, sc, &sc_count, nullptr);
        imgs->resize(sc_count);
        vkGetSwapchainImagesKHR(device, sc, &sc_count, imgs->data());
        views->assign(sc_count, VK_NULL_HANDLE);
        for (uint32_t i = 0; i < sc_count; ++i) {
            VkImageViewCreateInfo iv_ci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                                        nullptr,
                                        0,
                                        (*imgs)[i],
                                        VK_IMAGE_VIEW_TYPE_2D,
                                        sc_fmt,
                                        {},
                                        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            vkCreateImageView(device, &iv_ci, nullptr, &(*views)[i]);
        }
        return sc;
    };

    std::vector<VkImage> sc_imgs;
    std::vector<VkImageView> sc_views;
    VkSwapchainKHR swapchain = create_sc(VK_NULL_HANDLE, &sc_imgs, &sc_views);

    auto draw_pass = [&](VkImage img, VkImageView view, VkFormat fmt, VkPipeline pipe,
                         bool with_depth) {
        Barrier(cmd, {ImageBarrier(img, fmt, VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
        if (with_depth) {
            Barrier(cmd, {ImageBarrier(depth.image, depth.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
        }
        VkRenderingAttachmentInfo col_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        col_att.imageView = view;
        col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        col_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingAttachmentInfo dep_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        dep_att.imageView = depth.view;
        dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        dep_att.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &col_att;
        ri.pDepthAttachment = with_depth ? &dep_att : nullptr;
        vkCmdBeginRendering(cmd, &ri);
        VkViewport vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {kW, kH}};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1, &scene_ds, 0,
                                nullptr);
        const float pc[8] = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        vkCmdPushConstants(cmd, scene_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), pc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    };

    auto present_ui = [&](VkSwapchainKHR sc_handle, const std::vector<VkImage>& imgs,
                          const std::vector<VkImageView>& views, VkImageView sample_view) {
        VkDescriptorImageInfo dii{sampler, sample_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet w_ui{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ui_ds, 0, 0, 1,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii, nullptr, nullptr};
        vkUpdateDescriptorSets(device, 1, &w_ui, 0, nullptr);

        uint32_t img_idx = 0;
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence acq_fence = VK_NULL_HANDLE;
        vkCreateFence(device, &fci, nullptr, &acq_fence);
        vkAcquireNextImageKHR(device, sc_handle, UINT64_MAX, VK_NULL_HANDLE, acq_fence, &img_idx);
        vkWaitForFences(device, 1, &acq_fence, VK_TRUE, UINT64_MAX);
        vkDestroyFence(device, acq_fence, nullptr);

        Barrier(cmd, {ImageBarrier(imgs[img_idx], sc_fmt, VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
        VkRenderingAttachmentInfo ui_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ui_att.imageView = views[img_idx];
        ui_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ui_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ui_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ui_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ui_ri.renderArea = {{0, 0}, {kW, kH}};
        ui_ri.layerCount = 1;
        ui_ri.colorAttachmentCount = 1;
        ui_ri.pColorAttachments = &ui_att;
        vkCmdBeginRendering(cmd, &ui_ri);
        VkViewport vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {kW, kH}};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pl, 0, 1, &ui_ds, 0,
                                nullptr);
        const float hud[4] = {0.75f, 0.75f, 0.1f, 0.1f};
        vkCmdPushConstants(cmd, ui_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(hud), hud);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
        Barrier(cmd, {ImageBarrier(imgs[img_idx], sc_fmt, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                   VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)});
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, nullptr, 0, nullptr, 1, &sc_handle,
                            &img_idx, nullptr};
        vkQueuePresentKHR(queue, &pi);
    };

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};

    // Frame 1: R16G16B16A16_SFLOAT scene -> R16G16_SFLOAT intermediate -> UI.
    vkResetCommandBuffer(cmd, 0);
    vkBeginCommandBuffer(cmd, &bi);
    draw_pass(scene_color.image, scene_color.view, rgba16f, scene_pipe, true);
    draw_pass(vel_color.image, vel_color.view, rg16f, vel_pipe, false);
    Barrier(cmd, {ImageBarrier(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
    present_ui(swapchain, sc_imgs, sc_views, scene_color.view);
    float vel_in_r = 0.0f, vel_in_g = 0.0f, vel_out_r = 0.0f, vel_out_g = 0.0f;
    read_rgba16f_pixel(vel_color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 160, 90, 4, &vel_in_r,
                       &vel_in_g);
    read_rgba16f_pixel(vel_color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 500, 300, 4,
                       &vel_out_r, &vel_out_g);
    float f1_scene_r = 0.0f, f1_scene_a = 0.0f;
    read_rgba16f_pixel(scene_color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 500, 300, 8,
                       &f1_scene_r, &f1_scene_a);
    const bool rg16f_ok =
        (std::fabs(vel_in_r) + std::fabs(vel_in_g)) > 0.01f &&
        (std::fabs(vel_out_r) + std::fabs(vel_out_g)) < 0.05f && f1_scene_a > 0.5f;

    // Frame 2: R8G8B8A8_SRGB final scene color + depth -> UI (upscaler via display_staging blit).
    vkResetCommandBuffer(cmd, 0);
    vkBeginCommandBuffer(cmd, &bi);
    draw_pass(srgb_color.image, srgb_color.view, srgb8, srgb_pipe, true);
    Barrier(cmd, {ImageBarrier(srgb_color.image, srgb8, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
    present_ui(swapchain, sc_imgs, sc_views, srgb_color.view);
    float srgb_out_r = 0.0f, srgb_out_a = 0.0f;
    read_rgba16f_pixel(srgb_color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 500, 300, 4,
                       &srgb_out_r, &srgb_out_a);
    const bool srgb_upscale_ok = srgb_out_a > 0.5f;

    // Frame 3: Trigger MRT boundary veto -> Frame 4 is vetoed (full res).
    vkResetCommandBuffer(cmd, 0);
    vkBeginCommandBuffer(cmd, &bi);
    Barrier(cmd, {ImageBarrier(mrt0.image, rgba16f, VK_IMAGE_LAYOUT_UNDEFINED,
                               VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                  ImageBarrier(mrt1.image, rgba16f, VK_IMAGE_LAYOUT_UNDEFINED,
                               VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                  ImageBarrier(depth.image, depth.format, VK_IMAGE_LAYOUT_UNDEFINED,
                               VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
    VkRenderingAttachmentInfo mrt_atts[2]{};
    mrt_atts[0].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    mrt_atts[0].imageView = mrt0.view;
    mrt_atts[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    mrt_atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    mrt_atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    mrt_atts[1] = mrt_atts[0];
    mrt_atts[1].imageView = mrt1.view;
    VkRenderingAttachmentInfo dep_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    dep_att.imageView = depth.view;
    dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    dep_att.clearValue.depthStencil = {1.0f, 0};
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {kW, kH}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 2;
    ri.pColorAttachments = mrt_atts;
    ri.pDepthAttachment = &dep_att;
    vkCmdBeginRendering(cmd, &ri);
    VkViewport vp_full{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
    VkRect2D sc_full{{0, 0}, {kW, kH}};
    vkCmdSetViewport(cmd, 0, 1, &vp_full);
    vkCmdSetScissor(cmd, 0, 1, &sc_full);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mrt_pipe);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);
    present_ui(swapchain, sc_imgs, sc_views, scene_color.view);

    // Frame 4: vetoed -> scene_color is NOT compressed before UI.
    vkResetCommandBuffer(cmd, 0);
    vkBeginCommandBuffer(cmd, &bi);
    draw_pass(scene_color.image, scene_color.view, rgba16f, scene_pipe, true);
    vkEndCommandBuffer(cmd);
    {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
    }
    float f4_r = 0.0f, f4_a = 0.0f;
    read_rgba16f_pixel(scene_color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 500, 300, 8, &f4_r,
                       &f4_a);
    const bool f4_vetoed = f4_a > 0.9f;
    vkResetCommandBuffer(cmd, 0);
    vkBeginCommandBuffer(cmd, &bi);
    Barrier(cmd, {ImageBarrier(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
    present_ui(swapchain, sc_imgs, sc_views, scene_color.view);

    // Recreate swapchain -> clears veto immediately!
    vkDeviceWaitIdle(device);
    std::vector<VkImage> sc2_imgs;
    std::vector<VkImageView> sc2_views;
    VkSwapchainKHR swapchain2 = create_sc(swapchain, &sc2_imgs, &sc2_views);
    for (VkImageView v : sc_views) {
        vkDestroyImageView(device, v, nullptr);
    }
    vkDestroySwapchainKHR(device, swapchain, nullptr);
    swapchain = swapchain2;
    sc_imgs = std::move(sc2_imgs);
    sc_views = std::move(sc2_views);

    // Frame 5: clear scene_color so leftover Frame 4 pixels at (500,300) are zeroed, then verify
    // DRS immediately resumes (compressed to 320x180: (160,90) drawn, (500,300) untouched).
    vkResetCommandBuffer(cmd, 0);
    vkBeginCommandBuffer(cmd, &bi);
    Barrier(cmd, {ImageBarrier(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)});
    {
        const VkClearColorValue zero{{0.0f, 0.0f, 0.0f, 0.0f}};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, scene_color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1,
                             &range);
    }
    draw_pass(scene_color.image, scene_color.view, rgba16f, scene_pipe, true);
    vkEndCommandBuffer(cmd);
    {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
    }
    float f5_in_r = 0.0f, f5_in_a = 0.0f;
    float f5_pre_r = 0.0f, f5_pre_a = 0.0f;
    read_rgba16f_pixel(scene_color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 160, 90, 8, &f5_in_r,
                       &f5_in_a);
    read_rgba16f_pixel(scene_color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 500, 300, 8,
                       &f5_pre_r, &f5_pre_a);
    const bool swapchain_reset_ok = f4_vetoed && f5_in_a > 0.9f && f5_pre_a < 0.05f;
    vkResetCommandBuffer(cmd, 0);
    vkBeginCommandBuffer(cmd, &bi);
    Barrier(cmd, {ImageBarrier(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
    present_ui(swapchain, sc_imgs, sc_views, scene_color.view);

    vkDeviceWaitIdle(device);
    for (VkImageView v : sc_views) {
        vkDestroyImageView(device, v, nullptr);
    }
    vkDestroySwapchainKHR(device, swapchain, nullptr);
    DestroyImage(device, &scene_color);
    DestroyImage(device, &vel_color);
    DestroyImage(device, &srgb_color);
    DestroyImage(device, &mrt0);
    DestroyImage(device, &mrt1);
    DestroyImage(device, &depth);
    vkDestroyPipeline(device, scene_pipe, nullptr);
    vkDestroyPipeline(device, vel_pipe, nullptr);
    vkDestroyPipeline(device, srgb_pipe, nullptr);
    vkDestroyPipeline(device, mrt_pipe, nullptr);
    vkDestroyPipeline(device, ui_pipe, nullptr);
    vkDestroyDescriptorPool(device, dp, nullptr);
    vkDestroyPipelineLayout(device, scene_pl, nullptr);
    vkDestroyPipelineLayout(device, mrt_pl, nullptr);
    vkDestroyPipelineLayout(device, ui_pl, nullptr);
    vkDestroyDescriptorSetLayout(device, scene_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, ui_dsl, nullptr);
    vkDestroySampler(device, sampler, nullptr);
    vkDestroyBuffer(device, ubo_buf, nullptr);
    vkFreeMemory(device, ubo_mem, nullptr);
    vkDestroyShaderModule(device, vert_mod, nullptr);
    vkDestroyShaderModule(device, scene_frag, nullptr);
    vkDestroyShaderModule(device, mrt_frag, nullptr);
    vkDestroyShaderModule(device, ui_frag, nullptr);
    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);

    std::printf("drs_viewport metaphor_formats: rg16f=%s srgb_upscale=%s swapchain_reset=%s"
                " (vel_in=%.3f,%.3f vel_out=%.3f,%.3f f1_a=%.3f srgb_a=%.3f f4_a=%.3f f5_pre_a=%.3f)\n",
                rg16f_ok ? "ok" : "bad", srgb_upscale_ok ? "ok" : "bad",
                swapchain_reset_ok ? "ok" : "bad", vel_in_r, vel_in_g, vel_out_r, vel_out_g,
                f1_scene_a, srgb_out_a, f4_a, f5_pre_a);
    return (rg16f_ok && srgb_upscale_ok && swapchain_reset_ok) ? 0 : 1;
}

int RunMetaphorP1P2Test(const char* vert_path, const char* scene_frag_path,
                        const char* mrt_frag_path, const char* ui_frag_path) {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    if (!InitHeadlessDeviceInstance("bine-drs-metaphor-p1-p2", &instance, &physical, &surface,
                                    &queue_family, nullptr, nullptr)) {
        return 1;
    }

    constexpr uint32_t kW = 640;
    constexpr uint32_t kH = 360;
    const auto vert_code = ReadSpirv(vert_path);
    const auto scene_frag_code = ReadSpirv(scene_frag_path);
    const auto mrt_frag_code = ReadSpirv(mrt_frag_path);
    const auto ui_frag_code = ReadSpirv(ui_frag_path);

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &prio;
    const char* enabled_dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkPhysicalDeviceDynamicRenderingFeatures dyn_feat{};
    dyn_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
    dyn_feat.dynamicRendering = VK_TRUE;
    VkDeviceCreateInfo dev_info{};
    dev_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_info.pNext = &dyn_feat;
    dev_info.queueCreateInfoCount = 1;
    dev_info.pQueueCreateInfos = &queue_info;
    dev_info.enabledExtensionCount = 1;
    dev_info.ppEnabledExtensionNames = enabled_dev_exts;

    VkDevice device = VK_NULL_HANDLE;
    if (vkCreateDevice(physical, &dev_info, nullptr, &device) != VK_SUCCESS) {
        return 1;
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, queue_family, 0, &queue);

    VkCommandPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queue_family};
    VkCommandPool pool = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &pool_ci, nullptr, &pool);
    VkCommandBufferAllocateInfo cmd_ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                       VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &cmd_ai, &cmd);

    VkShaderModule vert_mod = CreateModule(device, vert_code);
    VkShaderModule scene_frag = CreateModule(device, scene_frag_code);
    VkShaderModule mrt_frag = CreateModule(device, mrt_frag_code);
    VkShaderModule ui_frag = CreateModule(device, ui_frag_code);

    const VkFormat rgba16f = VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkFormat srgb8 = VK_FORMAT_R8G8B8A8_SRGB;
    const VkFormat sc_fmt = VK_FORMAT_B8G8R8A8_UNORM;
    Image scene_color =
        CreateImage2D(device, physical, rgba16f, kW, kH,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                          VK_IMAGE_USAGE_STORAGE_BIT,
                      false);
    Image sec_color =
        CreateImage2D(device, physical, rgba16f, kW, kH,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                          VK_IMAGE_USAGE_STORAGE_BIT,
                      false);
    Image offscreen_sdr =
        CreateImage2D(device, physical, srgb8, kW, kH,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                      false);
    Image mrt0 = CreateImage2D(device, physical, rgba16f, kW, kH,
                               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               false);
    Image mrt1 = CreateImage2D(device, physical, rgba16f, kW, kH,
                               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               false);
    Image depth =
        CreateImage2D(device, physical, VK_FORMAT_D32_SFLOAT, kW, kH,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      true);

    VkBuffer ubo_buf = VK_NULL_HANDLE;
    VkDeviceMemory ubo_mem = VK_NULL_HANDLE;
    {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 256,
                               VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0,
                               nullptr};
        vkCreateBuffer(device, &bci, nullptr, &ubo_buf);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, ubo_buf, &mr);
        VkMemoryAllocateInfo mai{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            MemoryType(physical, mr.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        vkAllocateMemory(device, &mai, nullptr, &ubo_mem);
        vkBindBufferMemory(device, ubo_buf, ubo_mem, 0);
        void* p = nullptr;
        vkMapMemory(device, ubo_mem, 0, 256, 0, &p);
        std::memset(p, 0, 256);
        vkUnmapMemory(device, ubo_mem);
    }

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    VkSampler sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &sci, nullptr, &sampler);

    VkDescriptorSetLayoutBinding scene_b{
        5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo scene_dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_b};
    VkDescriptorSetLayout scene_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &scene_dsl_ci, nullptr, &scene_dsl);

    VkDescriptorSetLayoutBinding ui_b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                      VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo ui_dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &ui_b};
    VkDescriptorSetLayout ui_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &ui_dsl_ci, nullptr, &ui_dsl);

    VkPushConstantRange scene_pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo scene_pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                                           1, &scene_dsl, 1, &scene_pcr};
    VkPipelineLayout scene_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &scene_pl_ci, nullptr, &scene_pl);

    VkPipelineLayoutCreateInfo mrt_pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout mrt_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &mrt_pl_ci, nullptr, &mrt_pl);

    VkPushConstantRange ui_pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
    VkPipelineLayoutCreateInfo ui_pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                                        1, &ui_dsl, 1, &ui_pcr};
    VkPipelineLayout ui_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &ui_pl_ci, nullptr, &ui_pl);

    VkDescriptorPoolSize pool_sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
                                         {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4}};
    VkDescriptorPoolCreateInfo dp_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 6, 2,
                                     pool_sizes};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &dp_ci, nullptr, &dp);

    VkDescriptorSet scene_ds = VK_NULL_HANDLE;
    VkDescriptorSet ui_sec_ds = VK_NULL_HANDLE;
    VkDescriptorSet ui_scene_ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1,
                                      &scene_dsl};
    vkAllocateDescriptorSets(device, &ds_ai, &scene_ds);
    ds_ai.pSetLayouts = &ui_dsl;
    vkAllocateDescriptorSets(device, &ds_ai, &ui_sec_ds);
    vkAllocateDescriptorSets(device, &ds_ai, &ui_scene_ds);

    VkDescriptorBufferInfo dbi{ubo_buf, 0, 256};
    VkWriteDescriptorSet w_ubo{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                               nullptr,
                               scene_ds,
                               5,
                               0,
                               1,
                               VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                               nullptr,
                               &dbi,
                               nullptr};
    vkUpdateDescriptorSets(device, 1, &w_ubo, 0, nullptr);

    VkDescriptorImageInfo sec_dii{sampler, sec_color.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo scene_dii{sampler, scene_color.view,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w_imgs[2]{};
    w_imgs[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ui_sec_ds, 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &sec_dii, nullptr, nullptr};
    w_imgs[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ui_scene_ds, 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &scene_dii, nullptr, nullptr};
    vkUpdateDescriptorSets(device, 2, w_imgs, 0, nullptr);

    auto make_pipe = [&](VkShaderModule frag, VkPipelineLayout layout, const VkFormat* color_fmts,
                         uint32_t color_count, VkFormat depth_fmt) {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = Stage(VK_SHADER_STAGE_VERTEX_BIT, vert_mod);
        stages[1] = Stage(VK_SHADER_STAGE_FRAGMENT_BIT, frag);
        VkPipelineVertexInputStateCreateInfo vi{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkPipelineViewportStateCreateInfo vp{
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1,
            nullptr};
        VkPipelineRasterizationStateCreateInfo rs{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = depth_fmt != VK_FORMAT_UNDEFINED ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = depth_fmt != VK_FORMAT_UNDEFINED ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        std::vector<VkPipelineColorBlendAttachmentState> cbs(color_count);
        for (auto& cb : cbs) {
            cb.colorWriteMask = 0xf;
        }
        VkPipelineColorBlendStateCreateInfo cb{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE,
            VK_LOGIC_OP_COPY, color_count, cbs.data()};
        const VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                             nullptr, 0, 2, dyn_states};
        VkPipelineRenderingCreateInfo rend{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                                           nullptr, 0, color_count, color_fmts, depth_fmt,
                                           VK_FORMAT_UNDEFINED};
        VkGraphicsPipelineCreateInfo gp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                                        &rend, 0, 2, stages, &vi, &ia, nullptr, &vp, &rs, &ms, &ds,
                                        &cb, &dyn, layout, VK_NULL_HANDLE, 0};
        VkPipeline pipe = VK_NULL_HANDLE;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp, nullptr, &pipe);
        return pipe;
    };

    const VkFormat mrt_fmts[2] = {rgba16f, rgba16f};
    VkPipeline scene_pipe = make_pipe(scene_frag, scene_pl, &rgba16f, 1, VK_FORMAT_D32_SFLOAT);
    VkPipeline scene_no_depth_pipe =
        make_pipe(scene_frag, scene_pl, &rgba16f, 1, VK_FORMAT_UNDEFINED);
    VkPipeline sdr_pipe = make_pipe(scene_frag, scene_pl, &srgb8, 1, VK_FORMAT_UNDEFINED);
    VkPipeline mrt_pipe = make_pipe(mrt_frag, mrt_pl, mrt_fmts, 2, VK_FORMAT_D32_SFLOAT);
    VkPipeline ui_pipe = make_pipe(ui_frag, ui_pl, &sc_fmt, 1, VK_FORMAT_UNDEFINED);

    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps);
    VkSwapchainCreateInfoKHR sc_ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sc_ci.surface = surface;
    sc_ci.minImageCount = std::max<uint32_t>(2u, caps.minImageCount);
    sc_ci.imageFormat = sc_fmt;
    sc_ci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sc_ci.imageExtent = {kW, kH};
    sc_ci.imageArrayLayers = 1;
    sc_ci.imageUsage =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    sc_ci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sc_ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sc_ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    vkCreateSwapchainKHR(device, &sc_ci, nullptr, &swapchain);
    uint32_t sc_count = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, nullptr);
    std::vector<VkImage> sc_imgs(sc_count);
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, sc_imgs.data());
    std::vector<VkImageView> sc_views(sc_count);
    for (uint32_t i = 0; i < sc_count; ++i) {
        VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        iv.image = sc_imgs[i];
        iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
        iv.format = sc_fmt;
        iv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device, &iv, nullptr, &sc_views[i]);
    }

    auto read_rgba_at = [&](VkImage img, VkFormat fmt, VkImageLayout layout, uint32_t px,
                            uint32_t py) -> std::array<float, 4> {
        const uint32_t bpp = fmt == rgba16f ? 8u : 4u;
        const VkDeviceSize size = static_cast<VkDeviceSize>(kW) * kH * bpp;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size,
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0,
                               nullptr};
        vkCreateBuffer(device, &bci, nullptr, &buf);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, buf, &mr);
        VkMemoryAllocateInfo mai{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            MemoryType(physical, mr.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        vkAllocateMemory(device, &mai, nullptr, &mem);
        vkBindBufferMemory(device, buf, mem, 0);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd, &bi);
        Barrier(cmd, {ImageBarrier(img, fmt, layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)});
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {kW, kH, 1};
        vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &region);
        Barrier(cmd, {ImageBarrier(img, fmt, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, layout)});
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        void* mapped = nullptr;
        vkMapMemory(device, mem, 0, size, 0, &mapped);
        const size_t idx = (static_cast<size_t>(py) * kW + px) * 4;
        std::array<float, 4> out{0.0f, 0.0f, 0.0f, 0.0f};
        if (fmt == rgba16f) {
            const auto* half = static_cast<const uint16_t*>(mapped);
            for (int c = 0; c < 4; ++c) {
                out[c] = HalfToFloat(half[idx + c]);
            }
        } else {
            const auto* u8 = static_cast<const uint8_t*>(mapped);
            for (int c = 0; c < 4; ++c) {
                out[c] = static_cast<float>(u8[idx + c]) / 255.0f;
            }
            if (fmt == VK_FORMAT_B8G8R8A8_UNORM) {
                std::swap(out[0], out[2]);
            }
        }
        vkUnmapMemory(device, mem);
        vkDestroyBuffer(device, buf, nullptr);
        vkFreeMemory(device, mem, nullptr);
        return out;
    };

    auto draw_pass = [&](VkImage col, VkImageView col_v, VkFormat fmt, VkAttachmentLoadOp load_op,
                         VkPipeline pipe, bool with_depth, VkAttachmentLoadOp depth_load) {
        if (load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            Barrier(cmd, {ImageBarrier(col, fmt, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
        }
        if (with_depth && depth_load == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            Barrier(cmd, {ImageBarrier(depth.image, depth.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
        }
        VkRenderingAttachmentInfo col_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        col_att.imageView = col_v;
        col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        col_att.loadOp = load_op;
        col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingAttachmentInfo dep_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        dep_att.imageView = depth.view;
        dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dep_att.loadOp = depth_load;
        dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        dep_att.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &col_att;
        ri.pDepthAttachment = with_depth ? &dep_att : nullptr;
        vkCmdBeginRendering(cmd, &ri);
        VkViewport vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {kW, kH}};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1, &scene_ds, 0,
                                nullptr);
        const float pc[8] = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        vkCmdPushConstants(cmd, scene_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), pc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    };

    auto present_with_ui_ds = [&](VkDescriptorSet ds, std::array<float, 4>* out_sc_500) {
        uint32_t img_idx = 0;
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence acq = VK_NULL_HANDLE;
        vkCreateFence(device, &fci, nullptr, &acq);
        vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, VK_NULL_HANDLE, acq, &img_idx);
        vkWaitForFences(device, 1, &acq, VK_TRUE, UINT64_MAX);
        vkDestroyFence(device, acq, nullptr);

        Barrier(cmd, {ImageBarrier(sc_imgs[img_idx], sc_fmt, VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
        VkRenderingAttachmentInfo ui_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ui_att.imageView = sc_views[img_idx];
        ui_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ui_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ui_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ui_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ui_ri.renderArea = {{0, 0}, {kW, kH}};
        ui_ri.layerCount = 1;
        ui_ri.colorAttachmentCount = 1;
        ui_ri.pColorAttachments = &ui_att;
        vkCmdBeginRendering(cmd, &ui_ri);
        VkViewport vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {kW, kH}};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pl, 0, 1, &ds, 0, nullptr);
        const float hud[4] = {0.75f, 0.75f, 0.1f, 0.1f};
        vkCmdPushConstants(cmd, ui_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(hud), hud);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
        Barrier(cmd, {ImageBarrier(sc_imgs[img_idx], sc_fmt,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                   VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)});
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        if (out_sc_500 != nullptr) {
            *out_sc_500 =
                read_rgba_at(sc_imgs[img_idx], sc_fmt, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, 500, 300);
        }
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                            nullptr,
                            0,
                            nullptr,
                            1,
                            &swapchain,
                            &img_idx,
                            nullptr};
        vkQueuePresentKHR(queue, &pi);
    };

    // Frame 1: P1.3 regression:
    //   Pass 1: 3D scene (scene_color + depth) -> DRS compressed
    //   Pass 2: secondary DRS buffer (sec_color) -> DRS compressed
    //   Pass 3: offscreen CLEAR SDR pass (offscreen_sdr) -> must stay 1:1 native, NOT trigger pre-UI!
    //   Pass 4: continuing 3D LOAD pass (scene_color + depth) -> must STILL be DRS compressed!
    //   Pass 5: ui_2d on swapchain sampling sec_color -> must apply 0.5x UV scale so (500,300) is lit!
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cmd, &bi);
    draw_pass(scene_color.image, scene_color.view, rgba16f, VK_ATTACHMENT_LOAD_OP_CLEAR, scene_pipe,
              true, VK_ATTACHMENT_LOAD_OP_CLEAR);
    draw_pass(sec_color.image, sec_color.view, rgba16f, VK_ATTACHMENT_LOAD_OP_CLEAR,
              scene_no_depth_pipe, false, VK_ATTACHMENT_LOAD_OP_DONT_CARE);
    draw_pass(offscreen_sdr.image, offscreen_sdr.view, srgb8, VK_ATTACHMENT_LOAD_OP_CLEAR, sdr_pipe,
              false, VK_ATTACHMENT_LOAD_OP_DONT_CARE);
    draw_pass(scene_color.image, scene_color.view, rgba16f, VK_ATTACHMENT_LOAD_OP_LOAD, scene_pipe,
              true, VK_ATTACHMENT_LOAD_OP_LOAD);
    Barrier(cmd, {ImageBarrier(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                  ImageBarrier(sec_color.image, rgba16f, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
    std::array<float, 4> sc_500{0.0f, 0.0f, 0.0f, 0.0f};
    present_with_ui_ds(ui_sec_ds, &sc_500);

    const auto offscreen_500 =
        read_rgba_at(offscreen_sdr.image, srgb8, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 500, 300);
    const bool offscreen_clear_native_ok = offscreen_500[3] > 0.9f;
    const bool ui_sec_scaled_ok = (sc_500[0] + sc_500[1] + sc_500[2]) > 0.1f;

    // Frame 2..5: P2 passive veto in menu (MRT -> UI, no single-color HDR pass).
    // Frame 2 triggers MrtBoundary veto; Frames 3..5 stay vetoed without timer expiration.
    auto run_mrt_menu_frame = [&]() -> float {
        vkResetCommandBuffer(cmd, 0);
        vkBeginCommandBuffer(cmd, &bi);
        Barrier(cmd, {ImageBarrier(mrt0.image, rgba16f, VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                      ImageBarrier(mrt1.image, rgba16f, VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                      ImageBarrier(depth.image, depth.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
        VkRenderingAttachmentInfo mrt_atts[2]{};
        mrt_atts[0].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        mrt_atts[0].imageView = mrt0.view;
        mrt_atts[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        mrt_atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        mrt_atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        mrt_atts[1] = mrt_atts[0];
        mrt_atts[1].imageView = mrt1.view;
        VkRenderingAttachmentInfo dep_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        dep_att.imageView = depth.view;
        dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        dep_att.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 2;
        ri.pColorAttachments = mrt_atts;
        ri.pDepthAttachment = &dep_att;
        vkCmdBeginRendering(cmd, &ri);
        VkViewport vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {kW, kH}};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mrt_pipe);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
        present_with_ui_ds(ui_scene_ds, nullptr);
        return read_rgba_at(mrt0.image, rgba16f, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 500,
                            300)[3];
    };

    run_mrt_menu_frame(); // Frame 2: enables veto
    const float f3_mrt = run_mrt_menu_frame();
    const float f4_mrt = run_mrt_menu_frame();
    const float f5_mrt = run_mrt_menu_frame();
    const bool menu_stays_vetoed_ok = f3_mrt > 0.9f && f4_mrt > 0.9f && f5_mrt > 0.9f;

    // Frame 6: 3D scene returns (single-color HDR + UI) -> passive detector clears veto at OnPresent!
    vkResetCommandBuffer(cmd, 0);
    vkBeginCommandBuffer(cmd, &bi);
    draw_pass(scene_color.image, scene_color.view, rgba16f, VK_ATTACHMENT_LOAD_OP_CLEAR, scene_pipe,
              true, VK_ATTACHMENT_LOAD_OP_CLEAR);
    Barrier(cmd, {ImageBarrier(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
    present_with_ui_ds(ui_scene_ds, nullptr);

    // Frame 7: 3D scene must now be compressed again (veto cleared!). Clear full image first so
    // pixels outside the compressed (320x180) renderArea do not retain Frame 6's full-res values.
    vkResetCommandBuffer(cmd, 0);
    vkBeginCommandBuffer(cmd, &bi);
    Barrier(cmd, {ImageBarrier(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)});
    const VkClearColorValue zero_col{{0.0f, 0.0f, 0.0f, 0.0f}};
    const VkImageSubresourceRange full_range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, scene_color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_col, 1,
                         &full_range);
    draw_pass(scene_color.image, scene_color.view, rgba16f, VK_ATTACHMENT_LOAD_OP_CLEAR, scene_pipe,
              true, VK_ATTACHMENT_LOAD_OP_CLEAR);
    vkEndCommandBuffer(cmd);
    {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
    }
    const float f7_pre_500 =
        read_rgba_at(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 500,
                     300)[3];
    const float f7_pre_160 =
        read_rgba_at(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 160,
                     90)[3];
    vkResetCommandBuffer(cmd, 0);
    vkBeginCommandBuffer(cmd, &bi);
    Barrier(cmd, {ImageBarrier(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
    present_with_ui_ds(ui_scene_ds, nullptr);
    const bool passive_3d_return_ok = f7_pre_500 < 0.05f && f7_pre_160 > 0.9f;

    vkDeviceWaitIdle(device);
    for (VkImageView v : sc_views) {
        vkDestroyImageView(device, v, nullptr);
    }
    vkDestroySwapchainKHR(device, swapchain, nullptr);
    DestroyImage(device, &scene_color);
    DestroyImage(device, &sec_color);
    DestroyImage(device, &offscreen_sdr);
    DestroyImage(device, &mrt0);
    DestroyImage(device, &mrt1);
    DestroyImage(device, &depth);
    vkDestroyBuffer(device, ubo_buf, nullptr);
    vkFreeMemory(device, ubo_mem, nullptr);
    vkDestroySampler(device, sampler, nullptr);
    vkDestroyDescriptorPool(device, dp, nullptr);
    vkDestroyDescriptorSetLayout(device, scene_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, ui_dsl, nullptr);
    vkDestroyPipelineLayout(device, scene_pl, nullptr);
    vkDestroyPipelineLayout(device, mrt_pl, nullptr);
    vkDestroyPipelineLayout(device, ui_pl, nullptr);
    vkDestroyPipeline(device, scene_pipe, nullptr);
    vkDestroyPipeline(device, scene_no_depth_pipe, nullptr);
    vkDestroyPipeline(device, sdr_pipe, nullptr);
    vkDestroyPipeline(device, mrt_pipe, nullptr);
    vkDestroyPipeline(device, ui_pipe, nullptr);
    vkDestroyShaderModule(device, vert_mod, nullptr);
    vkDestroyShaderModule(device, scene_frag, nullptr);
    vkDestroyShaderModule(device, mrt_frag, nullptr);
    vkDestroyShaderModule(device, ui_frag, nullptr);
    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);

    std::printf("drs_viewport metaphor_p1_p2: offscreen_clear_native=%s ui_sec_scaled=%s "
                "menu_stays_vetoed=%s passive_3d_return=%s\n",
                offscreen_clear_native_ok ? "ok" : "bad", ui_sec_scaled_ok ? "ok" : "bad",
                menu_stays_vetoed_ok ? "ok" : "bad", passive_3d_return_ok ? "ok" : "bad");
    return (offscreen_clear_native_ok && ui_sec_scaled_ok && menu_stays_vetoed_ok &&
            passive_3d_return_ok)
               ? 0
               : 1;
}

int RunMetaphorMrtDiagTest(const char* vert_path, const char* scene_frag_path,
                           const char* mrt_frag_path, const char* ui_frag_path) {
    constexpr uint32_t kSwapW = 800;
    constexpr uint32_t kSwapH = 360;
    constexpr uint32_t kSceneW = 640;
    constexpr uint32_t kSceneH = 360;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    uint32_t qf = 0;
    if (!InitHeadlessDeviceInstance("bine-drs-metaphor-mrt-diag", &instance, &physical, &surface,
                                    &qf, nullptr, nullptr)) {
        return 1;
    }
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = qf;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &prio;
    const char* enabled_dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkPhysicalDeviceDynamicRenderingFeatures dyn_feat{};
    dyn_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
    dyn_feat.dynamicRendering = VK_TRUE;
    VkDeviceCreateInfo dev_info{};
    dev_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_info.pNext = &dyn_feat;
    dev_info.queueCreateInfoCount = 1;
    dev_info.pQueueCreateInfos = &queue_info;
    dev_info.enabledExtensionCount = 1;
    dev_info.ppEnabledExtensionNames = enabled_dev_exts;
    VkDevice device = VK_NULL_HANDLE;
    if (vkCreateDevice(physical, &dev_info, nullptr, &device) != VK_SUCCESS) {
        return 1;
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, qf, 0, &queue);

    VkCommandPoolCreateInfo cp_ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                  VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf};
    VkCommandPool pool = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &cp_ci, nullptr, &pool);
    VkCommandBufferAllocateInfo cb_ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                      VK_COMMAND_BUFFER_LEVEL_PRIMARY, 3};
    VkCommandBuffer cmds[3]{};
    vkAllocateCommandBuffers(device, &cb_ai, cmds);
    VkCommandBuffer cmd = cmds[0];

    const VkFormat rgba16f = VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkFormat sc_fmt = VK_FORMAT_B8G8R8A8_UNORM;
    const VkImageUsageFlags col_usage =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    Image scene_color = CreateImage2D(device, physical, rgba16f, kSceneW, kSceneH, col_usage, false);
    Image mrt0 = CreateImage2D(device, physical, rgba16f, kSceneW, kSceneH, col_usage, false);
    Image mrt1 = CreateImage2D(device, physical, rgba16f, kSceneW, kSceneH, col_usage, false);
    Image depth = CreateImage2D(device, physical, VK_FORMAT_D32_SFLOAT, kSceneW, kSceneH,
                                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                true);
    Image sw_mrt0 = CreateImage2D(device, physical, rgba16f, kSwapW, kSwapH, col_usage, false);
    Image sw_mrt1 = CreateImage2D(device, physical, rgba16f, kSwapW, kSwapH, col_usage, false);
    Image sw_depth = CreateImage2D(device, physical, VK_FORMAT_D32_SFLOAT, kSwapW, kSwapH,
                                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                   true);

    VkBuffer ubo_buf = VK_NULL_HANDLE;
    VkDeviceMemory ubo_mem = VK_NULL_HANDLE;
    {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 256,
                               VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0,
                               nullptr};
        vkCreateBuffer(device, &bci, nullptr, &ubo_buf);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, ubo_buf, &mr);
        VkMemoryAllocateInfo mai{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            MemoryType(physical, mr.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        vkAllocateMemory(device, &mai, nullptr, &ubo_mem);
        vkBindBufferMemory(device, ubo_buf, ubo_mem, 0);
        void* p = nullptr;
        vkMapMemory(device, ubo_mem, 0, 256, 0, &p);
        std::memset(p, 0, 256);
        vkUnmapMemory(device, ubo_mem);
    }

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    VkSampler sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &sci, nullptr, &sampler);

    VkDescriptorSetLayoutBinding scene_b{
        5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo scene_dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_b};
    VkDescriptorSetLayout scene_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &scene_dsl_ci, nullptr, &scene_dsl);

    VkDescriptorSetLayoutBinding ui_b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                      VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo ui_dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &ui_b};
    VkDescriptorSetLayout ui_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &ui_dsl_ci, nullptr, &ui_dsl);

    VkPushConstantRange scene_pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo scene_pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                                           1, &scene_dsl, 1, &scene_pcr};
    VkPipelineLayout scene_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &scene_pl_ci, nullptr, &scene_pl);

    VkPipelineLayoutCreateInfo mrt_pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout mrt_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &mrt_pl_ci, nullptr, &mrt_pl);

    VkPushConstantRange ui_pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
    VkPipelineLayoutCreateInfo ui_pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                                        1, &ui_dsl, 1, &ui_pcr};
    VkPipelineLayout ui_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &ui_pl_ci, nullptr, &ui_pl);

    VkDescriptorPoolSize pool_sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
                                         {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2}};
    VkDescriptorPoolCreateInfo dp_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 4, 2,
                                     pool_sizes};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &dp_ci, nullptr, &dp);

    VkDescriptorSet scene_ds = VK_NULL_HANDLE;
    VkDescriptorSet ui_scene_ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1,
                                      &scene_dsl};
    vkAllocateDescriptorSets(device, &ds_ai, &scene_ds);
    ds_ai.pSetLayouts = &ui_dsl;
    vkAllocateDescriptorSets(device, &ds_ai, &ui_scene_ds);

    VkDescriptorBufferInfo dbi{ubo_buf, 0, 256};
    VkWriteDescriptorSet w_ubo{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                               nullptr,
                               scene_ds,
                               5,
                               0,
                               1,
                               VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                               nullptr,
                               &dbi,
                               nullptr};
    vkUpdateDescriptorSets(device, 1, &w_ubo, 0, nullptr);

    VkDescriptorImageInfo scene_dii{sampler, scene_color.view,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w_img{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                               nullptr,
                               ui_scene_ds,
                               0,
                               0,
                               1,
                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                               &scene_dii,
                               nullptr,
                               nullptr};
    vkUpdateDescriptorSets(device, 1, &w_img, 0, nullptr);

    VkShaderModule vert_mod = CreateModule(device, ReadSpirv(vert_path));
    VkShaderModule scene_frag = CreateModule(device, ReadSpirv(scene_frag_path));
    VkShaderModule mrt_frag = CreateModule(device, ReadSpirv(mrt_frag_path));
    VkShaderModule ui_frag = CreateModule(device, ReadSpirv(ui_frag_path));
    auto make_pipe = [&](VkShaderModule frag, VkPipelineLayout layout, const VkFormat* color_fmts,
                         uint32_t color_count, VkFormat depth_fmt) {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = Stage(VK_SHADER_STAGE_VERTEX_BIT, vert_mod);
        stages[1] = Stage(VK_SHADER_STAGE_FRAGMENT_BIT, frag);
        VkPipelineVertexInputStateCreateInfo vi{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkPipelineViewportStateCreateInfo vp{
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1,
            nullptr};
        VkPipelineRasterizationStateCreateInfo rs{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = depth_fmt != VK_FORMAT_UNDEFINED ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = depth_fmt != VK_FORMAT_UNDEFINED ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        std::vector<VkPipelineColorBlendAttachmentState> cbs(color_count);
        for (auto& cb : cbs) {
            cb.colorWriteMask = 0xf;
        }
        VkPipelineColorBlendStateCreateInfo cb{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE,
            VK_LOGIC_OP_COPY, color_count, cbs.data()};
        const VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                             nullptr, 0, 2, dyn_states};
        VkPipelineRenderingCreateInfo rend{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                                           nullptr, 0, color_count, color_fmts, depth_fmt,
                                           VK_FORMAT_UNDEFINED};
        VkGraphicsPipelineCreateInfo gp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                                        &rend, 0, 2, stages, &vi, &ia, nullptr, &vp, &rs, &ms, &ds,
                                        &cb, &dyn, layout, VK_NULL_HANDLE, 0};
        VkPipeline pipe = VK_NULL_HANDLE;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp, nullptr, &pipe);
        return pipe;
    };

    const VkFormat mrt_fmts[2] = {rgba16f, rgba16f};
    VkPipeline scene_pipe = make_pipe(scene_frag, scene_pl, &rgba16f, 1, VK_FORMAT_D32_SFLOAT);
    VkPipeline mrt_pipe = make_pipe(mrt_frag, mrt_pl, mrt_fmts, 2, VK_FORMAT_D32_SFLOAT);
    VkPipeline mrt_no_depth_pipe =
        make_pipe(mrt_frag, mrt_pl, mrt_fmts, 2, VK_FORMAT_UNDEFINED);
    VkPipeline ui_pipe = make_pipe(ui_frag, ui_pl, &sc_fmt, 1, VK_FORMAT_UNDEFINED);

    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps);
    VkSwapchainCreateInfoKHR sc_ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sc_ci.surface = surface;
    sc_ci.minImageCount = std::max<uint32_t>(2u, caps.minImageCount);
    sc_ci.imageFormat = sc_fmt;
    sc_ci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sc_ci.imageExtent = {kSwapW, kSwapH};
    sc_ci.imageArrayLayers = 1;
    sc_ci.imageUsage =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    sc_ci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sc_ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sc_ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    vkCreateSwapchainKHR(device, &sc_ci, nullptr, &swapchain);
    uint32_t sc_count = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, nullptr);
    std::vector<VkImage> sc_imgs(sc_count);
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, sc_imgs.data());
    std::vector<VkImageView> sc_views(sc_count);
    for (uint32_t i = 0; i < sc_count; ++i) {
        VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        iv.image = sc_imgs[i];
        iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
        iv.format = sc_fmt;
        iv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device, &iv, nullptr, &sc_views[i]);
    }

    auto read_rgba_at = [&](VkImage img, VkFormat fmt, VkImageLayout layout, uint32_t w, uint32_t h,
                            uint32_t px, uint32_t py) -> std::array<float, 4> {
        const uint32_t bpp = fmt == rgba16f ? 8u : 4u;
        const VkDeviceSize size = static_cast<VkDeviceSize>(w) * h * bpp;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size,
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0,
                               nullptr};
        vkCreateBuffer(device, &bci, nullptr, &buf);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, buf, &mr);
        VkMemoryAllocateInfo mai{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            MemoryType(physical, mr.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        vkAllocateMemory(device, &mai, nullptr, &mem);
        vkBindBufferMemory(device, buf, mem, 0);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd, &bi);
        Barrier(cmd, {ImageBarrier(img, fmt, layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)});
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {w, h, 1};
        vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &region);
        Barrier(cmd, {ImageBarrier(img, fmt, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, layout)});
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        void* mapped = nullptr;
        vkMapMemory(device, mem, 0, size, 0, &mapped);
        const size_t idx = (static_cast<size_t>(py) * w + px) * 4;
        std::array<float, 4> out{0.0f, 0.0f, 0.0f, 0.0f};
        if (fmt == rgba16f) {
            const auto* half = static_cast<const uint16_t*>(mapped);
            for (int c = 0; c < 4; ++c) {
                out[c] = HalfToFloat(half[idx + c]);
            }
        } else {
            const auto* u8 = static_cast<const uint8_t*>(mapped);
            for (int c = 0; c < 4; ++c) {
                out[c] = static_cast<float>(u8[idx + c]) / 255.0f;
            }
            if (fmt == VK_FORMAT_B8G8R8A8_UNORM) {
                std::swap(out[0], out[2]);
            }
        }
        vkUnmapMemory(device, mem);
        vkDestroyBuffer(device, buf, nullptr);
        vkFreeMemory(device, mem, nullptr);
        return out;
    };

    auto draw_scene = [&](VkCommandBuffer c) {
        Barrier(c, {ImageBarrier(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                    ImageBarrier(depth.image, depth.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
        VkRenderingAttachmentInfo col_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        col_att.imageView = scene_color.view;
        col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        col_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingAttachmentInfo dep_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        dep_att.imageView = depth.view;
        dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        dep_att.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {kSceneW, kSceneH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &col_att;
        ri.pDepthAttachment = &dep_att;
        vkCmdBeginRendering(c, &ri);
        VkViewport vp{0.0f, 0.0f, static_cast<float>(kSceneW), static_cast<float>(kSceneH),
                      0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {kSceneW, kSceneH}};
        vkCmdSetViewport(c, 0, 1, &vp);
        vkCmdSetScissor(c, 0, 1, &sc);
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pipe);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1, &scene_ds, 0,
                                nullptr);
        float pc[8]{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        vkCmdPushConstants(c, scene_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), pc);
        vkCmdDraw(c, 3, 1, 0, 0);
        vkCmdEndRendering(c);
    };

    auto draw_mrt = [&](VkCommandBuffer c, const Image& m0, const Image& m1, const Image* dep,
                        uint32_t w, uint32_t h, VkPipeline pipe) {
        std::vector<VkImageMemoryBarrier> bars{
            ImageBarrier(m0.image, rgba16f, VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
            ImageBarrier(m1.image, rgba16f, VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)};
        if (dep != nullptr) {
            bars.push_back(ImageBarrier(dep->image, dep->format, VK_IMAGE_LAYOUT_UNDEFINED,
                                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL));
        }
        Barrier(c, bars);
        VkRenderingAttachmentInfo atts[2]{};
        atts[0].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        atts[0].imageView = m0.view;
        atts[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1] = atts[0];
        atts[1].imageView = m1.view;
        VkRenderingAttachmentInfo dep_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        dep_att.imageView = dep != nullptr ? dep->view : VK_NULL_HANDLE;
        dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        dep_att.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {w, h}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 2;
        ri.pColorAttachments = atts;
        ri.pDepthAttachment = dep != nullptr ? &dep_att : nullptr;
        vkCmdBeginRendering(c, &ri);
        VkViewport vp{0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {w, h}};
        vkCmdSetViewport(c, 0, 1, &vp);
        vkCmdSetScissor(c, 0, 1, &sc);
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdDraw(c, 3, 1, 0, 0);
        vkCmdEndRendering(c);
    };

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence acq_fence = VK_NULL_HANDLE;
    vkCreateFence(device, &fci, nullptr, &acq_fence);

    auto record_swapchain_ui_and_submit = [&](VkCommandBuffer c) {
        uint32_t sc_idx = 0;
        vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, VK_NULL_HANDLE, acq_fence, &sc_idx);
        vkWaitForFences(device, 1, &acq_fence, VK_TRUE, UINT64_MAX);
        vkResetFences(device, 1, &acq_fence);
        Barrier(c, {ImageBarrier(sc_imgs[sc_idx], sc_fmt, VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
        VkRenderingAttachmentInfo ui_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ui_att.imageView = sc_views[sc_idx];
        ui_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ui_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ui_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {kSwapW, kSwapH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ui_att;
        vkCmdBeginRendering(c, &ri);
        VkViewport vp{0.0f, 0.0f, static_cast<float>(kSwapW), static_cast<float>(kSwapH),
                      0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {kSwapW, kSwapH}};
        vkCmdSetViewport(c, 0, 1, &vp);
        vkCmdSetScissor(c, 0, 1, &sc);
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pl, 0, 1, &ui_scene_ds, 0,
                                nullptr);
        float ui_pc[4]{0.0f, 0.0f, 0.0f, 0.0f};
        vkCmdPushConstants(c, ui_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ui_pc), ui_pc);
        vkCmdDraw(c, 3, 1, 0, 0);
        vkCmdEndRendering(c);
        Barrier(c, {ImageBarrier(sc_imgs[sc_idx], sc_fmt, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                 VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)});
        vkEndCommandBuffer(c);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &c};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.swapchainCount = 1;
        pi.pSwapchains = &swapchain;
        pi.pImageIndices = &sc_idx;
        vkQueuePresentKHR(queue, &pi);
    };

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};

    // 1. Depth-less auxiliary MRT pass after single-target HDR scene pass -> must upscale!
    vkResetCommandBuffer(cmd, 0);
    vkBeginCommandBuffer(cmd, &bi);
    draw_scene(cmd);
    draw_mrt(cmd, mrt0, mrt1, nullptr, kSceneW, kSceneH, mrt_no_depth_pipe);
    Barrier(cmd, {ImageBarrier(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
    record_swapchain_ui_and_submit(cmd);
    const float f1_upscaled =
        read_rgba_at(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     kSceneW, kSceneH, 500, 200)[3];
    const bool aux_mrt_ok = f1_upscaled > 0.9f;

    // 2. Letterboxed 640x360 scene + 800x360 swapchain-extent MRT pass -> must upscale!
    vkResetCommandBuffer(cmd, 0);
    vkBeginCommandBuffer(cmd, &bi);
    draw_scene(cmd);
    draw_mrt(cmd, sw_mrt0, sw_mrt1, &sw_depth, kSwapW, kSwapH, mrt_pipe);
    Barrier(cmd, {ImageBarrier(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
    record_swapchain_ui_and_submit(cmd);
    const float f2_upscaled =
        read_rgba_at(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     kSceneW, kSceneH, 500, 200)[3];
    const bool swapchain_extent_mrt_ok = f2_upscaled > 0.9f;

    // 3. Multi-frame-in-flight: Frame N submits scene in cmds[0]; Frame N+1 records MRT G-buffer in
    // cmds[2] BEFORE Frame N records/submits swapchain UI in cmds[1].
    vkResetCommandBuffer(cmds[0], 0);
    vkBeginCommandBuffer(cmds[0], &bi);
    draw_scene(cmds[0]);
    Barrier(cmds[0],
            {ImageBarrier(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
    vkEndCommandBuffer(cmds[0]);
    {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[0]};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    }
    // Frame N+1 starts recording MRT G-buffer in cmds[2] before Frame N's swapchain pass!
    vkResetCommandBuffer(cmds[2], 0);
    vkBeginCommandBuffer(cmds[2], &bi);
    draw_mrt(cmds[2], mrt0, mrt1, &depth, kSceneW, kSceneH, mrt_pipe);
    // Frame N records & submits swapchain UI in cmds[1] and presents.
    vkResetCommandBuffer(cmds[1], 0);
    vkBeginCommandBuffer(cmds[1], &bi);
    record_swapchain_ui_and_submit(cmds[1]);
    const float f3_upscaled =
        read_rgba_at(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     kSceneW, kSceneH, 500, 200)[3];
    const bool mff_overlap_ok = f3_upscaled > 0.9f;
    // Finish Frame N+1's cmds[2] with a single-target resolve + swapchain present so state is clean.
    draw_scene(cmds[2]);
    Barrier(cmds[2],
            {ImageBarrier(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
    record_swapchain_ui_and_submit(cmds[2]);

    // 4. Static MRT -> UI menu: Frame 5 enables veto, Frames 6..10 stay vetoed (no ping-pong).
    bool menu_no_pingpong_ok = true;
    for (int f = 0; f < 6; ++f) {
        vkResetCommandBuffer(cmd, 0);
        vkBeginCommandBuffer(cmd, &bi);
        draw_mrt(cmd, mrt0, mrt1, &depth, kSceneW, kSceneH, mrt_pipe);
        record_swapchain_ui_and_submit(cmd);
        const float px = read_rgba_at(mrt0.image, rgba16f, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                      kSceneW, kSceneH, 500, 200)[3];
        if (f >= 1 && px <= 0.9f) {
            menu_no_pingpong_ok = false;
        }
    }

    vkDeviceWaitIdle(device);
    for (VkImageView v : sc_views) {
        vkDestroyImageView(device, v, nullptr);
    }
    vkDestroySwapchainKHR(device, swapchain, nullptr);
    DestroyImage(device, &scene_color);
    DestroyImage(device, &mrt0);
    DestroyImage(device, &mrt1);
    DestroyImage(device, &depth);
    DestroyImage(device, &sw_mrt0);
    DestroyImage(device, &sw_mrt1);
    DestroyImage(device, &sw_depth);
    vkDestroyBuffer(device, ubo_buf, nullptr);
    vkFreeMemory(device, ubo_mem, nullptr);
    vkDestroySampler(device, sampler, nullptr);
    vkDestroyDescriptorPool(device, dp, nullptr);
    vkDestroyDescriptorSetLayout(device, scene_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, ui_dsl, nullptr);
    vkDestroyPipelineLayout(device, scene_pl, nullptr);
    vkDestroyPipelineLayout(device, mrt_pl, nullptr);
    vkDestroyPipelineLayout(device, ui_pl, nullptr);
    vkDestroyPipeline(device, scene_pipe, nullptr);
    vkDestroyPipeline(device, mrt_pipe, nullptr);
    vkDestroyPipeline(device, mrt_no_depth_pipe, nullptr);
    vkDestroyPipeline(device, ui_pipe, nullptr);
    vkDestroyShaderModule(device, vert_mod, nullptr);
    vkDestroyShaderModule(device, scene_frag, nullptr);
    vkDestroyShaderModule(device, mrt_frag, nullptr);
    vkDestroyShaderModule(device, ui_frag, nullptr);
    vkDestroyFence(device, acq_fence, nullptr);
    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);

    std::printf("drs_viewport metaphor_mrt_diag: aux_mrt=%s swapchain_extent_mrt=%s "
                "mff_overlap=%s menu_no_pingpong=%s\n",
                aux_mrt_ok ? "ok" : "bad", swapchain_extent_mrt_ok ? "ok" : "bad",
                mff_overlap_ok ? "ok" : "bad", menu_no_pingpong_ok ? "ok" : "bad");
    return (aux_mrt_ok && swapchain_extent_mrt_ok && mff_overlap_ok && menu_no_pingpong_ok) ? 0
                                                                                             : 1;
}

int RunMetaphorEarlyNextFrameTest(const char* vert_path, const char* scene_frag_path,
                                  const char* mrt_frag_path, const char* ui_frag_path) {
    constexpr uint32_t kSwapW = 800;
    constexpr uint32_t kSwapH = 360;
    constexpr uint32_t kSceneW = 640;
    constexpr uint32_t kSceneH = 360;
    constexpr uint32_t kShadowW = 256;
    constexpr uint32_t kShadowH = 256;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    uint32_t qf = 0;
    if (!InitHeadlessDeviceInstance("bine-drs-metaphor-early-next-frame", &instance, &physical,
                                    &surface, &qf, nullptr, nullptr)) {
        return 1;
    }
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = qf;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &prio;
    const char* enabled_dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkPhysicalDeviceDynamicRenderingFeatures dyn_feat{};
    dyn_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
    dyn_feat.dynamicRendering = VK_TRUE;
    VkDeviceCreateInfo dev_info{};
    dev_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_info.pNext = &dyn_feat;
    dev_info.queueCreateInfoCount = 1;
    dev_info.pQueueCreateInfos = &queue_info;
    dev_info.enabledExtensionCount = 1;
    dev_info.ppEnabledExtensionNames = enabled_dev_exts;
    VkDevice device = VK_NULL_HANDLE;
    if (vkCreateDevice(physical, &dev_info, nullptr, &device) != VK_SUCCESS) {
        return 1;
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, qf, 0, &queue);

    VkCommandPoolCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp_ci.queueFamilyIndex = qf;
    VkCommandPool pool = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &cp_ci, nullptr, &pool);
    VkCommandBufferAllocateInfo cb_ai{};
    cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cb_ai.commandPool = pool;
    cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_ai.commandBufferCount = 4;
    VkCommandBuffer cmds[4]{};
    vkAllocateCommandBuffers(device, &cb_ai, cmds);
    VkCommandBuffer cmd = cmds[3];

    const VkFormat rgba16f = VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkFormat sc_fmt = VK_FORMAT_B8G8R8A8_UNORM;
    const VkImageUsageFlags col_usage =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    Image scene_color = CreateImage2D(device, physical, rgba16f, kSceneW, kSceneH, col_usage, false);
    Image hdr_aux = CreateImage2D(device, physical, rgba16f, kSceneW, kSceneH, col_usage, false);
    Image mrt0 = CreateImage2D(device, physical, rgba16f, kSceneW, kSceneH, col_usage, false);
    Image mrt1 = CreateImage2D(device, physical, rgba16f, kSceneW, kSceneH, col_usage, false);
    Image depth = CreateImage2D(device, physical, VK_FORMAT_D32_SFLOAT, kSceneW, kSceneH,
                                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                true);
    Image shadow_map = CreateImage2D(device, physical, VK_FORMAT_D32_SFLOAT, kShadowW, kShadowH,
                                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, true);

    VkBuffer ubo_buf = VK_NULL_HANDLE;
    VkDeviceMemory ubo_mem = VK_NULL_HANDLE;
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = 256;
        bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vkCreateBuffer(device, &bci, nullptr, &ubo_buf);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, ubo_buf, &mr);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex =
            MemoryType(physical, mr.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(device, &mai, nullptr, &ubo_mem);
        vkBindBufferMemory(device, ubo_buf, ubo_mem, 0);
        void* p = nullptr;
        vkMapMemory(device, ubo_mem, 0, 256, 0, &p);
        std::memset(p, 0, 256);
        vkUnmapMemory(device, ubo_mem);
    }

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    VkSampler sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &sci, nullptr, &sampler);

    VkDescriptorSetLayoutBinding scene_b{};
    scene_b.binding = 5;
    scene_b.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    scene_b.descriptorCount = 1;
    scene_b.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo scene_dsl_ci{};
    scene_dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    scene_dsl_ci.bindingCount = 1;
    scene_dsl_ci.pBindings = &scene_b;
    VkDescriptorSetLayout scene_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &scene_dsl_ci, nullptr, &scene_dsl);

    VkDescriptorSetLayoutBinding ui_b{};
    ui_b.binding = 0;
    ui_b.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    ui_b.descriptorCount = 1;
    ui_b.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo ui_dsl_ci{};
    ui_dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ui_dsl_ci.bindingCount = 1;
    ui_dsl_ci.pBindings = &ui_b;
    VkDescriptorSetLayout ui_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &ui_dsl_ci, nullptr, &ui_dsl);

    VkPushConstantRange scene_pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo scene_pl_ci{};
    scene_pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    scene_pl_ci.setLayoutCount = 1;
    scene_pl_ci.pSetLayouts = &scene_dsl;
    scene_pl_ci.pushConstantRangeCount = 1;
    scene_pl_ci.pPushConstantRanges = &scene_pcr;
    VkPipelineLayout scene_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &scene_pl_ci, nullptr, &scene_pl);

    VkPipelineLayoutCreateInfo mrt_pl_ci{};
    mrt_pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout mrt_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &mrt_pl_ci, nullptr, &mrt_pl);

    VkPushConstantRange ui_pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
    VkPipelineLayoutCreateInfo ui_pl_ci{};
    ui_pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    ui_pl_ci.setLayoutCount = 1;
    ui_pl_ci.pSetLayouts = &ui_dsl;
    ui_pl_ci.pushConstantRangeCount = 1;
    ui_pl_ci.pPushConstantRanges = &ui_pcr;
    VkPipelineLayout ui_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &ui_pl_ci, nullptr, &ui_pl);

    VkDescriptorPoolSize pool_sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
                                         {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2}};
    VkDescriptorPoolCreateInfo dp_ci{};
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.maxSets = 4;
    dp_ci.poolSizeCount = 2;
    dp_ci.pPoolSizes = pool_sizes;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &dp_ci, nullptr, &dp);

    VkDescriptorSet scene_ds = VK_NULL_HANDLE;
    VkDescriptorSet ui_scene_ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ds_ai{};
    ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ds_ai.descriptorPool = dp;
    ds_ai.descriptorSetCount = 1;
    ds_ai.pSetLayouts = &scene_dsl;
    vkAllocateDescriptorSets(device, &ds_ai, &scene_ds);
    ds_ai.pSetLayouts = &ui_dsl;
    vkAllocateDescriptorSets(device, &ds_ai, &ui_scene_ds);

    VkDescriptorBufferInfo dbi{ubo_buf, 0, 256};
    VkWriteDescriptorSet w_ubo{};
    w_ubo.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w_ubo.dstSet = scene_ds;
    w_ubo.dstBinding = 5;
    w_ubo.descriptorCount = 1;
    w_ubo.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    w_ubo.pBufferInfo = &dbi;
    vkUpdateDescriptorSets(device, 1, &w_ubo, 0, nullptr);

    VkDescriptorImageInfo scene_dii{sampler, scene_color.view,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w_img{};
    w_img.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w_img.dstSet = ui_scene_ds;
    w_img.dstBinding = 0;
    w_img.descriptorCount = 1;
    w_img.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w_img.pImageInfo = &scene_dii;
    vkUpdateDescriptorSets(device, 1, &w_img, 0, nullptr);

    VkShaderModule vert_mod = CreateModule(device, ReadSpirv(vert_path));
    VkShaderModule scene_frag = CreateModule(device, ReadSpirv(scene_frag_path));
    VkShaderModule mrt_frag = CreateModule(device, ReadSpirv(mrt_frag_path));
    VkShaderModule ui_frag = CreateModule(device, ReadSpirv(ui_frag_path));
    auto make_pipe = [&](VkShaderModule frag, VkPipelineLayout layout, const VkFormat* color_fmts,
                         uint32_t color_count, VkFormat depth_fmt) {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = Stage(VK_SHADER_STAGE_VERTEX_BIT, vert_mod);
        uint32_t stage_count = 1;
        if (frag != VK_NULL_HANDLE) {
            stages[1] = Stage(VK_SHADER_STAGE_FRAGMENT_BIT, frag);
            stage_count = 2;
        }
        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{};
        vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp.viewportCount = 1;
        vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = depth_fmt != VK_FORMAT_UNDEFINED ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = depth_fmt != VK_FORMAT_UNDEFINED ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        std::vector<VkPipelineColorBlendAttachmentState> cbs(color_count);
        for (auto& cb : cbs) {
            cb.colorWriteMask = 0xf;
        }
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.logicOp = VK_LOGIC_OP_COPY;
        cb.attachmentCount = color_count;
        cb.pAttachments = cbs.data();
        const VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{};
        dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = 2;
        dyn.pDynamicStates = dyn_states;
        VkPipelineRenderingCreateInfo rend{};
        rend.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rend.colorAttachmentCount = color_count;
        rend.pColorAttachmentFormats = color_fmts;
        rend.depthAttachmentFormat = depth_fmt;
        VkGraphicsPipelineCreateInfo gp{};
        gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gp.pNext = &rend;
        gp.stageCount = stage_count;
        gp.pStages = stages;
        gp.pVertexInputState = &vi;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vp;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pDepthStencilState = &ds;
        gp.pColorBlendState = &cb;
        gp.pDynamicState = &dyn;
        gp.layout = layout;
        VkPipeline pipe = VK_NULL_HANDLE;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp, nullptr, &pipe);
        return pipe;
    };

    const VkFormat mrt_fmts[2] = {rgba16f, rgba16f};
    VkPipeline scene_pipe = make_pipe(scene_frag, scene_pl, &rgba16f, 1, VK_FORMAT_D32_SFLOAT);
    VkPipeline hdr_no_depth_pipe =
        make_pipe(scene_frag, scene_pl, &rgba16f, 1, VK_FORMAT_UNDEFINED);
    VkPipeline mrt_pipe = make_pipe(mrt_frag, mrt_pl, mrt_fmts, 2, VK_FORMAT_D32_SFLOAT);
    VkPipeline shadow_pipe =
        make_pipe(VK_NULL_HANDLE, mrt_pl, nullptr, 0, VK_FORMAT_D32_SFLOAT);
    VkPipeline ui_pipe = make_pipe(ui_frag, ui_pl, &sc_fmt, 1, VK_FORMAT_UNDEFINED);

    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps);
    VkSwapchainCreateInfoKHR sc_ci{};
    sc_ci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sc_ci.surface = surface;
    sc_ci.minImageCount = std::max<uint32_t>(3u, caps.minImageCount);
    sc_ci.imageFormat = sc_fmt;
    sc_ci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sc_ci.imageExtent = {kSwapW, kSwapH};
    sc_ci.imageArrayLayers = 1;
    sc_ci.imageUsage =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    sc_ci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sc_ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sc_ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    vkCreateSwapchainKHR(device, &sc_ci, nullptr, &swapchain);
    uint32_t sc_count = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, nullptr);
    std::vector<VkImage> sc_imgs(sc_count);
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, sc_imgs.data());
    std::vector<VkImageView> sc_views(sc_count);
    for (uint32_t i = 0; i < sc_count; ++i) {
        VkImageViewCreateInfo iv{};
        iv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        iv.image = sc_imgs[i];
        iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
        iv.format = sc_fmt;
        iv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device, &iv, nullptr, &sc_views[i]);
    }

    auto read_rgba_at = [&](VkImage img, VkFormat fmt, VkImageLayout layout, uint32_t w, uint32_t h,
                            uint32_t px, uint32_t py) -> std::array<float, 4> {
        const uint32_t bpp = fmt == rgba16f ? 8u : 4u;
        const VkDeviceSize size = static_cast<VkDeviceSize>(w) * h * bpp;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = size;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vkCreateBuffer(device, &bci, nullptr, &buf);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, buf, &mr);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex =
            MemoryType(physical, mr.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(device, &mai, nullptr, &mem);
        vkBindBufferMemory(device, buf, mem, 0);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &bi);
        Barrier(cmd, {ImageBarrier(img, fmt, layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)});
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {w, h, 1};
        vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &region);
        Barrier(cmd, {ImageBarrier(img, fmt, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, layout)});
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        void* mapped = nullptr;
        vkMapMemory(device, mem, 0, size, 0, &mapped);
        const size_t idx = (static_cast<size_t>(py) * w + px) * 4;
        std::array<float, 4> out{0.0f, 0.0f, 0.0f, 0.0f};
        if (fmt == rgba16f) {
            const auto* half = static_cast<const uint16_t*>(mapped);
            for (int c = 0; c < 4; ++c) {
                out[c] = HalfToFloat(half[idx + c]);
            }
        } else {
            const auto* u8 = static_cast<const uint8_t*>(mapped);
            for (int c = 0; c < 4; ++c) {
                out[c] = static_cast<float>(u8[idx + c]) / 255.0f;
            }
            if (fmt == VK_FORMAT_B8G8R8A8_UNORM) {
                std::swap(out[0], out[2]);
            }
        }
        vkUnmapMemory(device, mem);
        vkDestroyBuffer(device, buf, nullptr);
        vkFreeMemory(device, mem, nullptr);
        return out;
    };

    auto draw_shadow = [&](VkCommandBuffer c) {
        Barrier(c, {ImageBarrier(shadow_map.image, shadow_map.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
        VkRenderingAttachmentInfo dep_att{};
        dep_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        dep_att.imageView = shadow_map.view;
        dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        dep_att.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kShadowW, kShadowH}};
        ri.layerCount = 1;
        ri.pDepthAttachment = &dep_att;
        vkCmdBeginRendering(c, &ri);
        VkViewport vp{0.0f, 0.0f, static_cast<float>(kShadowW), static_cast<float>(kShadowH),
                      0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {kShadowW, kShadowH}};
        vkCmdSetViewport(c, 0, 1, &vp);
        vkCmdSetScissor(c, 0, 1, &sc);
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipe);
        vkCmdDraw(c, 3, 1, 0, 0);
        vkCmdEndRendering(c);
    };

    auto draw_hdr_no_depth = [&](VkCommandBuffer c) {
        Barrier(c, {ImageBarrier(hdr_aux.image, rgba16f, VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
        VkRenderingAttachmentInfo col_att{};
        col_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        col_att.imageView = hdr_aux.view;
        col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        col_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kSceneW, kSceneH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &col_att;
        vkCmdBeginRendering(c, &ri);
        VkViewport vp{0.0f, 0.0f, static_cast<float>(kSceneW), static_cast<float>(kSceneH),
                      0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {kSceneW, kSceneH}};
        vkCmdSetViewport(c, 0, 1, &vp);
        vkCmdSetScissor(c, 0, 1, &sc);
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, hdr_no_depth_pipe);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1, &scene_ds, 0,
                                nullptr);
        float pc[8]{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        vkCmdPushConstants(c, scene_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), pc);
        vkCmdDraw(c, 3, 1, 0, 0);
        vkCmdEndRendering(c);
    };

    auto draw_mrt = [&](VkCommandBuffer c) {
        Barrier(c, {ImageBarrier(mrt0.image, rgba16f, VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                    ImageBarrier(mrt1.image, rgba16f, VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                    ImageBarrier(depth.image, depth.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
        VkRenderingAttachmentInfo atts[2]{};
        atts[0].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        atts[0].imageView = mrt0.view;
        atts[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1] = atts[0];
        atts[1].imageView = mrt1.view;
        VkRenderingAttachmentInfo dep_att{};
        dep_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        dep_att.imageView = depth.view;
        dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        dep_att.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kSceneW, kSceneH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 2;
        ri.pColorAttachments = atts;
        ri.pDepthAttachment = &dep_att;
        vkCmdBeginRendering(c, &ri);
        VkViewport vp{0.0f, 0.0f, static_cast<float>(kSceneW), static_cast<float>(kSceneH),
                      0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {kSceneW, kSceneH}};
        vkCmdSetViewport(c, 0, 1, &vp);
        vkCmdSetScissor(c, 0, 1, &sc);
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, mrt_pipe);
        vkCmdDraw(c, 3, 1, 0, 0);
        vkCmdEndRendering(c);
    };

    auto draw_scene = [&](VkCommandBuffer c) {
        Barrier(c, {ImageBarrier(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                    ImageBarrier(depth.image, depth.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
        VkRenderingAttachmentInfo col_att{};
        col_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        col_att.imageView = scene_color.view;
        col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        col_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingAttachmentInfo dep_att{};
        dep_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        dep_att.imageView = depth.view;
        dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        dep_att.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kSceneW, kSceneH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &col_att;
        ri.pDepthAttachment = &dep_att;
        vkCmdBeginRendering(c, &ri);
        VkViewport vp{0.0f, 0.0f, static_cast<float>(kSceneW), static_cast<float>(kSceneH),
                      0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {kSceneW, kSceneH}};
        vkCmdSetViewport(c, 0, 1, &vp);
        vkCmdSetScissor(c, 0, 1, &sc);
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pipe);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1, &scene_ds, 0,
                                nullptr);
        float pc[8]{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        vkCmdPushConstants(c, scene_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), pc);
        vkCmdDraw(c, 3, 1, 0, 0);
        vkCmdEndRendering(c);
        Barrier(c, {ImageBarrier(scene_color.image, rgba16f,
                                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
    };

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence acq_fence = VK_NULL_HANDLE;
    vkCreateFence(device, &fci, nullptr, &acq_fence);

    auto acquire_sc = [&]() -> uint32_t {
        uint32_t sc_idx = 0;
        vkAcquireNextImageKHR(device, swapchain, 1000000000ULL, VK_NULL_HANDLE, acq_fence,
                              &sc_idx);
        vkWaitForFences(device, 1, &acq_fence, VK_TRUE, UINT64_MAX);
        vkResetFences(device, 1, &acq_fence);
        return sc_idx;
    };

    auto record_swapchain_pass = [&](VkCommandBuffer c, uint32_t sc_idx) {
        Barrier(c, {ImageBarrier(sc_imgs[sc_idx], sc_fmt, VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
        VkRenderingAttachmentInfo ui_att{};
        ui_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ui_att.imageView = sc_views[sc_idx];
        ui_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ui_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ui_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kSwapW, kSwapH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ui_att;
        vkCmdBeginRendering(c, &ri);
        VkViewport vp{0.0f, 0.0f, static_cast<float>(kSwapW), static_cast<float>(kSwapH),
                      0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {kSwapW, kSwapH}};
        vkCmdSetViewport(c, 0, 1, &vp);
        vkCmdSetScissor(c, 0, 1, &sc);
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pl, 0, 1, &ui_scene_ds, 0,
                                nullptr);
        float ui_pc[4]{0.0f, 0.0f, 0.0f, 0.0f};
        vkCmdPushConstants(c, ui_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ui_pc), ui_pc);
        vkCmdDraw(c, 3, 1, 0, 0);
        vkCmdEndRendering(c);
        Barrier(c, {ImageBarrier(sc_imgs[sc_idx], sc_fmt, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                 VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)});
    };

    auto submit_cb = [&](VkCommandBuffer c) {
        vkEndCommandBuffer(c);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c;
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
    };

    auto present_sc = [&](uint32_t sc_idx) {
        VkPresentInfoKHR pi{};
        pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi.swapchainCount = 1;
        pi.pSwapchains = &swapchain;
        pi.pImageIndices = &sc_idx;
        vkQueuePresentKHR(queue, &pi);
    };

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

    // A. Cross-CB: Frame N ([7] single-HDR + [0] sw=1) submitted; BEFORE OnPresent(N),
    //    cmds[1] records [1..3] shadow -> [4..5] HDR(d=0) -> [6] MRT(d=1); then OnPresent(N);
    //    then cmds[1] finishes [7] single-HDR -> [8] sw=1 -> OnPresent(N+1).
    uint32_t sc_a0 = acquire_sc();
    vkResetCommandBuffer(cmds[0], 0);
    vkBeginCommandBuffer(cmds[0], &bi);
    draw_scene(cmds[0]);
    record_swapchain_pass(cmds[0], sc_a0);
    submit_cb(cmds[0]);
    const float a0_up =
        read_rgba_at(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     kSceneW, kSceneH, 500, 200)[3];

    vkResetCommandBuffer(cmds[1], 0);
    vkBeginCommandBuffer(cmds[1], &bi);
    for (int s = 0; s < 3; ++s) {
        draw_shadow(cmds[1]);
    }
    draw_hdr_no_depth(cmds[1]);
    draw_hdr_no_depth(cmds[1]);
    draw_mrt(cmds[1]);
    present_sc(sc_a0);

    uint32_t sc_a1 = acquire_sc();
    draw_scene(cmds[1]);
    record_swapchain_pass(cmds[1], sc_a1);
    submit_cb(cmds[1]);
    present_sc(sc_a1);
    const float a1_up =
        read_rgba_at(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     kSceneW, kSceneH, 500, 200)[3];
    const bool cross_cb_ok = (a0_up > 0.9f) && (a1_up > 0.9f);

    // B. Same-CB: Frame N records scene + [0] sw=1, then in the SAME CB records
    //    [1..3] shadow -> [4..5] HDR(d=0) -> [6] MRT(d=1) before OnPresent(N),
    //    then OnPresent(N), then cmds[1] finishes [7] single-HDR -> [8] sw=1 -> OnPresent(N+1).
    uint32_t sc_b0 = acquire_sc();
    vkResetCommandBuffer(cmds[0], 0);
    vkBeginCommandBuffer(cmds[0], &bi);
    draw_scene(cmds[0]);
    record_swapchain_pass(cmds[0], sc_b0);
    for (int s = 0; s < 3; ++s) {
        draw_shadow(cmds[0]);
    }
    draw_hdr_no_depth(cmds[0]);
    draw_hdr_no_depth(cmds[0]);
    draw_mrt(cmds[0]);
    submit_cb(cmds[0]);
    present_sc(sc_b0);

    uint32_t sc_b1 = acquire_sc();
    vkResetCommandBuffer(cmds[1], 0);
    vkBeginCommandBuffer(cmds[1], &bi);
    draw_scene(cmds[1]);
    record_swapchain_pass(cmds[1], sc_b1);
    submit_cb(cmds[1]);
    present_sc(sc_b1);
    const float b1_up =
        read_rgba_at(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     kSceneW, kSceneH, 500, 200)[3];
    const bool same_cb_ok = (b1_up > 0.9f);

    // C. Two frames in flight: Frame N, N+1, and N+2 all record & submit before any OnPresent!
    uint32_t sc_c0 = acquire_sc();
    vkResetCommandBuffer(cmds[0], 0);
    vkBeginCommandBuffer(cmds[0], &bi);
    draw_scene(cmds[0]);
    record_swapchain_pass(cmds[0], sc_c0);
    submit_cb(cmds[0]);

    uint32_t sc_c1 = acquire_sc();
    vkResetCommandBuffer(cmds[1], 0);
    vkBeginCommandBuffer(cmds[1], &bi);
    for (int s = 0; s < 3; ++s) {
        draw_shadow(cmds[1]);
    }
    draw_hdr_no_depth(cmds[1]);
    draw_hdr_no_depth(cmds[1]);
    draw_mrt(cmds[1]);
    draw_scene(cmds[1]);
    record_swapchain_pass(cmds[1], sc_c1);
    submit_cb(cmds[1]);

    uint32_t sc_c2 = acquire_sc();
    vkResetCommandBuffer(cmds[2], 0);
    vkBeginCommandBuffer(cmds[2], &bi);
    for (int s = 0; s < 3; ++s) {
        draw_shadow(cmds[2]);
    }
    draw_hdr_no_depth(cmds[2]);
    draw_hdr_no_depth(cmds[2]);
    draw_mrt(cmds[2]);
    draw_scene(cmds[2]);
    record_swapchain_pass(cmds[2], sc_c2);
    submit_cb(cmds[2]);

    present_sc(sc_c0);
    present_sc(sc_c1);
    present_sc(sc_c2);
    const float c2_up =
        read_rgba_at(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     kSceneW, kSceneH, 500, 200)[3];
    const bool two_in_flight_ok = (c2_up > 0.9f);

    // D. Late vkQueueSubmit(CB_N) arriving AFTER frame N+1 already rolled over:
    //    CB_N's saw_swapchain_pass and upscaled_in_cmd must NOT poison frame N+1.
    uint32_t sc_d0 = acquire_sc();
    vkResetCommandBuffer(cmds[0], 0);
    vkBeginCommandBuffer(cmds[0], &bi);
    draw_scene(cmds[0]);
    record_swapchain_pass(cmds[0], sc_d0);
    // Intentionally do NOT submit cmds[0] yet!

    uint32_t sc_d1 = acquire_sc();
    vkResetCommandBuffer(cmds[1], 0);
    vkBeginCommandBuffer(cmds[1], &bi);
    for (int s = 0; s < 3; ++s) {
        draw_shadow(cmds[1]);
    }
    draw_hdr_no_depth(cmds[1]);
    draw_hdr_no_depth(cmds[1]);
    draw_mrt(cmds[1]); // rolls ds forward to frame N+1

    // Late submit of CB_N after frame N+1 already rolled over.
    submit_cb(cmds[0]);

    draw_scene(cmds[1]);
    record_swapchain_pass(cmds[1], sc_d1);
    submit_cb(cmds[1]);
    present_sc(sc_d0);
    present_sc(sc_d1);
    const float d1_up =
        read_rgba_at(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     kSceneW, kSceneH, 500, 200)[3];
    const bool late_submit_ok = (d1_up > 0.9f);

    // E. Concurrent present thread (DrsViewport::OnPresent + Frames::Present) overlapping
    //    command recording of frame N+1 on a separate command pool across 8 frames.
    VkCommandPool pool2 = VK_NULL_HANDLE;
    {
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = qf;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vkCreateCommandPool(device, &cpci, nullptr, &pool2);
    }
    VkCommandBuffer cb_cs = VK_NULL_HANDLE;
    {
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = pool2;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        vkAllocateCommandBuffers(device, &cbai, &cb_cs);
    }
    bool concurrent_present_ok = true;
    for (int iter = 0; iter < 8; ++iter) {
        uint32_t sc_e0 = acquire_sc();
        vkResetCommandBuffer(cmds[0], 0);
        vkBeginCommandBuffer(cmds[0], &bi);
        draw_scene(cmds[0]);
        record_swapchain_pass(cmds[0], sc_e0);
        submit_cb(cmds[0]);

        uint32_t sc_e1 = acquire_sc();
        std::thread present_thread([&]() { present_sc(sc_e0); });

        vkResetCommandBuffer(cb_cs, 0);
        vkBeginCommandBuffer(cb_cs, &bi);
        for (int s = 0; s < 3; ++s) {
            draw_shadow(cb_cs);
        }
        draw_hdr_no_depth(cb_cs);
        draw_hdr_no_depth(cb_cs);
        draw_mrt(cb_cs);
        draw_scene(cb_cs);
        record_swapchain_pass(cb_cs, sc_e1);
        vkEndCommandBuffer(cb_cs);

        present_thread.join();
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb_cs;
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        present_sc(sc_e1);
        const float e1_up =
            read_rgba_at(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         kSceneW, kSceneH, 500, 200)[3];
        if (e1_up <= 0.9f) {
            concurrent_present_ok = false;
        }
    }

    vkDeviceWaitIdle(device);
    vkDestroyCommandPool(device, pool2, nullptr);
    for (VkImageView v : sc_views) {
        vkDestroyImageView(device, v, nullptr);
    }
    vkDestroySwapchainKHR(device, swapchain, nullptr);
    DestroyImage(device, &scene_color);
    DestroyImage(device, &hdr_aux);
    DestroyImage(device, &mrt0);
    DestroyImage(device, &mrt1);
    DestroyImage(device, &depth);
    DestroyImage(device, &shadow_map);
    vkDestroyBuffer(device, ubo_buf, nullptr);
    vkFreeMemory(device, ubo_mem, nullptr);
    vkDestroySampler(device, sampler, nullptr);
    vkDestroyDescriptorPool(device, dp, nullptr);
    vkDestroyDescriptorSetLayout(device, scene_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, ui_dsl, nullptr);
    vkDestroyPipelineLayout(device, scene_pl, nullptr);
    vkDestroyPipelineLayout(device, mrt_pl, nullptr);
    vkDestroyPipelineLayout(device, ui_pl, nullptr);
    vkDestroyPipeline(device, scene_pipe, nullptr);
    vkDestroyPipeline(device, hdr_no_depth_pipe, nullptr);
    vkDestroyPipeline(device, mrt_pipe, nullptr);
    vkDestroyPipeline(device, shadow_pipe, nullptr);
    vkDestroyPipeline(device, ui_pipe, nullptr);
    vkDestroyShaderModule(device, vert_mod, nullptr);
    vkDestroyShaderModule(device, scene_frag, nullptr);
    vkDestroyShaderModule(device, mrt_frag, nullptr);
    vkDestroyShaderModule(device, ui_frag, nullptr);
    vkDestroyFence(device, acq_fence, nullptr);
    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);

    std::printf("drs_viewport metaphor_early_next_frame: cross_cb=%s same_cb=%s "
                "two_in_flight=%s late_submit=%s concurrent_present=%s\n",
                cross_cb_ok ? "ok" : "bad", same_cb_ok ? "ok" : "bad",
                two_in_flight_ok ? "ok" : "bad", late_submit_ok ? "ok" : "bad",
                concurrent_present_ok ? "ok" : "bad");
    return (cross_cb_ok && same_cb_ok && two_in_flight_ok && late_submit_ok &&
            concurrent_present_ok)
               ? 0
               : 1;
}

int RunGplMaint5Test(const char* vert_path, const char* scene_frag_path,
                     const char* tonemap_frag_path, const char* ui_frag_path) {
    const VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr,
                                     "bine-drs-gpl-maint5", 1, nullptr, 0, VK_API_VERSION_1_3};
    const char* inst_exts[] = {VK_KHR_SURFACE_EXTENSION_NAME, "VK_EXT_headless_surface"};
    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app_info;
    instance_info.enabledExtensionCount = 2;
    instance_info.ppEnabledExtensionNames = inst_exts;

    std::vector<const char*> enabled_layers;
    if (const char* val = std::getenv("BINE_ENABLE_VALIDATION");
        val != nullptr && std::strcmp(val, "1") == 0) {
        enabled_layers.push_back("VK_LAYER_KHRONOS_validation");
    }
    if (!enabled_layers.empty()) {
        instance_info.enabledLayerCount = static_cast<uint32_t>(enabled_layers.size());
        instance_info.ppEnabledLayerNames = enabled_layers.data();
    }

    VkInstance instance = VK_NULL_HANDLE;
    VkResult res = vkCreateInstance(&instance_info, nullptr, &instance);
    if (res != VK_SUCCESS) {
        return Fail("gpl_maint5 vkCreateInstance", res);
    }

    auto create_headless = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(
        vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT"));
    if (create_headless == nullptr) {
        return Fail("vkCreateHeadlessSurfaceEXT missing", VK_ERROR_EXTENSION_NOT_PRESENT);
    }
    VkHeadlessSurfaceCreateInfoEXT surface_info{};
    surface_info.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    res = create_headless(instance, &surface_info, nullptr, &surface);
    if (res != VK_SUCCESS) {
        return Fail("gpl_maint5 vkCreateHeadlessSurfaceEXT", res);
    }

    uint32_t physical_count = 0;
    vkEnumeratePhysicalDevices(instance, &physical_count, nullptr);
    std::vector<VkPhysicalDevice> physicals(physical_count);
    vkEnumeratePhysicalDevices(instance, &physical_count, physicals.data());
    VkPhysicalDevice physical = physicals[0];
    for (VkPhysicalDevice candidate : physicals) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(candidate, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            physical = candidate;
            break;
        }
    }

    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> dev_exts(ext_count);
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &ext_count, dev_exts.data());
    auto has_dev_ext = [&](const char* name) {
        for (const auto& ext : dev_exts) {
            if (std::strcmp(ext.extensionName, name) == 0) {
                return true;
            }
        }
        return false;
    };
    const bool has_gpl = has_dev_ext(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME) &&
                         has_dev_ext(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
    const bool has_m5 = has_dev_ext(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
    if (!has_gpl || !has_m5) {
        std::fprintf(stderr, "gpl_maint5: missing required extensions (gpl=%d m5=%d)\n",
                     has_gpl ? 1 : 0, has_m5 ? 1 : 0);
        return 1;
    }

    uint32_t queue_family = 0;
    uint32_t q_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &q_count, nullptr);
    std::vector<VkQueueFamilyProperties> q_props(q_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &q_count, q_props.data());
    for (uint32_t i = 0; i < q_count; ++i) {
        if ((q_props[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            queue_family = i;
            break;
        }
    }

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &prio;

    std::vector<const char*> enabled_dev_exts = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME,
        VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME,
        VK_KHR_MAINTENANCE_5_EXTENSION_NAME,
    };
    VkPhysicalDevicePipelineCreationCacheControlFeatures pccc_feat{};
    pccc_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES;
    pccc_feat.pipelineCreationCacheControl = VK_TRUE;

    VkPhysicalDeviceMaintenance5FeaturesKHR m5_feat{};
    m5_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
    m5_feat.maintenance5 = VK_TRUE;
    m5_feat.pNext = &pccc_feat;

    VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl_feat{};
    gpl_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT;
    gpl_feat.graphicsPipelineLibrary = VK_TRUE;
    gpl_feat.pNext = &m5_feat;

    VkPhysicalDeviceDynamicRenderingFeatures dyn_feat{};
    dyn_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
    dyn_feat.dynamicRendering = VK_TRUE;
    dyn_feat.pNext = &gpl_feat;

    VkDeviceCreateInfo dev_info{};
    dev_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_info.pNext = &dyn_feat;
    dev_info.queueCreateInfoCount = 1;
    dev_info.pQueueCreateInfos = &queue_info;
    dev_info.enabledExtensionCount = static_cast<uint32_t>(enabled_dev_exts.size());
    dev_info.ppEnabledExtensionNames = enabled_dev_exts.data();

    VkDevice device = VK_NULL_HANDLE;
    res = vkCreateDevice(physical, &dev_info, nullptr, &device);
    if (res != VK_SUCCESS) {
        return Fail("gpl_maint5 vkCreateDevice", res);
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, queue_family, 0, &queue);

    constexpr uint32_t kW = 640;
    constexpr uint32_t kH = 360;
    const VkFormat hdr_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkFormat bgra_fmt = VK_FORMAT_B8G8R8A8_UNORM;
    const VkFormat d32_fmt = VK_FORMAT_D32_SFLOAT;

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &sci, nullptr, &sampler);

    VkDescriptorSetLayoutBinding scene_b{
        5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo scene_dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_b};
    VkDescriptorSetLayout scene_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &scene_dsl_ci, nullptr, &scene_dsl);

    VkDescriptorSetLayoutBinding one_b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                       VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo one_dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &one_b};
    VkDescriptorSetLayout one_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &one_dsl_ci, nullptr, &one_dsl);

    VkPushConstantRange pc_range{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1,
                                     &scene_dsl, 1, &pc_range};
    VkPipelineLayout scene_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &pl_ci, nullptr, &scene_pl);
    pl_ci.pSetLayouts = &one_dsl;
    VkPipelineLayout one_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &pl_ci, nullptr, &one_pl);

    VkShaderModule vert_mod = CreateModule(device, ReadSpirv(vert_path));
    VkShaderModule scene_frag = CreateModule(device, ReadSpirv(scene_frag_path));
    const std::vector<uint32_t> tonemap_words = ReadSpirv(tonemap_frag_path);
    VkShaderModule tonemap_frag_1 = CreateModule(device, tonemap_words);
    VkShaderModule tonemap_frag_2 = CreateModule(device, tonemap_words);
    VkShaderModule ui_frag = CreateModule(device, ReadSpirv(ui_frag_path));

    // 1. Create GPL libraries and a static-viewport pipeline BEFORE vkCreateSwapchainKHR
    //    (while scale == 1.0), using VkPipelineCreateFlags2CreateInfoKHR (maintenance5).
    VkPipeline gpl_vi_lib = VK_NULL_HANDLE;
    VkPipeline gpl_pre_lib = VK_NULL_HANDLE;
    VkPipeline gpl_fs_lib = VK_NULL_HANDLE;
    VkPipeline gpl_fo_lib = VK_NULL_HANDLE;
    {
        VkPipelineCreateFlags2CreateInfoKHR f2_lib{
            VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR, nullptr,
            VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR};

        VkGraphicsPipelineLibraryCreateInfoEXT vi_gpl{
            VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, &f2_lib,
            VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT};
        VkPipelineVertexInputStateCreateInfo vi{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkGraphicsPipelineCreateInfo vi_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &vi_gpl};
        vi_ci.pVertexInputState = &vi;
        vi_ci.pInputAssemblyState = &ia;
        res = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &vi_ci, nullptr, &gpl_vi_lib);
        if (res != VK_SUCCESS) {
            return Fail("gpl_maint5 create gpl_vi_lib", res);
        }

        VkGraphicsPipelineLibraryCreateInfoEXT pre_gpl{
            VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, &f2_lib,
            VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT};
        VkPipelineShaderStageCreateInfo vs_st{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
            VK_SHADER_STAGE_VERTEX_BIT, vert_mod, "main"};
        VkPipelineViewportStateCreateInfo vp{
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1,
            nullptr};
        VkPipelineRasterizationStateCreateInfo rs{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{
            VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyn_states};
        VkGraphicsPipelineCreateInfo pre_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                                            &pre_gpl};
        pre_ci.stageCount = 1;
        pre_ci.pStages = &vs_st;
        pre_ci.pViewportState = &vp;
        pre_ci.pRasterizationState = &rs;
        pre_ci.pDynamicState = &dyn;
        pre_ci.layout = one_pl;
        res = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pre_ci, nullptr, &gpl_pre_lib);
        if (res != VK_SUCCESS) {
            return Fail("gpl_maint5 create gpl_pre_lib", res);
        }

        VkGraphicsPipelineLibraryCreateInfoEXT fs_gpl{
            VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, &f2_lib,
            VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT};
        VkPipelineShaderStageCreateInfo fs_st{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
            VK_SHADER_STAGE_FRAGMENT_BIT, tonemap_frag_1, "main"};
        VkPipelineMultisampleStateCreateInfo ms{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkGraphicsPipelineCreateInfo fs_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &fs_gpl};
        fs_ci.stageCount = 1;
        fs_ci.pStages = &fs_st;
        fs_ci.pMultisampleState = &ms;
        fs_ci.pDepthStencilState = &ds;
        fs_ci.layout = one_pl;
        res = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &fs_ci, nullptr, &gpl_fs_lib);
        if (res != VK_SUCCESS) {
            return Fail("gpl_maint5 create gpl_fs_lib", res);
        }

        VkPipelineRenderingCreateInfo rend{
            VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, &f2_lib, 0, 1, &hdr_fmt, d32_fmt,
            VK_FORMAT_UNDEFINED};
        VkGraphicsPipelineLibraryCreateInfoEXT fo_gpl{
            VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, &rend,
            VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT};
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xf;
        VkPipelineColorBlendStateCreateInfo cb{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE,
            VK_LOGIC_OP_COPY, 1, &cba};
        VkGraphicsPipelineCreateInfo fo_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &fo_gpl};
        fo_ci.pMultisampleState = &ms;
        fo_ci.pColorBlendState = &cb;
        res = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &fo_ci, nullptr, &gpl_fo_lib);
        if (res != VK_SUCCESS) {
            return Fail("gpl_maint5 create gpl_fo_lib", res);
        }
    }

    // Also create a static-viewport pipeline BEFORE vkCreateSwapchainKHR with
    // VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR in Flags2CreateInfo.
    VkPipeline m5_pre_swapchain_pipe = VK_NULL_HANDLE;
    {
        VkPipelineShaderStageCreateInfo st[2]{};
        st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        st[0].module = vert_mod;
        st[0].pName = "main";
        st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        st[1].module = tonemap_frag_2;
        st[1].pName = "main";
        VkPipelineVertexInputStateCreateInfo vi{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkViewport static_vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f,
                             1.0f};
        VkRect2D static_sc{{0, 0}, {kW, kH}};
        VkPipelineViewportStateCreateInfo vp{
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &static_vp, 1,
            &static_sc};
        VkPipelineRasterizationStateCreateInfo rs{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xf;
        VkPipelineColorBlendStateCreateInfo cb{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE,
            VK_LOGIC_OP_COPY, 1, &cba};
        VkPipelineCreateFlags2CreateInfoKHR f2_fail{
            VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR, nullptr,
            VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR};
        VkPipelineRenderingCreateInfo rend{
            VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, &f2_fail, 0, 1, &hdr_fmt, d32_fmt,
            VK_FORMAT_UNDEFINED};
        VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rend};
        pci.stageCount = 2;
        pci.pStages = st;
        pci.pVertexInputState = &vi;
        pci.pInputAssemblyState = &ia;
        pci.pViewportState = &vp;
        pci.pRasterizationState = &rs;
        pci.pMultisampleState = &ms;
        pci.pDepthStencilState = &ds;
        pci.pColorBlendState = &cb;
        pci.layout = one_pl;
        res = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr,
                                        &m5_pre_swapchain_pipe);
        // With empty cache and FAIL_ON_COMPILE_REQUIRED, driver returns VK_PIPELINE_COMPILE_REQUIRED;
        // retry without FAIL_ON_COMPILE_REQUIRED so the app handle is valid while the layer
        // still records the original create info, or if driver succeeded keep it.
        if (res == VK_PIPELINE_COMPILE_REQUIRED) {
            f2_fail.flags = 0;
            res = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr,
                                            &m5_pre_swapchain_pipe);
        }
        if (res != VK_SUCCESS) {
            return Fail("gpl_maint5 create m5_pre_swapchain_pipe", res);
        }
    }

    // Destroy original fragment modules before swapchain creation to verify SPIR-V retention.
    vkDestroyShaderModule(device, tonemap_frag_1, nullptr);
    vkDestroyShaderModule(device, tonemap_frag_2, nullptr);

    // 2. Now create the swapchain (640x360, render_scale=0.5 -> 320x180).
    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps);
    VkSwapchainCreateInfoKHR sc_info{};
    sc_info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sc_info.surface = surface;
    sc_info.minImageCount = caps.minImageCount;
    sc_info.imageFormat = bgra_fmt;
    sc_info.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sc_info.imageExtent = {kW, kH};
    sc_info.imageArrayLayers = 1;
    sc_info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    sc_info.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sc_info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sc_info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sc_info.clipped = VK_TRUE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    res = vkCreateSwapchainKHR(device, &sc_info, nullptr, &swapchain);
    if (res != VK_SUCCESS) {
        return Fail("gpl_maint5 vkCreateSwapchainKHR", res);
    }
    uint32_t sc_count = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, nullptr);
    std::vector<VkImage> sc_images(sc_count);
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, sc_images.data());
    std::vector<VkImageView> sc_views(sc_count, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < sc_count; ++i) {
        VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        iv.image = sc_images[i];
        iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
        iv.format = bgra_fmt;
        iv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device, &iv, nullptr, &sc_views[i]);
    }

    // 3. Link GPL libraries AFTER swapchain creation, with
    //    VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR in Flags2CreateInfo.
    VkPipeline gpl_linked_pipe = VK_NULL_HANDLE;
    {
        VkPipeline libs[4] = {gpl_vi_lib, gpl_pre_lib, gpl_fs_lib, gpl_fo_lib};
        VkPipelineCreateFlags2CreateInfoKHR f2_fail{
            VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR, nullptr,
            VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR};
        VkPipelineLibraryCreateInfoKHR link_info{
            VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR, &f2_fail, 4, libs};
        VkGraphicsPipelineCreateInfo link_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                                             &link_info};
        link_ci.layout = one_pl;
        res = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &link_ci, nullptr,
                                        &gpl_linked_pipe);
        if (res == VK_PIPELINE_COMPILE_REQUIRED) {
            f2_fail.flags = 0;
            res = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &link_ci, nullptr,
                                            &gpl_linked_pipe);
        }
        if (res != VK_SUCCESS || gpl_linked_pipe == VK_NULL_HANDLE) {
            return Fail("gpl_maint5 link gpl_linked_pipe", res);
        }
    }

    // Also create a second executable pipeline with FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR
    // after swapchain to verify Flag2 stripping on non-GPL graphics pipelines too.
    VkPipeline m5_post_swapchain_pipe = VK_NULL_HANDLE;
    {
        VkShaderModule tonemap_frag_3 = CreateModule(device, tonemap_words);
        VkPipelineShaderStageCreateInfo st[2]{};
        st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        st[0].module = vert_mod;
        st[0].pName = "main";
        st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        st[1].module = tonemap_frag_3;
        st[1].pName = "main";
        VkPipelineVertexInputStateCreateInfo vi{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkPipelineViewportStateCreateInfo vp{
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1,
            nullptr};
        VkPipelineRasterizationStateCreateInfo rs{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xf;
        VkPipelineColorBlendStateCreateInfo cb{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE,
            VK_LOGIC_OP_COPY, 1, &cba};
        VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{
            VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyn_states};
        VkPipelineCreateFlags2CreateInfoKHR f2_fail{
            VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR, nullptr,
            VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR};
        VkPipelineRenderingCreateInfo rend{
            VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, &f2_fail, 0, 1, &hdr_fmt, d32_fmt,
            VK_FORMAT_UNDEFINED};
        VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rend};
        pci.stageCount = 2;
        pci.pStages = st;
        pci.pVertexInputState = &vi;
        pci.pInputAssemblyState = &ia;
        pci.pViewportState = &vp;
        pci.pRasterizationState = &rs;
        pci.pMultisampleState = &ms;
        pci.pDepthStencilState = &ds;
        pci.pColorBlendState = &cb;
        pci.pDynamicState = &dyn;
        pci.layout = one_pl;
        res = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr,
                                        &m5_post_swapchain_pipe);
        if (res == VK_PIPELINE_COMPILE_REQUIRED) {
            f2_fail.flags = 0;
            res = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr,
                                            &m5_post_swapchain_pipe);
        }
        vkDestroyShaderModule(device, tonemap_frag_3, nullptr);
        if (res != VK_SUCCESS || m5_post_swapchain_pipe == VK_NULL_HANDLE) {
            return Fail("gpl_maint5 create m5_post_swapchain_pipe", res);
        }
    }

    auto make_simple_pipe = [&](VkShaderModule fs, VkFormat color_fmt, VkFormat depth_fmt,
                                bool depth_test, bool depth_write, VkPipelineLayout layout) {
        VkPipelineShaderStageCreateInfo st[2]{};
        st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        st[0].module = vert_mod;
        st[0].pName = "main";
        st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        st[1].module = fs;
        st[1].pName = "main";
        VkPipelineVertexInputStateCreateInfo vi{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkPipelineViewportStateCreateInfo vp{
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1,
            nullptr};
        VkPipelineRasterizationStateCreateInfo rs{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = depth_test ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = depth_write ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xf;
        VkPipelineColorBlendStateCreateInfo cb{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE,
            VK_LOGIC_OP_COPY, 1, &cba};
        VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{
            VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyn_states};
        VkPipelineRenderingCreateInfo rend{
            VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, 1, &color_fmt, depth_fmt,
            VK_FORMAT_UNDEFINED};
        VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rend};
        pci.stageCount = 2;
        pci.pStages = st;
        pci.pVertexInputState = &vi;
        pci.pInputAssemblyState = &ia;
        pci.pViewportState = &vp;
        pci.pRasterizationState = &rs;
        pci.pMultisampleState = &ms;
        pci.pDepthStencilState = &ds;
        pci.pColorBlendState = &cb;
        pci.pDynamicState = &dyn;
        pci.layout = layout;
        VkPipeline pipe = VK_NULL_HANDLE;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe);
        return pipe;
    };

    VkPipeline scene_pipe = make_simple_pipe(scene_frag, hdr_fmt, d32_fmt, true, true, scene_pl);
    VkPipeline ui_pipe =
        make_simple_pipe(ui_frag, bgra_fmt, VK_FORMAT_UNDEFINED, false, false, one_pl);

    const VkImageUsageFlags color_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                          VK_IMAGE_USAGE_SAMPLED_BIT |
                                          VK_IMAGE_USAGE_STORAGE_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkImageUsageFlags depth_usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                          VK_IMAGE_USAGE_SAMPLED_BIT;
    Image scene_color = CreateImage2D(device, physical, hdr_fmt, kW, kH, color_usage, false);
    Image scene_depth = CreateImage2D(device, physical, d32_fmt, kW, kH, depth_usage, true);
    Image postfx_color = CreateImage2D(device, physical, hdr_fmt, kW, kH, color_usage, false);

    VkBuffer ubo_buf = VK_NULL_HANDLE;
    VkDeviceMemory ubo_mem = VK_NULL_HANDLE;
    {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 256,
                               VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE};
        vkCreateBuffer(device, &bci, nullptr, &ubo_buf);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, ubo_buf, &mr);
        VkMemoryAllocateInfo mai{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            MemoryType(physical, mr.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        vkAllocateMemory(device, &mai, nullptr, &ubo_mem);
        vkBindBufferMemory(device, ubo_buf, ubo_mem, 0);
        void* mapped = nullptr;
        vkMapMemory(device, ubo_mem, 0, 256, 0, &mapped);
        std::memset(mapped, 0, 256);
        vkUnmapMemory(device, ubo_mem);
    }

    VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
    };
    VkDescriptorPoolCreateInfo dp_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 4, 2,
                                     pool_sizes};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &dp_ci, nullptr, &dp);

    auto alloc_set = [&](VkDescriptorSetLayout dsl) {
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp,
                                        1, &dsl};
        VkDescriptorSet s = VK_NULL_HANDLE;
        vkAllocateDescriptorSets(device, &dai, &s);
        return s;
    };
    VkDescriptorSet scene_set = alloc_set(scene_dsl);
    VkDescriptorSet postfx_set = alloc_set(one_dsl);
    VkDescriptorSet ui_set = alloc_set(one_dsl);

    VkDescriptorBufferInfo ubo_info{ubo_buf, 0, 256};
    VkDescriptorImageInfo scene_ii{sampler, scene_color.view,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo postfx_ii{sampler, postfx_color.view,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet writes[3]{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_set, 5, 0, 1,
                 VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &ubo_info, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postfx_set, 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &scene_ii, nullptr, nullptr};
    writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ui_set, 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &postfx_ii, nullptr, nullptr};
    vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);

    VkCommandPoolCreateInfo cp_ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                  VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queue_family};
    VkCommandPool cp = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &cp_ci, nullptr, &cp);
    VkCommandBufferAllocateInfo cba_i{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp,
                                      VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &cba_i, &cmd);

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence acq_fence = VK_NULL_HANDLE;
    vkCreateFence(device, &fci, nullptr, &acq_fence);

    uint32_t img_idx = 0;
    vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, VK_NULL_HANDLE, acq_fence, &img_idx);
    vkWaitForFences(device, 1, &acq_fence, VK_TRUE, UINT64_MAX);
    vkResetFences(device, 1, &acq_fence);

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cmd, &bi);

    Barrier(cmd, {
                     ImageBarrier(scene_color.image, hdr_fmt, VK_IMAGE_LAYOUT_UNDEFINED,
                                  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                     ImageBarrier(scene_depth.image, d32_fmt, VK_IMAGE_LAYOUT_UNDEFINED,
                                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                     ImageBarrier(postfx_color.image, hdr_fmt, VK_IMAGE_LAYOUT_UNDEFINED,
                                  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                 });

    const VkViewport full_vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f,
                             1.0f};
    const VkRect2D full_sc{{0, 0}, {kW, kH}};

    // Pass 1: 3D scene pass (compresses scene_color to 320x180).
    {
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = scene_color.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        da.imageView = scene_depth.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = full_sc;
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        ri.pDepthAttachment = &da;
        vkCmdBeginRendering(cmd, &ri);
        vkCmdSetViewport(cmd, 0, 1, &full_vp);
        vkCmdSetScissor(cmd, 0, 1, &full_sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1, &scene_set, 0,
                                nullptr);
        const float pc[8] = {0.2f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        vkCmdPushConstants(cmd, scene_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), pc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    }

    Barrier(cmd, {ImageBarrier(scene_color.image, hdr_fmt,
                               VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});

    // Pass 2: Post-FX pass using:
    //  (a) gpl_linked_pipe (fragment library created pre-swapchain with Flags2CreateInfo)
    //  (b) m5_pre_swapchain_pipe (created pre-swapchain with static viewport + Flags2CreateInfo)
    //  (c) m5_post_swapchain_pipe (created post-swapchain with Flags2CreateInfo)
    {
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = postfx_color.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        da.imageView = scene_depth.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = full_sc;
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        ri.pDepthAttachment = &da;
        vkCmdBeginRendering(cmd, &ri);
        vkCmdSetViewport(cmd, 0, 1, &full_vp);
        vkCmdSetScissor(cmd, 0, 1, &full_sc);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, one_pl, 0, 1, &postfx_set, 0,
                                nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gpl_linked_pipe);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m5_pre_swapchain_pipe);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m5_post_swapchain_pipe);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    }

    Barrier(cmd, {
                     ImageBarrier(postfx_color.image, hdr_fmt,
                                  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                     ImageBarrier(sc_images[img_idx], bgra_fmt, VK_IMAGE_LAYOUT_UNDEFINED,
                                  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                 });

    // Pass 3: ui_2d pass on swapchain (triggers pre-UI upscaler).
    {
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = sc_views[img_idx];
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = full_sc;
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        vkCmdBeginRendering(cmd, &ri);
        vkCmdSetViewport(cmd, 0, 1, &full_vp);
        vkCmdSetScissor(cmd, 0, 1, &full_sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, one_pl, 0, 1, &ui_set, 0,
                                nullptr);
        const float hud[4] = {0.0f, 0.0f, 0.05f, 0.05f};
        vkCmdPushConstants(cmd, one_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(hud), hud);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    }

    Barrier(cmd, {ImageBarrier(sc_images[img_idx], bgra_fmt,
                               VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)});
    vkEndCommandBuffer(cmd);

    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
    vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
    VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, nullptr, 0, nullptr, 1, &swapchain,
                             &img_idx};
    vkQueuePresentKHR(queue, &present);
    vkQueueWaitIdle(queue);

    vkDestroyFence(device, acq_fence, nullptr);
    vkDestroyCommandPool(device, cp, nullptr);
    vkDestroyDescriptorPool(device, dp, nullptr);
    vkDestroyBuffer(device, ubo_buf, nullptr);
    vkFreeMemory(device, ubo_mem, nullptr);
    DestroyImage(device, &scene_color);
    DestroyImage(device, &scene_depth);
    DestroyImage(device, &postfx_color);
    vkDestroyPipeline(device, scene_pipe, nullptr);
    vkDestroyPipeline(device, ui_pipe, nullptr);
    vkDestroyPipeline(device, m5_pre_swapchain_pipe, nullptr);
    vkDestroyPipeline(device, m5_post_swapchain_pipe, nullptr);
    vkDestroyPipeline(device, gpl_linked_pipe, nullptr);
    vkDestroyPipeline(device, gpl_vi_lib, nullptr);
    vkDestroyPipeline(device, gpl_pre_lib, nullptr);
    vkDestroyPipeline(device, gpl_fs_lib, nullptr);
    vkDestroyPipeline(device, gpl_fo_lib, nullptr);
    vkDestroyShaderModule(device, vert_mod, nullptr);
    vkDestroyShaderModule(device, scene_frag, nullptr);
    vkDestroyShaderModule(device, ui_frag, nullptr);
    vkDestroyPipelineLayout(device, scene_pl, nullptr);
    vkDestroyPipelineLayout(device, one_pl, nullptr);
    vkDestroyDescriptorSetLayout(device, scene_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, one_dsl, nullptr);
    vkDestroySampler(device, sampler, nullptr);
    for (VkImageView v : sc_views) {
        vkDestroyImageView(device, v, nullptr);
    }
    vkDestroySwapchainKHR(device, swapchain, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);

    std::printf("drs_viewport gpl_maint5: pre_swapchain_gpl=ok maint5_flags2=ok\n");
    return 0;
}

int RunPassEndDiagTest(const char* vert_path, const char* scene_frag_path) {
    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "test_drs_viewport";
    app_info.apiVersion = VK_API_VERSION_1_3;

    const char* inst_exts[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME};
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app_info;
    ici.enabledExtensionCount = 2;
    ici.ppEnabledExtensionNames = inst_exts;
    VkInstance instance = VK_NULL_HANDLE;
    VkResult res = vkCreateInstance(&ici, nullptr, &instance);
    if (res != VK_SUCCESS) {
        return Fail("pass_end_diag vkCreateInstance", res);
    }

    auto vkCreateHeadlessSurfaceEXT = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(
        vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT"));
    VkHeadlessSurfaceCreateInfoEXT sci{};
    sci.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    res = vkCreateHeadlessSurfaceEXT(instance, &sci, nullptr, &surface);
    if (res != VK_SUCCESS) {
        return Fail("pass_end_diag vkCreateHeadlessSurfaceEXT", res);
    }

    uint32_t gpu_count = 0;
    vkEnumeratePhysicalDevices(instance, &gpu_count, nullptr);
    std::vector<VkPhysicalDevice> gpus(gpu_count);
    vkEnumeratePhysicalDevices(instance, &gpu_count, gpus.data());
    VkPhysicalDevice physical = gpus[0];

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &qf_count, qfs.data());
    uint32_t queue_family = 0;
    for (uint32_t i = 0; i < qf_count; ++i) {
        VkBool32 sup = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(physical, i, surface, &sup);
        if ((qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0 && sup) {
            queue_family = i;
            break;
        }
    }

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0,
                                queue_family, 1, &q_prio};
    VkPhysicalDeviceDynamicRenderingFeatures dr_feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES, nullptr, VK_TRUE};
    const char* dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &dr_feat, 0, 1, &qci, 0, nullptr,
                           1, dev_exts, nullptr};
    VkDevice device = VK_NULL_HANDLE;
    res = vkCreateDevice(physical, &dci, nullptr, &device);
    if (res != VK_SUCCESS) {
        return Fail("pass_end_diag vkCreateDevice", res);
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, queue_family, 0, &queue);

    constexpr uint32_t kW = 640;
    constexpr uint32_t kH = 360;
    const VkFormat hdr_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkFormat d32_fmt = VK_FORMAT_D32_SFLOAT;
    const VkFormat bgra_fmt = VK_FORMAT_B8G8R8A8_UNORM;

    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps);
    VkSwapchainCreateInfoKHR sc_ci{};
    sc_ci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sc_ci.surface = surface;
    sc_ci.minImageCount = caps.minImageCount;
    sc_ci.imageFormat = bgra_fmt;
    sc_ci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sc_ci.imageExtent = {kW, kH};
    sc_ci.imageArrayLayers = 1;
    sc_ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    sc_ci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sc_ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sc_ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sc_ci.clipped = VK_TRUE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    res = vkCreateSwapchainKHR(device, &sc_ci, nullptr, &swapchain);
    if (res != VK_SUCCESS) {
        return Fail("pass_end_diag vkCreateSwapchainKHR", res);
    }
    uint32_t sc_count = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, nullptr);
    std::vector<VkImage> sc_images(sc_count);
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, sc_images.data());

    Image hdr_img =
        CreateImage2D(device, physical, hdr_fmt, kW, kH,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      false);
    Image depth_img =
        CreateImage2D(device, physical, d32_fmt, kW, kH,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, true);

    VkDescriptorSetLayoutBinding scene_b{
        5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_b};
    VkDescriptorSetLayout scene_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &dsl_ci, nullptr, &scene_dsl);

    VkPushConstantRange pc_range{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1,
                                     &scene_dsl, 1, &pc_range};
    VkPipelineLayout scene_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &pl_ci, nullptr, &scene_pl);

    VkBuffer ubo_buf = VK_NULL_HANDLE;
    VkDeviceMemory ubo_mem = VK_NULL_HANDLE;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 256,
                           VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0,
                           nullptr};
    vkCreateBuffer(device, &bci, nullptr, &ubo_buf);
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(device, ubo_buf, &mr);
    VkMemoryAllocateInfo mai{
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
        MemoryType(physical, mr.memoryTypeBits,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
    vkAllocateMemory(device, &mai, nullptr, &ubo_mem);
    vkBindBufferMemory(device, ubo_buf, ubo_mem, 0);
    void* ubo_ptr = nullptr;
    vkMapMemory(device, ubo_mem, 0, 256, 0, &ubo_ptr);
    std::memset(ubo_ptr, 0, 256);
    vkUnmapMemory(device, ubo_mem);

    VkDescriptorPoolSize pool_sz{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
    VkDescriptorPoolCreateInfo dp_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1,
                                     &pool_sz};
    VkDescriptorPool pool = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &dp_ci, nullptr, &pool);
    VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool,
                                      1, &scene_dsl};
    VkDescriptorSet scene_ds = VK_NULL_HANDLE;
    vkAllocateDescriptorSets(device, &ds_ai, &scene_ds);
    VkDescriptorBufferInfo dbi{ubo_buf, 0, 256};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_ds, 5, 0, 1,
                             VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dbi, nullptr};
    vkUpdateDescriptorSets(device, 1, &wds, 0, nullptr);

    VkShaderModule vert_mod = CreateModule(device, ReadSpirv(vert_path));
    VkShaderModule frag_mod = CreateModule(device, ReadSpirv(scene_frag_path));

    auto make_pipe = [&](bool depth_on, bool blend_on) -> VkPipeline {
        VkPipelineShaderStageCreateInfo st[2]{};
        st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        st[0].module = vert_mod;
        st[0].pName = "main";
        st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        st[1].module = frag_mod;
        st[1].pName = "main";
        VkPipelineVertexInputStateCreateInfo vi{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkPipelineViewportStateCreateInfo vp{
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1,
            nullptr};
        VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{
            VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyn_states};
        VkPipelineRasterizationStateCreateInfo rs{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = depth_on ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = depth_on ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        VkPipelineColorBlendAttachmentState cba{};
        cba.blendEnable = blend_on ? VK_TRUE : VK_FALSE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        cba.alphaBlendOp = VK_BLEND_OP_ADD;
        cba.colorWriteMask = 0xf;
        VkPipelineColorBlendStateCreateInfo cb{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE,
            VK_LOGIC_OP_COPY, 1, &cba};
        VkPipelineRenderingCreateInfo rend{
            VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, 1, &hdr_fmt, d32_fmt,
            VK_FORMAT_UNDEFINED};
        VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rend};
        pci.stageCount = 2;
        pci.pStages = st;
        pci.pVertexInputState = &vi;
        pci.pInputAssemblyState = &ia;
        pci.pViewportState = &vp;
        pci.pRasterizationState = &rs;
        pci.pMultisampleState = &ms;
        pci.pDepthStencilState = &ds;
        pci.pColorBlendState = &cb;
        pci.pDynamicState = &dyn;
        pci.layout = scene_pl;
        VkPipeline pipe = VK_NULL_HANDLE;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe);
        return pipe;
    };
    VkPipeline pipe_3d = make_pipe(true, false);
    VkPipeline pipe_2d = make_pipe(false, true);

    VkCommandPoolCreateInfo cp_ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                  VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queue_family};
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &cp_ci, nullptr, &cmd_pool);
    VkCommandBufferAllocateInfo cb_ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                      cmd_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &cb_ai, &cmd);

    VkSemaphoreCreateInfo sem_ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore img_sem = VK_NULL_HANDLE;
    VkSemaphore rel_sem = VK_NULL_HANDLE;
    vkCreateSemaphore(device, &sem_ci, nullptr, &img_sem);
    vkCreateSemaphore(device, &sem_ci, nullptr, &rel_sem);

    uint32_t img_idx = 0;
    vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, img_sem, VK_NULL_HANDLE, &img_idx);

    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cmd, &cbbi);
    Barrier(cmd, {ImageBarrier(hdr_img.image, hdr_fmt, VK_IMAGE_LAYOUT_UNDEFINED,
                               VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                  ImageBarrier(depth_img.image, d32_fmt, VK_IMAGE_LAYOUT_UNDEFINED,
                               VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
    VkRenderingAttachmentInfo col_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    col_att.imageView = hdr_img.view;
    col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    col_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingAttachmentInfo dep_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    dep_att.imageView = depth_img.view;
    dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    dep_att.clearValue.depthStencil = {1.0f, 0};
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {kW, kH}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &col_att;
    ri.pDepthAttachment = &dep_att;
    vkCmdBeginRendering(cmd, &ri);
    VkViewport vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {kW, kH}};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1, &scene_ds, 0,
                            nullptr);
    float pc[8]{};
    vkCmdPushConstants(cmd, scene_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), pc);
    // 2x 3D draws (depth on, blend off), 3x 2D draws (depth off, blend on), 1x 3D draw -> 6 draws, 2 pipes, first_ui=2.
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_3d);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_2d);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_3d);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);
    Barrier(cmd, {ImageBarrier(sc_images[img_idx], bgra_fmt, VK_IMAGE_LAYOUT_UNDEFINED,
                               VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)});
    vkEndCommandBuffer(cmd);

    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 1, &img_sem, &wait_stage, 1, &cmd, 1,
                    &rel_sem};
    vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);

    if (const char* dump_path = std::getenv("BINE_TEST_TRACE_DUMP_PATH");
        dump_path != nullptr && dump_path[0] != '\0') {
        std::FILE* f = std::fopen(dump_path, "w");
        if (f != nullptr) {
            std::fputs("1\n", f);
            std::fclose(f);
        }
    }

    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, nullptr, 1, &rel_sem, 1, &swapchain,
                        &img_idx, nullptr};
    vkQueuePresentKHR(queue, &pi);
    vkQueueWaitIdle(queue);

    vkDestroySemaphore(device, img_sem, nullptr);
    vkDestroySemaphore(device, rel_sem, nullptr);
    vkDestroyCommandPool(device, cmd_pool, nullptr);
    vkDestroyPipeline(device, pipe_3d, nullptr);
    vkDestroyPipeline(device, pipe_2d, nullptr);
    vkDestroyShaderModule(device, vert_mod, nullptr);
    vkDestroyShaderModule(device, frag_mod, nullptr);
    vkDestroyDescriptorPool(device, pool, nullptr);
    vkDestroyBuffer(device, ubo_buf, nullptr);
    vkFreeMemory(device, ubo_mem, nullptr);
    vkDestroyPipelineLayout(device, scene_pl, nullptr);
    vkDestroyDescriptorSetLayout(device, scene_dsl, nullptr);
    DestroyImage(device, &hdr_img);
    DestroyImage(device, &depth_img);
    vkDestroySwapchainKHR(device, swapchain, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);
    std::printf("drs_viewport pass_end_diag: ok\n");
    return 0;
}

int RunUiNotDrsTest(const char* scene_vs_path, const char* scene_fs_path, const char* ui_fs_path,
                    bool ui_only_mode) {
    constexpr uint32_t kW = 640;
    constexpr uint32_t kH = 360;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    if (!InitHeadlessDeviceInstance("bine-drs-ui-not-drs", &instance, &physical, &surface,
                                    &queue_family, nullptr, nullptr)) {
        return 1;
    }
    const std::vector<uint32_t> scene_vs = ReadSpirv(scene_vs_path);
    const std::vector<uint32_t> scene_fs = ReadSpirv(scene_fs_path);
    const std::vector<uint32_t> ui_fs = ReadSpirv(ui_fs_path);

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &prio;
    const char* enabled_dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkPhysicalDeviceDynamicRenderingFeatures dyn_feat{};
    dyn_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
    dyn_feat.dynamicRendering = VK_TRUE;
    VkDeviceCreateInfo dev_info{};
    dev_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_info.pNext = &dyn_feat;
    dev_info.queueCreateInfoCount = 1;
    dev_info.pQueueCreateInfos = &queue_info;
    dev_info.enabledExtensionCount = 1;
    dev_info.ppEnabledExtensionNames = enabled_dev_exts;
    VkDevice device = VK_NULL_HANDLE;
    if (vkCreateDevice(physical, &dev_info, nullptr, &device) != VK_SUCCESS) {
        return 1;
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, queue_family, 0, &queue);
    VkCommandPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queue_family};
    VkCommandPool pool = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &pool_ci, nullptr, &pool);
    VkCommandBufferAllocateInfo cmd_ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                       VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &cmd_ai, &cmd);

    const VkFormat rgba16f = VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkFormat sc_fmt = VK_FORMAT_B8G8R8A8_UNORM;
    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps);
    VkSwapchainCreateInfoKHR sc_ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sc_ci.surface = surface;
    sc_ci.minImageCount = std::max<uint32_t>(2u, caps.minImageCount);
    sc_ci.imageFormat = sc_fmt;
    sc_ci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sc_ci.imageExtent = {kW, kH};
    sc_ci.imageArrayLayers = 1;
    sc_ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    sc_ci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sc_ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sc_ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    vkCreateSwapchainKHR(device, &sc_ci, nullptr, &swapchain);
    uint32_t sc_count = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, nullptr);
    std::vector<VkImage> sc_imgs(sc_count);
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, sc_imgs.data());
    std::vector<VkImageView> sc_views(sc_count, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < sc_count; ++i) {
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = sc_imgs[i];
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = sc_fmt;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device, &vci, nullptr, &sc_views[i]);
    }
    Image scene_color =
        CreateImage2D(device, physical, rgba16f, kW, kH,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                          VK_IMAGE_USAGE_STORAGE_BIT,
                      false);
    Image offscreen_ui =
        CreateImage2D(device, physical, rgba16f, kW, kH,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                      false);
    Image depth =
        CreateImage2D(device, physical, VK_FORMAT_D32_SFLOAT, kW, kH,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      true);

    VkBuffer ubo_buf = VK_NULL_HANDLE;
    VkDeviceMemory ubo_mem = VK_NULL_HANDLE;
    {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 256,
                               VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0,
                               nullptr};
        vkCreateBuffer(device, &bci, nullptr, &ubo_buf);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, ubo_buf, &mr);
        VkMemoryAllocateInfo mai{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            MemoryType(physical, mr.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        vkAllocateMemory(device, &mai, nullptr, &ubo_mem);
        vkBindBufferMemory(device, ubo_buf, ubo_mem, 0);
        void* p = nullptr;
        vkMapMemory(device, ubo_mem, 0, 256, 0, &p);
        std::memset(p, 0, 256);
        vkUnmapMemory(device, ubo_mem);
    }

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    VkSampler sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &sci, nullptr, &sampler);

    VkDescriptorSetLayoutBinding scene_b{
        5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo scene_dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_b};
    VkDescriptorSetLayout scene_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &scene_dsl_ci, nullptr, &scene_dsl);

    VkDescriptorSetLayoutBinding ui_b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                      VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo ui_dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &ui_b};
    VkDescriptorSetLayout ui_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &ui_dsl_ci, nullptr, &ui_dsl);

    VkDescriptorPoolSize pool_sizes[2]{{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
                                       {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2}};
    VkDescriptorPoolCreateInfo dpci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 3, 2, pool_sizes};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &dpci, nullptr, &dp);

    auto alloc_ds = [&](VkDescriptorSetLayout dsl) {
        VkDescriptorSetAllocateInfo dsai{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
        VkDescriptorSet ds = VK_NULL_HANDLE;
        vkAllocateDescriptorSets(device, &dsai, &ds);
        return ds;
    };
    VkDescriptorSet scene_ds = alloc_ds(scene_dsl);
    VkDescriptorSet ui_scene_ds = alloc_ds(ui_dsl);
    VkDescriptorSet ui_offscreen_ds = alloc_ds(ui_dsl);

    VkDescriptorBufferInfo dbi{ubo_buf, 0, 256};
    VkWriteDescriptorSet w_ubo{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_ds, 5, 0, 1,
                               VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,     nullptr, &dbi,    nullptr};
    VkDescriptorImageInfo dii_scene{sampler, scene_color.view,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w_ui_scene{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                    nullptr,
                                    ui_scene_ds,
                                    0,
                                    0,
                                    1,
                                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                    &dii_scene,
                                    nullptr,
                                    nullptr};
    VkDescriptorImageInfo dii_off{sampler, offscreen_ui.view,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w_ui_off{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                  nullptr,
                                  ui_offscreen_ds,
                                  0,
                                  0,
                                  1,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  &dii_off,
                                  nullptr,
                                  nullptr};
    VkWriteDescriptorSet writes[3]{w_ubo, w_ui_scene, w_ui_off};
    vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);

    VkPushConstantRange scene_pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo scene_plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                          nullptr,
                                          0,
                                          1,
                                          &scene_dsl,
                                          1,
                                          &scene_pcr};
    VkPipelineLayout scene_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &scene_plci, nullptr, &scene_pl);

    VkPushConstantRange ui_pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
    VkPipelineLayoutCreateInfo ui_plci{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &ui_dsl, 1, &ui_pcr};
    VkPipelineLayout ui_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &ui_plci, nullptr, &ui_pl);

    VkShaderModule scene_vs_mod = CreateModule(device, scene_vs);
    VkShaderModule scene_fs_mod = CreateModule(device, scene_fs);
    VkShaderModule ui_fs_mod = CreateModule(device, ui_fs);

    auto make_pipe = [&](VkShaderModule frag, VkPipelineLayout layout, VkFormat color_fmt,
                         VkFormat depth_fmt) {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = Stage(VK_SHADER_STAGE_VERTEX_BIT, scene_vs_mod);
        stages[1] = Stage(VK_SHADER_STAGE_FRAGMENT_BIT, frag);
        VkPipelineVertexInputStateCreateInfo vi{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkPipelineViewportStateCreateInfo vp{
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1,
            nullptr};
        VkPipelineRasterizationStateCreateInfo rs{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = depth_fmt != VK_FORMAT_UNDEFINED ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = depth_fmt != VK_FORMAT_UNDEFINED ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        VkPipelineColorBlendAttachmentState cb_att{};
        cb_att.colorWriteMask = 0xf;
        VkPipelineColorBlendStateCreateInfo cb{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE,
            VK_LOGIC_OP_COPY, 1, &cb_att};
        const VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                             nullptr, 0, 2, dyn_states};
        VkPipelineRenderingCreateInfo rend{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                                           nullptr, 0, 1, &color_fmt, depth_fmt,
                                           VK_FORMAT_UNDEFINED};
        VkGraphicsPipelineCreateInfo gp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                                        &rend, 0, 2, stages, &vi, &ia, nullptr, &vp, &rs, &ms, &ds,
                                        &cb, &dyn, layout, VK_NULL_HANDLE, 0};
        VkPipeline pipe = VK_NULL_HANDLE;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp, nullptr, &pipe);
        return pipe;
    };

    VkPipeline scene_pipe = make_pipe(scene_fs_mod, scene_pl, rgba16f, VK_FORMAT_D32_SFLOAT);
    VkPipeline ui_hdr_pipe = make_pipe(ui_fs_mod, ui_pl, rgba16f, VK_FORMAT_UNDEFINED);
    VkPipeline ui_sc_pipe = make_pipe(ui_fs_mod, ui_pl, sc_fmt, VK_FORMAT_UNDEFINED);

    auto read_rgba_at = [&](VkImage img, VkFormat fmt, VkImageLayout layout, uint32_t px,
                            uint32_t py) -> std::array<float, 4> {
        const VkDeviceSize size = static_cast<VkDeviceSize>(kW) * kH * (fmt == rgba16f ? 8 : 4);
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size,
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0,
                               nullptr};
        vkCreateBuffer(device, &bci, nullptr, &buf);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, buf, &mr);
        VkMemoryAllocateInfo mai{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            MemoryType(physical, mr.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        vkAllocateMemory(device, &mai, nullptr, &mem);
        vkBindBufferMemory(device, buf, mem, 0);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd, &bi);
        Barrier(cmd, {ImageBarrier(img, fmt, layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)});
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {kW, kH, 1};
        vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &region);
        Barrier(cmd, {ImageBarrier(img, fmt, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, layout)});
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        void* mapped = nullptr;
        vkMapMemory(device, mem, 0, size, 0, &mapped);
        const size_t idx = (static_cast<size_t>(py) * kW + px) * 4;
        std::array<float, 4> out{0.0f, 0.0f, 0.0f, 0.0f};
        if (fmt == rgba16f) {
            const auto* half = static_cast<const uint16_t*>(mapped);
            for (int c = 0; c < 4; ++c) {
                out[c] = HalfToFloat(half[idx + c]);
            }
        } else {
            const auto* u8 = static_cast<const uint8_t*>(mapped);
            for (int c = 0; c < 4; ++c) {
                out[c] = static_cast<float>(u8[idx + c]) / 255.0f;
            }
            if (fmt == VK_FORMAT_B8G8R8A8_UNORM) {
                std::swap(out[0], out[2]);
            }
        }
        vkUnmapMemory(device, mem);
        vkDestroyBuffer(device, buf, nullptr);
        vkFreeMemory(device, mem, nullptr);
        return out;
    };

    bool ok = true;
    if (ui_only_mode) {
        // Test (a): 2 frames with only UI passes (no depth). Must stay 1:1 native, no shrink,
        // no upscale, and output identical to layer-off.
        for (int frame = 0; frame < 2; ++frame) {
            uint32_t img_idx = 0;
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            VkFence acq = VK_NULL_HANDLE;
            vkCreateFence(device, &fci, nullptr, &acq);
            vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, VK_NULL_HANDLE, acq, &img_idx);
            vkWaitForFences(device, 1, &acq, VK_TRUE, UINT64_MAX);
            vkDestroyFence(device, acq, nullptr);

            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cmd, &bi);

            // Seed scene_color with blue via clear so ui_hdr_pipe sampling it sees blue.
            Barrier(cmd, {ImageBarrier(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                          ImageBarrier(offscreen_ui.image, rgba16f, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                          ImageBarrier(sc_imgs[img_idx], sc_fmt, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
            VkClearColorValue blue{{0.0f, 0.2f, 0.8f, 1.0f}};
            VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(cmd, scene_color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &blue, 1, &rng);
            Barrier(cmd, {ImageBarrier(scene_color.image, rgba16f,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});

            // Pass 1: HDR offscreen UI pass (no depth)
            VkRenderingAttachmentInfo off_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            off_att.imageView = offscreen_ui.view;
            off_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            off_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            off_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo off_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            off_ri.renderArea = {{0, 0}, {kW, kH}};
            off_ri.layerCount = 1;
            off_ri.colorAttachmentCount = 1;
            off_ri.pColorAttachments = &off_att;
            vkCmdBeginRendering(cmd, &off_ri);
            VkViewport vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {kW, kH}};
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_hdr_pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pl, 0, 1, &ui_scene_ds,
                                    0, nullptr);
            const float hud[4] = {0.75f, 0.75f, 0.2f, 0.2f};
            vkCmdPushConstants(cmd, ui_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(hud), hud);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);

            Barrier(cmd, {ImageBarrier(offscreen_ui.image, rgba16f,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});

            // Pass 2: swapchain UI pass (no depth)
            VkRenderingAttachmentInfo sc_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            sc_att.imageView = sc_views[img_idx];
            sc_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            sc_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            sc_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo sc_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            sc_ri.renderArea = {{0, 0}, {kW, kH}};
            sc_ri.layerCount = 1;
            sc_ri.colorAttachmentCount = 1;
            sc_ri.pColorAttachments = &sc_att;
            vkCmdBeginRendering(cmd, &sc_ri);
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_sc_pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pl, 0, 1,
                                    &ui_offscreen_ds, 0, nullptr);
            vkCmdPushConstants(cmd, ui_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(hud), hud);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
            Barrier(cmd, {ImageBarrier(sc_imgs[img_idx], sc_fmt,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                       VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)});
            vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
            vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue);

            const auto sc_hud =
                read_rgba_at(sc_imgs[img_idx], sc_fmt, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, 500, 300);
            const auto sc_line =
                read_rgba_at(sc_imgs[img_idx], sc_fmt, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, 48, 250);
            const auto sc_adj =
                read_rgba_at(sc_imgs[img_idx], sc_fmt, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, 49, 250);
            const auto sc_bg =
                read_rgba_at(sc_imgs[img_idx], sc_fmt, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, 200, 200);
            const bool frame_ok = sc_hud[0] > 0.9f && sc_hud[1] < 0.1f && sc_line[0] > 0.9f &&
                                  sc_adj[0] < 0.1f && sc_bg[2] > 0.7f;
            ok = ok && frame_ok;
            std::printf("ui_only frame=%d hud=(%.2f,%.2f,%.2f) line=(%.2f,%.2f) bg_b=%.2f\n",
                        frame, sc_hud[0], sc_hud[1], sc_hud[2], sc_line[0], sc_adj[0], sc_bg[2]);

            VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                                nullptr,
                                0,
                                nullptr,
                                1,
                                &swapchain,
                                &img_idx,
                                nullptr};
            vkQueuePresentKHR(queue, &pi);
        }
        std::printf("drs_viewport ui_only: %s\n", ok ? "ok" : "bad");
    } else {
        // Test (b): 3D frame + offscreen UI-element pass with partial clear.
        // Run 2 frames so both Frame 0 (draw-time exit) and Frame 1 (learned offscreen UI) work.
        for (int frame = 0; frame < 2; ++frame) {
            uint32_t img_idx = 0;
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            VkFence acq = VK_NULL_HANDLE;
            vkCreateFence(device, &fci, nullptr, &acq);
            vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, VK_NULL_HANDLE, acq, &img_idx);
            vkWaitForFences(device, 1, &acq, VK_TRUE, UINT64_MAX);
            vkDestroyFence(device, acq, nullptr);

            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cmd, &bi);

            // Seed offscreen_ui with magenta garbage before Pass 2.
            Barrier(cmd, {ImageBarrier(scene_color.image, rgba16f, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                          ImageBarrier(depth.image, depth.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                          ImageBarrier(offscreen_ui.image, rgba16f, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                          ImageBarrier(sc_imgs[img_idx], sc_fmt, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
            VkClearColorValue magenta{{0.9f, 0.1f, 0.9f, 1.0f}};
            VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(cmd, offscreen_ui.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &magenta, 1, &rng);
            Barrier(cmd, {ImageBarrier(offscreen_ui.image, rgba16f,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});

            // Pass 1: 3D scene pass with depth
            VkRenderingAttachmentInfo col_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            col_att.imageView = scene_color.view;
            col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            col_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingAttachmentInfo dep_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            dep_att.imageView = depth.view;
            dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            dep_att.clearValue.depthStencil = {1.0f, 0};
            VkRenderingInfo s_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            s_ri.renderArea = {{0, 0}, {kW, kH}};
            s_ri.layerCount = 1;
            s_ri.colorAttachmentCount = 1;
            s_ri.pColorAttachments = &col_att;
            s_ri.pDepthAttachment = &dep_att;
            vkCmdBeginRendering(cmd, &s_ri);
            VkViewport vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {kW, kH}};
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1, &scene_ds,
                                    0, nullptr);
            const float pc[8] = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            vkCmdPushConstants(cmd, scene_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), pc);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);

            Barrier(cmd, {ImageBarrier(scene_color.image, rgba16f,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});

            // Pass 2: offscreen UI-element pass (no depth, LOAD_OP_LOAD + partial clear rect,
            // pipeline bound after BeginRendering). Clear rect {320, 180, 320, 180} must NOT be
            // mapped, and UI draw at (500, 300) must NOT be shrunk.
            VkRenderingAttachmentInfo off_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            off_att.imageView = offscreen_ui.view;
            off_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            off_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            off_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo off_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            off_ri.renderArea = {{0, 0}, {kW, kH}};
            off_ri.layerCount = 1;
            off_ri.colorAttachmentCount = 1;
            off_ri.pColorAttachments = &off_att;
            vkCmdBeginRendering(cmd, &off_ri);
            VkClearAttachment clear_att{};
            clear_att.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            clear_att.colorAttachment = 0;
            clear_att.clearValue.color = {{0.0f, 0.8f, 0.0f, 1.0f}};
            VkClearRect clear_rect{{{320, 180}, {320, 180}}, 0, 1};
            vkCmdClearAttachments(cmd, 1, &clear_att, 1, &clear_rect);
            VkRect2D hud_sc{{480, 270}, {160, 90}};
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &hud_sc);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_hdr_pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pl, 0, 1, &ui_scene_ds,
                                    0, nullptr);
            const float hud[4] = {0.75f, 0.75f, 0.2f, 0.2f};
            vkCmdPushConstants(cmd, ui_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(hud), hud);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);

            // Pass 3: swapchain UI pass sampling upscaled scene_color
            VkRenderingAttachmentInfo sc_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            sc_att.imageView = sc_views[img_idx];
            sc_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            sc_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            sc_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo sc_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            sc_ri.renderArea = {{0, 0}, {kW, kH}};
            sc_ri.layerCount = 1;
            sc_ri.colorAttachmentCount = 1;
            sc_ri.pColorAttachments = &sc_att;
            vkCmdBeginRendering(cmd, &sc_ri);
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_sc_pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pl, 0, 1, &ui_scene_ds,
                                    0, nullptr);
            vkCmdPushConstants(cmd, ui_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(hud), hud);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
            Barrier(cmd, {ImageBarrier(sc_imgs[img_idx], sc_fmt,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                       VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)});
            vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
            vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue);

            // Check Frame 1 (after Frame 0 learned offscreen_ui): clear at (400,220) is not
            // mapped (green, not magenta) and UI draw at (500,300) is red (not shrunk).
            const auto off_clear = read_rgba_at(
                offscreen_ui.image, rgba16f, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 400, 220);
            const auto off_hud = read_rgba_at(
                offscreen_ui.image, rgba16f, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 500, 300);
            const auto sc_hud =
                read_rgba_at(sc_imgs[img_idx], sc_fmt, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, 500, 300);
            if (frame == 1) {
                const bool clear_ok = off_clear[1] > 0.7f && off_clear[0] < 0.1f;
                const bool hud_ok = off_hud[0] > 0.9f && off_hud[1] < 0.1f;
                const bool sc_ok = sc_hud[0] > 0.9f;
                ok = ok && clear_ok && hud_ok && sc_ok;
            }
            VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                                nullptr,
                                0,
                                nullptr,
                                1,
                                &swapchain,
                                &img_idx,
                                nullptr};
            vkQueuePresentKHR(queue, &pi);
        }
        std::printf("drs_viewport offscreen_ui_clear: %s\n", ok ? "ok" : "bad");
    }

    vkQueueWaitIdle(queue);
    for (VkImageView v : sc_views) {
        vkDestroyImageView(device, v, nullptr);
    }
    vkDestroySwapchainKHR(device, swapchain, nullptr);
    vkDestroyPipeline(device, scene_pipe, nullptr);
    vkDestroyPipeline(device, ui_hdr_pipe, nullptr);
    vkDestroyPipeline(device, ui_sc_pipe, nullptr);
    vkDestroyShaderModule(device, scene_vs_mod, nullptr);
    vkDestroyShaderModule(device, scene_fs_mod, nullptr);
    vkDestroyShaderModule(device, ui_fs_mod, nullptr);
    vkDestroyPipelineLayout(device, scene_pl, nullptr);
    vkDestroyPipelineLayout(device, ui_pl, nullptr);
    vkDestroyDescriptorPool(device, dp, nullptr);
    vkDestroyDescriptorSetLayout(device, scene_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, ui_dsl, nullptr);
    vkDestroySampler(device, sampler, nullptr);
    vkDestroyBuffer(device, ubo_buf, nullptr);
    vkFreeMemory(device, ubo_mem, nullptr);
    DestroyImage(device, &scene_color);
    DestroyImage(device, &offscreen_ui);
    DestroyImage(device, &depth);
    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);
    return ok ? 0 : 1;
}

int RunMetaphorCityTransitionTest(const char* scene_vs_path, const char* scene_fs_path,
                                  const char* mrt_fs_path, const char* ui_fs_path) {
    constexpr uint32_t kW = 640;
    constexpr uint32_t kH = 360;
    constexpr uint32_t kShadow = 512;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    if (!InitHeadlessDeviceInstance("bine-drs-metaphor-city", &instance, &physical, &surface,
                                    &queue_family, nullptr, nullptr)) {
        return 1;
    }
    const std::vector<uint32_t> scene_vs = ReadSpirv(scene_vs_path);
    const std::vector<uint32_t> scene_fs = ReadSpirv(scene_fs_path);
    const std::vector<uint32_t> mrt_fs = ReadSpirv(mrt_fs_path);
    const std::vector<uint32_t> ui_fs = ReadSpirv(ui_fs_path);

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0,
                                      queue_family, 1, &prio};
    const char* enabled_dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkPhysicalDeviceDynamicRenderingFeatures dyn_feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES};
    dyn_feat.dynamicRendering = VK_TRUE;
    VkDeviceCreateInfo dev_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                              &dyn_feat,
                              0,
                              1,
                              &queue_info,
                              0,
                              nullptr,
                              1,
                              enabled_dev_exts,
                              nullptr};
    VkDevice device = VK_NULL_HANDLE;
    if (vkCreateDevice(physical, &dev_info, nullptr, &device) != VK_SUCCESS) {
        return 1;
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, queue_family, 0, &queue);
    VkCommandPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queue_family};
    VkCommandPool pool = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &pool_ci, nullptr, &pool);
    VkCommandBufferAllocateInfo cmd_ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                       VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &cmd_ai, &cmd);

    const VkFormat rgba16f = VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkFormat rgba8 = VK_FORMAT_R8G8B8A8_UNORM;
    const VkFormat sc_fmt = VK_FORMAT_B8G8R8A8_UNORM;
    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps);
    VkSwapchainCreateInfoKHR sc_ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sc_ci.surface = surface;
    sc_ci.minImageCount = std::max<uint32_t>(2u, caps.minImageCount);
    sc_ci.imageFormat = sc_fmt;
    sc_ci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sc_ci.imageExtent = {kW, kH};
    sc_ci.imageArrayLayers = 1;
    sc_ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    sc_ci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sc_ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sc_ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    vkCreateSwapchainKHR(device, &sc_ci, nullptr, &swapchain);
    uint32_t sc_count = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, nullptr);
    std::vector<VkImage> sc_imgs(sc_count);
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, sc_imgs.data());
    std::vector<VkImageView> sc_views(sc_count, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < sc_count; ++i) {
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = sc_imgs[i];
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = sc_fmt;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device, &vci, nullptr, &sc_views[i]);
    }

    const VkImageUsageFlags col_usage =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
        VK_IMAGE_USAGE_STORAGE_BIT;
    Image hdr_a = CreateImage2D(device, physical, rgba16f, kW, kH, col_usage, false);
    Image gbuf0 = CreateImage2D(device, physical, rgba8, kW, kH, col_usage, false);
    Image gbuf1 = CreateImage2D(device, physical, rgba8, kW, kH, col_usage, false);
    Image hdr_mrt1 = CreateImage2D(device, physical, rgba16f, kW, kH, col_usage, false);
    Image depth =
        CreateImage2D(device, physical, VK_FORMAT_D32_SFLOAT, kW, kH,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      true);
    Image shadow_depth =
        CreateImage2D(device, physical, VK_FORMAT_D32_SFLOAT, kShadow, kShadow,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, true);

    VkBuffer ubo_buf = VK_NULL_HANDLE;
    VkDeviceMemory ubo_mem = VK_NULL_HANDLE;
    {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 256,
                               VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0,
                               nullptr};
        vkCreateBuffer(device, &bci, nullptr, &ubo_buf);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, ubo_buf, &mr);
        VkMemoryAllocateInfo mai{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            MemoryType(physical, mr.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        vkAllocateMemory(device, &mai, nullptr, &ubo_mem);
        vkBindBufferMemory(device, ubo_buf, ubo_mem, 0);
        void* p = nullptr;
        vkMapMemory(device, ubo_mem, 0, 256, 0, &p);
        std::memset(p, 0, 256);
        vkUnmapMemory(device, ubo_mem);
    }

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    VkSampler sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &sci, nullptr, &sampler);

    VkDescriptorSetLayoutBinding scene_b{
        5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo scene_dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_b};
    VkDescriptorSetLayout scene_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &scene_dsl_ci, nullptr, &scene_dsl);

    VkDescriptorSetLayoutBinding ui_b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                      VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo ui_dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &ui_b};
    VkDescriptorSetLayout ui_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &ui_dsl_ci, nullptr, &ui_dsl);

    VkDescriptorPoolSize pool_sizes[2]{{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
                                       {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}};
    VkDescriptorPoolCreateInfo dpci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 2, pool_sizes};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &dpci, nullptr, &dp);
    auto alloc_ds = [&](VkDescriptorSetLayout dsl) {
        VkDescriptorSetAllocateInfo dsai{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
        VkDescriptorSet ds = VK_NULL_HANDLE;
        vkAllocateDescriptorSets(device, &dsai, &ds);
        return ds;
    };
    VkDescriptorSet scene_ds = alloc_ds(scene_dsl);
    VkDescriptorSet ui_ds = alloc_ds(ui_dsl);
    VkDescriptorBufferInfo dbi{ubo_buf, 0, 256};
    VkWriteDescriptorSet w_ubo{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_ds, 5, 0, 1,
                               VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,     nullptr, &dbi,    nullptr};
    VkDescriptorImageInfo dii{sampler, hdr_a.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w_ui{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                              nullptr,
                              ui_ds,
                              0,
                              0,
                              1,
                              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                              &dii,
                              nullptr,
                              nullptr};
    VkWriteDescriptorSet writes[2]{w_ubo, w_ui};
    vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);

    VkPushConstantRange scene_pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo scene_plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                          nullptr,
                                          0,
                                          1,
                                          &scene_dsl,
                                          1,
                                          &scene_pcr};
    VkPipelineLayout scene_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &scene_plci, nullptr, &scene_pl);
    VkPushConstantRange ui_pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
    VkPipelineLayoutCreateInfo ui_plci{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &ui_dsl, 1, &ui_pcr};
    VkPipelineLayout ui_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &ui_plci, nullptr, &ui_pl);

    auto make_sm = [&](const std::vector<uint32_t>& spv) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                      spv.size() * 4, spv.data()};
        VkShaderModule sm = VK_NULL_HANDLE;
        vkCreateShaderModule(device, &smci, nullptr, &sm);
        return sm;
    };
    VkShaderModule scene_vs_mod = make_sm(scene_vs);
    VkShaderModule scene_fs_mod = make_sm(scene_fs);
    VkShaderModule mrt_fs_mod = make_sm(mrt_fs);
    VkShaderModule ui_fs_mod = make_sm(ui_fs);

    auto make_pipe = [&](VkShaderModule vs, VkShaderModule fs, VkPipelineLayout pl,
                         std::initializer_list<VkFormat> fmts, VkFormat d_fmt, bool depth_write) {
        VkPipelineShaderStageCreateInfo stages[2]{
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
             VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
             VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr},
        };
        VkPipelineVertexInputStateCreateInfo vi{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkPipelineViewportStateCreateInfo vp{
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1,
            nullptr};
        VkPipelineRasterizationStateCreateInfo rs{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            nullptr,
            0,
            VK_FALSE,
            VK_FALSE,
            VK_POLYGON_MODE_FILL,
            VK_CULL_MODE_NONE,
            VK_FRONT_FACE_COUNTER_CLOCKWISE,
            VK_FALSE,
            0.0f,
            0.0f,
            0.0f,
            1.0f};
        VkPipelineMultisampleStateCreateInfo ms{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            nullptr,
            0,
            VK_SAMPLE_COUNT_1_BIT,
            VK_FALSE,
            0.0f,
            nullptr,
            VK_FALSE,
            VK_FALSE};
        VkPipelineDepthStencilStateCreateInfo ds{
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            nullptr,
            0,
            depth_write ? VK_TRUE : VK_FALSE,
            depth_write ? VK_TRUE : VK_FALSE,
            VK_COMPARE_OP_ALWAYS,
            VK_FALSE,
            VK_FALSE,
            {},
            {},
            0.0f,
            1.0f};
        std::vector<VkPipelineColorBlendAttachmentState> cbas(
            fmts.size(),
            VkPipelineColorBlendAttachmentState{
                VK_FALSE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
                VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0xF});
        VkPipelineColorBlendStateCreateInfo cb{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            nullptr,
            0,
            VK_FALSE,
            VK_LOGIC_OP_COPY,
            static_cast<uint32_t>(cbas.size()),
            cbas.data(),
            {0, 0, 0, 0}};
        const VkDynamicState dyn_states[2]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                             nullptr, 0, 2, dyn_states};
        std::vector<VkFormat> color_fmts(fmts);
        VkPipelineRenderingCreateInfo rci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                                          nullptr,
                                          0,
                                          static_cast<uint32_t>(color_fmts.size()),
                                          color_fmts.data(),
                                          d_fmt,
                                          VK_FORMAT_UNDEFINED};
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                                          &rci,
                                          0,
                                          fs != VK_NULL_HANDLE ? 2u : 1u,
                                          stages,
                                          &vi,
                                          &ia,
                                          nullptr,
                                          &vp,
                                          &rs,
                                          &ms,
                                          &ds,
                                          &cb,
                                          &dyn,
                                          pl,
                                          VK_NULL_HANDLE,
                                          0,
                                          VK_NULL_HANDLE,
                                          -1};
        VkPipeline pipe = VK_NULL_HANDLE;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe);
        return pipe;
    };

    VkPipeline shadow_pipe =
        make_pipe(scene_vs_mod, VK_NULL_HANDLE, scene_pl, {}, VK_FORMAT_D32_SFLOAT, true);
    VkPipeline hdr_nodepth_pipe =
        make_pipe(scene_vs_mod, scene_fs_mod, scene_pl, {rgba16f}, VK_FORMAT_UNDEFINED, false);
    VkPipeline hdr_depth_nowrite_pipe =
        make_pipe(scene_vs_mod, scene_fs_mod, scene_pl, {rgba16f}, VK_FORMAT_D32_SFLOAT, false);
    VkPipeline hdr_depth_write_pipe =
        make_pipe(scene_vs_mod, scene_fs_mod, scene_pl, {rgba16f}, VK_FORMAT_D32_SFLOAT, true);
    VkPipeline mrt_rgba8_pipe =
        make_pipe(scene_vs_mod, mrt_fs_mod, scene_pl, {rgba8, rgba8}, VK_FORMAT_D32_SFLOAT, true);
    VkPipeline mrt_hdr_pipe =
        make_pipe(scene_vs_mod, mrt_fs_mod, scene_pl, {rgba16f, rgba16f}, VK_FORMAT_D32_SFLOAT,
                  true);
    VkPipeline ui_sc_pipe =
        make_pipe(scene_vs_mod, ui_fs_mod, ui_pl, {sc_fmt}, VK_FORMAT_UNDEFINED, false);

    VkFenceCreateInfo fence_ci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence acq_fence = VK_NULL_HANDLE;
    vkCreateFence(device, &fence_ci, nullptr, &acq_fence);

    auto barrier_img = [&](VkImage img, VkImageAspectFlags aspect, VkImageLayout old_l,
                           VkImageLayout new_l) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                               nullptr,
                               VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                               VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                               old_l,
                               new_l,
                               VK_QUEUE_FAMILY_IGNORED,
                               VK_QUEUE_FAMILY_IGNORED,
                               img,
                               {aspect, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    };

    auto draw_pass = [&](uint32_t w, uint32_t h,
                         std::initializer_list<VkImageView> color_views,
                         VkImageView depth_view, VkPipeline pipe, VkPipelineLayout pl,
                         VkDescriptorSet ds, VkAttachmentLoadOp col_load = VK_ATTACHMENT_LOAD_OP_CLEAR) {
        std::vector<VkRenderingAttachmentInfo> cols;
        for (VkImageView v : color_views) {
            VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            ca.imageView = v;
            ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            ca.loadOp = col_load;
            ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            cols.push_back(ca);
        }
        VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        da.imageView = depth_view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = col_load;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {w, h}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = static_cast<uint32_t>(cols.size());
        ri.pColorAttachments = cols.empty() ? nullptr : cols.data();
        ri.pDepthAttachment = depth_view != VK_NULL_HANDLE ? &da : nullptr;
        vkCmdBeginRendering(cmd, &ri);
        VkViewport vp{0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {w, h}};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, nullptr);
        const float pc[8]{0.2f, 0.4f, 0.6f, 1.0f, static_cast<float>(w), static_cast<float>(h),
                          0.0f, 0.0f};
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           pl == scene_pl ? 32 : 16, pc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    };

    // Frames 0..5: load-menu shape (shadow + HDR d=0 + HDR d=1 with 0 depth writes + UI).
    // Frames 6..15: Metaphor city shape (shadow + HDR d=0 hdr_a + MRT d=1 gbuf + MRT d=1 reusing
    //               hdr_a & depth + HDR d=0 hdr_a + HDR d=1 hdr_a & depth + UI).
    constexpr uint32_t kMenuFrames = 6;
    constexpr uint32_t kCityFrames = 10;
    for (uint32_t f = 0; f < kMenuFrames + kCityFrames; ++f) {
        uint32_t img_idx = 0;
        vkResetFences(device, 1, &acq_fence);
        vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, VK_NULL_HANDLE, acq_fence, &img_idx);
        vkWaitForFences(device, 1, &acq_fence, VK_TRUE, UINT64_MAX);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd, &bi);

        barrier_img(shadow_depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        barrier_img(hdr_a.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        barrier_img(gbuf0.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        barrier_img(gbuf1.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        barrier_img(hdr_mrt1.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        barrier_img(depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        barrier_img(sc_imgs[img_idx], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

        draw_pass(kShadow, kShadow, {}, shadow_depth.view, shadow_pipe, scene_pl, scene_ds);
        if (f < kMenuFrames) {
            draw_pass(kW, kH, {hdr_a.view}, VK_NULL_HANDLE, hdr_nodepth_pipe, scene_pl, scene_ds);
            draw_pass(kW, kH, {hdr_a.view}, depth.view, hdr_depth_nowrite_pipe, scene_pl,
                      scene_ds);
        } else {
            // [4] single HDR d=0 before any d=1 pass.
            draw_pass(kW, kH, {hdr_a.view}, VK_NULL_HANDLE, hdr_nodepth_pipe, scene_pl, scene_ds);
            // [5] MRT d=1 writing depth.
            draw_pass(kW, kH, {gbuf0.view, gbuf1.view}, depth.view, mrt_rgba8_pipe, scene_pl,
                      scene_ds);
            // [7] MRT d=1 reusing hdr_a and depth.
            draw_pass(kW, kH, {hdr_a.view, hdr_mrt1.view}, depth.view, mrt_hdr_pipe, scene_pl,
                      scene_ds, VK_ATTACHMENT_LOAD_OP_LOAD);
            // [16] HDR d=0 post pass on hdr_a.
            draw_pass(kW, kH, {hdr_a.view}, VK_NULL_HANDLE, hdr_nodepth_pipe, scene_pl, scene_ds,
                      VK_ATTACHMENT_LOAD_OP_LOAD);
            // [29] HDR d=1 transparent/post pass on hdr_a + depth.
            draw_pass(kW, kH, {hdr_a.view}, depth.view, hdr_depth_write_pipe, scene_pl, scene_ds,
                      VK_ATTACHMENT_LOAD_OP_LOAD);
        }

        barrier_img(hdr_a.image, VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        draw_pass(kW, kH, {sc_views[img_idx]}, VK_NULL_HANDLE, ui_sc_pipe, ui_pl, ui_ds);
        barrier_img(sc_imgs[img_idx], VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
        vkEndCommandBuffer(cmd);

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                            nullptr,
                            0,
                            nullptr,
                            1,
                            &swapchain,
                            &img_idx,
                            nullptr};
        vkQueuePresentKHR(queue, &pi);
    }

    vkQueueWaitIdle(queue);
    std::printf("drs_viewport metaphor_city_transition: ok\n");
    vkDestroyFence(device, acq_fence, nullptr);
    for (VkImageView v : sc_views) {
        vkDestroyImageView(device, v, nullptr);
    }
    vkDestroySwapchainKHR(device, swapchain, nullptr);
    vkDestroyPipeline(device, shadow_pipe, nullptr);
    vkDestroyPipeline(device, hdr_nodepth_pipe, nullptr);
    vkDestroyPipeline(device, hdr_depth_nowrite_pipe, nullptr);
    vkDestroyPipeline(device, hdr_depth_write_pipe, nullptr);
    vkDestroyPipeline(device, mrt_rgba8_pipe, nullptr);
    vkDestroyPipeline(device, mrt_hdr_pipe, nullptr);
    vkDestroyPipeline(device, ui_sc_pipe, nullptr);
    vkDestroyShaderModule(device, scene_vs_mod, nullptr);
    vkDestroyShaderModule(device, scene_fs_mod, nullptr);
    vkDestroyShaderModule(device, mrt_fs_mod, nullptr);
    vkDestroyShaderModule(device, ui_fs_mod, nullptr);
    vkDestroyPipelineLayout(device, scene_pl, nullptr);
    vkDestroyPipelineLayout(device, ui_pl, nullptr);
    vkDestroyDescriptorPool(device, dp, nullptr);
    vkDestroyDescriptorSetLayout(device, scene_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, ui_dsl, nullptr);
    vkDestroySampler(device, sampler, nullptr);
    vkDestroyBuffer(device, ubo_buf, nullptr);
    vkFreeMemory(device, ubo_mem, nullptr);
    DestroyImage(device, &hdr_a);
    DestroyImage(device, &gbuf0);
    DestroyImage(device, &gbuf1);
    DestroyImage(device, &hdr_mrt1);
    DestroyImage(device, &depth);
    DestroyImage(device, &shadow_depth);
    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}

int RunSplitDepthCopybackTest(const char* scene_vs_path, const char* scene_fs_path,
                              const char* ui_fs_path) {
    constexpr uint32_t kW = 1920;
    constexpr uint32_t kH = 1080;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    if (!InitHeadlessDeviceInstance("bine-drs-split-depth-copyback", &instance, &physical, &surface,
                                    &queue_family, nullptr, nullptr)) {
        return 1;
    }
    const std::vector<uint32_t> scene_vs = ReadSpirv(scene_vs_path);
    const std::vector<uint32_t> scene_fs = ReadSpirv(scene_fs_path);
    const std::vector<uint32_t> ui_fs = ReadSpirv(ui_fs_path);

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0,
                                      queue_family, 1, &prio};
    const char* enabled_dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkPhysicalDeviceDynamicRenderingFeatures dyn_feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES};
    dyn_feat.dynamicRendering = VK_TRUE;
    VkDeviceCreateInfo dev_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                              &dyn_feat,
                              0,
                              1,
                              &queue_info,
                              0,
                              nullptr,
                              1,
                              enabled_dev_exts,
                              nullptr};
    VkDevice device = VK_NULL_HANDLE;
    if (vkCreateDevice(physical, &dev_info, nullptr, &device) != VK_SUCCESS) {
        return 1;
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, queue_family, 0, &queue);
    VkCommandPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queue_family};
    VkCommandPool pool = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &pool_ci, nullptr, &pool);
    VkCommandBufferAllocateInfo cmd_ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                       VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &cmd_ai, &cmd);

    const VkFormat rgba16f = VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkFormat sc_fmt = VK_FORMAT_B8G8R8A8_UNORM;
    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps);
    VkSwapchainCreateInfoKHR sc_ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sc_ci.surface = surface;
    sc_ci.minImageCount = std::max<uint32_t>(2u, caps.minImageCount);
    sc_ci.imageFormat = sc_fmt;
    sc_ci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sc_ci.imageExtent = {kW, kH};
    sc_ci.imageArrayLayers = 1;
    sc_ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    sc_ci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sc_ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sc_ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    vkCreateSwapchainKHR(device, &sc_ci, nullptr, &swapchain);
    uint32_t sc_count = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, nullptr);
    std::vector<VkImage> sc_imgs(sc_count);
    vkGetSwapchainImagesKHR(device, swapchain, &sc_count, sc_imgs.data());
    std::vector<VkImageView> sc_views(sc_count, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < sc_count; ++i) {
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = sc_imgs[i];
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = sc_fmt;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device, &vci, nullptr, &sc_views[i]);
    }

    const VkImageUsageFlags col_usage =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
        VK_IMAGE_USAGE_STORAGE_BIT;
    Image hdr_a = CreateImage2D(device, physical, rgba16f, kW, kH, col_usage, false);
    Image ui_tex =
        CreateImage2D(device, physical, rgba16f, 64, 64, VK_IMAGE_USAGE_SAMPLED_BIT, false);
    Image depth = CreateImage2D(
        device, physical, VK_FORMAT_D32_SFLOAT, kW, kH,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        true);

    VkBuffer ubo_buf = VK_NULL_HANDLE;
    VkDeviceMemory ubo_mem = VK_NULL_HANDLE;
    {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 256,
                               VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0,
                               nullptr};
        vkCreateBuffer(device, &bci, nullptr, &ubo_buf);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, ubo_buf, &mr);
        VkMemoryAllocateInfo mai{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            MemoryType(physical, mr.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        vkAllocateMemory(device, &mai, nullptr, &ubo_mem);
        vkBindBufferMemory(device, ubo_buf, ubo_mem, 0);
        void* p = nullptr;
        vkMapMemory(device, ubo_mem, 0, 256, 0, &p);
        std::memset(p, 0, 256);
        vkUnmapMemory(device, ubo_mem);
    }

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    VkSampler sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &sci, nullptr, &sampler);

    VkDescriptorSetLayoutBinding scene_b{
        5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo scene_dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_b};
    VkDescriptorSetLayout scene_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &scene_dsl_ci, nullptr, &scene_dsl);

    VkDescriptorSetLayoutBinding ui_b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                      VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo ui_dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &ui_b};
    VkDescriptorSetLayout ui_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &ui_dsl_ci, nullptr, &ui_dsl);

    VkDescriptorPoolSize pool_sizes[2]{{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
                                       {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2}};
    VkDescriptorPoolCreateInfo dpci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 3, 2, pool_sizes};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &dpci, nullptr, &dp);
    auto alloc_ds = [&](VkDescriptorSetLayout dsl) {
        VkDescriptorSetAllocateInfo dsai{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
        VkDescriptorSet ds = VK_NULL_HANDLE;
        vkAllocateDescriptorSets(device, &dsai, &ds);
        return ds;
    };
    VkDescriptorSet scene_ds = alloc_ds(scene_dsl);
    VkDescriptorSet ui_ds = alloc_ds(ui_dsl);
    VkDescriptorSet ui_tex_ds = alloc_ds(ui_dsl);
    VkDescriptorBufferInfo dbi{ubo_buf, 0, 256};
    VkWriteDescriptorSet w_ubo{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_ds, 5, 0, 1,
                               VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,     nullptr, &dbi,    nullptr};
    VkDescriptorImageInfo dii{sampler, hdr_a.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w_ui{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                              nullptr,
                              ui_ds,
                              0,
                              0,
                              1,
                              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                              &dii,
                              nullptr,
                              nullptr};
    VkDescriptorImageInfo dii_tex{sampler, ui_tex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w_ui_tex{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                  nullptr,
                                  ui_tex_ds,
                                  0,
                                  0,
                                  1,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  &dii_tex,
                                  nullptr,
                                  nullptr};
    VkWriteDescriptorSet writes[3]{w_ubo, w_ui, w_ui_tex};
    vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);

    VkPushConstantRange scene_pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo scene_plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                          nullptr, 0, 1, &scene_dsl, 1, &scene_pcr};
    VkPipelineLayout scene_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &scene_plci, nullptr, &scene_pl);
    VkPushConstantRange ui_pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
    VkPipelineLayoutCreateInfo ui_plci{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &ui_dsl, 1, &ui_pcr};
    VkPipelineLayout ui_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &ui_plci, nullptr, &ui_pl);

    auto make_sm = [&](const std::vector<uint32_t>& spv) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                      spv.size() * 4, spv.data()};
        VkShaderModule sm = VK_NULL_HANDLE;
        vkCreateShaderModule(device, &smci, nullptr, &sm);
        return sm;
    };
    VkShaderModule scene_vs_mod = make_sm(scene_vs);
    VkShaderModule scene_fs_mod = make_sm(scene_fs);
    VkShaderModule ui_fs_mod = make_sm(ui_fs);

    auto make_pipe = [&](VkShaderModule vs, VkShaderModule fs, VkPipelineLayout pl,
                         std::initializer_list<VkFormat> fmts, VkFormat d_fmt, bool depth_test,
                         bool depth_write, VkCompareOp compare_op) {
        VkPipelineShaderStageCreateInfo stages[2]{
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
             VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
             VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr},
        };
        VkPipelineVertexInputStateCreateInfo vi{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkPipelineViewportStateCreateInfo vp{
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1,
            nullptr};
        VkPipelineRasterizationStateCreateInfo rs{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            nullptr, 0, VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE,
            VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0.0f, 0.0f, 0.0f, 1.0f};
        VkPipelineMultisampleStateCreateInfo ms{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            nullptr, 0, VK_SAMPLE_COUNT_1_BIT, VK_FALSE, 0.0f, nullptr, VK_FALSE, VK_FALSE};
        VkPipelineDepthStencilStateCreateInfo ds{
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            nullptr, 0, depth_test ? VK_TRUE : VK_FALSE, depth_write ? VK_TRUE : VK_FALSE,
            compare_op, VK_FALSE, VK_FALSE, {}, {}, 0.0f, 1.0f};
        std::vector<VkPipelineColorBlendAttachmentState> cbas(
            fmts.size(),
            VkPipelineColorBlendAttachmentState{
                VK_FALSE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
                VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0xF});
        VkPipelineColorBlendStateCreateInfo cb{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, static_cast<uint32_t>(cbas.size()),
            cbas.data(), {0, 0, 0, 0}};
        const VkDynamicState dyn_states[2]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                             nullptr, 0, 2, dyn_states};
        std::vector<VkFormat> color_fmts(fmts);
        VkPipelineRenderingCreateInfo rci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                                          nullptr, 0, static_cast<uint32_t>(color_fmts.size()),
                                          color_fmts.data(), d_fmt, VK_FORMAT_UNDEFINED};
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                                          &rci, 0, 2u, stages, &vi, &ia, nullptr, &vp, &rs, &ms,
                                          &ds, &cb, &dyn, pl, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, -1};
        VkPipeline pipe = VK_NULL_HANDLE;
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe);
        return pipe;
    };

    VkPipeline scene_depth_write_pipe =
        make_pipe(scene_vs_mod, scene_fs_mod, scene_pl, {rgba16f}, VK_FORMAT_D32_SFLOAT, true, true,
                  VK_COMPARE_OP_ALWAYS);
    VkPipeline scene_depth_nowrite_pipe =
        make_pipe(scene_vs_mod, scene_fs_mod, scene_pl, {rgba16f}, VK_FORMAT_D32_SFLOAT, true,
                  false, VK_COMPARE_OP_LESS_OR_EQUAL);
    VkPipeline ui_depth_tested_pipe =
        make_pipe(scene_vs_mod, ui_fs_mod, ui_pl, {rgba16f}, VK_FORMAT_D32_SFLOAT, true, false,
                  VK_COMPARE_OP_LESS_OR_EQUAL);
    VkPipeline ui_sc_pipe =
        make_pipe(scene_vs_mod, ui_fs_mod, ui_pl, {sc_fmt}, VK_FORMAT_UNDEFINED, false, false,
                  VK_COMPARE_OP_ALWAYS);

    VkFenceCreateInfo fence_ci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence acq_fence = VK_NULL_HANDLE;
    vkCreateFence(device, &fence_ci, nullptr, &acq_fence);

    auto barrier_img = [&](VkImage img, VkImageAspectFlags aspect, VkImageLayout old_l,
                           VkImageLayout new_l) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                               nullptr,
                               VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                               VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                               old_l,
                               new_l,
                               VK_QUEUE_FAMILY_IGNORED,
                               VK_QUEUE_FAMILY_IGNORED,
                               img,
                               {aspect, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    };

    for (uint32_t f = 0; f < 4; ++f) {
        uint32_t img_idx = 0;
        vkResetFences(device, 1, &acq_fence);
        vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, VK_NULL_HANDLE, acq_fence, &img_idx);
        vkWaitForFences(device, 1, &acq_fence, VK_TRUE, UINT64_MAX);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd, &bi);

        barrier_img(hdr_a.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        if (f == 0) {
            barrier_img(ui_tex.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
        barrier_img(depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        barrier_img(sc_imgs[img_idx], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

        // Pass 1: scene pass with >= 2 depth-writing draws to trigger 634x356 depth snapshot on end.
        {
            VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            ca.imageView = hdr_a.view;
            ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            da.imageView = depth.view;
            da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            da.clearValue.depthStencil = {1.0f, 0};
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, {kW, kH}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &ca;
            ri.pDepthAttachment = &da;
            vkCmdBeginRendering(cmd, &ri);
            VkViewport vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {kW, kH}};
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_depth_write_pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1, &scene_ds,
                                    0, nullptr);
            const float pc[8]{0.2f, 0.4f, 0.6f, 1.0f, static_cast<float>(kW), static_cast<float>(kH),
                              0.0f, 0.0f};
            vkCmdPushConstants(cmd, scene_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pc);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
        }

        // Pass 2: depth-bearing pass with LOAD + scene draw followed by depth-tested UI draw (UI split).
        {
            VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            ca.imageView = hdr_a.view;
            ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            da.imageView = depth.view;
            da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, {kW, kH}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &ca;
            ri.pDepthAttachment = &da;
            vkCmdBeginRendering(cmd, &ri);
            VkViewport vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {kW, kH}};
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_depth_nowrite_pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1, &scene_ds,
                                    0, nullptr);
            const float pc[8]{0.2f, 0.4f, 0.6f, 1.0f, static_cast<float>(kW), static_cast<float>(kH),
                              0.0f, 0.0f};
            vkCmdPushConstants(cmd, scene_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, pc);
            vkCmdDraw(cmd, 3, 1, 0, 0);

            // Depth-tested UI draw triggers UI split with saved 634x356 depth snapshot and 1920x1080
            // game depth attachment.
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_depth_tested_pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pl, 0, 1, &ui_tex_ds,
                                    0, nullptr);
            vkCmdPushConstants(cmd, ui_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, pc);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
        }

        // Pass 3: present to swapchain.
        {
            barrier_img(hdr_a.image, VK_IMAGE_ASPECT_COLOR_BIT,
                        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            ca.imageView = sc_views[img_idx];
            ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, {kW, kH}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &ca;
            vkCmdBeginRendering(cmd, &ri);
            VkViewport vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {kW, kH}};
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_sc_pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pl, 0, 1, &ui_ds, 0,
                                    nullptr);
            const float pc[4]{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH)};
            vkCmdPushConstants(cmd, ui_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, pc);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
        }

        barrier_img(sc_imgs[img_idx], VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
        vkEndCommandBuffer(cmd);

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                            nullptr,
                            0,
                            nullptr,
                            1,
                            &swapchain,
                            &img_idx,
                            nullptr};
        vkQueuePresentKHR(queue, &pi);
    }

    vkQueueWaitIdle(queue);
    std::printf("drs_viewport split_depth_copyback: ok\n");
    vkDestroyFence(device, acq_fence, nullptr);
    for (VkImageView v : sc_views) {
        vkDestroyImageView(device, v, nullptr);
    }
    vkDestroySwapchainKHR(device, swapchain, nullptr);
    vkDestroyPipeline(device, scene_depth_write_pipe, nullptr);
    vkDestroyPipeline(device, scene_depth_nowrite_pipe, nullptr);
    vkDestroyPipeline(device, ui_depth_tested_pipe, nullptr);
    vkDestroyPipeline(device, ui_sc_pipe, nullptr);
    vkDestroyShaderModule(device, scene_vs_mod, nullptr);
    vkDestroyShaderModule(device, scene_fs_mod, nullptr);
    vkDestroyShaderModule(device, ui_fs_mod, nullptr);
    vkDestroyPipelineLayout(device, scene_pl, nullptr);
    vkDestroyPipelineLayout(device, ui_pl, nullptr);
    vkDestroyDescriptorPool(device, dp, nullptr);
    vkDestroyDescriptorSetLayout(device, scene_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, ui_dsl, nullptr);
    vkDestroySampler(device, sampler, nullptr);
    vkDestroyBuffer(device, ubo_buf, nullptr);
    vkFreeMemory(device, ubo_mem, nullptr);
    DestroyImage(device, &hdr_a);
    DestroyImage(device, &ui_tex);
    DestroyImage(device, &depth);
    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s e2e|jitter|swapchain|edge|metaphor|target drs_scene.vert "
                     "drs_scene.frag drs_postfx.frag drs_compute.comp drs_ui.frag\n"
                     "       %s synthetic drs_scene.vert drs_scene.frag drs_mrt.frag "
                     "drs_tonemap.frag drs_bloom.frag drs_alpha.frag drs_blend2d.frag "
                     "drs_ui.frag\n",
                     argv[0], argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    if (mode == "ui_only" || mode == "offscreen_ui_clear") {
        if (argc != 5) {
            std::fprintf(stderr, "test_drs_viewport: %s needs 3 shader paths\n", mode.c_str());
            return 2;
        }
        return RunUiNotDrsTest(argv[2], argv[3], argv[4], mode == "ui_only");
    }
    if (mode == "verdict" || mode == "verdict_no_veto") {
        if (argc != 6) {
            std::fprintf(stderr, "test_drs_viewport: %s needs 4 shader paths\n", mode.c_str());
            return 2;
        }
        return RunVerdictTest(argv[2], argv[3], argv[4], argv[5], mode == "verdict");
    }
    if (mode == "metaphor_formats") {
        if (argc != 6) {
            std::fprintf(stderr, "test_drs_viewport: %s needs 4 shader paths\n", mode.c_str());
            return 2;
        }
        return RunMetaphorFormatsTest(argv[2], argv[3], argv[4], argv[5]);
    }
    if (mode == "metaphor_p1_p2") {
        if (argc != 6) {
            std::fprintf(stderr, "test_drs_viewport: %s needs 4 shader paths\n", mode.c_str());
            return 2;
        }
        return RunMetaphorP1P2Test(argv[2], argv[3], argv[4], argv[5]);
    }
    if (mode == "metaphor_mrt_diag") {
        if (argc != 6) {
            std::fprintf(stderr, "test_drs_viewport: %s needs 4 shader paths\n", mode.c_str());
            return 2;
        }
        return RunMetaphorMrtDiagTest(argv[2], argv[3], argv[4], argv[5]);
    }
    if (mode == "metaphor_city_transition") {
        if (argc != 6) {
            std::fprintf(stderr, "test_drs_viewport: %s needs 4 shader paths\n", mode.c_str());
            return 2;
        }
        return RunMetaphorCityTransitionTest(argv[2], argv[3], argv[4], argv[5]);
    }
    if (mode == "split_depth_copyback") {
        if (argc != 5) {
            std::fprintf(stderr, "test_drs_viewport: %s needs 3 shader paths\n", mode.c_str());
            return 2;
        }
        return RunSplitDepthCopybackTest(argv[2], argv[3], argv[4]);
    }
    if (mode == "metaphor_early_next_frame") {
        if (argc != 6) {
            std::fprintf(stderr, "test_drs_viewport: %s needs 4 shader paths\n", mode.c_str());
            return 2;
        }
        return RunMetaphorEarlyNextFrameTest(argv[2], argv[3], argv[4], argv[5]);
    }
    if (mode == "gpl_maint5") {
        if (argc != 6) {
            std::fprintf(stderr, "test_drs_viewport: gpl_maint5 needs 4 shader paths\n");
            return 2;
        }
        return RunGplMaint5Test(argv[2], argv[3], argv[4], argv[5]);
    }
    if (mode == "pass_end_diag") {
        if (argc != 4) {
            std::fprintf(stderr, "test_drs_viewport: pass_end_diag needs 2 shader paths\n");
            return 2;
        }
        return RunPassEndDiagTest(argv[2], argv[3]);
    }
    if (mode == "dxvk_generic") {
        if (argc != 9 && argc != 10) {
            std::fprintf(stderr, "test_drs_viewport: dxvk_generic needs 7 or 8 shader paths\n");
            return 2;
        }
        return RunDxvkGenericFixesTest(argv[2], argv[3], argv[4], argv[5], argv[6], argv[7],
                                       argv[8], argc == 10 ? argv[9] : nullptr);
    }
    if (mode == "synthetic") {
        if (argc != 10) {
            std::fprintf(stderr, "test_drs_viewport: synthetic needs 8 shader paths\n");
            return 2;
        }
        return RunSyntheticScenariosTest(argv[2], argv[3], argv[4], argv[5], argv[6], argv[7],
                                         argv[8], argv[9]);
    }
    if (argc != 7) {
        std::fprintf(stderr, "test_drs_viewport: %s needs 5 shader paths\n", mode.c_str());
        return 2;
    }
    if (mode == "target") {
        return RunSceneTargetUnitTest();
    }
    if (mode == "swapchain") {
        return RunSwapchainSmokeTest(argv[2], argv[6]);
    }
    if (mode == "edge") {
        return RunEdgeCasesTest(argv[2], argv[3], argv[4], argv[6]);
    }
    if (mode == "metaphor") {
        return RunMetaphorFixesTest(argv[2], argv[3], argv[4], argv[6]);
    }
    if (mode != "e2e" && mode != "jitter") {
        std::fprintf(stderr, "test_drs_viewport: unknown mode %s\n", mode.c_str());
        return 2;
    }
    const bool jitter_mode = mode == "jitter";

    const VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr,
                                     "bine-drs-viewport", 1, nullptr, 0, VK_API_VERSION_1_3};
    std::vector<const char*> enabled_layers;
    if (const char* val = std::getenv("BINE_ENABLE_VALIDATION");
        val != nullptr && std::strcmp(val, "1") == 0) {
        enabled_layers.push_back("VK_LAYER_KHRONOS_validation");
    }
    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app_info;
    if (!enabled_layers.empty()) {
        instance_info.enabledLayerCount = static_cast<uint32_t>(enabled_layers.size());
        instance_info.ppEnabledLayerNames = enabled_layers.data();
    }
    VkInstance instance = VK_NULL_HANDLE;
    VkResult result = vkCreateInstance(&instance_info, nullptr, &instance);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateInstance", result);
    }

    uint32_t physical_count = 0;
    vkEnumeratePhysicalDevices(instance, &physical_count, nullptr);
    if (physical_count == 0) {
        return Fail("vkEnumeratePhysicalDevices", VK_ERROR_INITIALIZATION_FAILED);
    }
    std::vector<VkPhysicalDevice> physicals(physical_count);
    vkEnumeratePhysicalDevices(instance, &physical_count, physicals.data());
    VkPhysicalDevice physical = physicals[0];
    for (VkPhysicalDevice candidate : physicals) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(candidate, &properties);
        if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            physical = candidate;
            break;
        }
    }

    uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, families.data());
    uint32_t family = UINT32_MAX;
    for (uint32_t i = 0; i < family_count; ++i) {
        if ((families[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            family = i;
            break;
        }
    }
    if (family == UINT32_MAX) {
        return Fail("no graphics+compute queue", VK_ERROR_INITIALIZATION_FAILED);
    }

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    VkDevice device = VK_NULL_HANDLE;
    result = vkCreateDevice(physical, &device_info, nullptr, &device);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateDevice", result);
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, family, 0, &queue);

    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = family;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &pool_info, nullptr, &command_pool);
    VkCommandBufferAllocateInfo command_alloc{};
    command_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    command_alloc.commandPool = command_pool;
    command_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_alloc.commandBufferCount = 1;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &command_alloc, &command_buffer);

    const VkSamplerCreateInfo sampler_info{
        VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0, VK_FILTER_LINEAR, VK_FILTER_LINEAR,
        VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 0.0f,
        VK_FALSE, 1.0f, VK_FALSE, VK_COMPARE_OP_NEVER, 0.0f, 0.0f,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, VK_FALSE};
    VkSampler sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &sampler_info, nullptr, &sampler);

    const VkSamplerCreateInfo shadow_sampler_info{
        VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0, VK_FILTER_NEAREST, VK_FILTER_NEAREST,
        VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 0.0f,
        VK_FALSE, 1.0f, VK_TRUE, VK_COMPARE_OP_LESS_OR_EQUAL, 0.0f, 0.0f,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, VK_FALSE};
    VkSampler shadow_sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &shadow_sampler_info, nullptr, &shadow_sampler);

    // Every render target is created at full native 640x360 display resolution.
    Image scene_color = CreateImage2D(
        device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kDisplayWidth, kDisplayHeight,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        false);
    Image scene_depth = CreateImage2D(
        device, physical, VK_FORMAT_D32_SFLOAT, kDisplayWidth, kDisplayHeight,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        true);
    Image postfx_color = CreateImage2D(
        device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kDisplayWidth, kDisplayHeight,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        false);
    Image compute_color = CreateImage2D(
        device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kDisplayWidth, kDisplayHeight,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        false);
    Image ground_truth = CreateImage2D(
        device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kDisplayWidth, kDisplayHeight,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        false);
    Image present = CreateImage2D(
        device, physical, VK_FORMAT_B8G8R8A8_UNORM, kDisplayWidth, kDisplayHeight,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        false);
    // 3D LUT (4x4x4) and 2D shadow map (64x64) to verify DrsSpirv leaves Dim!=2D and Depth=1 untouched.
    Image lut_3d = CreateImage3D(
        device, physical, VK_FORMAT_R8G8B8A8_UNORM, 4, 4, 4,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    Image shadow_map = CreateImage2D(
        device, physical, VK_FORMAT_D32_SFLOAT, 64, 64,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, true);

    if (scene_color.image == VK_NULL_HANDLE || scene_depth.image == VK_NULL_HANDLE ||
        postfx_color.image == VK_NULL_HANDLE || compute_color.image == VK_NULL_HANDLE ||
        ground_truth.image == VK_NULL_HANDLE || present.image == VK_NULL_HANDLE ||
        lut_3d.image == VK_NULL_HANDLE || shadow_map.image == VK_NULL_HANDLE) {
        return Fail("image creation", VK_ERROR_INITIALIZATION_FAILED);
    }

    // Upload 3D LUT and 2D shadow map data via a staging buffer.
    VkBuffer init_buffer = VK_NULL_HANDLE;
    VkDeviceMemory init_memory = VK_NULL_HANDLE;
    {
        const VkDeviceSize lut_bytes = 4 * 4 * 4 * 4;
        const VkDeviceSize shadow_bytes = 64 * 64 * sizeof(float);
        VkBufferCreateInfo binfo{};
        binfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        binfo.size = lut_bytes + shadow_bytes;
        binfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        binfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vkCreateBuffer(device, &binfo, nullptr, &init_buffer);
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, init_buffer, &req);
        VkMemoryAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = MemoryType(physical, req.memoryTypeBits,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(device, &alloc, nullptr, &init_memory);
        vkBindBufferMemory(device, init_buffer, init_memory, 0);
        void* mapped = nullptr;
        vkMapMemory(device, init_memory, 0, VK_WHOLE_SIZE, 0, &mapped);
        auto* lut_ptr = static_cast<unsigned char*>(mapped);
        for (uint32_t z = 0; z < 4; ++z) {
            for (uint32_t y = 0; y < 4; ++y) {
                for (uint32_t x = 0; x < 4; ++x) {
                    const bool upper = (x >= 2 && y >= 2 && z >= 2);
                    const size_t idx = ((z * 4 + y) * 4 + x) * 4;
                    lut_ptr[idx + 0] = upper ? 255 : 0;
                    lut_ptr[idx + 1] = upper ? 255 : 0;
                    lut_ptr[idx + 2] = upper ? 255 : 0;
                    lut_ptr[idx + 3] = 255;
                }
            }
        }
        auto* sh_ptr = reinterpret_cast<float*>(lut_ptr + lut_bytes);
        for (uint32_t y = 0; y < 64; ++y) {
            for (uint32_t x = 0; x < 64; ++x) {
                sh_ptr[y * 64 + x] = (x >= 32 && y >= 32) ? 1.0f : 0.0f;
            }
        }
        vkUnmapMemory(device, init_memory);
    }

    // Pre-upscale staging buffer to capture compute_color right after Pass 2b inside the same cmdbuf.
    const VkDeviceSize compute_byte_size =
        static_cast<VkDeviceSize>(kDisplayWidth) * kDisplayHeight * 8;
    VkBuffer pre_upscale_buf = VK_NULL_HANDLE;
    VkDeviceMemory pre_upscale_mem = VK_NULL_HANDLE;
    void* pre_upscale_mapped = nullptr;
    {
        VkBufferCreateInfo binfo{};
        binfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        binfo.size = compute_byte_size;
        binfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        binfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vkCreateBuffer(device, &binfo, nullptr, &pre_upscale_buf);
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, pre_upscale_buf, &req);
        VkMemoryAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = MemoryType(physical, req.memoryTypeBits,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(device, &alloc, nullptr, &pre_upscale_mem);
        vkBindBufferMemory(device, pre_upscale_buf, pre_upscale_mem, 0);
        vkMapMemory(device, pre_upscale_mem, 0, VK_WHOLE_SIZE, 0, &pre_upscale_mapped);
    }

    // Camera UBO at set=0, binding=5.
    const VkDeviceSize camera_size = 256;
    VkBuffer camera_buffer = VK_NULL_HANDLE;
    VkDeviceMemory camera_memory = VK_NULL_HANDLE;
    void* camera_mapped = nullptr;
    {
        VkBufferCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size = camera_size;
        info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vkCreateBuffer(device, &info, nullptr, &camera_buffer);
        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(device, camera_buffer, &requirements);
        VkMemoryAllocateInfo allocate{};
        allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocate.allocationSize = requirements.size;
        allocate.memoryTypeIndex = MemoryType(physical, requirements.memoryTypeBits,
                                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(device, &allocate, nullptr, &camera_memory);
        vkBindBufferMemory(device, camera_buffer, camera_memory, 0);
        vkMapMemory(device, camera_memory, 0, VK_WHOLE_SIZE, 0, &camera_mapped);
        std::memset(camera_mapped, 0, camera_size);
    }

    VkShaderModule scene_vert = CreateModule(device, ReadSpirv(argv[2]));
    VkShaderModule scene_frag = CreateModule(device, ReadSpirv(argv[3]));
    VkShaderModule postfx_frag = CreateModule(device, ReadSpirv(argv[4]));
    VkShaderModule compute_mod = CreateModule(device, ReadSpirv(argv[5]));
    VkShaderModule ui_frag = CreateModule(device, ReadSpirv(argv[6]));

    const VkRenderPass scene_pass =
        CreateRenderPass(device, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT);
    const VkRenderPass postfx_pass =
        CreateRenderPass(device, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_UNDEFINED);
    const VkRenderPass ui_pass =
        CreateRenderPass(device, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_UNDEFINED);
    const VkRenderPass gt_pass =
        CreateRenderPass(device, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_UNDEFINED);

    const VkFramebuffer scene_fb =
        CreateFramebuffer(device, scene_pass, scene_color, &scene_depth);
    const VkFramebuffer postfx_fb =
        CreateFramebuffer(device, postfx_pass, postfx_color, nullptr);
    const VkFramebuffer ui_fb = CreateFramebuffer(device, ui_pass, present, nullptr);
    const VkFramebuffer gt_fb = CreateFramebuffer(device, gt_pass, ground_truth, nullptr);

    // Descriptor layouts:
    // 0: scene_set_layout (binding 5 = camera UBO)
    const VkDescriptorSetLayoutBinding scene_ubo_bind{
        5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo scene_dsl_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_ubo_bind};
    VkDescriptorSetLayout scene_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &scene_dsl_info, nullptr, &scene_dsl);

    // 1: postfx_set_layout (binding 0 = scene 2D, binding 1 = LUT 3D, binding 2 = shadow 2DShadow)
    const VkDescriptorSetLayoutBinding postfx_binds[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo postfx_dsl_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, postfx_binds};
    VkDescriptorSetLayout postfx_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &postfx_dsl_info, nullptr, &postfx_dsl);

    // 2: compute_set_layout (binding 0 = postfx 2D, binding 1 = compute storage image)
    const VkDescriptorSetLayoutBinding compute_binds[2] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo compute_dsl_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, compute_binds};
    VkDescriptorSetLayout compute_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &compute_dsl_info, nullptr, &compute_dsl);

    // 3: ui_set_layout (binding 0 = compute_color 2D)
    const VkDescriptorSetLayoutBinding ui_bind{
        0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo ui_dsl_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &ui_bind};
    VkDescriptorSetLayout ui_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &ui_dsl_info, nullptr, &ui_dsl);

    const VkPushConstantRange scene_push_range{
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo scene_pl_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_dsl, 1,
        &scene_push_range};
    VkPipelineLayout scene_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &scene_pl_info, nullptr, &scene_pl);

    VkPipelineLayoutCreateInfo postfx_pl_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &postfx_dsl, 0, nullptr};
    VkPipelineLayout postfx_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &postfx_pl_info, nullptr, &postfx_pl);

    VkPipelineLayoutCreateInfo compute_pl_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &compute_dsl, 0, nullptr};
    VkPipelineLayout compute_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &compute_pl_info, nullptr, &compute_pl);

    const VkPushConstantRange ui_push_range{
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
    VkPipelineLayoutCreateInfo ui_pl_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &ui_dsl, 1, &ui_push_range};
    VkPipelineLayout ui_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &ui_pl_info, nullptr, &ui_pl);

    // scene_pipeline uses dynamic viewport/scissor; postfx_pipeline uses static viewport/scissor!
    const VkPipeline scene_pipeline =
        CreateGraphics(device, scene_pl, scene_pass, scene_vert, scene_frag, true, true, false);
    const VkPipeline scene_nodepth_pipeline =
        CreateGraphics(device, scene_pl, scene_pass, scene_vert, scene_frag, false, true, false);
    const VkPipeline postfx_pipeline =
        CreateGraphics(device, postfx_pl, postfx_pass, scene_vert, postfx_frag, false, false, false);
    const VkPipeline compute_pipeline = CreateCompute(device, compute_pl, compute_mod);
    const VkPipeline ui_pipeline =
        CreateGraphics(device, ui_pl, ui_pass, scene_vert, ui_frag, false, false, true);
    const VkPipeline gt_pipeline =
        CreateGraphics(device, scene_pl, gt_pass, scene_vert, scene_frag, false, false, false);

    if (scene_pipeline == VK_NULL_HANDLE || postfx_pipeline == VK_NULL_HANDLE ||
        compute_pipeline == VK_NULL_HANDLE || ui_pipeline == VK_NULL_HANDLE ||
        gt_pipeline == VK_NULL_HANDLE) {
        return Fail("pipeline creation", VK_ERROR_INITIALIZATION_FAILED);
    }

    const VkDescriptorPoolSize pool_sizes[3] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4},
    };
    VkDescriptorPoolCreateInfo dp_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 4, 3, pool_sizes};
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &dp_info, nullptr, &descriptor_pool);

    const VkDescriptorSetLayout dsls[4] = {scene_dsl, postfx_dsl, compute_dsl, ui_dsl};
    VkDescriptorSet sets[4] = {};
    VkDescriptorSetAllocateInfo ds_alloc{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, descriptor_pool, 4, dsls};
    vkAllocateDescriptorSets(device, &ds_alloc, sets);

    const VkDescriptorBufferInfo cam_buf_info{camera_buffer, 0, camera_size};
    const VkDescriptorImageInfo scene_img_info{sampler, scene_color.view,
                                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo lut_img_info{sampler, lut_3d.view,
                                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo shadow_img_info{shadow_sampler, shadow_map.view,
                                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo postfx_img_info{sampler, postfx_color.view,
                                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo compute_store_info{VK_NULL_HANDLE, compute_color.view,
                                                   VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo compute_sample_info{sampler, compute_color.view,
                                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    VkWriteDescriptorSet writes[7]{};
    for (int i = 0; i < 7; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].descriptorCount = 1;
    }
    writes[0].dstSet = sets[0];
    writes[0].dstBinding = 5;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[0].pBufferInfo = &cam_buf_info;

    writes[1].dstSet = sets[1];
    writes[1].dstBinding = 0;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].pImageInfo = &scene_img_info;

    writes[2].dstSet = sets[1];
    writes[2].dstBinding = 1;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[2].pImageInfo = &lut_img_info;

    writes[3].dstSet = sets[1];
    writes[3].dstBinding = 2;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[3].pImageInfo = &shadow_img_info;

    writes[4].dstSet = sets[2];
    writes[4].dstBinding = 0;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[4].pImageInfo = &postfx_img_info;

    writes[5].dstSet = sets[2];
    writes[5].dstBinding = 1;
    writes[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[5].pImageInfo = &compute_store_info;

    writes[6].dstSet = sets[3];
    writes[6].dstBinding = 0;
    writes[6].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[6].pImageInfo = &compute_sample_info;

    vkUpdateDescriptorSets(device, 7, writes, 0, nullptr);

    const auto set_camera = [&](float camera_x) {
        float* view = static_cast<float*>(camera_mapped);
        std::memset(camera_mapped, 0, camera_size);
        view[0] = 1.0f;
        view[5] = 1.0f;
        view[10] = 1.0f;
        view[15] = 1.0f;
        view[12] = camera_x;
        float* proj = view + 16;
        const float f = 1.0f / std::tan(0.5f * 1.04719755f);
        proj[0] = f / (static_cast<float>(kRenderWidth) / kRenderHeight);
        proj[5] = f;
        proj[10] = -1.001f;
        proj[11] = -1.0f;
        proj[14] = -0.1001f;
        proj[15] = 0.0f;
    };

    const auto read_image = [&](const Image& image, VkImageLayout current, ImageData* out) {
        VkBufferCreateInfo buffer_info{};
        buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buffer_info.size = static_cast<VkDeviceSize>(image.width) * image.height *
                           (image.format == VK_FORMAT_B8G8R8A8_UNORM ? 4u : 8u);
        buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer buffer = VK_NULL_HANDLE;
        vkCreateBuffer(device, &buffer_info, nullptr, &buffer);
        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(device, buffer, &requirements);
        VkMemoryAllocateInfo allocate{};
        allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocate.allocationSize = requirements.size;
        allocate.memoryTypeIndex = MemoryType(physical, requirements.memoryTypeBits,
                                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkDeviceMemory memory = VK_NULL_HANDLE;
        vkAllocateMemory(device, &allocate, nullptr, &memory);
        vkBindBufferMemory(device, buffer, memory, 0);
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(command_buffer, &begin);
        Barrier(command_buffer, {ImageBarrier(image.image, image.format, current,
                                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)});
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {image.width, image.height, 1};
        vkCmdCopyImageToBuffer(command_buffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               buffer, 1, &copy);
        Barrier(command_buffer, {ImageBarrier(image.image, image.format,
                                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, current)});
        vkEndCommandBuffer(command_buffer);
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command_buffer;
        vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        void* mapped = nullptr;
        vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapped);
        out->width = image.width;
        out->height = image.height;
        const size_t pixels = static_cast<size_t>(image.width) * image.height;
        if (image.format == VK_FORMAT_B8G8R8A8_UNORM) {
            out->bytes.resize(pixels * 4);
            std::memcpy(out->bytes.data(), mapped, out->bytes.size());
        } else {
            out->rgba.resize(pixels * 4);
            const auto* half = static_cast<const uint16_t*>(mapped);
            for (size_t i = 0; i < pixels; ++i) {
                for (uint32_t c = 0; c < 4; ++c) {
                    out->rgba[i * 4 + c] = HalfToFloat(half[i * 4 + c]);
                }
            }
        }
        vkUnmapMemory(device, memory);
        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, memory, nullptr);
        vkResetCommandBuffer(command_buffer, 0);
    };

    double plugin_psnr[4] = {0.0, 0.0, 0.0, 0.0};
    double bilinear_psnr[4] = {0.0, 0.0, 0.0, 0.0};
    bool scene_bounds_ok = true;
    bool compute_bounds_ok = true;
    bool hud_ok = true;
    bool ui_line_1px_ok = true;
    float jitter_vp_x[2] = {0.0f, 0.0f};
    float jitter_vp_y[2] = {0.0f, 0.0f};
    float jitter_nodepth_x[2] = {0.0f, 0.0f};
    float jitter_nodepth_y[2] = {0.0f, 0.0f};
    float jitter_alt_depth_x[2] = {0.0f, 0.0f};
    float jitter_alt_depth_y[2] = {0.0f, 0.0f};
    float jitter_alt_nodepth_x[2] = {0.0f, 0.0f};
    float jitter_alt_nodepth_y[2] = {0.0f, 0.0f};

    const uint32_t frames = jitter_mode ? 2u : 4u;
    for (uint32_t frame = 0; frame < frames; ++frame) {
        const bool pan_frame = (!jitter_mode && frame == 3);
        const float time = 0.4f + 0.1f * static_cast<float>(pan_frame ? frame - 1 : frame);
        const float pan_bg_uv = pan_frame ? PanShiftPx(0.8f) / kRenderWidth : 0.0f;
        const float pan_character_uv = pan_frame ? PanShiftPx(0.35f) / kRenderWidth : 0.0f;
        set_camera(frame == 0 ? 0.0f : (pan_frame ? 5.0f + kPanViewDx : 5.0f));

        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(command_buffer, &begin);

        if (frame == 0) {
            // Upload 3D LUT and 2D shadow map in the first command buffer.
            Barrier(command_buffer,
                    {ImageBarrier(lut_3d.image, lut_3d.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                     ImageBarrier(shadow_map.image, shadow_map.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)});
            VkBufferImageCopy lut_copy{};
            lut_copy.bufferOffset = 0;
            lut_copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            lut_copy.imageExtent = {4, 4, 4};
            vkCmdCopyBufferToImage(command_buffer, init_buffer, lut_3d.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &lut_copy);

            VkBufferImageCopy sh_copy{};
            sh_copy.bufferOffset = 4 * 4 * 4 * 4;
            sh_copy.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
            sh_copy.imageExtent = {64, 64, 1};
            vkCmdCopyBufferToImage(command_buffer, init_buffer, shadow_map.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &sh_copy);

            Barrier(command_buffer,
                    {ImageBarrier(lut_3d.image, lut_3d.format,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                     ImageBarrier(shadow_map.image, shadow_map.format,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
        }

        // Clear full 640x360 scene_color, postfx_color and compute_color to {0,0,0,0} before the
        // DRS passes so we can prove that pixels outside (0..320, 0..180) are never touched.
        Barrier(command_buffer,
                {ImageBarrier(scene_color.image, scene_color.format, VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                 ImageBarrier(postfx_color.image, postfx_color.format, VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                 ImageBarrier(compute_color.image, compute_color.format, VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)});
        const VkClearColorValue zero_clear{{0.0f, 0.0f, 0.0f, 0.0f}};
        const VkImageSubresourceRange color_range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(command_buffer, scene_color.image,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_clear, 1, &color_range);
        vkCmdClearColorImage(command_buffer, postfx_color.image,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_clear, 1, &color_range);
        vkCmdClearColorImage(command_buffer, compute_color.image,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_clear, 1, &color_range);

        // Pass 1: 3D scene pass authored at 640x360.
        Barrier(command_buffer,
                {ImageBarrier(scene_color.image, scene_color.format,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                 ImageBarrier(scene_depth.image, scene_depth.format, VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
        {
            VkRenderPassBeginInfo pass_begin{};
            pass_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            pass_begin.renderPass = scene_pass;
            pass_begin.framebuffer = scene_fb;
            pass_begin.renderArea = {{0, 0}, {kDisplayWidth, kDisplayHeight}};
            const VkClearValue clears[2] = {{{0.0f, 0.0f, 0.0f, 1.0f}}, {1.0f, 0}};
            pass_begin.clearValueCount = 2;
            pass_begin.pClearValues = clears;
            vkCmdBeginRenderPass(command_buffer, &pass_begin, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pipeline);
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1,
                                    &sets[0], 0, nullptr);
            const VkViewport full_vp{0.0f, 0.0f, static_cast<float>(kDisplayWidth),
                                     static_cast<float>(kDisplayHeight), 0.0f, 1.0f};
            const VkRect2D full_sc{{0, 0}, {kDisplayWidth, kDisplayHeight}};
            vkCmdSetViewport(command_buffer, 0, 1, &full_vp);
            vkCmdSetScissor(command_buffer, 0, 1, &full_sc);
            const float push[8] = {time, 2.0f, jitter_mode ? 1.0f : 0.0f, 0.0f,
                                   pan_bg_uv, pan_character_uv, 0.0f, 0.0f};
            vkCmdPushConstants(command_buffer, scene_pl,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(push), push);
            vkCmdDraw(command_buffer, 3, 1, 0, 0);
            if (jitter_mode) {
                // Depth-test-off full-screen draw in the same DRS pass (no vkCmdSetViewport):
                // must receive unjittered viewport, then alternating back must re-jitter.
                // Use 2x2 display-space scissors (scaled 0.5x to 1x1) so each draw only writes
                // its own probe pixel (1,0), (2,0), (3,0).
                const VkRect2D sc_nd1{{2, 0}, {2, 2}};
                vkCmdSetScissor(command_buffer, 0, 1, &sc_nd1);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  scene_nodepth_pipeline);
                const float push_nd1[8] = {time, 2.0f, 1.0f, 1.0f,
                                           pan_bg_uv, pan_character_uv, 0.0f, 0.0f};
                vkCmdPushConstants(command_buffer, scene_pl,
                                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                   sizeof(push_nd1), push_nd1);
                vkCmdDraw(command_buffer, 3, 1, 0, 0);

                const VkRect2D sc_d2{{4, 0}, {2, 2}};
                vkCmdSetScissor(command_buffer, 0, 1, &sc_d2);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pipeline);
                const float push_d2[8] = {time, 2.0f, 1.0f, 2.0f,
                                          pan_bg_uv, pan_character_uv, 0.0f, 0.0f};
                vkCmdPushConstants(command_buffer, scene_pl,
                                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                   sizeof(push_d2), push_d2);
                vkCmdDraw(command_buffer, 3, 1, 0, 0);

                const VkRect2D sc_nd2{{6, 0}, {2, 2}};
                vkCmdSetScissor(command_buffer, 0, 1, &sc_nd2);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  scene_nodepth_pipeline);
                const float push_nd2[8] = {time, 2.0f, 1.0f, 3.0f,
                                           pan_bg_uv, pan_character_uv, 0.0f, 0.0f};
                vkCmdPushConstants(command_buffer, scene_pl,
                                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                   sizeof(push_nd2), push_nd2);
                vkCmdDraw(command_buffer, 3, 1, 0, 0);
            }
            vkCmdEndRenderPass(command_buffer);
        }

        // Pass 2a: Post-FX sampling pass authored at 640x360 (uses static pipeline viewport/scissor).
        Barrier(command_buffer,
                {ImageBarrier(scene_color.image, scene_color.format,
                              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                 ImageBarrier(scene_depth.image, scene_depth.format,
                              VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                 ImageBarrier(postfx_color.image, postfx_color.format,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
        {
            VkRenderPassBeginInfo pass_begin{};
            pass_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            pass_begin.renderPass = postfx_pass;
            pass_begin.framebuffer = postfx_fb;
            pass_begin.renderArea = {{0, 0}, {kDisplayWidth, kDisplayHeight}};
            const VkClearValue clear{{{0.0f, 0.0f, 0.0f, 1.0f}}};
            pass_begin.clearValueCount = 1;
            pass_begin.pClearValues = &clear;
            vkCmdBeginRenderPass(command_buffer, &pass_begin, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, postfx_pipeline);
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, postfx_pl, 0,
                                    1, &sets[1], 0, nullptr);
            vkCmdDraw(command_buffer, 3, 1, 0, 0);
            vkCmdEndRenderPass(command_buffer);
        }

        // Pass 2b: Pre-UI compute post-FX dispatch authored at 640x360 (80x45 workgroups).
        Barrier(command_buffer,
                {ImageBarrier(postfx_color.image, postfx_color.format,
                              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                 ImageBarrier(compute_color.image, compute_color.format,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL)});
        {
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, compute_pipeline);
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, compute_pl, 0,
                                    1, &sets[2], 0, nullptr);
            vkCmdDispatch(command_buffer, (kDisplayWidth + 7) / 8, (kDisplayHeight + 7) / 8, 1);
        }

        // Snapshot compute_color right after Pass 2b (before Pass 3 triggers the pre-UI upscaler)
        // to prove that the compute dispatch also stayed strictly inside (0..320, 0..180).
        Barrier(command_buffer,
                {ImageBarrier(compute_color.image, compute_color.format, VK_IMAGE_LAYOUT_GENERAL,
                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)});
        {
            VkBufferImageCopy pre_copy{};
            pre_copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            pre_copy.imageExtent = {kDisplayWidth, kDisplayHeight, 1};
            vkCmdCopyImageToBuffer(command_buffer, compute_color.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, pre_upscale_buf, 1,
                                   &pre_copy);
        }
        Barrier(command_buffer,
                {ImageBarrier(compute_color.image, compute_color.format,
                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                 ImageBarrier(present.image, present.format, VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});

        // Pass 3: ui_2d pass at 640x360. DrsViewport intercepts before this pass begins, runs
        // libbine_upscaler.so to upscale (0..320, 0..180) of compute_color + scene_depth into
        // full 640x360 compute_color, and disables DRS so ui_2d renders at 1:1 native 640x360.
        {
            VkRenderPassBeginInfo pass_begin{};
            pass_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            pass_begin.renderPass = ui_pass;
            pass_begin.framebuffer = ui_fb;
            pass_begin.renderArea = {{0, 0}, {kDisplayWidth, kDisplayHeight}};
            const VkClearValue clear{{{0.0f, 0.0f, 0.0f, 1.0f}}};
            pass_begin.clearValueCount = 1;
            pass_begin.pClearValues = &clear;
            vkCmdBeginRenderPass(command_buffer, &pass_begin, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipeline);
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pl, 0, 1,
                                    &sets[3], 0, nullptr);
            const float hud[4] = {kHudX, kHudY, kHudW, kHudH};
            vkCmdPushConstants(command_buffer, ui_pl,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(hud), hud);
            vkCmdDraw(command_buffer, 3, 1, 0, 0);
            vkCmdEndRenderPass(command_buffer);
        }

        // Pass 4: Ground-truth 640x360 reference render (runs after ui_2d, so DRS is off).
        Barrier(command_buffer,
                {ImageBarrier(ground_truth.image, ground_truth.format, VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
        {
            VkRenderPassBeginInfo pass_begin{};
            pass_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            pass_begin.renderPass = gt_pass;
            pass_begin.framebuffer = gt_fb;
            pass_begin.renderArea = {{0, 0}, {kDisplayWidth, kDisplayHeight}};
            const VkClearValue clear{{{0.0f, 0.0f, 0.0f, 1.0f}}};
            pass_begin.clearValueCount = 1;
            pass_begin.pClearValues = &clear;
            vkCmdBeginRenderPass(command_buffer, &pass_begin, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, gt_pipeline);
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1,
                                    &sets[0], 0, nullptr);
            const float push[8] = {time, 1.0f, 0.0f, 0.0f, pan_bg_uv, pan_character_uv, 0.0f, 0.0f};
            vkCmdPushConstants(command_buffer, scene_pl,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(push), push);
            vkCmdDraw(command_buffer, 3, 1, 0, 0);
            vkCmdEndRenderPass(command_buffer);
        }

        vkEndCommandBuffer(command_buffer);
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command_buffer;
        vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        vkResetCommandBuffer(command_buffer, 0);

        ImageData scene_data;
        ImageData upscaled_data;
        ImageData truth_data;
        ImageData present_data;
        read_image(scene_color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, &scene_data);
        read_image(compute_color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, &upscaled_data);
        read_image(ground_truth, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, &truth_data);
        read_image(present, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, &present_data);

        if (jitter_mode) {
            jitter_vp_x[frame] = scene_data.rgba[0];
            jitter_vp_y[frame] = scene_data.rgba[1];
            jitter_nodepth_x[frame] = scene_data.rgba[4];
            jitter_nodepth_y[frame] = scene_data.rgba[5];
            jitter_alt_depth_x[frame] = scene_data.rgba[8];
            jitter_alt_depth_y[frame] = scene_data.rgba[9];
            jitter_alt_nodepth_x[frame] = scene_data.rgba[12];
            jitter_alt_nodepth_y[frame] = scene_data.rgba[13];
            continue;
        }

        // 1. Verify scene_color (640x360) has rendered pixels strictly inside (0..320, 0..180) and
        //    untouched zero pixels outside (x >= 320 || y >= 180).
        for (uint32_t y = 0; y < kDisplayHeight; ++y) {
            for (uint32_t x = 0; x < kDisplayWidth; ++x) {
                const size_t idx = (static_cast<size_t>(y) * kDisplayWidth + x) * 4;
                const float r = scene_data.rgba[idx + 0];
                const float g = scene_data.rgba[idx + 1];
                const float b = scene_data.rgba[idx + 2];
                const float a = scene_data.rgba[idx + 3];
                if (x < kRenderWidth && y < kRenderHeight) {
                    if (std::fabs(a - 1.0f) > 1e-2f || (r + g + b) < 0.02f) {
                        scene_bounds_ok = false;
                    }
                } else {
                    if (r != 0.0f || g != 0.0f || b != 0.0f || a != 0.0f) {
                        scene_bounds_ok = false;
                    }
                }
            }
        }

        // 2. Verify pre-upscale compute_color snapshot (after Pass 2a + Pass 2b, before upscaler)
        //    also wrote strictly inside (0..320, 0..180) and left (x >= 320 || y >= 180) untouched.
        const auto* pre_half = static_cast<const uint16_t*>(pre_upscale_mapped);
        for (uint32_t y = 0; y < kDisplayHeight; ++y) {
            for (uint32_t x = 0; x < kDisplayWidth; ++x) {
                const size_t idx = (static_cast<size_t>(y) * kDisplayWidth + x) * 4;
                const float r = HalfToFloat(pre_half[idx + 0]);
                const float g = HalfToFloat(pre_half[idx + 1]);
                const float b = HalfToFloat(pre_half[idx + 2]);
                const float a = HalfToFloat(pre_half[idx + 3]);
                if (x < kRenderWidth && y < kRenderHeight) {
                    if (std::fabs(a - 1.0f) > 1e-2f || (r + g + b) < 0.02f) {
                        compute_bounds_ok = false;
                    }
                } else {
                    if (r != 0.0f || g != 0.0f || b != 0.0f || a != 0.0f) {
                        compute_bounds_ok = false;
                    }
                }
            }
        }

        // 3. Compare upscaled 640x360 compute_color against 640x360 ground truth and CPU bilinear
        //    of the (0..320, 0..180) low-res crop.
        const ImageData low_crop = CropSubregion(scene_data, kRenderWidth, kRenderHeight);
        const ImageData bilinear = Bilinear(low_crop, kDisplayWidth, kDisplayHeight);
        plugin_psnr[frame] = Psnr(upscaled_data, truth_data);
        bilinear_psnr[frame] = Psnr(bilinear, truth_data);

        // 4. Verify HUD rectangle and 1-pixel UI lines (x == 48 and y == 48) in present (BGRA8).
        const auto is_exact_red = [&](uint32_t px, uint32_t py) {
            const size_t off = (static_cast<size_t>(py) * kDisplayWidth + px) * 4;
            const unsigned char* p = present_data.bytes.data() + off;
            return p[0] == 0 && p[1] == 0 && p[2] == 255 && p[3] == 255;
        };
        const uint32_t hud_cx = static_cast<uint32_t>((kHudX + kHudW * 0.5f) * kDisplayWidth);
        const uint32_t hud_cy = static_cast<uint32_t>((kHudY + kHudH * 0.5f) * kDisplayHeight);
        if (!is_exact_red(hud_cx, hud_cy)) {
            hud_ok = false;
        }
        // Check vertical 1px line at x=48 (y in 120..300, well outside the HUD box [40..80, 40..72])
        for (uint32_t y = 120; y < 300; ++y) {
            if (!is_exact_red(48, y) || is_exact_red(47, y) || is_exact_red(49, y)) {
                ui_line_1px_ok = false;
            }
        }
        // Check horizontal 1px line at y=48 (x in 120..580, well outside the HUD box)
        for (uint32_t x = 120; x < 580; ++x) {
            if (!is_exact_red(x, 48) || is_exact_red(x, 47) || is_exact_red(x, 49)) {
                ui_line_1px_ok = false;
            }
        }
    }

    if (jitter_mode) {
        std::printf("jitter frame1: vp_jitter=%.4f,%.4f nodepth=%.4f,%.4f alt_depth=%.4f,%.4f alt_nodepth=%.4f,%.4f\n",
                    jitter_vp_x[0], jitter_vp_y[0], jitter_nodepth_x[0], jitter_nodepth_y[0],
                    jitter_alt_depth_x[0], jitter_alt_depth_y[0], jitter_alt_nodepth_x[0],
                    jitter_alt_nodepth_y[0]);
        std::printf("jitter frame2: vp_jitter=%.4f,%.4f nodepth=%.4f,%.4f alt_depth=%.4f,%.4f alt_nodepth=%.4f,%.4f\n",
                    jitter_vp_x[1], jitter_vp_y[1], jitter_nodepth_x[1], jitter_nodepth_y[1],
                    jitter_alt_depth_x[1], jitter_alt_depth_y[1], jitter_alt_nodepth_x[1],
                    jitter_alt_nodepth_y[1]);
    } else {
        std::printf("drs_viewport bounds: scene_subregion=%s compute_subregion=%s hud=%s "
                    "ui_1px_line=%s\n",
                    scene_bounds_ok ? "ok" : "bad", compute_bounds_ok ? "ok" : "bad",
                    hud_ok ? "ok" : "bad", ui_line_1px_ok ? "ok" : "bad");
        std::printf("e2e frame1: plugin_psnr=%.3f bilinear_psnr=%.3f\n", plugin_psnr[0],
                    bilinear_psnr[0]);
        std::printf("e2e frame2 camera-cut: plugin_psnr=%.3f bilinear_psnr=%.3f\n", plugin_psnr[1],
                    bilinear_psnr[1]);
        std::printf("e2e frame3 stable: plugin_psnr=%.3f bilinear_psnr=%.3f\n", plugin_psnr[2],
                    bilinear_psnr[2]);
        std::printf("e2e frame4 pan: plugin_psnr=%.3f bilinear_psnr=%.3f\n", plugin_psnr[3],
                    bilinear_psnr[3]);
    }

    vkDeviceWaitIdle(device);
    vkDestroySampler(device, sampler, nullptr);
    vkDestroySampler(device, shadow_sampler, nullptr);
    DestroyImage(device, &scene_color);
    DestroyImage(device, &scene_depth);
    DestroyImage(device, &postfx_color);
    DestroyImage(device, &compute_color);
    DestroyImage(device, &ground_truth);
    DestroyImage(device, &present);
    DestroyImage(device, &lut_3d);
    DestroyImage(device, &shadow_map);
    vkDestroyBuffer(device, init_buffer, nullptr);
    vkFreeMemory(device, init_memory, nullptr);
    vkUnmapMemory(device, pre_upscale_mem);
    vkDestroyBuffer(device, pre_upscale_buf, nullptr);
    vkFreeMemory(device, pre_upscale_mem, nullptr);
    vkUnmapMemory(device, camera_memory);
    vkDestroyBuffer(device, camera_buffer, nullptr);
    vkFreeMemory(device, camera_memory, nullptr);
    vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(device, scene_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, postfx_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, compute_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, ui_dsl, nullptr);
    vkDestroyPipelineLayout(device, scene_pl, nullptr);
    vkDestroyPipelineLayout(device, postfx_pl, nullptr);
    vkDestroyPipelineLayout(device, compute_pl, nullptr);
    vkDestroyPipelineLayout(device, ui_pl, nullptr);
    vkDestroyPipeline(device, scene_pipeline, nullptr);
    vkDestroyPipeline(device, scene_nodepth_pipeline, nullptr);
    vkDestroyPipeline(device, postfx_pipeline, nullptr);
    vkDestroyPipeline(device, compute_pipeline, nullptr);
    vkDestroyPipeline(device, ui_pipeline, nullptr);
    vkDestroyPipeline(device, gt_pipeline, nullptr);
    vkDestroyShaderModule(device, scene_vert, nullptr);
    vkDestroyShaderModule(device, scene_frag, nullptr);
    vkDestroyShaderModule(device, postfx_frag, nullptr);
    vkDestroyShaderModule(device, compute_mod, nullptr);
    vkDestroyShaderModule(device, ui_frag, nullptr);
    vkDestroyFramebuffer(device, scene_fb, nullptr);
    vkDestroyFramebuffer(device, postfx_fb, nullptr);
    vkDestroyFramebuffer(device, ui_fb, nullptr);
    vkDestroyFramebuffer(device, gt_fb, nullptr);
    vkDestroyRenderPass(device, scene_pass, nullptr);
    vkDestroyRenderPass(device, postfx_pass, nullptr);
    vkDestroyRenderPass(device, ui_pass, nullptr);
    vkDestroyRenderPass(device, gt_pass, nullptr);
    vkDestroyCommandPool(device, command_pool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}
