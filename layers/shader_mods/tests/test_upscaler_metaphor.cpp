// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// test_upscaler_metaphor: a headless Metaphor-like Scenario 4 frame through the real Vulkan
// loader and VkLayer_bine_implicit.json.
//
//   e2e      low-res 320x180 scene + depth -> game upscale dispatch (display 640x360) -> native UI
//            pass. The plugin replaces the game's bilinear dispatch; the test compares its output
//            against a 640x360 ground-truth render (PSNR) and checks that the HUD pixels in the
//            present image are untouched.
//   backend  same scene with libdummy_fsr4_backend.so: the backend encodes the plugin-synthesized
//            motion/reactive channels into the output, proving the ABI bridge passes real data.
//   fallback a depth-less upscaler-shaped dispatch: the plugin must decline and the native 7.0
//            marker must survive.
//
// usage: test_upscaler_metaphor e2e|backend|fallback scene.vert scene.frag upscale.comp ui.vert ui.frag

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

namespace {

constexpr uint32_t kRenderWidth = 320;
constexpr uint32_t kRenderHeight = 180;
constexpr uint32_t kDisplayWidth = 640;
constexpr uint32_t kDisplayHeight = 360;
// Pillarbox mode: a 16:9 480x270 region at x=80 inside the 640x360 target (same aspect here, the
// geometry is what matters; the 1280x720 -> 1440x1080 case is covered by test_frame_contract).
constexpr uint32_t kRegionX = 80;
constexpr uint32_t kRegionY = 0;
constexpr uint32_t kRegionWidth = 480;
constexpr uint32_t kRegionHeight = 270;
constexpr float kHudX = 40.0f / kDisplayWidth;
constexpr float kHudY = 40.0f / kDisplayHeight;
constexpr float kHudW = 40.0f / kDisplayWidth;
constexpr float kHudH = 32.0f / kDisplayHeight;

// Small continuous camera pan on a non-cut frame. The test camera translates the view along x by
// kPanViewDx; camera_mv.comp turns that into a per-depth pixel motion
//   motion = current - previous = proj[0] * dx / w * render_width / 2,   w = -z_view(depth)
// (positive: content moves to +x). The scene shader shifts the background (depth 0.8) and the
// character (depth 0.35) by exactly that amount, so correct reprojection (previous = current -
// motion) lines the history up with the new frame and a flipped sign doubles the error.
constexpr float kPanViewDx = 0.02f;
constexpr float kProjX = 1.7320508f / (320.0f / 180.0f); // f / aspect, f = 1/tan(30 deg)

float PanShiftPx(float depth) {
    // Inverse of ndc_z = 1.001 + 0.1001 / z_view for the test projection.
    const float z_view = 0.1001f / (depth - 1.001f);
    return kProjX * kPanViewDx / -z_view * (static_cast<float>(kRenderWidth) * 0.5f);
}

int Fail(const char* what, VkResult result) {
    std::fprintf(stderr, "test_upscaler_metaphor: %s -> %d\n", what, static_cast<int>(result));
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
    uint32_t channels = 4;
};

Image CreateImage(VkDevice device, VkPhysicalDevice physical, VkFormat format, uint32_t width,
                  uint32_t height, VkImageUsageFlags usage, bool depth) {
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
    uint32_t type = MemoryType(physical, requirements.memoryTypeBits,
                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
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
    view.subresourceRange = {depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, 1,
                             0, 1};
    if (vkCreateImageView(device, &view, nullptr, &result.view) != VK_SUCCESS) {
        return Image{};
    }
    result.format = format;
    result.width = width;
    result.height = height;
    switch (format) {
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        result.channels = 4;
        break;
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_UNORM:
        result.channels = 4;
        break;
    default:
        result.channels = 4;
        break;
    }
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

VkRenderPass CreateRenderPass(VkDevice device, VkFormat color, VkFormat depth) {
    VkAttachmentDescription attachments[2]{};
    uint32_t count = 0;
    attachments[count].format = color;
    attachments[count].samples = VK_SAMPLE_COUNT_1_BIT;
    attachments[count].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachments[count].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachments[count].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachments[count].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[count].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    attachments[count].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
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
    dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                               VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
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
                          float viewport_x = 0.0f, float viewport_y = 0.0f,
                          float viewport_width = static_cast<float>(kDisplayWidth),
                          float viewport_height = static_cast<float>(kDisplayHeight)) {
    const VkPipelineShaderStageCreateInfo stages[2] = {Stage(VK_SHADER_STAGE_VERTEX_BIT, vertex),
                                                       Stage(VK_SHADER_STAGE_FRAGMENT_BIT, fragment)};
    VkPipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo assembly{};
    assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    const VkViewport viewport{viewport_x, viewport_y, viewport_width, viewport_height, 0.0f, 1.0f};
    const VkRect2D scissor{{0, 0}, {kDisplayWidth, kDisplayHeight}};
    VkPipelineViewportStateCreateInfo viewport_state{};
    viewport_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport_state.viewportCount = 1;
    viewport_state.pViewports = &viewport;
    viewport_state.scissorCount = 1;
    viewport_state.pScissors = &scissor;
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
    depth.depthWriteEnable = depth_test ? VK_TRUE : VK_FALSE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkPipelineColorBlendAttachmentState blend{};
    blend.blendEnable = VK_FALSE;
    blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo blend_state{};
    blend_state.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend_state.attachmentCount = 1;
    blend_state.pAttachments = &blend;
    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &vertex_input;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport_state;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &multisample;
    info.pDepthStencilState = &depth;
    info.pColorBlendState = &blend_state;
    info.layout = layout;
    info.renderPass = pass;
    VkPipeline pipeline = VK_NULL_HANDLE;
    return vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline) ==
                   VK_SUCCESS
               ? pipeline
               : VK_NULL_HANDLE;
}

VkPipeline CreateCompute(VkDevice device, VkPipelineLayout layout, VkShaderModule module) {
    const VkComputePipelineCreateInfo info{
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        nullptr,
        0,
        Stage(VK_SHADER_STAGE_COMPUTE_BIT, module),
        layout,
        VK_NULL_HANDLE,
        -1};
    VkPipeline pipeline = VK_NULL_HANDLE;
    return vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline) ==
                   VK_SUCCESS
               ? pipeline
               : VK_NULL_HANDLE;
}

void Barrier(VkCommandBuffer cmd, const std::vector<VkImageMemoryBarrier>& barriers) {
    if (barriers.empty()) {
        return;
    }
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr,
                         static_cast<uint32_t>(barriers.size()), barriers.data());
}

VkImageMemoryBarrier ImageBarrier(VkImage image, VkFormat format, VkImageLayout old_layout,
                                  VkImageLayout new_layout) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {format == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                               : VK_IMAGE_ASPECT_COLOR_BIT,
                                0, 1, 0, 1};
    return barrier;
}

float HalfToFloat(uint16_t half) {
    const uint32_t sign = (half >> 15) & 1u;
    const uint32_t exponent = (half >> 10) & 0x1fu;
    const uint32_t mantissa = half & 0x3ffu;
    uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign << 31;
        } else {
            uint32_t value = mantissa;
            int shift = -1;
            while ((value & 0x400u) == 0) {
                value <<= 1;
                ++shift;
            }
            bits = (sign << 31) | ((127 - 15 - shift) << 23) | ((value & 0x3ffu) << 13);
        }
    } else if (exponent == 0x1fu) {
        bits = (sign << 31) | 0x7f800000u | (mantissa << 13);
    } else {
        bits = (sign << 31) | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

struct ImageData {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<float> rgba; // half floats expanded, 4 per pixel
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

/// PSNR between a sub-rectangle of `actual` and a region-sized reference (pillarbox test).
double PsnrRegion(const ImageData& actual, uint32_t x, uint32_t y, const ImageData& reference) {
    if (reference.rgba.empty() || actual.rgba.empty()) {
        return 0.0;
    }
    double mse = 0.0;
    size_t count = 0;
    for (uint32_t row = 0; row < reference.height; ++row) {
        for (uint32_t column = 0; column < reference.width; ++column) {
            const size_t source = (static_cast<size_t>(y + row) * actual.width + x + column) * 4;
            const size_t target = (static_cast<size_t>(row) * reference.width + column) * 4;
            if (source + 3 >= actual.rgba.size() || target + 3 >= reference.rgba.size()) {
                return 0.0;
            }
            for (int c = 0; c < 3; ++c) {
                const double delta =
                    static_cast<double>(actual.rgba[source + c]) - reference.rgba[target + c];
                mse += delta * delta;
                ++count;
            }
        }
    }
    mse /= static_cast<double>(count);
    return mse <= 1e-12 ? 99.0 : 10.0 * std::log10(1.0 / mse);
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
                const float bottom = sample(x0, y0 + 1) * (1.0f - fx) + sample(x0 + 1, y0 + 1) * fx;
                result.rgba[(static_cast<size_t>(y) * width + x) * 4 + c] =
                    top * (1.0f - fy) + bottom * fy;
            }
        }
    }
    return result;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 8) {
        std::fprintf(stderr,
                     "usage: %s e2e|backend|fallback|pillarbox scene.vert scene.frag upscale.comp "
                     "ui.vert ui.frag composite.frag\n",
                     argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    if (mode != "e2e" && mode != "backend" && mode != "fallback" && mode != "pillarbox") {
        std::fprintf(stderr, "test_upscaler_metaphor: unknown mode %s\n", mode.c_str());
        return 2;
    }
    const bool fallback_mode = mode == "fallback";
    const bool backend_mode = mode == "backend";
    const bool pillarbox_mode = mode == "pillarbox";

    const VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "bine-upscaler",
                                    1, nullptr, 0, VK_API_VERSION_1_3};
    const char* layers[] = {"VK_LAYER_BINE_shader_mods"};
    const char* layer_setting = std::getenv("BINE_TEST_LAYER");
    const std::string layer_name =
        layer_setting != nullptr ? std::string{layer_setting} : std::string{"VK_LAYER_BINE_shader_mods"};
    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app_info;
    if (layer_name == "VK_LAYER_BINE_shader_mods") {
        instance_info.enabledLayerCount = 1;
        instance_info.ppEnabledLayerNames = layers;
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

    const VkImageUsageFlags sampled = VK_IMAGE_USAGE_SAMPLED_BIT;
    Image low = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kRenderWidth,
                            kRenderHeight,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | sampled, false);
    Image depth = CreateImage(device, physical, VK_FORMAT_D32_SFLOAT, kRenderWidth, kRenderHeight,
                              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | sampled, true);
    Image history = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kRenderWidth,
                                kRenderHeight,
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT | sampled, false);
    Image upscaled = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kDisplayWidth,
                                 kDisplayHeight,
                                 VK_IMAGE_USAGE_STORAGE_BIT | sampled |
                                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                 false);
    Image ground_truth = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT,
                                     kDisplayWidth, kDisplayHeight,
                                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                     false);
    Image present = CreateImage(device, physical, VK_FORMAT_B8G8R8A8_UNORM, kDisplayWidth,
                                kDisplayHeight,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                false);
    Image marker = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kDisplayWidth,
                               kDisplayHeight,
                               VK_IMAGE_USAGE_STORAGE_BIT | sampled |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                               false);
    // Pillarbox mode: the game composite covers 480x270 at x=80 inside the 640x360 target (the
    // composite image reuses `upscaled`); the ground truth is the same scene rendered directly at
    // the region size, and the HUD is drawn at render resolution before the composite.
    Image gt_region;
    Image hud;
    if (pillarbox_mode) {
        gt_region = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kRegionWidth,
                                kRegionHeight,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                false);
        hud = CreateImage(device, physical, VK_FORMAT_B8G8R8A8_UNORM, kRenderWidth,
                          kRenderHeight,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                          false);
    }
    if (low.image == VK_NULL_HANDLE || depth.image == VK_NULL_HANDLE ||
        history.image == VK_NULL_HANDLE || upscaled.image == VK_NULL_HANDLE ||
        ground_truth.image == VK_NULL_HANDLE || present.image == VK_NULL_HANDLE ||
        marker.image == VK_NULL_HANDLE || (pillarbox_mode && (gt_region.image == VK_NULL_HANDLE ||
                                                              hud.image == VK_NULL_HANDLE))) {
        return Fail("image creation", VK_ERROR_INITIALIZATION_FAILED);
    }

    // Camera UBO: view at 0, projection at 64. The layer recovers both from the host mapping.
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

    const std::vector<uint32_t> scene_vert_code = ReadSpirv(argv[2]);
    const std::vector<uint32_t> scene_frag_code = ReadSpirv(argv[3]);
    const std::vector<uint32_t> upscale_code = ReadSpirv(argv[4]);
    const std::vector<uint32_t> ui_vert_code = ReadSpirv(argv[5]);
    const std::vector<uint32_t> ui_frag_code = ReadSpirv(argv[6]);
    const std::vector<uint32_t> composite_frag_code = ReadSpirv(argv[7]);
    VkShaderModule scene_vert = CreateModule(device, scene_vert_code);
    VkShaderModule scene_frag = CreateModule(device, scene_frag_code);
    VkShaderModule upscale_module = CreateModule(device, upscale_code);
    VkShaderModule ui_vert = CreateModule(device, ui_vert_code);
    VkShaderModule ui_frag = CreateModule(device, ui_frag_code);
    VkShaderModule composite_frag = CreateModule(device, composite_frag_code);

    const VkRenderPass scene_pass =
        CreateRenderPass(device, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT);
    const VkRenderPass gt_pass =
        CreateRenderPass(device, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_UNDEFINED);
    const VkRenderPass ui_pass = CreateRenderPass(device, VK_FORMAT_B8G8R8A8_UNORM,
                                                  VK_FORMAT_UNDEFINED);
    const VkRenderPass marker_pass =
        CreateRenderPass(device, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_UNDEFINED);
    const VkFramebuffer scene_framebuffer = CreateFramebuffer(device, scene_pass, low, &depth);
    const VkFramebuffer gt_framebuffer = CreateFramebuffer(device, gt_pass, ground_truth, nullptr);
    const VkFramebuffer ui_framebuffer = CreateFramebuffer(device, ui_pass, present, nullptr);
    const VkFramebuffer composite_framebuffer =
        pillarbox_mode ? CreateFramebuffer(device, gt_pass, upscaled, nullptr) : VK_NULL_HANDLE;
    const VkFramebuffer gt_region_framebuffer =
        pillarbox_mode ? CreateFramebuffer(device, gt_pass, gt_region, nullptr) : VK_NULL_HANDLE;
    const VkFramebuffer hud_framebuffer =
        pillarbox_mode ? CreateFramebuffer(device, ui_pass, hud, nullptr) : VK_NULL_HANDLE;

    VkDescriptorSetLayoutBinding upscale_bindings[5]{};
    upscale_bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                           VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    upscale_bindings[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                           VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    upscale_bindings[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                           VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    upscale_bindings[3] = {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,
                           nullptr};
    upscale_bindings[4] = {5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
                           nullptr};
    VkDescriptorSetLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout_info.bindingCount = 5;
    layout_info.pBindings = upscale_bindings;
    VkDescriptorSetLayout upscale_layout = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &upscale_layout);
    const VkDescriptorSetLayoutBinding ui_binding{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                                  VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo ui_layout_info{};
    ui_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ui_layout_info.bindingCount = 1;
    ui_layout_info.pBindings = &ui_binding;
    VkDescriptorSetLayout ui_layout = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &ui_layout_info, nullptr, &ui_layout);

    const VkPushConstantRange scene_push_range{VK_SHADER_STAGE_VERTEX_BIT |
                                                   VK_SHADER_STAGE_FRAGMENT_BIT,
                                               0, 32};
    VkPipelineLayoutCreateInfo pipeline_layout_info{};
    pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeline_layout_info.pushConstantRangeCount = 1;
    pipeline_layout_info.pPushConstantRanges = &scene_push_range;
    VkPipelineLayout scene_layout = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &scene_layout);
    const VkPushConstantRange compute_push_range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    pipeline_layout_info.pPushConstantRanges = &compute_push_range;
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &upscale_layout;
    VkPipelineLayout compute_pipeline_layout = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &compute_pipeline_layout);
    const VkPushConstantRange ui_push_range{VK_SHADER_STAGE_VERTEX_BIT |
                                                VK_SHADER_STAGE_FRAGMENT_BIT,
                                            0, 16};
    pipeline_layout_info.pPushConstantRanges = &ui_push_range;
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &ui_layout;
    VkPipelineLayout ui_pipeline_layout = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &ui_pipeline_layout);

    const VkPipeline scene_pipeline = CreateGraphics(device, scene_layout, scene_pass, scene_vert,
                                                     scene_frag, true);
    const VkPipeline gt_pipeline =
        CreateGraphics(device, scene_layout, gt_pass, scene_vert, scene_frag, false);
    const VkPipeline ui_pipeline =
        CreateGraphics(device, ui_pipeline_layout, ui_pass, ui_vert, ui_frag, false);
    const VkPipeline upscale_pipeline = CreateCompute(device, compute_pipeline_layout,
                                                      upscale_module);
    const VkPipeline composite_pipeline =
        pillarbox_mode
            ? CreateGraphics(device, ui_pipeline_layout, gt_pass, ui_vert, composite_frag, false,
                             static_cast<float>(kRegionX), static_cast<float>(kRegionY),
                             static_cast<float>(kRegionWidth),
                             static_cast<float>(kRegionHeight))
            : VK_NULL_HANDLE;
    const VkPipeline hud_pipeline =
        pillarbox_mode ? CreateGraphics(device, ui_pipeline_layout, ui_pass, ui_vert, ui_frag,
                                        false, 0.0f, 0.0f,
                                        static_cast<float>(kRenderWidth),
                                        static_cast<float>(kRenderHeight))
                       : VK_NULL_HANDLE;
    const VkPipeline gt_region_pipeline =
        pillarbox_mode
            ? CreateGraphics(device, scene_layout, gt_pass, scene_vert, scene_frag, false, 0.0f,
                             0.0f, static_cast<float>(kRegionWidth),
                             static_cast<float>(kRegionHeight))
            : VK_NULL_HANDLE;
    if (scene_pipeline == VK_NULL_HANDLE || gt_pipeline == VK_NULL_HANDLE ||
        ui_pipeline == VK_NULL_HANDLE || upscale_pipeline == VK_NULL_HANDLE ||
        (pillarbox_mode && (composite_pipeline == VK_NULL_HANDLE || hud_pipeline == VK_NULL_HANDLE ||
                            gt_region_pipeline == VK_NULL_HANDLE))) {
        return Fail("pipeline creation", VK_ERROR_INITIALIZATION_FAILED);
    }

    const VkDescriptorPoolSize pool_sizes[3] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
    };
    VkDescriptorPoolCreateInfo descriptor_pool_info{};
    descriptor_pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    descriptor_pool_info.maxSets = 4;
    descriptor_pool_info.poolSizeCount = 3;
    descriptor_pool_info.pPoolSizes = pool_sizes;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &descriptor_pool_info, nullptr, &descriptor_pool);
    const VkDescriptorSetLayout set_layouts[3] = {upscale_layout, ui_layout, ui_layout};
    VkDescriptorSet descriptor_sets[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSetAllocateInfo set_alloc{};
    set_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    set_alloc.descriptorPool = descriptor_pool;
    set_alloc.descriptorSetCount = 3;
    set_alloc.pSetLayouts = set_layouts;
    vkAllocateDescriptorSets(device, &set_alloc, descriptor_sets);

    const VkDescriptorImageInfo color_info{sampler, low.view,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo depth_info{sampler, depth.view,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo history_info{sampler, history.view,
                                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo output_info{VK_NULL_HANDLE, upscaled.view,
                                            VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorBufferInfo camera_info{camera_buffer, 0, camera_size};
    VkWriteDescriptorSet upscale_writes[5]{};
    for (uint32_t i = 0; i < 5; ++i) {
        upscale_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        upscale_writes[i].dstSet = descriptor_sets[0];
        upscale_writes[i].descriptorCount = 1;
    }
    upscale_writes[0].dstBinding = 0;
    upscale_writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    upscale_writes[0].pImageInfo = &color_info;
    upscale_writes[1].dstBinding = 1;
    upscale_writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    // Fallback mode proves the "missing mandatory channel" path: the fallback dispatch keeps the
    // layout slot but binds a colour image there instead of depth.
    upscale_writes[1].pImageInfo = fallback_mode ? &history_info : &depth_info;
    upscale_writes[2].dstBinding = 2;
    upscale_writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    upscale_writes[2].pImageInfo = &history_info;
    upscale_writes[3].dstBinding = 4;
    upscale_writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    upscale_writes[3].pImageInfo = &output_info;
    upscale_writes[4].dstBinding = 5;
    upscale_writes[4].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    upscale_writes[4].pBufferInfo = &camera_info;
    vkUpdateDescriptorSets(device, 5, upscale_writes, 0, nullptr);
    const VkDescriptorImageInfo ui_scene_info{sampler, upscaled.view,
                                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet ui_write{};
    ui_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    ui_write.dstSet = descriptor_sets[1];
    ui_write.dstBinding = 0;
    ui_write.descriptorCount = 1;
    ui_write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    ui_write.pImageInfo = &ui_scene_info;
    vkUpdateDescriptorSets(device, 1, &ui_write, 0, nullptr);
    if (pillarbox_mode) {
        // The composite samples the render-sized scene; the HUD pass reuses this set.
        const VkDescriptorImageInfo composite_scene_info{sampler, low.view,
                                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet composite_write = ui_write;
        composite_write.dstSet = descriptor_sets[2];
        composite_write.pImageInfo = &composite_scene_info;
        vkUpdateDescriptorSets(device, 1, &composite_write, 0, nullptr);
    }

    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    vkCreateFence(device, &fence_info, nullptr, &fence);

    const auto set_camera = [&](float camera_x) {
        float* view = static_cast<float*>(camera_mapped);
        std::memset(camera_mapped, 0, camera_size);
        view[0] = 1.0f;
        view[5] = 1.0f;
        view[10] = 1.0f;
        view[15] = 1.0f;
        view[12] = camera_x; // column-major translation
        float* proj = view + 16;
        const float f = 1.0f / std::tan(0.5f * 1.04719755f);
        proj[0] = f / (static_cast<float>(kRenderWidth) / kRenderHeight);
        proj[5] = f;
        proj[10] = -1.001f;
        proj[11] = -1.0f;
        proj[14] = -0.1001f;
        proj[15] = 0.0f;
    };

    std::vector<unsigned char> staging(static_cast<size_t>(kDisplayWidth) * kDisplayHeight * 16 +
                                       static_cast<size_t>(kRenderWidth) * kRenderHeight * 8);
    const auto read_image = [&](const Image& image, VkImageLayout current, ImageData* out,
                                bool restore_general) {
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
        copy.imageSubresource = {image.format == VK_FORMAT_D32_SFLOAT
                                     ? VK_IMAGE_ASPECT_DEPTH_BIT
                                     : VK_IMAGE_ASPECT_COLOR_BIT,
                                 0, 0, 1};
        copy.imageExtent = {image.width, image.height, 1};
        vkCmdCopyImageToBuffer(command_buffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               buffer, 1, &copy);
        if (restore_general) {
            Barrier(command_buffer, {ImageBarrier(image.image, image.format,
                                                  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                  VK_IMAGE_LAYOUT_GENERAL)});
        }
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
    std::vector<float> pan_motion_x;
    double motion_max = 0.0;
    double reactive_max = 0.0;
    bool hud_ok = false;
    bool bars_ok = false;
    ImageData region_truth;
    float marker_value = 0.0f;
    // Two frames in backend mode: the first frame starts the sequence (motion is zero by
    // definition), the second one carries the camera jump, so the motion channel the bridge sees
    // is genuinely nonzero.
    const uint32_t frames = fallback_mode ? 1u : (mode == "e2e" ? 4u : 3u);
    for (uint32_t frame = 0; frame < frames; ++frame) {
        // Frame 2 jumps (cut), frame 3 keeps the camera, the last frame pans a little (no cut):
        // the scene only moves with the camera, the character's own animation is held.
        const bool pan_frame = (mode == "e2e" && frame == 3) || (backend_mode && frame == 2);
        const float time = 0.4f + 0.1f * static_cast<float>(pan_frame ? frame - 1 : frame);
        const float pan_bg_uv = pan_frame ? PanShiftPx(0.8f) / kRenderWidth : 0.0f;
        const float pan_character_uv = pan_frame ? PanShiftPx(0.35f) / kRenderWidth : 0.0f;
        set_camera(frame == 0 ? 0.0f : (pan_frame ? 5.0f + kPanViewDx : 5.0f));
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(command_buffer, &begin);
        if (frame == 0) {
            // One-time clear of the unused game history, then SHADER_READ_ONLY. Keeping it in the
            // first recorded frame (instead of a separate submit) preserves the capture window:
            // the second frame is the jump that must carry CAMERA_CUT.
            Barrier(command_buffer,
                    {ImageBarrier(history.image, history.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)});
            const VkClearColorValue clear{{0.0f, 0.0f, 0.0f, 1.0f}};
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(command_buffer, history.image,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1, &range);
            Barrier(command_buffer,
                    {ImageBarrier(history.image, history.format,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
        }
        // Low-res scene.
        Barrier(command_buffer,
                {ImageBarrier(low.image, low.format, VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                 ImageBarrier(depth.image, depth.format, VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)});
        {
            VkRenderPassBeginInfo pass_begin{};
            pass_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            pass_begin.renderPass = scene_pass;
            pass_begin.framebuffer = scene_framebuffer;
            pass_begin.renderArea = {{0, 0}, {kRenderWidth, kRenderHeight}};
            const VkClearValue clears[2] = {{{0.0f, 0.0f, 0.0f, 1.0f}}, {1.0f, 0}};
            pass_begin.clearValueCount = 2;
            pass_begin.pClearValues = clears;
            vkCmdBeginRenderPass(command_buffer, &pass_begin, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pipeline);
            // 2x2 supersampling: a game's low-res render is band-limited (MSAA/TAA), so the
            // reconstruction-vs-bilinear comparison measures filtering, not irrecoverable aliasing.
            const float push[8] = {time, 2.0f, static_cast<float>(kRenderWidth),
                                   static_cast<float>(kRenderHeight), pan_bg_uv,
                                   pan_character_uv, 0.0f, 0.0f};
            vkCmdPushConstants(command_buffer, scene_layout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(push), push);
            vkCmdDraw(command_buffer, 3, 1, 0, 0);
            vkCmdEndRenderPass(command_buffer);
        }
        if (pillarbox_mode) {
            Barrier(command_buffer,
                    {ImageBarrier(low.image, low.format,
                                  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                     ImageBarrier(depth.image, depth.format,
                                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                     ImageBarrier(upscaled.image, upscaled.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                     ImageBarrier(hud.image, hud.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
            // HUD at the render resolution, before the composite: the layer must not treat it as
            // the native display HUD and veto the insertion.
            {
                VkRenderPassBeginInfo pass_begin{};
                pass_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                pass_begin.renderPass = ui_pass;
                pass_begin.framebuffer = hud_framebuffer;
                pass_begin.renderArea = {{0, 0}, {kRenderWidth, kRenderHeight}};
                const VkClearValue clear{{{0.0f, 0.0f, 0.0f, 0.0f}}};
                pass_begin.clearValueCount = 1;
                pass_begin.pClearValues = &clear;
                vkCmdBeginRenderPass(command_buffer, &pass_begin, VK_SUBPASS_CONTENTS_INLINE);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, hud_pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        ui_pipeline_layout, 0, 1, &descriptor_sets[2], 0,
                                        nullptr);
                const float hud_push[4] = {kHudX, kHudY, kHudW, kHudH};
                vkCmdPushConstants(command_buffer, ui_pipeline_layout,
                                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                   sizeof(hud_push), hud_push);
                vkCmdDraw(command_buffer, 3, 1, 0, 0);
                vkCmdEndRenderPass(command_buffer);
            }
            // Graphics composite: clears the whole 640x360 target and draws the scene through a
            // 480x270 viewport at x=80. The layer turns this first draw into a deferred upscaler
            // dispatch covering only the viewport, so the bars stay black.
            {
                VkRenderPassBeginInfo pass_begin{};
                pass_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                pass_begin.renderPass = gt_pass;
                pass_begin.framebuffer = composite_framebuffer;
                pass_begin.renderArea = {{0, 0}, {kDisplayWidth, kDisplayHeight}};
                const VkClearValue clear{{{0.0f, 0.0f, 0.0f, 1.0f}}};
                pass_begin.clearValueCount = 1;
                pass_begin.pClearValues = &clear;
                vkCmdBeginRenderPass(command_buffer, &pass_begin, VK_SUBPASS_CONTENTS_INLINE);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  composite_pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        ui_pipeline_layout, 0, 1, &descriptor_sets[2], 0,
                                        nullptr);
                vkCmdDraw(command_buffer, 3, 1, 0, 0);
                vkCmdEndRenderPass(command_buffer);
            }
            // Ground truth of the region: the same scene rendered directly at 480x270.
            Barrier(command_buffer,
                    {ImageBarrier(gt_region.image, gt_region.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
            {
                VkRenderPassBeginInfo pass_begin{};
                pass_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                pass_begin.renderPass = gt_pass;
                pass_begin.framebuffer = gt_region_framebuffer;
                pass_begin.renderArea = {{0, 0}, {kRegionWidth, kRegionHeight}};
                const VkClearValue clear{{{0.0f, 0.0f, 0.0f, 1.0f}}};
                pass_begin.clearValueCount = 1;
                pass_begin.pClearValues = &clear;
                vkCmdBeginRenderPass(command_buffer, &pass_begin, VK_SUBPASS_CONTENTS_INLINE);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  gt_region_pipeline);
                const float push[8] = {time, 1.0f, static_cast<float>(kRegionWidth),
                                       static_cast<float>(kRegionHeight), pan_bg_uv,
                                       pan_character_uv, 0.0f, 0.0f};
                vkCmdPushConstants(command_buffer, scene_layout,
                                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                   sizeof(push), push);
                vkCmdDraw(command_buffer, 3, 1, 0, 0);
                vkCmdEndRenderPass(command_buffer);
            }
        }
        if (!pillarbox_mode) {
            Barrier(command_buffer,
                    {ImageBarrier(low.image, low.format,
                                  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                     ImageBarrier(depth.image, depth.format,
                                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                     ImageBarrier(upscaled.image, upscaled.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                  VK_IMAGE_LAYOUT_GENERAL),
                     ImageBarrier(marker.image, marker.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                  VK_IMAGE_LAYOUT_GENERAL)});
        }
        if (!pillarbox_mode) {
            const VkDescriptorSet set = descriptor_sets[0];
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                              upscale_pipeline);
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    compute_pipeline_layout, 0, 1, &set, 0, nullptr);
            const float push[4] = {static_cast<float>(kRenderWidth),
                                   static_cast<float>(kRenderHeight), time, 0.0f};
            vkCmdPushConstants(command_buffer, compute_pipeline_layout,
                               VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
            vkCmdDispatch(command_buffer, (kDisplayWidth + 7) / 8, (kDisplayHeight + 7) / 8, 1);
        Barrier(command_buffer,
                {ImageBarrier(upscaled.image, upscaled.format, VK_IMAGE_LAYOUT_GENERAL,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
        {
            VkRenderPassBeginInfo pass_begin{};
            pass_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            pass_begin.renderPass = ui_pass;
            pass_begin.framebuffer = ui_framebuffer;
            pass_begin.renderArea = {{0, 0}, {kDisplayWidth, kDisplayHeight}};
            const VkClearValue clear{{{0.0f, 0.0f, 0.0f, 1.0f}}};
            pass_begin.clearValueCount = 1;
            pass_begin.pClearValues = &clear;
            vkCmdBeginRenderPass(command_buffer, &pass_begin, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipeline);
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    ui_pipeline_layout, 0, 1, &descriptor_sets[1], 0, nullptr);
            const float hud[4] = {kHudX, kHudY, kHudW, kHudH};
            vkCmdPushConstants(command_buffer, ui_pipeline_layout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(hud), hud);
            vkCmdDraw(command_buffer, 3, 1, 0, 0);
            vkCmdEndRenderPass(command_buffer);
        }
        // Ground truth at display resolution (same shader, not an insertion point).
        Barrier(command_buffer,
                {ImageBarrier(ground_truth.image, ground_truth.format,
                              VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});
        {
            VkRenderPassBeginInfo pass_begin{};
            pass_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            pass_begin.renderPass = gt_pass;
            pass_begin.framebuffer = gt_framebuffer;
            pass_begin.renderArea = {{0, 0}, {kDisplayWidth, kDisplayHeight}};
            const VkClearValue clear{{{0.0f, 0.0f, 0.0f, 1.0f}}};
            pass_begin.clearValueCount = 1;
            pass_begin.pClearValues = &clear;
            vkCmdBeginRenderPass(command_buffer, &pass_begin, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, gt_pipeline);
            const float push[8] = {time, 1.0f, static_cast<float>(kDisplayWidth),
                                   static_cast<float>(kDisplayHeight), pan_bg_uv,
                                   pan_character_uv, 0.0f, 0.0f};
            vkCmdPushConstants(command_buffer, scene_layout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof(push), push);
            vkCmdDraw(command_buffer, 3, 1, 0, 0);
            vkCmdEndRenderPass(command_buffer);
        }
        } // !pillarbox_mode
        vkEndCommandBuffer(command_buffer);
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command_buffer;
        vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        vkResetCommandBuffer(command_buffer, 0);

        ImageData plugin_image;
        ImageData truth_image;
        ImageData low_image;
        ImageData present_image;
        if (pillarbox_mode) {
            read_image(upscaled, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, &plugin_image, true);
            read_image(gt_region, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, &region_truth,
                       false);
            read_image(low, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, &low_image, false);
            const ImageData bilinear_region = Bilinear(low_image, kRegionWidth, kRegionHeight);
            plugin_psnr[frame] = PsnrRegion(plugin_image, kRegionX, kRegionY, region_truth);
            bilinear_psnr[frame] = Psnr(bilinear_region, region_truth);
            // Everything the composite's clear left outside the 480x270 viewport must stay black:
            // a full-target dispatch would smear the upscaled scene into the pillarbox bars.
            bars_ok = true;
            for (uint32_t row = 0; row < plugin_image.height && bars_ok; ++row) {
                for (uint32_t column = 0; column < plugin_image.width; ++column) {
                    if (column >= kRegionX && column < kRegionX + kRegionWidth) {
                        continue;
                    }
                    const size_t offset =
                        (static_cast<size_t>(row) * plugin_image.width + column) * 4;
                    if (offset + 2 < plugin_image.rgba.size() &&
                        (plugin_image.rgba[offset] != 0.0f ||
                         plugin_image.rgba[offset + 1] != 0.0f ||
                         plugin_image.rgba[offset + 2] != 0.0f)) {
                        bars_ok = false;
                        break;
                    }
                }
            }
            continue;
        }
        read_image(upscaled, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, &plugin_image,
                   fallback_mode ? false : true);
        read_image(ground_truth, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, &truth_image, false);
        read_image(low, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, &low_image, false);
        read_image(present, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, &present_image, false);
        if (fallback_mode) {
            // Centre pixel of the marker image must show the native 7.0.
            if (plugin_image.rgba.size() >= 4) {
                marker_value = plugin_image.rgba[(plugin_image.height / 2 * plugin_image.width +
                                                  plugin_image.width / 2) *
                                                     4];
            }
            break;
        }
        const ImageData bilinear = Bilinear(low_image, kDisplayWidth, kDisplayHeight);
        plugin_psnr[frame] = Psnr(plugin_image, truth_image);
        bilinear_psnr[frame] = Psnr(bilinear, truth_image);
        if (const char* dump = std::getenv("BINE_TEST_DUMP")) {
            const auto write_raw = [&](const ImageData& image, const std::string& path) {
                std::ofstream out(path, std::ios::binary);
                const uint32_t header[2] = {image.width, image.height};
                out.write(reinterpret_cast<const char*>(header), sizeof(header));
                out.write(reinterpret_cast<const char*>(image.rgba.data()),
                          static_cast<std::streamsize>(image.rgba.size() * sizeof(float)));
            };
            write_raw(plugin_image, std::string(dump) + "/plugin" + std::to_string(frame) + ".raw");
            write_raw(truth_image, std::string(dump) + "/truth" + std::to_string(frame) + ".raw");
            write_raw(low_image, std::string(dump) + "/low" + std::to_string(frame) + ".raw");
        }
        if (mode == "backend") {
            for (size_t i = 0; i + 3 < plugin_image.rgba.size(); i += 4) {
                if (pan_frame) {
                    pan_motion_x.push_back(plugin_image.rgba[i]);
                }
                motion_max = std::max<double>(motion_max, std::fabs(plugin_image.rgba[i]));
                motion_max = std::max<double>(motion_max, std::fabs(plugin_image.rgba[i + 1]));
                reactive_max = std::max<double>(reactive_max, plugin_image.rgba[i + 2]);
            }
        }
        const uint32_t hud_x = static_cast<uint32_t>((kHudX + kHudW * 0.5f) * kDisplayWidth);
        const uint32_t hud_y =
            static_cast<uint32_t>((kHudY + kHudH * 0.5f) * kDisplayHeight);
        const size_t offset = (static_cast<size_t>(hud_y) * kDisplayWidth + hud_x) * 4;
        if (present_image.bytes.size() >= offset + 4) {
            const unsigned char* pixel = present_image.bytes.data() + offset;
            hud_ok = pixel[0] == 0 && pixel[1] == 0 && pixel[2] == 255 && pixel[3] == 255;
        }
    }

    if (fallback_mode) {
        std::printf("fallback marker=%.3f\n", marker_value);
    } else if (pillarbox_mode) {
        std::printf("pillarbox frame1: plugin_psnr=%.3f bilinear_psnr=%.3f bars=%s "
                    "region=%u,%u,%ux%u\n",
                    plugin_psnr[0], bilinear_psnr[0], bars_ok ? "ok" : "bad", kRegionX, kRegionY,
                    kRegionWidth, kRegionHeight);
    } else {
        std::printf("%s frame1: plugin_psnr=%.3f bilinear_psnr=%.3f hud=%s\n", mode.c_str(),
                    plugin_psnr[0], bilinear_psnr[0], hud_ok ? "ok" : "bad");
        if (mode == "e2e") {
            std::printf("e2e frame2 camera-cut: plugin_psnr=%.3f bilinear_psnr=%.3f\n",
                        plugin_psnr[1], bilinear_psnr[1]);
            std::printf("e2e frame3 stable: plugin_psnr=%.3f bilinear_psnr=%.3f\n",
                        plugin_psnr[2], bilinear_psnr[2]);
            std::printf("e2e frame4 pan: plugin_psnr=%.3f bilinear_psnr=%.3f\n", plugin_psnr[3],
                        bilinear_psnr[3]);
        }
        if (backend_mode) {
            std::printf("backend motion_max=%.3f reactive_max=%.3f hud=%s\n", motion_max,
                        reactive_max, hud_ok ? "ok" : "bad");
            // The median over the whole frame is the background (the character covers < 30 %).
            float median = 0.0f;
            if (!pan_motion_x.empty()) {
                auto middle = pan_motion_x.begin() + static_cast<long>(pan_motion_x.size() / 2);
                std::nth_element(pan_motion_x.begin(), middle, pan_motion_x.end());
                median = *middle;
            }
            std::printf("backend pan: motion_x_median=%.3f expected=%.3f\n", median,
                        PanShiftPx(0.8f));
        }
    }

    vkDeviceWaitIdle(device);
    vkDestroySampler(device, sampler, nullptr);
    DestroyImage(device, &low);
    DestroyImage(device, &depth);
    DestroyImage(device, &history);
    if (pillarbox_mode) {
        DestroyImage(device, &gt_region);
        DestroyImage(device, &hud);
    }
    DestroyImage(device, &upscaled);
    DestroyImage(device, &ground_truth);
    DestroyImage(device, &present);
    DestroyImage(device, &marker);
    vkDestroyBuffer(device, camera_buffer, nullptr);
    vkFreeMemory(device, camera_memory, nullptr);
    vkDestroyFence(device, fence, nullptr);
    vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(device, upscale_layout, nullptr);
    vkDestroyDescriptorSetLayout(device, ui_layout, nullptr);
    vkDestroyPipelineLayout(device, scene_layout, nullptr);
    vkDestroyPipelineLayout(device, compute_pipeline_layout, nullptr);
    vkDestroyPipelineLayout(device, ui_pipeline_layout, nullptr);
    vkDestroyPipeline(device, scene_pipeline, nullptr);
    vkDestroyPipeline(device, gt_pipeline, nullptr);
    vkDestroyPipeline(device, ui_pipeline, nullptr);
    vkDestroyPipeline(device, upscale_pipeline, nullptr);
    if (pillarbox_mode) {
        vkDestroyPipeline(device, composite_pipeline, nullptr);
        vkDestroyPipeline(device, hud_pipeline, nullptr);
        vkDestroyPipeline(device, gt_region_pipeline, nullptr);
    }
    vkDestroyFramebuffer(device, scene_framebuffer, nullptr);
    vkDestroyFramebuffer(device, gt_framebuffer, nullptr);
    vkDestroyFramebuffer(device, ui_framebuffer, nullptr);
    if (pillarbox_mode) {
        vkDestroyFramebuffer(device, composite_framebuffer, nullptr);
        vkDestroyFramebuffer(device, gt_region_framebuffer, nullptr);
        vkDestroyFramebuffer(device, hud_framebuffer, nullptr);
    }
    vkDestroyRenderPass(device, scene_pass, nullptr);
    vkDestroyRenderPass(device, gt_pass, nullptr);
    vkDestroyRenderPass(device, ui_pass, nullptr);
    vkDestroyRenderPass(device, marker_pass, nullptr);
    vkDestroyCommandPool(device, command_pool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}
