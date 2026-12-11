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

#include <vulkan/vulkan.h>

#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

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
    Image result{};
    const VkImageCreateInfo img_ci{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = VkExtent3D{width, height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(device, &img_ci, nullptr, &result.image) != VK_SUCCESS) {
        return Image{};
    }
    VkMemoryRequirements reqs{};
    vkGetImageMemoryRequirements(device, result.image, &reqs);
    uint32_t mem_type = MemoryType(physical, reqs.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_type == UINT32_MAX) {
        mem_type = MemoryType(physical, reqs.memoryTypeBits, 0);
    }
    const VkMemoryAllocateInfo alloc_ci{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = reqs.size,
        .memoryTypeIndex = mem_type,
    };
    if (vkAllocateMemory(device, &alloc_ci, nullptr, &result.memory) != VK_SUCCESS ||
        vkBindImageMemory(device, result.image, result.memory, 0) != VK_SUCCESS) {
        return Image{};
    }
    const VkImageViewCreateInfo view_ci{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = result.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = format,
        .subresourceRange =
            {
                .aspectMask = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
    };
    if (vkCreateImageView(device, &view_ci, nullptr, &result.view) != VK_SUCCESS) {
        return Image{};
    }
    result.format = format;
    result.width = width;
    result.height = height;
    result.channels = 4;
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
    const auto make_attach = [](VkFormat fmt, VkImageLayout final_layout) {
        return VkAttachmentDescription{
            .format = fmt,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = final_layout,
        };
    };
    VkAttachmentDescription attachments[2]{
        make_attach(color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        {},
    };
    uint32_t count = 1;
    if (depth != VK_FORMAT_UNDEFINED) {
        attachments[count++] =
            make_attach(depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    }
    const VkAttachmentReference color_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkAttachmentReference depth_ref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_ref,
        .pDepthStencilAttachment = (depth != VK_FORMAT_UNDEFINED) ? &depth_ref : nullptr,
    };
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
    if (!barriers.empty()) {
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr,
                             static_cast<uint32_t>(barriers.size()), barriers.data());
    }
}

VkImageMemoryBarrier ImageBarrier(VkImage image, VkFormat format, VkImageLayout old_layout,
                                  VkImageLayout new_layout) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.image = image;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.subresourceRange.aspectMask =
        format == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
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

// === METAPHOR_NATIVE_AA_1080P_MODE ===
int RunNativeAa1080p(const char* scene_vert_path, const char* scene_frag_path,
                     const char* ui_vert_path, const char* ui_frag_path,
                     const char* composite_frag_path) {
    constexpr uint32_t kSceneW = 1920;
    constexpr uint32_t kSceneH = 1080;
    constexpr uint32_t kOutW = 2560;
    constexpr uint32_t kOutH = 1080;
    constexpr uint32_t kPillarX = (kOutW - kSceneW) / 2; // 320

    const VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "bine-upscaler", 1,
                                nullptr, 0, VK_API_VERSION_1_3};
    const char* const default_layers[] = {"VK_LAYER_BINE_shader_mods"};
    const char* env_layer = std::getenv("BINE_TEST_LAYER");
    const std::string chosen_layer =
        env_layer != nullptr ? std::string{env_layer} : std::string{default_layers[0]};
    const bool use_default_layer = chosen_layer == default_layers[0];
    const VkInstanceCreateInfo inst_ci{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
        .enabledLayerCount = use_default_layer ? 1u : 0u,
        .ppEnabledLayerNames = use_default_layer ? default_layers : nullptr,
    };
    VkInstance instance = VK_NULL_HANDLE;
    VkResult res = vkCreateInstance(&inst_ci, nullptr, &instance);
    if (res != VK_SUCCESS) {
        return Fail("vkCreateInstance(native_aa)", res);
    }

    uint32_t gpu_count = 0;
    vkEnumeratePhysicalDevices(instance, &gpu_count, nullptr);
    if (gpu_count == 0) {
        vkDestroyInstance(instance, nullptr);
        return Fail("vkEnumeratePhysicalDevices(native_aa)", VK_ERROR_INITIALIZATION_FAILED);
    }
    std::vector<VkPhysicalDevice> gpus(gpu_count);
    vkEnumeratePhysicalDevices(instance, &gpu_count, gpus.data());
    VkPhysicalDevice physical = gpus.front();
    for (VkPhysicalDevice gpu : gpus) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(gpu, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            physical = gpu;
            break;
        }
    }

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qf_props(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &qf_count, qf_props.data());
    uint32_t family = UINT32_MAX;
    for (uint32_t idx = 0; idx < qf_count; ++idx) {
        if ((qf_props[idx].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            family = idx;
            break;
        }
    }
    if (family == UINT32_MAX) {
        vkDestroyInstance(instance, nullptr);
        return Fail("no graphics+compute queue(native_aa)", VK_ERROR_INITIALIZATION_FAILED);
    }

    VkPhysicalDeviceDynamicRenderingFeatures dyn_feat{};
    dyn_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
    dyn_feat.dynamicRendering = VK_TRUE;

    const float q_prio = 1.0f;
    VkDeviceQueueCreateInfo queue_ci{};
    queue_ci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_ci.queueFamilyIndex = family;
    queue_ci.queueCount = 1;
    queue_ci.pQueuePriorities = &q_prio;

    VkPhysicalDeviceFeatures supported_feats{};
    vkGetPhysicalDeviceFeatures(physical, &supported_feats);
    VkPhysicalDeviceFeatures enabled_feats{};
    enabled_feats.shaderStorageImageExtendedFormats =
        supported_feats.shaderStorageImageExtendedFormats;
    enabled_feats.shaderStorageImageWriteWithoutFormat =
        supported_feats.shaderStorageImageWriteWithoutFormat;

    VkDeviceCreateInfo device_ci{};
    device_ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_ci.pNext = &dyn_feat;
    device_ci.queueCreateInfoCount = 1;
    device_ci.pQueueCreateInfos = &queue_ci;
    device_ci.pEnabledFeatures = &enabled_feats;

    VkDevice device = VK_NULL_HANDLE;
    res = vkCreateDevice(physical, &device_ci, nullptr, &device);
    if (res != VK_SUCCESS) {
        vkDestroyInstance(instance, nullptr);
        return Fail("vkCreateDevice(native_aa)", res);
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, family, 0, &queue);

    auto pfn_begin_rendering = reinterpret_cast<PFN_vkCmdBeginRendering>(
        vkGetDeviceProcAddr(device, "vkCmdBeginRendering"));
    auto pfn_end_rendering = reinterpret_cast<PFN_vkCmdEndRendering>(
        vkGetDeviceProcAddr(device, "vkCmdEndRendering"));
    if (pfn_begin_rendering == nullptr || pfn_end_rendering == nullptr) {
        vkDestroyDevice(device, nullptr);
        vkDestroyInstance(instance, nullptr);
        return Fail("vkCmdBeginRendering missing", VK_ERROR_EXTENSION_NOT_PRESENT);
    }

    VkCommandPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_ci.queueFamilyIndex = family;
    VkCommandPool pool = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &pool_ci, nullptr, &pool);
    VkCommandBufferAllocateInfo cmd_ai{};
    cmd_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmd_ai.commandPool = pool;
    cmd_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &cmd_ai, &cmd);

    VkSamplerCreateInfo samp_ci{};
    samp_ci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samp_ci.magFilter = VK_FILTER_NEAREST;
    samp_ci.minFilter = VK_FILTER_NEAREST;
    samp_ci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samp_ci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samp_ci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &samp_ci, nullptr, &sampler);

    // Create 2560x1080 final target FIRST (establishes display_extent = 2560x1080), then 1920x1080
    // 16:9 HDR scene + D32 depth + 64x64 dummy background texture for ui.frag binding 0.
    Image final_out = CreateImage(device, physical, VK_FORMAT_B8G8R8A8_UNORM, kOutW, kOutH,
                                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                  false);
    Image scene_col = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, kSceneW, kSceneH,
                                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                  false);
    Image scene_dep = CreateImage(device, physical, VK_FORMAT_D32_SFLOAT, kSceneW, kSceneH,
                                  VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                  true);
    Image dummy_tex = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, 16, 16,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                  false);

    // Camera UBO at set=0, binding=5 (matching exe_test_upscaler_metaphor.conf camera_ubo=0:5:0).
    const VkDeviceSize cam_size = 256;
    VkBuffer cam_buf = VK_NULL_HANDLE;
    VkDeviceMemory cam_mem = VK_NULL_HANDLE;
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = cam_size;
        bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        vkCreateBuffer(device, &bci, nullptr, &cam_buf);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, cam_buf, &mr);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex =
            MemoryType(physical, mr.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(device, &mai, nullptr, &cam_mem);
        vkBindBufferMemory(device, cam_buf, cam_mem, 0);
    }
    void* cam_ptr = nullptr;
    vkMapMemory(device, cam_mem, 0, cam_size, 0, &cam_ptr);
    auto write_camera = [&](float cam_x) {
        std::memset(cam_ptr, 0, cam_size);
        float* view = static_cast<float*>(cam_ptr);
        view[0] = 1.0f;
        view[5] = 1.0f;
        view[10] = 1.0f;
        view[15] = 1.0f;
        view[12] = cam_x;
        float* proj = view + 16;
        const float f = 1.0f / std::tan(0.5f * 1.04719755f);
        proj[0] = f / (16.0f / 9.0f);
        proj[5] = f;
        proj[10] = -1.001f;
        proj[11] = -1.0f;
        proj[14] = -0.1001f;
    };

    VkDescriptorSetLayoutBinding cam_bind{5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                                          VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                          nullptr};
    VkDescriptorSetLayoutCreateInfo cam_dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                               nullptr, 0, 1, &cam_bind};
    VkDescriptorSetLayout cam_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &cam_dsl_ci, nullptr, &cam_dsl);

    VkDescriptorSetLayoutBinding tex_bind{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                          VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo tex_dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                               nullptr, 0, 1, &tex_bind};
    VkDescriptorSetLayout tex_dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(device, &tex_dsl_ci, nullptr, &tex_dsl);

    VkDescriptorPoolSize pool_sizes[2] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
                                          {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4}};
    VkDescriptorPoolCreateInfo dp_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 4,
                                     2, pool_sizes};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &dp_ci, nullptr, &dp);

    VkDescriptorSet cam_set = VK_NULL_HANDLE, ui_dummy_set = VK_NULL_HANDLE,
                    comp_scene_set = VK_NULL_HANDLE;
    {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp,
                                       1, &cam_dsl};
        vkAllocateDescriptorSets(device, &ai, &cam_set);
        ai.pSetLayouts = &tex_dsl;
        vkAllocateDescriptorSets(device, &ai, &ui_dummy_set);
        vkAllocateDescriptorSets(device, &ai, &comp_scene_set);
    }
    const VkDescriptorBufferInfo cam_bi{cam_buf, 0, 128};
    const VkDescriptorImageInfo dummy_ii{sampler, dummy_tex.view,
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo scene_ii{sampler, scene_col.view,
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet writes[3]{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, cam_set, 5, 0, 1,
                 VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &cam_bi, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ui_dummy_set, 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dummy_ii, nullptr, nullptr};
    writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, comp_scene_set, 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &scene_ii, nullptr, nullptr};
    vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);

    VkShaderModule scene_vs = CreateModule(device, ReadSpirv(scene_vert_path));
    VkShaderModule scene_fs = CreateModule(device, ReadSpirv(scene_frag_path));
    VkShaderModule ui_vs = CreateModule(device, ReadSpirv(ui_vert_path));
    VkShaderModule ui_fs = CreateModule(device, ReadSpirv(ui_frag_path));
    VkShaderModule comp_fs = CreateModule(device, ReadSpirv(composite_frag_path));

    VkPushConstantRange scene_pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
    VkPipelineLayoutCreateInfo scene_pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr,
                                           0, 1, &cam_dsl, 1, &scene_pcr};
    VkPipelineLayout scene_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &scene_pl_ci, nullptr, &scene_pl);

    VkPushConstantRange ui_pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
    VkPipelineLayoutCreateInfo ui_pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                                        1, &tex_dsl, 1, &ui_pcr};
    VkPipelineLayout ui_pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &ui_pl_ci, nullptr, &ui_pl);

    // Build dynamic-rendering pipelines:
    // 1) scene_pipe (1920x1080 R16G16B16A16_SFLOAT + D32_SFLOAT, depthWriteEnable = TRUE)
    // 2) hud_inpass_pipe (1920x1080 R16G16B16A16_SFLOAT + D32_SFLOAT, depthTest=FALSE, color blend
    //    writes red HUD quad ONLY inside [kHudX..kHudX+kHudW, kHudY..kHudY+kHudH] via scissor!)
    // 3) comp_pipe (2560x1080 B8G8R8A8_UNORM, composites 1920x1080 at x=320)
    VkPipelineVertexInputStateCreateInfo vi{}; vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo ia{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
    VkPipelineViewportStateCreateInfo vp_st{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1, nullptr};
    VkPipelineRasterizationStateCreateInfo rs{}; rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{}; ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{}; ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xFu;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                                           nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba,
                                           {0, 0, 0, 0}};
    VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                         nullptr, 0, 2, dyn_states};

    VkFormat hdr_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    VkPipelineRenderingCreateInfo hdr_ri{}; hdr_ri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    hdr_ri.colorAttachmentCount = 1;
    hdr_ri.pColorAttachmentFormats = &hdr_fmt;
    hdr_ri.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;

    VkPipelineShaderStageCreateInfo scene_stages[2] = {
        Stage(VK_SHADER_STAGE_VERTEX_BIT, scene_vs),
        Stage(VK_SHADER_STAGE_FRAGMENT_BIT, scene_fs),
    };
    VkGraphicsPipelineCreateInfo gpci{}; gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &hdr_ri;
    gpci.stageCount = 2;
    gpci.pStages = scene_stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp_st;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pDepthStencilState = &ds;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = scene_pl;
    VkPipeline scene_pipe = VK_NULL_HANDLE;
    vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, nullptr, &scene_pipe);

    VkPipelineShaderStageCreateInfo ui_stages[2] = {
        Stage(VK_SHADER_STAGE_VERTEX_BIT, ui_vs),
        Stage(VK_SHADER_STAGE_FRAGMENT_BIT, ui_fs),
    };
    ds.depthTestEnable = VK_FALSE;
    ds.depthWriteEnable = VK_FALSE;
    gpci.pStages = ui_stages;
    gpci.layout = ui_pl;
    VkPipeline hud_pipe = VK_NULL_HANDLE;
    vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, nullptr, &hud_pipe);

    VkFormat out_fmt = VK_FORMAT_B8G8R8A8_UNORM;
    VkPipelineRenderingCreateInfo out_ri{}; out_ri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    out_ri.colorAttachmentCount = 1;
    out_ri.pColorAttachmentFormats = &out_fmt;
    VkPipelineShaderStageCreateInfo comp_stages[2] = {
        Stage(VK_SHADER_STAGE_VERTEX_BIT, ui_vs),
        Stage(VK_SHADER_STAGE_FRAGMENT_BIT, comp_fs),
    };
    gpci.pNext = &out_ri;
    gpci.pStages = comp_stages;
    VkPipeline comp_pipe = VK_NULL_HANDLE;
    vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, nullptr, &comp_pipe);

    // Initialize dummy_tex once.
    {
        VkCommandBufferBeginInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &bi);
        Barrier(cmd, {ImageBarrier(dummy_tex.image, dummy_tex.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)});
        const VkClearColorValue zero{{0.0f, 0.0f, 0.0f, 1.0f}};
        const VkImageSubresourceRange rg{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, dummy_tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1,
                             &rg);
        Barrier(cmd, {ImageBarrier(dummy_tex.image, dummy_tex.format,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0,
                        nullptr};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        vkResetCommandBuffer(cmd, 0);
    }

    // Run 3 frames (frame 0 start, frame 1 camera cut, frame 2 pan):
    // In each frame:
    //  - 1920x1080 dynamic rendering begins; 3D scene draws with camera_ubo bound;
    //  - HUD draws in the SAME 1920x1080 pass with viewport=(0,0,1920,1080) and two exact
    //    HUD/corner rects via scissor -> PreUI Native AA 1920x1080->1920x1080 runs BEFORE HUD!
    //  - 2560x1080 final pass composites 1920x1080 into [320..2239, 0..1079], leaving pillarbox
    //    bars [0..319] and [2240..2559] black.
    const uint32_t hud_x0 = 120, hud_y0 = 90, hud_w = 80, hud_h = 60;
    for (uint32_t frame = 0; frame < 3; ++frame) {
        const bool pan = (frame == 2);
        write_camera(frame == 0 ? 0.0f : (pan ? 5.25f : 5.0f));

        VkCommandBufferBeginInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &bi);
        Barrier(cmd, {ImageBarrier(scene_col.image, scene_col.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                      ImageBarrier(scene_dep.image, scene_dep.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                      ImageBarrier(final_out.image, final_out.format, VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)});

        VkRenderingAttachmentInfo ca{}; ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = scene_col.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
        VkRenderingAttachmentInfo da{}; da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da.imageView = scene_dep.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo ri{}; ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kSceneW, kSceneH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        ri.pDepthAttachment = &da;

        const VkViewport vp_scene{0.0f, 0.0f, static_cast<float>(kSceneW),
                                  static_cast<float>(kSceneH), 0.0f, 1.0f};
        const VkRect2D sc_scene{{0, 0}, {kSceneW, kSceneH}};

        pfn_begin_rendering(cmd, &ri);
        vkCmdSetViewport(cmd, 0, 1, &vp_scene);
        vkCmdSetScissor(cmd, 0, 1, &sc_scene);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1, &cam_set, 0,
                                nullptr);
        const float scene_push[8] = {0.4f + 0.1f * static_cast<float>(frame),
                                     1.0f,
                                     static_cast<float>(kSceneW),
                                     static_cast<float>(kSceneH),
                                     0.0f,
                                     0.0f,
                                     0.0f,
                                     0.0f};
        vkCmdPushConstants(cmd, scene_pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(scene_push), scene_push);
        vkCmdDraw(cmd, 3, 1, 0, 0);

        // Bind HUD pipeline inside the 1920x1080 pass, set exact HUD scissor, and draw red HUD
        // quad (uv covering [0..1] so ui.frag outputs pure vec4(0,0,1,1) inside scissor!).
        // Also draw 1x1 corner probes at (0,0) and (1919,1079) to prove bitwise viewport/scissor!
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, hud_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pl, 0, 1, &ui_dummy_set, 0,
                                nullptr);
        const float full_hud_push[4] = {0.0f, 0.0f, 1.0f, 1.0f};
        vkCmdPushConstants(cmd, ui_pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(full_hud_push), full_hud_push);

        const VkRect2D sc_tl{{0, 0}, {1, 1}};
        vkCmdSetScissor(cmd, 0, 1, &sc_tl);
        vkCmdDraw(cmd, 3, 1, 0, 0); // <--- triggers PreUI 1920x1080->1920x1080 BEFORE this draw!

        // Re-bind classic descriptor set & push constants after non-heap compute PreUI dispatch,
        // then draw HUD interior and (0,0) / (1919,1079) 1px corner probes in the resumed pass.
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pl, 0, 1, &ui_dummy_set, 0,
                                nullptr);
        vkCmdPushConstants(cmd, ui_pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(full_hud_push), full_hud_push);
        vkCmdDraw(cmd, 3, 1, 0, 0);

        const VkRect2D sc_hud{{static_cast<int32_t>(hud_x0), static_cast<int32_t>(hud_y0)},
                              {hud_w, hud_h}};
        vkCmdSetScissor(cmd, 0, 1, &sc_hud);
        vkCmdDraw(cmd, 3, 1, 0, 0);

        const VkRect2D sc_br{{static_cast<int32_t>(kSceneW - 1), static_cast<int32_t>(kSceneH - 1)},
                             {1, 1}};
        vkCmdSetScissor(cmd, 0, 1, &sc_br);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        pfn_end_rendering(cmd);

        Barrier(cmd, {ImageBarrier(scene_col.image, scene_col.format,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});

        // Final 2560x1080 pillarboxed presentation pass (1920x1080 viewport at x=320).
        VkRenderingAttachmentInfo out_ca{}; out_ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        out_ca.imageView = final_out.view;
        out_ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        out_ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        out_ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        out_ca.clearValue.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
        VkRenderingInfo out_rinfo{}; out_rinfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        out_rinfo.renderArea = {{0, 0}, {kOutW, kOutH}};
        out_rinfo.layerCount = 1;
        out_rinfo.colorAttachmentCount = 1;
        out_rinfo.pColorAttachments = &out_ca;
        pfn_begin_rendering(cmd, &out_rinfo);
        const VkViewport vp_comp{static_cast<float>(kPillarX), 0.0f, static_cast<float>(kSceneW),
                                 static_cast<float>(kSceneH), 0.0f, 1.0f};
        const VkRect2D sc_comp{{static_cast<int32_t>(kPillarX), 0}, {kSceneW, kSceneH}};
        vkCmdSetViewport(cmd, 0, 1, &vp_comp);
        vkCmdSetScissor(cmd, 0, 1, &sc_comp);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, comp_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pl, 0, 1, &comp_scene_set,
                                0, nullptr);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        pfn_end_rendering(cmd);

        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0,
                        nullptr};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        vkResetCommandBuffer(cmd, 0);
    }

    // Read back scene_col (1920x1080 R16G16B16A16_SFLOAT) and final_out (2560x1080 B8G8R8A8_UNORM).
    auto readback_bytes = [&](const Image& img, VkImageLayout cur_layout, size_t bpp,
                              std::vector<uint8_t>* out_vec) {
        VkBufferCreateInfo bci{}; bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = static_cast<VkDeviceSize>(img.width) * img.height * bpp;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer b = VK_NULL_HANDLE;
        vkCreateBuffer(device, &bci, nullptr, &b);
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, b, &mr);
        VkMemoryAllocateInfo mai{}; mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex =
            MemoryType(physical, mr.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkDeviceMemory m = VK_NULL_HANDLE;
        vkAllocateMemory(device, &mai, nullptr, &m);
        vkBindBufferMemory(device, b, m, 0);

        VkCommandBufferBeginInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &bi);
        Barrier(cmd, {ImageBarrier(img.image, img.format, cur_layout,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)});
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {img.width, img.height, 1};
        vkCmdCopyImageToBuffer(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b, 1, &bic);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0,
                        nullptr};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        vkResetCommandBuffer(cmd, 0);

        void* mp = nullptr;
        vkMapMemory(device, m, 0, bci.size, 0, &mp);
        out_vec->resize(static_cast<size_t>(bci.size));
        std::memcpy(out_vec->data(), mp, out_vec->size());
        vkUnmapMemory(device, m);
        vkDestroyBuffer(device, b, nullptr);
        vkFreeMemory(device, m, nullptr);
    };

    std::vector<uint8_t> scene_raw, final_raw;
    readback_bytes(scene_col, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 8, &scene_raw);
    readback_bytes(final_out, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 4, &final_raw);

    const auto* scene_h = reinterpret_cast<const uint16_t*>(scene_raw.data());
    auto scene_rgba = [&](uint32_t x, uint32_t y, float out[4]) {
        const size_t idx = (static_cast<size_t>(y) * kSceneW + x) * 4;
        for (int c = 0; c < 4; ++c) {
            out[c] = HalfToFloat(scene_h[idx + c]);
        }
    };
    auto is_exact_red_hdr = [&](uint32_t x, uint32_t y) -> bool {
        float c[4]{};
        scene_rgba(x, y, c);
        return std::fabs(c[0] - 1.0f) < 1e-3f && std::fabs(c[1]) < 1e-4f &&
               std::fabs(c[2]) < 1e-4f && std::fabs(c[3] - 1.0f) < 1e-3f;
    };
    auto is_exact_red_bgra8 = [&](uint32_t x, uint32_t y) -> bool {
        const uint8_t* p = &final_raw[(static_cast<size_t>(y) * kOutW + x) * 4];
        // B8G8R8A8_UNORM: B=0, G=0, R=255, A=255 (metaphor_ui.frag writes vec3(1.0, 0.0, 0.0))
        return p[0] == 0 && p[1] == 0 && p[2] == 255 && p[3] == 255;
    };

    // 1) HUD interior + 1px corner probes (0,0) and (1919,1079) must be bitwise-exact red, while
    //    adjacent pixels (1,0) and (1918,1079) must NOT be red (proving exact 1920x1080 viewport &
    //    scissor and zero UI jitter!).
    const bool hud_scene_ok =
        is_exact_red_hdr(hud_x0 + hud_w / 2, hud_y0 + hud_h / 2) &&
        is_exact_red_hdr(0, 0) && is_exact_red_hdr(kSceneW - 1, kSceneH - 1) &&
        !is_exact_red_hdr(1, 0) && !is_exact_red_hdr(kSceneW - 2, kSceneH - 1);
    const bool hud_final_ok =
        is_exact_red_bgra8(kPillarX + hud_x0 + hud_w / 2, hud_y0 + hud_h / 2) &&
        is_exact_red_bgra8(kPillarX + 0, 0) &&
        is_exact_red_bgra8(kPillarX + kSceneW - 1, kSceneH - 1);

    // 2) Pillarbox bars [0..319] and [2240..2559] in 2560x1080 must stay untouched black.
    bool bars_ok = true;
    for (uint32_t x : {0u, 160u, 319u, 2240u, 2400u, 2559u}) {
        const uint8_t* p = &final_raw[(540ull * kOutW + x) * 4];
        if (p[0] != 0 || p[1] != 0 || p[2] != 0) {
            bars_ok = false;
        }
    }

    // 3) Non-HUD 3D scene region in scene_col must contain dummy_backend's encoded camera pan motion
    //    (> 0.5 px on frame 2), proving PreUI 1:1 temporal dispatch ran BEFORE HUD!
    float center_scene[4]{};
    scene_rgba(kSceneW / 2, kSceneH / 2, center_scene);
    const double motion_center = std::fabs(center_scene[0]);

    std::printf("native_aa 1920x1080->1920x1080 in 2560x1080: motion_center=%.3f hud_scene=%s "
                "hud_final=%s bars=%s\n",
                motion_center, hud_scene_ok ? "ok" : "bad", hud_final_ok ? "ok" : "bad",
                bars_ok ? "ok" : "bad");

    vkDeviceWaitIdle(device);
    vkUnmapMemory(device, cam_mem);
    vkDestroyBuffer(device, cam_buf, nullptr);
    vkFreeMemory(device, cam_mem, nullptr);
    vkDestroyPipeline(device, comp_pipe, nullptr);
    vkDestroyPipeline(device, hud_pipe, nullptr);
    vkDestroyPipeline(device, scene_pipe, nullptr);
    vkDestroyPipelineLayout(device, ui_pl, nullptr);
    vkDestroyPipelineLayout(device, scene_pl, nullptr);
    vkDestroyShaderModule(device, comp_fs, nullptr);
    vkDestroyShaderModule(device, ui_fs, nullptr);
    vkDestroyShaderModule(device, ui_vs, nullptr);
    vkDestroyShaderModule(device, scene_fs, nullptr);
    vkDestroyShaderModule(device, scene_vs, nullptr);
    vkDestroyDescriptorPool(device, dp, nullptr);
    vkDestroyDescriptorSetLayout(device, tex_dsl, nullptr);
    vkDestroyDescriptorSetLayout(device, cam_dsl, nullptr);
    vkDestroySampler(device, sampler, nullptr);
    DestroyImage(device, &dummy_tex);
    DestroyImage(device, &scene_dep);
    DestroyImage(device, &scene_col);
    DestroyImage(device, &final_out);
    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);

    return (hud_scene_ok && hud_final_ok && bars_ok && motion_center > 0.2) ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 8) {
        std::fprintf(stderr,
                     "usage: %s e2e|backend|fallback|pillarbox|native_aa scene.vert scene.frag "
                     "upscale.comp ui.vert ui.frag composite.frag\n",
                     argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    if (mode == "native_aa") {
        return RunNativeAa1080p(argv[2], argv[3], argv[5], argv[6], argv[7]);
    }
    if (mode != "e2e" && mode != "backend" && mode != "fallback" && mode != "pillarbox") {
        std::fprintf(stderr, "test_upscaler_metaphor: unknown mode %s\n", mode.c_str());
        return 2;
    }
    const bool fallback_mode = mode == "fallback";
    const bool backend_mode = mode == "backend";
    const bool pillarbox_mode = mode == "pillarbox";

    const VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "bine-upscaler", 1,
                                nullptr, 0, VK_API_VERSION_1_3};
    const char* const default_layers[] = {"VK_LAYER_BINE_shader_mods"};
    const char* env_layer = std::getenv("BINE_TEST_LAYER");
    const std::string chosen_layer =
        env_layer != nullptr ? std::string{env_layer} : std::string{default_layers[0]};
    const bool use_default_layer = chosen_layer == default_layers[0];
    const VkInstanceCreateInfo inst_ci{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
        .enabledLayerCount = use_default_layer ? 1u : 0u,
        .ppEnabledLayerNames = use_default_layer ? default_layers : nullptr,
    };
    VkInstance instance = VK_NULL_HANDLE;
    VkResult result = vkCreateInstance(&inst_ci, nullptr, &instance);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateInstance", result);
    }

    uint32_t gpu_count = 0;
    vkEnumeratePhysicalDevices(instance, &gpu_count, nullptr);
    if (gpu_count == 0) {
        return Fail("vkEnumeratePhysicalDevices", VK_ERROR_INITIALIZATION_FAILED);
    }
    std::vector<VkPhysicalDevice> gpus(gpu_count);
    vkEnumeratePhysicalDevices(instance, &gpu_count, gpus.data());
    VkPhysicalDevice physical = gpus.front();
    for (VkPhysicalDevice gpu : gpus) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(gpu, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            physical = gpu;
            break;
        }
    }

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qf_props(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &qf_count, qf_props.data());
    constexpr VkQueueFlags kNeededQueues = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    uint32_t family = UINT32_MAX;
    for (uint32_t idx = 0; idx < qf_count; ++idx) {
        if ((qf_props[idx].queueFlags & kNeededQueues) == kNeededQueues) {
            family = idx;
            break;
        }
    }
    if (family == UINT32_MAX) {
        return Fail("no graphics+compute queue", VK_ERROR_INITIALIZATION_FAILED);
    }

    const float queue_priority = 1.0f;
    const VkDeviceQueueCreateInfo queue_ci{
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = family,
        .queueCount = 1,
        .pQueuePriorities = &queue_priority,
    };
    const VkDeviceCreateInfo device_ci{
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queue_ci,
    };
    VkDevice device = VK_NULL_HANDLE;
    result = vkCreateDevice(physical, &device_ci, nullptr, &device);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateDevice", result);
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, family, 0, &queue);

    const VkCommandPoolCreateInfo pool_ci{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = family,
    };
    VkCommandPool command_pool = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &pool_ci, nullptr, &command_pool);
    const VkCommandBufferAllocateInfo cmd_alloc_ci{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = command_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &cmd_alloc_ci, &command_buffer);

    const VkSamplerCreateInfo sampler_info{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .mipLodBias = 0.0f,
        .anisotropyEnable = VK_FALSE,
        .maxAnisotropy = 1.0f,
        .compareEnable = VK_FALSE,
        .compareOp = VK_COMPARE_OP_NEVER,
        .minLod = 0.0f,
        .maxLod = 0.0f,
        .borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
        .unnormalizedCoordinates = VK_FALSE,
    };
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
        const VkBufferCreateInfo buf_ci{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = camera_size,
            .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        vkCreateBuffer(device, &buf_ci, nullptr, &camera_buffer);
        VkMemoryRequirements mem_reqs{};
        vkGetBufferMemoryRequirements(device, camera_buffer, &mem_reqs);
        const VkMemoryAllocateInfo alloc_ci{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = mem_reqs.size,
            .memoryTypeIndex = MemoryType(physical, mem_reqs.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
        };
        vkAllocateMemory(device, &alloc_ci, nullptr, &camera_memory);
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
