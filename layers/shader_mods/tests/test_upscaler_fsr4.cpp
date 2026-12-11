// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: MIT
//
// test_upscaler_fsr4: focused Vulkan compute test for libbine_upscaler_fsr4.so
// loaded through libbine_upscaler.so (upscaler_backend=fsr4), directly via
// include/bine/upscaler_backend_abi.h, and end-to-end through VkLayer_bine_shader_mods
// CreateDevice with DXVK-like minimal VkDeviceCreateInfo.
//
// Tests:
//   1. Backend ABI contract check (struct_size, abi_version, READY, name).
//   2. Clean fallback & exact reason string when assets_dir is missing or VkDevice lacks
//      enabled FSR 4 extensions/features.
//   3. Real / synthetic GPU dispatch (0 Vulkan validation VUIDs):
//      - 1286x724 -> 1920x1080 (Quality preset, "1080" tier), 4 frames, ActivePath=="FSR 4"
//      - 960x540  -> 1920x1080 (Performance preset, context switch), 2 frames
//      - 1280x540 -> 2560x1080 (Ultrawide 21:9 Performance 0.50, "2160" tier,
//        VK_FORMAT_B8G8R8A8_UNORM color + VK_FORMAT_D32_SFLOAT_S8_UINT combined depth-stencil,
//        12 frames with fresh VkImageViews per frame > MAX_EXTERNAL_IMAGES=8)
//      - Hot-swap fsr4 -> fsr3 -> fsr4 -> spatial via BineUpscalerSetBackend
//   4. (--layer-mode) vkCreateDevice through VK_LAYER_BINE_shader_mods when the app does NOT
//      request VK_KHR_compute_shader_derivatives / shaderFloat16 / shaderInt8 /
//      shaderIntegerDotProduct / storageImageWriteWithoutFormat (DXVK simulation):
//      - Minimal VkDeviceCreateInfo (pNext=nullptr, pEnabledFeatures=nullptr, 0 exts)
//      - VkPhysicalDeviceFeatures2 + Vulkan12Features + Vulkan13Features (VK_FALSE fields)
//      - ShaderFloat16Int8Features + ShaderIntegerDotProductFeatures (VK_FALSE fields)
//      Verifies byte-for-byte non-mutation of caller structs, 0 VUID under VVL, and live
//      ultrawide 1280x540 -> 2560x1080 FSR 4 dispatch on each layer-created VkDevice.

#define BINE_FRAME_PLUGIN_INCLUDE_VULKAN
#include "bine/frame_plugin.h"
#include "bine/upscaler_backend_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <string>
#include <vector>

#ifndef VK_KHR_compute_shader_derivatives
#define VK_KHR_compute_shader_derivatives 1
#define VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME "VK_KHR_compute_shader_derivatives"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR \
    static_cast<VkStructureType>(1000201000)
typedef struct VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR {
    VkStructureType sType;
    void* pNext;
    VkBool32 computeDerivativeGroupQuads;
    VkBool32 computeDerivativeGroupLinear;
} VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR;
#endif

namespace {

// Matches BineShaderMods::DeviceUpscalerCapBits in layer_state.h.
constexpr uint32_t kDevCapKnown = 1u << 0;

uint16_t FloatToHalf(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ffu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

float HalfToFloat(uint16_t raw) {
    const bool neg = (raw & 0x8000u) != 0;
    const int exp = static_cast<int>((raw >> 10) & 0x1fu);
    const int frac = static_cast<int>(raw & 0x3ffu);
    float mag = 0.0f;
    if (exp == 0) {
        mag = std::ldexp(static_cast<float>(frac), -24);
    } else if (exp == 31) {
        return frac ? 0.0f : (neg ? -65504.0f : 65504.0f);
    } else {
        mag = std::ldexp(static_cast<float>(frac + 1024), exp - 25);
    }
    return neg ? -mag : mag;
}

uint32_t FindMemoryType(VkPhysicalDevice physical, uint32_t bits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mem{};
    vkGetPhysicalDeviceMemoryProperties(physical, &mem);
    for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0u && (mem.memoryTypes[i].propertyFlags & props) == props) {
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
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

Image CreateImage(VkDevice device, VkPhysicalDevice physical, VkFormat format, uint32_t width,
                  uint32_t height, VkImageUsageFlags usage, VkImageAspectFlags view_aspect) {
    Image img{};
    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = format;
    ci.extent = {width, height, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device, &ci, nullptr, &img.image) != VK_SUCCESS) {
        return {};
    }
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device, img.image, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex =
        FindMemoryType(physical, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX ||
        vkAllocateMemory(device, &ai, nullptr, &img.memory) != VK_SUCCESS ||
        vkBindImageMemory(device, img.image, img.memory, 0) != VK_SUCCESS) {
        if (img.image) vkDestroyImage(device, img.image, nullptr);
        if (img.memory) vkFreeMemory(device, img.memory, nullptr);
        return {};
    }
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = img.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {view_aspect, 0, 1, 0, 1};
    if (vkCreateImageView(device, &vi, nullptr, &img.view) != VK_SUCCESS) {
        vkDestroyImage(device, img.image, nullptr);
        vkFreeMemory(device, img.memory, nullptr);
        return {};
    }
    img.format = format;
    img.width = width;
    img.height = height;
    return img;
}

void DestroyImage(VkDevice device, Image* img) {
    if (img->view) vkDestroyImageView(device, img->view, nullptr);
    if (img->image) vkDestroyImage(device, img->image, nullptr);
    if (img->memory) vkFreeMemory(device, img->memory, nullptr);
    *img = {};
}

Buffer CreateStagingBuffer(VkDevice device, VkPhysicalDevice physical, VkDeviceSize size) {
    Buffer buf{};
    VkBufferCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    ci.size = size;
    ci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &ci, nullptr, &buf.buffer) != VK_SUCCESS) {
        return {};
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, buf.buffer, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = FindMemoryType(
        physical, req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX ||
        vkAllocateMemory(device, &ai, nullptr, &buf.memory) != VK_SUCCESS ||
        vkBindBufferMemory(device, buf.buffer, buf.memory, 0) != VK_SUCCESS ||
        vkMapMemory(device, buf.memory, 0, size, 0, &buf.mapped) != VK_SUCCESS) {
        return {};
    }
    buf.size = size;
    return buf;
}

void DestroyBuffer(VkDevice device, Buffer* buf) {
    if (buf->mapped) vkUnmapMemory(device, buf->memory);
    if (buf->buffer) vkDestroyBuffer(device, buf->buffer, nullptr);
    if (buf->memory) vkFreeMemory(device, buf->memory, nullptr);
    *buf = {};
}

void BarrierImage(VkCommandBuffer cmd, VkImage img, VkImageAspectFlags aspect,
                  VkImageLayout old_l, VkImageLayout new_l,
                  VkAccessFlags src_a, VkAccessFlags dst_a,
                  VkPipelineStageFlags src_s, VkPipelineStageFlags dst_s) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = src_a;
    b.dstAccessMask = dst_a;
    b.oldLayout = old_l;
    b.newLayout = new_l;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {aspect, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, src_s, dst_s, 0, 0, nullptr, 0, nullptr, 1, &b);
}

void HostLog(void* /*user_data*/, int /*level*/, const char* message) {
    if (message != nullptr) {
        std::fprintf(stderr, "  [plugin] %s\n", message);
    }
}

BineFrameImage ToFrameImg(const Image& img, VkImageLayout layout) {
    BineFrameImage out;
    bine_frame_image_init(&out);
    out.image = img.image;
    out.view = img.view;
    out.format = img.format;
    out.width = img.width;
    out.height = img.height;
    out.layout_before = layout;
    out.layout_after = layout;
    out.quality = BINE_CHANNEL_QUALITY_EXACT;
    return out;
}

std::string FindRealAssetsDir() {
    if (const char* env = std::getenv("BINE_FSR4_ASSETS_DIR"); env != nullptr && env[0] != '\0') {
        if (std::filesystem::is_regular_file(std::filesystem::path(env) / "rcas.spv")) {
            return env;
        }
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        auto p = std::filesystem::path(home) / ".local" / "share" / "bine" / "fsr4_shaders";
        if (std::filesystem::is_regular_file(p / "rcas.spv")) {
            return p.string();
        }
    }
    return {};
}

std::string FindTestAssetsDir(bool* is_mock) {
    *is_mock = false;
    const std::string real_dir = FindRealAssetsDir();
    if (!real_dir.empty()) {
        return real_dir;
    }
    if (const char* mock = std::getenv("BINE_TEST_MOCK_FSR4_ASSETS");
        mock != nullptr && mock[0] != '\0' &&
        std::filesystem::is_regular_file(std::filesystem::path(mock) / "rcas.spv")) {
        *is_mock = true;
        return mock;
    }
    return {};
}

VkFormat PickDepthStencilFormat(VkPhysicalDevice physical) {
    const VkFormat candidates[] = {
        VK_FORMAT_D32_SFLOAT_S8_UINT,
        VK_FORMAT_D24_UNORM_S8_UINT,
        VK_FORMAT_D32_SFLOAT,
    };
    for (VkFormat fmt : candidates) {
        VkFormatProperties props{};
        vkGetPhysicalDeviceFormatProperties(physical, fmt, &props);
        const VkFormatFeatureFlags req =
            VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        if ((props.optimalTilingFeatures & req) == req) {
            return fmt;
        }
    }
    return VK_FORMAT_D32_SFLOAT;
}

VkImageAspectFlags FullAspectForDepth(VkFormat fmt) {
    if (fmt == VK_FORMAT_D32_SFLOAT_S8_UINT || fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
        return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    return VK_IMAGE_ASPECT_DEPTH_BIT;
}

bool VerifyOutputPixels(const std::vector<float>& rgba, const char* label) {
    if (rgba.empty()) {
        std::fprintf(stderr, "FAIL: empty output in %s\n", label);
        return false;
    }
    double sum = 0.0;
    float min_v = 1e9f;
    float max_v = -1e9f;
    for (size_t i = 0; i < rgba.size(); i += 4) {
        const float lum = 0.2126f * rgba[i] + 0.7152f * rgba[i + 1] + 0.0722f * rgba[i + 2];
        if (!std::isfinite(lum)) {
            std::fprintf(stderr, "FAIL: non-finite pixel in %s\n", label);
            return false;
        }
        sum += lum;
        min_v = std::min(min_v, lum);
        max_v = std::max(max_v, lum);
    }
    const double mean = sum / (rgba.size() / 4.0);
    if (mean <= 0.01 || (max_v - min_v) <= 0.05f) {
        std::fprintf(stderr, "FAIL: degenerate output in %s (mean=%.4f min=%.4f max=%.4f)\n",
                     label, mean, min_v, max_v);
        return false;
    }
    std::printf("PASS: %s (mean=%.3f range=[%.3f, %.3f])\n", label, mean, min_v, max_v);
    return true;
}

bool RunSingleDispatch(const BineFramePluginVtable* vtable, void* ctx, VkDevice device,
                       VkPhysicalDevice physical, VkQueue queue, VkCommandBuffer cmd,
                       uint32_t rw, uint32_t rh, uint32_t dw, uint32_t dh,
                       VkFormat color_fmt, VkFormat depth_fmt, bool reset,
                       std::vector<float>* out_rgba) {
    const bool is_real_depth =
        depth_fmt == VK_FORMAT_D32_SFLOAT || depth_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT ||
        depth_fmt == VK_FORMAT_D24_UNORM_S8_UINT || depth_fmt == VK_FORMAT_D16_UNORM;
    const VkImageAspectFlags depth_view_aspect =
        is_real_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    const VkImageAspectFlags depth_barrier_aspect =
        is_real_depth ? FullAspectForDepth(depth_fmt)
                      : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT);
    const VkImageUsageFlags depth_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
        (is_real_depth ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)
                       : VkImageUsageFlags{0});

    Image color = CreateImage(device, physical, color_fmt, rw, rh,
                              VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                              VK_IMAGE_ASPECT_COLOR_BIT);
    Image depth = CreateImage(device, physical, depth_fmt, rw, rh, depth_usage, depth_view_aspect);
    Image motion = CreateImage(device, physical, VK_FORMAT_R16G16_SFLOAT, rw, rh,
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               VK_IMAGE_ASPECT_COLOR_BIT);
    Image output = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, dw, dh,
                               VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                               VK_IMAGE_ASPECT_COLOR_BIT);
    if (!color.view || !depth.view || !motion.view || !output.view) {
        DestroyImage(device, &color);
        DestroyImage(device, &depth);
        DestroyImage(device, &motion);
        DestroyImage(device, &output);
        return false;
    }

    const bool bgra8 = color_fmt == VK_FORMAT_B8G8R8A8_UNORM ||
                       color_fmt == VK_FORMAT_R8G8B8A8_UNORM;
    const VkDeviceSize color_bytes =
        static_cast<VkDeviceSize>(rw) * rh * (bgra8 ? 4u : 8u);
    const VkDeviceSize mv_bytes = static_cast<VkDeviceSize>(rw) * rh * 4u;
    const VkDeviceSize out_bytes = static_cast<VkDeviceSize>(dw) * dh * 8u;
    Buffer color_st = CreateStagingBuffer(device, physical, color_bytes);
    Buffer mv_st = CreateStagingBuffer(device, physical, mv_bytes);
    Buffer depth_st =
        !is_real_depth ? CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 4u)
                       : Buffer{};
    Buffer out_st = CreateStagingBuffer(device, physical, out_bytes);

    if (bgra8) {
        auto* c_ptr = static_cast<uint8_t*>(color_st.mapped);
        for (uint32_t y = 0; y < rh; ++y) {
            for (uint32_t x = 0; x < rw; ++x) {
                const size_t idx = (static_cast<size_t>(y) * rw + x) * 4u;
                const uint8_t pat = ((x / 8 + y / 8) & 1) ? 215u : 38u;
                const uint8_t gx = static_cast<uint8_t>((x * 255u) / rw);
                const uint8_t gy = static_cast<uint8_t>((y * 255u) / rh);
                c_ptr[idx + 0] = gy;
                c_ptr[idx + 1] = gx;
                c_ptr[idx + 2] = pat;
                c_ptr[idx + 3] = 255u;
            }
        }
    } else {
        auto* c_ptr = static_cast<uint16_t*>(color_st.mapped);
        for (uint32_t y = 0; y < rh; ++y) {
            for (uint32_t x = 0; x < rw; ++x) {
                const size_t idx = (static_cast<size_t>(y) * rw + x) * 4u;
                const float r = ((x / 8 + y / 8) & 1) ? 0.85f : 0.15f;
                const float g = static_cast<float>(x) / static_cast<float>(rw);
                const float b = static_cast<float>(y) / static_cast<float>(rh);
                c_ptr[idx + 0] = FloatToHalf(r);
                c_ptr[idx + 1] = FloatToHalf(g);
                c_ptr[idx + 2] = FloatToHalf(b);
                c_ptr[idx + 3] = FloatToHalf(1.0f);
            }
        }
    }
    std::memset(mv_st.mapped, 0, static_cast<size_t>(mv_bytes));
    if (!is_real_depth) {
        auto* d_ptr = static_cast<float*>(depth_st.mapped);
        std::fill(d_ptr, d_ptr + static_cast<size_t>(rw) * rh, 0.5f);
    }

    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);

    BarrierImage(cmd, color.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    BarrierImage(cmd, depth.image, depth_barrier_aspect, VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    BarrierImage(cmd, motion.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    BarrierImage(cmd, output.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    VkBufferImageCopy reg{};
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    reg.imageExtent = {rw, rh, 1};
    vkCmdCopyBufferToImage(cmd, color_st.buffer, color.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
    vkCmdCopyBufferToImage(cmd, mv_st.buffer, motion.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
    if (is_real_depth) {
        VkClearDepthStencilValue clear_ds{0.5f, 0u};
        VkImageSubresourceRange ds_range{depth_barrier_aspect, 0, 1, 0, 1};
        vkCmdClearDepthStencilImage(cmd, depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    &clear_ds, 1, &ds_range);
    } else {
        vkCmdCopyBufferToImage(cmd, depth_st.buffer, depth.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
    }

    const VkImageLayout depth_read_layout =
        is_real_depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                      : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    BarrierImage(cmd, color.image, VK_IMAGE_ASPECT_COLOR_BIT,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    BarrierImage(cmd, depth.image, depth_barrier_aspect,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, depth_read_layout,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    BarrierImage(cmd, motion.image, VK_IMAGE_ASPECT_COLOR_BIT,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    BineUpscalerDispatchDesc desc;
    bine_upscaler_dispatch_desc_init(&desc);
    desc.command_buffer = cmd;
    desc.tier = BINE_INPUT_TIER_NATIVE_UPSCALER;
    desc.dt_seconds = 1.0f / 60.0f;
    desc.pre_exposure = 1.0f;
    desc.near_plane = 0.1f;
    desc.far_plane = 1000.0f;
    desc.inputs.colour = ToFrameImg(color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    desc.inputs.depth = ToFrameImg(depth, depth_read_layout);
    desc.inputs.motion_vectors = ToFrameImg(motion, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    desc.inputs.render_width = rw;
    desc.inputs.render_height = rh;
    desc.inputs.display_width = dw;
    desc.inputs.display_height = dh;
    desc.inputs.sharpness = 0.25f;
    desc.inputs.reset = reset ? 1u : 0u;
    desc.inputs.camera_quality = BINE_CHANNEL_QUALITY_EXACT;
    desc.inputs.jitter_quality = BINE_CHANNEL_QUALITY_EXACT;
    desc.inputs.camera_proj[0] = 1.0f;
    desc.inputs.camera_proj[5] = 1.732f;
    desc.inputs.camera_proj[10] = 0.0f;
    desc.inputs.camera_proj[11] = -1.0f;
    desc.inputs.camera_proj[14] = 0.1f;
    desc.inputs.flags = static_cast<uint32_t>(BINE_FRAME_DISPATCH_HDR) |
                        (reset ? static_cast<uint32_t>(BINE_FRAME_DISPATCH_CAMERA_CUT) : 0u);
    desc.output_colour = ToFrameImg(output, VK_IMAGE_LAYOUT_GENERAL);

    const BineFrameEvalStatus st = vtable->dispatch_upscaler(ctx, &desc);
    if (out_rgba != nullptr) {
        BarrierImage(cmd, output.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT,
                     VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy out_reg{};
        out_reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        out_reg.imageExtent = {dw, dh, 1};
        vkCmdCopyImageToBuffer(cmd, output.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               out_st.buffer, 1, &out_reg);
    }
    vkEndCommandBuffer(cmd);

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);

    if (out_rgba != nullptr) {
        const auto* raw = static_cast<const uint16_t*>(out_st.mapped);
        out_rgba->resize(static_cast<size_t>(dw) * dh * 4u);
        for (size_t i = 0; i < out_rgba->size(); ++i) {
            (*out_rgba)[i] = HalfToFloat(raw[i]);
        }
    }

    DestroyBuffer(device, &color_st);
    DestroyBuffer(device, &mv_st);
    if (!is_real_depth) DestroyBuffer(device, &depth_st);
    DestroyBuffer(device, &out_st);
    DestroyImage(device, &color);
    DestroyImage(device, &depth);
    DestroyImage(device, &motion);
    DestroyImage(device, &output);
    return st == BINE_FRAME_EVAL_EXECUTED;
}

int RunLayerCreateDeviceSuite(const char* plugin_path) {
    bool is_mock = false;
    const std::string assets_dir = FindTestAssetsDir(&is_mock);
    if (assets_dir.empty()) {
        std::printf("INFO: skipping --layer-mode FSR 4 CreateDevice test (no assets_dir)\n");
        return 0;
    }

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "test_upscaler_fsr4_dxvk_sim";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: layer-mode vkCreateInstance\n");
        return 1;
    }

    uint32_t gpu_count = 0;
    vkEnumeratePhysicalDevices(instance, &gpu_count, nullptr);
    if (gpu_count == 0) {
        vkDestroyInstance(instance, nullptr);
        return 0;
    }
    std::vector<VkPhysicalDevice> gpus(gpu_count);
    vkEnumeratePhysicalDevices(instance, &gpu_count, gpus.data());

    VkPhysicalDevice physical = VK_NULL_HANDLE;
    uint32_t qf = UINT32_MAX;
    for (VkPhysicalDevice cand : gpus) {
        uint32_t qcount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(cand, &qcount, nullptr);
        std::vector<VkQueueFamilyProperties> qprops(qcount);
        vkGetPhysicalDeviceQueueFamilyProperties(cand, &qcount, qprops.data());
        uint32_t found_qf = UINT32_MAX;
        for (uint32_t i = 0; i < qcount; ++i) {
            if ((qprops[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
                found_qf = i;
                break;
            }
        }
        if (found_qf == UINT32_MAX) {
            for (uint32_t i = 0; i < qcount; ++i) {
                if ((qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) {
                    found_qf = i;
                    break;
                }
            }
        }
        if (found_qf == UINT32_MAX) continue;

        uint32_t ext_count = 0;
        vkEnumerateDeviceExtensionProperties(cand, nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> exts(ext_count);
        vkEnumerateDeviceExtensionProperties(cand, nullptr, &ext_count, exts.data());
        bool has_deriv = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, "VK_KHR_compute_shader_derivatives") == 0) {
                has_deriv = true;
                break;
            }
        }
        VkPhysicalDeviceVulkan13Features f13{};
        VkPhysicalDeviceVulkan12Features f12{};
        VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR fderiv{};
        VkPhysicalDeviceFeatures2 f2{};
        f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        fderiv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR;
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f13;
        f13.pNext = &f12;
        if (has_deriv) f12.pNext = &fderiv;
        vkGetPhysicalDeviceFeatures2(cand, &f2);
        if (has_deriv && fderiv.computeDerivativeGroupLinear && f12.shaderFloat16 &&
            f12.shaderInt8 && f13.shaderIntegerDotProduct && f2.features.shaderInt16 &&
            f2.features.shaderStorageImageExtendedFormats &&
            f2.features.shaderStorageImageWriteWithoutFormat) {
            physical = cand;
            qf = found_qf;
            break;
        }
    }

    if (physical == VK_NULL_HANDLE) {
        std::printf("INFO: skipping --layer-mode CreateDevice test (no FSR4-capable GPU)\n");
        vkDestroyInstance(instance, nullptr);
        return 0;
    }

    void* plug_lib = dlopen(plugin_path, RTLD_NOW | RTLD_LOCAL);
    if (!plug_lib) {
        std::fprintf(stderr, "FAIL: dlopen(%s): %s\n", plugin_path, dlerror());
        vkDestroyInstance(instance, nullptr);
        return 1;
    }
    auto get_vtable = reinterpret_cast<BineFramePluginGetVtableFn>(
        reinterpret_cast<void (*)()>(dlsym(plug_lib, BINE_FRAME_PLUGIN_ENTRY_POINT)));
    auto get_active_path = reinterpret_cast<const char* (*)(void*)>(
        reinterpret_cast<void (*)()>(dlsym(plug_lib, "BineUpscalerActivePath")));
    const BineFramePluginVtable* vtable = get_vtable ? get_vtable() : nullptr;
    if (!vtable || !get_active_path) {
        std::fprintf(stderr, "FAIL: missing plugin exports in --layer-mode\n");
        dlclose(plug_lib);
        vkDestroyInstance(instance, nullptr);
        return 1;
    }

    const VkFormat ds_fmt = PickDepthStencilFormat(physical);

    auto verify_device_runs_fsr4_ultrawide = [&](VkDevice dev, const char* case_name) -> bool {
        VkQueue queue = VK_NULL_HANDLE;
        vkGetDeviceQueue(dev, qf, 0, &queue);
        VkCommandPool cp = VK_NULL_HANDLE;
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = qf;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vkCreateCommandPool(dev, &cpci, nullptr, &cp);
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cp;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        vkAllocateCommandBuffers(dev, &cbai, &cmd);

        BineFrameHostInfo host;
        bine_frame_host_info_init(&host);
        host.instance = instance;
        host.physical_device = physical;
        host.device = dev;
        host.queue = queue;
        host.queue_family_index = qf;
        host.get_instance_proc_addr = vkGetInstanceProcAddr;
        host.get_device_proc_addr = vkGetDeviceProcAddr;
        host.log_fn = HostLog;
        host.upscaler_backend = "fsr4";
        host.upscaler_assets_dir = assets_dir.c_str();

        void* ctx = nullptr;
        if (vtable->init(&host, &ctx) != VK_SUCCESS || ctx == nullptr) {
            std::fprintf(stderr, "FAIL: %s plugin init\n", case_name);
            vkDestroyCommandPool(dev, cp, nullptr);
            return false;
        }
        std::vector<float> rgba;
        const bool ok0 = RunSingleDispatch(vtable, ctx, dev, physical, queue, cmd, 1280, 540,
                                           2560, 1080, VK_FORMAT_B8G8R8A8_UNORM, ds_fmt, true,
                                           nullptr);
        const bool ok1 = RunSingleDispatch(vtable, ctx, dev, physical, queue, cmd, 1280, 540,
                                           2560, 1080, VK_FORMAT_B8G8R8A8_UNORM, ds_fmt, false,
                                           &rgba);
        const char* active = get_active_path(ctx);
        const bool active_ok = active != nullptr && std::strcmp(active, "FSR 4") == 0;
        if (!ok0 || !ok1 || !active_ok) {
            std::fprintf(stderr, "FAIL: %s dispatch ok=(%d,%d) ActivePath='%s'\n", case_name,
                         ok0 ? 1 : 0, ok1 ? 1 : 0, active ? active : "(null)");
            vtable->shutdown(ctx);
            vkDestroyCommandPool(dev, cp, nullptr);
            return false;
        }
        const bool pixels_ok = VerifyOutputPixels(rgba, case_name);
        vtable->shutdown(ctx);
        vkDestroyCommandPool(dev, cp, nullptr);
        return pixels_ok;
    };

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qprio;

    // Case A: Minimal DXVK-like VkDeviceCreateInfo (0 extensions, null pNext, null pEnabledFeatures)
    {
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        const VkDeviceCreateInfo snap_dci = dci;

        VkDevice dev = VK_NULL_HANDLE;
        if (vkCreateDevice(physical, &dci, nullptr, &dev) != VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: Case A (minimal DXVK CreateDevice) vkCreateDevice failed\n");
            dlclose(plug_lib);
            vkDestroyInstance(instance, nullptr);
            return 1;
        }
        if (std::memcmp(&dci, &snap_dci, sizeof(dci)) != 0) {
            std::fprintf(stderr, "FAIL: Case A mutated caller VkDeviceCreateInfo!\n");
            vkDestroyDevice(dev, nullptr);
            dlclose(plug_lib);
            vkDestroyInstance(instance, nullptr);
            return 1;
        }
        if (!verify_device_runs_fsr4_ultrawide(
                dev, "Layer CreateDevice Case A (minimal DXVK -> FSR 4 2560x1080)")) {
            vkDestroyDevice(dev, nullptr);
            dlclose(plug_lib);
            vkDestroyInstance(instance, nullptr);
            return 1;
        }
        vkDestroyDevice(dev, nullptr);
    }

    // Case B: App passes Features2 + Vulkan12Features + Vulkan13Features with VK_FALSE fields
    // (must modify local copies, must NOT duplicate ShaderFloat16Int8/DotProduct structs, 0 VUID)
    {
        VkPhysicalDeviceVulkan13Features app_v13{};
        app_v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        app_v13.shaderIntegerDotProduct = VK_FALSE;
        VkPhysicalDeviceVulkan12Features app_v12{};
        app_v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        app_v12.pNext = &app_v13;
        app_v12.shaderFloat16 = VK_FALSE;
        app_v12.shaderInt8 = VK_FALSE;
        VkPhysicalDeviceFeatures2 app_f2{};
        app_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        app_f2.pNext = &app_v12;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &app_f2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pEnabledFeatures = nullptr;

        const VkDeviceCreateInfo snap_dci = dci;
        const VkPhysicalDeviceFeatures2 snap_f2 = app_f2;
        const VkPhysicalDeviceVulkan12Features snap_v12 = app_v12;
        const VkPhysicalDeviceVulkan13Features snap_v13 = app_v13;

        VkDevice dev = VK_NULL_HANDLE;
        if (vkCreateDevice(physical, &dci, nullptr, &dev) != VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: Case B (Features2+V12+V13) vkCreateDevice failed\n");
            dlclose(plug_lib);
            vkDestroyInstance(instance, nullptr);
            return 1;
        }
        if (std::memcmp(&dci, &snap_dci, sizeof(dci)) != 0 ||
            std::memcmp(&app_f2, &snap_f2, sizeof(app_f2)) != 0 ||
            std::memcmp(&app_v12, &snap_v12, sizeof(app_v12)) != 0 ||
            std::memcmp(&app_v13, &snap_v13, sizeof(app_v13)) != 0) {
            std::fprintf(stderr, "FAIL: Case B mutated caller pNext structs in place!\n");
            vkDestroyDevice(dev, nullptr);
            dlclose(plug_lib);
            vkDestroyInstance(instance, nullptr);
            return 1;
        }
        if (!verify_device_runs_fsr4_ultrawide(
                dev, "Layer CreateDevice Case B (Features2+V12+V13 non-mutating -> FSR 4)")) {
            vkDestroyDevice(dev, nullptr);
            dlclose(plug_lib);
            vkDestroyInstance(instance, nullptr);
            return 1;
        }
        vkDestroyDevice(dev, nullptr);
    }

    // Case C: App passes ShaderFloat16Int8Features + ShaderIntegerDotProductFeatures + pEnabledFeatures
    // (must modify local copies and NOT append Vulkan12Features / Vulkan13Features, 0 VUID)
    {
        VkPhysicalDeviceShaderIntegerDotProductFeatures app_idot{};
        app_idot.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
        app_idot.shaderIntegerDotProduct = VK_FALSE;
        VkPhysicalDeviceShaderFloat16Int8Features app_f16i8{};
        app_f16i8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        app_f16i8.pNext = &app_idot;
        app_f16i8.shaderFloat16 = VK_FALSE;
        app_f16i8.shaderInt8 = VK_FALSE;
        VkPhysicalDeviceFeatures app_f1{};

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &app_f16i8;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pEnabledFeatures = &app_f1;

        const VkDeviceCreateInfo snap_dci = dci;
        const VkPhysicalDeviceFeatures snap_f1 = app_f1;
        const VkPhysicalDeviceShaderFloat16Int8Features snap_f16i8 = app_f16i8;
        const VkPhysicalDeviceShaderIntegerDotProductFeatures snap_idot = app_idot;

        VkDevice dev = VK_NULL_HANDLE;
        if (vkCreateDevice(physical, &dci, nullptr, &dev) != VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: Case C (Float16Int8+DotProduct) vkCreateDevice failed\n");
            dlclose(plug_lib);
            vkDestroyInstance(instance, nullptr);
            return 1;
        }
        if (std::memcmp(&dci, &snap_dci, sizeof(dci)) != 0 ||
            std::memcmp(&app_f1, &snap_f1, sizeof(app_f1)) != 0 ||
            std::memcmp(&app_f16i8, &snap_f16i8, sizeof(app_f16i8)) != 0 ||
            std::memcmp(&app_idot, &snap_idot, sizeof(app_idot)) != 0) {
            std::fprintf(stderr, "FAIL: Case C mutated caller structs in place!\n");
            vkDestroyDevice(dev, nullptr);
            dlclose(plug_lib);
            vkDestroyInstance(instance, nullptr);
            return 1;
        }
        if (!verify_device_runs_fsr4_ultrawide(
                dev, "Layer CreateDevice Case C (KHR feature structs non-mutating -> FSR 4)")) {
            vkDestroyDevice(dev, nullptr);
            dlclose(plug_lib);
            vkDestroyInstance(instance, nullptr);
            return 1;
        }
        vkDestroyDevice(dev, nullptr);
    }

    // Case D: Real DXVK 2.x pattern — Vulkan12Features + DynamicRenderingFeatures +
    // Synchronization2Features (promoted 1.3 structs WITHOUT Vulkan13Features; layer must inject
    // ShaderIntegerDotProductFeatures + Maintenance4Features without triggering VUID 06532!)
    {
        VkPhysicalDeviceSynchronization2Features app_sync2{};
        app_sync2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
        app_sync2.synchronization2 = VK_TRUE;
        VkPhysicalDeviceDynamicRenderingFeatures app_dyn{};
        app_dyn.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
        app_dyn.pNext = &app_sync2;
        app_dyn.dynamicRendering = VK_TRUE;
        VkPhysicalDeviceVulkan12Features app_v12{};
        app_v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        app_v12.pNext = &app_dyn;
        app_v12.shaderFloat16 = VK_FALSE;
        app_v12.shaderInt8 = VK_FALSE;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &app_v12;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;

        const VkDeviceCreateInfo snap_dci = dci;
        const VkPhysicalDeviceVulkan12Features snap_v12 = app_v12;
        const VkPhysicalDeviceDynamicRenderingFeatures snap_dyn = app_dyn;
        const VkPhysicalDeviceSynchronization2Features snap_sync2 = app_sync2;

        VkDevice dev = VK_NULL_HANDLE;
        if (vkCreateDevice(physical, &dci, nullptr, &dev) != VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: Case D (DXVK V12+DynRender+Sync2) vkCreateDevice failed\n");
            dlclose(plug_lib);
            vkDestroyInstance(instance, nullptr);
            return 1;
        }
        if (std::memcmp(&dci, &snap_dci, sizeof(dci)) != 0 ||
            std::memcmp(&app_v12, &snap_v12, sizeof(app_v12)) != 0 ||
            std::memcmp(&app_dyn, &snap_dyn, sizeof(app_dyn)) != 0 ||
            std::memcmp(&app_sync2, &snap_sync2, sizeof(app_sync2)) != 0) {
            std::fprintf(stderr, "FAIL: Case D mutated caller structs in place!\n");
            vkDestroyDevice(dev, nullptr);
            dlclose(plug_lib);
            vkDestroyInstance(instance, nullptr);
            return 1;
        }
        if (!verify_device_runs_fsr4_ultrawide(
                dev, "Layer CreateDevice Case D (DXVK V12+DynRender+Sync2 -> FSR 4)")) {
            vkDestroyDevice(dev, nullptr);
            dlclose(plug_lib);
            vkDestroyInstance(instance, nullptr);
            return 1;
        }
        vkDestroyDevice(dev, nullptr);
    }

    dlclose(plug_lib);
    vkDestroyInstance(instance, nullptr);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--layer-mode") == 0) {
        return RunLayerCreateDeviceSuite(argv[2]);
    }
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <libbine_upscaler.so> <libbine_upscaler_fsr4.so>\n",
                     argv[0]);
        return 2;
    }
    const char* plugin_path = argv[1];
    const char* fsr4_path = argv[2];

    // 1. Direct ABI contract check on libbine_upscaler_fsr4.so
    void* fsr4_lib = dlopen(fsr4_path, RTLD_NOW | RTLD_LOCAL);
    if (!fsr4_lib) {
        std::fprintf(stderr, "FAIL: dlopen(%s): %s\n", fsr4_path, dlerror());
        return 1;
    }
    auto get_v1 = reinterpret_cast<bine_upscaler_backend_get_v1_fn_t>(
        reinterpret_cast<void (*)()>(dlsym(fsr4_lib, BINE_UPSCALER_BACKEND_ENTRY_POINT)));
    auto get_last_init_err = reinterpret_cast<const char* (*)()>(
        reinterpret_cast<void (*)()>(dlsym(fsr4_lib, "bine_upscaler_backend_last_init_error_v1")));
    if (!get_v1 || !get_last_init_err) {
        std::fprintf(stderr, "FAIL: missing backend entry points\n");
        return 1;
    }
    const bine_upscaler_backend_v1_t* api = get_v1();
    if (!bine_upscaler_backend_usable(api)) {
        std::fprintf(stderr, "FAIL: backend not usable\n");
        return 1;
    }
    if (api->name == nullptr || std::strncmp(api->name, "fsr4", 4) != 0) {
        std::fprintf(stderr, "FAIL: unexpected backend name '%s'\n",
                     api->name ? api->name : "(null)");
        return 1;
    }
    std::printf("PASS: ABI contract ok (name=%s)\n", api->name);

    // Create Vulkan instance + device
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "test_upscaler_fsr4";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: vkCreateInstance\n");
        return 1;
    }

    uint32_t gpu_count = 0;
    vkEnumeratePhysicalDevices(instance, &gpu_count, nullptr);
    if (gpu_count == 0) {
        std::fprintf(stderr, "SKIP: no Vulkan physical device\n");
        vkDestroyInstance(instance, nullptr);
        return 0;
    }
    std::vector<VkPhysicalDevice> gpus(gpu_count);
    vkEnumeratePhysicalDevices(instance, &gpu_count, gpus.data());

    VkPhysicalDevice physical = VK_NULL_HANDLE;
    uint32_t qf = UINT32_MAX;
    bool fsr4_gpu_ok = false;

    for (VkPhysicalDevice cand : gpus) {
        uint32_t qcount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(cand, &qcount, nullptr);
        std::vector<VkQueueFamilyProperties> qprops(qcount);
        vkGetPhysicalDeviceQueueFamilyProperties(cand, &qcount, qprops.data());
        uint32_t found_qf = UINT32_MAX;
        for (uint32_t i = 0; i < qcount; ++i) {
            if ((qprops[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
                found_qf = i;
                break;
            }
        }
        if (found_qf == UINT32_MAX) {
            for (uint32_t i = 0; i < qcount; ++i) {
                if ((qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) {
                    found_qf = i;
                    break;
                }
            }
        }
        if (found_qf == UINT32_MAX) continue;

        uint32_t ext_count = 0;
        vkEnumerateDeviceExtensionProperties(cand, nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> exts(ext_count);
        vkEnumerateDeviceExtensionProperties(cand, nullptr, &ext_count, exts.data());
        bool has_deriv = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, "VK_KHR_compute_shader_derivatives") == 0) {
                has_deriv = true;
                break;
            }
        }

        VkPhysicalDeviceVulkan13Features f13{};
        VkPhysicalDeviceVulkan12Features f12{};
        VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR fderiv{};
        VkPhysicalDeviceFeatures2 f2{};
        f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        fderiv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR;
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f13;
        f13.pNext = &f12;
        if (has_deriv) f12.pNext = &fderiv;
        vkGetPhysicalDeviceFeatures2(cand, &f2);

        const bool ok = has_deriv && fderiv.computeDerivativeGroupLinear && f12.shaderFloat16 &&
                        f12.shaderInt8 && f13.shaderIntegerDotProduct && f2.features.shaderInt16 &&
                        f2.features.shaderStorageImageExtendedFormats &&
                        f2.features.shaderStorageImageWriteWithoutFormat;
        if (ok || physical == VK_NULL_HANDLE) {
            physical = cand;
            qf = found_qf;
            fsr4_gpu_ok = ok;
            if (ok) break;
        }
    }

    if (physical == VK_NULL_HANDLE) {
        std::fprintf(stderr, "SKIP: no compute queue GPU\n");
        vkDestroyInstance(instance, nullptr);
        return 0;
    }

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qprio;

    std::vector<const char*> dev_exts;
    VkPhysicalDeviceVulkan13Features en13{};
    VkPhysicalDeviceVulkan12Features en12{};
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR enderiv{};
    VkPhysicalDeviceFeatures2 en2{};
    en13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    en12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    enderiv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR;
    en2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    if (fsr4_gpu_ok) {
        dev_exts.push_back("VK_KHR_compute_shader_derivatives");
        en12.shaderFloat16 = VK_TRUE;
        en12.shaderInt8 = VK_TRUE;
        en13.shaderIntegerDotProduct = VK_TRUE;
        en13.maintenance4 = VK_TRUE;
        VkPhysicalDeviceVulkan13Features sup13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 sup2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &sup13};
        vkGetPhysicalDeviceFeatures2(physical, &sup2);
        en13.subgroupSizeControl = sup13.subgroupSizeControl;
        en13.computeFullSubgroups = sup13.computeFullSubgroups;
        enderiv.computeDerivativeGroupLinear = VK_TRUE;
        en2.features.shaderInt16 = VK_TRUE;
        en2.features.shaderStorageImageExtendedFormats = VK_TRUE;
        en2.features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
        en2.pNext = &en13;
        en13.pNext = &en12;
        en12.pNext = &enderiv;
    }
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();
    dci.pNext = fsr4_gpu_ok ? &en2 : nullptr;

    VkDevice device = VK_NULL_HANDLE;
    if (vkCreateDevice(physical, &dci, nullptr, &device) != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: vkCreateDevice\n");
        vkDestroyInstance(instance, nullptr);
        return 1;
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, qf, 0, &queue);

    // 2. Test clean fallback + exact reason when assets dir is missing
    {
        std::string saved_home = std::getenv("HOME") ? std::getenv("HOME") : "";
        std::string saved_env =
            std::getenv("BINE_FSR4_ASSETS_DIR") ? std::getenv("BINE_FSR4_ASSETS_DIR") : "";
        setenv("HOME", "/nonexistent_home_for_test", 1);
        setenv("BINE_FSR4_ASSETS_DIR", "/nonexistent_assets_for_test", 1);

        bine_upscaler_host_v1_t bhost{};
        bhost.struct_size = sizeof(bhost);
        bhost.abi_version = BINE_UPSCALER_BACKEND_ABI_VERSION;
        bhost.instance = instance;
        bhost.physical_device = physical;
        bhost.device = device;
        bhost.queue = queue;
        bhost.queue_family_index = qf;
        bhost.get_instance_proc_addr = vkGetInstanceProcAddr;
        bhost.get_device_proc_addr = vkGetDeviceProcAddr;
        bhost.log_fn = HostLog;
        void* ctx = nullptr;
        const VkResult init_res = api->init(&bhost, "/nonexistent_assets_for_test", &ctx);
        const char* err_text = get_last_init_err();
        if (init_res == VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: fsr4 init unexpectedly succeeded without assets\n");
            api->shutdown(ctx);
            return 1;
        }
        if (err_text == nullptr || std::strstr(err_text, "fsr4_shaders") == nullptr) {
            std::fprintf(stderr, "FAIL: expected missing fsr4_shaders reason, got '%s'\n",
                         err_text ? err_text : "(null)");
            return 1;
        }
        std::printf("PASS: fsr4 cleanly refused missing assets (res=%d, reason='%s')\n",
                    static_cast<int>(init_res), err_text);

        if (!saved_home.empty()) setenv("HOME", saved_home.c_str(), 1);
        else unsetenv("HOME");
        if (!saved_env.empty()) setenv("BINE_FSR4_ASSETS_DIR", saved_env.c_str(), 1);
        else unsetenv("BINE_FSR4_ASSETS_DIR");
    }
    dlclose(fsr4_lib);

    // Load libbine_upscaler.so
    void* plug_lib = dlopen(plugin_path, RTLD_NOW | RTLD_LOCAL);
    if (!plug_lib) {
        std::fprintf(stderr, "FAIL: dlopen(%s): %s\n", plugin_path, dlerror());
        return 1;
    }
    auto get_vtable = reinterpret_cast<BineFramePluginGetVtableFn>(
        reinterpret_cast<void (*)()>(dlsym(plug_lib, BINE_FRAME_PLUGIN_ENTRY_POINT)));
    auto get_active_path = reinterpret_cast<const char* (*)(void*)>(
        reinterpret_cast<void (*)()>(dlsym(plug_lib, "BineUpscalerActivePath")));
    auto set_backend = reinterpret_cast<void (*)(void*, const char*)>(
        reinterpret_cast<void (*)()>(dlsym(plug_lib, "BineUpscalerSetBackend")));
    auto note_dev_caps = reinterpret_cast<void (*)(void*, uint32_t)>(
        reinterpret_cast<void (*)()>(dlsym(plug_lib, "BineUpscalerNoteDeviceCaps")));
    if (!get_vtable || !get_active_path || !set_backend || !note_dev_caps) {
        std::fprintf(stderr, "FAIL: missing plugin exports\n");
        return 1;
    }
    const BineFramePluginVtable* vtable = get_vtable();

    VkCommandPool cp = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = qf;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    vkCreateCommandPool(device, &cpci, nullptr, &cp);
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cp;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    vkAllocateCommandBuffers(device, &cbai, &cmd);

    VkPhysicalDeviceSubgroupProperties subgrp_props{};
    subgrp_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceSubgroupSizeControlProperties subgrp_size_props{};
    subgrp_size_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
    subgrp_size_props.pNext = &subgrp_props;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &subgrp_size_props;
    vkGetPhysicalDeviceProperties2(physical, &props2);
    const bool fsr3_wave_ok =
        subgrp_props.subgroupSize == 32u || subgrp_props.subgroupSize == 64u ||
        (subgrp_size_props.minSubgroupSize > 0u && subgrp_size_props.minSubgroupSize <= 64u &&
         subgrp_size_props.maxSubgroupSize >= 32u);

    bool is_mock_assets = false;
    const std::string assets_dir = FindTestAssetsDir(&is_mock_assets);
    if (!fsr4_gpu_ok || assets_dir.empty()) {
        std::printf("INFO: skipping live FSR 4 GPU dispatch (gpu_ok=%d, assets=%s)\n",
                    fsr4_gpu_ok ? 1 : 0, assets_dir.empty() ? "none" : assets_dir.c_str());
    } else {
        // 3a. Verify enabled VkDevice cap enforcement (when VkDevice lacks derivatives)
        {
            BineFrameHostInfo host;
            bine_frame_host_info_init(&host);
            host.instance = instance;
            host.physical_device = physical;
            host.device = device;
            host.queue = queue;
            host.queue_family_index = qf;
            host.get_instance_proc_addr = vkGetInstanceProcAddr;
            host.get_device_proc_addr = vkGetDeviceProcAddr;
            host.log_fn = HostLog;
            host.upscaler_backend = "fsr4";
            host.upscaler_assets_dir = assets_dir.c_str();

            void* ctx = nullptr;
            if (vtable->init(&host, &ctx) != VK_SUCCESS || ctx == nullptr) {
                std::fprintf(stderr, "FAIL: plugin init for VkDevice cap test\n");
                return 1;
            }
            note_dev_caps(ctx, kDevCapKnown); // Known device caps with 0 FSR 4 features enabled
            if (!RunSingleDispatch(vtable, ctx, device, physical, queue, cmd, 640, 360, 1280, 720,
                                   VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32_SFLOAT, true,
                                   nullptr)) {
                std::fprintf(stderr, "FAIL: VkDevice missing-caps fallback dispatch failed\n");
                return 1;
            }
            const char* active = get_active_path(ctx);
            const char* expected_prefix = fsr3_wave_ok ? "FSR 3.1" : "spatial";
            if (!active || std::strncmp(active, expected_prefix, 7) != 0 ||
                std::strstr(active, "FSR4 fallback: VkDevice missing") == nullptr) {
                std::fprintf(stderr,
                             "FAIL: expected '%s (FSR4 fallback: VkDevice missing ...)', got "
                             "'%s'\n",
                             expected_prefix, active ? active : "(null)");
                return 1;
            }
            std::printf("PASS: enabled VkDevice prerequisite check ok (%s)\n", active);
            vtable->shutdown(ctx);

            // Reset cached device caps to 0 (unknown / standalone host) for subsequent direct tests.
            void* clear_ctx = nullptr;
            if (vtable->init(&host, &clear_ctx) == VK_SUCCESS && clear_ctx != nullptr) {
                note_dev_caps(clear_ctx, 0u);
                // Trigger backend load once so 0u is forwarded to g_device_caps.
                RunSingleDispatch(vtable, clear_ctx, device, physical, queue, cmd, 640, 360, 1280,
                                  720, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32_SFLOAT, true,
                                  nullptr);
                vtable->shutdown(clear_ctx);
            }
        }

        BineFrameHostInfo host;
        bine_frame_host_info_init(&host);
        host.instance = instance;
        host.physical_device = physical;
        host.device = device;
        host.queue = queue;
        host.queue_family_index = qf;
        host.get_instance_proc_addr = vkGetInstanceProcAddr;
        host.get_device_proc_addr = vkGetDeviceProcAddr;
        host.log_fn = HostLog;
        host.upscaler_backend = "fsr4";
        host.upscaler_assets_dir = assets_dir.c_str();

        void* ctx = nullptr;
        if (vtable->init(&host, &ctx) != VK_SUCCESS || ctx == nullptr) {
            std::fprintf(stderr, "FAIL: plugin init\n");
            return 1;
        }

        // 3b. Quality preset: 1286x724 -> 1920x1080
        std::vector<float> rgba;
        for (int f = 0; f < 4; ++f) {
            if (!RunSingleDispatch(vtable, ctx, device, physical, queue, cmd, 1286, 724, 1920,
                                   1080, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32_SFLOAT,
                                   f == 0, f == 3 ? &rgba : nullptr)) {
                std::fprintf(stderr, "FAIL: FSR 4 dispatch frame %d failed\n", f);
                return 1;
            }
        }
        const char* active = get_active_path(ctx);
        if (active == nullptr || std::strcmp(active, "FSR 4") != 0) {
            std::fprintf(stderr, "FAIL: expected ActivePath='FSR 4', got '%s'\n",
                         active ? active : "(null)");
            return 1;
        }
        if (!VerifyOutputPixels(rgba, "FSR 4 Quality 1286x724->1920x1080")) {
            return 1;
        }

        // 3c. Performance preset (context recreation): 960x540 -> 1920x1080
        if (!RunSingleDispatch(vtable, ctx, device, physical, queue, cmd, 960, 540, 1920, 1080,
                               VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32_SFLOAT, true,
                               nullptr) ||
            !RunSingleDispatch(vtable, ctx, device, physical, queue, cmd, 960, 540, 1920, 1080,
                               VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32_SFLOAT, false,
                               nullptr)) {
            std::fprintf(stderr, "FAIL: FSR 4 Performance preset dispatch failed\n");
            return 1;
        }
        std::printf("PASS: FSR 4 Performance 960x540->1920x1080 context switch ok\n");

        // 3d. Ultrawide 21:9 (Metaphor ReFantazio geometry): 1280x540 -> 2560x1080 ("2160" tier,
        // Performance 0.50, B8G8R8A8_UNORM color + D32_SFLOAT_S8_UINT depth-stencil, 12 rotating
        // frames = 48 distinct VkImageViews > MAX_EXTERNAL_IMAGES=8)
        const VkFormat ds_fmt = PickDepthStencilFormat(physical);
        std::vector<float> uw_rgba;
        for (int f = 0; f < 12; ++f) {
            if (!RunSingleDispatch(vtable, ctx, device, physical, queue, cmd, 1280, 540, 2560,
                                   1080, VK_FORMAT_B8G8R8A8_UNORM, ds_fmt, f == 0,
                                   f == 11 ? &uw_rgba : nullptr)) {
                std::fprintf(stderr,
                             "FAIL: FSR 4 Ultrawide 1280x540->2560x1080 frame %d failed\n", f);
                return 1;
            }
            active = get_active_path(ctx);
            if (!active || std::strcmp(active, "FSR 4") != 0) {
                std::fprintf(stderr,
                             "FAIL: Ultrawide frame %d expected ActivePath='FSR 4', got '%s'\n", f,
                             active ? active : "(null)");
                return 1;
            }
        }
        if (!VerifyOutputPixels(
                uw_rgba,
                "FSR 4 Ultrawide 1280x540->2560x1080 (BGRA8 + DepthStencil, 12 frames / 48 views)")) {
            return 1;
        }

        // 3e. Switch back to 1080p after 2560x1080 to verify zero tier-thrashing regression
        for (int f = 0; f < 3; ++f) {
            if (!RunSingleDispatch(vtable, ctx, device, physical, queue, cmd, 960, 540, 1920,
                                   1080, VK_FORMAT_R16G16B16A16_SFLOAT, ds_fmt, f == 0, nullptr)) {
                std::fprintf(stderr, "FAIL: post-ultrawide 1920x1080 dispatch failed\n");
                return 1;
            }
        }
        std::printf("PASS: post-ultrawide 1920x1080 steady-state tier retention ok\n");

        // 3f. Hot-swap fsr4 -> fsr3 (when Wave32/64 supported) -> fsr4 -> spatial
        if (fsr3_wave_ok) {
            set_backend(ctx, "fsr3");
            if (!RunSingleDispatch(vtable, ctx, device, physical, queue, cmd, 1286, 724, 1920,
                                   1080, VK_FORMAT_R16G16B16A16_SFLOAT, ds_fmt, true, nullptr)) {
                std::fprintf(stderr, "FAIL: hot-swap to fsr3 failed\n");
                return 1;
            }
            active = get_active_path(ctx);
            if (!active || std::strncmp(active, "FSR 3.1", 7) != 0) {
                std::fprintf(stderr, "FAIL: expected FSR 3.1 after hot-swap, got '%s'\n",
                             active ? active : "(null)");
                return 1;
            }
        } else {
            set_backend(ctx, "spatial");
            if (!RunSingleDispatch(vtable, ctx, device, physical, queue, cmd, 1286, 724, 1920,
                                   1080, VK_FORMAT_R16G16B16A16_SFLOAT, ds_fmt, true, nullptr)) {
                std::fprintf(stderr, "FAIL: hot-swap to spatial failed\n");
                return 1;
            }
        }

        set_backend(ctx, "fsr4");
        if (!RunSingleDispatch(vtable, ctx, device, physical, queue, cmd, 1286, 724, 1920, 1080,
                               VK_FORMAT_R16G16B16A16_SFLOAT, ds_fmt, true, nullptr)) {
            std::fprintf(stderr, "FAIL: hot-swap back to fsr4 failed\n");
            return 1;
        }
        active = get_active_path(ctx);
        if (!active || std::strcmp(active, "FSR 4") != 0) {
            std::fprintf(stderr, "FAIL: expected FSR 4 after hot-swap, got '%s'\n",
                         active ? active : "(null)");
            return 1;
        }

        set_backend(ctx, "spatial");
        if (!RunSingleDispatch(vtable, ctx, device, physical, queue, cmd, 1286, 724, 1920, 1080,
                               VK_FORMAT_R16G16B16A16_SFLOAT, ds_fmt, true, nullptr)) {
            std::fprintf(stderr, "FAIL: hot-swap to spatial failed\n");
            return 1;
        }
        active = get_active_path(ctx);
        if (!active || std::strncmp(active, "spatial", 7) != 0) {
            std::fprintf(stderr, "FAIL: expected spatial after hot-swap, got '%s'\n",
                         active ? active : "(null)");
            return 1;
        }
        std::printf("PASS: hot-swap fsr4 <-> fsr3 <-> spatial ok\n");

        vtable->shutdown(ctx);
    }

    // 4. Test libbine_upscaler.so fallback from fsr4 -> fsr3 when assets missing (with reason)
    {
        std::string saved_home = std::getenv("HOME") ? std::getenv("HOME") : "";
        std::string saved_env =
            std::getenv("BINE_FSR4_ASSETS_DIR") ? std::getenv("BINE_FSR4_ASSETS_DIR") : "";
        setenv("HOME", "/nonexistent_home_for_test", 1);
        setenv("BINE_FSR4_ASSETS_DIR", "/nonexistent_assets_for_test", 1);

        BineFrameHostInfo host;
        bine_frame_host_info_init(&host);
        host.instance = instance;
        host.physical_device = physical;
        host.device = device;
        host.queue = queue;
        host.queue_family_index = qf;
        host.get_instance_proc_addr = vkGetInstanceProcAddr;
        host.get_device_proc_addr = vkGetDeviceProcAddr;
        host.log_fn = HostLog;
        host.upscaler_backend = "fsr4";
        host.upscaler_assets_dir = "/nonexistent_assets_for_test";

        void* ctx = nullptr;
        if (vtable->init(&host, &ctx) != VK_SUCCESS || ctx == nullptr) {
            std::fprintf(stderr, "FAIL: plugin init for fallback test\n");
            return 1;
        }
        if (!RunSingleDispatch(vtable, ctx, device, physical, queue, cmd, 640, 360, 1280, 720,
                               VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32_SFLOAT, true,
                               nullptr)) {
            std::fprintf(stderr, "FAIL: fallback dispatch failed\n");
            return 1;
        }
        const char* active = get_active_path(ctx);
        const char* expected_prefix = fsr3_wave_ok ? "FSR 3.1" : "spatial";
        if (!active || std::strncmp(active, expected_prefix, 7) != 0 ||
            std::strstr(active, "FSR4 fallback: missing fsr4_shaders") == nullptr) {
            std::fprintf(stderr,
                         "FAIL: expected '%s (FSR4 fallback: missing fsr4_shaders)', got "
                         "'%s'\n",
                         expected_prefix, active ? active : "(null)");
            return 1;
        }
        std::printf("PASS: libbine_upscaler.so fsr4 -> %s fallback ok\n", active);
        vtable->shutdown(ctx);

        if (!saved_home.empty()) setenv("HOME", saved_home.c_str(), 1);
        else unsetenv("HOME");
        if (!saved_env.empty()) setenv("BINE_FSR4_ASSETS_DIR", saved_env.c_str(), 1);
        else unsetenv("BINE_FSR4_ASSETS_DIR");
    }

    dlclose(plug_lib);
    vkDestroyCommandPool(device, cp, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}
