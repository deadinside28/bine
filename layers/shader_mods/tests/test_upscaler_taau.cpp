// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: MIT
//
// test_upscaler_taau: focused Vulkan compute test for TAAU sample accumulation in libbine_upscaler.so.
//
// Tests:
//   1. Static high-frequency pattern (1-px lines, diagonal edges, 3-px stripes) rendered at half
//      resolution (320x180 -> 640x360) for N=32 frames with Halton(2,3) jitter:
//      verifies converged TAAU output beats both single-frame and jitter-off Catmull-Rom in MSE/PSNR.
//   2. Moving pattern with exact pixel-space motion vectors + Halton jitter:
//      verifies trail/ghosting behind the moving object stays below a tight bound.
//   3. 1920x1080 (960x540 -> 1920x1080) GPU timestamp benchmark: reports µs per dispatch.

#define BINE_FRAME_PLUGIN_INCLUDE_VULKAN
#include "bine/frame_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

namespace {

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

float Halton(uint32_t index, uint32_t base) {
    float result = 0.0f;
    float fraction = 1.0f;
    uint32_t value = index;
    while (value != 0) {
        fraction /= static_cast<float>(base);
        result += fraction * static_cast<float>(value % base);
        value /= base;
    }
    return result;
}

void HaltonJitter(uint32_t frame, uint32_t phases, float* out_x, float* out_y) {
    const uint32_t idx = (frame % phases) + 1u;
    *out_x = Halton(idx, 2u) - 0.5f;
    *out_y = Halton(idx, 3u) - 0.5f;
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
                  uint32_t height, VkImageUsageFlags usage) {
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
    ai.memoryTypeIndex = FindMemoryType(physical, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (vkAllocateMemory(device, &ai, nullptr, &img.memory) != VK_SUCCESS ||
        vkBindImageMemory(device, img.image, img.memory, 0) != VK_SUCCESS) {
        return {};
    }
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = img.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(device, &vi, nullptr, &img.view) != VK_SUCCESS) {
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
    if (vkAllocateMemory(device, &ai, nullptr, &buf.memory) != VK_SUCCESS ||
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

void TransitionImage(VkCommandBuffer cmd, VkImage image, VkImageLayout old_layout,
                     VkImageLayout new_layout) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.oldLayout = old_layout;
    b.newLayout = new_layout;
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
}

// Analytic high-frequency pattern evaluated at continuous display-pixel coordinates (dx, dy)
// in [0, disp_w) x [0, disp_h). Combines:
//   - 1-px vertical/horizontal grid lines (period 4 px, 1 px wide)
//   - 3-px period vertical stripes on the left half
//   - 1-px diagonal edge / circle on the right half
float EvaluateStaticPattern(float dx, float dy, uint32_t disp_w, uint32_t disp_h) {
    const float w = static_cast<float>(disp_w);
    const float h = static_cast<float>(disp_h);
    float v = 0.1f;
    // 1-px grid lines every 6 display pixels
    const float gx = std::fmod(dx + 6000.0f, 6.0f);
    const float gy = std::fmod(dy + 6000.0f, 6.0f);
    if (gx < 1.0f || gy < 1.0f) {
        v = 0.9f;
    }
    // 3-px period high-frequency stripes in upper-left quadrant
    if (dx < w * 0.5f && dy < h * 0.5f) {
        const float sx = std::fmod(dx + 6000.0f, 3.0f);
        v = (sx < 1.5f) ? 0.9f : 0.1f;
    }
    // Sharp diagonal edge + 1.5-px ring in right half
    if (dx >= w * 0.5f) {
        const float cx = dx - w * 0.75f;
        const float cy = dy - h * 0.5f;
        const float r = std::sqrt(cx * cx + cy * cy);
        const float ring = std::fmod(r, 5.0f);
        v = (ring < 1.5f) ? 0.95f : 0.08f;
    }
    return v;
}

// High-contrast aliased HDR edge scene: 1-px thin lines, sharp diagonal edge, HDR values [0.05, 6.0].
float EvaluateStaticHdrEdgePattern(float dx, float dy, uint32_t disp_w, uint32_t disp_h) {
    const float w = static_cast<float>(disp_w);
    const float h = static_cast<float>(disp_h);
    float v = 0.05f;
    // Sharp diagonal half-plane step edge (high-contrast HDR facade)
    if (dx * 0.7f + dy * 0.9f > w * 0.45f) {
        v = 2.5f;
    }
    // 1-px thin HDR grid lines every 8 display pixels
    const float gx = std::fmod(dx + 6000.0f, 8.0f);
    const float gy = std::fmod(dy + 6000.0f, 8.0f);
    if (gx < 1.0f || gy < 1.0f) {
        v = 6.0f;
    }
    // 1-px thin diagonal line across the upper-left quadrant
    if (dx < w * 0.5f && dy < h * 0.5f) {
        const float dist = std::fabs(dx - dy * 1.25f - 20.0f);
        if (dist < 0.6f) {
            v = 5.0f;
        }
    }
    return v;
}

BineFrameImage MakeFrameImage(const Image& img, VkImageLayout layout_before,
                              VkImageLayout layout_after, uint32_t slot_flags) {
    BineFrameImage fi{};
    fi.struct_size = sizeof(fi);
    fi.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
    fi.image = img.image;
    fi.view = img.view;
    fi.format = static_cast<uint32_t>(img.format);
    fi.width = img.width;
    fi.height = img.height;
    fi.layout_before = static_cast<uint32_t>(layout_before);
    fi.layout_after = static_cast<uint32_t>(layout_after);
    fi.quality = BINE_CHANNEL_QUALITY_EXACT;
    fi.slot_flags = slot_flags;
    return fi;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <libbine_upscaler.so>\n", argv[0]);
        return 2;
    }

    void* lib = ::dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::fprintf(stderr, "dlopen failed: %s\n", ::dlerror());
        return 1;
    }
    auto get_vtable = reinterpret_cast<BineFramePluginGetVtableFn>(
        reinterpret_cast<void (*)()>(::dlsym(lib, BINE_FRAME_PLUGIN_ENTRY_POINT)));
    const BineFramePluginVtable* plugin = get_vtable ? get_vtable() : nullptr;
    if (!plugin) {
        std::fprintf(stderr, "missing plugin vtable\n");
        return 1;
    }

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "taau-test", 1,
                          nullptr, 0, VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
        return 1;
    }

    uint32_t phys_count = 0;
    vkEnumeratePhysicalDevices(instance, &phys_count, nullptr);
    if (phys_count == 0) {
        return 1;
    }
    std::vector<VkPhysicalDevice> phys_list(phys_count);
    vkEnumeratePhysicalDevices(instance, &phys_count, phys_list.data());
    VkPhysicalDevice physical = phys_list[0];

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(physical, &props);

    uint32_t q_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &q_count, nullptr);
    std::vector<VkQueueFamilyProperties> q_props(q_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &q_count, q_props.data());
    uint32_t q_family = 0;
    for (uint32_t i = 0; i < q_count; ++i) {
        if ((q_props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
            q_family = i;
            break;
        }
    }

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = q_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice device = VK_NULL_HANDLE;
    if (vkCreateDevice(physical, &dci, nullptr, &device) != VK_SUCCESS) {
        return 1;
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, q_family, 0, &queue);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = q_family;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &cpci, nullptr, &pool);

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &cbai, &cmd);

    auto init_plugin = [&](void** out_ctx) {
        BineFrameHostInfo host{};
        host.struct_size = sizeof(host);
        host.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
        host.instance = instance;
        host.physical_device = physical;
        host.device = device;
        host.queue = queue;
        host.queue_family_index = q_family;
        host.get_instance_proc_addr = vkGetInstanceProcAddr;
        host.get_device_proc_addr = vkGetDeviceProcAddr;
        return plugin->init(&host, out_ctx) == static_cast<int32_t>(VK_SUCCESS);
    };

    auto run_static_test = [&](bool use_jitter, uint32_t frames, double* out_mse, double* out_psnr) {
        const uint32_t rw = 320, rh = 180, dw = 640, dh = 360;
        void* ctx = nullptr;
        if (!init_plugin(&ctx)) return false;

        Image color = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, rw, rh,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image depth = CreateImage(device, physical, VK_FORMAT_R32_SFLOAT, rw, rh,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image motion = CreateImage(device, physical, VK_FORMAT_R16G16_SFLOAT, rw, rh,
                                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image reactive = CreateImage(device, physical, VK_FORMAT_R8_UNORM, rw, rh,
                                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image output = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, dw, dh,
                                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

        Buffer color_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 8);
        Buffer depth_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 4);
        Buffer motion_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 4);
        Buffer react_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh);
        Buffer out_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(dw) * dh * 8);

        std::fill_n(static_cast<float*>(depth_stg.mapped), rw * rh, 0.5f);
        std::memset(motion_stg.mapped, 0, rw * rh * 4);
        std::memset(react_stg.mapped, 0, rw * rh);

        float prev_jx = 0.0f, prev_jy = 0.0f;
        for (uint32_t f = 0; f < frames; ++f) {
            float jx = 0.0f, jy = 0.0f;
            if (use_jitter) {
                HaltonJitter(f, 32u, &jx, &jy);
            }
            if (f == 0) {
                prev_jx = jx;
                prev_jy = jy;
            }
            auto* dst = static_cast<uint16_t*>(color_stg.mapped);
            for (uint32_t y = 0; y < rh; ++y) {
                for (uint32_t x = 0; x < rw; ++x) {
                    const float dx = (static_cast<float>(x) + 0.5f - jx) * 2.0f;
                    const float dy = (static_cast<float>(y) + 0.5f - jy) * 2.0f;
                    const float val = EvaluateStaticPattern(dx, dy, dw, dh);
                    const uint16_t h = FloatToHalf(val);
                    const size_t idx = (static_cast<size_t>(y) * rw + x) * 4;
                    dst[idx + 0] = h;
                    dst[idx + 1] = h;
                    dst[idx + 2] = h;
                    dst[idx + 3] = FloatToHalf(1.0f);
                }
            }

            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            vkBeginCommandBuffer(cmd, &bi);

            TransitionImage(cmd, color.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            TransitionImage(cmd, depth.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            TransitionImage(cmd, motion.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            TransitionImage(cmd, reactive.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            TransitionImage(cmd, output.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {rw, rh, 1};
            vkCmdCopyBufferToImage(cmd, color_stg.buffer, color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
            vkCmdCopyBufferToImage(cmd, depth_stg.buffer, depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
            vkCmdCopyBufferToImage(cmd, motion_stg.buffer, motion.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
            vkCmdCopyBufferToImage(cmd, react_stg.buffer, reactive.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

            TransitionImage(cmd, color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
            TransitionImage(cmd, depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
            TransitionImage(cmd, motion.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
            TransitionImage(cmd, reactive.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);

            BineUpscalerDispatchDesc desc{};
            desc.struct_size = sizeof(desc);
            desc.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
            desc.command_buffer = cmd;
            desc.tier = BINE_INPUT_TIER_PARTIAL_SYNTH;
            desc.frame_index = f;
            desc.inputs.struct_size = sizeof(desc.inputs);
            desc.inputs.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
            desc.inputs.colour = MakeFrameImage(color, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
            desc.inputs.depth = MakeFrameImage(depth, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ | BINE_FRAME_IMAGE_DEPTH);
            desc.inputs.motion_vectors = MakeFrameImage(motion, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
            desc.inputs.reactive_mask = MakeFrameImage(reactive, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
            desc.inputs.jitter_x = jx;
            desc.inputs.jitter_y = jy;
            desc.inputs.prev_jitter_x = prev_jx;
            desc.inputs.prev_jitter_y = prev_jy;
            desc.inputs.mv_scale_x = 1.0f;
            desc.inputs.mv_scale_y = 1.0f;
            desc.inputs.render_width = rw;
            desc.inputs.render_height = rh;
            desc.inputs.display_width = dw;
            desc.inputs.display_height = dh;
            desc.inputs.sharpness = 0.35f;
            desc.inputs.reset = (f == 0) ? 1u : 0u;
            desc.inputs.flags = BINE_FRAME_DISPATCH_MV_PIXEL_SPACE |
                                (f == 0 ? static_cast<uint32_t>(BINE_FRAME_DISPATCH_CAMERA_CUT) : 0u);
            desc.inputs.jitter_quality = use_jitter ? BINE_CHANNEL_QUALITY_ESTIMATED : BINE_CHANNEL_QUALITY_MISSING;
            desc.inputs.camera_quality = BINE_CHANNEL_QUALITY_EXACT;
            desc.output_colour = MakeFrameImage(output, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_WRITE);
            desc.output_region_width = dw;
            desc.output_region_height = dh;

            if (plugin->dispatch_upscaler(ctx, &desc) != BINE_FRAME_EVAL_EXECUTED) {
                std::fprintf(stderr, "dispatch_upscaler failed on frame %u\n", f);
                return false;
            }

            if (f + 1 == frames) {
                TransitionImage(cmd, output.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                VkBufferImageCopy rcopy{};
                rcopy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                rcopy.imageExtent = {dw, dh, 1};
                vkCmdCopyImageToBuffer(cmd, output.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out_stg.buffer, 1, &rcopy);
            }

            vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
            vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue);
            prev_jx = jx;
            prev_jy = jy;
        }

        const auto* out_h = static_cast<const uint16_t*>(out_stg.mapped);
        double mse = 0.0;
        size_t count = 0;
        for (uint32_t y = 4; y < dh - 4; ++y) {
            for (uint32_t x = 4; x < dw - 4; ++x) {
                const float ref = EvaluateStaticPattern(static_cast<float>(x) + 0.5f,
                                                        static_cast<float>(y) + 0.5f, dw, dh);
                const float got = HalfToFloat(out_h[(static_cast<size_t>(y) * dw + x) * 4]);
                const double d = static_cast<double>(got) - static_cast<double>(ref);
                mse += d * d;
                ++count;
            }
        }
        *out_mse = mse / static_cast<double>(count);
        *out_psnr = *out_mse <= 1e-12 ? 99.0 : 10.0 * std::log10(1.0 / *out_mse);

        DestroyBuffer(device, &color_stg);
        DestroyBuffer(device, &depth_stg);
        DestroyBuffer(device, &motion_stg);
        DestroyBuffer(device, &react_stg);
        DestroyBuffer(device, &out_stg);
        DestroyImage(device, &color);
        DestroyImage(device, &depth);
        DestroyImage(device, &motion);
        DestroyImage(device, &reactive);
        DestroyImage(device, &output);
        plugin->shutdown(ctx);
        return true;
    };

    double mse_single = 0, psnr_single = 0;
    double mse_nojit = 0, psnr_nojit = 0;
    double mse_taau = 0, psnr_taau = 0;
    if (!run_static_test(true, 1, &mse_single, &psnr_single) ||
        !run_static_test(false, 32, &mse_nojit, &psnr_nojit) ||
        !run_static_test(true, 32, &mse_taau, &psnr_taau)) {
        return 1;
    }
    std::printf("static single-frame: mse=%.6f psnr=%.3f dB\n", mse_single, psnr_single);
    std::printf("static jitter-off 32f: mse=%.6f psnr=%.3f dB\n", mse_nojit, psnr_nojit);
    std::printf("static TAAU jitter 32f: mse=%.6f psnr=%.3f dB\n", mse_taau, psnr_taau);

    if (!(mse_taau < mse_single * 0.65 && mse_taau < mse_nojit * 0.70)) {
        std::fprintf(stderr, "FAIL: TAAU did not beat single-frame and jitter-off sufficiently\n");
        return 1;
    }

    // 1b. Static aliased high-contrast HDR edge scene + camera micro-sway + debug_mode=3 weight check.
    {
        const uint32_t rw = 320, rh = 180, dw = 640, dh = 360;
        auto run_hdr_scene = [&](bool use_jitter, bool micro_sway, bool cel_shading, uint32_t frames,
                                 uint32_t debug_mode, double* out_tone_mse, double* out_tone_psnr,
                                 double* out_mean_w) -> bool {
            void* ctx = nullptr;
            if (!init_plugin(&ctx)) return false;

            Image color = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, rw, rh,
                                      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            Image depth = CreateImage(device, physical, VK_FORMAT_R32_SFLOAT, rw, rh,
                                      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            Image motion = CreateImage(device, physical, VK_FORMAT_R16G16_SFLOAT, rw, rh,
                                       VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            Image reactive = CreateImage(device, physical, VK_FORMAT_R8_UNORM, rw, rh,
                                         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            Image output = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, dw, dh,
                                       VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

            Buffer color_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 8);
            Buffer depth_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 4);
            Buffer motion_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 4);
            Buffer react_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh);
            Buffer out_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(dw) * dh * 8);

            std::fill_n(static_cast<float*>(depth_stg.mapped), rw * rh, 0.5f);
            std::memset(react_stg.mapped, 0, rw * rh);

            float prev_jx = 0.0f, prev_jy = 0.0f;
            float prev_cam_x = 0.0f, prev_cam_y = 0.0f;
            float final_cam_x = 0.0f, final_cam_y = 0.0f;
            for (uint32_t f = 0; f < frames; ++f) {
                float jx = 0.0f, jy = 0.0f;
                if (use_jitter) {
                    HaltonJitter(f, 32u, &jx, &jy);
                }
                const float cam_x = micro_sway ? (0.45f * std::sin(static_cast<float>(f) * 0.35f)) : 0.0f;
                const float cam_y = micro_sway ? (0.35f * std::cos(static_cast<float>(f) * 0.25f)) : 0.0f;
                if (f == 0) {
                    prev_jx = jx;
                    prev_jy = jy;
                    prev_cam_x = cam_x;
                    prev_cam_y = cam_y;
                }
                const float mv_rx = (cam_x - prev_cam_x) * 0.5f;
                const float mv_ry = (cam_y - prev_cam_y) * 0.5f;
                final_cam_x = cam_x;
                final_cam_y = cam_y;

                auto* dst = static_cast<uint16_t*>(color_stg.mapped);
                auto* m_dst = static_cast<uint16_t*>(motion_stg.mapped);
                const uint16_t mv_hx = FloatToHalf(mv_rx);
                const uint16_t mv_hy = FloatToHalf(mv_ry);
                for (uint32_t y = 0; y < rh; ++y) {
                    for (uint32_t x = 0; x < rw; ++x) {
                        const float dx = (static_cast<float>(x) + 0.5f - jx) * 2.0f - cam_x;
                        const float dy = (static_cast<float>(y) + 0.5f - jy) * 2.0f - cam_y;
                        const float val = EvaluateStaticHdrEdgePattern(dx, dy, dw, dh);
                        const uint16_t h = FloatToHalf(val);
                        const size_t p = static_cast<size_t>(y) * rw + x;
                        dst[p * 4 + 0] = h;
                        dst[p * 4 + 1] = h;
                        dst[p * 4 + 2] = h;
                        dst[p * 4 + 3] = FloatToHalf(1.0f);
                        m_dst[p * 2 + 0] = mv_hx;
                        m_dst[p * 2 + 1] = mv_hy;
                    }
                }

                vkResetCommandBuffer(cmd, 0);
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                            VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                vkBeginCommandBuffer(cmd, &bi);
                TransitionImage(cmd, color.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                TransitionImage(cmd, depth.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                TransitionImage(cmd, motion.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                TransitionImage(cmd, reactive.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                TransitionImage(cmd, output.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

                VkBufferImageCopy copy{};
                copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                copy.imageExtent = {rw, rh, 1};
                vkCmdCopyBufferToImage(cmd, color_stg.buffer, color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
                vkCmdCopyBufferToImage(cmd, depth_stg.buffer, depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
                vkCmdCopyBufferToImage(cmd, motion_stg.buffer, motion.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
                vkCmdCopyBufferToImage(cmd, react_stg.buffer, reactive.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

                TransitionImage(cmd, color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
                TransitionImage(cmd, depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
                TransitionImage(cmd, motion.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
                TransitionImage(cmd, reactive.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);

                BineUpscalerDispatchDesc desc{};
                desc.struct_size = sizeof(desc);
                desc.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
                desc.command_buffer = cmd;
                desc.tier = BINE_INPUT_TIER_PARTIAL_SYNTH;
                desc.frame_index = f;
                desc.inputs.struct_size = sizeof(desc.inputs);
                desc.inputs.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
                desc.inputs.colour = MakeFrameImage(color, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
                desc.inputs.depth = MakeFrameImage(depth, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ | BINE_FRAME_IMAGE_DEPTH);
                desc.inputs.motion_vectors = MakeFrameImage(motion, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
                desc.inputs.reactive_mask = MakeFrameImage(reactive, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
                desc.inputs.jitter_x = jx;
                desc.inputs.jitter_y = jy;
                desc.inputs.prev_jitter_x = prev_jx;
                desc.inputs.prev_jitter_y = prev_jy;
                desc.inputs.mv_scale_x = 1.0f;
                desc.inputs.mv_scale_y = 1.0f;
                desc.inputs.render_width = rw;
                desc.inputs.render_height = rh;
                desc.inputs.display_width = dw;
                desc.inputs.display_height = dh;
                desc.inputs.sharpness = 0.35f;
                desc.inputs.reset = (f == 0) ? 1u : 0u;
                desc.inputs.flags = BINE_FRAME_DISPATCH_MV_PIXEL_SPACE |
                                    (cel_shading ? static_cast<uint32_t>(BINE_FRAME_DISPATCH_CEL_SHADING_HINT) : 0u) |
                                    (f == 0 ? static_cast<uint32_t>(BINE_FRAME_DISPATCH_CAMERA_CUT) : 0u);
                desc.inputs.jitter_quality = use_jitter ? BINE_CHANNEL_QUALITY_ESTIMATED : BINE_CHANNEL_QUALITY_MISSING;
                desc.inputs.camera_quality = BINE_CHANNEL_QUALITY_EXACT;
                desc.inputs.reserved = (f + 1 == frames) ? debug_mode : 0u;
                desc.output_colour = MakeFrameImage(output, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_WRITE);
                desc.output_region_width = dw;
                desc.output_region_height = dh;
                if (plugin->dispatch_upscaler(ctx, &desc) != BINE_FRAME_EVAL_EXECUTED) {
                    return false;
                }
                if (f + 1 == frames) {
                    TransitionImage(cmd, output.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                    VkBufferImageCopy rcopy{};
                    rcopy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    rcopy.imageExtent = {dw, dh, 1};
                    vkCmdCopyImageToBuffer(cmd, output.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out_stg.buffer, 1, &rcopy);
                }
                vkEndCommandBuffer(cmd);
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
                vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
                vkQueueWaitIdle(queue);
                prev_jx = jx;
                prev_jy = jy;
                prev_cam_x = cam_x;
                prev_cam_y = cam_y;
            }

            const auto* out_h = static_cast<const uint16_t*>(out_stg.mapped);
            double tmse = 0.0;
            double sum_w = 0.0;
            size_t count = 0;
            for (uint32_t y = 8; y < dh - 8; ++y) {
                for (uint32_t x = 8; x < dw - 8; ++x) {
                    const float got = HalfToFloat(out_h[(static_cast<size_t>(y) * dw + x) * 4]);
                    if (debug_mode == 3) {
                        sum_w += static_cast<double>(got);
                    } else {
                        const float ref = EvaluateStaticHdrEdgePattern(
                            static_cast<float>(x) + 0.5f - final_cam_x,
                            static_cast<float>(y) + 0.5f - final_cam_y, dw, dh);
                        const double ref_t = static_cast<double>(ref) / (1.0 + static_cast<double>(ref));
                        const double got_t = static_cast<double>(got) / (1.0 + std::max(0.0, static_cast<double>(got)));
                        const double d = got_t - ref_t;
                        tmse += d * d;
                    }
                    ++count;
                }
            }
            if (out_tone_mse) *out_tone_mse = tmse / static_cast<double>(count);
            if (out_tone_psnr) *out_tone_psnr = (*out_tone_mse <= 1e-12) ? 99.0 : 10.0 * std::log10(1.0 / *out_tone_mse);
            if (out_mean_w) *out_mean_w = sum_w / static_cast<double>(count);

            DestroyBuffer(device, &color_stg);
            DestroyBuffer(device, &depth_stg);
            DestroyBuffer(device, &motion_stg);
            DestroyBuffer(device, &react_stg);
            DestroyBuffer(device, &out_stg);
            DestroyImage(device, &color);
            DestroyImage(device, &depth);
            DestroyImage(device, &motion);
            DestroyImage(device, &reactive);
            DestroyImage(device, &output);
            plugin->shutdown(ctx);
            return true;
        };

        double hdr_mse_nojit = 0, hdr_psnr_nojit = 0;
        double hdr_mse_taau = 0, hdr_psnr_taau = 0;
        double hdr_mse_cel = 0, hdr_psnr_cel = 0;
        double hdr_mse_sway = 0, hdr_psnr_sway = 0;
        double mean_hist_w = 0;
        if (!run_hdr_scene(false, false, false, 32, 0, &hdr_mse_nojit, &hdr_psnr_nojit, nullptr) ||
            !run_hdr_scene(true, false, false, 32, 0, &hdr_mse_taau, &hdr_psnr_taau, nullptr) ||
            !run_hdr_scene(true, false, true, 32, 0, &hdr_mse_cel, &hdr_psnr_cel, nullptr) ||
            !run_hdr_scene(true, true, false, 32, 0, &hdr_mse_sway, &hdr_psnr_sway, nullptr) ||
            !run_hdr_scene(true, false, false, 32, 3, nullptr, nullptr, &mean_hist_w)) {
            return 1;
        }
        std::printf("hdr-edge jitter-off 32f: tone_mse=%.6f tone_psnr=%.3f dB\n", hdr_mse_nojit, hdr_psnr_nojit);
        std::printf("hdr-edge TAAU jitter 32f: tone_mse=%.6f tone_psnr=%.3f dB\n", hdr_mse_taau, hdr_psnr_taau);
        std::printf("hdr-edge TAAU cel 32f: tone_mse=%.6f tone_psnr=%.3f dB\n", hdr_mse_cel, hdr_psnr_cel);
        std::printf("hdr-edge micro-sway 32f: tone_mse=%.6f tone_psnr=%.3f dB\n", hdr_mse_sway, hdr_psnr_sway);
        std::printf("hdr-edge debug_mode=3 mean_hist_w=%.3f\n", mean_hist_w);
        if (!(hdr_mse_taau < hdr_mse_nojit * 0.50 && hdr_mse_cel < hdr_mse_nojit * 0.50)) {
            std::fprintf(stderr, "FAIL: HDR edge TAAU did not beat jitter-off sufficiently\n");
            return 1;
        }
        if (!(hdr_mse_sway < hdr_mse_nojit * 0.60)) {
            std::fprintf(stderr, "FAIL: camera micro-sway lost convergence\n");
            return 1;
        }
        if (mean_hist_w < 0.85) {
            std::fprintf(stderr, "FAIL: debug_mode=3 mean_hist_w=%.3f < 0.85 on static scene\n", mean_hist_w);
            return 1;
        }
    }

    // 2. Moving bright box with exact motion vectors + Halton jitter: verify no ghosting in trail.
    {
        const uint32_t rw = 320, rh = 180, dw = 640, dh = 360;
        const uint32_t frames = 16;
        const float vx = 2.0f; // render px per frame (+4 display px per frame)
        const float box_w = 24.0f, box_h = 24.0f;
        const float start_x = 40.0f, box_y = 70.0f;
        void* ctx = nullptr;
        if (!init_plugin(&ctx)) return 1;

        Image color = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, rw, rh,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image depth = CreateImage(device, physical, VK_FORMAT_R32_SFLOAT, rw, rh,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image motion = CreateImage(device, physical, VK_FORMAT_R16G16_SFLOAT, rw, rh,
                                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image reactive = CreateImage(device, physical, VK_FORMAT_R8_UNORM, rw, rh,
                                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image output = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, dw, dh,
                                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

        Buffer color_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 8);
        Buffer depth_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 4);
        Buffer motion_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 4);
        Buffer react_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh);
        Buffer out_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(dw) * dh * 8);
        std::memset(react_stg.mapped, 0, rw * rh);

        float prev_jx = 0.0f, prev_jy = 0.0f;
        for (uint32_t f = 0; f < frames; ++f) {
            float jx = 0.0f, jy = 0.0f;
            HaltonJitter(f, 32u, &jx, &jy);
            if (f == 0) {
                prev_jx = jx;
                prev_jy = jy;
            }
            const float cur_x = start_x + vx * static_cast<float>(f);
            auto* c_dst = static_cast<uint16_t*>(color_stg.mapped);
            auto* d_dst = static_cast<float*>(depth_stg.mapped);
            auto* m_dst = static_cast<uint16_t*>(motion_stg.mapped);
            for (uint32_t y = 0; y < rh; ++y) {
                for (uint32_t x = 0; x < rw; ++x) {
                    const float rx = static_cast<float>(x) + 0.5f - jx;
                    const float ry = static_cast<float>(y) + 0.5f - jy;
                    const bool inside = rx >= cur_x && rx < cur_x + box_w &&
                                        ry >= box_y && ry < box_y + box_h;
                    const float val = inside ? 0.9f : 0.1f;
                    const uint16_t h = FloatToHalf(val);
                    const size_t idx = static_cast<size_t>(y) * rw + x;
                    c_dst[idx * 4 + 0] = h;
                    c_dst[idx * 4 + 1] = h;
                    c_dst[idx * 4 + 2] = h;
                    c_dst[idx * 4 + 3] = FloatToHalf(1.0f);
                    d_dst[idx] = inside ? 0.3f : 0.8f;
                    m_dst[idx * 2 + 0] = FloatToHalf(inside ? vx : 0.0f);
                    m_dst[idx * 2 + 1] = FloatToHalf(0.0f);
                }
            }

            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            vkBeginCommandBuffer(cmd, &bi);
            TransitionImage(cmd, color.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            TransitionImage(cmd, depth.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            TransitionImage(cmd, motion.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            TransitionImage(cmd, reactive.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            TransitionImage(cmd, output.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {rw, rh, 1};
            vkCmdCopyBufferToImage(cmd, color_stg.buffer, color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
            vkCmdCopyBufferToImage(cmd, depth_stg.buffer, depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
            vkCmdCopyBufferToImage(cmd, motion_stg.buffer, motion.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
            vkCmdCopyBufferToImage(cmd, react_stg.buffer, reactive.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

            TransitionImage(cmd, color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
            TransitionImage(cmd, depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
            TransitionImage(cmd, motion.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
            TransitionImage(cmd, reactive.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);

            BineUpscalerDispatchDesc desc{};
            desc.struct_size = sizeof(desc);
            desc.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
            desc.command_buffer = cmd;
            desc.tier = BINE_INPUT_TIER_PARTIAL_SYNTH;
            desc.frame_index = f;
            desc.inputs.struct_size = sizeof(desc.inputs);
            desc.inputs.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
            desc.inputs.colour = MakeFrameImage(color, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
            desc.inputs.depth = MakeFrameImage(depth, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ | BINE_FRAME_IMAGE_DEPTH);
            desc.inputs.motion_vectors = MakeFrameImage(motion, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
            desc.inputs.reactive_mask = MakeFrameImage(reactive, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
            desc.inputs.jitter_x = jx;
            desc.inputs.jitter_y = jy;
            desc.inputs.prev_jitter_x = prev_jx;
            desc.inputs.prev_jitter_y = prev_jy;
            desc.inputs.mv_scale_x = 1.0f;
            desc.inputs.mv_scale_y = 1.0f;
            desc.inputs.render_width = rw;
            desc.inputs.render_height = rh;
            desc.inputs.display_width = dw;
            desc.inputs.display_height = dh;
            desc.inputs.sharpness = 0.35f;
            desc.inputs.reset = (f == 0) ? 1u : 0u;
            desc.inputs.flags = BINE_FRAME_DISPATCH_MV_PIXEL_SPACE |
                                (f == 0 ? static_cast<uint32_t>(BINE_FRAME_DISPATCH_CAMERA_CUT) : 0u);
            desc.inputs.jitter_quality = BINE_CHANNEL_QUALITY_ESTIMATED;
            desc.inputs.camera_quality = BINE_CHANNEL_QUALITY_EXACT;
            desc.output_colour = MakeFrameImage(output, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_WRITE);
            desc.output_region_width = dw;
            desc.output_region_height = dh;
            if (plugin->dispatch_upscaler(ctx, &desc) != BINE_FRAME_EVAL_EXECUTED) {
                return 1;
            }
            if (f + 1 == frames) {
                TransitionImage(cmd, output.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                VkBufferImageCopy rcopy{};
                rcopy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                rcopy.imageExtent = {dw, dh, 1};
                vkCmdCopyImageToBuffer(cmd, output.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out_stg.buffer, 1, &rcopy);
            }
            vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
            vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue);
            prev_jx = jx;
            prev_jy = jy;
        }

        const auto* out_h = static_cast<const uint16_t*>(out_stg.mapped);
        const uint32_t final_disp_x = static_cast<uint32_t>((start_x + vx * (frames - 1)) * 2.0f);
        const uint32_t box_disp_y0 = static_cast<uint32_t>(box_y * 2.0f) + 4;
        const uint32_t box_disp_y1 = static_cast<uint32_t>((box_y + box_h) * 2.0f) - 4;
        float max_trail_err = 0.0f;
        for (uint32_t y = box_disp_y0; y < box_disp_y1; ++y) {
            // Check 4..20 display pixels behind the moving box's left edge
            for (uint32_t x = final_disp_x - 24; x < final_disp_x - 4; ++x) {
                const float got = HalfToFloat(out_h[(static_cast<size_t>(y) * dw + x) * 4]);
                max_trail_err = std::max(max_trail_err, std::fabs(got - 0.1f));
            }
        }
        std::printf("moving box max_trail_err=%.5f\n", max_trail_err);
        if (max_trail_err > 0.05f) {
            std::fprintf(stderr, "FAIL: ghosting in trail exceeded 0.05 (%.5f)\n", max_trail_err);
            return 1;
        }

        DestroyBuffer(device, &color_stg);
        DestroyBuffer(device, &depth_stg);
        DestroyBuffer(device, &motion_stg);
        DestroyBuffer(device, &react_stg);
        DestroyBuffer(device, &out_stg);
        DestroyImage(device, &color);
        DestroyImage(device, &depth);
        DestroyImage(device, &motion);
        DestroyImage(device, &reactive);
        DestroyImage(device, &output);
        plugin->shutdown(ctx);
    }

    // 3. 1920x1080 performance benchmark (960x540 -> 1920x1080)
    {
        const uint32_t rw = 960, rh = 540, dw = 1920, dh = 1080;
        void* ctx = nullptr;
        if (!init_plugin(&ctx)) return 1;

        Image color = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, rw, rh,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image depth = CreateImage(device, physical, VK_FORMAT_R32_SFLOAT, rw, rh,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image motion = CreateImage(device, physical, VK_FORMAT_R16G16_SFLOAT, rw, rh,
                                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image reactive = CreateImage(device, physical, VK_FORMAT_R8_UNORM, rw, rh,
                                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image output = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, dw, dh,
                                   VK_IMAGE_USAGE_STORAGE_BIT);

        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0,
                                   VK_QUERY_TYPE_TIMESTAMP, 2, 0};
        VkQueryPool qp = VK_NULL_HANDLE;
        vkCreateQueryPool(device, &qpci, nullptr, &qp);

        std::vector<double> us_samples;
        float prev_jx = 0.0f, prev_jy = 0.0f;
        for (uint32_t f = 0; f < 24; ++f) {
            float jx = 0.0f, jy = 0.0f;
            HaltonJitter(f, 32u, &jx, &jy);
            if (f == 0) { prev_jx = jx; prev_jy = jy; }

            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            vkBeginCommandBuffer(cmd, &bi);
            if (f == 0) {
                TransitionImage(cmd, color.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                TransitionImage(cmd, depth.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                TransitionImage(cmd, motion.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                TransitionImage(cmd, reactive.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                TransitionImage(cmd, output.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            }
            vkCmdResetQueryPool(cmd, qp, 0, 2);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);

            BineUpscalerDispatchDesc desc{};
            desc.struct_size = sizeof(desc);
            desc.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
            desc.command_buffer = cmd;
            desc.tier = BINE_INPUT_TIER_PARTIAL_SYNTH;
            desc.frame_index = f;
            desc.inputs.struct_size = sizeof(desc.inputs);
            desc.inputs.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
            desc.inputs.colour = MakeFrameImage(color, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
            desc.inputs.depth = MakeFrameImage(depth, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ | BINE_FRAME_IMAGE_DEPTH);
            desc.inputs.motion_vectors = MakeFrameImage(motion, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
            desc.inputs.reactive_mask = MakeFrameImage(reactive, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
            desc.inputs.jitter_x = jx;
            desc.inputs.jitter_y = jy;
            desc.inputs.prev_jitter_x = prev_jx;
            desc.inputs.prev_jitter_y = prev_jy;
            desc.inputs.mv_scale_x = 1.0f;
            desc.inputs.mv_scale_y = 1.0f;
            desc.inputs.render_width = rw;
            desc.inputs.render_height = rh;
            desc.inputs.display_width = dw;
            desc.inputs.display_height = dh;
            desc.inputs.sharpness = 0.35f;
            desc.inputs.reset = (f == 0) ? 1u : 0u;
            desc.inputs.flags = BINE_FRAME_DISPATCH_MV_PIXEL_SPACE;
            desc.inputs.jitter_quality = BINE_CHANNEL_QUALITY_ESTIMATED;
            desc.inputs.camera_quality = BINE_CHANNEL_QUALITY_EXACT;
            desc.output_colour = MakeFrameImage(output, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_WRITE);
            desc.output_region_width = dw;
            desc.output_region_height = dh;
            if (plugin->dispatch_upscaler(ctx, &desc) != BINE_FRAME_EVAL_EXECUTED) {
                return 1;
            }
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 1);
            vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
            vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue);
            uint64_t ts[2]{};
            vkGetQueryPoolResults(device, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            if (f >= 4 && props.limits.timestampPeriod > 0.0f) {
                const double ns = static_cast<double>(ts[1] - ts[0]) * props.limits.timestampPeriod;
                us_samples.push_back(ns / 1000.0);
            }
            prev_jx = jx;
            prev_jy = jy;
        }
        std::sort(us_samples.begin(), us_samples.end());
        const double median_us = us_samples.empty() ? 0.0 : us_samples[us_samples.size() / 2];
        std::printf("perf 1920x1080 (960x540->1920x1080): median=%.1f us/dispatch\n", median_us);

        vkDestroyQueryPool(device, qp, nullptr);
        DestroyImage(device, &color);
        DestroyImage(device, &depth);
        DestroyImage(device, &motion);
        DestroyImage(device, &reactive);
        DestroyImage(device, &output);
        plugin->shutdown(ctx);
    }

    // 4. Debug mode 2 (MV magnitude heatmap) test: 0 px -> black, 2 disp px -> green, >=4 disp px -> white.
    {
        const uint32_t rw = 32, rh = 32, dw = 64, dh = 64;
        void* ctx = nullptr;
        if (!init_plugin(&ctx)) {
            std::fprintf(stderr, "plugin->init failed for debug mode test\n");
            return 1;
        }
        Image color = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, rw, rh,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image depth = CreateImage(device, physical, VK_FORMAT_R32_SFLOAT, rw, rh,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image motion = CreateImage(device, physical, VK_FORMAT_R16G16_SFLOAT, rw, rh,
                                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image reactive = CreateImage(device, physical, VK_FORMAT_R8_UNORM, rw, rh,
                                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image output = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, dw, dh,
                                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        Buffer mv_stg = CreateStagingBuffer(device, physical, rw * rh * 4);
        Buffer out_stg = CreateStagingBuffer(device, physical, dw * dh * 8);

        uint16_t* mv_ptr = static_cast<uint16_t*>(mv_stg.mapped);
        for (uint32_t y = 0; y < rh; ++y) {
            for (uint32_t x = 0; x < rw; ++x) {
                float mx = 0.0f;
                if (x >= 21) {
                    mx = 3.0f; // 6.0 display px (>= 4 px -> white)
                } else if (x >= 10) {
                    mx = 1.0f; // 2.0 display px (t = 0.5 -> green)
                }
                const size_t idx = (y * rw + x) * 2;
                mv_ptr[idx + 0] = FloatToHalf(mx);
                mv_ptr[idx + 1] = FloatToHalf(0.0f);
            }
        }

        VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                     VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vkResetCommandBuffer(cmd, 0);
        vkBeginCommandBuffer(cmd, &cbi);
        TransitionImage(cmd, color.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        TransitionImage(cmd, depth.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        TransitionImage(cmd, motion.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        TransitionImage(cmd, reactive.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        TransitionImage(cmd, output.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        VkBufferImageCopy mv_copy{};
        mv_copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        mv_copy.imageExtent = {rw, rh, 1};
        vkCmdCopyBufferToImage(cmd, mv_stg.buffer, motion.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &mv_copy);
        TransitionImage(cmd, motion.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);

        BineUpscalerDispatchDesc desc{};
        desc.struct_size = sizeof(desc);
        desc.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
        desc.command_buffer = cmd;
        desc.tier = BINE_INPUT_TIER_PARTIAL_SYNTH;
        desc.frame_index = 0;
        desc.inputs.struct_size = sizeof(desc.inputs);
        desc.inputs.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
        desc.inputs.colour = MakeFrameImage(color, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
        desc.inputs.depth = MakeFrameImage(depth, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ | BINE_FRAME_IMAGE_DEPTH);
        desc.inputs.motion_vectors = MakeFrameImage(motion, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
        desc.inputs.reactive_mask = MakeFrameImage(reactive, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
        desc.inputs.mv_scale_x = 1.0f;
        desc.inputs.mv_scale_y = 1.0f;
        desc.inputs.render_width = rw;
        desc.inputs.render_height = rh;
        desc.inputs.display_width = dw;
        desc.inputs.display_height = dh;
        desc.inputs.sharpness = 0.35f;
        desc.inputs.reset = 1u;
        desc.inputs.flags = BINE_FRAME_DISPATCH_MV_PIXEL_SPACE;
        desc.inputs.jitter_quality = BINE_CHANNEL_QUALITY_MISSING;
        desc.inputs.camera_quality = BINE_CHANNEL_QUALITY_EXACT;
        desc.inputs.reserved = 2u; // debug mode 2: MV magnitude heatmap
        desc.output_colour = MakeFrameImage(output, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_WRITE);
        desc.output_region_width = dw;
        desc.output_region_height = dh;
        if (plugin->dispatch_upscaler(ctx, &desc) != BINE_FRAME_EVAL_EXECUTED) {
            std::fprintf(stderr, "debug mode 2 dispatch failed\n");
            return 1;
        }
        TransitionImage(cmd, output.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy out_copy{};
        out_copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        out_copy.imageExtent = {dw, dh, 1};
        vkCmdCopyImageToBuffer(cmd, output.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out_stg.buffer, 1, &out_copy);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);

        const uint16_t* out_ptr = static_cast<const uint16_t*>(out_stg.mapped);
        const auto check_px = [&](uint32_t px, uint32_t py, float er, float eg, float eb, const char* label) -> bool {
            const size_t idx = (py * dw + px) * 4;
            const float r = HalfToFloat(out_ptr[idx + 0]);
            const float g = HalfToFloat(out_ptr[idx + 1]);
            const float b = HalfToFloat(out_ptr[idx + 2]);
            if (std::fabs(r - er) > 0.02f || std::fabs(g - eg) > 0.02f || std::fabs(b - eb) > 0.02f) {
                std::fprintf(stderr, "debug mode 2 %s (%u,%u): got (%.3f, %.3f, %.3f), expected (%.3f, %.3f, %.3f)\n",
                             label, px, py, r, g, b, er, eg, eb);
                return false;
            }
            return true;
        };
        const bool ok = check_px(4, 32, 0.0f, 0.0f, 0.0f, "zero_mv") &&
                        check_px(30, 32, 0.0f, 1.0f, 0.2f, "mid_mv_2px") &&
                        check_px(54, 32, 1.0f, 1.0f, 1.0f, "high_mv_6px");
        DestroyBuffer(device, &mv_stg);
        DestroyBuffer(device, &out_stg);
        DestroyImage(device, &color);
        DestroyImage(device, &depth);
        DestroyImage(device, &motion);
        DestroyImage(device, &reactive);
        DestroyImage(device, &output);
        plugin->shutdown(ctx);
        if (!ok) {
            return 1;
        }
        std::printf("debug_mode=2 heatmap probe: OK (0px=black, 2px=green, >=4px=white)\n");
    }

    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    ::dlclose(lib);
    std::printf("test_upscaler_taau: OK\n");
    return 0;
}
