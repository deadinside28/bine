// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: MIT
//
// test_upscaler_fsr3: focused Vulkan compute test for the FSR 3.1.4 backend
// (libbine_upscaler_fsr3.so loaded by libbine_upscaler.so via upscaler_backend=fsr3).
//
// Tests:
//   1. Static high-frequency pattern (320x180 -> 640x360, 32 frames, Halton(2,3) jitter):
//      compares jitter-off vs jitter-on with both candidate jitter sign conventions (+1 and -1).
//   2. Moving bright box (320x180 -> 640x360, 16 frames, exact pixel-space MV + Halton jitter):
//      compares both candidate MV sign conventions (-1 and +1) for ghosting/trails.
//   3. GPU timestamp benchmarks + CPU init/resize cost at:
//      - 960x540 -> 1920x1080
//      - 640x400 -> 1280x800 (Deck-like)
//   4. Fallback to built-in spatial when upscaler_backend points to a missing library.

#define BINE_FRAME_PLUGIN_INCLUDE_VULKAN
#include "bine/frame_plugin.h"

#include <algorithm>
#include <chrono>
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

float EvaluateStaticPattern(float dx, float dy, uint32_t disp_w, uint32_t disp_h) {
    const float w = static_cast<float>(disp_w);
    const float h = static_cast<float>(disp_h);
    float v = 0.1f;
    const float gx = std::fmod(dx + 6000.0f, 6.0f);
    const float gy = std::fmod(dy + 6000.0f, 6.0f);
    if (gx < 1.0f || gy < 1.0f) {
        v = 0.9f;
    }
    if (dx < w * 0.5f && dy < h * 0.5f) {
        const float sx = std::fmod(dx + 6000.0f, 3.0f);
        v = (sx < 1.5f) ? 0.9f : 0.1f;
    }
    if (dx >= w * 0.5f) {
        const float cx = dx - w * 0.75f;
        const float cy = dy - h * 0.5f;
        const float r = std::sqrt(cx * cx + cy * cy);
        const float ring = std::fmod(r, 5.0f);
        v = (ring < 1.5f) ? 0.95f : 0.08f;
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

void LogCallback(void* /*user_data*/, int /*level*/, const char* message) {
    if (message != nullptr) {
        std::printf("[plugin] %s\n", message);
    }
}

void MakePerspectiveProj(float fov_v_rad, float aspect, float near_z, float far_z, float out[16]) {
    std::memset(out, 0, sizeof(float) * 16);
    const float f = 1.0f / std::tan(fov_v_rad * 0.5f);
    out[0] = f / aspect;
    out[5] = f;
    out[10] = far_z / (near_z - far_z);
    out[11] = -1.0f;
    out[14] = (far_z * near_z) / (near_z - far_z);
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

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "fsr3-test", 1,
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
    VkPhysicalDeviceFeatures supported_feats{};
    vkGetPhysicalDeviceFeatures(physical, &supported_feats);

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

    VkPhysicalDeviceFeatures enabled_feats{};
    enabled_feats.shaderStorageImageWriteWithoutFormat =
        supported_feats.shaderStorageImageWriteWithoutFormat;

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
    dci.pEnabledFeatures = &enabled_feats;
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

    auto init_plugin = [&](const char* backend_spec, void** out_ctx) {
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
        host.log_fn = LogCallback;
        host.upscaler_backend = backend_spec;
        return plugin->init(&host, out_ctx) == static_cast<int32_t>(VK_SUCCESS);
    };

    const bool only_jitter_reg = std::getenv("BINE_TEST_ONLY_JITTER_REG") != nullptr;
    // 1. Static analytic pattern: jitter-off vs jitter-on (+1 and -1 sign conventions).
    auto run_static_fsr3 = [&](bool use_jitter, const char* jitter_sign_env, double* out_mse,
                               double* out_psnr) -> bool {
        if (jitter_sign_env != nullptr) {
            ::setenv("BINE_FSR3_JITTER_SIGN", jitter_sign_env, 1);
        } else {
            ::unsetenv("BINE_FSR3_JITTER_SIGN");
        }
        const uint32_t rw = 320, rh = 180, dw = 640, dh = 360, frames = 32;
        void* ctx = nullptr;
        if (!init_plugin("fsr3", &ctx)) return false;

        Image color = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, rw, rh,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image depth = CreateImage(device, physical, VK_FORMAT_R32_SFLOAT, rw, rh,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image motion = CreateImage(device, physical, VK_FORMAT_R16G16_SFLOAT, rw, rh,
                                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image reactive = CreateImage(device, physical, VK_FORMAT_R8_UNORM, rw, rh,
                                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image output = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, dw, dh,
                                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

        Buffer color_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 8);
        Buffer depth_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 4);
        Buffer motion_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 4);
        Buffer react_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh);
        Buffer out_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(dw) * dh * 8);

        std::fill_n(static_cast<float*>(depth_stg.mapped), rw * rh, 0.5f);
        std::memset(motion_stg.mapped, 0, rw * rh * 4);
        std::memset(react_stg.mapped, 0, rw * rh);

        float proj[16]{};
        MakePerspectiveProj(1.0472f, 16.0f / 9.0f, 0.1f, 1000.0f, proj);

        float prev_jx = 0.0f, prev_jy = 0.0f;
        for (uint32_t f = 0; f < frames; ++f) {
            float jx = 0.0f, jy = 0.0f;
            if (use_jitter) {
                HaltonJitter(f, 32u, &jx, &jy);
            }
            if (f == 0) { prev_jx = jx; prev_jy = jy; }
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
            desc.dt_seconds = 1.0f / 60.0f;
            desc.pre_exposure = 1.0f;
            desc.near_plane = 0.1f;
            desc.far_plane = 1000.0f;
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
            desc.inputs.sharpness = 0.0f;
            desc.inputs.reset = (f == 0) ? 1u : 0u;
            desc.inputs.flags = BINE_FRAME_DISPATCH_HDR | BINE_FRAME_DISPATCH_MV_PIXEL_SPACE |
                                (f == 0 ? static_cast<uint32_t>(BINE_FRAME_DISPATCH_CAMERA_CUT) : 0u);
            desc.inputs.jitter_quality = use_jitter ? BINE_CHANNEL_QUALITY_ESTIMATED : BINE_CHANNEL_QUALITY_MISSING;
            desc.inputs.camera_quality = BINE_CHANNEL_QUALITY_EXACT;
            std::memcpy(desc.inputs.camera_proj, proj, sizeof(proj));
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

    if (!only_jitter_reg) {
    double mse_nojit = 0, psnr_nojit = 0;
    double mse_pos = 0, psnr_pos = 0;
    double mse_neg = 0, psnr_neg = 0;
    if (!run_static_fsr3(false, nullptr, &mse_nojit, &psnr_nojit) ||
        !run_static_fsr3(true, "1", &mse_pos, &psnr_pos) ||
        !run_static_fsr3(true, "-1", &mse_neg, &psnr_neg)) {
        return 1;
    }
    ::unsetenv("BINE_FSR3_JITTER_SIGN");
    std::printf("fsr3 static jitter-off 32f: mse=%.6f psnr=%.3f dB\n", mse_nojit, psnr_nojit);
    std::printf("fsr3 static jitter-on (+1) 32f: mse=%.6f psnr=%.3f dB\n", mse_pos, psnr_pos);
    std::printf("fsr3 static jitter-on (-1) 32f: mse=%.6f psnr=%.3f dB\n", mse_neg, psnr_neg);
    if (!(psnr_pos > psnr_nojit + 0.8 && psnr_pos > psnr_neg + 1.5)) {
        std::fprintf(stderr, "FAIL: +1 jitter sign did not beat jitter-off and -1 sufficiently\n");
        return 1;
    }

    // 2. Moving bright box (trail check) + moving full-screen pattern (MV sign check: -1 vs +1).
    auto run_moving_fsr3 = [&](const char* mv_sign_env, bool full_pattern,
                               float* out_trail_err, double* out_psnr) -> bool {
        ::setenv("BINE_FSR3_MV_SIGN", mv_sign_env, 1);
        const uint32_t rw = 320, rh = 180, dw = 640, dh = 360, frames = 32;
        const float vx = full_pattern ? 0.5f : 2.0f;
        const float vy = full_pattern ? 0.25f : 0.0f;
        const float box_w = 24.0f, box_h = 24.0f, start_x = 40.0f, box_y = 70.0f;
        void* ctx = nullptr;
        if (!init_plugin("fsr3", &ctx)) return false;

        Image color = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, rw, rh,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image depth = CreateImage(device, physical, VK_FORMAT_R32_SFLOAT, rw, rh,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image motion = CreateImage(device, physical, VK_FORMAT_R16G16_SFLOAT, rw, rh,
                                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image reactive = CreateImage(device, physical, VK_FORMAT_R8_UNORM, rw, rh,
                                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image output = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, dw, dh,
                                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

        Buffer color_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 8);
        Buffer depth_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 4);
        Buffer motion_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 4);
        Buffer react_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh);
        Buffer out_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(dw) * dh * 8);
        std::memset(react_stg.mapped, 0, rw * rh);

        float prev_jx = 0.0f, prev_jy = 0.0f;
        for (uint32_t f = 0; f < frames; ++f) {
            float jx = 0.0f, jy = 0.0f;
            if (!full_pattern) {
                HaltonJitter(f, 32u, &jx, &jy);
            }
            if (f == 0) { prev_jx = jx; prev_jy = jy; }
            const float cur_x = start_x + vx * static_cast<float>(f);
            const float shift_x = vx * static_cast<float>(f);
            const float shift_y = vy * static_cast<float>(f);
            auto* c_dst = static_cast<uint16_t*>(color_stg.mapped);
            auto* d_dst = static_cast<float*>(depth_stg.mapped);
            auto* m_dst = static_cast<uint16_t*>(motion_stg.mapped);
            for (uint32_t y = 0; y < rh; ++y) {
                for (uint32_t x = 0; x < rw; ++x) {
                    const float rx = static_cast<float>(x) + 0.5f - jx;
                    const float ry = static_cast<float>(y) + 0.5f - jy;
                    const size_t idx = static_cast<size_t>(y) * rw + x;
                    if (full_pattern) {
                        const float val = EvaluateStaticPattern(
                            (rx - shift_x) * 2.0f, (ry - shift_y) * 2.0f, dw, dh);
                        const uint16_t h = FloatToHalf(val);
                        c_dst[idx * 4 + 0] = h;
                        c_dst[idx * 4 + 1] = h;
                        c_dst[idx * 4 + 2] = h;
                        c_dst[idx * 4 + 3] = FloatToHalf(1.0f);
                        d_dst[idx] = 0.5f;
                        m_dst[idx * 2 + 0] = FloatToHalf(vx);
                        m_dst[idx * 2 + 1] = FloatToHalf(vy);
                    } else {
                        const bool inside = rx >= cur_x && rx < cur_x + box_w &&
                                            ry >= box_y && ry < box_y + box_h;
                        const float val = inside ? 0.9f : 0.1f;
                        const uint16_t h = FloatToHalf(val);
                        c_dst[idx * 4 + 0] = h;
                        c_dst[idx * 4 + 1] = h;
                        c_dst[idx * 4 + 2] = h;
                        c_dst[idx * 4 + 3] = FloatToHalf(1.0f);
                        d_dst[idx] = inside ? 0.3f : 0.8f;
                        m_dst[idx * 2 + 0] = FloatToHalf(inside ? vx : 0.0f);
                        m_dst[idx * 2 + 1] = FloatToHalf(0.0f);
                    }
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
            desc.dt_seconds = 1.0f / 60.0f;
            desc.pre_exposure = 1.0f;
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
            desc.inputs.sharpness = 0.0f;
            desc.inputs.reset = (f == 0) ? 1u : 0u;
            desc.inputs.flags = BINE_FRAME_DISPATCH_HDR | BINE_FRAME_DISPATCH_MV_PIXEL_SPACE |
                                (f == 0 ? static_cast<uint32_t>(BINE_FRAME_DISPATCH_CAMERA_CUT) : 0u);
            desc.inputs.jitter_quality = full_pattern ? BINE_CHANNEL_QUALITY_MISSING : BINE_CHANNEL_QUALITY_ESTIMATED;
            desc.inputs.camera_quality = BINE_CHANNEL_QUALITY_EXACT;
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
        }

        const auto* out_h = static_cast<const uint16_t*>(out_stg.mapped);
        if (full_pattern) {
            const float shift_x = vx * static_cast<float>(frames - 1);
            const float shift_y = vy * static_cast<float>(frames - 1);
            double mse = 0.0;
            size_t count = 0;
            for (uint32_t y = 24; y < dh - 24; ++y) {
                for (uint32_t x = 40; x < dw - 24; ++x) {
                    const float ref = EvaluateStaticPattern(
                        static_cast<float>(x) + 0.5f - shift_x * 2.0f,
                        static_cast<float>(y) + 0.5f - shift_y * 2.0f, dw, dh);
                    const float got = HalfToFloat(out_h[(static_cast<size_t>(y) * dw + x) * 4]);
                    const double d = static_cast<double>(got) - static_cast<double>(ref);
                    mse += d * d;
                    ++count;
                }
            }
            mse /= static_cast<double>(count);
            if (out_psnr) *out_psnr = mse <= 1e-12 ? 99.0 : 10.0 * std::log10(1.0 / mse);
        } else {
            const uint32_t final_disp_x = static_cast<uint32_t>((start_x + vx * (frames - 1)) * 2.0f);
            const uint32_t box_disp_y0 = static_cast<uint32_t>(box_y * 2.0f) + 4;
            const uint32_t box_disp_y1 = static_cast<uint32_t>((box_y + box_h) * 2.0f) - 4;
            float max_trail_err = 0.0f;
            for (uint32_t y = box_disp_y0; y < box_disp_y1; ++y) {
                for (uint32_t x = final_disp_x - 24; x < final_disp_x - 4; ++x) {
                    const float got = HalfToFloat(out_h[(static_cast<size_t>(y) * dw + x) * 4]);
                    max_trail_err = std::max(max_trail_err, std::fabs(got - 0.1f));
                }
            }
            if (out_trail_err) *out_trail_err = max_trail_err;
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
        return true;
    };

    float trail_neg = 0.0f;
    double cam_psnr_neg = 0.0, cam_psnr_pos = 0.0;
    if (!run_moving_fsr3("-1", false, &trail_neg, nullptr) ||
        !run_moving_fsr3("-1", true, nullptr, &cam_psnr_neg) ||
        !run_moving_fsr3("1", true, nullptr, &cam_psnr_pos)) {
        return 1;
    }
    ::unsetenv("BINE_FSR3_MV_SIGN");
    std::printf("fsr3 moving box mv_sign=-1 max_trail_err=%.5f\n", trail_neg);
    std::printf("fsr3 moving camera mv_sign=-1 psnr=%.6f dB\n", cam_psnr_neg);
    std::printf("fsr3 moving camera mv_sign=+1 psnr=%.6f dB\n", cam_psnr_pos);
    if (trail_neg > 0.05f || cam_psnr_neg <= cam_psnr_pos) {
        std::fprintf(stderr, "FAIL: mv_sign=-1 did not beat +1 or had trail ghosting\n");
        return 1;
    }

    // 3. Perf + init/resize cost at 960x540->1920x1080 and 640x400->1280x800.
    auto run_perf = [&](void* ctx, uint32_t rw, uint32_t rh, uint32_t dw, uint32_t dh,
                        const char* label) -> bool {
        Image color = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, rw, rh,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image depth = CreateImage(device, physical, VK_FORMAT_R32_SFLOAT, rw, rh,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image motion = CreateImage(device, physical, VK_FORMAT_R16G16_SFLOAT, rw, rh,
                                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image reactive = CreateImage(device, physical, VK_FORMAT_R8_UNORM, rw, rh,
                                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image output = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, dw, dh,
                                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0,
                                   VK_QUERY_TYPE_TIMESTAMP, 2, 0};
        VkQueryPool qp = VK_NULL_HANDLE;
        vkCreateQueryPool(device, &qpci, nullptr, &qp);

        std::vector<double> us_samples;
        double first_dispatch_cpu_ms = 0.0;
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
            desc.dt_seconds = 1.0f / 60.0f;
            desc.pre_exposure = 1.0f;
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
            desc.inputs.flags = BINE_FRAME_DISPATCH_HDR | BINE_FRAME_DISPATCH_MV_PIXEL_SPACE;
            desc.inputs.jitter_quality = BINE_CHANNEL_QUALITY_ESTIMATED;
            desc.inputs.camera_quality = BINE_CHANNEL_QUALITY_EXACT;
            desc.output_colour = MakeFrameImage(output, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_WRITE);
            desc.output_region_width = dw;
            desc.output_region_height = dh;

            const auto t0 = std::chrono::steady_clock::now();
            if (plugin->dispatch_upscaler(ctx, &desc) != BINE_FRAME_EVAL_EXECUTED) {
                return false;
            }
            const auto t1 = std::chrono::steady_clock::now();
            if (f == 0) {
                first_dispatch_cpu_ms =
                    std::chrono::duration<double, std::milli>(t1 - t0).count();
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
        std::printf("fsr3 perf %s (%ux%u->%ux%u): median=%.1f us/dispatch, first_cpu=%.2f ms\n",
                    label, rw, rh, dw, dh, median_us, first_dispatch_cpu_ms);

        vkDestroyQueryPool(device, qp, nullptr);
        DestroyImage(device, &color);
        DestroyImage(device, &depth);
        DestroyImage(device, &motion);
        DestroyImage(device, &reactive);
        DestroyImage(device, &output);
        return true;
    };

    {
        void* ctx = nullptr;
        if (!init_plugin("fsr3", &ctx)) return 1;
        if (!run_perf(ctx, 640, 400, 1280, 800, "deck_init")) return 1;
        // Resize up to 1080p on the same context to measure resize cost.
        if (!run_perf(ctx, 960, 540, 1920, 1080, "1080p_resize")) return 1;
        plugin->shutdown(ctx);
    }
    }

    // 4. Fallback test: missing backend library falls back to built-in spatial.
    {
        void* ctx = nullptr;
        if (!init_plugin("/nonexistent/libbine_missing.so", &ctx)) return 1;
        const uint32_t rw = 64, rh = 64, dw = 128, dh = 128;
        Image color = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, rw, rh, VK_IMAGE_USAGE_SAMPLED_BIT);
        Image depth = CreateImage(device, physical, VK_FORMAT_R32_SFLOAT, rw, rh, VK_IMAGE_USAGE_SAMPLED_BIT);
        Image output = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, dw, dh, VK_IMAGE_USAGE_STORAGE_BIT);

        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vkBeginCommandBuffer(cmd, &bi);
        TransitionImage(cmd, color.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        TransitionImage(cmd, depth.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        TransitionImage(cmd, output.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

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
        desc.inputs.render_width = rw;
        desc.inputs.render_height = rh;
        desc.inputs.display_width = dw;
        desc.inputs.display_height = dh;
        desc.inputs.reset = 1u;
        desc.output_colour = MakeFrameImage(output, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_WRITE);
        desc.output_region_width = dw;
        desc.output_region_height = dh;

        const BineFrameEvalStatus status = plugin->dispatch_upscaler(ctx, &desc);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        DestroyImage(device, &color);
        DestroyImage(device, &depth);
        DestroyImage(device, &output);
        plugin->shutdown(ctx);
        if (status != BINE_FRAME_EVAL_EXECUTED) {
            std::fprintf(stderr, "FAIL: fallback to built-in spatial failed (%d)\n", static_cast<int>(status));
            return 1;
        }
        std::printf("fsr3 fallback on missing backend: OK\n");
    }

    // 5. Explicit Native AA (1:1) gating & preset switches (0.50 -> 0.33 -> 1.00 -> 0.50).
    // === METAPHOR_NATIVE_AA_AND_JITTER_REGISTRATION_TESTS ===
    const char* temporal_backend_spec = std::getenv("BINE_TEST_TEMPORAL_BACKEND");
    if (temporal_backend_spec == nullptr || temporal_backend_spec[0] == '\0') {
        temporal_backend_spec = "fsr3";
    }
    auto fsr31_phases = [](uint32_t rw, uint32_t dw) -> uint32_t {
        if (rw == 0 || dw == 0) return 8u;
        const float ratio = static_cast<float>(dw) / static_cast<float>(rw);
        return std::max(8u, static_cast<uint32_t>(8.0f * ratio * ratio));
    };
    if (fsr31_phases(1920, 1920) != 8u || fsr31_phases(960, 1920) != 32u ||
        fsr31_phases(634, 1920) != 73u) {
        std::fprintf(stderr, "FAIL: FSR 3.1 Halton phase formula mismatch\n");
        return 1;
    }

    // 5a. Missing/unusable backend at 1:1 and spatial-only at 1:1 MUST decline cleanly, and
    //     output < render MUST always decline cleanly.
    {
        void* missing_ctx = nullptr;
        if (!init_plugin("/nonexistent/libbine_missing.so", &missing_ctx)) return 1;
        Image c1 = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, 128, 128, VK_IMAGE_USAGE_SAMPLED_BIT);
        Image d1 = CreateImage(device, physical, VK_FORMAT_R32_SFLOAT, 128, 128, VK_IMAGE_USAGE_SAMPLED_BIT);
        Image o1 = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, 128, 128, VK_IMAGE_USAGE_STORAGE_BIT);
        Image o_small = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, 64, 64, VK_IMAGE_USAGE_STORAGE_BIT);

        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vkBeginCommandBuffer(cmd, &bi);
        TransitionImage(cmd, c1.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        TransitionImage(cmd, d1.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        TransitionImage(cmd, o1.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        TransitionImage(cmd, o_small.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

        BineUpscalerDispatchDesc desc{};
        desc.struct_size = sizeof(desc);
        desc.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
        desc.command_buffer = cmd;
        desc.tier = BINE_INPUT_TIER_PARTIAL_SYNTH;
        desc.inputs.struct_size = sizeof(desc.inputs);
        desc.inputs.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
        desc.inputs.colour = MakeFrameImage(c1, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
        desc.inputs.depth = MakeFrameImage(d1, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ | BINE_FRAME_IMAGE_DEPTH);
        desc.inputs.render_width = 128;
        desc.inputs.render_height = 128;
        desc.inputs.display_width = 128;
        desc.inputs.display_height = 128;
        desc.inputs.camera_quality = BINE_CHANNEL_QUALITY_EXACT;
        desc.inputs.reset = 1u;
        desc.output_colour = MakeFrameImage(o1, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_WRITE);

        // Missing temporal backend at 1:1 must NOT run spatial blur fallback.
        const BineFrameEvalStatus st_missing_1to1 = plugin->dispatch_upscaler(missing_ctx, &desc);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        plugin->shutdown(missing_ctx);
        if (st_missing_1to1 != BINE_FRAME_EVAL_FALLBACK_NATIVE) {
            std::fprintf(stderr, "FAIL: 1:1 with missing backend did not fall back (%d)\n",
                         static_cast<int>(st_missing_1to1));
            return 1;
        }

        // Spatial-only (no camera, no 2D motion) and output < render on usable backend must reject.
        void* temp_ctx = nullptr;
        if (!init_plugin(temporal_backend_spec, &temp_ctx)) return 1;
        vkResetCommandBuffer(cmd, 0);
        vkBeginCommandBuffer(cmd, &bi);
        desc.inputs.camera_quality = BINE_CHANNEL_QUALITY_MISSING;
        const BineFrameEvalStatus st_spatial_1to1 = plugin->dispatch_upscaler(temp_ctx, &desc);

        desc.inputs.camera_quality = BINE_CHANNEL_QUALITY_EXACT;
        desc.inputs.display_width = 64;
        desc.inputs.display_height = 64;
        desc.output_colour = MakeFrameImage(o_small, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_WRITE);
        const BineFrameEvalStatus st_downscale = plugin->dispatch_upscaler(temp_ctx, &desc);
        vkEndCommandBuffer(cmd);
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        plugin->shutdown(temp_ctx);

        DestroyImage(device, &c1);
        DestroyImage(device, &d1);
        DestroyImage(device, &o1);
        DestroyImage(device, &o_small);
        if (st_spatial_1to1 != BINE_FRAME_EVAL_FALLBACK_NATIVE ||
            st_downscale != BINE_FRAME_EVAL_FALLBACK_NATIVE) {
            std::fprintf(stderr, "FAIL: expected fallback on spatial 1:1 (%d) and downscale (%d)\n",
                         static_cast<int>(st_spatial_1to1), static_cast<int>(st_downscale));
            return 1;
        }
        std::printf("fsr3 1:1 rejection gates (missing_backend, spatial_only, output<render): OK\n");
    }

    // 5b. Preset switch sequence 0.50 -> 0.33 -> 1.00 (Native AA 1920x1080->1920x1080) -> 0.50
    //     with history reset on each transition.
    {
        void* ctx = nullptr;
        if (!init_plugin(temporal_backend_spec, &ctx)) return 1;
        struct PresetStep {
            uint32_t rw;
            uint32_t rh;
            uint32_t frames;
            const char* name;
        };
        const PresetStep steps[] = {
            {960, 540, 3, "0.50_perf"},
            {634, 356, 3, "0.33_ultra_perf"},
            {1920, 1080, 8, "1.00_native_aa"},
            {960, 540, 3, "0.50_perf_back"},
        };
        const uint32_t dw = 1920, dh = 1080;
        Image output = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, dw, dh,
                                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        uint64_t fidx = 0;
        for (const PresetStep& step : steps) {
            Image color = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, step.rw,
                                      step.rh, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            Image depth = CreateImage(device, physical, VK_FORMAT_R32_SFLOAT, step.rw, step.rh,
                                      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            Image motion = CreateImage(device, physical, VK_FORMAT_R16G16_SFLOAT, step.rw, step.rh,
                                       VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            const uint32_t phases = fsr31_phases(step.rw, dw);
            float prev_jx = 0.0f, prev_jy = 0.0f;
            for (uint32_t i = 0; i < step.frames; ++i, ++fidx) {
                float jx = 0.0f, jy = 0.0f;
                HaltonJitter(i, phases, &jx, &jy);
                if (i == 0) {
                    prev_jx = jx;
                    prev_jy = jy;
                }
                vkResetCommandBuffer(cmd, 0);
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                            VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                vkBeginCommandBuffer(cmd, &bi);
                if (i == 0) {
                    TransitionImage(cmd, color.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                    TransitionImage(cmd, depth.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                    TransitionImage(cmd, motion.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                    const VkClearColorValue cc{{0.35f, 0.45f, 0.55f, 1.0f}};
                    const VkClearColorValue zm{{0.0f, 0.0f, 0.0f, 0.0f}};
                    const VkClearColorValue dc{{0.5f, 0.0f, 0.0f, 0.0f}};
                    const VkImageSubresourceRange rg{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    vkCmdClearColorImage(cmd, color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cc, 1, &rg);
                    vkCmdClearColorImage(cmd, depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &dc, 1, &rg);
                    vkCmdClearColorImage(cmd, motion.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zm, 1, &rg);
                    TransitionImage(cmd, color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
                    TransitionImage(cmd, depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
                    TransitionImage(cmd, motion.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
                    if (fidx == 0) {
                        TransitionImage(cmd, output.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                    }
                }
                BineUpscalerDispatchDesc desc{};
                desc.struct_size = sizeof(desc);
                desc.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
                desc.command_buffer = cmd;
                desc.tier = BINE_INPUT_TIER_PARTIAL_SYNTH;
                desc.frame_index = fidx;
                desc.dt_seconds = 1.0f / 60.0f;
                desc.pre_exposure = 1.0f;
                desc.inputs.struct_size = sizeof(desc.inputs);
                desc.inputs.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
                desc.inputs.colour = MakeFrameImage(color, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
                desc.inputs.depth = MakeFrameImage(depth, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ | BINE_FRAME_IMAGE_DEPTH);
                desc.inputs.motion_vectors = MakeFrameImage(motion, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
                desc.inputs.jitter_x = jx;
                desc.inputs.jitter_y = jy;
                desc.inputs.prev_jitter_x = prev_jx;
                desc.inputs.prev_jitter_y = prev_jy;
                desc.inputs.mv_scale_x = 1.0f;
                desc.inputs.mv_scale_y = 1.0f;
                desc.inputs.render_width = step.rw;
                desc.inputs.render_height = step.rh;
                desc.inputs.display_width = dw;
                desc.inputs.display_height = dh;
                desc.inputs.reset = (i == 0) ? 1u : 0u;
                desc.inputs.flags = BINE_FRAME_DISPATCH_HDR | BINE_FRAME_DISPATCH_MV_PIXEL_SPACE |
                                    ((i == 0) ? static_cast<uint32_t>(BINE_FRAME_DISPATCH_CAMERA_CUT) : 0u);
                desc.inputs.jitter_quality = BINE_CHANNEL_QUALITY_ESTIMATED;
                desc.inputs.camera_quality = BINE_CHANNEL_QUALITY_EXACT;
                desc.output_colour = MakeFrameImage(output, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_WRITE);
                desc.output_region_width = dw;
                desc.output_region_height = dh;
                if (plugin->dispatch_upscaler(ctx, &desc) != BINE_FRAME_EVAL_EXECUTED) {
                    std::fprintf(stderr, "FAIL: preset step %s (%ux%u->%ux%u) failed on frame %u\n",
                                 step.name, step.rw, step.rh, dw, dh, i);
                    return 1;
                }
                vkEndCommandBuffer(cmd);
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
                vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
                vkQueueWaitIdle(queue);
                prev_jx = jx;
                prev_jy = jy;
            }
            DestroyImage(device, &color);
            DestroyImage(device, &depth);
            DestroyImage(device, &motion);
        }
        DestroyImage(device, &output);
        plugin->shutdown(ctx);
        std::printf("fsr3 preset switches (0.50->0.33->1.00->0.50) + Native AA 1920x1080->1920x1080: OK\n");
    }

    // 6. Temporal Jitter Registration Test:
    //    Static vertical/horizontal edge shifted by +j in input pixels moves by exact Δj between
    //    Halton phases on FSR input, and shows zero Halton-correlated periodic shift on FSR output
    //    after warmup (both 0.50 upscale and 1.00 Native AA).
    auto run_jitter_registration = [&](uint32_t rw, uint32_t rh, uint32_t dw, uint32_t dh,
                                       const char* label) -> bool {
        ::unsetenv("BINE_FSR3_JITTER_SIGN");
        void* ctx = nullptr;
        if (!init_plugin(temporal_backend_spec, &ctx)) return false;
        const uint32_t phases = fsr31_phases(rw, dw);
        const uint32_t frames = 24;
        const float sx_ratio = static_cast<float>(dw) / static_cast<float>(rw);
        const float sy_ratio = static_cast<float>(dh) / static_cast<float>(rh);

        Image color = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, rw, rh,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image depth = CreateImage(device, physical, VK_FORMAT_R32_SFLOAT, rw, rh,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image motion = CreateImage(device, physical, VK_FORMAT_R16G16_SFLOAT, rw, rh,
                                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image reactive = CreateImage(device, physical, VK_FORMAT_R8_UNORM, rw, rh,
                                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image output = CreateImage(device, physical, VK_FORMAT_R16G16B16A16_SFLOAT, dw, dh,
                                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

        Buffer color_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 8);
        Buffer depth_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 4);
        Buffer motion_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh * 4);
        Buffer react_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(rw) * rh);
        Buffer out_stg = CreateStagingBuffer(device, physical, static_cast<VkDeviceSize>(dw) * dh * 8);

        std::fill_n(static_cast<float*>(depth_stg.mapped), rw * rh, 0.5f);
        std::memset(motion_stg.mapped, 0, rw * rh * 4);
        std::memset(react_stg.mapped, 0, rw * rh);

        const float edge_x_disp = static_cast<float>(dw) * 0.5f;
        const float edge_y_disp = static_cast<float>(dh) * 0.5f;
        const float lo_val = 0.1f, hi_val = 0.9f;
        auto ramp = [&](float coord, float edge, float width) -> float {
            const float t = std::clamp((coord - (edge - 0.5f * width)) / width, 0.0f, 1.0f);
            return lo_val + (hi_val - lo_val) * t;
        };

        std::vector<float> jx_hist(frames), jy_hist(frames);
        std::vector<float> in_edge_x(frames), in_edge_y(frames);
        std::vector<float> out_edge_x(frames), out_edge_y(frames);

        float prev_jx = 0.0f, prev_jy = 0.0f;
        for (uint32_t f = 0; f < frames; ++f) {
            float jx = 0.0f, jy = 0.0f;
            HaltonJitter(f, phases, &jx, &jy);
            if (f == 0) {
                prev_jx = jx;
                prev_jy = jy;
            }
            jx_hist[f] = jx;
            jy_hist[f] = jy;

            // R channel: vertical step edge at x = dw*0.5 shifted by +jx input pixels.
            // G channel: horizontal step edge at y = dh*0.5 shifted by +jy input pixels.
            auto* dst = static_cast<uint16_t*>(color_stg.mapped);
            for (uint32_t y = 0; y < rh; ++y) {
                for (uint32_t x = 0; x < rw; ++x) {
                    const float sx = (static_cast<float>(x) + 0.5f - jx) * sx_ratio;
                    const float sy = (static_cast<float>(y) + 0.5f - jy) * sy_ratio;
                    const float vx = ramp(sx, edge_x_disp, sx_ratio);
                    const float vy = ramp(sy, edge_y_disp, sy_ratio);
                    const size_t idx = (static_cast<size_t>(y) * rw + x) * 4;
                    dst[idx + 0] = FloatToHalf(vx);
                    dst[idx + 1] = FloatToHalf(vy);
                    dst[idx + 2] = FloatToHalf(0.5f * (vx + vy));
                    dst[idx + 3] = FloatToHalf(1.0f);
                }
            }

            // Measure subpixel edge position on FSR input (in input pixels):
            // Integrating (hi_val - R(x)) / (hi_val - lo_val) over [x0, x1) yields (edge_in - x0).
            {
                const uint32_t x0 = rw / 4, x1 = (rw * 3) / 4;
                const uint32_t y_mid = rh / 2;
                double sum_x = 0.0;
                for (uint32_t x = x0; x < x1; ++x) {
                    const float r = HalfToFloat(dst[(static_cast<size_t>(y_mid) * rw + x) * 4 + 0]);
                    sum_x += (hi_val - r) / (hi_val - lo_val);
                }
                in_edge_x[f] = static_cast<float>(x0 + sum_x);

                const uint32_t y0 = rh / 4, y1 = (rh * 3) / 4;
                const uint32_t x_mid = rw / 2;
                double sum_y = 0.0;
                for (uint32_t y = y0; y < y1; ++y) {
                    const float g = HalfToFloat(dst[(static_cast<size_t>(y) * rw + x_mid) * 4 + 1]);
                    sum_y += (hi_val - g) / (hi_val - lo_val);
                }
                in_edge_y[f] = static_cast<float>(y0 + sum_y);
            }

            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            vkBeginCommandBuffer(cmd, &bi);
            TransitionImage(cmd, color.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            TransitionImage(cmd, depth.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            TransitionImage(cmd, motion.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            TransitionImage(cmd, reactive.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            if (f == 0) {
                TransitionImage(cmd, output.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            }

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
            desc.dt_seconds = 1.0f / 60.0f;
            desc.pre_exposure = 1.0f;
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
            desc.inputs.sharpness = 0.0f;
            desc.inputs.reset = (f == 0) ? 1u : 0u;
            desc.inputs.flags = BINE_FRAME_DISPATCH_HDR | BINE_FRAME_DISPATCH_MV_PIXEL_SPACE;
            desc.inputs.jitter_quality = BINE_CHANNEL_QUALITY_ESTIMATED;
            desc.inputs.camera_quality = BINE_CHANNEL_QUALITY_EXACT;
            desc.output_colour = MakeFrameImage(output, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_WRITE);
            desc.output_region_width = dw;
            desc.output_region_height = dh;

            if (plugin->dispatch_upscaler(ctx, &desc) != BINE_FRAME_EVAL_EXECUTED) {
                return false;
            }

            TransitionImage(cmd, output.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            VkBufferImageCopy out_copy{};
            out_copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            out_copy.imageExtent = {dw, dh, 1};
            vkCmdCopyImageToBuffer(cmd, output.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out_stg.buffer, 1, &out_copy);
            TransitionImage(cmd, output.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);

            vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
            vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue);

            // Measure subpixel edge position on FSR output (in display pixels):
            const auto* out_px = static_cast<const uint16_t*>(out_stg.mapped);
            const uint32_t ox0 = dw / 4, ox1 = (dw * 3) / 4;
            double osum_x = 0.0;
            for (uint32_t y = dh / 2 - 4; y < dh / 2 + 4; ++y) {
                for (uint32_t x = ox0; x < ox1; ++x) {
                    const float r = std::clamp(HalfToFloat(out_px[(static_cast<size_t>(y) * dw + x) * 4 + 0]), lo_val, hi_val);
                    osum_x += (hi_val - r) / (hi_val - lo_val);
                }
            }
            out_edge_x[f] = static_cast<float>(ox0 + osum_x / 8.0);

            const uint32_t oy0 = dh / 4, oy1 = (dh * 3) / 4;
            double osum_y = 0.0;
            for (uint32_t x = dw / 2 - 4; x < dw / 2 + 4; ++x) {
                for (uint32_t y = oy0; y < oy1; ++y) {
                    const float g = std::clamp(HalfToFloat(out_px[(static_cast<size_t>(y) * dw + x) * 4 + 1]), lo_val, hi_val);
                    osum_y += (hi_val - g) / (hi_val - lo_val);
                }
            }
            out_edge_y[f] = static_cast<float>(oy0 + osum_y / 8.0);

            prev_jx = jx;
            prev_jy = jy;
        }

        // (a) Input verification: Δedge_in between consecutive phases must equal +Δj.
        float max_in_dx_err = 0.0f, max_in_dy_err = 0.0f;
        for (uint32_t f = 1; f < frames; ++f) {
            const float d_in_x = in_edge_x[f] - in_edge_x[f - 1];
            const float d_jx = jx_hist[f] - jx_hist[f - 1];
            const float d_in_y = in_edge_y[f] - in_edge_y[f - 1];
            const float d_jy = jy_hist[f] - jy_hist[f - 1];
            max_in_dx_err = std::max(max_in_dx_err, std::fabs(d_in_x - d_jx));
            max_in_dy_err = std::max(max_in_dy_err, std::fabs(d_in_y - d_jy));
        }

        // (b) Output verification after warmup (frames 8..23): zero periodic oscillation
        //     correlated with Halton sequence (jx_hist * sx_ratio, jy_hist * sy_ratio).
        const uint32_t w0 = 8;
        const uint32_t wn = frames - w0;
        double mean_ox = 0.0, mean_oy = 0.0, mean_jx = 0.0, mean_jy = 0.0;
        for (uint32_t f = w0; f < frames; ++f) {
            mean_ox += out_edge_x[f];
            mean_oy += out_edge_y[f];
            mean_jx += jx_hist[f] * sx_ratio;
            mean_jy += jy_hist[f] * sy_ratio;
        }
        mean_ox /= wn;
        mean_oy /= wn;
        mean_jx /= wn;
        mean_jy /= wn;

        double cov_x = 0.0, var_jx = 0.0, var_ox = 0.0;
        double cov_y = 0.0, var_jy = 0.0, var_oy = 0.0;
        for (uint32_t f = w0; f < frames; ++f) {
            const double dox = out_edge_x[f] - mean_ox;
            const double djx = jx_hist[f] * sx_ratio - mean_jx;
            const double doy = out_edge_y[f] - mean_oy;
            const double djy = jy_hist[f] * sy_ratio - mean_jy;
            cov_x += dox * djx;
            var_jx += djx * djx;
            var_ox += dox * dox;
            cov_y += doy * djy;
            var_jy += djy * djy;
            var_oy += doy * doy;
        }
        const double halton_gain_x = var_jx > 1e-9 ? std::fabs(cov_x / var_jx) : 0.0;
        const double halton_gain_y = var_jy > 1e-9 ? std::fabs(cov_y / var_jy) : 0.0;
        const double rms_ox = std::sqrt(var_ox / wn);
        const double rms_oy = std::sqrt(var_oy / wn);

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

        std::printf("fsr3 jitter_reg %s (%ux%u->%ux%u, phases=%u): max_in_err=(%.4f,%.4f)px "
                    "out_rms=(%.4f,%.4f)px halton_gain=(%.4f,%.4f)\n",
                    label, rw, rh, dw, dh, phases, max_in_dx_err, max_in_dy_err,
                    rms_ox, rms_oy, halton_gain_x, halton_gain_y);
        if (max_in_dx_err > 0.03f || max_in_dy_err > 0.03f) {
            std::fprintf(stderr, "FAIL: input edge did not shift by +Δj (%f, %f)\n",
                         max_in_dx_err, max_in_dy_err);
            return false;
        }
        if (halton_gain_x > 0.18 || halton_gain_y > 0.18 || rms_ox > 0.12 || rms_oy > 0.12) {
            std::fprintf(stderr,
                         "FAIL: periodic Halton oscillation remained on FSR output "
                         "(gain=%.4f,%.4f rms=%.4f,%.4f)\n",
                         halton_gain_x, halton_gain_y, rms_ox, rms_oy);
            return false;
        }
        return true;
    };

    if (!run_jitter_registration(160, 90, 320, 180, "0.50_upscale") ||
        !run_jitter_registration(160, 90, 160, 90, "1.00_native_aa")) {
        return 1;
    }

    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    ::dlclose(lib);
    std::printf("test_upscaler_fsr3: OK\n");
    return 0;
}
