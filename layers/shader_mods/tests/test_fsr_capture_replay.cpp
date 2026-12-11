// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: MIT
//
// test_fsr_capture_replay:
//   1. Generates a synthetic 16-frame capture (128x128 -> 256x256) with known Halton(2,3) jitter
//      (+j on X, -j on Y) and small camera sway (+0.3, -0.2 px/frame) + MVs, then verifies
//      bine-fsr-replay --mode shift reports +1 on X and -1 on Y, and replay with the right signs
//      beats the wrong signs.
//   2. Exercises live one-shot capture via $XDG_RUNTIME_DIR/bine/fsr_capture on libbine_upscaler.so
//      under Vulkan validation (0 VUID) and replays the resulting capture.

#define BINE_FRAME_PLUGIN_INCLUDE_VULKAN
#include "bine/frame_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <string>

namespace {

uint16_t FloatToHalf(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ffu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

float Halton(uint32_t index, uint32_t base) {
    float res = 0.0f, frac = 1.0f;
    while (index != 0) {
        frac /= static_cast<float>(base);
        res += frac * static_cast<float>(index % base);
        index /= base;
    }
    return res;
}

float Pattern(float x, float y) {
    const float r = std::hypot(x - 64.0f, y - 64.0f);
    const float rings = 0.5f + 0.5f * std::sin(r * 0.7f);
    const float grid = 0.5f + 0.5f * std::sin(x * 0.9f) * std::cos(y * 0.9f);
    return 0.1f + 0.8f * (0.6f * rings + 0.4f * grid);
}

bool WriteSyntheticCapture(const std::string& root) {
    ::mkdir(root.c_str(), 0755);
    const uint32_t rw = 128, rh = 128, dw = 256, dh = 256;
    const float cam_vx = 0.30f, cam_vy = -0.20f;
    for (uint32_t f = 0; f < 16; ++f) {
        char dpath[512];
        std::snprintf(dpath, sizeof(dpath), "%s/fsr_%06u", root.c_str(), f);
        ::mkdir(dpath, 0755);
        const uint32_t idx = (f % 16u) + 1u;
        const float jx = Halton(idx, 2u) - 0.5f;
        const float jy = Halton(idx, 3u) - 0.5f;
        // Ground truth content shift: +jx on X, -jy on Y, plus camera sway.
        const float shift_x = jx + cam_vx * static_cast<float>(f);
        const float shift_y = -jy + cam_vy * static_cast<float>(f);

        std::vector<uint16_t> color(rw * rh * 4);
        std::vector<float> depth(rw * rh, 0.5f);
        std::vector<uint16_t> motion(rw * rh * 2);
        std::vector<uint8_t> reactive(rw * rh, 0);
        for (uint32_t y = 0; y < rh; ++y) {
            for (uint32_t x = 0; x < rw; ++x) {
                const float v = Pattern(static_cast<float>(x) - shift_x,
                                        static_cast<float>(y) - shift_y);
                const size_t ci = (static_cast<size_t>(y) * rw + x) * 4;
                color[ci + 0] = FloatToHalf(v);
                color[ci + 1] = FloatToHalf(v * 0.9f);
                color[ci + 2] = FloatToHalf(v * 0.8f);
                color[ci + 3] = FloatToHalf(1.0f);
                const size_t mi = (static_cast<size_t>(y) * rw + x) * 2;
                // Raw MV matching default fsr_mv_sign=-1: prev = curr - mv_raw.
                motion[mi + 0] = FloatToHalf(f > 0 ? cam_vx : 0.0f);
                motion[mi + 1] = FloatToHalf(f > 0 ? cam_vy : 0.0f);
            }
        }
        auto wbin = [&](const char* name, const void* data, size_t sz) {
            FILE* fp = std::fopen((std::string(dpath) + "/" + name).c_str(), "wb");
            if (!fp) return false;
            std::fwrite(data, 1, sz, fp);
            std::fclose(fp);
            return true;
        };
        if (!wbin("color.raw", color.data(), color.size() * 2) ||
            !wbin("depth.raw", depth.data(), depth.size() * 4) ||
            !wbin("motion.raw", motion.data(), motion.size() * 2) ||
            !wbin("reactive.raw", reactive.data(), reactive.size())) {
            return false;
        }
        FILE* jf = std::fopen((std::string(dpath) + "/meta.json").c_str(), "wb");
        if (!jf) return false;
        std::fprintf(
            jf,
            "{\n"
            "  \"frame_index\": %u,\n"
            "  \"render_width\": %u, \"render_height\": %u,\n"
            "  \"display_width\": %u, \"display_height\": %u,\n"
            "  \"contract_jitter_px\": [%.9g, %.9g],\n"
            "  \"vs_jitter_px\": [%.9g, %.9g],\n"
            "  \"mv_scale\": [1, 1], \"mv_is_pixel_space\": true,\n"
            "  \"reversed_z\": true, \"hdr\": true,\n"
            "  \"camera_near\": 0.1, \"camera_far\": 1000,\n"
            "  \"frame_time_ms\": 16.6667, \"pre_exposure\": 1,\n"
            "  \"camera_quality\": 2,\n"
            "  \"camera_proj\": [1,0,0,0, 0,1,0,0, 0,0,0,1, 0,0,0.1,0],\n"
            "  \"color_plane\": {\"vk_format\": 97},\n"
            "  \"depth_plane\": {\"vk_format\": 126},\n"
            "  \"motion_plane\": {\"vk_format\": 76},\n"
            "  \"reactive_plane\": {\"vk_format\": 9},\n"
            "  \"output_plane\": {\"vk_format\": 97}\n"
            "}\n",
            f, rw, rh, dw, dh, static_cast<double>(jx), static_cast<double>(jy),
            static_cast<double>(jx), static_cast<double>(jy));
        std::fclose(jf);
    }
    return true;
}

uint32_t FindMemType(VkPhysicalDevice physical, uint32_t bits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(physical, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0u && (mp.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool TestLiveCapture(const char* plugin_path, const char* runtime_dir, const char* cache_dir) {
    ::setenv("XDG_RUNTIME_DIR", runtime_dir, 1);
    ::setenv("XDG_CACHE_HOME", cache_dir, 1);
    const std::string bine_rt = std::string(runtime_dir) + "/bine";
    ::mkdir(bine_rt.c_str(), 0755);
    const std::string trig = bine_rt + "/fsr_capture";
    {
        FILE* tf = std::fopen(trig.c_str(), "wb");
        if (!tf) return false;
        std::fprintf(tf, "4\n");
        std::fclose(tf);
    }

    void* lib = dlopen(plugin_path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) return false;
    auto get_vtable = reinterpret_cast<BineFramePluginGetVtableFn>(
        dlsym(lib, BINE_FRAME_PLUGIN_ENTRY_POINT));
    auto on_present = reinterpret_cast<void (*)(void*)>(dlsym(lib, "BineUpscalerOnPresent"));
    auto set_meta = reinterpret_cast<void (*)(void*, float, float, float, float, const char*,
                                              const char*, uint32_t)>(
        dlsym(lib, "BineUpscalerSetCaptureMeta"));
    if (!get_vtable || !on_present || !set_meta) return false;
    const BineFramePluginVtable* vtable = get_vtable();

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "test_fsr_capture";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) return false;

    uint32_t dc = 0;
    vkEnumeratePhysicalDevices(instance, &dc, nullptr);
    std::vector<VkPhysicalDevice> devs(dc);
    vkEnumeratePhysicalDevices(instance, &dc, devs.data());
    VkPhysicalDevice phys = devs[0];

    uint32_t qc = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qc, nullptr);
    std::vector<VkQueueFamilyProperties> qp(qc);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qc, qp.data());
    uint32_t qf = 0;
    for (uint32_t i = 0; i < qc; ++i) {
        if ((qp[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) ==
            (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) {
            qf = i;
            break;
        }
    }
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceFeatures supported{};
    vkGetPhysicalDeviceFeatures(phys, &supported);
    VkPhysicalDeviceFeatures features{};
    features.shaderStorageImageWriteWithoutFormat = supported.shaderStorageImageWriteWithoutFormat;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.pEnabledFeatures = &features;
    VkDevice device = VK_NULL_HANDLE;
    if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS) return false;
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, qf, 0, &queue);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = qf;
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

    BineFrameHostInfo host{};
    host.struct_size = sizeof(host);
    host.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
    host.instance = instance;
    host.physical_device = phys;
    host.device = device;
    host.queue = queue;
    host.queue_family_index = qf;
    host.get_instance_proc_addr = vkGetInstanceProcAddr;
    host.get_device_proc_addr = vkGetDeviceProcAddr;
    host.upscaler_backend = "fsr3";
    void* user_ctx = nullptr;
    if (vtable->init(&host, &user_ctx) != static_cast<int32_t>(VK_SUCCESS)) return false;

    const uint32_t rw = 64, rh = 64, dw = 128, dh = 128;
    struct Img {
        VkImage img;
        VkDeviceMemory mem;
        VkImageView view;
    };
    auto mk = [&](VkFormat fmt, uint32_t w, uint32_t h, VkImageUsageFlags u,
                  VkImageAspectFlags asp) -> Img {
        Img r{};
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = fmt;
        ci.extent = {w, h, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = u;
        vkCreateImage(device, &ci, nullptr, &r.img);
        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(device, r.img, &mr);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = FindMemType(phys, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vkAllocateMemory(device, &ai, nullptr, &r.mem);
        vkBindImageMemory(device, r.img, r.mem, 0);
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = r.img;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {asp, 0, 1, 0, 1};
        vkCreateImageView(device, &vi, nullptr, &r.view);
        return r;
    };

    Img col = mk(VK_FORMAT_R16G16B16A16_SFLOAT, rw, rh,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                 VK_IMAGE_ASPECT_COLOR_BIT);
    Img dep = mk(VK_FORMAT_D32_SFLOAT, rw, rh,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 VK_IMAGE_ASPECT_DEPTH_BIT);
    Img mv = mk(VK_FORMAT_R16G16_SFLOAT, rw, rh,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT);
    Img out = mk(VK_FORMAT_R16G16B16A16_SFLOAT, dw, dh,
                 VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 VK_IMAGE_ASPECT_COLOR_BIT);

    auto slot = [&](const Img& i, VkFormat fmt, uint32_t w, uint32_t h, VkImageLayout init_l,
                    uint32_t fl) {
        BineFrameImage s{};
        bine_frame_image_init(&s);
        s.image = i.img;
        s.view = i.view;
        s.format = static_cast<uint32_t>(fmt);
        s.width = w;
        s.height = h;
        s.layout_before = static_cast<uint32_t>(init_l);
        s.layout_after = static_cast<uint32_t>(VK_IMAGE_LAYOUT_GENERAL);
        s.quality = BINE_CHANNEL_QUALITY_EXACT;
        s.slot_flags = fl;
        return s;
    };

    std::vector<VkCommandBuffer> cmds(6, VK_NULL_HANDLE);
    VkCommandBufferAllocateInfo cbai_ring{};
    cbai_ring.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai_ring.commandPool = pool;
    cbai_ring.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai_ring.commandBufferCount = 6;
    vkAllocateCommandBuffers(device, &cbai_ring, cmds.data());

    // Record the four captured frames before submitting any of them to exercise record-ahead.
    // The upscaler plugin reuses its four descriptor slots. Drain before recording frame five.
    constexpr uint32_t capture_frames = 4;
    auto record = [&](uint32_t f) {
        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmds[f], &cbi);

        const VkImageLayout lb =
            f == 0 ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL;
        VkImageMemoryBarrier to_clear{};
        to_clear.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_clear.srcAccessMask = f == 0 ? 0 : VK_ACCESS_SHADER_READ_BIT;
        to_clear.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_clear.oldLayout = lb;
        to_clear.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        to_clear.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_clear.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_clear.image = col.img;
        to_clear.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmds[f],
                             f == 0 ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                                    : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                             &to_clear);
        VkClearColorValue cv{};
        cv.float32[0] = static_cast<float>(f + 1) * 0.25f;
        cv.float32[3] = 1.0f;
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmds[f], col.img, VK_IMAGE_LAYOUT_GENERAL, &cv, 1, &rng);
        VkImageMemoryBarrier to_read = to_clear;
        to_read.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_read.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        to_read.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        to_read.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        vkCmdPipelineBarrier(cmds[f], VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                             &to_read);

        set_meta(user_ctx, 0.01f, -0.02f, 0.32f, -0.64f, "projection", "shared_camera", 0u);
        BineUpscalerDispatchDesc desc;
        bine_upscaler_dispatch_desc_init(&desc);
        desc.command_buffer = cmds[f];
        desc.tier = BINE_INPUT_TIER_SYNTHESIZED_DRS;
        desc.frame_index = f;
        desc.dt_seconds = 1.0f / 60.0f;
        desc.inputs.colour = slot(col, VK_FORMAT_R16G16B16A16_SFLOAT, rw, rh,
                                  VK_IMAGE_LAYOUT_GENERAL, BINE_FRAME_IMAGE_READ);
        desc.inputs.depth =
            slot(dep, VK_FORMAT_D32_SFLOAT, rw, rh, lb,
                 BINE_FRAME_IMAGE_READ | BINE_FRAME_IMAGE_DEPTH);
        desc.inputs.motion_vectors =
            slot(mv, VK_FORMAT_R16G16_SFLOAT, rw, rh, lb, BINE_FRAME_IMAGE_READ);
        desc.inputs.jitter_x = -0.32f;
        desc.inputs.jitter_y = 0.64f;
        desc.inputs.render_width = rw;
        desc.inputs.render_height = rh;
        desc.inputs.display_width = dw;
        desc.inputs.display_height = dh;
        desc.inputs.reset = f == 0 ? 1u : 0u;
        desc.inputs.flags = BINE_FRAME_DISPATCH_HDR | BINE_FRAME_DISPATCH_REVERSED_Z |
                            BINE_FRAME_DISPATCH_MV_PIXEL_SPACE;
        desc.inputs.camera_quality = BINE_CHANNEL_QUALITY_EXACT;
        desc.inputs.camera_proj[5] = 1.732f;
        desc.inputs.camera_proj[11] = 1.0f;
        desc.inputs.camera_proj[14] = 0.1f;
        desc.output_colour =
            slot(out, VK_FORMAT_R16G16B16A16_SFLOAT, dw, dh, lb, BINE_FRAME_IMAGE_WRITE);

        if (vtable->dispatch_upscaler(user_ctx, &desc) != BINE_FRAME_EVAL_EXECUTED) return false;
        return vkEndCommandBuffer(cmds[f]) == VK_SUCCESS;
    };

    for (uint32_t first = 0; first < cmds.size(); first += capture_frames) {
        const uint32_t end = std::min(first + capture_frames, static_cast<uint32_t>(cmds.size()));
        for (uint32_t f = first; f < end; ++f) {
            if (!record(f)) return false;
        }
        for (uint32_t f = first; f < end; ++f) {
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmds[f];
            if (vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) return false;
            on_present(user_ctx);
        }
        if (vkQueueWaitIdle(queue) != VK_SUCCESS) return false;
    }

    vtable->shutdown(user_ctx);
    for (const Img& i : {col, dep, mv, out}) {
        vkDestroyImageView(device, i.view, nullptr);
        vkDestroyImage(device, i.img, nullptr);
        vkFreeMemory(device, i.mem, nullptr);
    }
    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    dlclose(lib);

    struct stat st{};
    if (::stat(trig.c_str(), &st) == 0) {
        std::fprintf(stderr, "Trigger file was not consumed\n");
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s write-synth <dir> | live-capture <plugin> <rt> <cache>\n",
                     argv[0]);
        return 2;
    }
    if (std::strcmp(argv[1], "write-synth") == 0 && argc >= 3) {
        return WriteSyntheticCapture(argv[2]) ? 0 : 1;
    }
    if (std::strcmp(argv[1], "live-capture") == 0 && argc >= 5) {
        return TestLiveCapture(argv[2], argv[3], argv[4]) ? 0 : 1;
    }
    return 2;
}
