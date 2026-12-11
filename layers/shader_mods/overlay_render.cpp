// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: the Insert menu's Vulkan pass and sharpness compute pass
// (overlay_render.h).

#include "overlay_render.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "frame_plugin_host.h"
#include "implicit_profile.h"
#include "layer_state.h"
#include "overlay_font8x8.h"
#include "overlay_input.h"
#include "overlay_model.h"
#include "overlay_spirv.h"
#include "overlay_ui.h"
#include "synthesized_upscale.h"

namespace BineShaderMods::Overlay {

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint32_t kFontWidth = 128;
constexpr uint32_t kFontHeight = 64;
constexpr uint32_t kUiVertexBytes = sizeof(UiVertex);
constexpr VkDeviceSize kVertexAlignment = 16;

#define BINE_OVERLAY_API_FUNCTIONS(X)                                                          \
    X(vkCreateImageView, create_image_view)                                                                       \
    X(vkDestroyImageView, destroy_image_view)                                                                      \
    X(vkCreateSampler, create_sampler)                                                                         \
    X(vkDestroySampler, destroy_sampler)                                                                        \
    X(vkCreateShaderModule, create_shader_module)                                                                    \
    X(vkDestroyShaderModule, destroy_shader_module)                                                                   \
    X(vkCreateDescriptorSetLayout, create_descriptor_set_layout)                                                             \
    X(vkDestroyDescriptorSetLayout, destroy_descriptor_set_layout)                                                            \
    X(vkCreatePipelineLayout, create_pipeline_layout)                                                                  \
    X(vkDestroyPipelineLayout, destroy_pipeline_layout)                                                                 \
    X(vkCreateGraphicsPipelines, create_graphics_pipelines)                                                               \
    X(vkCreateComputePipelines, create_compute_pipelines)                                                                \
    X(vkDestroyPipeline, destroy_pipeline)                                                                       \
    X(vkCreateDescriptorPool, create_descriptor_pool)                                                                  \
    X(vkDestroyDescriptorPool, destroy_descriptor_pool)                                                                 \
    X(vkAllocateDescriptorSets, allocate_descriptor_sets)                                                                \
    X(vkUpdateDescriptorSets, update_descriptor_sets)                                                                  \
    X(vkCreateRenderPass, create_render_pass)                                                                      \
    X(vkDestroyRenderPass, destroy_render_pass)                                                                     \
    X(vkCreateFramebuffer, create_framebuffer)                                                                     \
    X(vkDestroyFramebuffer, destroy_framebuffer)                                                                    \
    X(vkCreateCommandPool, create_command_pool)                                                                     \
    X(vkAllocateCommandBuffers, allocate_command_buffers)                                                                \
    X(vkResetCommandBuffer, reset_command_buffer)                                                                    \
    X(vkDestroyCommandPool, destroy_command_pool)                                                                    \
    X(vkBeginCommandBuffer, begin_command_buffer)                                                                    \
    X(vkEndCommandBuffer, end_command_buffer)                                                                      \
    X(vkCreateFence, create_fence)                                                                           \
    X(vkDestroyFence, destroy_fence)                                                                          \
    X(vkWaitForFences, wait_for_fences)                                                                         \
    X(vkResetFences, reset_fences)                                                                           \
    X(vkQueueSubmit, queue_submit)                                                                           \
    X(vkCreateSemaphore, create_semaphore)                                                                       \
    X(vkDestroySemaphore, destroy_semaphore)                                                                      \
    X(vkCreateBuffer, create_buffer)                                                                          \
    X(vkDestroyBuffer, destroy_buffer)                                                                         \
    X(vkGetBufferMemoryRequirements, get_buffer_memory_requirements)                                                           \
    X(vkAllocateMemory, allocate_memory)                                                                        \
    X(vkBindBufferMemory, bind_buffer_memory)                                                                      \
    X(vkFreeMemory, free_memory)                                                                            \
    X(vkMapMemory, map_memory)                                                                             \
    X(vkUnmapMemory, unmap_memory)                                                                           \
    X(vkFlushMappedMemoryRanges, flush_mapped_memory_ranges)                                                               \
    X(vkCreateImage, create_image)                                                                           \
    X(vkDestroyImage, destroy_image)                                                                          \
    X(vkGetImageMemoryRequirements, get_image_memory_requirements)                                                            \
    X(vkBindImageMemory, bind_image_memory)                                                                       \
    X(vkCmdBeginRenderPass, cmd_begin_render_pass)                                                                    \
    X(vkCmdEndRenderPass, cmd_end_render_pass)                                                                      \
    X(vkCmdBindPipeline, cmd_bind_pipeline)                                                                       \
    X(vkCmdBindDescriptorSets, cmd_bind_descriptor_sets)                                                                 \
    X(vkCmdBindVertexBuffers, cmd_bind_vertex_buffers)                                                                  \
    X(vkCmdDraw, cmd_draw)                                                                               \
    X(vkCmdSetViewport, cmd_set_viewport)                                                                        \
    X(vkCmdSetScissor, cmd_set_scissor)                                                                         \
    X(vkCmdPushConstants, cmd_push_constants)                                                                      \
    X(vkCmdPipelineBarrier, cmd_pipeline_barrier)                                                                    \
    X(vkCmdCopyImageToBuffer, cmd_copy_image_to_buffer)                                                                  \
    X(vkCmdCopyBufferToImage, cmd_copy_buffer_to_image)                                                                  \
    X(vkCmdDispatch, cmd_dispatch)                                                                           \
    X(vkDeviceWaitIdle, device_wait_idle)

struct Api {
#define BINE_OVERLAY_DECLARE_API(vkname, name) PFN_##vkname name = nullptr;
    BINE_OVERLAY_API_FUNCTIONS(BINE_OVERLAY_DECLARE_API)
#undef BINE_OVERLAY_DECLARE_API
    PFN_vkGetPhysicalDeviceMemoryProperties get_memory_properties = nullptr;

    bool Resolve(const BineShaderMods::DeviceData& data) {
        if (data.next_gdpa == nullptr || data.device == VK_NULL_HANDLE) {
            return false;
        }
        const auto load = [&](const char* name) {
            return data.next_gdpa(data.device, name);
        };
#define BINE_OVERLAY_LOAD_API(vkname, name) \
    name = reinterpret_cast<PFN_##vkname>(load(#vkname));
        BINE_OVERLAY_API_FUNCTIONS(BINE_OVERLAY_LOAD_API)
#undef BINE_OVERLAY_LOAD_API
        if (data.next_gipa != nullptr && data.instance != VK_NULL_HANDLE) {
            get_memory_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
                data.next_gipa(data.instance, "vkGetPhysicalDeviceMemoryProperties"));
        }
        return create_image_view != nullptr && destroy_image_view != nullptr &&
               create_shader_module != nullptr && create_graphics_pipelines != nullptr &&
               create_render_pass != nullptr && begin_command_buffer != nullptr &&
               cmd_draw != nullptr && queue_submit != nullptr && create_fence != nullptr &&
               create_semaphore != nullptr && cmd_pipeline_barrier != nullptr &&
               cmd_copy_image_to_buffer != nullptr && cmd_copy_buffer_to_image != nullptr &&
               cmd_dispatch != nullptr && get_memory_properties != nullptr;
    }
};

struct SwapchainRecord {
    VkDevice device = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    VkImageUsageFlags usage = 0;
    std::vector<VkImage> images;
};

struct ImageSlot {
    VkDevice device = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    VkRenderPass render_pass = VK_NULL_HANDLE;
    VkSemaphore semaphore = VK_NULL_HANDLE;
};

struct UiFormat {
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkRenderPass render_pass = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
};

struct DeviceState {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkInstance instance = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkPhysicalDeviceMemoryProperties memory{};
    Api api;

    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    bool fence_busy = false;

    VkSampler sampler = VK_NULL_HANDLE;
    VkImage font_image = VK_NULL_HANDLE;
    VkDeviceMemory font_memory = VK_NULL_HANDLE;
    VkImageView font_view = VK_NULL_HANDLE;
    VkDescriptorSetLayout ui_set_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout sharp_set_layout = VK_NULL_HANDLE;
    VkPipelineLayout ui_pipeline_layout = VK_NULL_HANDLE;
    VkPipelineLayout sharp_pipeline_layout = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorSet ui_set = VK_NULL_HANDLE;
    VkDescriptorSet sharp_set = VK_NULL_HANDLE;
    VkShaderModule ui_vert = VK_NULL_HANDLE;
    VkShaderModule ui_frag = VK_NULL_HANDLE;
    VkShaderModule sharp_module = VK_NULL_HANDLE;
    VkPipeline sharp_pipeline = VK_NULL_HANDLE;

    VkBuffer vertex_buffer = VK_NULL_HANDLE;
    VkDeviceMemory vertex_memory = VK_NULL_HANDLE;
    void* vertex_mapped = nullptr;
    VkDeviceSize vertex_capacity = 0;

    VkBuffer sharp_source = VK_NULL_HANDLE;
    VkDeviceMemory sharp_source_memory = VK_NULL_HANDLE;
    VkBuffer sharp_destination = VK_NULL_HANDLE;
    VkDeviceMemory sharp_destination_memory = VK_NULL_HANDLE;
    VkDeviceSize sharp_bytes = 0;
    uint32_t sharp_width = 0;
    uint32_t sharp_height = 0;
    bool sharp_descriptors_valid = false;

    std::vector<UiFormat> formats;
    bool failed = false;
    std::string failure;
    bool ui_ready = false;
    bool sharp_ready = false;
};

std::mutex g_mutex;
std::unordered_map<VkDevice, DeviceState> g_devices;
std::unordered_map<VkSwapchainKHR, SwapchainRecord> g_swapchains;
std::unordered_map<VkImage, ImageSlot> g_slots;

// A present queue may belong to another family than the graphics queue the overlay's command pool
// and buffers were created for; SubmitOverlay must not submit there.
struct QueueRecord {
    VkDevice device = VK_NULL_HANDLE;
    uint32_t family = 0;
};
std::unordered_map<VkQueue, QueueRecord> g_queues;

std::atomic<int> g_plugin_status{0}; // HostStatus::kOff
std::atomic<uint32_t> g_render_width{0};
std::atomic<uint32_t> g_render_height{0};
std::atomic<uint32_t> g_display_width{0};
std::atomic<uint32_t> g_display_height{0};
std::atomic<bool> g_drs_active{false};
std::atomic<bool> g_drs_vetoed{false};
std::atomic<uint32_t> g_drs_veto_remaining{0};
std::atomic<uint32_t> g_drs_passes{0};
std::atomic<uint32_t> g_drs_patched{0};
std::atomic<bool> g_drs_upscaled{false};
std::mutex g_drs_reason_mutex;
char g_drs_reason[64] = {};

std::atomic<uint64_t> g_fps_frames{0};
std::atomic<uint64_t> g_fps_start_ns{0};
std::atomic<float> g_fps{0.0f};

std::atomic<uint64_t> g_fast_swapchain_bits{0};
std::atomic<uint32_t> g_fast_swap_width{0};
std::atomic<uint32_t> g_fast_swap_height{0};
std::atomic<bool> g_status_writer_registered{false};

template <typename H>
inline uint64_t SwapchainBits(H swapchain) noexcept {
    if constexpr (std::is_pointer_v<H>) {
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(swapchain));
    } else {
        return static_cast<uint64_t>(swapchain);
    }
}

std::mutex g_status_mutex;
std::mutex g_status_file_mutex; // one temp file per pid: serialize the rename across presenters
std::atomic<bool> g_present_seen{false};
std::once_flag g_status_writer_once;
Clock::time_point g_last_status_write{};
std::string g_last_status_content;

std::string StatusFileDirectory(const char* path) {
    if (path == nullptr) {
        return {};
    }
    const size_t slash = std::string{path}.find_last_of('/');
    return slash == std::string::npos ? std::string{"."} : std::string{path}.substr(0, slash);
}

bool WriteTextFile(const std::string& path, const std::string& content) {
    if (path.empty()) {
        return false;
    }
    const std::string directory = StatusFileDirectory(path.c_str());
    if (!directory.empty() && directory != ".") {
        std::string current;
        size_t position = directory[0] == '/' ? 1 : 0;
        while (position <= directory.size()) {
            const size_t slash = directory.find('/', position);
            current = directory.substr(0, slash == std::string::npos ? directory.size() : slash);
            if (!current.empty() && mkdir(current.c_str(), 0755) != 0 && errno != EEXIST) {
                return false;
            }
            if (slash == std::string::npos) {
                break;
            }
            position = slash + 1;
        }
    }
    const std::string temporary =
        path + ".tmp." + std::to_string(static_cast<long long>(getpid()));
    const int descriptor =
        open(temporary.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (descriptor < 0) {
        return false;
    }
    size_t offset = 0;
    while (offset < content.size()) {
        const ssize_t written =
            write(descriptor, content.data() + offset, content.size() - offset);
        if (written <= 0) {
            close(descriptor);
            unlink(temporary.c_str());
            return false;
        }
        offset += static_cast<size_t>(written);
    }
    close(descriptor);
    if (rename(temporary.c_str(), path.c_str()) != 0) {
        unlink(temporary.c_str());
        return false;
    }
    return true;
}

const char* PluginStatusName(int status) {
    switch (status) {
    case 1:
        return "not_loaded";
    case 2:
        return "not_target";
    case 3:
        return "skipped_channels";
    case 4:
        return "observe";
    case 5:
        return "executed";
    case 6:
        return "fallback";
    case 7:
        return "error";
    default:
        return "off";
    }
}

const char* UpscalerName() {
    if (const char* active = Overlay::ActiveUpscalerPath(); active != nullptr && active[0] != '\0') {
        return active;
    }
    switch (Upscaler()) {
    case UpscalerMode::kBuiltin:
        return "spatial";
    case UpscalerMode::kExternal: {
        const char* backend = Overlay::HostBackendPath();
        if (backend != nullptr && (std::strcmp(backend, "fsr4") == 0 ||
                                   std::strstr(backend, "fsr4") != nullptr)) {
            return "FSR 4";
        }
        if (backend != nullptr && (std::strcmp(backend, "fsr3") == 0 ||
                                   std::strstr(backend, "fsr3") != nullptr)) {
            return "FSR 3.1";
        }
        return "external backend";
    }
    default:
        return "off";
    }
}

bool IsRgba8Format(VkFormat format) {
    switch (format) {
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        return true;
    default:
        return false;
    }
}

uint32_t FindMemoryType(const DeviceState& state, uint32_t bits, VkMemoryPropertyFlags flags) {
    for (uint32_t i = 0; i < state.memory.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0 &&
            (state.memory.memoryTypes[i].propertyFlags & flags) == flags) {
            return i;
        }
    }
    return UINT32_MAX;
}

void NotePresentInternal() {
    const uint64_t now_ns = CpuTelemetry::MonoNs();
    uint64_t start_ns = g_fps_start_ns.load(std::memory_order_relaxed);
    if (start_ns == 0) {
        if (g_fps_start_ns.compare_exchange_strong(start_ns, now_ns, std::memory_order_relaxed)) {
            start_ns = now_ns;
        }
    }
    const uint64_t frames = g_fps_frames.fetch_add(1, std::memory_order_relaxed) + 1;
    if (now_ns > start_ns && (now_ns - start_ns) >= 1000000000ull) {
        uint64_t expected = start_ns;
        if (g_fps_start_ns.compare_exchange_strong(expected, now_ns, std::memory_order_relaxed)) {
            const uint64_t taken = g_fps_frames.exchange(0, std::memory_order_relaxed);
            const double sec = static_cast<double>(now_ns - start_ns) * 1e-9;
            if (sec > 0.0) {
                g_fps.store(static_cast<float>(static_cast<double>(taken) / sec),
                            std::memory_order_relaxed);
            }
        }
    }
    (void)frames;
}

void BuildStatusLines(char lines[6][192], int* count, uint32_t width, uint32_t height) {
    const uint32_t render_w = g_render_width.load(std::memory_order_relaxed) != 0
                                  ? g_render_width.load(std::memory_order_relaxed)
                                  : width;
    const uint32_t render_h = g_render_height.load(std::memory_order_relaxed) != 0
                                  ? g_render_height.load(std::memory_order_relaxed)
                                  : height;
    const uint32_t display_w = g_display_width.load(std::memory_order_relaxed) != 0
                                   ? g_display_width.load(std::memory_order_relaxed)
                                   : width;
    const uint32_t display_h = g_display_height.load(std::memory_order_relaxed) != 0
                                   ? g_display_height.load(std::memory_order_relaxed)
                                   : height;
    const FramePipeline::Synthesized::ScaleMode mode =
        FramePipeline::Synthesized::GetScaleMode();
    const int plugin_status = g_plugin_status.load(std::memory_order_relaxed);
    const char* plugin_text = PluginStatusName(plugin_status);
    if (g_drs_active.load(std::memory_order_relaxed) &&
        g_drs_upscaled.load(std::memory_order_relaxed) && plugin_status == 5) {
        plugin_text = "active (pre-UI)";
    }
    int used = 0;
    std::snprintf(lines[used++], sizeof(lines[0]),
                  "Mode: %s | upscaler: %s | plugin: %s",
                  FramePipeline::Synthesized::ScaleModeName(mode), UpscalerName(), plugin_text);
    std::snprintf(lines[used++], sizeof(lines[0]),
                  "Render: %ux%u | Display: %ux%u | Layer FPS: %.1f", render_w, render_h,
                  display_w, display_h, static_cast<double>(g_fps.load(std::memory_order_relaxed)));
    const char* scale = ImplicitProfile::ProfilePath();
    if (scale == nullptr) {
        scale = ImplicitProfile::SuggestedProfilePath();
    }
    std::snprintf(lines[used++], sizeof(lines[0]), "Profile: %s",
                  scale != nullptr ? scale : "(none)");
    std::snprintf(lines[used++], sizeof(lines[0]), "Sharpness: %.2f | %s",
                  static_cast<double>(Sharpness()), StatusText());
    if (g_drs_active.load(std::memory_order_relaxed)) {
        const bool vetoed = g_drs_vetoed.load(std::memory_order_relaxed);
        const uint32_t remaining = g_drs_veto_remaining.load(std::memory_order_relaxed);
        const uint32_t passes = g_drs_passes.load(std::memory_order_relaxed);
        const uint32_t patched = g_drs_patched.load(std::memory_order_relaxed);
        const bool upscaled = g_drs_upscaled.load(std::memory_order_relaxed);
        if (vetoed) {
            char reason[64] = {};
            {
                std::scoped_lock guard{g_drs_reason_mutex};
                std::snprintf(reason, sizeof(reason), "%s",
                              g_drs_reason[0] != '\0' ? g_drs_reason : "veto");
            }
            std::snprintf(lines[used++], sizeof(lines[0]),
                          "DRS: vetoed (%s, %u frames) | patched=%u", reason, remaining,
                          patched);
        } else {
            std::snprintf(lines[used++], sizeof(lines[0]),
                          "DRS: %s | passes=%u | patched=%u",
                          upscaled ? "active" : "standby", passes, patched);
        }
    }
    *count = used;
}

void MaybeWriteStatus(uint32_t width, uint32_t height, bool mesh_open) {
    if (!Enabled()) {
        return;
    }
    const Clock::time_point now = Clock::now();
    {
        std::scoped_lock guard{g_status_mutex};
        if (g_last_status_write.time_since_epoch().count() != 0 &&
            now - g_last_status_write < std::chrono::milliseconds(250)) {
            return;
        }
    }
    const std::string path = StatusPath();
    if (path.empty()) {
        return;
    }
    const MenuSnapshot snapshot = Snapshot();
    std::string preset = "custom";
    if (snapshot.item_count > 2) {
        preset = snapshot.items[2].value;
    }
    const uint32_t render_w = g_render_width.load(std::memory_order_relaxed);
    const uint32_t render_h = g_render_height.load(std::memory_order_relaxed);
    const uint32_t display_w = g_display_width.load(std::memory_order_relaxed);
    const uint32_t display_h = g_display_height.load(std::memory_order_relaxed);
    const bool drs_active = g_drs_active.load(std::memory_order_relaxed);
    const bool drs_vetoed = g_drs_vetoed.load(std::memory_order_relaxed);
    const bool drs_upscaled = g_drs_upscaled.load(std::memory_order_relaxed);
    const char* drs_state = !drs_active
                                ? "off"
                                : (drs_vetoed ? "vetoed" : (drs_upscaled ? "active" : "standby"));
    uint32_t layer_cpu_us = 0;
    uint32_t submit_us = 0;
    uint32_t present_us = 0;
    uint32_t input_us = 0;
    GetCpuTelemetry(&layer_cpu_us, &submit_us, &present_us, &input_us);
    char buffer[1408];
    std::snprintf(buffer, sizeof(buffer),
                  "open=%d\nupscaler=%s\npreset=%s\nrender_scale=%.2f\nsharpness=%.2f\n"
                  "scale_mode=%s\nrender=%ux%u\ndisplay=%ux%u\nplugin_status=%s\nfps=%.1f\n"
                  "profile=%s\nsaved=%d\ndrs=%s\ndrs_veto_remaining=%u\ndrs_passes=%u\n"
                  "drs_patched=%u\nlayer_cpu_us=%u\nsubmit_us=%u\npresent_us=%u\n"
                  "input_us=%u\nstatus=%s\n",
                  mesh_open ? 1 : 0, UpscalerName(), preset.c_str(),
                  static_cast<double>(RuntimeRenderScale() > 0.0f
                                          ? RuntimeRenderScale()
                                          : FramePipeline::Synthesized::RenderScale()),
                  static_cast<double>(Sharpness()),
                  FramePipeline::Synthesized::ScaleModeName(
                      FramePipeline::Synthesized::GetScaleMode()),
                  render_w != 0 ? render_w : width, render_h != 0 ? render_h : height,
                  display_w != 0 ? display_w : width, display_h != 0 ? display_h : height,
                  PluginStatusName(g_plugin_status.load(std::memory_order_relaxed)),
                  static_cast<double>(g_fps.load(std::memory_order_relaxed)),
                  ImplicitProfile::ProfilePath() != nullptr
                      ? ImplicitProfile::ProfilePath()
                      : (ImplicitProfile::SuggestedProfilePath() != nullptr
                             ? ImplicitProfile::SuggestedProfilePath()
                             : "(none)"),
                  snapshot.item_count > 4 && std::strcmp(snapshot.items[4].value, "saved") == 0
                      ? 1
                      : 0,
                  drs_state, g_drs_veto_remaining.load(std::memory_order_relaxed),
                  g_drs_passes.load(std::memory_order_relaxed),
                  g_drs_patched.load(std::memory_order_relaxed), layer_cpu_us, submit_us,
                  present_us, input_us, StatusText());
    {
        std::scoped_lock guard{g_status_mutex};
        if (g_last_status_content == buffer) {
            g_last_status_write = now;
            return;
        }
        g_last_status_content = buffer;
        g_last_status_write = now;
    }
    std::scoped_lock file_guard{g_status_file_mutex};
    WriteTextFile(path, buffer);
}

void MaybeWriteStatusFromWorker() {
    if (!g_present_seen.load(std::memory_order_acquire)) {
        return;
    }
    const uint32_t width = g_display_width.load(std::memory_order_relaxed);
    const uint32_t height = g_display_height.load(std::memory_order_relaxed);
    MaybeWriteStatus(width, height, IsOpen());
}

bool CreateBuffer(const DeviceState& state, VkDeviceSize size, VkBufferUsageFlags usage,
                  VkMemoryPropertyFlags properties, VkBuffer* buffer, VkDeviceMemory* memory,
                  void** mapped) {
    if (size == 0) {
        return false;
    }
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (state.api.create_buffer(state.device, &info, nullptr, buffer) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements requirements{};
    state.api.get_buffer_memory_requirements(state.device, *buffer, &requirements);
    const uint32_t type = FindMemoryType(state, requirements.memoryTypeBits, properties);
    if (type == UINT32_MAX) {
        state.api.destroy_buffer(state.device, *buffer, nullptr);
        *buffer = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = type;
    if (state.api.allocate_memory(state.device, &allocate, nullptr, memory) != VK_SUCCESS) {
        state.api.destroy_buffer(state.device, *buffer, nullptr);
        *buffer = VK_NULL_HANDLE;
        return false;
    }
    if (state.api.bind_buffer_memory(state.device, *buffer, *memory, 0) != VK_SUCCESS) {
        state.api.destroy_buffer(state.device, *buffer, nullptr);
        state.api.free_memory(state.device, *memory, nullptr);
        *buffer = VK_NULL_HANDLE;
        *memory = VK_NULL_HANDLE;
        return false;
    }
    if (mapped != nullptr) {
        if (state.api.map_memory(state.device, *memory, 0, size, 0, mapped) != VK_SUCCESS) {
            state.api.destroy_buffer(state.device, *buffer, nullptr);
            state.api.free_memory(state.device, *memory, nullptr);
            *buffer = VK_NULL_HANDLE;
            *memory = VK_NULL_HANDLE;
            return false;
        }
    }
    return true;
}

bool CreateImage(const DeviceState& state, uint32_t width, uint32_t height, VkFormat format,
                 VkImageUsageFlags usage, VkImage* image, VkDeviceMemory* memory) {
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
    if (state.api.create_image(state.device, &info, nullptr, image) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements requirements{};
    state.api.get_image_memory_requirements(state.device, *image, &requirements);
    const uint32_t type =
        FindMemoryType(state, requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type == UINT32_MAX) {
        state.api.destroy_image(state.device, *image, nullptr);
        *image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = type;
    if (state.api.allocate_memory(state.device, &allocate, nullptr, memory) != VK_SUCCESS ||
        state.api.bind_image_memory(state.device, *image, *memory, 0) != VK_SUCCESS) {
        state.api.destroy_image(state.device, *image, nullptr);
        if (*memory != VK_NULL_HANDLE) {
            state.api.free_memory(state.device, *memory, nullptr);
        }
        *image = VK_NULL_HANDLE;
        *memory = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

void ImageBarrier(const DeviceState& state, VkCommandBuffer command,
                  VkImage image, VkImageAspectFlags aspect, VkImageLayout old_layout,
                  VkImageLayout new_layout, VkAccessFlags source_access,
                  VkAccessFlags destination_access, VkPipelineStageFlags source_stage,
                  VkPipelineStageFlags destination_stage) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = source_access;
    barrier.dstAccessMask = destination_access;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {aspect, 0, 1, 0, 1};
    state.api.cmd_pipeline_barrier(command, source_stage, destination_stage, 0, 0, nullptr, 0,
                                   nullptr, 1, &barrier);
}

void BufferBarrier(const DeviceState& state, VkCommandBuffer command, VkBuffer buffer,
                   VkDeviceSize offset, VkDeviceSize size, VkAccessFlags source_access,
                   VkAccessFlags destination_access, VkPipelineStageFlags source_stage,
                   VkPipelineStageFlags destination_stage) {
    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = source_access;
    barrier.dstAccessMask = destination_access;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffer;
    barrier.offset = offset;
    barrier.size = size;
    state.api.cmd_pipeline_barrier(command, source_stage, destination_stage, 0, 0, nullptr, 1,
                                   &barrier, 0, nullptr);
}

bool WaitFence(DeviceState* state) {
    if (!state->fence_busy) {
        return true;
    }
    state->fence_busy = false;
    return state->api.wait_for_fences(state->device, 1, &state->fence, VK_TRUE, UINT64_MAX) ==
               VK_SUCCESS &&
           state->api.reset_fences(state->device, 1, &state->fence) == VK_SUCCESS;
}

bool UploadFont(DeviceState* state) {
    std::array<unsigned char, kFontWidth * kFontHeight> pixels{};
    for (int glyph = 0; glyph < 96; ++glyph) {
        const int column = glyph % 16;
        const int row = glyph / 16;
        for (int y = 0; y < 8; ++y) {
            const unsigned char bits = Font::kFont8x8[glyph + 32][y];
            for (int x = 0; x < 8; ++x) {
                if ((bits & (1u << x)) != 0) {
                    pixels[static_cast<size_t>(row * 8 + y) * kFontWidth +
                           static_cast<size_t>(column * 8 + x)] = 255;
                }
            }
        }
    }
    VkBuffer staging = VK_NULL_HANDLE;
    VkDeviceMemory staging_memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    if (!CreateBuffer(*state, pixels.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      &staging, &staging_memory, &mapped)) {
        return false;
    }
    std::memcpy(mapped, pixels.data(), pixels.size());
    state->api.unmap_memory(state->device, staging_memory);

    if (state->api.reset_command_buffer(state->command_buffer, 0) != VK_SUCCESS) {
        state->api.destroy_buffer(state->device, staging, nullptr);
        state->api.free_memory(state->device, staging_memory, nullptr);
        return false;
    }
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    state->api.begin_command_buffer(state->command_buffer, &begin);
    ImageBarrier(*state, state->command_buffer, state->font_image, VK_IMAGE_ASPECT_COLOR_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {kFontWidth, kFontHeight, 1};
    state->api.cmd_copy_buffer_to_image(state->command_buffer, staging, state->font_image,
                                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    ImageBarrier(*state, state->command_buffer, state->font_image, VK_IMAGE_ASPECT_COLOR_BIT,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    state->api.end_command_buffer(state->command_buffer);
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &state->command_buffer;
    const bool submitted =
        state->api.queue_submit(state->queue, 1, &submit, state->fence) == VK_SUCCESS;
    if (submitted) {
        state->fence_busy = true;
        WaitFence(state);
    }
    state->api.destroy_buffer(state->device, staging, nullptr);
    state->api.free_memory(state->device, staging_memory, nullptr);
    return submitted;
}

void DestroySlot(DeviceState* state, ImageSlot* slot) {
    if (state == nullptr) {
        return;
    }
    if (slot->framebuffer != VK_NULL_HANDLE) {
        state->api.destroy_framebuffer(state->device, slot->framebuffer, nullptr);
    }
    if (slot->view != VK_NULL_HANDLE) {
        state->api.destroy_image_view(state->device, slot->view, nullptr);
    }
    if (slot->semaphore != VK_NULL_HANDLE) {
        state->api.destroy_semaphore(state->device, slot->semaphore, nullptr);
    }
    *slot = ImageSlot{};
}

void DestroyDeviceState(DeviceState* state) {
    if (state == nullptr) {
        return;
    }
    WaitFence(state);
    if (state->api.device_wait_idle != nullptr && state->device != VK_NULL_HANDLE) {
        state->api.device_wait_idle(state->device);
    }
    for (auto it = g_slots.begin(); it != g_slots.end();) {
        if (it->second.device == state->device) {
            DestroySlot(state, &it->second);
            it = g_slots.erase(it);
        } else {
            ++it;
        }
    }
    for (UiFormat& format : state->formats) {
        if (format.pipeline != VK_NULL_HANDLE) {
            state->api.destroy_pipeline(state->device, format.pipeline, nullptr);
        }
        if (format.render_pass != VK_NULL_HANDLE) {
            state->api.destroy_render_pass(state->device, format.render_pass, nullptr);
        }
    }
    if (state->sharp_pipeline != VK_NULL_HANDLE) {
        state->api.destroy_pipeline(state->device, state->sharp_pipeline, nullptr);
    }
    if (state->sharp_source != VK_NULL_HANDLE) {
        state->api.destroy_buffer(state->device, state->sharp_source, nullptr);
    }
    if (state->sharp_source_memory != VK_NULL_HANDLE) {
        state->api.free_memory(state->device, state->sharp_source_memory, nullptr);
    }
    if (state->sharp_destination != VK_NULL_HANDLE) {
        state->api.destroy_buffer(state->device, state->sharp_destination, nullptr);
    }
    if (state->sharp_destination_memory != VK_NULL_HANDLE) {
        state->api.free_memory(state->device, state->sharp_destination_memory, nullptr);
    }
    if (state->vertex_buffer != VK_NULL_HANDLE) {
        state->api.destroy_buffer(state->device, state->vertex_buffer, nullptr);
    }
    if (state->vertex_mapped != nullptr && state->vertex_memory != VK_NULL_HANDLE) {
        state->api.unmap_memory(state->device, state->vertex_memory);
    }
    if (state->vertex_memory != VK_NULL_HANDLE) {
        state->api.free_memory(state->device, state->vertex_memory, nullptr);
    }
    if (state->descriptor_pool != VK_NULL_HANDLE) {
        state->api.destroy_descriptor_pool(state->device, state->descriptor_pool, nullptr);
    }
    if (state->ui_pipeline_layout != VK_NULL_HANDLE) {
        state->api.destroy_pipeline_layout(state->device, state->ui_pipeline_layout, nullptr);
    }
    if (state->sharp_pipeline_layout != VK_NULL_HANDLE) {
        state->api.destroy_pipeline_layout(state->device, state->sharp_pipeline_layout, nullptr);
    }
    if (state->ui_set_layout != VK_NULL_HANDLE) {
        state->api.destroy_descriptor_set_layout(state->device, state->ui_set_layout, nullptr);
    }
    if (state->sharp_set_layout != VK_NULL_HANDLE) {
        state->api.destroy_descriptor_set_layout(state->device, state->sharp_set_layout, nullptr);
    }
    if (state->ui_vert != VK_NULL_HANDLE) {
        state->api.destroy_shader_module(state->device, state->ui_vert, nullptr);
    }
    if (state->ui_frag != VK_NULL_HANDLE) {
        state->api.destroy_shader_module(state->device, state->ui_frag, nullptr);
    }
    if (state->sharp_module != VK_NULL_HANDLE) {
        state->api.destroy_shader_module(state->device, state->sharp_module, nullptr);
    }
    if (state->font_view != VK_NULL_HANDLE) {
        state->api.destroy_image_view(state->device, state->font_view, nullptr);
    }
    if (state->font_image != VK_NULL_HANDLE) {
        state->api.destroy_image(state->device, state->font_image, nullptr);
    }
    if (state->font_memory != VK_NULL_HANDLE) {
        state->api.free_memory(state->device, state->font_memory, nullptr);
    }
    if (state->sampler != VK_NULL_HANDLE) {
        state->api.destroy_sampler(state->device, state->sampler, nullptr);
    }
    if (state->command_pool != VK_NULL_HANDLE) {
        state->api.destroy_command_pool(state->device, state->command_pool, nullptr);
    }
    if (state->fence != VK_NULL_HANDLE) {
        state->api.destroy_fence(state->device, state->fence, nullptr);
    }
    *state = DeviceState{};
}

bool CreateDeviceResources(DeviceState* state) {
    const VkDevice device = state->device;
    const Api& api = state->api;

    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = state->queue_family;
    if (api.create_command_pool(device, &pool_info, nullptr, &state->command_pool) !=
        VK_SUCCESS) {
        return false;
    }
    VkCommandBufferAllocateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    buffer_info.commandPool = state->command_pool;
    buffer_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    buffer_info.commandBufferCount = 1;
    if (api.allocate_command_buffers(device, &buffer_info, &state->command_buffer) !=
            VK_SUCCESS ||
        state->command_buffer == VK_NULL_HANDLE) {
        return false;
    }
    // A layer allocating a dispatchable VkCommandBuffer directly down the chain bypasses the
    // loader trampoline; copy VkDevice's dispatch table pointer into the child (same as
    // swapchain_upscale.cpp) or vkResetCommandBuffer reaches the validation layer with an
    // unknown dispatch and aborts.
    *reinterpret_cast<void**>(state->command_buffer) =
        *reinterpret_cast<void* const*>(device);
    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (api.create_fence(device, &fence_info, nullptr, &state->fence) != VK_SUCCESS) {
        return false;
    }

    VkSamplerCreateInfo sampler_info{};
    sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampler_info.magFilter = VK_FILTER_NEAREST;
    sampler_info.minFilter = VK_FILTER_NEAREST;
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_info.maxLod = 0.0f;
    if (api.create_sampler(device, &sampler_info, nullptr, &state->sampler) != VK_SUCCESS) {
        return false;
    }

    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    if (!CreateImage(*state, kFontWidth, kFontHeight, VK_FORMAT_R8_UNORM,
                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &image,
                     &memory)) {
        return false;
    }
    state->font_image = image;
    state->font_memory = memory;
    VkImageViewCreateInfo view_info{};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = state->font_image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = VK_FORMAT_R8_UNORM;
    view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (api.create_image_view(device, &view_info, nullptr, &state->font_view) != VK_SUCCESS) {
        return false;
    }
    if (!UploadFont(state)) {
        return false;
    }

    VkDescriptorSetLayoutBinding ui_binding{};
    ui_binding.binding = 0;
    ui_binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    ui_binding.descriptorCount = 1;
    ui_binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    ui_binding.pImmutableSamplers = &state->sampler;
    VkDescriptorSetLayoutCreateInfo ui_layout_info{};
    ui_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ui_layout_info.bindingCount = 1;
    ui_layout_info.pBindings = &ui_binding;
    if (api.create_descriptor_set_layout(device, &ui_layout_info, nullptr,
                                         &state->ui_set_layout) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorSetLayoutBinding sharp_bindings[2]{};
    for (int i = 0; i < 2; ++i) {
        sharp_bindings[i].binding = static_cast<uint32_t>(i);
        sharp_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        sharp_bindings[i].descriptorCount = 1;
        sharp_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo sharp_layout_info{};
    sharp_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sharp_layout_info.bindingCount = 2;
    sharp_layout_info.pBindings = sharp_bindings;
    if (api.create_descriptor_set_layout(device, &sharp_layout_info, nullptr,
                                         &state->sharp_set_layout) != VK_SUCCESS) {
        return false;
    }

    VkPushConstantRange ui_push{};
    ui_push.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    ui_push.offset = 0;
    ui_push.size = sizeof(float) * 2;
    VkPipelineLayoutCreateInfo ui_pipeline_info{};
    ui_pipeline_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    ui_pipeline_info.setLayoutCount = 1;
    ui_pipeline_info.pSetLayouts = &state->ui_set_layout;
    ui_pipeline_info.pushConstantRangeCount = 1;
    ui_pipeline_info.pPushConstantRanges = &ui_push;
    if (api.create_pipeline_layout(device, &ui_pipeline_info, nullptr,
                                    &state->ui_pipeline_layout) != VK_SUCCESS) {
        return false;
    }

    VkPushConstantRange sharp_push{};
    sharp_push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    sharp_push.offset = 0;
    sharp_push.size = sizeof(float) + sizeof(uint32_t) * 2;
    VkPipelineLayoutCreateInfo sharp_pipeline_info{};
    sharp_pipeline_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    sharp_pipeline_info.setLayoutCount = 1;
    sharp_pipeline_info.pSetLayouts = &state->sharp_set_layout;
    sharp_pipeline_info.pushConstantRangeCount = 1;
    sharp_pipeline_info.pPushConstantRanges = &sharp_push;
    if (api.create_pipeline_layout(device, &sharp_pipeline_info, nullptr,
                                    &state->sharp_pipeline_layout) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorPoolSize sizes[2]{};
    sizes[0].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    sizes[0].descriptorCount = 1;
    sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sizes[1].descriptorCount = 4;
    VkDescriptorPoolCreateInfo descriptor_info{};
    descriptor_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    descriptor_info.maxSets = 2;
    descriptor_info.poolSizeCount = 2;
    descriptor_info.pPoolSizes = sizes;
    if (api.create_descriptor_pool(device, &descriptor_info, nullptr,
                                   &state->descriptor_pool) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorSetAllocateInfo ui_set_info{};
    ui_set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ui_set_info.descriptorPool = state->descriptor_pool;
    ui_set_info.descriptorSetCount = 1;
    ui_set_info.pSetLayouts = &state->ui_set_layout;
    if (api.allocate_descriptor_sets(device, &ui_set_info, &state->ui_set) != VK_SUCCESS) {
        return false;
    }
    VkDescriptorImageInfo font_descriptor{};
    font_descriptor.sampler = state->sampler;
    font_descriptor.imageView = state->font_view;
    font_descriptor.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkWriteDescriptorSet font_write{};
    font_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    font_write.dstSet = state->ui_set;
    font_write.dstBinding = 0;
    font_write.descriptorCount = 1;
    font_write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    font_write.pImageInfo = &font_descriptor;
    api.update_descriptor_sets(device, 1, &font_write, 0, nullptr);

    VkShaderModuleCreateInfo module_info{};
    module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    module_info.codeSize = kOverlayVertSpirv.size;
    module_info.pCode = kOverlayVertSpirv.data;
    if (api.create_shader_module(device, &module_info, nullptr, &state->ui_vert) != VK_SUCCESS) {
        return false;
    }
    module_info.codeSize = kOverlayFragSpirv.size;
    module_info.pCode = kOverlayFragSpirv.data;
    if (api.create_shader_module(device, &module_info, nullptr, &state->ui_frag) != VK_SUCCESS) {
        return false;
    }
    module_info.codeSize = kSharpnessCompSpirv.size;
    module_info.pCode = kSharpnessCompSpirv.data;
    if (api.create_shader_module(device, &module_info, nullptr, &state->sharp_module) !=
        VK_SUCCESS) {
        return false;
    }

    VkComputePipelineCreateInfo compute_info{};
    compute_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    compute_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    compute_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    compute_info.stage.module = state->sharp_module;
    compute_info.stage.pName = "main";
    compute_info.layout = state->sharp_pipeline_layout;
    if (api.create_compute_pipelines(device, VK_NULL_HANDLE, 1, &compute_info, nullptr,
                                     &state->sharp_pipeline) != VK_SUCCESS) {
        state->sharp_pipeline = VK_NULL_HANDLE;
        state->sharp_ready = false;
    } else {
        state->sharp_ready = true;
    }

    VkDescriptorSetAllocateInfo sharp_set_info{};
    sharp_set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    sharp_set_info.descriptorPool = state->descriptor_pool;
    sharp_set_info.descriptorSetCount = 1;
    sharp_set_info.pSetLayouts = &state->sharp_set_layout;
    if (api.allocate_descriptor_sets(device, &sharp_set_info, &state->sharp_set) != VK_SUCCESS) {
        state->sharp_ready = false;
    }
    state->ui_ready = true;
    return true;
}

bool EnsureDevice(const BineShaderMods::DeviceData& data, DeviceState** out) {
    const auto it = g_devices.find(data.device);
    if (it != g_devices.end()) {
        *out = it->second.failed ? nullptr : &it->second;
        return !it->second.failed;
    }
    DeviceState state;
    state.device = data.device;
    state.physical = data.physical;
    state.instance = data.instance;
    state.queue = data.queue;
    state.queue_family = data.queue_family;
    if (!state.api.Resolve(data)) {
        Log("bine-shader-mods: overlay: device functions unavailable\n");
        g_devices[data.device] = std::move(state);
        g_devices[data.device].failed = true;
        *out = nullptr;
        return false;
    }
    if (state.api.get_memory_properties != nullptr && state.physical != VK_NULL_HANDLE) {
        state.api.get_memory_properties(state.physical, &state.memory);
    }
    if (state.queue == VK_NULL_HANDLE || state.memory.memoryTypeCount == 0 ||
        !CreateDeviceResources(&state)) {
        Log("bine-shader-mods: overlay: resource creation failed\n");
        DestroyDeviceState(&state);
        state.failed = true;
        g_devices[data.device] = std::move(state);
        *out = nullptr;
        return false;
    }
    g_devices[data.device] = std::move(state);
    *out = &g_devices[data.device];
    return true;
}

UiFormat* EnsureFormat(DeviceState* state, VkFormat format) {
    for (UiFormat& cached : state->formats) {
        if (cached.format == format) {
            return &cached;
        }
    }
    UiFormat entry;
    entry.format = format;
    VkAttachmentDescription attachment{};
    attachment.format = format;
    attachment.samples = VK_SAMPLE_COUNT_1_BIT;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachment.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    attachment.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    VkAttachmentReference reference{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &reference;
    VkSubpassDependency dependencies[2]{};
    dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    dependencies[0].dstSubpass = 0;
    dependencies[0].srcStageMask =
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    dependencies[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependencies[0].srcAccessMask = 0;
    dependencies[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dependencies[1].srcSubpass = 0;
    dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    dependencies[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependencies[1].dstStageMask = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    dependencies[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dependencies[1].dstAccessMask = 0;
    VkRenderPassCreateInfo pass_info{};
    pass_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    pass_info.attachmentCount = 1;
    pass_info.pAttachments = &attachment;
    pass_info.subpassCount = 1;
    pass_info.pSubpasses = &subpass;
    pass_info.dependencyCount = 2;
    pass_info.pDependencies = dependencies;
    if (state->api.create_render_pass(state->device, &pass_info, nullptr, &entry.render_pass) !=
        VK_SUCCESS) {
        return nullptr;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = state->ui_vert;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = state->ui_frag;
    stages[1].pName = "main";
    VkVertexInputBindingDescription binding{0, kUiVertexBytes, VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attributes[3]{};
    attributes[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT,
                     static_cast<uint32_t>(offsetof(UiVertex, x))};
    attributes[1] = {1, 0, VK_FORMAT_R32G32_SFLOAT,
                     static_cast<uint32_t>(offsetof(UiVertex, u))};
    attributes[2] = {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT,
                     static_cast<uint32_t>(offsetof(UiVertex, r))};
    VkPipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertex_input.vertexBindingDescriptionCount = 1;
    vertex_input.pVertexBindingDescriptions = &binding;
    vertex_input.vertexAttributeDescriptionCount = 3;
    vertex_input.pVertexAttributeDescriptions = attributes;
    VkPipelineInputAssemblyStateCreateInfo assembly{};
    assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport viewport{0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f};
    VkRect2D scissor{{0, 0}, {1, 1}};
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
    VkPipelineColorBlendAttachmentState blend{};
    blend.blendEnable = VK_TRUE;
    blend.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend.colorBlendOp = VK_BLEND_OP_ADD;
    blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend.alphaBlendOp = VK_BLEND_OP_ADD;
    blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo color_blend{};
    color_blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    color_blend.attachmentCount = 1;
    color_blend.pAttachments = &blend;
    const VkDynamicState dynamic_states[2] = {VK_DYNAMIC_STATE_VIEWPORT,
                                              VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamic_states;
    VkGraphicsPipelineCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipeline_info.stageCount = 2;
    pipeline_info.pStages = stages;
    pipeline_info.pVertexInputState = &vertex_input;
    pipeline_info.pInputAssemblyState = &assembly;
    pipeline_info.pViewportState = &viewport_state;
    pipeline_info.pRasterizationState = &raster;
    pipeline_info.pMultisampleState = &multisample;
    pipeline_info.pColorBlendState = &color_blend;
    pipeline_info.pDynamicState = &dynamic;
    pipeline_info.layout = state->ui_pipeline_layout;
    pipeline_info.renderPass = entry.render_pass;
    pipeline_info.subpass = 0;
    if (state->api.create_graphics_pipelines(state->device, VK_NULL_HANDLE, 1, &pipeline_info,
                                              nullptr, &entry.pipeline) != VK_SUCCESS) {
        state->api.destroy_render_pass(state->device, entry.render_pass, nullptr);
        return nullptr;
    }
    state->formats.push_back(entry);
    return &state->formats.back();
}

ImageSlot* EnsureSlot(DeviceState* state, VkImage image, VkFormat format, uint32_t width,
                      uint32_t height, VkImageUsageFlags usage, VkSwapchainKHR swapchain,
                      bool need_ui) {
    const auto existing = g_slots.find(image);
    if (existing != g_slots.end() && existing->second.device == state->device) {
        if (need_ui && existing->second.framebuffer == VK_NULL_HANDLE &&
            (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0 && state->ui_ready) {
            UiFormat* ui_format = EnsureFormat(state, format);
            if (ui_format != nullptr) {
                VkFramebufferCreateInfo framebuffer_info{};
                framebuffer_info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
                framebuffer_info.renderPass = ui_format->render_pass;
                framebuffer_info.attachmentCount = 1;
                framebuffer_info.pAttachments = &existing->second.view;
                framebuffer_info.width = width;
                framebuffer_info.height = height;
                framebuffer_info.layers = 1;
                if (state->api.create_framebuffer(state->device, &framebuffer_info, nullptr,
                                                  &existing->second.framebuffer) == VK_SUCCESS) {
                    existing->second.render_pass = ui_format->render_pass;
                }
            }
        }
        return &existing->second;
    }
    ImageSlot slot;
    slot.device = state->device;
    slot.swapchain = swapchain;
    slot.image = image;
    VkImageViewCreateInfo view_info{};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = format;
    view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (state->api.create_image_view(state->device, &view_info, nullptr, &slot.view) !=
        VK_SUCCESS) {
        return nullptr;
    }
    VkSemaphoreCreateInfo semaphore_info{};
    semaphore_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    if (state->api.create_semaphore(state->device, &semaphore_info, nullptr,
                                    &slot.semaphore) != VK_SUCCESS) {
        state->api.destroy_image_view(state->device, slot.view, nullptr);
        return nullptr;
    }
    if (need_ui && (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0 && state->ui_ready) {
        UiFormat* ui_format = EnsureFormat(state, format);
        if (ui_format != nullptr) {
            VkFramebufferCreateInfo framebuffer_info{};
            framebuffer_info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            framebuffer_info.renderPass = ui_format->render_pass;
            framebuffer_info.attachmentCount = 1;
            framebuffer_info.pAttachments = &slot.view;
            framebuffer_info.width = width;
            framebuffer_info.height = height;
            framebuffer_info.layers = 1;
            if (state->api.create_framebuffer(state->device, &framebuffer_info, nullptr,
                                              &slot.framebuffer) == VK_SUCCESS) {
                slot.render_pass = ui_format->render_pass;
            }
        }
    }
    g_slots[image] = slot;
    return &g_slots[image];
}

bool EnsureVertexBuffer(DeviceState* state, VkDeviceSize size) {
    if (size <= state->vertex_capacity) {
        return true;
    }
    VkDeviceSize capacity = std::max<VkDeviceSize>(size, 4096);
    capacity = (capacity + kVertexAlignment - 1) & ~(kVertexAlignment - 1);
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    if (!CreateBuffer(*state, capacity, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      &buffer, &memory, &mapped)) {
        return false;
    }
    if (state->vertex_buffer != VK_NULL_HANDLE) {
        state->api.destroy_buffer(state->device, state->vertex_buffer, nullptr);
    }
    if (state->vertex_mapped != nullptr && state->vertex_memory != VK_NULL_HANDLE) {
        state->api.unmap_memory(state->device, state->vertex_memory);
    }
    if (state->vertex_memory != VK_NULL_HANDLE) {
        state->api.free_memory(state->device, state->vertex_memory, nullptr);
    }
    state->vertex_buffer = buffer;
    state->vertex_memory = memory;
    state->vertex_mapped = mapped;
    state->vertex_capacity = capacity;
    return true;
}

bool EnsureSharpBuffer(DeviceState* state, uint32_t width, uint32_t height) {
    const VkDeviceSize bytes =
        static_cast<VkDeviceSize>(width) * static_cast<VkDeviceSize>(height) * 4u;
    if (bytes == 0) {
        return false;
    }
    if (state->sharp_bytes == bytes && state->sharp_source != VK_NULL_HANDLE &&
        state->sharp_destination != VK_NULL_HANDLE && state->sharp_descriptors_valid) {
        return true;
    }
    VkBuffer source = VK_NULL_HANDLE;
    VkDeviceMemory source_memory = VK_NULL_HANDLE;
    VkBuffer destination = VK_NULL_HANDLE;
    VkDeviceMemory destination_memory = VK_NULL_HANDLE;
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkMemoryPropertyFlags properties = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (!CreateBuffer(*state, bytes, usage, properties, &source, &source_memory, nullptr) ||
        !CreateBuffer(*state, bytes, usage, properties, &destination, &destination_memory,
                      nullptr)) {
        if (source != VK_NULL_HANDLE) {
            state->api.destroy_buffer(state->device, source, nullptr);
        }
        if (source_memory != VK_NULL_HANDLE) {
            state->api.free_memory(state->device, source_memory, nullptr);
        }
        if (destination != VK_NULL_HANDLE) {
            state->api.destroy_buffer(state->device, destination, nullptr);
        }
        if (destination_memory != VK_NULL_HANDLE) {
            state->api.free_memory(state->device, destination_memory, nullptr);
        }
        return false;
    }
    if (state->sharp_source != VK_NULL_HANDLE) {
        state->api.destroy_buffer(state->device, state->sharp_source, nullptr);
    }
    if (state->sharp_source_memory != VK_NULL_HANDLE) {
        state->api.free_memory(state->device, state->sharp_source_memory, nullptr);
    }
    if (state->sharp_destination != VK_NULL_HANDLE) {
        state->api.destroy_buffer(state->device, state->sharp_destination, nullptr);
    }
    if (state->sharp_destination_memory != VK_NULL_HANDLE) {
        state->api.free_memory(state->device, state->sharp_destination_memory, nullptr);
    }
    state->sharp_source = source;
    state->sharp_source_memory = source_memory;
    state->sharp_destination = destination;
    state->sharp_destination_memory = destination_memory;
    state->sharp_bytes = bytes;
    state->sharp_width = width;
    state->sharp_height = height;

    VkDescriptorBufferInfo source_info{source, 0, bytes};
    VkDescriptorBufferInfo destination_info{destination, 0, bytes};
    VkWriteDescriptorSet writes[2]{};
    for (int i = 0; i < 2; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = state->sharp_set;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = i == 0 ? &source_info : &destination_info;
    }
    state->api.update_descriptor_sets(state->device, 2, writes, 0, nullptr);
    state->sharp_descriptors_valid = true;
    return true;
}

bool SubmitOverlay(VkQueue queue, const VkPresentInfoKHR* info, DeviceState* state,
                   ImageSlot* slot, VkImage image, VkFormat format, uint32_t width,
                   uint32_t height, VkImageUsageFlags usage, bool menu_open,
                   VkSemaphore* out_semaphore) {
    if (out_semaphore == nullptr) {
        return false;
    }
    *out_semaphore = VK_NULL_HANDLE;
    // Wait before touching the sharp buffers, vertex mapping, descriptor sets or the command
    // buffer: a previous submit may still be reading them, and EnsureSharpBuffer destroys and
    // recreates buffers when the swapchain size changes.
    if (!WaitFence(state)) {
        return false;
    }
    const float sharpness = Sharpness();
    const bool transfer_ok = (usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0 &&
                             (usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0;
    const bool sharp_requested =
        sharpness > 0.0f && !FramePipeline::ConsumeUpscalerSharpnessApplied(state->device);
    bool sharp = sharp_requested && transfer_ok && IsRgba8Format(format) &&
                 state->sharp_ready && EnsureSharpBuffer(state, width, height);
    if (sharp_requested && !sharp) {
        if (!transfer_ok) {
            NoteStatus("sharpness unavailable: swapchain has no TRANSFER_SRC/DST");
        } else if (!IsRgba8Format(format)) {
            NoteStatus("sharpness unavailable: swapchain format is not 32-bit RGBA8");
        } else if (!state->sharp_ready) {
            NoteStatus("sharpness unavailable: compute pipeline failed");
        } else {
            NoteStatus("sharpness unavailable: buffer allocation failed");
        }
    }
    UiDrawList draw_list;
    char status_lines[6][192] = {};
    int status_count = 0;
    BuildStatusLines(status_lines, &status_count, width, height);
    const char* status_ptrs[6] = {};
    for (int i = 0; i < status_count; ++i) {
        status_ptrs[i] = status_lines[i];
    }
    if (menu_open) {
        const uint32_t rw = g_render_width.load(std::memory_order_relaxed) != 0
                                ? g_render_width.load(std::memory_order_relaxed)
                                : width;
        const uint32_t rh = g_render_height.load(std::memory_order_relaxed) != 0
                                ? g_render_height.load(std::memory_order_relaxed)
                                : height;
        const uint32_t dw = g_display_width.load(std::memory_order_relaxed) != 0
                                ? g_display_width.load(std::memory_order_relaxed)
                                : width;
        const uint32_t dh = g_display_height.load(std::memory_order_relaxed) != 0
                                ? g_display_height.load(std::memory_order_relaxed)
                                : height;
        const float fps = g_fps.load(std::memory_order_relaxed);
        const float ms = fps > 0.1f ? (1000.0f / fps) : 0.0f;
        char res_buf[64]{};
        std::snprintf(res_buf, sizeof(res_buf), "%ux%u -> %ux%u", rw, rh, dw, dh);
        char drs_buf[96]{};
        if (g_drs_active.load(std::memory_order_relaxed)) {
            std::snprintf(drs_buf, sizeof(drs_buf), "%s (%u p, %u sh)",
                          g_drs_upscaled.load(std::memory_order_relaxed) ? "active" : "standby",
                          g_drs_passes.load(std::memory_order_relaxed),
                          g_drs_patched.load(std::memory_order_relaxed));
        } else {
            std::snprintf(drs_buf, sizeof(drs_buf), "inactive");
        }
        char badge_buf[128]{};
        if (fps > 0.1f) {
            std::snprintf(badge_buf, sizeof(badge_buf), "%s | %.1f FPS (%.1f ms)", UpscalerName(),
                          static_cast<double>(fps), static_cast<double>(ms));
        } else {
            std::snprintf(badge_buf, sizeof(badge_buf), "%s", UpscalerName());
        }
        NoteTelemetrySnapshot(UpscalerName(), res_buf, drs_buf,
                              PluginStatusName(g_plugin_status.load(std::memory_order_relaxed)),
                              badge_buf);
        BuildUi(Snapshot(), status_ptrs, status_count, width, height, &draw_list);
    }
    bool ui = menu_open && !draw_list.vertices.empty() && state->ui_ready &&
              slot->framebuffer != VK_NULL_HANDLE &&
              (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0;
    if (menu_open && !ui) {
        NoteStatus("menu unavailable: swapchain has no COLOR_ATTACHMENT or pipeline failed");
    }
    if (!sharp && !ui) {
        return false;
    }
    if (ui && !EnsureVertexBuffer(state, draw_list.vertices.size() * kUiVertexBytes)) {
        NoteStatus("menu unavailable: vertex buffer allocation failed");
        ui = false;
        if (!sharp) {
            return false;
        }
    }
    if (ui) {
        std::memcpy(state->vertex_mapped, draw_list.vertices.data(),
                    draw_list.vertices.size() * kUiVertexBytes);
    }

    if (state->api.reset_command_buffer(state->command_buffer, 0) != VK_SUCCESS) {
        return false;
    }
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (state->api.begin_command_buffer(state->command_buffer, &begin) != VK_SUCCESS) {
        return false;
    }
    const VkCommandBuffer command = state->command_buffer;
    const VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    if (sharp) {
        ImageBarrier(*state, command, image, aspect, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 0, VK_ACCESS_TRANSFER_READ_BIT,
                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy region{};
        region.imageSubresource = {aspect, 0, 0, 1};
        region.imageExtent = {width, height, 1};
        state->api.cmd_copy_image_to_buffer(command, image,
                                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                            state->sharp_source, 1, &region);
        BufferBarrier(*state, command, state->sharp_source, 0, state->sharp_bytes,
                      VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                      VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        BufferBarrier(*state, command, state->sharp_destination, 0, state->sharp_bytes, 0,
                      VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ImageBarrier(*state, command, image, aspect, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT,
                     VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT);
        state->api.cmd_bind_pipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                                     state->sharp_pipeline);
        state->api.cmd_bind_descriptor_sets(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            state->sharp_pipeline_layout, 0, 1,
                                            &state->sharp_set, 0, nullptr);
        struct {
            float amount;
            uint32_t width;
            uint32_t height;
        } push{sharpness, width, height};
        state->api.cmd_push_constants(command, state->sharp_pipeline_layout,
                                      VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        state->api.cmd_dispatch(command, (width + 7) / 8, (height + 7) / 8, 1);
        BufferBarrier(*state, command, state->sharp_destination, 0, state->sharp_bytes,
                      VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        state->api.cmd_copy_buffer_to_image(command, state->sharp_destination, image,
                                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        ImageBarrier(*state, command, image, aspect, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     ui ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                        : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                     VK_ACCESS_TRANSFER_WRITE_BIT,
                     ui ? VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT : 0,
                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                     ui ? VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
                        : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    } else if (ui) {
        ImageBarrier(*state, command, image, aspect, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0,
                     VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
    }
    if (ui) {
        VkRenderPassBeginInfo pass_begin{};
        pass_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        pass_begin.renderPass = slot->render_pass;
        pass_begin.framebuffer = slot->framebuffer;
        pass_begin.renderArea = {{0, 0}, {width, height}};
        state->api.cmd_begin_render_pass(command, &pass_begin, VK_SUBPASS_CONTENTS_INLINE);
        VkViewport viewport{0.0f, 0.0f, static_cast<float>(width),
                            static_cast<float>(height), 0.0f, 1.0f};
        VkRect2D scissor{{0, 0}, {width, height}};
        state->api.cmd_set_viewport(command, 0, 1, &viewport);
        state->api.cmd_set_scissor(command, 0, 1, &scissor);
        // EnsureSlot/EnsureFormat own the render pass; find its pipeline.
        VkPipeline pipeline = VK_NULL_HANDLE;
        for (const UiFormat& cached : state->formats) {
            if (cached.render_pass == slot->render_pass) {
                pipeline = cached.pipeline;
                break;
            }
        }
        if (pipeline != VK_NULL_HANDLE) {
            state->api.cmd_bind_pipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            state->api.cmd_bind_descriptor_sets(command, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                state->ui_pipeline_layout, 0, 1, &state->ui_set,
                                                0, nullptr);
            const VkDeviceSize offset = 0;
            state->api.cmd_bind_vertex_buffers(command, 0, 1, &state->vertex_buffer, &offset);
            const float viewport_push[2] = {static_cast<float>(width),
                                            static_cast<float>(height)};
            state->api.cmd_push_constants(command, state->ui_pipeline_layout,
                                          VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(viewport_push),
                                          viewport_push);
            state->api.cmd_draw(command,
                                static_cast<uint32_t>(draw_list.vertices.size()), 1, 0, 0);
        }
        state->api.cmd_end_render_pass(command);
    }
    if (state->api.end_command_buffer(command) != VK_SUCCESS) {
        return false;
    }
    std::vector<VkPipelineStageFlags> wait_stages(
        info != nullptr ? info->waitSemaphoreCount : 0, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.waitSemaphoreCount = info != nullptr ? info->waitSemaphoreCount : 0;
    submit.pWaitSemaphores = info != nullptr ? info->pWaitSemaphores : nullptr;
    submit.pWaitDstStageMask = wait_stages.empty() ? nullptr : wait_stages.data();
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &slot->semaphore;
    if (state->api.queue_submit(queue, 1, &submit, state->fence) != VK_SUCCESS) {
        return false;
    }
    state->fence_busy = true;
    *out_semaphore = slot->semaphore;
    return true;
}

} // namespace

void NoteQueue(VkQueue queue, VkDevice device, uint32_t queue_family) {
    if (queue == VK_NULL_HANDLE || device == VK_NULL_HANDLE) {
        return;
    }
    std::scoped_lock guard{g_mutex};
    g_queues[queue] = QueueRecord{device, queue_family};
}

void NoteSwapchain(VkDevice device, const VkSwapchainCreateInfoKHR* info,
                   VkSwapchainKHR swapchain) {
    if (device == VK_NULL_HANDLE || info == nullptr || swapchain == VK_NULL_HANDLE) {
        return;
    }
    std::scoped_lock guard{g_mutex};
    SwapchainRecord record;
    record.device = device;
    record.swapchain = swapchain;
    record.format = info->imageFormat;
    record.width = info->imageExtent.width;
    record.height = info->imageExtent.height;
    record.usage = info->imageUsage;
    g_swapchains[swapchain] = std::move(record);
    g_fast_swap_width.store(info->imageExtent.width, std::memory_order_relaxed);
    g_fast_swap_height.store(info->imageExtent.height, std::memory_order_relaxed);
    g_fast_swapchain_bits.store(SwapchainBits(swapchain), std::memory_order_release);
}

void NoteSwapchainImages(VkSwapchainKHR swapchain, uint32_t count, const VkImage* images) {
    if (swapchain == VK_NULL_HANDLE || images == nullptr || count == 0) {
        return;
    }
    std::scoped_lock guard{g_mutex};
    const auto it = g_swapchains.find(swapchain);
    if (it == g_swapchains.end()) {
        return;
    }
    it->second.images.assign(images, images + count);
}

void ForgetSwapchain(VkDevice device, VkSwapchainKHR swapchain) {
    if (swapchain == VK_NULL_HANDLE) {
        return;
    }
    std::scoped_lock guard{g_mutex};
    const auto record = g_swapchains.find(swapchain);
    if (record != g_swapchains.end()) {
        const auto state = g_devices.find(record->second.device);
        if (state != g_devices.end()) {
            WaitFence(&state->second);
        }
    }
    for (auto it = g_slots.begin(); it != g_slots.end();) {
        if (it->second.swapchain == swapchain &&
            (device == VK_NULL_HANDLE || it->second.device == device)) {
            const auto state = g_devices.find(it->second.device);
            if (state != g_devices.end()) {
                DestroySlot(&state->second, &it->second);
            }
            it = g_slots.erase(it);
        } else {
            ++it;
        }
    }
    g_swapchains.erase(swapchain);
    if (g_fast_swapchain_bits.load(std::memory_order_relaxed) == SwapchainBits(swapchain)) {
        if (!g_swapchains.empty()) {
            const auto& first = g_swapchains.begin()->second;
            g_fast_swap_width.store(first.width, std::memory_order_relaxed);
            g_fast_swap_height.store(first.height, std::memory_order_relaxed);
            g_fast_swapchain_bits.store(SwapchainBits(first.swapchain), std::memory_order_release);
        } else {
            g_fast_swapchain_bits.store(0, std::memory_order_release);
        }
    }
}

void ForgetDevice(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    bool no_devices = false;
    {
        std::scoped_lock guard{g_mutex};
        const auto it = g_devices.find(device);
        if (it != g_devices.end()) {
            DestroyDeviceState(&it->second);
            g_devices.erase(it);
        }
        for (auto queue = g_queues.begin(); queue != g_queues.end();) {
            queue = queue->second.device == device ? g_queues.erase(queue) : std::next(queue);
        }
        for (auto slot = g_slots.begin(); slot != g_slots.end();) {
            if (slot->second.device == device) {
                slot = g_slots.erase(slot);
            } else {
                ++slot;
            }
        }
        for (auto swapchain = g_swapchains.begin(); swapchain != g_swapchains.end();) {
            if (swapchain->second.device == device) {
                swapchain = g_swapchains.erase(swapchain);
            } else {
                ++swapchain;
            }
        }
        if (g_swapchains.empty()) {
            g_fast_swapchain_bits.store(0, std::memory_order_release);
        }
        no_devices = g_devices.empty();
    }
    if (no_devices) {
        ShutdownInput();
    }
}

VkResult Present(VkQueue queue, const VkPresentInfoKHR* info,
                 PFN_vkQueuePresentKHR next_present) {
    if (next_present == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (!Enabled() || info == nullptr || info->swapchainCount != 1 ||
        info->pSwapchains == nullptr || info->pImageIndices == nullptr) {
        return next_present(queue, info);
    }
    const uint64_t prs_t0 = CpuTelemetry::MonoNs();
    if (!g_status_writer_registered.load(std::memory_order_acquire)) {
        std::call_once(g_status_writer_once, [] {
            SetStatusWriter(&MaybeWriteStatusFromWorker);
            g_status_writer_registered.store(true, std::memory_order_release);
        });
    }
    // Lock-free steady-state fast path: when the menu is closed and sharpness is 0, avoid taking
    // g_mutex or looking up g_swapchains on every present.
    const uint64_t fast_sw = g_fast_swapchain_bits.load(std::memory_order_acquire);
    if (fast_sw != 0 && fast_sw == SwapchainBits(info->pSwapchains[0])) {
        PollInput();
        if (!IsOpen() && Sharpness() <= 0.0f) {
            NotePresentInternal();
            g_display_width.store(g_fast_swap_width.load(std::memory_order_relaxed),
                                  std::memory_order_relaxed);
            g_display_height.store(g_fast_swap_height.load(std::memory_order_relaxed),
                                   std::memory_order_relaxed);
            g_present_seen.store(true, std::memory_order_release);
            CpuTelemetry::AddPresentNs(CpuTelemetry::MonoNs() - prs_t0);
            return next_present(queue, info);
        }
    }
    VkImage image = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    VkImageUsageFlags usage = 0;
    const uint32_t index = info->pImageIndices[0];
    VkDevice device = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    bool need_images = false;
    {
        std::scoped_lock guard{g_mutex};
        const auto it = g_swapchains.find(info->pSwapchains[0]);
        if (it == g_swapchains.end() || it->second.device == VK_NULL_HANDLE) {
            return next_present(queue, info);
        }
        device = it->second.device;
        swapchain = it->second.swapchain;
        format = it->second.format;
        width = it->second.width;
        height = it->second.height;
        usage = it->second.usage;
        if (index < it->second.images.size()) {
            image = it->second.images[index];
        } else {
            need_images = true;
        }
    }
    if (need_images) {
        // The app called vkGetSwapchainImagesKHR before vkQueuePresentKHR; if not, resolve them
        // through the next layer exactly once and remember the result.
        DeviceData& device_data = Device(queue);
        if (device_data.get_swapchain_images == nullptr) {
            return next_present(queue, info);
        }
        uint32_t count = 0;
        if (device_data.get_swapchain_images(device, swapchain, &count, nullptr) != VK_SUCCESS ||
            count == 0) {
            return next_present(queue, info);
        }
        std::vector<VkImage> images(count);
        if (device_data.get_swapchain_images(device, swapchain, &count, images.data()) !=
            VK_SUCCESS) {
            return next_present(queue, info);
        }
        std::scoped_lock guard{g_mutex};
        const auto refreshed = g_swapchains.find(swapchain);
        if (refreshed == g_swapchains.end()) {
            return next_present(queue, info);
        }
        refreshed->second.images = std::move(images);
        if (index >= refreshed->second.images.size()) {
            return next_present(queue, info);
        }
        image = refreshed->second.images[index];
    }
    if (image == VK_NULL_HANDLE) {
        return next_present(queue, info);
    }
    return PresentImage(queue, info, image, format, width, height, usage, swapchain,
                        next_present);
}

VkResult PresentImage(VkQueue queue, const VkPresentInfoKHR* info, VkImage image,
                      VkFormat format, uint32_t width, uint32_t height,
                      VkImageUsageFlags usage, VkSwapchainKHR swapchain,
                      PFN_vkQueuePresentKHR next_present) {
    if (next_present == nullptr) {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (!Enabled() || info == nullptr) {
        return next_present(queue, info);
    }
    const uint64_t img_t0 = CpuTelemetry::MonoNs();
    if (!g_status_writer_registered.load(std::memory_order_acquire)) {
        std::call_once(g_status_writer_once, [] {
            SetStatusWriter(&MaybeWriteStatusFromWorker);
            g_status_writer_registered.store(true, std::memory_order_release);
        });
    }
    PollInput();
    NotePresentInternal();
    g_display_width.store(width, std::memory_order_relaxed);
    g_display_height.store(height, std::memory_order_relaxed);
    g_present_seen.store(true, std::memory_order_release);
    const bool menu_open = IsOpen();
    const float sharpness = Sharpness();
    if (!menu_open && sharpness <= 0.0f) {
        CpuTelemetry::AddPresentNs(CpuTelemetry::MonoNs() - img_t0);
        return next_present(queue, info);
    }
    if (image == VK_NULL_HANDLE || width == 0 || height == 0 ||
        (info != nullptr && info->swapchainCount != 1)) {
        return next_present(queue, info);
    }
    VkSemaphore semaphore = VK_NULL_HANDLE;
    {
        std::scoped_lock guard{g_mutex};
        DeviceData& data = Device(queue);
        if (data.device == VK_NULL_HANDLE || data.queue == VK_NULL_HANDLE) {
            return next_present(queue, info);
        }
        // The command pool, buffers and semaphore belong to data.queue_family (the graphics queue
        // picked at device creation). A present on another family would be an invalid submission.
        const auto queue_record = g_queues.find(queue);
        if (queue_record == g_queues.end() || queue_record->second.device != data.device) {
            NoteStatus("overlay: present queue family unknown; overlay skipped");
            return next_present(queue, info);
        }
        if (queue_record->second.family != data.queue_family) {
            NoteStatus("overlay: present queue family differs from the overlay's; skipped");
            return next_present(queue, info);
        }
        DeviceState* state = nullptr;
        if (!EnsureDevice(data, &state) || state == nullptr) {
            return next_present(queue, info);
        }
        ImageSlot* slot =
            EnsureSlot(state, image, format, width, height, usage, swapchain, menu_open);
        if (slot == nullptr) {
            NoteStatus("overlay: image view/semaphore creation failed");
            return next_present(queue, info);
        }
        VkSemaphore signal = VK_NULL_HANDLE;
        if (!SubmitOverlay(queue, info, state, slot, image, format, width, height, usage,
                           menu_open, &signal)) {
            return next_present(queue, info);
        }
        semaphore = signal;
    }
    VkPresentInfoKHR modified = *info;
    modified.waitSemaphoreCount = 1;
    modified.pWaitSemaphores = &semaphore;
    CpuTelemetry::AddPresentNs(CpuTelemetry::MonoNs() - img_t0);
    return next_present(queue, &modified);
}

void NotePluginStatus(int status) {
    g_plugin_status.store(status, std::memory_order_relaxed);
}

void NoteExtents(uint32_t render_width, uint32_t render_height, uint32_t display_width,
                 uint32_t display_height) {
    g_render_width.store(render_width, std::memory_order_relaxed);
    g_render_height.store(render_height, std::memory_order_relaxed);
    if (display_width != 0 && display_height != 0) {
        g_display_width.store(display_width, std::memory_order_relaxed);
        g_display_height.store(display_height, std::memory_order_relaxed);
    }
}

void NoteDrsStatus(bool active, bool vetoed, uint32_t veto_remaining, const char* veto_reason,
                   uint32_t drs_passes, uint32_t patched_shaders, bool upscaled) {
    g_drs_active.store(active, std::memory_order_relaxed);
    g_drs_vetoed.store(vetoed, std::memory_order_relaxed);
    g_drs_veto_remaining.store(veto_remaining, std::memory_order_relaxed);
    g_drs_passes.store(drs_passes, std::memory_order_relaxed);
    g_drs_patched.store(patched_shaders, std::memory_order_relaxed);
    g_drs_upscaled.store(upscaled, std::memory_order_relaxed);
    if (veto_reason != nullptr) {
        std::scoped_lock guard{g_drs_reason_mutex};
        std::snprintf(g_drs_reason, sizeof(g_drs_reason), "%s", veto_reason);
    }
}

} // namespace BineShaderMods::Overlay
