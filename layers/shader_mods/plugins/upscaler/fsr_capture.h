// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: MIT
//
// One-shot diagnostic capture of FSR upscaler inputs + output to ~/.cache/bine/captures/fsr_<frame>/.
// Triggered by $XDG_RUNTIME_DIR/bine/fsr_capture containing N (default 48).

#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

#define BINE_FRAME_PLUGIN_INCLUDE_VULKAN
#include "bine/frame_plugin.h"
#include "bine/upscaler_backend_abi.h"

namespace BineUpscalerCapture {

struct VulkanFns {
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props = nullptr;
    PFN_vkCreateBuffer create_buffer = nullptr;
    PFN_vkDestroyBuffer destroy_buffer = nullptr;
    PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements = nullptr;
    PFN_vkAllocateMemory allocate_memory = nullptr;
    PFN_vkFreeMemory free_memory = nullptr;
    PFN_vkBindBufferMemory bind_buffer_memory = nullptr;
    PFN_vkMapMemory map_memory = nullptr;
    PFN_vkUnmapMemory unmap_memory = nullptr;
    PFN_vkCmdPipelineBarrier cmd_pipeline_barrier = nullptr;
    PFN_vkCmdCopyImageToBuffer cmd_copy_image_to_buffer = nullptr;
    PFN_vkCmdUpdateBuffer cmd_update_buffer = nullptr;
    PFN_vkQueueWaitIdle queue_wait_idle = nullptr;
    PFN_vkDeviceWaitIdle device_wait_idle = nullptr;
    void (*log_fn)(void*, int, const char*) = nullptr;
    void* log_user_data = nullptr;
};

struct Meta {
    float vs_jitter_ndc[2] = {0.0f, 0.0f};
    float vs_jitter_px[2] = {0.0f, 0.0f};
    bool y_flipped = false;
    std::string jitter_mode = "off";
    std::string camera_source = "missing";
};

struct PlaneSpec {
    VkImage image = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    bool is_depth = false;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    uint32_t bpp = 0;
};

struct PendingFrame {
    bool active = false;
    uint64_t frame_index = 0;
    uint64_t dispatch_frame_index = 0;
    uint32_t render_width = 0;
    uint32_t render_height = 0;
    uint32_t display_width = 0;
    uint32_t display_height = 0;
    uint32_t output_x = 0;
    uint32_t output_y = 0;
    uint32_t output_width = 0;
    uint32_t output_height = 0;
    PlaneSpec color;
    PlaneSpec depth;
    PlaneSpec motion;
    PlaneSpec reactive;
    PlaneSpec transparency;
    PlaneSpec output;
    float vs_jitter_ndc[2] = {0.0f, 0.0f};
    float vs_jitter_px[2] = {0.0f, 0.0f};
    bool y_flipped = false;
    std::string jitter_mode;
    float contract_jitter_px[2] = {0.0f, 0.0f};
    float contract_prev_jitter_px[2] = {0.0f, 0.0f};
    bool jitter_in_ndc = false;
    float fsr_jitter_offset[2] = {0.0f, 0.0f};
    float mv_scale[2] = {1.0f, 1.0f};
    bool mv_is_pixel_space = true;
    bool use_game_motion = false;
    float fsr_mv_sign = -1.0f;
    bool reversed_z = false;
    bool depth_infinite = false;
    bool hdr = false;
    bool duplicate = false;
    bool reset = false;
    float camera_near = 0.1f;
    float camera_far = 1000.0f;
    float camera_fov_v_rad = 1.0f;
    float frame_time_ms = 16.6667f;
    float pre_exposure = 1.0f;
    float sharpness = 0.0f;
    std::string camera_source;
    uint32_t camera_quality = 0;
    float camera_view[16]{};
    float camera_proj[16]{};
    float inv_view_proj[16]{};
    float prev_view_proj[16]{};
};

class CaptureState {
  public:
    void SetMeta(float vs_ndc_x, float vs_ndc_y, float vs_px_x, float vs_px_y,
                 const char* jitter_mode, const char* camera_source, uint32_t y_flipped);

    // Checks $XDG_RUNTIME_DIR/bine/fsr_capture (one-shot). If armed, records vkCmdCopyImageToBuffer
    // for all inputs + output (expects all images to be in VK_IMAGE_LAYOUT_GENERAL and restores
    // them back to VK_IMAGE_LAYOUT_GENERAL).
    void RecordIfArmed(const VulkanFns& fns, VkCommandBuffer cmd, uint64_t frame_index,
                       const BineUpscalerInputs& inputs, const bine_upscaler_dispatch_t& dispatch,
                       bool use_game_motion, bool has_transparency);

    // Waits for GPU work and writes any pending captured frame to ~/.cache/bine/captures/fsr_<frame>/.
    void FlushPending(const VulkanFns& fns);

    void Destroy(const VulkanFns& fns);

  private:
    static constexpr size_t kRingSlots = 8;

    enum class SlotState {
        kFree,
        kRecording,
        kRecorded,
        kWriting,
    };

    struct CaptureSlot {
        SlotState state = SlotState::kFree;
        VkBuffer staging_buf = VK_NULL_HANDLE;
        VkDeviceMemory staging_mem = VK_NULL_HANDLE;
        void* staging_mapped = nullptr;
        VkDeviceSize staging_size = 0;
        VkDeviceSize marker_offset = 0;
        PendingFrame pending{};
    };

    bool EnsureSlotStaging(const VulkanFns& fns, CaptureSlot& slot, VkDeviceSize needed);
    void DestroySlot(const VulkanFns& fns, CaptureSlot& slot);
    void PollTrigger(const VulkanFns& fns);
    bool IsSlotGpuDoneLocked(const CaptureSlot& slot) const;
    void EnqueueCompletedLocked(size_t slot_idx);
    void WriterLoop();
    void WriteSlotToDisk(CaptureSlot& slot);

    std::mutex mutex_;
    std::condition_variable cv_;
    std::thread writer_thread_;
    std::deque<size_t> write_queue_;
    bool stop_writer_ = false;
    bool writer_started_ = false;
    size_t next_slot_ = 0;
    CaptureSlot slots_[kRingSlots]{};

    Meta meta_{};
    uint32_t remaining_ = 0;
    bool env_checked_ = false;
    std::string out_root_;
};

} // namespace BineUpscalerCapture
