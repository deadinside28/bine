// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <bine/gpu_upscale_abi.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include "common/types.h"
#include "ffx_vk_portable.h"
#include "upscale/owned_vma.h"
#include "upscale/upscale_sync.h"
#include "upscale/vk_dlss.h"
#include "vulkan/instance.h"
#include "vulkan/vk_common.h"

namespace BineCore::Upscale {

class FgAmd;

class FrameGeneration {
public:
    static constexpr u32 MaxGenerated = BINE_UPSCALE_MAX_GENERATED_FRAMES;

    FrameGeneration(const Vulkan::Instance& instance, const SyncBridge& sync);
    ~FrameGeneration();

    void SyncSettings(int chosen_provider, int multiplier, BineFrameGenStatusOut* out_status);

    [[nodiscard]] bool Wanted() const noexcept;
    [[nodiscard]] int Provider() const noexcept;
    [[nodiscard]] u32 WantedCount() const noexcept;
    [[nodiscard]] bool Async() const noexcept {
        return async;
    }

    void CaptureScene(const BineFrameGenSceneDesc& scene_desc);
    void CaptureHudless(vk::Image color);
    void Interpolate(vk::Image color, u64 display_id, bool hudless_disabled_toggle);
    [[nodiscard]] u32 TakeOutputs(u64 display_id, BineFrameGenOutputDesc* out_frames,
                                  u32 max_frames);

    void NoteDisplayLut(vk::ImageView view, vk::Sampler sampler, vk::ImageLayout layout);
    void ApplyDisplayLut(const BineFrameGenOutputDesc& output);
    void RecordDisplayLut(vk::CommandBuffer cmdbuf, const BineFrameGenOutputDesc& output);
    void ReleaseOutput(u32 target, u64 frame, vk::Semaphore semaphore, u64 value);

private:
    bool EnsureLutPipeline();
    void RecordLut(vk::CommandBuffer cmdbuf, vk::Image image, vk::ImageView target, u32 w, u32 h,
                   vk::ImageView view, vk::Sampler sampler, vk::ImageLayout layout);

    bool EnsureContext(u32 render_width, u32 render_height, u32 width, u32 height,
                       vk::Format format);
    bool EnsureDlss(u32 render_width, u32 render_height, u32 width, u32 height, vk::Format format);
    bool EnsureAmd(u32 render_width, u32 render_height, u32 width, u32 height, vk::Format format);
    void Destroy();

    struct Target {
        OwnedVmaImage image;
        vk::UniqueImageView view;
        vk::Format format{};
        u32 width = 0, height = 0;
        u64 frame = 0;
        bool ready = false;
        u64 compute_value = 0;
        u64 handed = 0, released = 0;
        vk::Semaphore release_semaphore{};
        u64 release_value = 0;
    };
    Target& EnsureTarget(u32 index);
    vk::ImageView ColorView(vk::Image image, vk::Format format);
    void RecordFsr(vk::Image color, u64 id, bool reset, bool hudless_disabled, Target& target);
    void InterpolateAsync(vk::Image color, u64 id, bool reset, bool hudless_disabled);
    void WorkerLoop(std::stop_token stop);
    void WaitAsyncIdle();
    [[nodiscard]] vk::ImageCreateInfo Shared(vk::ImageCreateInfo info) const;
    void RecordDlss(vk::Image color, u64 id, bool reset, u32 count, bool hudless_disabled);
    void RecordAmd(vk::Image color, u64 id, bool reset, bool hudless_disabled, Target& target);
    void Fail(int provider, std::string reason);

    struct Job {
        FfxVkPortableFrameGenerationPrepareInfo prepare;
        FfxVkPortableImage source;
        FfxVkPortableFrameGenerationDispatchInfo dispatch;
        u64 graphics_tick;
        u64 value;
        u32 target;
        u64 wait_handed;
        vk::Image color, out;
        u32 width, height;
    };
    Job BuildFsr(vk::Image color, vk::Image motion, u64 id, bool reset, bool hudless_disabled,
                 Target& target);
    void RecordJob(vk::CommandBuffer cmdbuf, Job& job);

    const Vulkan::Instance& instance;
    SyncBridge sync;

    std::atomic<int> chosen_provider_{BINE_FRAME_GEN_OFF};
    std::atomic<int> multiplier_{2};
    bool supported = false;
    int dlss_max_count = 0;
    std::atomic<bool> fsr_failed{false};
    std::atomic<bool> dlss_failed{false};
    std::unique_ptr<FgAmd> amd;
    std::atomic<bool> amd_failed{false};
    mutable std::mutex problem_mutex;
    std::string fsr_problem_str;
    std::string dlss_problem_str;
    std::string amd_problem_str;
    int last_provider = BINE_FRAME_GEN_OFF;

    FfxVkPortableFrameGenerationContext* context = nullptr;
    u32 context_render_w = 0, context_render_h = 0, context_w = 0, context_h = 0;
    vk::Format context_format{};
    std::optional<Dlss::FrameGenDesc> dlss_desc;
    bool dlss_create_pending = false;

    BineFrameGenSceneDesc scene{};
    bool scene_captured = false;
    u64 frame_id = 0;
    bool reset_next = true;
    u64 scene_id = 0;
    bool scene_reset = true;

    struct Inputs {
        OwnedVmaImage depth_copy;
        vk::UniqueImageView depth_copy_view;
        OwnedVmaImage hudless;
        vk::UniqueImageView hudless_view;
        vk::Format depth_copy_format{};
        u32 depth_copy_w = 0, depth_copy_h = 0;
        OwnedVmaImage color_copy, motion_copy;
        u64 compute_value = 0;
    };
    std::array<Inputs, 2> inputs{};
    u32 in_slot = 0;
    Inputs& In() { return inputs[in_slot]; }
    bool hudless_ready = false;
    vk::Image color_viewed{};
    vk::Format color_view_format{};
    vk::UniqueImageView color_view;

    std::mutex targets_mutex;
    std::array<Target, MaxGenerated> targets{};

    std::mutex lut_mutex;
    vk::ImageView lut_view{};
    vk::Sampler lut_sampler{};
    vk::ImageLayout lut_layout = vk::ImageLayout::eShaderReadOnlyOptimal;
    bool lut_valid = false;
    vk::UniqueDescriptorSetLayout lut_desc_layout;
    vk::UniquePipelineLayout lut_pipeline_layout;
    vk::UniquePipeline lut_pipeline;

    bool async = false;
    std::array<u32, 2> families{};
    vk::UniqueSemaphore compute_semaphore;
    u64 compute_issued = 0;
    vk::UniqueCommandPool compute_pool;
    std::array<vk::CommandBuffer, 3> compute_cmdbufs{};
    u32 next_target = 0;
    std::mutex job_mutex;
    std::condition_variable_any job_cv;
    std::deque<Job> jobs;
    bool worker_busy = false;
    std::jthread worker;
};

} // namespace BineCore::Upscale
