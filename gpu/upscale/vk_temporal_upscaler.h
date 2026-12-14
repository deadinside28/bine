// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Platform-neutral temporal & spatial upscaler pass/resource engine (`BineCore::Upscale`).
#pragma once

#include <bine/gpu_upscale_abi.h>

#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/types.h"
#include "upscale/owned_vma.h"
#include "upscale/upscale_sync.h"
#include "upscale/vk_dlss.h"
#include "upscale/vk_fsr4.h"
#include "vulkan/instance.h"
#include "vulkan/vk_common.h"

struct FfxVkPortableUpscaleContext;

namespace BineCore::Upscale {

class CameraMotion;
class FrameGeneration;
class Smaa;

class TemporalUpscaler {
public:
    TemporalUpscaler(const Vulkan::Instance& instance, const SyncBridge& sync,
                     CameraMotion* camera_motion, FrameGeneration* frame_gen,
                     const BineUpscalerConfig& cfg);
    ~TemporalUpscaler();

    void SyncParams(const BineUpscalerRuntimeParams& params, bool reset_fsr4);
    void NoteReset(u32 why);

    [[nodiscard]] bool HasFailed() const noexcept {
        return failed;
    }
    [[nodiscard]] bool ConsumeDispatchFailed() noexcept {
        if (dispatch_failed.exchange(false, std::memory_order_relaxed)) {
            failed = true;
            return true;
        }
        return false;
    }
    [[nodiscard]] bool DepthBlitSupported() const noexcept {
        return depth_blit;
    }
    [[nodiscard]] bool IsAmdAvailable() const noexcept {
        return fsr4 && fsr4->AmdAvailable();
    }
    void GetStatus(BineUpscalerStatusOut& out) const noexcept;

    [[nodiscard]] vk::ImageView CachedView(vk::Image image, u64 uid, vk::Format format,
                                           vk::ImageAspectFlags aspect);

    [[nodiscard]] bool RecordOpaqueSnapshot(u32 render_w, u32 render_h, u32 out_w, u32 out_h,
                                            bool hdr, vk::Image source_image,
                                            vk::ImageLayout source_layout);
    [[nodiscard]] bool RecordSceneComposite(u32 render_w, u32 render_h, vk::Image color_image,
                                            vk::ImageView proxy_view);

    [[nodiscard]] bool RunHdr(const BineUpscalerHdrRunDesc& desc,
                              const BineCameraPoseDesc& cur_cam,
                              const BineCameraPoseDesc& prev_cam, const float jitter_in[2],
                              const float prev_jitter_in[2], bool camera_cut);

    [[nodiscard]] bool RunScaled(const BineUpscalerScaledRunDesc& desc,
                                 const BineCameraPoseDesc& cur_cam,
                                 const BineCameraPoseDesc& prev_cam, const float jitter_in[2],
                                 const float prev_jitter_in[2], bool camera_cut,
                                 vk::Image& out_ui_image);

    void RunUiOnly(const BineUpscalerUiOnlyDesc& desc);
    void PrepareUiDepth(u32 ui_w, u32 ui_h, vk::Format ui_color_fmt, vk::Format ui_depth_fmt,
                        const BineUpscaleImageDesc* depth_src);

    [[nodiscard]] vk::Image RunSmaa(vk::ImageView view, vk::ImageLayout layout, u32 w, u32 h);

    [[nodiscard]] vk::ImageView AcquireUiColorView(vk::Format view_format,
                                                   vk::ComponentMapping mapping, bool for_sampled,
                                                   vk::Image& out_ui_image);
    [[nodiscard]] vk::ImageView GetUiDepthView() const noexcept {
        return ui_depth_view ? *ui_depth_view : vk::ImageView{};
    }

    [[nodiscard]] vk::ImageView AcquireDisplayView(u64 display_addr, vk::Format image_format,
                                                   vk::Format view_format, u32 ui_w, u32 ui_h,
                                                   bool redirect_active);
    [[nodiscard]] bool GetDisplayOverride(u64 display_addr, vk::Image& out_image,
                                          vk::Format& out_format, u32& out_w, u32& out_h);

private:
    struct ViewEntry {
        vk::Image image{};
        u64 uid = 0;
        vk::Format format = vk::Format::eUndefined;
        vk::ImageAspectFlags aspect{};
        vk::ImageView view{};
        u64 last_use = 0;
    };

    struct MirrorView {
        vk::Format format = vk::Format::eUndefined;
        vk::ComponentMapping mapping{};
        vk::UniqueImageView view;
    };

    struct DisplayImage {
        OwnedVmaImage image;
        std::vector<MirrorView> views;
        vk::Format format = vk::Format::eUndefined;
        u32 width = 0, height = 0;
        bool valid = false;
    };

    [[nodiscard]] bool ReactiveOn() const noexcept;
    [[nodiscard]] bool UseFsr4() const noexcept;
    [[nodiscard]] bool UseDlss() const noexcept;
    [[nodiscard]] bool IsFsr4Kind(int kind) const noexcept {
        return kind == BINE_UPSCALER_KIND_FSR4 || kind == BINE_UPSCALER_KIND_FSR411 ||
               kind == BINE_UPSCALER_KIND_FSR_AMD;
    }
    [[nodiscard]] bool IsSpatialKind(int kind) const noexcept {
        return kind == BINE_UPSCALER_KIND_FSR1;
    }

    bool EnsureResources(u32 w, u32 h, u32 ow, u32 oh, bool hdr);
    void MarkEnsureResourcesFailed();
    void CreatePipelines();
    void EnsureUiResources(u32 w, u32 h, vk::Format color, vk::Format depth);
    void PrepareUiDepthInternal(const BineUpscaleImageDesc* depth_src);
    [[nodiscard]] vk::ImageView Mirror(vk::Image image, std::vector<MirrorView>& views,
                                       vk::Format format, vk::ComponentMapping mapping);

    bool RecordReactive(vk::ImageView color_view);
    void RecordFsr4Reactive(vk::CommandBuffer cmdbuf, vk::ImageView color, u32 w, u32 h, u32 ow,
                            u32 oh, const std::array<float, 2>& cur_jitter);
    bool RecordFsr4(vk::CommandBuffer cmdbuf, Fsr4Upscaler::Image color, Fsr4Upscaler::Image depth,
                    u32 w, u32 h, u32 ow, u32 oh, float frame_ms, float near_plane,
                    float vertical_fov, const std::array<float, 2>& cur_jitter, bool skip_rcas,
                    bool lean);
    bool RecordDlss(vk::CommandBuffer cmdbuf, const Dlss::Resource& color,
                    const Dlss::Resource& depth, u32 w, u32 h, u32 ow, u32 oh, float frame_ms,
                    const std::array<float, 2>& cur_jitter, bool hdr);
    void RecordTaa(vk::CommandBuffer cmdbuf, vk::ImageView color, vk::ImageView depth,
                   const BineCameraPoseDesc& cur_cam, const BineCameraPoseDesc& prev_cam,
                   const std::array<float, 2>& cur_jitter);
    void RecordEasu(vk::CommandBuffer cmdbuf, vk::ImageView color, u32 w, u32 h, u32 iw, u32 ih,
                    u32 ow, u32 oh);
    void ExtraSharpen(vk::Image target, bool ldr, u32 w, u32 h);
    void CaptureFrameGenScene(vk::Image depth_image, vk::Format depth_format, u32 w, u32 h, u32 ow,
                              u32 oh, float frame_ms, bool frame_reset,
                              const BineCameraPoseDesc& cur_cam,
                              const BineCameraPoseDesc& prev_cam,
                              const std::array<float, 2>& cur_jitter);

    const Vulkan::Instance& instance;
    SyncBridge sync;
    CameraMotion* camera_motion = nullptr;
    FrameGeneration* frame_generation = nullptr;
    std::string fsr411_assets_dir_;

    BineUpscalerRuntimeParams params_{};
    int effective_upscaler_ = BINE_UPSCALER_KIND_OFF;
    int applied_preset = -1;
    int applied_upscaler = -1;

    bool supported_storage_without_format = true;
    bool depth_blit = false;
    bool failed = false;
    std::atomic<bool> dispatch_failed{false};
    bool fsr4_failed = false;
    bool fsr4_waiting = false;
    bool dlss_failed = false;

    bool snapshot_taken = false;
    bool opaque_valid = false;
    bool mask_ready = false;
    bool reset = true;
    u64 frame_id = 0;
    std::chrono::steady_clock::time_point last_frame{};

    u32 width = 0, height = 0;
    u32 out_width = 0, out_height = 0;
    bool context_hdr = true;
    u32 target_width = 1920, target_height = 1080;
    u32 render_width = 1920, render_height = 1080;

    u32 ui_width = 0, ui_height = 0;
    vk::Format ui_format = vk::Format::eUndefined;
    vk::Format ui_depth_format = vk::Format::eUndefined;
    bool ui_read_barrier = false;
    OwnedVmaImage ui_image;
    OwnedVmaImage ui_depth_image;
    vk::UniqueImageView ui_view;
    vk::UniqueImageView ui_depth_view;
    vk::UniqueImageView ui_encode_view;
    vk::UniqueImageView ui_storage_view;
    std::vector<MirrorView> ui_views;

    std::array<ViewEntry, 6> view_cache{};
    u64 view_uses = 0;

    std::mutex display_mutex;
    std::unordered_map<u64, DisplayImage> displays;

    FfxVkPortableUpscaleContext* context = nullptr;
    bool resources_ready = false;
    bool resources_fsr4 = false;
    bool resources_taa = false;
    bool resources_spatial = false;

    std::unique_ptr<Fsr4Upscaler> fsr4;
    std::unique_ptr<Smaa> smaa;

    OwnedVmaImage motion_image;
    OwnedVmaImage output_image;
    vk::UniqueImageView motion_view;
    vk::UniqueImageView output_view;
    OwnedVmaImage opaque_image;
    OwnedVmaImage reactive_image;
    vk::UniqueImageView opaque_view;
    vk::UniqueImageView reactive_view;

    vk::UniqueDescriptorSetLayout reactive_desc_layout;
    vk::UniquePipelineLayout reactive_pipeline_layout;
    vk::UniquePipeline reactive_pipeline;
    vk::UniqueDescriptorSetLayout merge_desc_layout;
    vk::UniquePipelineLayout merge_pipeline_layout;
    vk::UniquePipeline merge_pipeline;

    std::array<OwnedVmaImage, 2> taa_history;
    std::array<vk::UniqueImageView, 2> taa_history_views;
    u32 taa_next = 0;
    vk::UniqueSampler taa_sampler;
    vk::UniqueDescriptorSetLayout taa_desc_layout;
    vk::UniquePipelineLayout taa_pipeline_layout;
    vk::UniquePipeline taa_pipeline;
    vk::UniqueDescriptorSetLayout taa_sharpen_desc_layout;
    vk::UniquePipelineLayout taa_sharpen_pipeline_layout;
    vk::UniquePipeline taa_sharpen_pipeline;
    vk::UniquePipeline taa_sharpen_ldr_pipeline;

    vk::UniqueSampler easu_sampler;
    vk::UniqueDescriptorSetLayout easu_desc_layout;
    vk::UniquePipelineLayout easu_pipeline_layout;
    vk::UniquePipeline easu_pipeline;

    OwnedVmaImage fsr4_linear_image;
    bool fsr4_linear_frame = false;
    vk::UniqueImageView fsr4_linear_view;
    vk::UniqueDescriptorSetLayout fsr4_decode_desc_layout;
    vk::UniquePipelineLayout fsr4_decode_pipeline_layout;
    vk::UniquePipeline fsr4_decode_pipeline;
    vk::UniqueDescriptorSetLayout fsr4_encode_desc_layout;
    vk::UniquePipelineLayout fsr4_encode_pipeline_layout;
    vk::UniquePipeline fsr4_encode_pipeline;
    vk::UniquePipeline fsr4_encode_to_ui_pipeline;
    vk::UniqueSampler fsr4_linear_sampler;
    vk::UniqueDescriptorSetLayout fsr4_reactive_desc_layout;
    vk::UniquePipelineLayout fsr4_reactive_pipeline_layout;
    vk::UniquePipeline fsr4_reactive_pipeline;

    OwnedVmaImage extra_sharpen_image;
    vk::UniqueImageView extra_sharpen_view;
    u32 extra_sharpen_width = 0, extra_sharpen_height = 0;
    bool hdr_ran_for_ui_copy = false;
};

} // namespace BineCore::Upscale
