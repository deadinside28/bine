// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "upscale/vk_temporal_upscaler.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <utility>

#include "bbgpu/shaders/fsr1_easu_comp.h"
#include "bbgpu/shaders/fsr4_decode_comp.h"
#include "bbgpu/shaders/fsr4_encode_comp.h"
#include "bbgpu/shaders/fsr4_encode_to_ui_comp.h"
#include "bbgpu/shaders/fsr4_reactive_comp.h"
#include "bbgpu/shaders/taa_comp.h"
#include "bbgpu/shaders/taa_sharpen_comp.h"
#include "bbgpu/shaders/taa_sharpen_ldr_comp.h"
#include "bbgpu/shaders/upscale_merge_comp.h"
#include "bbgpu/shaders/upscale_reactive_comp.h"
#include "capture/frame_dumper.h"
#include "ffx_vk_portable.h"
#include "shim/bb_env.h"
#include "upscale/camera_matrices.h"
#include "upscale/ui_composition.h"
#include "upscale/upscale_vk_helpers.h"
#include "upscale/vk_camera_motion.h"
#include "upscale/vk_frame_generation.h"
#include "upscale/vk_smaa.h"

namespace BineCore::Upscale {

namespace {

constexpr int kDebugReactive = 1;
constexpr int kDebugMotion = 2;

FfxVkPortableImage DescribePortableImage(vk::Image image, vk::Format format, u32 width, u32 height,
                                         vk::ImageUsageFlags usage, vk::ImageAspectFlags aspect,
                                         FfxVkPortableResourceState state) noexcept {
    FfxVkPortableImage out{};
    out.structSize = sizeof(out);
    out.image = static_cast<VkImage>(image);
    out.format = static_cast<VkFormat>(format);
    out.extent = {width, height};
    out.mipCount = 1;
    out.arrayLayers = 1;
    out.usage = static_cast<VkImageUsageFlags>(usage);
    out.aspect = static_cast<VkImageAspectFlags>(aspect);
    out.state = state;
    return out;
}

void PrintPortableIssues(const char* what, u64 issues) {
    std::printf("Upscaler: %s invalid:", what);
    for (u32 bit = 0; bit < 64; ++bit) {
        if (issues & (1ull << bit)) {
            std::printf(" %s", ffxVkPortableValidationIssueName(1ull << bit));
        }
    }
    std::printf("\n");
}

CameraMatrices::Affine ToAffine(const float src[12]) noexcept {
    CameraMatrices::Affine out{};
    std::memcpy(out.data(), src, sizeof(out));
    return out;
}

CameraMatrices::Projection ToProj(const float src[4]) noexcept {
    CameraMatrices::Projection out{};
    std::memcpy(out.data(), src, sizeof(out));
    return out;
}

float NearFromPose(const BineCameraPoseDesc& cam) noexcept {
    if (!cam.valid) {
        return 0.1f;
    }
    const float zs = cam.proj[2];
    const float zo = cam.proj[3];
    const float n = std::abs(zs) > 1e-5f ? std::abs(zo / zs) : std::abs(zo);
    return (std::isfinite(n) && n > 1e-4f && n < 100.0f) ? n : 0.1f;
}

float VerticalFovFromPose(const BineCameraPoseDesc& cam) noexcept {
    if (!cam.valid || !std::isfinite(cam.proj[1]) || std::abs(cam.proj[1]) < 1e-4f) {
        return 1.0f;
    }
    return 2.0f * std::atan(1.0f / std::abs(cam.proj[1]));
}

std::array<std::array<float, 4>, 3> TaaDepthParamsFromPoses(
    const BineCameraPoseDesc& cur, const BineCameraPoseDesc& prev) noexcept {
    const auto reproj =
        CameraMatrices::MultiplyAffine(ToAffine(prev.view), ToAffine(cur.inv_view));
    return {{
        {cur.proj[0], cur.proj[1], cur.proj[2], cur.proj[3]},
        {prev.proj[0], prev.proj[1], prev.proj[2], prev.proj[3]},
        {reproj[8], reproj[9], reproj[10], reproj[11]},
    }};
}

void CameraVectorsFromPose(const BineCameraPoseDesc& cur, float pos[3], float up[3],
                           float right[3], float fwd[3]) noexcept {
    if (!cur.valid) {
        std::memset(pos, 0, 3 * sizeof(float));
        up[0] = 0.0f;
        up[1] = 1.0f;
        up[2] = 0.0f;
        right[0] = 1.0f;
        right[1] = 0.0f;
        right[2] = 0.0f;
        fwd[0] = 0.0f;
        fwd[1] = 0.0f;
        fwd[2] = 1.0f;
        return;
    }
    pos[0] = cur.inv_view[3];
    pos[1] = cur.inv_view[7];
    pos[2] = cur.inv_view[11];
    right[0] = cur.inv_view[0];
    right[1] = cur.inv_view[4];
    right[2] = cur.inv_view[8];
    up[0] = cur.inv_view[1];
    up[1] = cur.inv_view[5];
    up[2] = cur.inv_view[9];
    fwd[0] = cur.inv_view[2];
    fwd[1] = cur.inv_view[6];
    fwd[2] = cur.inv_view[10];
}

bool IsSrgbVkFormat(vk::Format fmt) noexcept {
    switch (fmt) {
    case vk::Format::eR8Srgb:
    case vk::Format::eR8G8Srgb:
    case vk::Format::eR8G8B8Srgb:
    case vk::Format::eB8G8R8Srgb:
    case vk::Format::eR8G8B8A8Srgb:
    case vk::Format::eB8G8R8A8Srgb:
    case vk::Format::eA8B8G8R8SrgbPack32:
        return true;
    default:
        return false;
    }
}

} // namespace

TemporalUpscaler::TemporalUpscaler(const Vulkan::Instance& instance_, const SyncBridge& sync_,
                                   CameraMotion* camera_motion_, FrameGeneration* frame_gen_,
                                   const BineUpscalerConfig& cfg)
    : instance{instance_},
      sync{sync_},
      camera_motion{camera_motion_},
      frame_generation{frame_gen_},
      fsr411_assets_dir_{cfg.fsr411_assets_dir ? cfg.fsr411_assets_dir : ""},
      target_width{cfg.target_width ? cfg.target_width : 1920u},
      target_height{cfg.target_height ? cfg.target_height : 1080u},
      render_width{cfg.render_width ? cfg.render_width : 1920u},
      render_height{cfg.render_height ? cfg.render_height : 1080u} {
    fsr4 = std::make_unique<Fsr4Upscaler>(
        instance, sync, fsr411_assets_dir_.empty() ? nullptr : fsr411_assets_dir_.c_str());
    const auto features = instance.GetPhysicalDevice()
                              .getFormatProperties(vk::Format::eD32SfloatS8Uint)
                              .optimalTilingFeatures;
    depth_blit = static_cast<bool>(features & vk::FormatFeatureFlagBits::eBlitSrc) &&
                 static_cast<bool>(features & vk::FormatFeatureFlagBits::eBlitDst);
    supported_storage_without_format = instance.IsStorageImageWriteWithoutFormatEnabled();
    if (!supported_storage_without_format) {
        failed = true;
    }
    params_.struct_size = static_cast<u32>(sizeof(params_));
    params_.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    params_.reactive_scale = 1.0f;
    params_.reactive_max = 0.9f;
    params_.reactive_threshold = 0.2f;
    params_.mip_bias_offset = -1.0f;
}

TemporalUpscaler::~TemporalUpscaler() {
    if (resources_ready || context || ui_image || extra_sharpen_image || !displays.empty()) {
        sync.Finish();
    }
    if (context) {
        ffxVkPortableUpscaleContextDestroy(context);
        context = nullptr;
    }
    const auto device = instance.GetDevice();
    for (auto& entry : view_cache) {
        if (entry.view) {
            sync.ReleaseExternalView(entry.view);
            device.destroyImageView(entry.view);
            entry.view = vk::ImageView{};
        }
    }
    for (const auto& mv : ui_views) {
        if (mv.view) {
            sync.ReleaseExternalView(*mv.view);
        }
    }
}

void TemporalUpscaler::SyncParams(const BineUpscalerRuntimeParams& params, bool reset_fsr4) {
    if (dispatch_failed.exchange(false, std::memory_order_relaxed)) {
        failed = true;
    }
    if (applied_preset != params.preset || params.upscaler == BINE_UPSCALER_KIND_OFF) {
        if (supported_storage_without_format) {
            failed = false;
        }
    }
    if (applied_upscaler != params.upscaler) {
        fsr4_failed = false;
        dlss_failed = false;
    }
    if (reset_fsr4 && fsr4) {
        sync.Finish();
        fsr4->Reset();
        fsr4_failed = false;
    }
    params_ = params;
    effective_upscaler_ = params.upscaler;
    if (params.output_width != 0 && params.output_height != 0) {
        target_width = params.output_width;
        target_height = params.output_height;
    }
    applied_preset = params.preset;
    applied_upscaler = params.upscaler;
    ui_read_barrier = false;
    snapshot_taken = false;
    opaque_valid = false;
    mask_ready = false;
}

void TemporalUpscaler::NoteReset(u32 why) {
    reset = true;
    hdr_ran_for_ui_copy = false;
    if (why >= 7u) {
        return;
    }
    static std::array<std::atomic<u32>, 7> counts{};
    static auto last = std::chrono::steady_clock::now();
    ++counts[why];
    const auto now = std::chrono::steady_clock::now();
    if (now - last > std::chrono::seconds(5)) {
        last = now;
        std::printf("Upscaler: history resets in 5 s: settings %u, frame without upscaler %u, no "
                    "scene color %u, camera not ready %u, inactive %u, resources %u, UI-only frame "
                    "%u\n",
                    counts[0].exchange(0), counts[1].exchange(0), counts[2].exchange(0),
                    counts[3].exchange(0), counts[4].exchange(0), counts[5].exchange(0),
                    counts[6].exchange(0));
    }
}

void TemporalUpscaler::GetStatus(BineUpscalerStatusOut& out) const noexcept {
    out.active_upscaler = effective_upscaler_;
    out.has_failed = failed ? 1 : 0;
    out.fsr4_waiting = fsr4_waiting ? 1 : 0;
    out.fsr4_failed = fsr4_failed ? 1 : 0;
    out.dlss_failed = dlss_failed ? 1 : 0;
    if (fsr4) {
        BineFsr4StatusOut fsr4_st{};
        fsr4_st.struct_size = static_cast<u32>(sizeof(fsr4_st));
        fsr4_st.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
        fsr4->GetStatus(fsr4_st);
        out.is_amd_available = fsr4_st.is_amd_available;
        out.fsr4_models_available = fsr4_st.fsr4_models_available;
        out.fsr_amd_models = fsr4_st.fsr_amd_models;
        out.fsr4_problem = fsr4_st.problem;
        out.fsr4_model_active = fsr4_st.fsr4_model_active;
        out.fsr_amd_provider = fsr4_st.fsr_amd_provider;
    }
}

vk::ImageView TemporalUpscaler::CachedView(vk::Image handle, u64 uid, vk::Format format,
                                           vk::ImageAspectFlags aspect) {
    if (!handle) {
        return vk::ImageView{};
    }
    ViewEntry* oldest = &view_cache[0];
    for (auto& entry : view_cache) {
        if (entry.view && entry.image == handle && entry.uid == uid && entry.format == format &&
            entry.aspect == aspect) {
            entry.last_use = ++view_uses;
            return entry.view;
        }
        if (entry.last_use < oldest->last_use) {
            oldest = &entry;
        }
    }
    const auto device = instance.GetDevice();
    if (oldest->view) {
        sync.ReleaseExternalView(oldest->view);
        const vk::ImageView old_view = oldest->view;
        sync.DeferOperation([device, old_view] { device.destroyImageView(old_view); });
    }
    *oldest = ViewEntry{
        .image = handle,
        .uid = uid,
        .format = format,
        .aspect = aspect,
        .view = UpscaleVk::CreateRawView2D(device, handle, format, aspect),
        .last_use = ++view_uses,
    };
    return oldest->view;
}

bool TemporalUpscaler::ReactiveOn() const noexcept {
    const bool enabled_flag = (params_.flags & BINE_UPSCALER_PARAM_REACTIVE_ON) != 0;
    return enabled_flag && !UseDlss() && effective_upscaler_ != BINE_UPSCALER_KIND_TAA &&
           !IsSpatialKind(effective_upscaler_);
}

bool TemporalUpscaler::UseFsr4() const noexcept {
    if (!fsr4 || !IsFsr4Kind(effective_upscaler_) || fsr4_failed || fsr4_waiting) {
        return false;
    }
    const bool supported = effective_upscaler_ == BINE_UPSCALER_KIND_FSR411
                               ? instance.IsFsr411Supported()
                           : effective_upscaler_ == BINE_UPSCALER_KIND_FSR_AMD
                               ? fsr4->AmdAvailable()
                               : instance.IsFsr4Int8Supported();
    return supported;
}

bool TemporalUpscaler::UseDlss() const noexcept {
    const Dlss* dlss = Dlss::Get();
    return effective_upscaler_ == BINE_UPSCALER_KIND_DLSS && dlss && dlss->Available() &&
           !dlss_failed;
}

void TemporalUpscaler::MarkEnsureResourcesFailed() {
    static const bool taa_resize_fix = !bb_env_off("BB_TAA_RESIZE_FIX");
    if (!taa_resize_fix || applied_upscaler == effective_upscaler_) {
        failed = true;
    }
}

bool TemporalUpscaler::EnsureResources(u32 w, u32 h, u32 ow, u32 oh, bool hdr) {
    const bool auto_exp = (params_.flags & BINE_UPSCALER_PARAM_FSR4_AUTO_EXPOSURE) != 0;
    fsr4_waiting = IsFsr4Kind(effective_upscaler_) && !fsr4_failed && fsr4 &&
                   !fsr4->Prepare(effective_upscaler_, params_.fsr4_model, auto_exp, applied_preset,
                                  ow, oh);
    const bool use_fsr4 = UseFsr4() || UseDlss();
    const bool use_taa = effective_upscaler_ == BINE_UPSCALER_KIND_TAA;
    const bool use_spatial = IsSpatialKind(effective_upscaler_);
    static const bool taa_resize_fix = !bb_env_off("BB_TAA_RESIZE_FIX");
    if (use_taa && (w != ow || h != oh)) {
        if (!taa_resize_fix || applied_upscaler == effective_upscaler_) {
            std::printf("TAA: remove BB_RENDER_RES to use native-resolution TAA\n");
        }
        return false;
    }
    if (resources_ready && w == width && h == height && ow == out_width && oh == out_height &&
        hdr == context_hdr && use_fsr4 == resources_fsr4 && use_taa == resources_taa &&
        use_spatial == resources_spatial) {
        return true;
    }
    const auto device = instance.GetDevice();
    sync.Finish();
    resources_ready = false;
    if (context) {
        ffxVkPortableUpscaleContextDestroy(context);
        context = nullptr;
    }
    width = w;
    height = h;
    out_width = ow;
    out_height = oh;
    context_hdr = hdr;

    FfxVkPortableDeviceInfo device_info{};
    device_info.structSize = sizeof(device_info);
    device_info.instance = static_cast<VkInstance>(instance.GetInstance());
    device_info.physicalDevice = static_cast<VkPhysicalDevice>(instance.GetPhysicalDevice());
    device_info.device = static_cast<VkDevice>(device);
    device_info.getDeviceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
    device_info.queue = static_cast<VkQueue>(instance.GetGraphicsQueue());
    device_info.queueFamilyIndex = instance.GetGraphicsQueueFamilyIndex();
    device_info.shaderFloat16Enabled =
        instance.IsShaderFloat16Enabled() && !bb_env_on("BB_FSR3_FP32");
    device_info.subgroupSizeControlEnabled =
        instance.IsSubgroupSizeControlEnabled() && !bb_env_on("BB_FSR3_WAVE32");
    device_info.synchronization2Enabled = VK_TRUE;
    device_info.shaderStorageImageWriteWithoutFormatEnabled = VK_TRUE;

    FfxVkPortableUpscaleCreateInfo create_info{};
    create_info.structSize = sizeof(create_info);
    create_info.flags = hdr ? (FFX_VK_PORTABLE_CONTEXT_HDR_COLOR_INPUT |
                               FFX_VK_PORTABLE_CONTEXT_AUTO_EXPOSURE)
                            : 0;
    create_info.maxRenderSize = {w, h};
    create_info.maxOutputSize = {ow, oh};
    if (!use_fsr4 && !use_taa && !use_spatial) {
        if (const u64 issues = ffxVkPortableValidateUpscaleCreateInfo(&create_info)) {
            PrintPortableIssues("create info", issues);
            return false;
        }
        if (ffxVkPortableUpscaleContextCreate(&device_info, &create_info, &context) !=
            FFX_VK_PORTABLE_OK) {
            std::printf("Upscaler: FSR 3 context creation failed\n");
            context = nullptr;
            return false;
        }
    }

    const auto allocator = instance.GetAllocator();
    const auto make_image = [&](OwnedVmaImage& image, vk::UniqueImageView& view, vk::Format format,
                                vk::ImageUsageFlags usage, u32 iw = 0, u32 ih = 0,
                                vk::ImageAspectFlags aspect = vk::ImageAspectFlagBits::eColor,
                                vk::ImageCreateFlags flags = {}) {
        view.reset();
        image = UpscaleVk::MakeOwnedImage2D(device, allocator, format, iw ? iw : w, ih ? ih : h,
                                            usage, flags);
        view = UpscaleVk::CreateUniqueView2D(device, vk::Image(image), format, aspect);
    };
    make_image(motion_image, motion_view, vk::Format::eR16G16Sfloat,
               vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled);
    make_image(output_image, output_view, vk::Format::eR16G16B16A16Sfloat,
               vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled |
                   vk::ImageUsageFlagBits::eTransferSrc,
               ow, oh);
    make_image(opaque_image, opaque_view, vk::Format::eR16G16B16A16Sfloat,
               vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferDst |
                   vk::ImageUsageFlagBits::eTransferSrc);
    make_image(reactive_image, reactive_view, vk::Format::eR8Unorm,
               vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled);
    fsr4_linear_view.reset();
    fsr4_linear_image.Destroy();
    if (use_fsr4) {
        make_image(fsr4_linear_image, fsr4_linear_view, vk::Format::eR16G16B16A16Sfloat,
                   vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled);
    }
    for (u32 i = 0; i < taa_history.size(); ++i) {
        taa_history_views[i].reset();
        taa_history[i].Destroy();
        if (use_taa) {
            make_image(taa_history[i], taa_history_views[i], vk::Format::eR32G32B32A32Sfloat,
                       vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled |
                           vk::ImageUsageFlagBits::eTransferSrc,
                       ow, oh);
        }
    }
    taa_next = 0;
    CreatePipelines();
    opaque_valid = false;
    NoteReset(5);
    resources_ready = true;
    resources_fsr4 = use_fsr4;
    resources_spatial = use_spatial;
    resources_taa = use_taa;
    return true;
}

void TemporalUpscaler::CreatePipelines() {
    if (merge_pipeline) {
        return;
    }
    const auto device = instance.GetDevice();
    const auto init_stage = [&](std::span<const vk::DescriptorSetLayoutBinding> bindings,
                                u32 push_size, vk::UniqueDescriptorSetLayout& desc,
                                vk::UniquePipelineLayout& pipe_layout) {
        desc = UpscaleVk::CreatePushComputeSetLayout(device, bindings);
        pipe_layout = UpscaleVk::CreateComputePushLayout(device, *desc, push_size);
    };
    const auto storage_layout = [&](u32 count, vk::UniqueDescriptorSetLayout& layout,
                                    vk::UniquePipelineLayout& pipeline_layout, u32 push_size) {
        std::array<vk::DescriptorSetLayoutBinding, 3> bindings{};
        for (u32 i = 0; i < count; ++i) {
            bindings[i] = UpscaleVk::ComputeBinding(i, vk::DescriptorType::eStorageImage);
        }
        init_stage(std::span(bindings.data(), count), push_size, layout, pipeline_layout);
    };
    const auto compute = [&](std::span<const u32> code, vk::PipelineLayout layout) {
        return UpscaleVk::CreateComputePipelineFromWords(device, layout, code);
    };
    {
        std::array<vk::DescriptorSetLayoutBinding, 5> bindings{};
        for (u32 i = 0; i < bindings.size(); ++i) {
            const auto kind =
                i < 3 ? vk::DescriptorType::eStorageImage : vk::DescriptorType::eSampledImage;
            bindings[i] = UpscaleVk::ComputeBinding(i, kind);
        }
        init_stage(bindings, sizeof(u32), merge_desc_layout, merge_pipeline_layout);
    }
    merge_pipeline = compute(UPSCALE_MERGE_COMP, *merge_pipeline_layout);
    storage_layout(3, reactive_desc_layout, reactive_pipeline_layout, 3 * sizeof(float));
    reactive_pipeline = compute(UPSCALE_REACTIVE_COMP, *reactive_pipeline_layout);
    storage_layout(2, taa_sharpen_desc_layout, taa_sharpen_pipeline_layout, sizeof(float));
    taa_sharpen_pipeline = compute(TAA_SHARPEN_COMP, *taa_sharpen_pipeline_layout);
    taa_sharpen_ldr_pipeline = compute(TAA_SHARPEN_LDR_COMP, *taa_sharpen_pipeline_layout);
    fsr4_encode_to_ui_pipeline = compute(FSR4_ENCODE_TO_UI_COMP, *taa_sharpen_pipeline_layout);
    storage_layout(1, fsr4_encode_desc_layout, fsr4_encode_pipeline_layout, sizeof(u32));
    fsr4_encode_pipeline = compute(FSR4_ENCODE_COMP, *fsr4_encode_pipeline_layout);
    {
        const std::array<vk::DescriptorSetLayoutBinding, 2> bindings = {
            UpscaleVk::ComputeBinding(0, vk::DescriptorType::eSampledImage),
            UpscaleVk::ComputeBinding(1, vk::DescriptorType::eStorageImage),
        };
        init_stage(bindings, sizeof(u32), fsr4_decode_desc_layout, fsr4_decode_pipeline_layout);
        fsr4_decode_pipeline = compute(FSR4_DECODE_COMP, *fsr4_decode_pipeline_layout);
    }
    {
        const std::array<vk::DescriptorSetLayoutBinding, 3> bindings = {
            UpscaleVk::ComputeBinding(0, vk::DescriptorType::eCombinedImageSampler),
            UpscaleVk::ComputeBinding(1, vk::DescriptorType::eCombinedImageSampler),
            UpscaleVk::ComputeBinding(2, vk::DescriptorType::eStorageImage),
        };
        init_stage(bindings, 5 * sizeof(float), fsr4_reactive_desc_layout,
                   fsr4_reactive_pipeline_layout);
        fsr4_linear_sampler = UpscaleVk::CreateClampSampler(
            device, vk::Filter::eLinear, vk::SamplerAddressMode::eClampToEdge, 0.0f);
        fsr4_reactive_pipeline = compute(FSR4_REACTIVE_COMP, *fsr4_reactive_pipeline_layout);
    }
    {
        std::array<vk::DescriptorSetLayoutBinding, 7> bindings{};
        for (u32 i = 0; i < bindings.size(); ++i) {
            const auto kind = i < 4 ? vk::DescriptorType::eCombinedImageSampler
                                    : vk::DescriptorType::eStorageImage;
            bindings[i] = UpscaleVk::ComputeBinding(i, kind);
        }
        init_stage(bindings, 64, taa_desc_layout, taa_pipeline_layout);
        taa_sampler = UpscaleVk::CreateClampSampler(
            device, vk::Filter::eNearest, vk::SamplerAddressMode::eClampToEdge, 0.0f);
        taa_pipeline = compute(TAA_COMP, *taa_pipeline_layout);
    }
    if (!easu_pipeline) {
        const std::array<vk::DescriptorSetLayoutBinding, 2> bindings = {
            UpscaleVk::ComputeBinding(0, vk::DescriptorType::eCombinedImageSampler),
            UpscaleVk::ComputeBinding(1, vk::DescriptorType::eStorageImage),
        };
        init_stage(bindings, 6 * sizeof(u32), easu_desc_layout, easu_pipeline_layout);
        easu_sampler = UpscaleVk::CreateClampSampler(
            device, vk::Filter::eLinear, vk::SamplerAddressMode::eClampToEdge, 0.0f);
        easu_pipeline = compute(FSR1_EASU_COMP, *easu_pipeline_layout);
    }
}

void TemporalUpscaler::EnsureUiResources(u32 w, u32 h, vk::Format color, vk::Format depth) {
    const bool resized = w != ui_width || h != ui_height;
    const bool new_color = !ui_image || resized || color != ui_format;
    const bool new_depth = !ui_depth_image || resized || depth != ui_depth_format;
    if (!new_color && !new_depth) {
        return;
    }
    struct Old {
        std::vector<MirrorView> views;
        vk::UniqueImageView view, storage_view, encode_view, depth_view;
        OwnedVmaImage image, depth_image;
    };
    auto old = std::make_shared<Old>();
    if (new_color) {
        old->views = std::move(ui_views);
        old->view = std::move(ui_view);
        old->storage_view = std::move(ui_storage_view);
        old->encode_view = std::move(ui_encode_view);
        old->image = std::move(ui_image);
    }
    if (new_depth) {
        old->depth_view = std::move(ui_depth_view);
        old->depth_image = std::move(ui_depth_image);
    }
    const SyncBridge sync_copy = sync;
    sync.DeferOperation([old = std::move(old), sync_copy] {
        for (const auto& entry : old->views) {
            if (entry.view) {
                sync_copy.ReleaseExternalView(*entry.view);
            }
        }
    });
    const auto device = instance.GetDevice();
    const auto allocator = instance.GetAllocator();
    ui_width = w;
    ui_height = h;
    if (new_color) {
        ui_views.clear();
        ui_image = UpscaleVk::MakeOwnedImage2D(
            device, allocator, color, w, h,
            vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled |
                vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eTransferDst |
                vk::ImageUsageFlagBits::eTransferSrc,
            vk::ImageCreateFlagBits::eMutableFormat | vk::ImageCreateFlagBits::eExtendedUsage);
        ui_format = color;
        const auto props = instance.GetPhysicalDevice().getFormatProperties(color);
        if (props.optimalTilingFeatures & vk::FormatFeatureFlagBits::eStorageImage) {
            ui_encode_view = UpscaleVk::CreateUniqueView2D(device, vk::Image(ui_image), color);
        }
    }
    if (new_depth) {
        ui_depth_image = UpscaleVk::MakeOwnedImage2D(
            device, allocator, depth, w, h,
            vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eTransferDst);
        const auto aspect = vk::ImageAspectFlagBits::eDepth |
                            (depth == vk::Format::eD32SfloatS8Uint ? vk::ImageAspectFlagBits::eStencil
                                                                   : vk::ImageAspectFlags{});
        ui_depth_view =
            UpscaleVk::CreateUniqueView2D(device, vk::Image(ui_depth_image), depth, aspect);
        ui_depth_format = depth;
    }
}

void TemporalUpscaler::PrepareUiDepthInternal(const BineUpscaleImageDesc* depth_src) {
    sync.EndRendering();
    const auto aspect = vk::ImageAspectFlagBits::eDepth |
                        (ui_depth_format == vk::Format::eD32SfloatS8Uint
                             ? vk::ImageAspectFlagBits::eStencil
                             : vk::ImageAspectFlags{});
    const auto range = UpscaleVk::Subresource2D(aspect);
    vk::Image source{};
    vk::ImageBlit region{};
    if (depth_src && depth_src->image && depth_blit &&
        static_cast<vk::Format>(depth_src->format) == ui_depth_format && depth_src->width > 0 &&
        depth_src->height > 0) {
        source = vk::Image{static_cast<VkImage>(depth_src->image)};
        region = UpscaleVk::MakeBlit2D(vk::ImageAspectFlagBits::eDepth, 0, 0,
                                       static_cast<s32>(depth_src->width),
                                       static_cast<s32>(depth_src->height), 0, 0,
                                       static_cast<s32>(ui_width), static_cast<s32>(ui_height));
    }
    const bool lean = (params_.flags & BINE_UPSCALER_PARAM_FSR4_LEAN) != 0;
    const bool skip_clear = lean && source && ui_depth_format == vk::Format::eD32Sfloat;
    sync.Record([depth = vk::Image(ui_depth_image), aspect, range, source, region,
                 skip_clear](vk::CommandBuffer cmd) {
        UpscaleVk::BarrierImage2(
            cmd, depth, aspect, vk::ImageLayout::eUndefined,
            vk::PipelineStageFlagBits2::eAllCommands,
            vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
            vk::ImageLayout::eTransferDstOptimal, vk::PipelineStageFlagBits2::eTransfer,
            vk::AccessFlagBits2::eTransferWrite);
        if (!skip_clear) {
            cmd.clearDepthStencilImage(depth, vk::ImageLayout::eTransferDstOptimal,
                                       {.depth = 1.0f, .stencil = 0}, range);
        }
        if (source) {
            if (!skip_clear) {
                UpscaleVk::BarrierImage2(cmd, depth, aspect, vk::ImageLayout::eTransferDstOptimal,
                                         vk::PipelineStageFlagBits2::eTransfer,
                                         vk::AccessFlagBits2::eTransferWrite,
                                         vk::ImageLayout::eTransferDstOptimal,
                                         vk::PipelineStageFlagBits2::eTransfer,
                                         vk::AccessFlagBits2::eTransferWrite);
            }
            cmd.blitImage(source, vk::ImageLayout::eTransferSrcOptimal, depth,
                          vk::ImageLayout::eTransferDstOptimal, region, vk::Filter::eNearest);
        }
        UpscaleVk::BarrierImage2(
            cmd, depth, aspect, vk::ImageLayout::eTransferDstOptimal,
            vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
            vk::ImageLayout::eGeneral,
            vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                vk::PipelineStageFlagBits2::eLateFragmentTests,
            vk::AccessFlagBits2::eDepthStencilAttachmentRead |
                vk::AccessFlagBits2::eDepthStencilAttachmentWrite);
    });
}

void TemporalUpscaler::PrepareUiDepth(u32 ui_w, u32 ui_h, vk::Format ui_color_fmt,
                                      vk::Format ui_depth_fmt,
                                      const BineUpscaleImageDesc* depth_src) {
    EnsureUiResources(ui_w, ui_h, ui_color_fmt, ui_depth_fmt);
    PrepareUiDepthInternal(depth_src);
}

vk::ImageView TemporalUpscaler::Mirror(vk::Image image, std::vector<MirrorView>& views,
                                       vk::Format format, vk::ComponentMapping mapping) {
    for (const auto& entry : views) {
        if (entry.format == format && entry.mapping == mapping) {
            return *entry.view;
        }
    }
    const vk::ImageViewUsageCreateInfo usage{
        .usage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eColorAttachment,
    };
    auto view = UpscaleVk::CreateUniqueView2D(instance.GetDevice(), image, format,
                                              vk::ImageAspectFlagBits::eColor, &usage, mapping);
    const vk::ImageView handle = *view;
    views.push_back(MirrorView{format, mapping, std::move(view)});
    return handle;
}

bool TemporalUpscaler::RecordOpaqueSnapshot(u32 render_w, u32 render_h, u32 out_w, u32 out_h,
                                            bool hdr, vk::Image source_image,
                                            vk::ImageLayout source_layout) {
    if (snapshot_taken || !source_image || !ReactiveOn()) {
        return false;
    }
    if (!EnsureResources(render_w, render_h, out_w, out_h, hdr)) {
        MarkEnsureResourcesFailed();
        return false;
    }
    // A live preset change can reach the opaque pass before the first upscaler dispatch at
    // the new size. Allocate here so that dispatch has a snapshot from this very frame.
    snapshot_taken = true;
    sync.EndRendering();
    const vk::Image opaque = vk::Image(opaque_image);
    const auto region = UpscaleVk::MakeCopy2D(render_w, render_h);
    sync.Record([opaque, source_image, source_layout, region](vk::CommandBuffer cmdbuf) {
        UpscaleVk::BarrierImage2(cmdbuf, opaque, vk::ImageAspectFlagBits::eColor,
                                 vk::ImageLayout::eUndefined,
                                 vk::PipelineStageFlagBits2::eComputeShader,
                                 vk::AccessFlagBits2::eNone, vk::ImageLayout::eGeneral,
                                 vk::PipelineStageFlagBits2::eTransfer,
                                 vk::AccessFlagBits2::eTransferWrite);
        cmdbuf.copyImage(source_image, source_layout, opaque, vk::ImageLayout::eGeneral, region);
        UpscaleVk::BarrierImage2(cmdbuf, opaque, vk::ImageAspectFlagBits::eColor,
                                 vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eTransfer,
                                 vk::AccessFlagBits2::eTransferWrite, vk::ImageLayout::eGeneral,
                                 vk::PipelineStageFlagBits2::eComputeShader,
                                 vk::AccessFlagBits2::eShaderRead);
    });
    opaque_valid = true;
    return true;
}

bool TemporalUpscaler::RecordSceneComposite(u32 render_w, u32 render_h, vk::Image color_image,
                                            vk::ImageView proxy_view) {
    if (!opaque_valid || mask_ready || failed || !ReactiveOn()) {
        return false;
    }
    if (render_w != width || render_h != height) {
        return false;
    }
    sync.EndRendering();
    if (proxy_view) {
        mask_ready = RecordReactive(proxy_view);
        return mask_ready;
    }
    if (!color_image) {
        return false;
    }
    const auto device = instance.GetDevice();
    const auto color_view =
        UpscaleVk::CreateRawView2D(device, color_image, vk::Format::eR16G16B16A16Sfloat);
    mask_ready = RecordReactive(color_view);
    sync.DeferOperation([device, color_view] { device.destroyImageView(color_view); });
    return mask_ready;
}

bool TemporalUpscaler::RecordReactive(vk::ImageView color_view) {
    if (!opaque_valid || !ReactiveOn() || !color_view) {
        return false;
    }
    const vk::Image reactive = vk::Image(reactive_image);
    const vk::ImageView opaque = *opaque_view;
    const vk::ImageView mask = *reactive_view;
    const vk::Pipeline pipeline = *reactive_pipeline;
    const vk::PipelineLayout layout = *reactive_pipeline_layout;
    const u32 w = width, h = height;
    const std::array<float, 3> params{params_.reactive_scale, params_.reactive_max,
                                      params_.reactive_threshold};
    sync.RecordCrumb("TAA reactive mask", [=](vk::CommandBuffer cmdbuf) {
        UpscaleVk::BarrierImage2(cmdbuf, reactive, vk::ImageAspectFlagBits::eColor,
                                 vk::ImageLayout::eUndefined,
                                 vk::PipelineStageFlagBits2::eAllCommands,
                                 vk::AccessFlagBits2::eNone, vk::ImageLayout::eGeneral,
                                 vk::PipelineStageFlagBits2::eComputeShader,
                                 vk::AccessFlagBits2::eShaderWrite);
        const std::array<vk::DescriptorImageInfo, 3> infos{
            UpscaleVk::DescriptorView(opaque, vk::ImageLayout::eGeneral),
            UpscaleVk::DescriptorView(color_view, vk::ImageLayout::eGeneral),
            UpscaleVk::DescriptorView(mask, vk::ImageLayout::eGeneral),
        };
        const std::array<vk::WriteDescriptorSet, 3> writes{
            UpscaleVk::ImageWrite(0, vk::DescriptorType::eStorageImage, &infos[0]),
            UpscaleVk::ImageWrite(1, vk::DescriptorType::eStorageImage, &infos[1]),
            UpscaleVk::ImageWrite(2, vk::DescriptorType::eStorageImage, &infos[2]),
        };
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, layout, 0, writes);
        cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(params),
                             params.data());
        cmdbuf.dispatch((w + 7) / 8, (h + 7) / 8, 1);
        UpscaleVk::BarrierImage2(cmdbuf, reactive, vk::ImageAspectFlagBits::eColor,
                                 vk::ImageLayout::eGeneral,
                                 vk::PipelineStageFlagBits2::eComputeShader,
                                 vk::AccessFlagBits2::eShaderWrite, vk::ImageLayout::eGeneral,
                                 vk::PipelineStageFlagBits2::eAllCommands,
                                 vk::AccessFlagBits2::eShaderRead);
    });
    return true;
}

void TemporalUpscaler::RecordFsr4Reactive(vk::CommandBuffer cmdbuf, vk::ImageView color, u32 w,
                                          u32 h, u32 ow, u32 oh,
                                          const std::array<float, 2>& cur_jitter) {
    const auto all = vk::PipelineStageFlagBits2::eAllCommands;
    UpscaleVk::BarrierMemory2(cmdbuf, all, vk::AccessFlagBits2::eMemoryWrite,
                              vk::PipelineStageFlagBits2::eComputeShader,
                              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
    const vk::DescriptorImageInfo current{
        .sampler = *fsr4_linear_sampler, .imageView = color, .imageLayout = vk::ImageLayout::eGeneral};
    const vk::DescriptorImageInfo mask{.sampler = *fsr4_linear_sampler,
                                       .imageView = *reactive_view,
                                       .imageLayout = vk::ImageLayout::eGeneral};
    const vk::DescriptorImageInfo out{.imageView = *output_view,
                                      .imageLayout = vk::ImageLayout::eGeneral};
    const std::array<vk::WriteDescriptorSet, 3> writes{{
        UpscaleVk::ImageWrite(0, vk::DescriptorType::eCombinedImageSampler, &current),
        UpscaleVk::ImageWrite(1, vk::DescriptorType::eCombinedImageSampler, &mask),
        UpscaleVk::ImageWrite(2, vk::DescriptorType::eStorageImage, &out),
    }};
    const std::array<float, 5> push{static_cast<float>(w), static_cast<float>(h), cur_jitter[0],
                                    cur_jitter[1], 1.0f};
    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *fsr4_reactive_pipeline);
    cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *fsr4_reactive_pipeline_layout, 0,
                                writes);
    cmdbuf.pushConstants(*fsr4_reactive_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
                         sizeof(push), push.data());
    cmdbuf.dispatch((ow + 7) / 8, (oh + 7) / 8, 1);
    UpscaleVk::BarrierMemory2(
        cmdbuf, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite, all,
        vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite);
}

bool TemporalUpscaler::RecordFsr4(vk::CommandBuffer cmdbuf, Fsr4Upscaler::Image color,
                                  Fsr4Upscaler::Image depth, u32 w, u32 h, u32 ow, u32 oh,
                                  float frame_ms, float near_plane, float vertical_fov,
                                  const std::array<float, 2>& cur_jitter, bool skip_rcas,
                                  bool lean) {
    const bool inv_fsr = (params_.flags & BINE_UPSCALER_PARAM_INVERT_FSR_JITTER) != 0;
    const bool inv_fsr4 = (params_.flags & BINE_UPSCALER_PARAM_FSR4_INVERT_JITTER) != 0;
    const float sign = (inv_fsr != inv_fsr4) ? -1.0f : 1.0f;
    const bool ok = fsr4->Record(Fsr4Upscaler::Frame{
        .cmdbuf = cmdbuf,
        .color = color,
        .depth = depth,
        .motion = {vk::Image(motion_image), *motion_view, w, h, vk::Format::eR16G16Sfloat},
        .output = {vk::Image(output_image), *output_view, ow, oh, vk::Format::eR16G16B16A16Sfloat},
        .render_width = w,
        .render_height = h,
        .preset = applied_preset,
        .provider_kind = effective_upscaler_,
        .fsr4_model = params_.fsr4_model,
        .jitter = {sign * cur_jitter[0], sign * cur_jitter[1]},
        .frame_ms = frame_ms,
        .near_plane = near_plane,
        .far_plane = 3000.0f,
        .vertical_fov = vertical_fov,
        .sharpness = std::min(params_.sharpness, 1.0f),
        .sharpen = (params_.flags & BINE_UPSCALER_PARAM_SHARPEN_ON) != 0,
        .reset = reset,
        .auto_exposure = (params_.flags & BINE_UPSCALER_PARAM_FSR4_AUTO_EXPOSURE) != 0,
        .skip_rcas = skip_rcas,
        .lean = lean,
        .motion_y_flip = (params_.flags & BINE_UPSCALER_PARAM_FSR4_MOTION_Y_FLIP) != 0,
    });
    if (!ok && fsr4->Fatal()) {
        std::printf("Upscaler: falling back to FSR 3.1\n");
        effective_upscaler_ = BINE_UPSCALER_KIND_FSR3;
        fsr4_failed = true;
        reset = true;
    }
    return ok;
}

bool TemporalUpscaler::RecordDlss(vk::CommandBuffer cmdbuf, const Dlss::Resource& color,
                                  const Dlss::Resource& depth, u32 w, u32 h, u32 ow, u32 oh,
                                  float frame_ms, const std::array<float, 2>& cur_jitter,
                                  bool hdr) {
    Dlss* dlss = Dlss::Get();
    if (!dlss) {
        return false;
    }
    const Dlss::FeatureDesc desc{w, h, ow, oh, Dlss::QualityForScale(float(ow) / float(w)), hdr};
    bool ok = true;
    if (!dlss->HasFeature(desc)) {
        sync.WaitSubmittedWork();
        dlss->ReleaseFeature();
        ok = dlss->CreateFeature(cmdbuf, desc);
        reset = true;
    }
    if (ok) {
        const float sign =
            (params_.flags & BINE_UPSCALER_PARAM_INVERT_FSR_JITTER) != 0 ? -1.0f : 1.0f;
        const bool sharpen_on = (params_.flags & BINE_UPSCALER_PARAM_SHARPEN_ON) != 0;
        ok = dlss->Evaluate(
            cmdbuf,
            Dlss::Frame{
                .color = color,
                .depth = depth,
                .motion = {vk::Image(motion_image), *motion_view, vk::Format::eR16G16Sfloat,
                           vk::ImageAspectFlagBits::eColor, w, h},
                .output = {vk::Image(output_image), *output_view, vk::Format::eR16G16B16A16Sfloat,
                           vk::ImageAspectFlagBits::eColor, ow, oh},
                .jitter_x = sign * cur_jitter[0],
                .jitter_y = sign * cur_jitter[1],
                .reset = reset,
                .frame_ms = frame_ms,
                .sharpness = sharpen_on ? std::min(params_.sharpness, 1.0f) : 0.0f,
            });
    }
    if (!ok) {
        std::printf("Upscaler: DLSS failed; falling back to FSR 3.1\n");
        effective_upscaler_ = BINE_UPSCALER_KIND_FSR3;
        dlss_failed = true;
        reset = true;
    }
    return ok;
}

void TemporalUpscaler::RecordTaa(vk::CommandBuffer cmdbuf, vk::ImageView color, vk::ImageView depth,
                                 const BineCameraPoseDesc& cur_cam,
                                 const BineCameraPoseDesc& prev_cam,
                                 const std::array<float, 2>& cur_jitter) {
    UpscaleVk::BarrierMemory2(
        cmdbuf, vk::PipelineStageFlagBits2::eAllCommands,
        vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eShaderStorageWrite,
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderSampledRead | vk::AccessFlagBits2::eShaderStorageWrite);
    const auto old_layout = reset ? vk::ImageLayout::eUndefined : vk::ImageLayout::eGeneral;
    const auto hist_src_access = vk::AccessFlagBits2::eMemoryRead |
                                 vk::AccessFlagBits2::eMemoryWrite |
                                 vk::AccessFlagBits2::eShaderStorageWrite;
    const auto hist_dst_access =
        vk::AccessFlagBits2::eShaderSampledRead | vk::AccessFlagBits2::eShaderStorageWrite;
    const std::array<vk::ImageMemoryBarrier2, 3> barriers{
        UpscaleVk::MakeImageBarrier2(vk::Image(taa_history[0]), vk::ImageAspectFlagBits::eColor,
                                     old_layout, vk::PipelineStageFlagBits2::eAllCommands,
                                     hist_src_access, vk::ImageLayout::eGeneral,
                                     vk::PipelineStageFlagBits2::eComputeShader, hist_dst_access),
        UpscaleVk::MakeImageBarrier2(vk::Image(taa_history[1]), vk::ImageAspectFlagBits::eColor,
                                     old_layout, vk::PipelineStageFlagBits2::eAllCommands,
                                     hist_src_access, vk::ImageLayout::eGeneral,
                                     vk::PipelineStageFlagBits2::eComputeShader, hist_dst_access),
        UpscaleVk::MakeImageBarrier2(vk::Image(opaque_image), vk::ImageAspectFlagBits::eColor,
                                     old_layout, vk::PipelineStageFlagBits2::eAllCommands,
                                     hist_src_access, vk::ImageLayout::eGeneral,
                                     vk::PipelineStageFlagBits2::eComputeShader, hist_dst_access),
    };
    cmdbuf.pipelineBarrier2(vk::DependencyInfo{
        .imageMemoryBarrierCount = static_cast<u32>(barriers.size()),
        .pImageMemoryBarriers = barriers.data(),
    });
    const std::array<vk::ImageView, 7> views{
        color,        depth,                      *motion_view, *taa_history_views[1 - taa_next],
        *output_view, *taa_history_views[taa_next], *opaque_view};
    std::array<vk::DescriptorImageInfo, 7> infos{};
    std::array<vk::WriteDescriptorSet, 7> writes{};
    for (u32 i = 0; i < infos.size(); ++i) {
        infos[i] = UpscaleVk::DescriptorView(views[i], vk::ImageLayout::eGeneral,
                                             i < 4 ? *taa_sampler : vk::Sampler{});
        writes[i] = UpscaleVk::ImageWrite(i,
                                          i < 4 ? vk::DescriptorType::eCombinedImageSampler
                                                : vk::DescriptorType::eStorageImage,
                                          &infos[i]);
    }
    struct Params {
        std::array<float, 2> jitter;
        u32 reset, pad;
        std::array<std::array<float, 4>, 3> depth;
    } push_params{cur_jitter, reset ? 1u : 0u, params_.taa_flags,
                  TaaDepthParamsFromPoses(cur_cam, prev_cam)};
    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *taa_pipeline);
    cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *taa_pipeline_layout, 0, writes);
    cmdbuf.pushConstants(*taa_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
                         sizeof(push_params), &push_params);
    cmdbuf.dispatch((out_width + 7) / 8, (out_height + 7) / 8, 1);
    const float strength = std::clamp(params_.sharpness, 0.0f, 2.0f);
    const bool sharpen_on = (params_.flags & BINE_UPSCALER_PARAM_SHARPEN_ON) != 0;
    if (sharpen_on && strength > 0.0f && !(push_params.pad & 0xffu)) {
        UpscaleVk::BarrierMemory2(
            cmdbuf, vk::PipelineStageFlagBits2::eComputeShader,
            vk::AccessFlagBits2::eShaderStorageWrite, vk::PipelineStageFlagBits2::eComputeShader,
            vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite);
        const std::array<vk::DescriptorImageInfo, 2> sharpen_infos{
            UpscaleVk::DescriptorView(*taa_history_views[taa_next], vk::ImageLayout::eGeneral),
            UpscaleVk::DescriptorView(*output_view, vk::ImageLayout::eGeneral),
        };
        const std::array<vk::WriteDescriptorSet, 2> sharpen_writes{
            UpscaleVk::ImageWrite(0, vk::DescriptorType::eStorageImage, &sharpen_infos[0]),
            UpscaleVk::ImageWrite(1, vk::DescriptorType::eStorageImage, &sharpen_infos[1]),
        };
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *taa_sharpen_pipeline);
        cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *taa_sharpen_pipeline_layout,
                                    0, sharpen_writes);
        cmdbuf.pushConstants(*taa_sharpen_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
                             sizeof(strength), &strength);
        cmdbuf.dispatch((out_width + 7) / 8, (out_height + 7) / 8, 1);
    }
    taa_next = 1 - taa_next;
}

void TemporalUpscaler::RecordEasu(vk::CommandBuffer cmdbuf, vk::ImageView color, u32 w, u32 h,
                                  u32 iw, u32 ih, u32 ow, u32 oh) {
    UpscaleVk::BarrierMemory2(
        cmdbuf, vk::PipelineStageFlagBits2::eAllCommands, vk::AccessFlagBits2::eMemoryWrite,
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderSampledRead | vk::AccessFlagBits2::eShaderStorageWrite);
    const auto src = UpscaleVk::DescriptorView(color, vk::ImageLayout::eGeneral, *easu_sampler);
    const auto dst = UpscaleVk::DescriptorView(*output_view, vk::ImageLayout::eGeneral);
    const std::array<vk::WriteDescriptorSet, 2> writes{
        UpscaleVk::ImageWrite(0, vk::DescriptorType::eCombinedImageSampler, &src),
        UpscaleVk::ImageWrite(1, vk::DescriptorType::eStorageImage, &dst),
    };
    const std::array<u32, 6> easu_params{w, h, iw, ih, ow, oh};
    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *easu_pipeline);
    cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *easu_pipeline_layout, 0, writes);
    cmdbuf.pushConstants(*easu_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
                         sizeof(easu_params), easu_params.data());
    cmdbuf.dispatch((ow + 7) / 8, (oh + 7) / 8, 1);
    UpscaleVk::BarrierMemory2(cmdbuf, vk::PipelineStageFlagBits2::eComputeShader,
                              vk::AccessFlagBits2::eShaderStorageWrite,
                              vk::PipelineStageFlagBits2::eAllCommands,
                              vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite);
}

void TemporalUpscaler::ExtraSharpen(vk::Image target, bool ldr, u32 w, u32 h) {
    const float extra = std::clamp(params_.sharpness, 0.0f, 2.0f) - 1.0f;
    const bool sharpen_on = (params_.flags & BINE_UPSCALER_PARAM_SHARPEN_ON) != 0;
    if (!sharpen_on || extra <= 0.0f) {
        return;
    }
    const auto device = instance.GetDevice();
    if (extra_sharpen_width != w || extra_sharpen_height != h) {
        auto old_img = std::make_shared<OwnedVmaImage>(std::move(extra_sharpen_image));
        auto old_view = std::make_shared<vk::UniqueImageView>(std::move(extra_sharpen_view));
        sync.DeferOperation([old_img, old_view]() mutable {
            old_view->reset();
            old_img->Destroy();
        });
        extra_sharpen_image = UpscaleVk::MakeOwnedImage2D(
            device, instance.GetAllocator(), vk::Format::eR32G32B32A32Sfloat, w, h,
            vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferDst);
        extra_sharpen_view = UpscaleVk::CreateUniqueView2D(device, vk::Image(extra_sharpen_image),
                                                           vk::Format::eR32G32B32A32Sfloat);
        extra_sharpen_width = w;
        extra_sharpen_height = h;
    }
    vk::ImageView target_view = *output_view;
    if (ldr) {
        if (!ui_storage_view) {
            ui_storage_view =
                UpscaleVk::CreateUniqueView2D(device, target, vk::Format::eR8G8B8A8Unorm);
        }
        target_view = *ui_storage_view;
    }
    sync.RecordCrumb(
        "TAA extra sharpen",
        [target, copy = vk::Image(extra_sharpen_image), copy_view = *extra_sharpen_view,
         target_view, extra, w, h,
         pipeline = ldr ? *taa_sharpen_ldr_pipeline : *taa_sharpen_pipeline,
         layout = *taa_sharpen_pipeline_layout](vk::CommandBuffer cmdbuf) {
            constexpr auto all = vk::PipelineStageFlagBits2::eAllCommands;
            constexpr auto rw =
                vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
            constexpr auto color_aspect = vk::ImageAspectFlagBits::eColor;
            constexpr auto gen = vk::ImageLayout::eGeneral;
            UpscaleVk::BarrierImage2(cmdbuf, target, color_aspect, gen, all, rw, gen,
                                     vk::PipelineStageFlagBits2::eBlit,
                                     vk::AccessFlagBits2::eTransferRead);
            UpscaleVk::BarrierImage2(cmdbuf, copy, color_aspect, vk::ImageLayout::eUndefined, all,
                                     rw, gen, vk::PipelineStageFlagBits2::eBlit,
                                     vk::AccessFlagBits2::eTransferWrite);
            const auto region = UpscaleVk::MakeBlit2D(color_aspect, 0, 0, static_cast<s32>(w),
                                                      static_cast<s32>(h), 0, 0,
                                                      static_cast<s32>(w), static_cast<s32>(h));
            cmdbuf.blitImage(target, gen, copy, gen, region, vk::Filter::eNearest);
            UpscaleVk::BarrierImage2(
                cmdbuf, copy, color_aspect, gen, vk::PipelineStageFlagBits2::eBlit,
                vk::AccessFlagBits2::eTransferWrite, gen,
                vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderStorageRead);
            UpscaleVk::BarrierImage2(cmdbuf, target, color_aspect, gen,
                                     vk::PipelineStageFlagBits2::eBlit,
                                     vk::AccessFlagBits2::eTransferRead, gen,
                                     vk::PipelineStageFlagBits2::eComputeShader,
                                     vk::AccessFlagBits2::eShaderStorageWrite);
            const std::array<vk::DescriptorImageInfo, 2> infos{
                UpscaleVk::DescriptorView(copy_view, gen),
                UpscaleVk::DescriptorView(target_view, gen),
            };
            const std::array<vk::WriteDescriptorSet, 2> writes{
                UpscaleVk::ImageWrite(0, vk::DescriptorType::eStorageImage, &infos[0]),
                UpscaleVk::ImageWrite(1, vk::DescriptorType::eStorageImage, &infos[1]),
            };
            cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
            cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, layout, 0, writes);
            cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(extra),
                                 &extra);
            cmdbuf.dispatch((w + 7) / 8, (h + 7) / 8, 1);
            UpscaleVk::BarrierImage2(cmdbuf, target, color_aspect, gen,
                                     vk::PipelineStageFlagBits2::eComputeShader,
                                     vk::AccessFlagBits2::eShaderStorageWrite, gen, all, rw);
        });
}

void TemporalUpscaler::CaptureFrameGenScene(vk::Image depth_image, vk::Format depth_format, u32 w,
                                            u32 h, u32 ow, u32 oh, float frame_ms,
                                            bool frame_reset, const BineCameraPoseDesc& cur_cam,
                                            const BineCameraPoseDesc& prev_cam,
                                            const std::array<float, 2>& cur_jitter) {
    if (!frame_generation || !frame_generation->Wanted()) {
        return;
    }
    const float sign =
        (params_.flags & BINE_UPSCALER_PARAM_INVERT_FSR_JITTER) != 0 ? -1.0f : 1.0f;
    BineFrameGenSceneDesc fg_scene{};
    fg_scene.struct_size = static_cast<u32>(sizeof(fg_scene));
    fg_scene.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    fg_scene.color.struct_size = static_cast<u32>(sizeof(fg_scene.color));
    fg_scene.color.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    fg_scene.color.image =
        reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(vk::Image(ui_image)));
    fg_scene.color.format = static_cast<u32>(ui_format);
    fg_scene.color.width = ow;
    fg_scene.color.height = oh;

    fg_scene.depth.struct_size = static_cast<u32>(sizeof(fg_scene.depth));
    fg_scene.depth.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    fg_scene.depth.image = reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(depth_image));
    fg_scene.depth.format = static_cast<u32>(depth_format);
    fg_scene.depth.width = w;
    fg_scene.depth.height = h;

    fg_scene.motion.struct_size = static_cast<u32>(sizeof(fg_scene.motion));
    fg_scene.motion.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    fg_scene.motion.image =
        reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(vk::Image(motion_image)));
    fg_scene.motion.view =
        reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(*motion_view));
    fg_scene.motion.format = static_cast<u32>(vk::Format::eR16G16Sfloat);
    fg_scene.motion.width = w;
    fg_scene.motion.height = h;

    fg_scene.render_width = w;
    fg_scene.render_height = h;
    fg_scene.jitter_x = sign * cur_jitter[0];
    fg_scene.jitter_y = sign * cur_jitter[1];
    fg_scene.frame_ms = frame_ms;
    fg_scene.camera_near = NearFromPose(cur_cam);
    fg_scene.camera_far = 3000.0f;
    fg_scene.vertical_fov = VerticalFovFromPose(cur_cam);
    fg_scene.reset = frame_reset ? 1 : 0;
    CameraVectorsFromPose(cur_cam, fg_scene.camera_position, fg_scene.camera_up,
                          fg_scene.camera_right, fg_scene.camera_forward);
    CameraMatrices::Matrix4 v2c{}, c2pc{}, pc2c{};
    if (cur_cam.valid && prev_cam.valid &&
        CameraMatrices::ClipTransforms(ToAffine(cur_cam.view), ToAffine(cur_cam.inv_view),
                                       ToProj(cur_cam.proj), ToAffine(prev_cam.view),
                                       ToAffine(prev_cam.inv_view), ToProj(prev_cam.proj), v2c,
                                       c2pc, pc2c)) {
        fg_scene.has_matrices = 1;
        std::memcpy(fg_scene.view_to_clip, v2c.data(), sizeof(fg_scene.view_to_clip));
        std::memcpy(fg_scene.clip_to_prev_clip, c2pc.data(), sizeof(fg_scene.clip_to_prev_clip));
        std::memcpy(fg_scene.prev_clip_to_clip, pc2c.data(), sizeof(fg_scene.prev_clip_to_clip));
    }
    frame_generation->CaptureScene(fg_scene);
}

bool TemporalUpscaler::RunHdr(const BineUpscalerHdrRunDesc& desc,
                              const BineCameraPoseDesc& cur_cam,
                              const BineCameraPoseDesc& prev_cam, const float jitter_in[2],
                              const float prev_jitter_in[2], bool camera_cut) {
    const u32 w = desc.render_width;
    const u32 h = desc.render_height;
    const u32 ow = desc.output_width;
    const u32 oh = desc.output_height;
    if (!EnsureResources(w, h, ow, oh, true)) {
        MarkEnsureResourcesFailed();
        return false;
    }
    const char* label =
        effective_upscaler_ == BINE_UPSCALER_KIND_TAA ? "upscaler Run (TAA)" : "upscaler Run (FSR)";
    sync.ProfileMark(0xF5A00000ull, label);

    const std::array<float, 2> cur_jitter{jitter_in ? jitter_in[0] : 0.0f,
                                          jitter_in ? jitter_in[1] : 0.0f};
    const float prev_j[2] = {prev_jitter_in ? prev_jitter_in[0] : 0.0f,
                             prev_jitter_in ? prev_jitter_in[1] : 0.0f};

    const vk::Image input_color{static_cast<VkImage>(desc.input_color.image)};
    const vk::ImageView input_color_view{static_cast<VkImageView>(desc.input_color.view)};
    const vk::Format color_format = static_cast<vk::Format>(desc.input_color.format);
    const vk::ImageUsageFlags color_usage{desc.input_color.usage};

    const vk::Image input_depth{static_cast<VkImage>(desc.input_depth.image)};
    const vk::ImageView input_depth_view{static_cast<VkImageView>(desc.input_depth.view)};
    const vk::Format depth_format = static_cast<vk::Format>(desc.input_depth.format);
    const vk::ImageUsageFlags depth_usage{desc.input_depth.usage};

    const vk::ImageView scene_color_view{static_cast<VkImageView>(desc.scene_color.view)};
    const vk::Image object_motion_img{static_cast<VkImage>(desc.object_motion_image)};
    const vk::ImageView object_motion_vw{static_cast<VkImageView>(desc.object_motion_view)};

    const auto cmdbuf = sync.CommandBuffer();
    if (!cmdbuf) {
        return false;
    }
    const auto all = vk::PipelineStageFlagBits2::eAllCommands;
    const auto rw = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite;
    UpscaleVk::BarrierImage2(cmdbuf, vk::Image(motion_image), vk::ImageAspectFlagBits::eColor,
                             vk::ImageLayout::eUndefined, all, vk::AccessFlagBits2::eNone,
                             vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader,
                             vk::AccessFlagBits2::eShaderWrite);
    UpscaleVk::BarrierImage2(cmdbuf, vk::Image(output_image), vk::ImageAspectFlagBits::eColor,
                             vk::ImageLayout::eUndefined, all, vk::AccessFlagBits2::eNone,
                             vk::ImageLayout::eGeneral, all, rw);

    if (camera_motion) {
        BineCameraMotionRecordDesc mrec{};
        mrec.struct_size = static_cast<u32>(sizeof(mrec));
        mrec.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
        mrec.depth_view = desc.input_depth.view;
        mrec.motion_view =
            reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(*motion_view));
        mrec.object_motion_view = desc.object_motion_view;
        mrec.width = w;
        mrec.height = h;
        mrec.object_valid = desc.object_motion_view != nullptr ? 1 : 0;
        camera_motion->RecordMotion(mrec, cur_cam, prev_cam, cur_jitter.data(), prev_j);
    }
    if (camera_cut) {
        reset = true;
    }
    UpscaleVk::BarrierImage2(cmdbuf, vk::Image(motion_image), vk::ImageAspectFlagBits::eColor,
                             vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader,
                             vk::AccessFlagBits2::eShaderWrite, vk::ImageLayout::eGeneral, all,
                             vk::AccessFlagBits2::eShaderRead);

    const bool has_reactive = mask_ready || RecordReactive(input_color_view);
    const auto now = std::chrono::steady_clock::now();
    float frame_ms = std::chrono::duration<float, std::milli>(now - last_frame).count();
    if (frame_ms <= 0.0f || frame_ms > 200.0f) {
        frame_ms = 16.6f;
    }
    last_frame = now;

    const float near_plane = NearFromPose(cur_cam);
    const float vertical_fov = VerticalFovFromPose(cur_cam);

    bool dispatched = false;
    if (effective_upscaler_ == BINE_UPSCALER_KIND_TAA) {
        RecordTaa(cmdbuf, input_color_view, input_depth_view, cur_cam, prev_cam, cur_jitter);
        dispatched = true;
    } else if (UseFsr4()) {
        dispatched = RecordFsr4(cmdbuf, {input_color, input_color_view, w, h, color_format},
                                {input_depth, input_depth_view, w, h, depth_format}, w, h, ow, oh,
                                frame_ms, near_plane, vertical_fov, cur_jitter, false, false);
        if (dispatched && has_reactive) {
            RecordFsr4Reactive(cmdbuf, input_color_view, w, h, ow, oh, cur_jitter);
        }
    } else if (UseDlss()) {
        dispatched = RecordDlss(cmdbuf,
                                {input_color, input_color_view, color_format,
                                 vk::ImageAspectFlagBits::eColor, w, h},
                                {input_depth, input_depth_view, depth_format,
                                 vk::ImageAspectFlagBits::eDepth, w, h},
                                w, h, ow, oh, frame_ms, cur_jitter, true);
    } else if (context) {
        FfxVkPortableUpscaleDispatchInfo info{};
        info.structSize = sizeof(info);
        info.commandBuffer = static_cast<VkCommandBuffer>(cmdbuf);
        info.color = DescribePortableImage(input_color, color_format, w, h, color_usage,
                                           vk::ImageAspectFlagBits::eColor,
                                           FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
        info.depth = DescribePortableImage(input_depth, depth_format, w, h, depth_usage,
                                           vk::ImageAspectFlagBits::eDepth,
                                           FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
        info.motionVectors = DescribePortableImage(
            vk::Image(motion_image), vk::Format::eR16G16Sfloat, w, h,
            vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled,
            vk::ImageAspectFlagBits::eColor, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
        info.output = DescribePortableImage(
            vk::Image(output_image), vk::Format::eR16G16B16A16Sfloat, ow, oh,
            vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled |
                vk::ImageUsageFlagBits::eTransferSrc,
            vk::ImageAspectFlagBits::eColor, FFX_VK_PORTABLE_RESOURCE_STATE_UNORDERED_ACCESS);
        info.exposure.structSize = sizeof(info.exposure);
        info.reactiveMask.structSize = sizeof(info.reactiveMask);
        if (has_reactive) {
            info.reactiveMask = DescribePortableImage(
                vk::Image(reactive_image), vk::Format::eR8Unorm, w, h,
                vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled,
                vk::ImageAspectFlagBits::eColor, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
        }
        info.transparencyAndCompositionMask.structSize =
            sizeof(info.transparencyAndCompositionMask);
        const float sign =
            (params_.flags & BINE_UPSCALER_PARAM_INVERT_FSR_JITTER) != 0 ? -1.0f : 1.0f;
        info.jitterOffset = {sign * cur_jitter[0], sign * cur_jitter[1]};
        info.motionVectorScale = {1.0f, 1.0f};
        info.renderSize = {w, h};
        info.outputSize = {ow, oh};
        info.frameTimeMilliseconds = frame_ms;
        info.preExposure = 1.0f;
        info.cameraNear = near_plane;
        info.cameraFar = 3000.0f;
        info.cameraVerticalFovRadians = vertical_fov;
        info.viewSpaceToMeters = 1.0f;
        info.sharpness = std::min(params_.sharpness, 1.0f);
        info.enableSharpening =
            (params_.flags & BINE_UPSCALER_PARAM_SHARPEN_ON) != 0 ? VK_TRUE : VK_FALSE;
        info.reset = reset ? VK_TRUE : VK_FALSE;
        info.frameId = frame_id++;

        FfxVkPortableUpscaleCreateInfo create_info{};
        create_info.structSize = sizeof(create_info);
        create_info.flags =
            FFX_VK_PORTABLE_CONTEXT_HDR_COLOR_INPUT | FFX_VK_PORTABLE_CONTEXT_AUTO_EXPOSURE;
        create_info.maxRenderSize = {w, h};
        create_info.maxOutputSize = {ow, oh};
        if (const u64 issues = ffxVkPortableValidateUpscaleDispatchInfo(&create_info, &info)) {
            PrintPortableIssues("dispatch", issues);
            failed = true;
        } else if (ffxVkPortableUpscaleContextRecordDispatch(context, &info) !=
                   FFX_VK_PORTABLE_OK) {
            std::printf("Upscaler: FSR 3 dispatch failed\n");
            failed = true;
        } else {
            dispatched = true;
        }
    }

    if (dispatched) {
        reset = false;
        hdr_ran_for_ui_copy = true;
        if (effective_upscaler_ != BINE_UPSCALER_KIND_TAA) {
            ExtraSharpen(vk::Image(output_image), false, ow, oh);
        }
        if (const int dump = Capture::FrameDumper::PollTriggerFrame(desc.gpu_frame_number);
            dump >= 0) {
            const bool rgba16f = color_format == vk::Format::eR16G16B16A16Sfloat;
            const bool r11g11b10 = color_format == vk::Format::eB10G11R11UfloatPack32;
            if (rgba16f || r11g11b10) {
                const Capture::FrameDumper::DumpItem item{
                    input_color, w, h, rgba16f ? 8u : 4u, "input",
                    rgba16f ? "rgba16f" : "r11g11b10f", vk::ImageAspectFlagBits::eColor};
                Capture::FrameDumper::DumpImages(instance, sync, cmdbuf, dump,
                                                 std::span(&item, 1));
            }
            const std::array<Capture::FrameDumper::DumpItem, 3> items{{
                {vk::Image(motion_image), w, h, 4u, "motion", "rg16f",
                 vk::ImageAspectFlagBits::eColor},
                {vk::Image(output_image), ow, oh, 8u, "output", "rgba16f",
                 vk::ImageAspectFlagBits::eColor},
                {input_depth, w, h, 4u, "depth", "f32", vk::ImageAspectFlagBits::eDepth},
            }};
            Capture::FrameDumper::DumpImages(instance, sync, cmdbuf, dump, items);
            if (object_motion_img) {
                const Capture::FrameDumper::DumpItem obj_item{
                    object_motion_img, w, h, 16u, "objects", "rgba32f",
                    vk::ImageAspectFlagBits::eColor};
                Capture::FrameDumper::DumpImages(instance, sync, cmdbuf, dump,
                                                 std::span(&obj_item, 1));
            }
        }
        UpscaleVk::BarrierImage2(cmdbuf, vk::Image(output_image), vk::ImageAspectFlagBits::eColor,
                                 vk::ImageLayout::eGeneral, all, rw, vk::ImageLayout::eGeneral,
                                 vk::PipelineStageFlagBits2::eComputeShader,
                                 vk::AccessFlagBits2::eShaderRead);
        constexpr auto gen = vk::ImageLayout::eGeneral;
        const std::array<vk::DescriptorImageInfo, 5> infos{
            UpscaleVk::DescriptorView(*output_view, gen),
            UpscaleVk::DescriptorView(scene_color_view, gen),
            UpscaleVk::DescriptorView(*reactive_view, gen),
            UpscaleVk::DescriptorView(*motion_view, gen),
            UpscaleVk::DescriptorView(object_motion_vw ? object_motion_vw : *motion_view, gen),
        };
        const std::array<vk::WriteDescriptorSet, 5> writes{
            UpscaleVk::ImageWrite(0, vk::DescriptorType::eStorageImage, &infos[0]),
            UpscaleVk::ImageWrite(1, vk::DescriptorType::eStorageImage, &infos[1]),
            UpscaleVk::ImageWrite(2, vk::DescriptorType::eStorageImage, &infos[2]),
            UpscaleVk::ImageWrite(3, vk::DescriptorType::eSampledImage, &infos[3]),
            UpscaleVk::ImageWrite(4, vk::DescriptorType::eSampledImage, &infos[4]),
        };
        const bool force_reactive_dbg =
            (params_.flags & BINE_UPSCALER_PARAM_DEBUG_REACTIVE_FORCE) != 0;
        const u32 mode =
            has_reactive && (params_.debug_view == kDebugReactive || force_reactive_dbg) ? 1u
            : params_.debug_view == kDebugMotion                                         ? 2u
                                                                                         : 0u;
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *merge_pipeline);
        cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *merge_pipeline_layout, 0,
                                    writes);
        cmdbuf.pushConstants(*merge_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
                             sizeof(mode), &mode);
        cmdbuf.dispatch((ow + 7) / 8, (oh + 7) / 8, 1);
    }
    return dispatched;
}

bool TemporalUpscaler::RunScaled(const BineUpscalerScaledRunDesc& desc,
                                 const BineCameraPoseDesc& cur_cam,
                                 const BineCameraPoseDesc& prev_cam, const float jitter_in[2],
                                 const float prev_jitter_in[2], bool camera_cut,
                                 vk::Image& out_ui_image) {
    out_ui_image = vk::Image{};
    const u32 w = desc.scene_width;
    const u32 h = desc.scene_height;
    const u32 source_width = desc.source_width;
    const u32 source_height = desc.source_height;
    const u32 ow = desc.output_width;
    const u32 oh = desc.output_height;
    if (w == 0 || h == 0 || w > ow || h > oh) {
        return false;
    }
    render_width = w;
    render_height = h;
    target_width = ow;
    target_height = oh;
    if (!EnsureResources(w, h, ow, oh, false)) {
        MarkEnsureResourcesFailed();
        return false;
    }
    const auto ui_color_fmt = static_cast<vk::Format>(desc.ui_color_format);
    const auto ui_depth_fmt = static_cast<vk::Format>(desc.ui_depth_format);
    EnsureUiResources(ow, oh, ui_color_fmt, ui_depth_fmt);
    PrepareUiDepthInternal(&desc.scene_depth_for_ui);

    const std::array<float, 2> cur_jitter{jitter_in ? jitter_in[0] : 0.0f,
                                          jitter_in ? jitter_in[1] : 0.0f};
    const float prev_j[2] = {prev_jitter_in ? prev_jitter_in[0] : 0.0f,
                             prev_jitter_in ? prev_jitter_in[1] : 0.0f};

    const vk::Image color_image{static_cast<VkImage>(desc.input_color.image)};
    const vk::ImageView color_view{static_cast<VkImageView>(desc.input_color.view)};
    const vk::Format color_format = static_cast<vk::Format>(desc.input_color.format);
    const vk::ImageUsageFlags color_usage{desc.input_color.usage};

    const vk::Image depth_image{static_cast<VkImage>(desc.input_depth.image)};
    const vk::ImageView depth_view{static_cast<VkImageView>(desc.input_depth.view)};
    const vk::Format depth_format = static_cast<vk::Format>(desc.input_depth.format);
    const vk::ImageUsageFlags depth_usage{desc.input_depth.usage};

    sync.EndRendering();
    const auto barrier = [&](vk::Image image, vk::ImageAspectFlags aspect,
                             vk::ImageLayout old_layout, vk::PipelineStageFlags2 src_stage,
                             vk::AccessFlags2 src_access, vk::ImageLayout new_layout,
                             vk::PipelineStageFlags2 dst_stage, vk::AccessFlags2 dst_access) {
        sync.Record([image, aspect, old_layout, src_stage, src_access, new_layout, dst_stage,
                     dst_access](vk::CommandBuffer cmdbuf) {
            UpscaleVk::BarrierImage2(cmdbuf, image, aspect, old_layout, src_stage, src_access,
                                     new_layout, dst_stage, dst_access);
        });
    };
    const auto all = vk::PipelineStageFlagBits2::eAllCommands;
    const auto color_access =
        vk::AccessFlagBits2::eColorAttachmentRead | vk::AccessFlagBits2::eColorAttachmentWrite;
    const auto rw = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite;

    barrier(vk::Image(ui_image), vk::ImageAspectFlagBits::eColor, vk::ImageLayout::eUndefined, all,
            vk::AccessFlagBits2::eNone, vk::ImageLayout::eGeneral, all, rw);
    barrier(vk::Image(motion_image), vk::ImageAspectFlagBits::eColor, vk::ImageLayout::eUndefined,
            all, vk::AccessFlagBits2::eNone, vk::ImageLayout::eGeneral,
            vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite);

    const bool spatial = IsSpatialKind(effective_upscaler_);
    const bool lean = (params_.flags & BINE_UPSCALER_PARAM_FSR4_LEAN) != 0;
    const bool is_fsr4_path =
        !spatial && !UseDlss() && effective_upscaler_ != BINE_UPSCALER_KIND_TAA && UseFsr4();
    if (!spatial && camera_motion) {
        BineCameraMotionRecordDesc mrec{};
        mrec.struct_size = static_cast<u32>(sizeof(mrec));
        mrec.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
        mrec.depth_view = desc.input_depth.view;
        mrec.motion_view =
            reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(*motion_view));
        mrec.object_motion_view = desc.object_motion_view;
        mrec.width = w;
        mrec.height = h;
        mrec.object_valid = desc.object_motion_view != nullptr ? 1 : 0;
        camera_motion->RecordMotion(mrec, cur_cam, prev_cam, cur_jitter.data(), prev_j);
    }
    if (!spatial && camera_cut) {
        reset = true;
    }
    if (!lean || !is_fsr4_path) {
        barrier(vk::Image(motion_image), vk::ImageAspectFlagBits::eColor, vk::ImageLayout::eGeneral,
                vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
                vk::ImageLayout::eGeneral, all, vk::AccessFlagBits2::eShaderRead);
    }

    const auto now = std::chrono::steady_clock::now();
    float frame_ms = std::chrono::duration<float, std::milli>(now - last_frame).count();
    if (frame_ms <= 0.0f || frame_ms > 200.0f) {
        frame_ms = 16.6f;
    }
    last_frame = now;
    const bool frame_reset = reset;
    const float near_plane = NearFromPose(cur_cam);
    const float vertical_fov = VerticalFovFromPose(cur_cam);

    if (UseFsr4() || UseDlss() || effective_upscaler_ == BINE_UPSCALER_KIND_TAA || spatial) {
        const auto cmdbuf = sync.CommandBuffer();
        if (!cmdbuf) {
            return false;
        }
        bool ok4 = true;
        bool fused_to_ui = false;
        if (effective_upscaler_ == BINE_UPSCALER_KIND_TAA) {
            barrier(vk::Image(output_image), vk::ImageAspectFlagBits::eColor,
                    vk::ImageLayout::eUndefined, all, vk::AccessFlagBits2::eNone,
                    vk::ImageLayout::eGeneral, all, rw);
            RecordTaa(cmdbuf, color_view, depth_view, cur_cam, prev_cam, cur_jitter);
        } else if (spatial) {
            barrier(vk::Image(output_image), vk::ImageAspectFlagBits::eColor,
                    vk::ImageLayout::eUndefined, all, vk::AccessFlagBits2::eNone,
                    vk::ImageLayout::eGeneral, all, rw);
            RecordEasu(cmdbuf, color_view, w, h, source_width, source_height, ow, oh);
        } else if (UseDlss()) {
            barrier(vk::Image(output_image), vk::ImageAspectFlagBits::eColor,
                    vk::ImageLayout::eUndefined, all, vk::AccessFlagBits2::eNone,
                    vk::ImageLayout::eGeneral, all, rw);
            fsr4_linear_frame = false;
            ok4 = RecordDlss(cmdbuf,
                             {color_image, color_view, color_format,
                              vk::ImageAspectFlagBits::eColor, source_width, source_height},
                             {depth_image, depth_view, depth_format,
                              vk::ImageAspectFlagBits::eDepth, source_width, source_height},
                             w, h, ow, oh, frame_ms, cur_jitter, false);
        } else {
            const bool linear_on = (params_.flags & BINE_UPSCALER_PARAM_FSR4_LINEAR) != 0;
            fsr4_linear_frame = linear_on && fsr4_linear_image && !IsSrgbVkFormat(color_format);
            const bool extra_sharpen =
                ((params_.flags & BINE_UPSCALER_PARAM_SHARPEN_ON) != 0) && params_.sharpness > 1.0f;
            const int dump_frame = Capture::FrameDumper::PollTriggerFrame(desc.gpu_frame_number);
            const bool encode_to_ui = lean && fsr4_linear_frame && !mask_ready && !extra_sharpen &&
                                      dump_frame < 0 && ui_encode_view;
            barrier(vk::Image(output_image), vk::ImageAspectFlagBits::eColor,
                    vk::ImageLayout::eUndefined,
                    lean ? vk::PipelineStageFlagBits2::eComputeShader : all,
                    vk::AccessFlagBits2::eNone, vk::ImageLayout::eGeneral,
                    lean ? vk::PipelineStageFlagBits2::eComputeShader : all, rw);
            Fsr4Upscaler::Image input{color_image, color_view, source_width, source_height,
                                      color_format};
            if (fsr4_linear_frame) {
                constexpr auto cs = vk::PipelineStageFlagBits2::eComputeShader;
                constexpr auto gen = vk::ImageLayout::eGeneral;
                UpscaleVk::BarrierMemory2(cmdbuf, all, vk::AccessFlagBits2::eMemoryWrite, cs,
                                          vk::AccessFlagBits2::eShaderSampledRead);
                UpscaleVk::BarrierImage2(cmdbuf, vk::Image(fsr4_linear_image),
                                         vk::ImageAspectFlagBits::eColor,
                                         vk::ImageLayout::eUndefined, lean ? cs : all,
                                         vk::AccessFlagBits2::eNone, gen, cs,
                                         vk::AccessFlagBits2::eShaderStorageWrite);
                const auto src = UpscaleVk::DescriptorView(color_view, gen);
                const auto dst = UpscaleVk::DescriptorView(*fsr4_linear_view, gen);
                const std::array<vk::WriteDescriptorSet, 2> writes{
                    UpscaleVk::ImageWrite(0, vk::DescriptorType::eSampledImage, &src),
                    UpscaleVk::ImageWrite(1, vk::DescriptorType::eStorageImage, &dst),
                };
                const u32 unused = 0;
                cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *fsr4_decode_pipeline);
                cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute,
                                            *fsr4_decode_pipeline_layout, 0, writes);
                cmdbuf.pushConstants(*fsr4_decode_pipeline_layout,
                                     vk::ShaderStageFlagBits::eCompute, 0, sizeof(unused), &unused);
                cmdbuf.dispatch((source_width + 7) / 8, (source_height + 7) / 8, 1);
                const auto decoded_access = lean ? (vk::AccessFlagBits2::eShaderStorageWrite |
                                                    vk::AccessFlagBits2::eShaderWrite)
                                                 : vk::AccessFlagBits2::eShaderStorageWrite;
                UpscaleVk::BarrierMemory2(cmdbuf, cs, decoded_access, lean ? cs : all,
                                          vk::AccessFlagBits2::eShaderRead);
                input = {vk::Image(fsr4_linear_image), *fsr4_linear_view, source_width,
                         source_height, vk::Format::eR16G16B16A16Sfloat};
            } else if (lean) {
                barrier(vk::Image(motion_image), vk::ImageAspectFlagBits::eColor,
                        vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader,
                        vk::AccessFlagBits2::eShaderWrite, vk::ImageLayout::eGeneral,
                        vk::PipelineStageFlagBits2::eComputeShader,
                        vk::AccessFlagBits2::eShaderRead);
            }
            ok4 = RecordFsr4(cmdbuf, input,
                             {depth_image, depth_view, source_width, source_height, depth_format},
                             w, h, ow, oh, frame_ms, near_plane, vertical_fov, cur_jitter, false,
                             lean);
            if (ok4 && encode_to_ui) {
                constexpr auto cs = vk::PipelineStageFlagBits2::eComputeShader;
                constexpr auto gen = vk::ImageLayout::eGeneral;
                if (effective_upscaler_ != BINE_UPSCALER_KIND_FSR411) {
                    UpscaleVk::BarrierMemory2(cmdbuf, all, vk::AccessFlagBits2::eMemoryWrite, cs,
                                              vk::AccessFlagBits2::eShaderStorageRead);
                }
                const std::array<vk::DescriptorImageInfo, 2> infos{
                    UpscaleVk::DescriptorView(*output_view, gen),
                    UpscaleVk::DescriptorView(*ui_encode_view, gen),
                };
                const std::array<vk::WriteDescriptorSet, 2> writes{
                    UpscaleVk::ImageWrite(0, vk::DescriptorType::eStorageImage, &infos[0]),
                    UpscaleVk::ImageWrite(1, vk::DescriptorType::eStorageImage, &infos[1]),
                };
                const u32 unused = 0;
                cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *fsr4_encode_to_ui_pipeline);
                cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute,
                                            *taa_sharpen_pipeline_layout, 0, writes);
                cmdbuf.pushConstants(*taa_sharpen_pipeline_layout,
                                     vk::ShaderStageFlagBits::eCompute, 0, sizeof(unused), &unused);
                cmdbuf.dispatch((ow + 7) / 8, (oh + 7) / 8, 1);
                barrier(vk::Image(ui_image), vk::ImageAspectFlagBits::eColor, gen, cs,
                        vk::AccessFlagBits2::eShaderStorageWrite, gen,
                        vk::PipelineStageFlagBits2::eColorAttachmentOutput, color_access);
                fused_to_ui = true;
            } else if (ok4 && fsr4_linear_frame) {
                constexpr auto cs = vk::PipelineStageFlagBits2::eComputeShader;
                constexpr auto gen = vk::ImageLayout::eGeneral;
                UpscaleVk::BarrierMemory2(cmdbuf, all, vk::AccessFlagBits2::eMemoryWrite, cs,
                                          vk::AccessFlagBits2::eShaderStorageRead |
                                              vk::AccessFlagBits2::eShaderStorageWrite);
                const auto out = UpscaleVk::DescriptorView(*output_view, gen);
                const auto write = UpscaleVk::ImageWrite(0, vk::DescriptorType::eStorageImage, &out);
                const u32 unused = 0;
                cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *fsr4_encode_pipeline);
                cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute,
                                            *fsr4_encode_pipeline_layout, 0, write);
                cmdbuf.pushConstants(*fsr4_encode_pipeline_layout,
                                     vk::ShaderStageFlagBits::eCompute, 0, sizeof(unused), &unused);
                cmdbuf.dispatch((ow + 7) / 8, (oh + 7) / 8, 1);
                UpscaleVk::BarrierMemory2(
                    cmdbuf, cs, vk::AccessFlagBits2::eShaderStorageWrite, all,
                    vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite);
            }
            if (ok4 && !fused_to_ui && mask_ready) {
                RecordFsr4Reactive(cmdbuf, color_view, w, h, ow, oh, cur_jitter);
            }
            if (ok4 && dump_frame >= 0) {
                const std::array<Capture::FrameDumper::DumpItem, 4> items{{
                    {color_image, source_width, source_height, 4u, "input", "rgba",
                     vk::ImageAspectFlagBits::eColor},
                    {vk::Image(motion_image), w, h, 4u, "motion", "rg16f",
                     vk::ImageAspectFlagBits::eColor},
                    {vk::Image(output_image), ow, oh, 8u, "output", "rgba16f",
                     vk::ImageAspectFlagBits::eColor},
                    {depth_image, source_width, source_height, 4u, "depth", "f32",
                     vk::ImageAspectFlagBits::eDepth},
                }};
                Capture::FrameDumper::DumpImages(instance, sync, cmdbuf, dump_frame, items);
            }
        }
        if (ok4) {
            if (!fused_to_ui) {
                if (effective_upscaler_ != BINE_UPSCALER_KIND_TAA) {
                    ExtraSharpen(vk::Image(output_image), false, ow, oh);
                }
                barrier(vk::Image(output_image), vk::ImageAspectFlagBits::eColor,
                        vk::ImageLayout::eGeneral, all, rw, vk::ImageLayout::eGeneral,
                        vk::PipelineStageFlagBits2::eBlit, vk::AccessFlagBits2::eTransferRead);
                barrier(vk::Image(ui_image), vk::ImageAspectFlagBits::eColor,
                        vk::ImageLayout::eGeneral, all, rw, vk::ImageLayout::eGeneral,
                        vk::PipelineStageFlagBits2::eBlit, vk::AccessFlagBits2::eTransferWrite);
                const auto region =
                    UpscaleVk::MakeBlit2D(vk::ImageAspectFlagBits::eColor, 0, 0,
                                          static_cast<s32>(ow), static_cast<s32>(oh), 0, 0,
                                          static_cast<s32>(ow), static_cast<s32>(oh));
                cmdbuf.blitImage(vk::Image(output_image), vk::ImageLayout::eGeneral,
                                 vk::Image(ui_image), vk::ImageLayout::eGeneral, region,
                                 vk::Filter::eNearest);
                barrier(vk::Image(ui_image), vk::ImageAspectFlagBits::eColor,
                        vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eBlit,
                        vk::AccessFlagBits2::eTransferWrite, vk::ImageLayout::eGeneral,
                        vk::PipelineStageFlagBits2::eColorAttachmentOutput, color_access);
            }
            reset = false;
            CaptureFrameGenScene(depth_image, depth_format, w, h, ow, oh, frame_ms, frame_reset,
                                 cur_cam, prev_cam, cur_jitter);
            out_ui_image = vk::Image(ui_image);
        }
        return ok4;
    }

    if (!context) {
        return false;
    }
    FfxVkPortableUpscaleDispatchInfo info{};
    info.structSize = sizeof(info);
    info.color = DescribePortableImage(color_image, color_format, source_width, source_height,
                                       color_usage, vk::ImageAspectFlagBits::eColor,
                                       FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    info.depth = DescribePortableImage(depth_image, depth_format, source_width, source_height,
                                       depth_usage, vk::ImageAspectFlagBits::eDepth,
                                       FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    info.motionVectors = DescribePortableImage(
        vk::Image(motion_image), vk::Format::eR16G16Sfloat, w, h,
        vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled,
        vk::ImageAspectFlagBits::eColor, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    info.output = DescribePortableImage(
        vk::Image(ui_image), vk::Format::eR8G8B8A8Unorm, ow, oh,
        vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled |
            vk::ImageUsageFlagBits::eColorAttachment,
        vk::ImageAspectFlagBits::eColor, FFX_VK_PORTABLE_RESOURCE_STATE_UNORDERED_ACCESS);
    info.exposure.structSize = sizeof(info.exposure);
    info.reactiveMask.structSize = sizeof(info.reactiveMask);
    if (mask_ready && ReactiveOn()) {
        info.reactiveMask = DescribePortableImage(
            vk::Image(reactive_image), vk::Format::eR8Unorm, w, h,
            vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled,
            vk::ImageAspectFlagBits::eColor, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    }
    info.transparencyAndCompositionMask.structSize = sizeof(info.transparencyAndCompositionMask);
    const float sign =
        (params_.flags & BINE_UPSCALER_PARAM_INVERT_FSR_JITTER) != 0 ? -1.0f : 1.0f;
    info.jitterOffset = {sign * cur_jitter[0], sign * cur_jitter[1]};
    info.motionVectorScale = {1.0f, 1.0f};
    info.renderSize = {w, h};
    info.outputSize = {ow, oh};
    info.frameTimeMilliseconds = frame_ms;
    info.preExposure = 1.0f;
    info.cameraNear = near_plane;
    info.cameraFar = 3000.0f;
    info.cameraVerticalFovRadians = vertical_fov;
    info.viewSpaceToMeters = 1.0f;
    info.sharpness = std::min(params_.sharpness, 1.0f);
    info.enableSharpening =
        (params_.flags & BINE_UPSCALER_PARAM_SHARPEN_ON) != 0 ? VK_TRUE : VK_FALSE;
    info.reset = reset ? VK_TRUE : VK_FALSE;
    info.frameId = frame_id++;

    FfxVkPortableUpscaleCreateInfo create_info{};
    create_info.structSize = sizeof(create_info);
    create_info.maxRenderSize = {w, h};
    create_info.maxOutputSize = {ow, oh};
    auto checked = info;
    checked.commandBuffer = reinterpret_cast<VkCommandBuffer>(uintptr_t{1});
    bool ok = false;
    if (const u64 issues = ffxVkPortableValidateUpscaleDispatchInfo(&create_info, &checked)) {
        PrintPortableIssues("scaled dispatch", issues);
        failed = true;
    } else {
        sync.Record([this, ctx = context, info](vk::CommandBuffer cmdbuf) mutable {
            info.commandBuffer = static_cast<VkCommandBuffer>(cmdbuf);
            if (ffxVkPortableUpscaleContextRecordDispatch(ctx, &info) != FFX_VK_PORTABLE_OK) {
                std::printf("Upscaler: FSR 3 scaled dispatch failed\n");
                dispatch_failed.store(true, std::memory_order_relaxed);
            }
        });
        ok = true;
        reset = false;
        ExtraSharpen(vk::Image(ui_image), true, ow, oh);
    }
    barrier(vk::Image(ui_image), vk::ImageAspectFlagBits::eColor, vk::ImageLayout::eGeneral, all,
            rw, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eColorAttachmentOutput,
            color_access);
    if (ok) {
        CaptureFrameGenScene(depth_image, depth_format, w, h, ow, oh, frame_ms, frame_reset,
                             cur_cam, prev_cam, cur_jitter);
        out_ui_image = vk::Image(ui_image);
    }
    return ok;
}

void TemporalUpscaler::RunUiOnly(const BineUpscalerUiOnlyDesc& desc) {
    sync.ProfileMark(0xF5A10000ull, "upscaler RunUiOnly");
    EnsureUiResources(desc.output_width, desc.output_height,
                      static_cast<vk::Format>(desc.ui_color_format),
                      static_cast<vk::Format>(desc.ui_depth_format));
    PrepareUiDepthInternal(desc.scene_depth_for_ui.image ? &desc.scene_depth_for_ui : nullptr);

    vk::Image source{static_cast<VkImage>(desc.source_color.image)};
    auto source_layout = static_cast<vk::ImageLayout>(desc.source_color.layout);
    const u32 source_width = desc.source_color.width;
    const u32 source_height = desc.source_color.height;

    if (desc.run_smaa && desc.source_color.view) {
        if (const vk::Image smoothed =
                RunSmaa(vk::ImageView{static_cast<VkImageView>(desc.source_color.view)},
                        source_layout, source_width, source_height)) {
            source = smoothed;
            source_layout = vk::ImageLayout::eGeneral;
        }
    }
    if (!source || source_width == 0 || source_height == 0) {
        return;
    }

    const auto edges =
        ::Vulkan::UiComposition::ScreenEdges(desc.output_width, desc.output_height);
    const bool screen_only = !desc.has_scene_depth && (edges[0] < 1.0f || edges[1] < 1.0f);
    const auto part = [](u32 size, float edge, bool high) {
        return static_cast<s32>(
            std::lround(static_cast<float>(size) * (high ? 1.0f + edge : 1.0f - edge) * 0.5f));
    };
    const float ex = screen_only ? edges[0] : 1.0f;
    const float ey = screen_only ? edges[1] : 1.0f;
    const auto region = UpscaleVk::MakeBlit2D(
        vk::ImageAspectFlagBits::eColor, part(source_width, ex, false),
        part(source_height, ey, false), part(source_width, ex, true), part(source_height, ey, true),
        part(ui_width, ex, false), part(ui_height, ey, false), part(ui_width, ex, true),
        part(ui_height, ey, true));

    sync.Record([source, source_layout, ui = vk::Image(ui_image), region,
                 screen_only](vk::CommandBuffer cmd) {
        UpscaleVk::BarrierImage2(
            cmd, ui, vk::ImageAspectFlagBits::eColor, vk::ImageLayout::eUndefined,
            vk::PipelineStageFlagBits2::eAllCommands,
            vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
            vk::ImageLayout::eTransferDstOptimal, vk::PipelineStageFlagBits2::eTransfer,
            vk::AccessFlagBits2::eTransferWrite);
        if (screen_only) {
            const vk::ClearColorValue black{std::array<float, 4>{0.0f, 0.0f, 0.0f, 1.0f}};
            cmd.clearColorImage(ui, vk::ImageLayout::eTransferDstOptimal, black,
                                UpscaleVk::Subresource2D());
            UpscaleVk::BarrierMemory2(
                cmd, vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
                vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite);
        }
        cmd.blitImage(source, source_layout, ui, vk::ImageLayout::eTransferDstOptimal, region,
                      vk::Filter::eLinear);
        UpscaleVk::BarrierImage2(
            cmd, ui, vk::ImageAspectFlagBits::eColor, vk::ImageLayout::eTransferDstOptimal,
            vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
            vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eColorAttachmentOutput,
            vk::AccessFlagBits2::eColorAttachmentRead | vk::AccessFlagBits2::eColorAttachmentWrite);
    });
    if (hdr_ran_for_ui_copy) {
        hdr_ran_for_ui_copy = false;
    } else {
        NoteReset(6);
    }
}

vk::Image TemporalUpscaler::RunSmaa(vk::ImageView view, vk::ImageLayout layout, u32 w, u32 h) {
    if (!view || w == 0 || h == 0) {
        return vk::Image{};
    }
    if (!smaa) {
        smaa = std::make_unique<Smaa>(instance, sync);
    }
    sync.EndRendering();
    return smaa->Record(view, layout, w, h) ? smaa->Output() : vk::Image{};
}

vk::ImageView TemporalUpscaler::AcquireUiColorView(vk::Format view_format,
                                                   vk::ComponentMapping mapping, bool for_sampled,
                                                   vk::Image& out_ui_image) {
    out_ui_image = vk::Image(ui_image);
    if (!ui_image) {
        return vk::ImageView{};
    }
    if (for_sampled && !ui_read_barrier) {
        ui_read_barrier = true;
        sync.EndRendering();
        sync.Record([img = vk::Image(ui_image)](vk::CommandBuffer cmd) {
            UpscaleVk::BarrierImage2(cmd, img, vk::ImageAspectFlagBits::eColor,
                                     vk::ImageLayout::eGeneral,
                                     vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                     vk::AccessFlagBits2::eColorAttachmentWrite,
                                     vk::ImageLayout::eGeneral,
                                     vk::PipelineStageFlagBits2::eAllCommands,
                                     vk::AccessFlagBits2::eShaderRead);
        });
    }
    return Mirror(vk::Image(ui_image), ui_views, view_format, mapping);
}

vk::ImageView TemporalUpscaler::AcquireDisplayView(u64 display_addr, vk::Format image_format,
                                                   vk::Format view_format, u32 ui_w, u32 ui_h,
                                                   bool redirect_active) {
    std::scoped_lock lock{display_mutex};
    auto& display = displays[display_addr];
    if (!redirect_active) {
        display.valid = false;
        return vk::ImageView{};
    }
    if (!display.image || display.format != image_format || display.width != ui_w ||
        display.height != ui_h) {
        const auto device = instance.GetDevice();
        sync.Finish();
        for (const auto& mv : display.views) {
            if (mv.view) {
                sync.ReleaseExternalView(*mv.view);
            }
        }
        display.views.clear();
        display.format = image_format;
        display.width = ui_w;
        display.height = ui_h;
        display.image = UpscaleVk::MakeOwnedImage2D(
            device, instance.GetAllocator(), display.format, ui_w, ui_h,
            vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled |
                vk::ImageUsageFlagBits::eTransferSrc,
            vk::ImageCreateFlagBits::eMutableFormat);
    }
    sync.EndRendering();
    sync.Record([img = vk::Image(display.image)](vk::CommandBuffer cmd) {
        UpscaleVk::BarrierImage2(
            cmd, img, vk::ImageAspectFlagBits::eColor, vk::ImageLayout::eUndefined,
            vk::PipelineStageFlagBits2::eAllCommands, vk::AccessFlagBits2::eNone,
            vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eColorAttachmentOutput,
            vk::AccessFlagBits2::eColorAttachmentRead | vk::AccessFlagBits2::eColorAttachmentWrite);
    });
    display.valid = true;
    return Mirror(vk::Image(display.image), display.views, view_format, {});
}

bool TemporalUpscaler::GetDisplayOverride(u64 display_addr, vk::Image& out_image,
                                          vk::Format& out_format, u32& out_w, u32& out_h) {
    std::scoped_lock lock{display_mutex};
    const auto it = displays.find(display_addr);
    if (it == displays.end() || !it->second.valid || !it->second.image) {
        return false;
    }
    out_image = vk::Image(it->second.image);
    out_format = it->second.format;
    out_w = it->second.width;
    out_h = it->second.height;
    return true;
}

} // namespace BineCore::Upscale
