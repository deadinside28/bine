// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "upscale/vk_frame_generation.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_set>

#include "bbgpu/shaders/fg_display_lut_comp.h"
#include "common/thread.h"
#include "shim/bb_env.h"
#include "upscale/ffx_shaders.h"
#include "upscale/fg_profile.h"
#include "upscale/upscale_vk_helpers.h"
#include "upscale/vk_fsr_amd.h"

namespace BineCore::Upscale {

namespace {

constexpr vk::ImageSubresourceRange ColorRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
constexpr vk::ImageSubresourceRange DepthRange{vk::ImageAspectFlagBits::eDepth, 0, 1, 0, 1};

FfxVkPortableImage Describe(vk::Image image, vk::Format format, u32 width, u32 height,
                            vk::ImageUsageFlags usage, vk::ImageAspectFlags aspect,
                            FfxVkPortableResourceState state) {
    FfxVkPortableImage out{};
    out.structSize = sizeof(out);
    out.image = image;
    out.format = static_cast<VkFormat>(format);
    out.extent = {width, height};
    out.mipCount = 1;
    out.arrayLayers = 1;
    out.usage = static_cast<VkImageUsageFlags>(usage);
    out.aspect = static_cast<VkImageAspectFlags>(aspect);
    out.state = state;
    return out;
}

constexpr vk::ImageUsageFlags ColorUsage =
    vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled |
    vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst;

void ImageBarrier(vk::CommandBuffer cmdbuf, vk::Image image, vk::PipelineStageFlags2 src_stage,
                  vk::AccessFlags2 src_access, vk::PipelineStageFlags2 dst_stage,
                  vk::AccessFlags2 dst_access,
                  vk::ImageLayout old_layout = vk::ImageLayout::eGeneral,
                  vk::ImageSubresourceRange range = ColorRange) {
    UpscaleVk::BarrierImage2(cmdbuf, image, range.aspectMask, old_layout, src_stage, src_access,
                             vk::ImageLayout::eGeneral, dst_stage, dst_access);
}

void CopyFrame(vk::CommandBuffer cmdbuf, vk::Image from, vk::Image to, u32 width, u32 height) {
    const auto all = vk::PipelineStageFlagBits2::eAllCommands;
    ImageBarrier(cmdbuf, to, all,
                 vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
                 vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite);
    ImageBarrier(cmdbuf, from, all,
                 vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
                 vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferRead);
    cmdbuf.copyImage(from, vk::ImageLayout::eGeneral, to, vk::ImageLayout::eGeneral,
                     UpscaleVk::MakeCopy2D(width, height));
    ImageBarrier(cmdbuf, to, vk::PipelineStageFlagBits2::eTransfer,
                 vk::AccessFlagBits2::eTransferWrite, all, vk::AccessFlagBits2::eMemoryRead);
    ImageBarrier(cmdbuf, from, vk::PipelineStageFlagBits2::eTransfer,
                 vk::AccessFlagBits2::eTransferRead, all,
                 vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite);
}

const char* ProviderName(int provider) {
    return provider == BINE_FRAME_GEN_DLSS      ? "DLSS Frame Generation"
           : provider == BINE_FRAME_GEN_FSR3    ? "FSR 3.1 frame generation"
           : provider == BINE_FRAME_GEN_FSR_AMD ? "AMD's frame generation DLL"
                                                : "none";
}

const char* InternStatusString(const std::string& s) {
    if (s.empty()) {
        return nullptr;
    }
    static std::mutex m;
    static std::unordered_set<std::string> interned;
    std::scoped_lock lock{m};
    return interned.emplace(s).first->c_str();
}

} // namespace

FrameGeneration::FrameGeneration(const Vulkan::Instance& instance_, const SyncBridge& sync_)
    : instance{instance_}, sync{sync_} {
    FfxVkPortableDeviceCapabilities caps{};
    caps.structSize = sizeof(caps);
    if (ffxVkPortableQueryDeviceCapabilities(instance.GetPhysicalDevice(), &caps) !=
        FFX_VK_PORTABLE_OK) {
        fsr_problem_str = "the GPU's capabilities could not be read";
    } else if (!caps.fsr3FrameGenerationPrerequisites) {
        fsr_problem_str = "the GPU lacks what FSR 3 frame generation needs";
    } else {
        supported = true;
    }

    const Dlss* dlss = Dlss::Get();
    dlss_max_count = dlss ? std::clamp(dlss->FrameGenMaxCount(), 0, int(MaxGenerated)) : 0;
    dlss_problem_str = dlss ? dlss->FrameGenProblem()
                            : "the DLSS bridge and NVIDIA's DLSS libraries are not installed";
    if (dlss_max_count < 1 && dlss_problem_str.empty()) {
        dlss_problem_str = "DLSS Frame Generation is unavailable on this system";
    }

    amd = std::make_unique<FgAmd>(instance, sync);

    if (supported && instance.GetAsyncComputeQueue() && sync.WorkSemaphore()) {
        const auto device = instance.GetDevice();
        families = {instance.GetGraphicsQueueFamilyIndex(), instance.GetComputeQueueFamilyIndex()};
        vk::SemaphoreTypeCreateInfo timeline{.semaphoreType = vk::SemaphoreType::eTimeline,
                                             .initialValue = 0};
        compute_semaphore = Vulkan::Check(device.createSemaphoreUnique({.pNext = &timeline}));
        sync.NoteTimeline(*compute_semaphore);
        compute_pool = Vulkan::Check(device.createCommandPoolUnique({
            .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
            .queueFamilyIndex = instance.GetComputeQueueFamilyIndex(),
        }));
        const auto cmdbufs = Vulkan::Check(device.allocateCommandBuffers({
            .commandPool = *compute_pool,
            .level = vk::CommandBufferLevel::ePrimary,
            .commandBufferCount = u32(compute_cmdbufs.size()),
        }));
        std::ranges::copy(cmdbufs, compute_cmdbufs.begin());
        async = true;
        worker = std::jthread([this](std::stop_token stop) { WorkerLoop(stop); });
        std::printf("Frame generation: FSR 3.1 asynchronous (compute queue family %u)\n",
                    families[1]);
    }
}

FrameGeneration::~FrameGeneration() {
    if (worker.joinable()) {
        worker.request_stop();
        job_cv.notify_all();
        worker.join();
    }
    WaitAsyncIdle();
    Destroy();
}

void FrameGeneration::SyncSettings(int chosen_provider, int multiplier,
                                   BineFrameGenStatusOut* out_status) {
    chosen_provider_.store(chosen_provider, std::memory_order_relaxed);
    multiplier_.store(std::clamp(multiplier, 2, 4), std::memory_order_relaxed);
    if (out_status != nullptr) {
        std::scoped_lock lock{problem_mutex};
        bine_frame_gen_status_out_init(out_status);
        out_status->effective_provider = Provider();
        out_status->wanted_count = WantedCount();
        out_status->is_async = async ? 1 : 0;
        u32 mask = 0u;
        if (!supported || fsr_failed.load(std::memory_order_relaxed)) mask |= 1u << 0;
        if (dlss_max_count <= 0 || dlss_failed.load(std::memory_order_relaxed)) mask |= 1u << 1;
        if (!amd || !amd->Available() || amd_failed.load(std::memory_order_relaxed)) mask |= 1u << 2;
        out_status->failed_mask = mask;
        out_status->fsr_problem = InternStatusString(fsr_problem_str);
        out_status->dlss_problem =
            (dlss_max_count > 0 && !dlss_failed.load(std::memory_order_relaxed))
                ? nullptr
                : InternStatusString(dlss_problem_str);
        out_status->amd_problem = InternStatusString(amd_problem_str);
        out_status->amd_provider = amd ? amd->ProviderName() : nullptr;
    }
}

vk::ImageCreateInfo FrameGeneration::Shared(vk::ImageCreateInfo info) const {
    if (async) {
        info.sharingMode = vk::SharingMode::eConcurrent;
        info.queueFamilyIndexCount = u32(families.size());
        info.pQueueFamilyIndices = families.data();
    }
    return info;
}

void FrameGeneration::WaitAsyncIdle() {
    if (!async) {
        return;
    }
    u64 value = 0;
    {
        std::unique_lock lock{job_mutex};
        job_cv.wait(lock,
                    [this] { return (jobs.empty() && !worker_busy) || !worker.joinable(); });
        value = compute_issued - jobs.size();
    }
    if (value != 0) {
        const vk::Semaphore semaphore = *compute_semaphore;
        (void)instance.GetDevice().waitSemaphores(
            {.semaphoreCount = 1, .pSemaphores = &semaphore, .pValues = &value}, UINT64_MAX);
    }
}

int FrameGeneration::Provider() const noexcept {
    const int chosen = chosen_provider_.load(std::memory_order_relaxed);
    if (chosen == BINE_FRAME_GEN_DLSS) {
        return dlss_max_count > 0 && !dlss_failed.load(std::memory_order_relaxed)
                   ? BINE_FRAME_GEN_DLSS
                   : BINE_FRAME_GEN_OFF;
    }
    if (chosen == BINE_FRAME_GEN_FSR3) {
        return supported && !fsr_failed.load(std::memory_order_relaxed) ? BINE_FRAME_GEN_FSR3
                                                                        : BINE_FRAME_GEN_OFF;
    }
    if (chosen == BINE_FRAME_GEN_FSR_AMD) {
        return amd && amd->Available() && !amd_failed.load(std::memory_order_relaxed)
                   ? BINE_FRAME_GEN_FSR_AMD
                   : BINE_FRAME_GEN_OFF;
    }
    return BINE_FRAME_GEN_OFF;
}

bool FrameGeneration::Wanted() const noexcept {
    return Provider() != BINE_FRAME_GEN_OFF;
}

u32 FrameGeneration::WantedCount() const noexcept {
    switch (Provider()) {
    case BINE_FRAME_GEN_DLSS: {
        const int mult = multiplier_.load(std::memory_order_relaxed);
        return u32(std::clamp(mult - 1, 1, std::max(1, dlss_max_count)));
    }
    case BINE_FRAME_GEN_FSR3:
    case BINE_FRAME_GEN_FSR_AMD:
        return 1u;
    default:
        return 0u;
    }
}

void FrameGeneration::Destroy() {
    if (context) {
        WaitAsyncIdle();
        sync.Finish();
        ffxVkPortableFrameGenerationContextDestroy(context);
        context = nullptr;
    }
    if (dlss_desc) {
        WaitAsyncIdle();
        sync.Finish();
        if (Dlss* dlss = Dlss::Get()) {
            dlss->ReleaseFrameGen();
        }
        dlss_desc.reset();
        dlss_create_pending = false;
    }
    if (amd) {
        amd->Destroy();
    }
}

void FrameGeneration::Fail(int provider, std::string reason) {
    std::printf("Frame generation: %s; %s off\n", reason.c_str(), ProviderName(provider));
    std::scoped_lock lock{problem_mutex};
    if (provider == BINE_FRAME_GEN_DLSS) {
        dlss_failed.store(true, std::memory_order_relaxed);
        dlss_problem_str = std::move(reason);
    } else if (provider == BINE_FRAME_GEN_FSR_AMD) {
        amd_failed.store(true, std::memory_order_relaxed);
        amd_problem_str = std::move(reason);
    } else {
        fsr_failed.store(true, std::memory_order_relaxed);
        fsr_problem_str = std::move(reason);
    }
}

bool FrameGeneration::EnsureAmd(u32 render_width, u32 render_height, u32 width, u32 height,
                                vk::Format format) {
    if (context || dlss_desc) {
        Destroy();
    }
    bool created = false;
    std::string why;
    if (!amd->Ensure(render_width, render_height, width, height, format, created, why)) {
        Fail(BINE_FRAME_GEN_FSR_AMD, "AMD's DLL: " + why);
        return false;
    }
    context_render_w = render_width;
    context_render_h = render_height;
    context_w = width;
    context_h = height;
    context_format = format;
    if (created) {
        reset_next = true;
    }
    return true;
}

void FrameGeneration::RecordAmd(vk::Image color, u64 id, bool reset, bool hudless_disabled,
                                Target& target) {
    FgAmd::Frame f{};
    using Image = Fsr4Upscaler::Image;
    const auto color_fmt = static_cast<vk::Format>(scene.color.format);
    const auto depth_fmt = static_cast<vk::Format>(scene.depth.format);
    f.color = Image{.image = color,
                    .width = scene.color.width,
                    .height = scene.color.height,
                    .format = color_fmt};
    if (hudless_ready && !hudless_disabled) {
        f.hudless = Image{.image = vk::Image(In().hudless),
                          .width = scene.color.width,
                          .height = scene.color.height,
                          .format = color_fmt};
    }
    hudless_ready = false;
    f.depth = Image{.image = vk::Image(In().depth_copy),
                    .width = scene.render_width,
                    .height = scene.render_height,
                    .format = depth_fmt};
    f.motion = Image{.image = vk::Image{static_cast<VkImage>(scene.motion.image)},
                     .width = scene.render_width,
                     .height = scene.render_height,
                     .format = vk::Format::eR16G16Sfloat};
    f.output = Image{.image = vk::Image(target.image),
                     .width = target.width,
                     .height = target.height,
                     .format = target.format};
    f.jitter[0] = scene.jitter_x;
    f.jitter[1] = scene.jitter_y;
    f.frame_ms = scene.frame_ms;
    f.near_plane = scene.camera_near;
    f.far_plane = scene.camera_far;
    f.vertical_fov = scene.vertical_fov;
    std::copy_n(scene.camera_position, 3, f.camera_position);
    std::copy_n(scene.camera_up, 3, f.camera_up);
    std::copy_n(scene.camera_right, 3, f.camera_right);
    std::copy_n(scene.camera_forward, 3, f.camera_forward);
    f.reset = reset;
    f.frame_id = id;
    sync.EndRendering();
    sync.Record([this, f](vk::CommandBuffer cmdbuf) mutable {
        const vk::Image color_img = f.color.image;
        const vk::Image out_img = f.output.image;
        const auto all = vk::PipelineStageFlagBits2::eAllCommands;
        ImageBarrier(cmdbuf, color_img, all, vk::AccessFlagBits2::eMemoryWrite,
                     vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
        ImageBarrier(cmdbuf, out_img, all, vk::AccessFlagBits2::eMemoryRead,
                     vk::PipelineStageFlagBits2::eComputeShader,
                     vk::AccessFlagBits2::eShaderStorageWrite, vk::ImageLayout::eUndefined);
        f.cmdbuf = cmdbuf;
        FgProfile::Begin(instance, cmdbuf);
        std::string problem;
        const bool ok = amd->Record(f, problem);
        FgProfile::End(cmdbuf);
        ImageBarrier(cmdbuf, color_img, all, vk::AccessFlagBits2::eMemoryRead, all,
                     vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite);
        ImageBarrier(cmdbuf, out_img, all, vk::AccessFlagBits2::eMemoryWrite, all,
                     vk::AccessFlagBits2::eMemoryRead);
        if (!ok) {
            CopyFrame(cmdbuf, color_img, out_img, f.output.width, f.output.height);
        }
    });
}

bool FrameGeneration::EnsureContext(u32 render_width, u32 render_height, u32 width, u32 height,
                                    vk::Format format) {
    if (context && context_render_w == render_width && context_render_h == render_height &&
        context_w == width && context_h == height && context_format == format) {
        return true;
    }
    Destroy();
    const auto device = instance.GetDevice();
    FfxVkPortableDeviceInfo device_info{};
    device_info.structSize = sizeof(device_info);
    device_info.instance = instance.GetInstance();
    device_info.physicalDevice = instance.GetPhysicalDevice();
    device_info.device = device;
    device_info.getDeviceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
    device_info.queue = instance.GetGraphicsQueue();
    device_info.queueFamilyIndex = instance.GetGraphicsQueueFamilyIndex();
    device_info.shaderFloat16Enabled = instance.IsShaderFloat16Enabled();
    device_info.subgroupSizeControlEnabled = instance.IsSubgroupSizeControlEnabled();
    device_info.synchronization2Enabled = VK_TRUE;
    device_info.shaderStorageImageWriteWithoutFormatEnabled = VK_TRUE;

    FfxVkPortableFrameGenerationCreateInfo create{};
    create.structSize = sizeof(create);
    create.maxRenderSize = {render_width, render_height};
    create.displaySize = {width, height};
    create.interpolationSourceFormat = static_cast<VkFormat>(format);
    create.outputFormat = static_cast<VkFormat>(format);
    static const bool optical_flow_off = bb_env_off("BB_FG_OPTICAL_FLOW");
    if (optical_flow_off) {
        create.flags |= FFX_VK_PORTABLE_CONTEXT_NO_OPTICAL_FLOW;
    }
    if (const u64 issues = ffxVkPortableValidateFrameGenerationCreateInfo(&create)) {
        std::printf("Frame generation: invalid context (%s)\n",
                    ffxVkPortableValidationIssueName(issues));
        Fail(BINE_FRAME_GEN_FSR3, "FSR 3 frame generation: invalid context");
        return false;
    }
    FfxShaders::Install();
    if (ffxVkPortableFrameGenerationContextCreate(&device_info, &create, &context) !=
        FFX_VK_PORTABLE_OK) {
        context = nullptr;
        Fail(BINE_FRAME_GEN_FSR3, "FSR 3 frame generation: the context could not be made");
        return false;
    }
    context_render_w = render_width;
    context_render_h = render_height;
    context_w = width;
    context_h = height;
    context_format = format;
    reset_next = true;
    std::printf("Frame generation: FSR 3.1 %ux%u from %ux%u scenes (%s)\n", width, height,
                render_width, render_height, vk::to_string(format).c_str());
    return true;
}

bool FrameGeneration::EnsureDlss(u32 render_width, u32 render_height, u32 width, u32 height,
                                 vk::Format format) {
    const Dlss::FrameGenDesc desc{width, height, format, render_width, render_height};
    if (dlss_desc && *dlss_desc == desc) {
        return true;
    }
    Destroy();
    dlss_desc = desc;
    dlss_create_pending = true;
    context_render_w = render_width;
    context_render_h = render_height;
    context_w = width;
    context_h = height;
    context_format = format;
    reset_next = true;
    return true;
}

void FrameGeneration::CaptureScene(const BineFrameGenSceneDesc& in) {
    {
        std::scoped_lock lock{lut_mutex};
        lut_valid = false;
    }
    scene_captured = false;
    const int provider = Provider();
    if (provider == BINE_FRAME_GEN_OFF) {
        reset_next = true;
        return;
    }
    const auto color_fmt = static_cast<vk::Format>(in.color.format);
    const auto depth_fmt = static_cast<vk::Format>(in.depth.format);
    const bool ready =
        provider == BINE_FRAME_GEN_DLSS
            ? EnsureDlss(in.render_width, in.render_height, in.color.width, in.color.height,
                         color_fmt)
        : provider == BINE_FRAME_GEN_FSR_AMD
            ? EnsureAmd(in.render_width, in.render_height, in.color.width, in.color.height,
                        color_fmt)
            : EnsureContext(in.render_width, in.render_height, in.color.width, in.color.height,
                            color_fmt);
    if (!ready) {
        reset_next = true;
        return;
    }
    if (provider != last_provider) {
        last_provider = provider;
        reset_next = true;
    }
    scene = in;
    scene_captured = true;
    scene_id = ++frame_id;
    hudless_ready = false;
    scene_reset = reset_next || (in.reset != 0);
    reset_next = false;

    in_slot = async && provider == BINE_FRAME_GEN_FSR3 ? u32(scene_id & 1) : 0;
    if (const u64 value = In().compute_value; value != 0) {
        const vk::Semaphore semaphore = *compute_semaphore;
        (void)instance.GetDevice().waitSemaphores(
            {.semaphoreCount = 1, .pSemaphores = &semaphore, .pValues = &value}, UINT64_MAX);
    }

    if (!In().depth_copy || In().depth_copy_format != depth_fmt ||
        In().depth_copy_w != in.render_width || In().depth_copy_h != in.render_height) {
        WaitAsyncIdle();
        sync.Finish();
        In().depth_copy_view.reset();
        In().depth_copy = OwnedVmaImage(instance.GetDevice(), instance.GetAllocator());
        In().depth_copy.Create(Shared(UpscaleVk::MakeImageInfo2D(
            depth_fmt, in.render_width, in.render_height,
            vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst |
                vk::ImageUsageFlagBits::eDepthStencilAttachment)));
        In().depth_copy_view = UpscaleVk::CreateUniqueView2D(
            instance.GetDevice(), vk::Image(In().depth_copy), depth_fmt,
            vk::ImageAspectFlagBits::eDepth);
        In().depth_copy_format = depth_fmt;
        In().depth_copy_w = in.render_width;
        In().depth_copy_h = in.render_height;
    }
    const vk::Image src_depth{static_cast<VkImage>(in.depth.image)};
    sync.Record([depth = src_depth, copy = vk::Image(In().depth_copy), w = in.render_width,
                 h = in.render_height](vk::CommandBuffer cmdbuf) {
        constexpr auto all = vk::PipelineStageFlagBits2::eAllCommands;
        constexpr auto depth_aspect = vk::ImageAspectFlagBits::eDepth;
        constexpr auto gen = vk::ImageLayout::eGeneral;
        constexpr auto copy_stage = vk::PipelineStageFlagBits2::eCopy;
        const std::array<vk::ImageMemoryBarrier2, 2> before{
            UpscaleVk::MakeImageBarrier2(depth, depth_aspect, gen, all,
                                         vk::AccessFlagBits2::eMemoryWrite, gen, copy_stage,
                                         vk::AccessFlagBits2::eTransferRead),
            UpscaleVk::MakeImageBarrier2(copy, depth_aspect, vk::ImageLayout::eUndefined, all,
                                         vk::AccessFlagBits2::eMemoryRead, gen, copy_stage,
                                         vk::AccessFlagBits2::eTransferWrite),
        };
        cmdbuf.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = 2U,
                                                   .pImageMemoryBarriers = before.data()});
        cmdbuf.copyImage(depth, gen, copy, gen, UpscaleVk::MakeCopy2D(w, h, depth_aspect));
        const std::array<vk::ImageMemoryBarrier2, 2> after{
            UpscaleVk::MakeImageBarrier2(depth, depth_aspect, gen, copy_stage,
                                         vk::AccessFlagBits2::eTransferRead, gen, all,
                                         vk::AccessFlagBits2::eMemoryRead |
                                             vk::AccessFlagBits2::eMemoryWrite),
            UpscaleVk::MakeImageBarrier2(copy, depth_aspect, gen, copy_stage,
                                         vk::AccessFlagBits2::eTransferWrite, gen, all,
                                         vk::AccessFlagBits2::eMemoryRead),
        };
        cmdbuf.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = 2U,
                                                   .pImageMemoryBarriers = after.data()});
    });
}

void FrameGeneration::CaptureHudless(vk::Image color) {
    const vk::Image scene_color{static_cast<VkImage>(scene.color.image)};
    if (!scene_captured || color != scene_color || hudless_ready) {
        return;
    }
    if (!In().hudless || In().hudless.image_ci.format != context_format ||
        In().hudless.image_ci.extent.width != context_w ||
        In().hudless.image_ci.extent.height != context_h) {
        WaitAsyncIdle();
        sync.Finish();
        In().hudless_view.reset();
        In().hudless = OwnedVmaImage(instance.GetDevice(), instance.GetAllocator());
        In().hudless.Create(
            Shared(UpscaleVk::MakeImageInfo2D(context_format, context_w, context_h, ColorUsage)));
        In().hudless_view = UpscaleVk::CreateUniqueView2D(
            instance.GetDevice(), vk::Image(In().hudless), context_format);
    }
    hudless_ready = true;
    sync.EndRendering();
    sync.Record([color, copy = vk::Image(In().hudless), w = scene.color.width,
                 h = scene.color.height](vk::CommandBuffer cmdbuf) {
        const auto all = vk::PipelineStageFlagBits2::eAllCommands;
        ImageBarrier(cmdbuf, color, all, vk::AccessFlagBits2::eMemoryWrite,
                     vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferRead);
        ImageBarrier(cmdbuf, copy, all, vk::AccessFlagBits2::eMemoryRead,
                     vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferWrite,
                     vk::ImageLayout::eUndefined);
        cmdbuf.copyImage(color, vk::ImageLayout::eGeneral, copy, vk::ImageLayout::eGeneral,
                         UpscaleVk::MakeCopy2D(w, h));
        ImageBarrier(cmdbuf, color, vk::PipelineStageFlagBits2::eCopy,
                     vk::AccessFlagBits2::eTransferRead, all,
                     vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite);
        ImageBarrier(cmdbuf, copy, vk::PipelineStageFlagBits2::eCopy,
                     vk::AccessFlagBits2::eTransferWrite, all, vk::AccessFlagBits2::eMemoryRead);
    });
}

FrameGeneration::Target& FrameGeneration::EnsureTarget(u32 index) {
    Target& target = targets[index];
    const auto color_fmt = static_cast<vk::Format>(scene.color.format);
    if (!target.image || target.format != color_fmt || target.width != scene.color.width ||
        target.height != scene.color.height) {
        WaitAsyncIdle();
        sync.Finish();
        const auto device = instance.GetDevice();
        target.view.reset();
        target.image = OwnedVmaImage(device, instance.GetAllocator());
        target.image.Create(Shared(UpscaleVk::MakeImageInfo2D(
            color_fmt, scene.color.width, scene.color.height, ColorUsage,
            vk::ImageCreateFlagBits::eMutableFormat | vk::ImageCreateFlagBits::eExtendedUsage)));
        target.view =
            UpscaleVk::CreateUniqueView2D(device, vk::Image(target.image), color_fmt);
        target.format = color_fmt;
        target.width = scene.color.width;
        target.height = scene.color.height;
    }
    return target;
}

vk::ImageView FrameGeneration::ColorView(vk::Image image, vk::Format format) {
    if (color_view && color_viewed == image && color_view_format == format) {
        return *color_view;
    }
    WaitAsyncIdle();
    sync.Finish();
    color_view = UpscaleVk::CreateUniqueView2D(instance.GetDevice(), image, format);
    color_viewed = image;
    color_view_format = format;
    return *color_view;
}

void FrameGeneration::Interpolate(vk::Image color, u64 display_id, bool hudless_disabled_toggle) {
    (void)display_id;
    const vk::Image scene_color{static_cast<VkImage>(scene.color.image)};
    if (!scene_captured || color != scene_color) {
        return;
    }
    const int provider = last_provider;
    if ((provider == BINE_FRAME_GEN_FSR3 && !context) ||
        (provider == BINE_FRAME_GEN_DLSS && !dlss_desc) ||
        (provider == BINE_FRAME_GEN_FSR_AMD && !amd->Ready())) {
        return;
    }
    scene_captured = false;
    const u32 count = provider == BINE_FRAME_GEN_DLSS ? std::min(WantedCount(), MaxGenerated)
                                                      : (Wanted() ? 1u : 0u);
    if (count == 0) {
        return;
    }
    const u64 id = scene_id;
    const bool reset = scene_reset;
    if (async && provider == BINE_FRAME_GEN_FSR3) {
        InterpolateAsync(color, id, reset, hudless_disabled_toggle);
        return;
    }
    {
        std::scoped_lock lock{targets_mutex};
        for (u32 i = 0; i < MaxGenerated; ++i) {
            Target& target = i < count ? EnsureTarget(i) : targets[i];
            target.ready = i < count && !reset;
            target.frame = id;
        }
    }
    const char* label = provider == BINE_FRAME_GEN_DLSS      ? "frame generation (DLSS)"
                        : provider == BINE_FRAME_GEN_FSR_AMD ? "frame generation (AMD's DLL)"
                                                             : "frame generation (FSR 3.1)";
    sync.ProfileMark(0xF6A0'0000ull ^ std::hash<std::string_view>{}(label), label);
    if (provider == BINE_FRAME_GEN_DLSS) {
        RecordDlss(color, id, reset, count, hudless_disabled_toggle);
    } else if (provider == BINE_FRAME_GEN_FSR_AMD) {
        RecordAmd(color, id, reset, hudless_disabled_toggle, targets[0]);
    } else {
        RecordFsr(color, id, reset, hudless_disabled_toggle, targets[0]);
    }
}

FrameGeneration::Job FrameGeneration::BuildFsr(vk::Image color, vk::Image motion, u64 id,
                                               bool reset, bool hudless_disabled, Target& target) {
    Job job{};
    auto& dispatch = job.dispatch;
    const auto color_fmt = static_cast<vk::Format>(scene.color.format);
    const auto depth_fmt = static_cast<vk::Format>(scene.depth.format);
    dispatch.structSize = sizeof(dispatch);
    dispatch.currentColor = Describe(color, color_fmt, scene.color.width, scene.color.height,
                                     ColorUsage | vk::ImageUsageFlagBits::eColorAttachment,
                                     vk::ImageAspectFlagBits::eColor,
                                     FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    if (hudless_ready && !hudless_disabled) {
        dispatch.hudlessColor =
            Describe(vk::Image(In().hudless), color_fmt, scene.color.width, scene.color.height,
                     ColorUsage, vk::ImageAspectFlagBits::eColor,
                     FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    } else {
        dispatch.hudlessColor.structSize = sizeof(dispatch.hudlessColor);
    }
    hudless_ready = false;
    dispatch.distortionField.structSize = sizeof(dispatch.distortionField);
    dispatch.output =
        Describe(vk::Image(target.image), color_fmt, scene.color.width, scene.color.height,
                 ColorUsage, vk::ImageAspectFlagBits::eColor,
                 FFX_VK_PORTABLE_RESOURCE_STATE_UNORDERED_ACCESS);
    dispatch.displaySize = {scene.color.width, scene.color.height};
    dispatch.interpolationRect = {0, 0, scene.color.width, scene.color.height};
    dispatch.frameTimeMilliseconds = scene.frame_ms;
    dispatch.cameraNear = scene.camera_near;
    dispatch.cameraFar = scene.camera_far;
    dispatch.cameraVerticalFovRadians = scene.vertical_fov;
    dispatch.viewSpaceToMeters = 1.0f;
    dispatch.minLuminance = 0.0f;
    dispatch.maxLuminance = 1.0f;
    dispatch.transferFunction = FFX_VK_PORTABLE_TRANSFER_FUNCTION_SRGB;
    dispatch.reset = reset ? VK_TRUE : VK_FALSE;
    dispatch.frameId = id;

    auto& prepare = job.prepare;
    prepare.structSize = sizeof(prepare);
    prepare.depth =
        Describe(vk::Image(In().depth_copy), depth_fmt, scene.render_width, scene.render_height,
                 vk::ImageUsageFlagBits::eSampled, vk::ImageAspectFlagBits::eDepth,
                 FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    prepare.motionVectors = Describe(
        motion, vk::Format::eR16G16Sfloat, scene.render_width, scene.render_height,
        vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled,
        vk::ImageAspectFlagBits::eColor, FFX_VK_PORTABLE_RESOURCE_STATE_GENERIC_READ);
    prepare.renderSize = {scene.render_width, scene.render_height};
    prepare.jitterOffset = {scene.jitter_x, scene.jitter_y};
    prepare.motionVectorScale = {1.0f, 1.0f};
    prepare.frameTimeMilliseconds = scene.frame_ms;
    prepare.cameraNear = scene.camera_near;
    prepare.cameraFar = scene.camera_far;
    prepare.cameraVerticalFovRadians = scene.vertical_fov;
    prepare.viewSpaceToMeters = 1.0f;
    prepare.minLuminance = 0.0f;
    prepare.maxLuminance = 1.0f;
    prepare.transferFunction = FFX_VK_PORTABLE_TRANSFER_FUNCTION_SRGB;
    prepare.cameraPosition = {scene.camera_position[0], scene.camera_position[1],
                              scene.camera_position[2]};
    prepare.cameraUp = {scene.camera_up[0], scene.camera_up[1], scene.camera_up[2]};
    prepare.cameraRight = {scene.camera_right[0], scene.camera_right[1], scene.camera_right[2]};
    prepare.cameraForward = {scene.camera_forward[0], scene.camera_forward[1],
                             scene.camera_forward[2]};
    prepare.reset = reset ? VK_TRUE : VK_FALSE;
    prepare.frameId = id;
    job.source = dispatch.hudlessColor.image != VK_NULL_HANDLE ? dispatch.hudlessColor
                                                               : dispatch.currentColor;
    job.color = color;
    job.out = vk::Image(target.image);
    job.width = target.width;
    job.height = target.height;
    return job;
}

void FrameGeneration::RecordJob(vk::CommandBuffer cmdbuf, Job& job) {
    const vk::Image color = job.color;
    const vk::Image out = job.out;
    const auto all = vk::PipelineStageFlagBits2::eAllCommands;
    ImageBarrier(cmdbuf, color, all, vk::AccessFlagBits2::eMemoryWrite,
                 vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    ImageBarrier(cmdbuf, out, all, vk::AccessFlagBits2::eMemoryRead,
                 vk::PipelineStageFlagBits2::eComputeShader,
                 vk::AccessFlagBits2::eShaderStorageWrite, vk::ImageLayout::eUndefined);
    job.prepare.commandBuffer = cmdbuf;
    job.dispatch.commandBuffer = cmdbuf;
    FgProfile::Begin(instance, cmdbuf);
    const auto prepared =
        ffxVkPortableFrameGenerationContextPrepare(context, &job.prepare, &job.source);
    const auto dispatched =
        prepared == FFX_VK_PORTABLE_OK
            ? ffxVkPortableFrameGenerationContextRecordDispatch(context, &job.dispatch)
            : prepared;
    FgProfile::End(cmdbuf);
    const bool ok = dispatched == FFX_VK_PORTABLE_OK;
    ImageBarrier(cmdbuf, color, vk::PipelineStageFlagBits2::eComputeShader,
                 vk::AccessFlagBits2::eShaderRead, all,
                 vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite);
    ImageBarrier(cmdbuf, out, vk::PipelineStageFlagBits2::eComputeShader,
                 vk::AccessFlagBits2::eShaderStorageWrite, all, vk::AccessFlagBits2::eMemoryRead);
    if (!ok) {
        CopyFrame(cmdbuf, color, out, job.width, job.height);
    }
}

void FrameGeneration::RecordFsr(vk::Image color, u64 id, bool reset, bool hudless_disabled,
                                Target& target) {
    const vk::Image motion{static_cast<VkImage>(scene.motion.image)};
    Job job = BuildFsr(color, motion, id, reset, hudless_disabled, target);
    sync.EndRendering();
    sync.Record([this, job](vk::CommandBuffer cmdbuf) mutable { RecordJob(cmdbuf, job); });
}

void FrameGeneration::InterpolateAsync(vk::Image color, u64 id, bool reset,
                                       bool hudless_disabled) {
    Inputs& in = In();
    const auto color_fmt = static_cast<vk::Format>(scene.color.format);
    const auto ensure = [&](OwnedVmaImage& image, vk::Format format, u32 w, u32 h,
                            vk::ImageUsageFlags usage) {
        if (image && image.image_ci.format == format && image.image_ci.extent.width == w &&
            image.image_ci.extent.height == h) {
            return;
        }
        WaitAsyncIdle();
        sync.Finish();
        image = OwnedVmaImage(instance.GetDevice(), instance.GetAllocator());
        image.Create(Shared(UpscaleVk::MakeImageInfo2D(format, w, h, usage)));
    };
    ensure(in.color_copy, color_fmt, scene.color.width, scene.color.height,
           ColorUsage | vk::ImageUsageFlagBits::eColorAttachment);
    ensure(in.motion_copy, vk::Format::eR16G16Sfloat, scene.render_width, scene.render_height,
           vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled |
               vk::ImageUsageFlagBits::eTransferDst);

    const u32 index = next_target++ % u32(targets.size());
    Target* target = &targets[index];
    if (!target->image || target->format != color_fmt || target->width != scene.color.width ||
        target->height != scene.color.height) {
        WaitAsyncIdle();
    }
    {
        std::scoped_lock lock{targets_mutex};
        target = &EnsureTarget(index);
    }
    Job job = BuildFsr(vk::Image(in.color_copy), vk::Image(in.motion_copy), id, reset,
                       hudless_disabled, *target);
    job.target = index;
    {
        std::scoped_lock lock{targets_mutex};
        job.wait_handed = target->handed;
    }
    const vk::Image src_motion{static_cast<VkImage>(scene.motion.image)};
    sync.EndRendering();
    sync.Record([color, motion = src_motion, color_copy = vk::Image(in.color_copy),
                 motion_copy = vk::Image(in.motion_copy), w = scene.color.width,
                 h = scene.color.height, rw = scene.render_width,
                 rh = scene.render_height](vk::CommandBuffer cmdbuf) {
        const auto all = vk::PipelineStageFlagBits2::eAllCommands;
        const auto copy = [&](vk::Image from, vk::Image to, u32 width, u32 height) {
            ImageBarrier(cmdbuf, from, all, vk::AccessFlagBits2::eMemoryWrite,
                         vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferRead);
            ImageBarrier(cmdbuf, to, all, vk::AccessFlagBits2::eNone,
                         vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferWrite,
                         vk::ImageLayout::eUndefined);
            cmdbuf.copyImage(from, vk::ImageLayout::eGeneral, to, vk::ImageLayout::eGeneral,
                             UpscaleVk::MakeCopy2D(width, height));
            ImageBarrier(cmdbuf, from, vk::PipelineStageFlagBits2::eCopy,
                         vk::AccessFlagBits2::eTransferRead, all,
                         vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite);
            ImageBarrier(cmdbuf, to, vk::PipelineStageFlagBits2::eCopy,
                         vk::AccessFlagBits2::eTransferWrite, all,
                         vk::AccessFlagBits2::eMemoryRead);
        };
        copy(color, color_copy, w, h);
        copy(motion, motion_copy, rw, rh);
    });
    job.graphics_tick = sync.Flush();
    {
        std::scoped_lock lock{job_mutex};
        job.value = ++compute_issued;
        in.compute_value = job.value;
        jobs.push_back(job);
    }
    job_cv.notify_all();
    {
        std::scoped_lock lock{targets_mutex};
        target->frame = id;
        target->compute_value = job.value;
        target->ready = !reset;
    }
}

void FrameGeneration::WorkerLoop(std::stop_token stop) {
    Common::SetCurrentThreadName("bine:FrameGen");
    const auto device = instance.GetDevice();
    const vk::Semaphore compute = *compute_semaphore;
    const vk::Semaphore graphics = sync.WorkSemaphore();
    while (true) {
        Job job;
        {
            std::unique_lock lock{job_mutex};
            worker_busy = false;
            job_cv.notify_all();
            if (!job_cv.wait(lock, stop, [this] { return !jobs.empty(); })) {
                return;
            }
            job = jobs.front();
            jobs.pop_front();
            worker_busy = true;
        }
        vk::Semaphore release_semaphore{};
        u64 release_value = 0;
        {
            std::unique_lock lock{targets_mutex};
            Target& target = targets[job.target];
            const auto given_back = [&] { return target.released >= job.wait_handed; };
            if (!given_back() &&
                !job_cv.wait_for(lock, stop, std::chrono::seconds(1), given_back)) {
                if (stop.stop_requested()) {
                    return;
                }
                target.released = job.wait_handed;
            }
            release_semaphore = target.release_semaphore;
            release_value = target.release_value;
        }
        const vk::CommandBuffer cmdbuf = compute_cmdbufs[job.value % compute_cmdbufs.size()];
        if (job.value > compute_cmdbufs.size()) {
            const u64 done = job.value - compute_cmdbufs.size();
            (void)device.waitSemaphores(
                {.semaphoreCount = 1, .pSemaphores = &compute, .pValues = &done}, UINT64_MAX);
        }
        Vulkan::Check(cmdbuf.reset());
        Vulkan::Check(cmdbuf.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit}));
        RecordJob(cmdbuf, job);
        Vulkan::Check(cmdbuf.end());
        sync.WaitSubmitted(job.graphics_tick);
        std::array<vk::SemaphoreSubmitInfo, 2> waits{{
            {.semaphore = graphics,
             .value = job.graphics_tick,
             .stageMask = vk::PipelineStageFlagBits2::eAllCommands},
            {.semaphore = release_semaphore,
             .value = release_value,
             .stageMask = vk::PipelineStageFlagBits2::eAllCommands},
        }};
        const vk::SemaphoreSubmitInfo signal{
            .semaphore = compute,
            .value = job.value,
            .stageMask = vk::PipelineStageFlagBits2::eAllCommands};
        const vk::CommandBufferSubmitInfo cmd_info{.commandBuffer = cmdbuf};
        const vk::SubmitInfo2 submit{
            .waitSemaphoreInfoCount = release_semaphore ? 2u : 1u,
            .pWaitSemaphoreInfos = waits.data(),
            .commandBufferInfoCount = 1,
            .pCommandBufferInfos = &cmd_info,
            .signalSemaphoreInfoCount = 1,
            .pSignalSemaphoreInfos = &signal,
        };
        {
            std::scoped_lock compute_lock{instance.AsyncComputeMutex()};
            sync.LockSubmit();
            struct UnlockGuard {
                const SyncBridge& s;
                ~UnlockGuard() { s.UnlockSubmit(); }
            } guard{sync};
            sync.RecordAsyncSubmit(graphics, job.graphics_tick, release_semaphore, release_value,
                                   compute, job.value);
            Vulkan::Check<"submit the frame generation">(
                instance.GetAsyncComputeQueue().submit2(submit));
        }
    }
}

void FrameGeneration::ReleaseOutput(u32 target, u64 frame, vk::Semaphore semaphore, u64 value) {
    {
        std::scoped_lock lock{targets_mutex};
        if (target >= targets.size()) {
            return;
        }
        Target& t = targets[target];
        t.released = std::max(t.released, frame);
        if (value != 0) {
            t.release_semaphore = semaphore;
            t.release_value = value;
        }
    }
    job_cv.notify_all();
}

void FrameGeneration::RecordDlss(vk::Image color, u64 id, bool reset, u32 count,
                                 bool hudless_disabled) {
    (void)id;
    const Dlss::FrameGenDesc desc = *dlss_desc;
    const bool create = dlss_create_pending;
    dlss_create_pending = false;
    const auto color_fmt = static_cast<vk::Format>(scene.color.format);
    const auto depth_fmt = static_cast<vk::Format>(scene.depth.format);
    const vk::ImageView color_view_handle = ColorView(color, color_fmt);
    static const bool hudless_wanted = !bb_env_off("BB_DLSSG_HUDLESS");
    const bool with_hudless =
        hudless_wanted && hudless_ready && In().hudless && !hudless_disabled;
    hudless_ready = false;
    const auto resource = [](vk::Image image, vk::ImageView view, vk::Format format,
                             vk::ImageAspectFlags aspect, u32 w, u32 h) {
        return Dlss::Resource{image, view, format, aspect, w, h};
    };
    const vk::Image motion_img{static_cast<VkImage>(scene.motion.image)};
    const vk::ImageView motion_view{static_cast<VkImageView>(scene.motion.view)};
    Dlss::FrameGenFrame frame{
        .backbuffer = resource(color, color_view_handle, color_fmt, vk::ImageAspectFlagBits::eColor,
                               scene.color.width, scene.color.height),
        .depth = resource(vk::Image(In().depth_copy), *In().depth_copy_view, depth_fmt,
                          vk::ImageAspectFlagBits::eDepth, scene.render_width, scene.render_height),
        .motion = resource(motion_img, motion_view, vk::Format::eR16G16Sfloat,
                           vk::ImageAspectFlagBits::eColor, scene.render_width,
                           scene.render_height),
        .output = {},
        .hudless = with_hudless
                       ? resource(vk::Image(In().hudless), *In().hudless_view, color_fmt,
                                  vk::ImageAspectFlagBits::eColor, scene.color.width,
                                  scene.color.height)
                       : Dlss::Resource{},
        .jitter_x = scene.jitter_x,
        .jitter_y = scene.jitter_y,
        .camera_near = scene.camera_near,
        .camera_far = scene.camera_far,
        .camera_fov = scene.vertical_fov,
        .camera_position = {scene.camera_position[0], scene.camera_position[1],
                            scene.camera_position[2]},
        .camera_up = {scene.camera_up[0], scene.camera_up[1], scene.camera_up[2]},
        .camera_right = {scene.camera_right[0], scene.camera_right[1], scene.camera_right[2]},
        .camera_forward = {scene.camera_forward[0], scene.camera_forward[1],
                           scene.camera_forward[2]},
        .depth_inverted = false,
        .has_matrices = scene.has_matrices != 0,
        .view_to_clip = {},
        .clip_to_prev_clip = {},
        .prev_clip_to_clip = {},
        .reset = reset,
        .count = count,
        .index = 1,
    };
    std::memcpy(frame.view_to_clip.data(), scene.view_to_clip, sizeof(scene.view_to_clip));
    std::memcpy(frame.clip_to_prev_clip.data(), scene.clip_to_prev_clip,
                sizeof(scene.clip_to_prev_clip));
    std::memcpy(frame.prev_clip_to_clip.data(), scene.prev_clip_to_clip,
                sizeof(scene.prev_clip_to_clip));

    std::array<Dlss::Resource, MaxGenerated> outputs{};
    for (u32 i = 0; i < count; ++i) {
        outputs[i] = resource(vk::Image(targets[i].image), *targets[i].view, color_fmt,
                              vk::ImageAspectFlagBits::eColor, scene.color.width,
                              scene.color.height);
    }
    const vk::Image hudless_image = with_hudless ? vk::Image(In().hudless) : vk::Image{};

    sync.EndRendering();
    sync.Record([this, desc, create, frame, outputs, count, color, hudless_image,
                 depth = vk::Image(In().depth_copy), motion = motion_img, w = scene.color.width,
                 h = scene.color.height](vk::CommandBuffer cmdbuf) mutable {
        const auto all = vk::PipelineStageFlagBits2::eAllCommands;
        const auto read = vk::AccessFlagBits2::eShaderRead;
        const auto compute = vk::PipelineStageFlagBits2::eComputeShader;
        ImageBarrier(cmdbuf, color, all, vk::AccessFlagBits2::eMemoryWrite, compute, read);
        if (hudless_image) {
            ImageBarrier(cmdbuf, hudless_image, all, vk::AccessFlagBits2::eMemoryWrite, compute,
                         read);
        }
        ImageBarrier(cmdbuf, depth, all, vk::AccessFlagBits2::eMemoryWrite, compute, read,
                     vk::ImageLayout::eGeneral, DepthRange);
        ImageBarrier(cmdbuf, motion, all, vk::AccessFlagBits2::eMemoryWrite, compute, read);
        static const bool prefill = !bb_env_off("BB_DLSSG_PREFILL");
        for (u32 i = 0; i < count; ++i) {
            if (prefill) {
                CopyFrame(cmdbuf, color, outputs[i].image, w, h);
                ImageBarrier(cmdbuf, outputs[i].image, all, vk::AccessFlagBits2::eMemoryRead,
                             compute, vk::AccessFlagBits2::eShaderStorageWrite);
            } else {
                ImageBarrier(cmdbuf, outputs[i].image, all, vk::AccessFlagBits2::eMemoryRead,
                             compute, vk::AccessFlagBits2::eShaderStorageWrite,
                             vk::ImageLayout::eUndefined);
            }
        }
        Dlss* dlss = Dlss::Get();
        bool ok = dlss != nullptr;
        if (ok && create) {
            ok = dlss->CreateFrameGen(cmdbuf, desc);
            if (!ok) {
                Fail(BINE_FRAME_GEN_DLSS, "DLSS Frame Generation could not be created");
            }
        }
        for (u32 index = 1; ok && index <= count; ++index) {
            frame.output = outputs[index - 1];
            frame.index = index;
            ok = dlss->EvaluateFrameGen(cmdbuf, frame);
            if (!ok) {
                Fail(BINE_FRAME_GEN_DLSS, "DLSS Frame Generation failed (see the log)");
            }
        }
        ImageBarrier(cmdbuf, color, compute, read, all,
                     vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite);
        if (hudless_image) {
            ImageBarrier(cmdbuf, hudless_image, compute, read, all,
                         vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite);
        }
        ImageBarrier(cmdbuf, depth, compute, read, all,
                     vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
                     vk::ImageLayout::eGeneral, DepthRange);
        ImageBarrier(cmdbuf, motion, compute, read, all,
                     vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite);
        for (u32 i = 0; i < count; ++i) {
            ImageBarrier(cmdbuf, outputs[i].image, compute,
                         vk::AccessFlagBits2::eShaderStorageWrite, all,
                         vk::AccessFlagBits2::eMemoryRead);
            if (!ok) {
                CopyFrame(cmdbuf, color, outputs[i].image, w, h);
            }
        }
    });
}

u32 FrameGeneration::TakeOutputs(u64 display_id, BineFrameGenOutputDesc* out_frames,
                                 u32 max_frames) {
    (void)display_id;
    if (!Wanted() || !out_frames || max_frames == 0) {
        return 0;
    }
    if (async && last_provider == BINE_FRAME_GEN_FSR3) {
        vk::ImageView view{};
        vk::Sampler sampler{};
        vk::ImageLayout layout = vk::ImageLayout::eShaderReadOnlyOptimal;
        {
            std::scoped_lock lut_lock{lut_mutex};
            if (lut_valid) {
                view = lut_view;
                sampler = lut_sampler;
                layout = lut_layout;
            }
        }
        std::scoped_lock lock{targets_mutex};
        Target* newest = nullptr;
        u32 index = 0;
        for (u32 i = 0; i < u32(targets.size()); ++i) {
            if (targets[i].ready && (!newest || targets[i].frame > newest->frame)) {
                newest = &targets[i];
                index = i;
            }
        }
        for (auto& t : targets) {
            t.ready = false;
        }
        if (!newest) {
            return 0;
        }
        newest->handed = newest->frame;
        bine_frame_gen_output_desc_init(&out_frames[0]);
        out_frames[0].image =
            reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(vk::Image(newest->image)));
        out_frames[0].view =
            reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(*newest->view));
        out_frames[0].wait_semaphore =
            reinterpret_cast<BineGpuVkSemaphore>(static_cast<VkSemaphore>(*compute_semaphore));
        out_frames[0].wait_value = newest->compute_value;
        out_frames[0].frame = newest->frame;
        out_frames[0].format = static_cast<u32>(newest->format);
        out_frames[0].width = newest->width;
        out_frames[0].height = newest->height;
        out_frames[0].target = index;
        out_frames[0].lut_view =
            reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(view));
        out_frames[0].lut_sampler =
            reinterpret_cast<BineGpuVkSampler>(static_cast<VkSampler>(sampler));
        out_frames[0].lut_layout = static_cast<int32_t>(layout);
        return 1;
    }
    std::scoped_lock lock{targets_mutex};
    u32 count = 0;
    const u32 cap = std::min(max_frames, MaxGenerated);
    for (u32 i = 0; i < cap; ++i) {
        Target& t = targets[i];
        if (!t.ready || t.frame != targets[0].frame) {
            break;
        }
        bine_frame_gen_output_desc_init(&out_frames[count]);
        out_frames[count].image =
            reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(vk::Image(t.image)));
        out_frames[count].view =
            reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(*t.view));
        out_frames[count].frame = t.frame;
        out_frames[count].format = static_cast<u32>(t.format);
        out_frames[count].width = t.width;
        out_frames[count].height = t.height;
        ++count;
        t.ready = false;
    }
    return count;
}

void FrameGeneration::NoteDisplayLut(vk::ImageView view, vk::Sampler sampler,
                                     vk::ImageLayout layout) {
    std::scoped_lock lock{lut_mutex};
    lut_view = view;
    lut_sampler = sampler;
    lut_layout = layout;
    lut_valid = bool(view) && bool(sampler);
}

void FrameGeneration::ApplyDisplayLut(const BineFrameGenOutputDesc& output) {
    static const bool off = bb_env_off("BB_FG_LUT");
    if (off) {
        return;
    }
    vk::ImageView view{};
    vk::Sampler sampler{};
    vk::ImageLayout layout{};
    {
        std::scoped_lock lock{lut_mutex};
        if (!lut_valid) {
            return;
        }
        view = lut_view;
        sampler = lut_sampler;
        layout = lut_layout;
    }
    const vk::Image out_img{static_cast<VkImage>(output.image)};
    const vk::ImageView out_view{static_cast<VkImageView>(output.view)};
    if (!view || !sampler || !out_view || !out_img || !EnsureLutPipeline()) {
        return;
    }
    sync.Record([this, out_img, out_view, view, sampler, layout, w = output.width,
                 h = output.height](vk::CommandBuffer cmdbuf) {
        RecordLut(cmdbuf, out_img, out_view, w, h, view, sampler, layout);
    });
}

void FrameGeneration::RecordDisplayLut(vk::CommandBuffer cmdbuf,
                                       const BineFrameGenOutputDesc& output) {
    static const bool off = bb_env_off("BB_FG_LUT");
    const vk::Image out_img{static_cast<VkImage>(output.image)};
    const vk::ImageView out_view{static_cast<VkImageView>(output.view)};
    const vk::ImageView view{static_cast<VkImageView>(output.lut_view)};
    const vk::Sampler sampler{static_cast<VkSampler>(output.lut_sampler)};
    if (off || !cmdbuf || !view || !sampler || !out_view || !out_img || !EnsureLutPipeline()) {
        return;
    }
    RecordLut(cmdbuf, out_img, out_view, output.width, output.height, view, sampler,
              static_cast<vk::ImageLayout>(output.lut_layout));
}

bool FrameGeneration::EnsureLutPipeline() {
    static std::mutex pipe_mutex;
    std::scoped_lock lock{pipe_mutex};
    if (lut_pipeline) {
        return true;
    }
    const auto device = instance.GetDevice();
    const std::array<vk::DescriptorSetLayoutBinding, 3> bindings = {
        UpscaleVk::ComputeBinding(0, vk::DescriptorType::eStorageImage),
        UpscaleVk::ComputeBinding(1, vk::DescriptorType::eSampledImage),
        UpscaleVk::ComputeBinding(2, vk::DescriptorType::eSampler),
    };
    lut_desc_layout = UpscaleVk::CreatePushComputeSetLayout(device, bindings);
    lut_pipeline_layout = UpscaleVk::CreateComputePushLayout(device, *lut_desc_layout, 0U);
    lut_pipeline =
        UpscaleVk::CreateComputePipelineFromWords(device, *lut_pipeline_layout, FG_DISPLAY_LUT_COMP);
    return bool(lut_pipeline);
}

void FrameGeneration::RecordLut(vk::CommandBuffer cmdbuf, vk::Image image, vk::ImageView target,
                                u32 w, u32 h, vk::ImageView view, vk::Sampler sampler,
                                vk::ImageLayout layout) {
    constexpr auto all = vk::PipelineStageFlagBits2::eAllCommands;
    constexpr auto cs = vk::PipelineStageFlagBits2::eComputeShader;
    constexpr auto gen = vk::ImageLayout::eGeneral;
    UpscaleVk::BarrierImage2(cmdbuf, image, vk::ImageAspectFlagBits::eColor, gen, all,
                             vk::AccessFlagBits2::eMemoryWrite, gen, cs,
                             vk::AccessFlagBits2::eShaderStorageRead |
                                 vk::AccessFlagBits2::eShaderStorageWrite);
    const auto frame_info = UpscaleVk::DescriptorView(target, gen);
    const auto lut_info = UpscaleVk::DescriptorView(view, layout);
    const auto sampler_info =
        UpscaleVk::DescriptorView(vk::ImageView{}, vk::ImageLayout::eUndefined, sampler);
    const std::array<vk::WriteDescriptorSet, 3> writes = {
        UpscaleVk::ImageWrite(0, vk::DescriptorType::eStorageImage, &frame_info),
        UpscaleVk::ImageWrite(1, vk::DescriptorType::eSampledImage, &lut_info),
        UpscaleVk::ImageWrite(2, vk::DescriptorType::eSampler, &sampler_info),
    };
    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *lut_pipeline);
    cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *lut_pipeline_layout, 0, writes);
    cmdbuf.dispatch((w + 7) / 8, (h + 7) / 8, 1);
    UpscaleVk::BarrierImage2(cmdbuf, image, vk::ImageAspectFlagBits::eColor, gen, cs,
                             vk::AccessFlagBits2::eShaderStorageWrite, gen, all,
                             vk::AccessFlagBits2::eMemoryRead);
}

} // namespace BineCore::Upscale
