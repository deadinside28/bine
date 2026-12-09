// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "upscale/vk_vbao.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <span>
#include <utility>

#include "bbgpu/shaders/vbao_blur_comp.h"
#include "bbgpu/shaders/vbao_blur_rgba_comp.h"
#include "bbgpu/shaders/vbao_comp.h"
#include "bbgpu/shaders/vbao_view_comp.h"
#include "shim/bb_env.h"
#include "upscale/upscale_vk_helpers.h"

namespace BineCore::Upscale {

namespace {

struct PushConstants {
    std::array<std::array<float, 4>, 3> view_rows;
    std::array<float, 4> proj;
    std::array<float, 2> size;
    std::array<float, 2> normal_scale;
    float depth_scale;
    float radius;
    float thickness;
    float intensity;
    float max_radius_px;
    u32 frame;
    u32 normal_mode;
};

struct BlurConstants {
    std::array<float, 2> size;
    s32 radius;
    float tolerance;
    float normal_power;
};

[[nodiscard]] std::array<vk::DescriptorSetLayoutBinding, 3> MakeVbaoLayoutBindings() {
    return {
        UpscaleVk::ComputeBinding(0u, vk::DescriptorType::eSampledImage),
        UpscaleVk::ComputeBinding(1u, vk::DescriptorType::eStorageImage),
        UpscaleVk::ComputeBinding(2u, vk::DescriptorType::eSampledImage),
    };
}

} // namespace

Vbao::Vbao(const Vulkan::Instance& instance_, const SyncBridge& sync_)
    : instance{instance_}, sync{sync_} {
    const auto device = instance.GetDevice();
    const auto layout_bindings = MakeVbaoLayoutBindings();
    desc_layout = UpscaleVk::CreatePushComputeSetLayout(device, layout_bindings);
    pipeline_layout =
        UpscaleVk::CreateComputePushLayout(device, *desc_layout, sizeof(PushConstants));
    const std::array<std::pair<vk::UniquePipeline*, std::span<const u32>>, 4> stages{{
        {&pipeline, VBAO_COMP},
        {&blur_pipeline, VBAO_BLUR_COMP},
        {&blur_rgba_pipeline, VBAO_BLUR_RGBA_COMP},
        {&view_pipeline, VBAO_VIEW_COMP},
    }};
    for (const auto& [dst, words] : stages) {
        *dst = UpscaleVk::CreateComputePipelineFromWords(device, *pipeline_layout, words);
    }
}

Vbao::~Vbao() = default;

void Vbao::RecordAoPass(const BineVbaoAoPassDesc& desc) {
    const vk::Image depth_img{static_cast<VkImage>(desc.depth.image)};
    const vk::Image ao_img{static_cast<VkImage>(desc.ao_target.image)};
    if (!depth_img || !ao_img || desc.proj[0] == 0.0f || desc.proj[1] == 0.0f) {
        return;
    }
    const auto depth_format = static_cast<vk::Format>(desc.depth.format);
    const auto ao_format = static_cast<vk::Format>(desc.ao_target.format);
    const bool half = ao_format == vk::Format::eR8G8B8A8Unorm;
    const u32 scale = half ? 2u : 1u;

    if ((depth_format != vk::Format::eD32Sfloat && depth_format != vk::Format::eD32SfloatS8Uint) ||
        (ao_format != vk::Format::eR8Unorm && !half) || desc.ao_target.width == 0 ||
        desc.ao_target.height == 0) {
        return;
    }

    const u32 width = desc.render_width
                          ? std::min((desc.render_width + scale - 1) / scale, desc.ao_target.width)
                          : desc.ao_target.width;
    const u32 height =
        desc.render_height
            ? std::min((desc.render_height + scale - 1) / scale, desc.ao_target.height)
            : desc.ao_target.height;

    static const bool env_has_radius = bb_env("BB_VBAO_RADIUS") != nullptr;
    static const float env_radius = float(bb_env_float("BB_VBAO_RADIUS", 1.5f));
    static const bool env_has_thickness = bb_env("BB_VBAO_THICKNESS") != nullptr;
    static const float env_thickness = float(bb_env_float("BB_VBAO_THICKNESS", 0.4f));
    static const bool env_has_power = bb_env("BB_VBAO_POWER") != nullptr;
    static const float env_power = float(bb_env_float("BB_VBAO_POWER", 1.5f));
    static const bool use_normals = bb_env_float("BB_VBAO_NORMALS", 1.0f) != 0.0f;

    const bool has_normals = use_normals && desc.has_normals != 0 && desc.normals.image != nullptr &&
                             desc.normals.width > 0 && desc.normals.height > 0;
    const vk::Image normals_img{static_cast<VkImage>(desc.normals.image)};
    const auto normals_format = static_cast<vk::Format>(desc.normals.format);

    const PushConstants push{
        .view_rows = {{{desc.view[0], desc.view[1], desc.view[2], 0.0f},
                       {desc.view[4], desc.view[5], desc.view[6], 0.0f},
                       {desc.view[8], desc.view[9], desc.view[10], 0.0f}}},
        .proj = {desc.proj[0], desc.proj[1], desc.proj[2], desc.proj[3]},
        .size = {float(width), float(height)},
        .normal_scale = {has_normals ? float(desc.normals.width) / float(desc.ao_target.width)
                                     : 1.0f,
                         has_normals ? float(desc.normals.height) / float(desc.ao_target.height)
                                     : 1.0f},
        .depth_scale = float(scale),
        .radius = env_has_radius ? env_radius : desc.radius,
        .thickness = env_has_thickness ? env_thickness : desc.thickness,
        .intensity = env_has_power ? env_power : desc.power,
        .max_radius_px = 0.1f * float(height),
        .frame = desc.temporal ? ++frame : 0u,
        .normal_mode = has_normals ? 1u : 0u,
    };

    const auto device = instance.GetDevice();
    if (!raw_image || raw_width != desc.ao_target.width || raw_height != desc.ao_target.height) {
        sync.Finish();
        raw_view.reset();
        raw_width = desc.ao_target.width;
        raw_height = desc.ao_target.height;
        raw_image = UpscaleVk::MakeOwnedImage2D(
            device, instance.GetAllocator(), vk::Format::eR16G16B16A16Sfloat, raw_width, raw_height,
            vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled);
        raw_view = UpscaleVk::CreateUniqueView2D(device, vk::Image(raw_image),
                                                 vk::Format::eR16G16B16A16Sfloat);
    }

    static const bool env_has_blur = bb_env("BB_VBAO_BLUR") != nullptr;
    static const s32 env_blur = s32(bb_env_float("BB_VBAO_BLUR", 2.0f));
    static const bool env_has_blur_depth = bb_env("BB_VBAO_BLUR_DEPTH") != nullptr;
    static const float env_blur_depth = float(bb_env_float("BB_VBAO_BLUR_DEPTH", 0.05f));
    static const bool env_has_blur_normal = bb_env("BB_VBAO_BLUR_NORMAL") != nullptr;
    static const float env_blur_normal = float(bb_env_float("BB_VBAO_BLUR_NORMAL", 8.0f));

    const BlurConstants blur_push{
        .size = push.size,
        .radius = std::clamp<s32>(env_has_blur ? env_blur : desc.blur_taps, 0, 4),
        .tolerance = env_has_blur_depth ? env_blur_depth : desc.blur_depth,
        .normal_power = env_has_blur_normal ? env_blur_normal : desc.blur_normal,
    };

    const bool own_depth_view = desc.depth.view == nullptr;
    const bool own_ao_view = desc.ao_target.view == nullptr;
    const bool own_normal_view = !has_normals || desc.normals.view == nullptr;

    const vk::ImageView depth_view =
        own_depth_view
            ? UpscaleVk::CreateRawView2D(device, depth_img, depth_format,
                                         vk::ImageAspectFlagBits::eDepth)
            : vk::ImageView{static_cast<VkImageView>(desc.depth.view)};
    const vk::ImageView ao_view =
        own_ao_view ? UpscaleVk::CreateRawView2D(device, ao_img, ao_format)
                    : vk::ImageView{static_cast<VkImageView>(desc.ao_target.view)};
    const vk::ImageView normal_view =
        own_normal_view
            ? UpscaleVk::CreateRawView2D(
                  device, has_normals ? normals_img : depth_img,
                  has_normals ? normals_format : depth_format,
                  has_normals ? vk::ImageAspectFlagBits::eColor : vk::ImageAspectFlagBits::eDepth)
            : vk::ImageView{static_cast<VkImageView>(desc.normals.view)};

    sync.RecordCrumb("vbao",
                     [push, blur_push, depth_view, ao_view, normal_view,
                      raw = vk::Image(raw_image), raw_view = *raw_view, pipeline = *pipeline,
                      blur_pipeline = half ? *blur_rgba_pipeline : *blur_pipeline,
                      layout = *pipeline_layout](vk::CommandBuffer cmdbuf) {
        const auto push_images = [&](vk::ImageView sampled, vk::ImageView storage,
                                     vk::ImageView extra = {}) {
            const std::array<vk::DescriptorImageInfo, 3> infos = {
                UpscaleVk::DescriptorView(sampled, vk::ImageLayout::eGeneral),
                UpscaleVk::DescriptorView(storage, vk::ImageLayout::eGeneral),
                UpscaleVk::DescriptorView(extra, vk::ImageLayout::eGeneral),
            };
            const std::array<vk::WriteDescriptorSet, 3> writes = {
                UpscaleVk::ImageWrite(0, vk::DescriptorType::eSampledImage, &infos[0]),
                UpscaleVk::ImageWrite(1, vk::DescriptorType::eStorageImage, &infos[1]),
                UpscaleVk::ImageWrite(2, vk::DescriptorType::eSampledImage, &infos[2]),
            };
            cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, layout, 0,
                                        std::span(writes.data(), extra ? 3 : 2));
        };
        const u32 groups_x = (u32(push.size[0]) + 7) / 8;
        const u32 groups_y = (u32(push.size[1]) + 7) / 8;
        constexpr auto cs = vk::PipelineStageFlagBits2::eComputeShader;
        UpscaleVk::BarrierImage2(cmdbuf, raw, vk::ImageAspectFlagBits::eColor,
                                 vk::ImageLayout::eUndefined, cs, vk::AccessFlagBits2::eShaderRead,
                                 vk::ImageLayout::eGeneral, cs, vk::AccessFlagBits2::eShaderWrite);
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        push_images(depth_view, raw_view, normal_view);
        cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
        cmdbuf.dispatch(groups_x, groups_y, 1);

        UpscaleVk::BarrierImage2(cmdbuf, raw, vk::ImageAspectFlagBits::eColor,
                                 vk::ImageLayout::eGeneral, cs, vk::AccessFlagBits2::eShaderWrite,
                                 vk::ImageLayout::eGeneral, cs, vk::AccessFlagBits2::eShaderRead);
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, blur_pipeline);
        push_images(raw_view, ao_view);
        cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(blur_push),
                             &blur_push);
        cmdbuf.dispatch(groups_x, groups_y, 1);
    });

    if (own_depth_view || own_ao_view || own_normal_view) {
        sync.DeferOperation([device, depth_view, ao_view, normal_view, own_depth_view, own_ao_view,
                             own_normal_view] {
            if (own_depth_view) device.destroyImageView(depth_view);
            if (own_ao_view) device.destroyImageView(ao_view);
            if (own_normal_view) device.destroyImageView(normal_view);
        });
    }
}

void Vbao::RecordDebugView(const BineVbaoDebugViewDesc& desc) {
    const vk::Image ao_img{static_cast<VkImage>(desc.ao_target.image)};
    const vk::Image out_img{static_cast<VkImage>(desc.output.image)};
    const auto ao_format = static_cast<vk::Format>(desc.ao_target.format);
    if (!ao_img || !out_img || desc.output.width == 0 || desc.output.height == 0 ||
        (ao_format != vk::Format::eR8Unorm && ao_format != vk::Format::eR8G8B8A8Unorm)) {
        return;
    }

    const struct {
        std::array<float, 2> frame_size;
        std::array<float, 2> ao_size;
    } push{
        .frame_size = {float(desc.output.width), float(desc.output.height)},
        .ao_size = {float(desc.ao_width ? desc.ao_width : desc.ao_target.width),
                    float(desc.ao_height ? desc.ao_height : desc.ao_target.height)},
    };

    const auto device = instance.GetDevice();
    const bool own_ao_view = desc.ao_target.view == nullptr;
    const bool own_color_view = desc.output.view == nullptr;
    const vk::ImageView ao_view =
        own_ao_view ? UpscaleVk::CreateRawView2D(device, ao_img, ao_format)
                    : vk::ImageView{static_cast<VkImageView>(desc.ao_target.view)};
    const vk::ImageView color_view =
        own_color_view ? UpscaleVk::CreateRawView2D(device, out_img, vk::Format::eR8G8B8A8Unorm)
                       : vk::ImageView{static_cast<VkImageView>(desc.output.view)};

    const bool own_barriers = desc.own_barriers != 0;
    sync.RecordCrumb("vbao view",
                     [push, ao_view, color_view, out_img, own_barriers, pipeline = *view_pipeline,
                      layout = *pipeline_layout](vk::CommandBuffer cmdbuf) {
        constexpr auto cs = vk::PipelineStageFlagBits2::eComputeShader;
        constexpr auto all = vk::PipelineStageFlagBits2::eAllCommands;
        constexpr auto rw = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
        if (own_barriers) {
            UpscaleVk::BarrierImage2(cmdbuf, out_img, vk::ImageAspectFlagBits::eColor,
                                     vk::ImageLayout::eGeneral, all,
                                     vk::AccessFlagBits2::eMemoryWrite, vk::ImageLayout::eGeneral,
                                     cs, vk::AccessFlagBits2::eShaderWrite);
        }
        const std::array<vk::DescriptorImageInfo, 2> desc_imgs = {
            UpscaleVk::DescriptorView(ao_view, vk::ImageLayout::eGeneral),
            UpscaleVk::DescriptorView(color_view, vk::ImageLayout::eGeneral),
        };
        const std::array<vk::WriteDescriptorSet, 2> desc_writes = {
            UpscaleVk::ImageWrite(0, vk::DescriptorType::eSampledImage, &desc_imgs[0]),
            UpscaleVk::ImageWrite(1, vk::DescriptorType::eStorageImage, &desc_imgs[1]),
        };
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, layout, 0, desc_writes);
        cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
        cmdbuf.dispatch((u32(push.frame_size[0]) + 7) / 8, (u32(push.frame_size[1]) + 7) / 8, 1);
        if (own_barriers) {
            UpscaleVk::BarrierImage2(cmdbuf, out_img, vk::ImageAspectFlagBits::eColor,
                                     vk::ImageLayout::eGeneral, cs,
                                     vk::AccessFlagBits2::eShaderWrite, vk::ImageLayout::eGeneral,
                                     all, rw);
        }
    });

    if (own_ao_view || own_color_view) {
        sync.DeferOperation([device, ao_view, color_view, own_ao_view, own_color_view] {
            if (own_ao_view) device.destroyImageView(ao_view);
            if (own_color_view) device.destroyImageView(color_view);
        });
    }
}

} // namespace BineCore::Upscale
