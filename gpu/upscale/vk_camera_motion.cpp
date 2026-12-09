// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "upscale/vk_camera_motion.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <span>

#include <vk_mem_alloc.h>

#include "bbgpu/shaders/camera_motion_comp.h"
#include "bbgpu/shaders/camera_motion_debug_comp.h"
#include "shim/bb_env.h"
#include "upscale/camera_matrices.h"
#include "upscale/upscale_vk_helpers.h"

namespace BineCore::Upscale {

namespace {

struct PushConstants {
    std::array<float, 12> reproject;
    std::array<float, 4> proj;
    std::array<float, 4> prev_proj;
    std::array<float, 2> size;
    std::array<float, 2> jitter;
    std::array<float, 2> previous_jitter;
    u32 mode;
    u32 pad = 0;
};

std::array<float, 12> Multiply(const float a[12], const float b[12]) {
    CameraMatrices::Affine aa{};
    CameraMatrices::Affine bb{};
    std::memcpy(aa.data(), a, sizeof(aa));
    std::memcpy(bb.data(), b, sizeof(bb));
    return CameraMatrices::MultiplyAffine(aa, bb);
}

} // namespace

CameraMotion::CameraMotion(const Vulkan::Instance& instance_, const SyncBridge& sync_)
    : instance{instance_}, sync{sync_} {
    debug_overlay = bb_env_on("BB_DEBUG_MOTION");
    const char* upscaler = bb_env("BB_UPSCALER");
    for_upscaler = !(upscaler && std::strcmp(upscaler, "none") == 0);
    const auto device = instance.GetDevice();
    const auto make_compute_pair =
        [&](std::span<const vk::DescriptorSetLayoutBinding> set_bindings,
            std::span<const u32> spv_words, vk::UniqueDescriptorSetLayout& out_dsl,
            vk::UniquePipelineLayout& out_pl, vk::UniquePipeline& out_pipe) {
            out_dsl = UpscaleVk::CreatePushComputeSetLayout(device, set_bindings);
            out_pl = UpscaleVk::CreateComputePushLayout(device, *out_dsl, sizeof(PushConstants));
            out_pipe = UpscaleVk::CreateComputePipelineFromWords(device, *out_pl, spv_words);
        };
    if (for_upscaler) {
        const std::array<vk::DescriptorSetLayoutBinding, 3> motion_bindings = {
            UpscaleVk::ComputeBinding(0, vk::DescriptorType::eSampledImage),
            UpscaleVk::ComputeBinding(1, vk::DescriptorType::eStorageImage),
            UpscaleVk::ComputeBinding(2, vk::DescriptorType::eSampledImage),
        };
        make_compute_pair(motion_bindings, CAMERA_MOTION_COMP, motion_desc_layout,
                          motion_pipeline_layout, motion_pipeline);
    }
    if (!debug_overlay) {
        return;
    }
    const std::array<vk::DescriptorSetLayoutBinding, 4> bindings = {
        UpscaleVk::ComputeBinding(0, vk::DescriptorType::eSampledImage),
        UpscaleVk::ComputeBinding(1, vk::DescriptorType::eStorageImage),
        UpscaleVk::ComputeBinding(2, vk::DescriptorType::eStorageBuffer),
        UpscaleVk::ComputeBinding(3, vk::DescriptorType::eStorageBuffer),
    };
    make_compute_pair(bindings, CAMERA_MOTION_DEBUG_COMP, desc_layout, pipeline_layout,
                      overlay_pipeline);
    for (auto& frame : frames) {
        frame = UpscaleVk::AllocBuffer(instance.GetAllocator(), 3840ull * 2160ull * 4ull,
                                       vk::BufferUsageFlagBits::eStorageBuffer, {},
                                       VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    }
    std::printf("GPU: camera motion debug overlay on\n");
}

CameraMotion::~CameraMotion() = default;

void CameraMotion::RecordMotion(const BineCameraMotionRecordDesc& record_desc,
                                const BineCameraPoseDesc& current_pose,
                                const BineCameraPoseDesc& previous_pose, const float jitter[2],
                                const float prev_jitter[2]) {
    if (!motion_pipeline) {
        return;
    }
    const vk::ImageView depth_view{static_cast<VkImageView>(record_desc.depth_view)};
    const vk::ImageView motion_view{static_cast<VkImageView>(record_desc.motion_view)};
    if (!depth_view || !motion_view || record_desc.width == 0 || record_desc.height == 0) {
        return;
    }
    const vk::ImageView raw_object{static_cast<VkImageView>(record_desc.object_motion_view)};
    const vk::ImageView object_view = raw_object ? raw_object : depth_view;
    const float j0 = jitter ? jitter[0] : 0.0f;
    const float j1 = jitter ? jitter[1] : 0.0f;
    const float pj0 = prev_jitter ? prev_jitter[0] : 0.0f;
    const float pj1 = prev_jitter ? prev_jitter[1] : 0.0f;

    const PushConstants push{
        .reproject = Multiply(previous_pose.view, current_pose.inv_view),
        .proj = {current_pose.proj[0], current_pose.proj[1], current_pose.proj[2],
                 current_pose.proj[3]},
        .prev_proj = {previous_pose.proj[0], previous_pose.proj[1], previous_pose.proj[2],
                      previous_pose.proj[3]},
        .size = {float(record_desc.width), float(record_desc.height)},
        .jitter = {j0, j1},
        .previous_jitter = {pj0, pj1},
        .mode = (record_desc.object_valid != 0 && raw_object) ? 1u : 0u,
    };

    const u32 width = record_desc.width;
    const u32 height = record_desc.height;
    sync.RecordCrumb("camera motion",
                     [push, depth_view, motion_view, object_view, width, height,
                      pipeline = *motion_pipeline,
                      layout = *motion_pipeline_layout](vk::CommandBuffer cmdbuf) {
        const std::array<vk::DescriptorImageInfo, 3> img_descs = {
            UpscaleVk::DescriptorView(depth_view, vk::ImageLayout::eGeneral),
            UpscaleVk::DescriptorView(motion_view, vk::ImageLayout::eGeneral),
            UpscaleVk::DescriptorView(object_view, vk::ImageLayout::eGeneral),
        };
        const std::array<vk::WriteDescriptorSet, 3> writes = {
            UpscaleVk::ImageWrite(0, vk::DescriptorType::eSampledImage, &img_descs[0]),
            UpscaleVk::ImageWrite(1, vk::DescriptorType::eStorageImage, &img_descs[1]),
            UpscaleVk::ImageWrite(2, vk::DescriptorType::eSampledImage, &img_descs[2]),
        };
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, layout, 0, writes);
        cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
        cmdbuf.dispatch((width + 7) / 8, (height + 7) / 8, 1);
    });
}

void CameraMotion::RecordOverlay(const BineCameraOverlayDesc& overlay,
                                 const BineCameraPoseDesc& current_pose,
                                 const BineCameraPoseDesc& previous_pose, const float jitter[2],
                                 const float prev_jitter[2]) {
    if (!debug_overlay || !overlay_pipeline || !frames[0] || !frames[1]) {
        return;
    }
    const vk::Image depth_img{static_cast<VkImage>(overlay.depth_image)};
    const vk::Image color_img{static_cast<VkImage>(overlay.color_image)};
    const auto depth_format = static_cast<vk::Format>(overlay.depth_format);
    const auto color_format = static_cast<vk::Format>(overlay.color_format);
    if (!depth_img || !color_img || overlay.width == 0 || overlay.height == 0 ||
        (depth_format != vk::Format::eD32Sfloat && depth_format != vk::Format::eD32SfloatS8Uint) ||
        color_format != vk::Format::eR8G8B8A8Unorm) {
        return;
    }

    const auto device = instance.GetDevice();
    const auto depth_view = UpscaleVk::CreateRawView2D(device, depth_img, depth_format,
                                                       vk::ImageAspectFlagBits::eDepth);
    const auto color_view =
        UpscaleVk::CreateRawView2D(device, color_img, vk::Format::eR8G8B8A8Unorm);

    const float j0 = jitter ? jitter[0] : 0.0f;
    const float j1 = jitter ? jitter[1] : 0.0f;
    const float pj0 = prev_jitter ? prev_jitter[0] : 0.0f;
    const float pj1 = prev_jitter ? prev_jitter[1] : 0.0f;

    const PushConstants push{
        .reproject = Multiply(previous_pose.view, current_pose.inv_view),
        .proj = {current_pose.proj[0], current_pose.proj[1], current_pose.proj[2],
                 current_pose.proj[3]},
        .prev_proj = {previous_pose.proj[0], previous_pose.proj[1], previous_pose.proj[2],
                      previous_pose.proj[3]},
        .size = {float(overlay.width), float(overlay.height)},
        .jitter = {j0, j1},
        .previous_jitter = {pj0, pj1},
        .mode = overlay.mode,
    };

    const auto& prev_frame = frames[frame_index ^ 1];
    const auto& next_frame = frames[frame_index];
    frame_index ^= 1;
    const vk::Buffer prev_buf = prev_frame.handle;
    const vk::DeviceSize prev_sz = prev_frame.SizeBytes();
    const vk::Buffer next_buf = next_frame.handle;
    const vk::DeviceSize next_sz = next_frame.SizeBytes();
    const u32 w = overlay.width;
    const u32 h = overlay.height;

    sync.RecordCrumb("motion overlay",
                     [push, depth_view, color_view, prev_buf, prev_sz, next_buf, next_sz, w, h,
                      pipeline = *overlay_pipeline,
                      layout = *pipeline_layout](vk::CommandBuffer cmdbuf) {
        const auto depth_info = UpscaleVk::DescriptorView(depth_view, vk::ImageLayout::eGeneral);
        const auto color_info = UpscaleVk::DescriptorView(color_view, vk::ImageLayout::eGeneral);
        const vk::DescriptorBufferInfo prev_info{prev_buf, 0, prev_sz};
        const vk::DescriptorBufferInfo next_info{next_buf, 0, next_sz};
        const std::array<vk::WriteDescriptorSet, 4> writes = {
            UpscaleVk::ImageWrite(0, vk::DescriptorType::eSampledImage, &depth_info),
            UpscaleVk::ImageWrite(1, vk::DescriptorType::eStorageImage, &color_info),
            UpscaleVk::BufferWrite(2, vk::DescriptorType::eStorageBuffer, &prev_info),
            UpscaleVk::BufferWrite(3, vk::DescriptorType::eStorageBuffer, &next_info),
        };
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, layout, 0, writes);
        cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
        UpscaleVk::BarrierMemory2(
            cmdbuf, vk::PipelineStageFlagBits2::eComputeShader,
            vk::AccessFlagBits2::eShaderWrite, vk::PipelineStageFlagBits2::eComputeShader,
            vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
        cmdbuf.dispatch((w + 7) / 8, (h + 7) / 8, 1);
    });

    sync.DeferOperation([device, depth_view, color_view] {
        device.destroyImageView(depth_view);
        device.destroyImageView(color_view);
    });
}

} // namespace BineCore::Upscale
