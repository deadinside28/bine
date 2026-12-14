// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "upscale/vk_scene_resolution.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <vk_mem_alloc.h>

#include "bbgpu/shaders/depth_resample_frag.h"
#include "bbgpu/shaders/depth_stencil_bits_frag.h"
#include "bbgpu/shaders/depth_stencil_resample_frag.h"
#include "bbgpu/shaders/fullscreen_vert.h"
#include "shim/bb_env.h"
#include "upscale/upscale_vk_helpers.h"

namespace BineCore::Upscale {

SceneTargets::SceneTargets(const Vulkan::Instance& instance_, const SyncBridge& sync_)
    : instance{instance_}, sync{sync_} {
    force_stencil_bits = bb_env_on("BB_SCENE_STENCIL_BITS");
    stencil_zero = !force_stencil_bits && !instance.IsShaderStencilExportSupported() &&
                   !bb_env_off("BB_SCENE_STENCIL_ZERO");
    CreateResampleResources();
}

SceneTargets::~SceneTargets() {
    sync.Finish();
    entries.clear();
    depth_copy_buffer.Destroy();
}

SceneTargets::Entry::~Entry() {
    if (sync_ref) {
        for (const auto& [info, view] : views) {
            if (view) {
                sync_ref->ReleaseExternalView(*view);
            }
        }
    }
}

vk::FormatFeatureFlags SceneTargets::Features(vk::Format format) const {
    const auto index = u32(format);
    if (index < format_table.size() && format_known[index]) {
        return format_table[index];
    }
    if (index >= format_table.size()) {
        if (const auto it = format_features.find(format); it != format_features.end()) {
            return it->second;
        }
    }
    const auto features =
        instance.GetPhysicalDevice().getFormatProperties(format).optimalTilingFeatures;
    if (index < format_table.size()) {
        format_table[index] = features;
        format_known[index] = true;
    } else {
        format_features.emplace(format, features);
    }
    return features;
}

bool SceneTargets::Blittable(vk::Format format) const {
    const auto features = Features(format);
    constexpr auto required =
        vk::FormatFeatureFlagBits::eBlitSrc | vk::FormatFeatureFlagBits::eBlitDst;
    return (features & required) == required;
}

bool SceneTargets::ShaderResampled(const BineSceneNativeImageDesc& native_desc) const {
    const auto format = static_cast<vk::Format>(
        native_desc.backing_format ? native_desc.backing_format : native_desc.pixel_format);
    const bool is_depth = (native_desc.flags & BINE_SCENE_IMAGE_IS_DEPTH) != 0u;
    if (!is_depth || (Blittable(format) && !force_stencil_bits)) {
        return false;
    }
    const auto features = Features(format);
    constexpr auto required = vk::FormatFeatureFlagBits::eSampledImage |
                              vk::FormatFeatureFlagBits::eDepthStencilAttachment;
    const auto aspect = static_cast<vk::ImageAspectFlags>(native_desc.aspect_mask);
    return (features & required) == required &&
           (!(aspect & vk::ImageAspectFlagBits::eStencil) ||
            instance.IsShaderStencilExportSupported() || force_stencil_bits || stencil_zero);
}

bool SceneTargets::DepthProxies() const {
    constexpr vk::Format format = vk::Format::eD32SfloatS8Uint;
    if (Blittable(format) && !force_stencil_bits) {
        return true;
    }
    constexpr auto required = vk::FormatFeatureFlagBits::eSampledImage |
                              vk::FormatFeatureFlagBits::eDepthStencilAttachment;
    return (Features(format) & required) == required &&
           (instance.IsShaderStencilExportSupported() || force_stencil_bits || stencil_zero);
}

void SceneTargets::SetNative(SceneResolution::Size scene_native) {
    native = scene_native;
    size = scene_native;
}

bool SceneTargets::SetSize(SceneResolution::Size next) {
    if (next == size) {
        return false;
    }
    sync.Finish();
    entries.clear();
    tracked.clear();
    ++generation;
    recent = {};
    size = next;
    std::printf("Scene resolution: raster %ux%u, half-resolution targets %ux%u, native %ux%u\n",
                size.width, size.height, size.width / 2, size.height / 2, native.width,
                native.height);
    return true;
}

void SceneTargets::GetState(u32& out_size_w, u32& out_size_h, u32& out_native_w, u32& out_native_h,
                            u64& out_generation) const noexcept {
    out_size_w = size.width;
    out_size_h = size.height;
    out_native_w = native.width;
    out_native_h = native.height;
    out_generation = generation;
}

bool SceneTargets::ProxyCurrent(u64 uid, u32 level, u32 levels, bool is_depth,
                                bool allow_depth_proxies) const noexcept {
    if (copying || (is_depth && !allow_depth_proxies) || levels != 1u) {
        return false;
    }
    const auto it = entries.find(Key(uid, level));
    return it != entries.end() && it->second->state.valid;
}

bool SceneTargets::IsDirty(u64 uid, u32 level) const noexcept {
    if (copying) {
        return false;
    }
    const auto it = entries.find(Key(uid, level));
    return it != entries.end() && it->second->state.dirty;
}

void SceneTargets::Transition(Entry& e, vk::ImageAspectFlags aspect, vk::ImageLayout layout,
                              vk::PipelineStageFlags2 stages, vk::AccessFlags2 access) {
    sync.EndRendering();
    sync.Record([image = vk::Image(e.image), aspect, old_layout = e.layout, layout, stages,
                 access](vk::CommandBuffer cmd) {
        UpscaleVk::BarrierImage2(
            cmd, image, aspect, old_layout, vk::PipelineStageFlagBits2::eAllCommands,
            vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite, layout, stages,
            access);
    });
    e.layout = layout;
}

SceneTargets::Entry& SceneTargets::GetOrCreate(const BineSceneNativeImageDesc& native_desc,
                                               u32 level, u32 proxy_w, u32 proxy_h,
                                               bool& out_needs_native_fill) {
    const u64 key = Key(native_desc.uid, level);
    for (const auto& [recent_key, recent_entry] : recent) {
        if (recent_entry && recent_key == key) {
            out_needs_native_fill = !recent_entry->state.valid;
            return *recent_entry;
        }
    }
    auto& entry = entries[key];
    if (!entry) {
        entry = std::make_unique<Entry>();
        entry->sync_ref = &sync;
        entry->uid = native_desc.uid;
        entry->level = level;
        entry->image = OwnedVmaImage(instance.GetDevice(), instance.GetAllocator());
        const auto backing_fmt = static_cast<vk::Format>(
            native_desc.backing_format ? native_desc.backing_format : native_desc.pixel_format);
        auto ci = UpscaleVk::MakeImageInfo2D(
            backing_fmt, std::max(1u, proxy_w), std::max(1u, proxy_h),
            static_cast<vk::ImageUsageFlags>(native_desc.usage_flags),
            static_cast<vk::ImageCreateFlags>(native_desc.create_flags));
        entry->image.Create(ci);
        tracked.insert(native_desc.uid);
    }
    recent[recent_next++ % recent.size()] = {key, entry.get()};
    out_needs_native_fill = !entry->state.valid;
    return *entry;
}

vk::ImageView SceneTargets::View(Entry& e, const BineSceneNativeImageDesc& native_desc,
                                 const BineSceneViewDesc& view_desc) {
    const ViewKey vkey{
        .format = static_cast<vk::Format>(view_desc.format),
        .is_storage = view_desc.is_storage != 0,
        .swizzle_r = view_desc.swizzle_r,
        .swizzle_g = view_desc.swizzle_g,
        .swizzle_b = view_desc.swizzle_b,
        .swizzle_a = view_desc.swizzle_a,
    };
    for (const auto& [k, view] : e.views) {
        if (k == vkey) {
            return *view;
        }
    }
    const bool is_depth = (native_desc.flags & BINE_SCENE_IMAGE_IS_DEPTH) != 0u;
    const auto native_aspect = static_cast<vk::ImageAspectFlags>(native_desc.aspect_mask);
    const auto aspect = is_depth
                            ? (vkey.is_storage ? native_aspect
                                               : vk::ImageAspectFlags(vk::ImageAspectFlagBits::eDepth))
                            : vk::ImageAspectFlags(vk::ImageAspectFlagBits::eColor);
    const auto backing_fmt = static_cast<vk::Format>(
        native_desc.backing_format ? native_desc.backing_format : native_desc.pixel_format);
    const auto format = is_depth ? backing_fmt : vkey.format;
    const vk::ComponentMapping mapping{
        static_cast<vk::ComponentSwizzle>(vkey.swizzle_r),
        static_cast<vk::ComponentSwizzle>(vkey.swizzle_g),
        static_cast<vk::ComponentSwizzle>(vkey.swizzle_b),
        static_cast<vk::ComponentSwizzle>(vkey.swizzle_a),
    };
    auto view = UpscaleVk::CreateUniqueView2D(instance.GetDevice(), vk::Image(e.image), format,
                                              aspect, nullptr, mapping);
    const auto result = *view;
    e.views.emplace_back(vkey, std::move(view));
    return result;
}

bool SceneTargets::Attachment(const BineSceneNativeImageDesc& native_desc, u32 proxy_w, u32 proxy_h,
                              const BineSceneViewDesc& view_desc, bool& out_needs_native_fill,
                              BineSceneTargetOut& out_target) {
    auto& e = GetOrCreate(native_desc, view_desc.base_mip, proxy_w, proxy_h, out_needs_native_fill);
    if (out_needs_native_fill) {
        // Caller must transition native_img first, then invoke RecordCopy and re-call Attachment.
        return true;
    }
    const bool depth = (native_desc.flags & BINE_SCENE_IMAGE_IS_DEPTH) != 0u;
    const auto layout = depth ? vk::ImageLayout::eDepthStencilAttachmentOptimal
                              : vk::ImageLayout::eColorAttachmentOptimal;
    if (e.layout != layout) {
        Transition(
            e, static_cast<vk::ImageAspectFlags>(native_desc.aspect_mask), layout,
            depth ? vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                        vk::PipelineStageFlagBits2::eLateFragmentTests
                  : vk::PipelineStageFlags2(vk::PipelineStageFlagBits2::eColorAttachmentOutput),
            depth ? vk::AccessFlagBits2::eDepthStencilAttachmentRead |
                        vk::AccessFlagBits2::eDepthStencilAttachmentWrite
                  : vk::AccessFlagBits2::eColorAttachmentRead |
                        vk::AccessFlagBits2::eColorAttachmentWrite);
    }
    e.state.ProxyWrite();
    BineSceneViewDesc att_view = view_desc;
    att_view.is_storage = 1;
    bine_scene_target_out_init(&out_target);
    out_target.image = reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(vk::Image(e.image)));
    out_target.view = reinterpret_cast<BineGpuVkImageView>(
        static_cast<VkImageView>(View(e, native_desc, att_view)));
    out_target.layout = static_cast<int32_t>(e.layout);
    out_target.usage = static_cast<u32>(e.image.image_ci.usage);
    out_target.width = e.image.image_ci.extent.width;
    out_target.height = e.image.image_ci.extent.height;
    return true;
}

bool SceneTargets::Read(const BineSceneNativeImageDesc& native_desc, u32 proxy_w, u32 proxy_h,
                        const BineSceneViewDesc& view_desc, vk::PipelineStageFlags2 dst_stages,
                        vk::AccessFlags2 dst_access, bool& out_needs_native_fill,
                        BineSceneTargetOut& out_target) {
    auto& e = GetOrCreate(native_desc, 0u, proxy_w, proxy_h, out_needs_native_fill);
    if (out_needs_native_fill) {
        // Caller must transition native_img first, then invoke RecordCopy and re-call Read.
        return true;
    }
    Transition(e, static_cast<vk::ImageAspectFlags>(native_desc.aspect_mask),
               vk::ImageLayout::eGeneral, dst_stages, dst_access);
    bine_scene_target_out_init(&out_target);
    out_target.image = reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(vk::Image(e.image)));
    out_target.view = reinterpret_cast<BineGpuVkImageView>(
        static_cast<VkImageView>(View(e, native_desc, view_desc)));
    out_target.layout = static_cast<int32_t>(e.layout);
    out_target.usage = static_cast<u32>(e.image.image_ci.usage);
    out_target.width = e.image.image_ci.extent.width;
    out_target.height = e.image.image_ci.extent.height;
    return true;
}

vk::ImageLayout SceneTargets::PrepareSample(const BineSceneNativeImageDesc& native_desc,
                                            u32 level) {
    const auto it = entries.find(Key(native_desc.uid, level));
    if (it == entries.end()) {
        return vk::ImageLayout::eShaderReadOnlyOptimal;
    }
    auto& e = *it->second;
    const bool is_depth = (native_desc.flags & BINE_SCENE_IMAGE_IS_DEPTH) != 0u;
    const auto layout = is_depth ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                 : vk::ImageLayout::eShaderReadOnlyOptimal;
    if (e.layout != layout) {
        auto dst_stages = vk::PipelineStageFlagBits2::eVertexShader |
                          vk::PipelineStageFlagBits2::eFragmentShader |
                          vk::PipelineStageFlagBits2::eComputeShader;
        auto dst_access = vk::AccessFlags2{vk::AccessFlagBits2::eShaderSampledRead};
        if (is_depth) {
            dst_stages |= vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                          vk::PipelineStageFlagBits2::eLateFragmentTests;
            dst_access |= vk::AccessFlagBits2::eDepthStencilAttachmentRead;
        }
        Transition(e, static_cast<vk::ImageAspectFlags>(native_desc.aspect_mask), layout,
                   dst_stages, dst_access);
    }
    return layout;
}

bool SceneTargets::SampleProxy(const BineSceneNativeImageDesc& native_desc,
                               const BineSceneViewDesc& view_desc, bool allow_depth_proxies,
                               BineSceneTargetOut& out_target) {
    const bool is_depth = (native_desc.flags & BINE_SCENE_IMAGE_IS_DEPTH) != 0u;
    if ((native_desc.flags & BINE_SCENE_IMAGE_HAS_PROXY) == 0u ||
        !ProxyCurrent(native_desc.uid, view_desc.base_mip, view_desc.mip_count, is_depth,
                      allow_depth_proxies)) {
        return false;
    }
    auto& e = *entries.find(Key(native_desc.uid, view_desc.base_mip))->second;
    const bool no_transit = (native_desc.flags & BINE_SCENE_IMAGE_NO_TRANSIT) != 0u;
    const auto layout = no_transit
                            ? (is_depth ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                        : vk::ImageLayout::eShaderReadOnlyOptimal)
                            : PrepareSample(native_desc, view_desc.base_mip);
    bine_scene_target_out_init(&out_target);
    out_target.image = reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(vk::Image(e.image)));
    out_target.view = reinterpret_cast<BineGpuVkImageView>(
        static_cast<VkImageView>(View(e, native_desc, view_desc)));
    out_target.layout = static_cast<int32_t>(layout);
    out_target.usage = static_cast<u32>(e.image.image_ci.usage);
    out_target.width = e.image.image_ci.extent.width;
    out_target.height = e.image.image_ci.extent.height;
    return true;
}

void SceneTargets::RecordCopy(const BineSceneNativeImageDesc& native_desc, u32 level,
                              bool to_native) {
    const auto it = entries.find(Key(native_desc.uid, level));
    const vk::Image native_image{static_cast<VkImage>(native_desc.native_image)};
    if (it == entries.end() || !native_image) {
        return;
    }
    auto& e = *it->second;
    copying = true;
    sync.EndRendering();
    const vk::Image src = to_native ? vk::Image(e.image) : native_image;
    const vk::Image dst = to_native ? native_image : vk::Image(e.image);
    const auto aspect_mask = static_cast<vk::ImageAspectFlags>(native_desc.aspect_mask);

    if (ShaderResampled(native_desc)) {
        constexpr auto read_layout = vk::ImageLayout::eShaderReadOnlyOptimal;
        constexpr auto write_layout = vk::ImageLayout::eDepthStencilAttachmentOptimal;
        constexpr auto read_stage = vk::PipelineStageFlagBits2::eFragmentShader;
        constexpr auto write_stage = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                     vk::PipelineStageFlagBits2::eLateFragmentTests;
        constexpr auto read_access = vk::AccessFlagBits2::eShaderSampledRead;
        constexpr auto write_access = vk::AccessFlagBits2::eDepthStencilAttachmentRead |
                                      vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
        Transition(e, aspect_mask, to_native ? read_layout : write_layout,
                   to_native ? read_stage : write_stage, to_native ? read_access : write_access);
        const auto& proxy = e.image.image_ci.extent;
        Resample(src, dst, native_desc,
                 to_native ? vk::Extent2D{native_desc.width, native_desc.height}
                           : vk::Extent2D{proxy.width, proxy.height});
        if (to_native) {
            e.state.Resolved();
        } else {
            e.state.CopiedToProxy();
        }
        copying = false;
        return;
    }

    Transition(
        e, aspect_mask,
        to_native ? vk::ImageLayout::eTransferSrcOptimal : vk::ImageLayout::eTransferDstOptimal,
        vk::PipelineStageFlagBits2::eTransfer,
        to_native ? vk::AccessFlagBits2::eTransferRead : vk::AccessFlagBits2::eTransferWrite);
    const vk::Offset3D full_ext{s32(std::max(1u, native_desc.width >> e.level)),
                                s32(std::max(1u, native_desc.height >> e.level)), 1};
    const vk::Offset3D proxy_ext{s32(e.image.image_ci.extent.width),
                                 s32(e.image.image_ci.extent.height), 1};
    const std::array aspect_bits{
        vk::ImageAspectFlagBits::eColor,
        vk::ImageAspectFlagBits::eDepth,
        vk::ImageAspectFlagBits::eStencil,
    };
    const vk::Offset3D src_hi = to_native ? proxy_ext : full_ext;
    const vk::Offset3D dst_hi = to_native ? full_ext : proxy_ext;
    const u32 src_mip = to_native ? 0u : e.level;
    const u32 dst_mip = to_native ? e.level : 0u;
    for (const vk::ImageAspectFlagBits bit : aspect_bits) {
        if (!(aspect_mask & bit)) {
            continue;
        }
        vk::ImageBlit blit_op{};
        blit_op.srcSubresource = vk::ImageSubresourceLayers{bit, src_mip, 0u, 1u};
        blit_op.dstSubresource = vk::ImageSubresourceLayers{bit, dst_mip, 0u, 1u};
        blit_op.srcOffsets[1] = src_hi;
        blit_op.dstOffsets[1] = dst_hi;
        sync.Record([src, dst, blit_op](vk::CommandBuffer cmd) {
            cmd.blitImage(src, vk::ImageLayout::eTransferSrcOptimal, dst,
                          vk::ImageLayout::eTransferDstOptimal, blit_op, vk::Filter::eNearest);
        });
    }
    if (to_native) {
        e.state.Resolved();
    } else {
        e.state.CopiedToProxy();
    }
    copying = false;
}

void SceneTargets::NoteNativeWrite(u64 uid, u32 level) {
    if (const auto it = entries.find(Key(uid, level)); it != entries.end()) {
        it->second->state.NativeWrite();
    }
}

void SceneTargets::BeginClear(u64 uid, u32 base_level, u32 level_count) {
    for (u32 level = base_level; level < base_level + level_count; ++level) {
        if (const auto it = entries.find(Key(uid, level)); it != entries.end()) {
            it->second->state.dirty = false;
        }
    }
}

void SceneTargets::EndClear(u64 uid, u32 base_level, u32 level_count, const float clear_rgba[4]) {
    if (!clear_rgba) {
        return;
    }
    const vk::ClearColorValue color{
        std::array<float, 4>{clear_rgba[0], clear_rgba[1], clear_rgba[2], clear_rgba[3]}};
    for (u32 level = base_level; level < base_level + level_count; ++level) {
        const auto it = entries.find(Key(uid, level));
        if (it == entries.end()) {
            continue;
        }
        auto& e = *it->second;
        Transition(e, vk::ImageAspectFlagBits::eColor, vk::ImageLayout::eTransferDstOptimal,
                   vk::PipelineStageFlagBits2::eClear, vk::AccessFlagBits2::eTransferWrite);
        const auto clear_range = UpscaleVk::Subresource2D(vk::ImageAspectFlagBits::eColor);
        sync.Record([target = vk::Image(e.image), color, clear_range](vk::CommandBuffer cmd) {
            cmd.clearColorImage(target, vk::ImageLayout::eTransferDstOptimal, color, clear_range);
        });
        e.state.CopiedToProxy();
    }
}

bool SceneTargets::CopyProxy(const BineSceneNativeImageDesc& src_desc,
                             const BineSceneNativeImageDesc& dst_desc, u32 dst_proxy_w,
                             u32 dst_proxy_h, bool debug_log) {
    if (size == native || src_desc.uid == dst_desc.uid) {
        return false;
    }
    const bool src_depth = (src_desc.flags & BINE_SCENE_IMAGE_IS_DEPTH) != 0u;
    const bool dst_depth = (dst_desc.flags & BINE_SCENE_IMAGE_IS_DEPTH) != 0u;
    const auto src_fmt = static_cast<vk::Format>(src_desc.pixel_format);
    const auto dst_fmt = static_cast<vk::Format>(dst_desc.pixel_format);
    const bool depth_to_color =
        src_depth && !dst_depth && dst_fmt == vk::Format::eR32Sfloat &&
        (src_fmt == vk::Format::eD32Sfloat || src_fmt == vk::Format::eD32SfloatS8Uint);
    const bool depth_to_depth = src_depth && dst_depth && src_fmt == dst_fmt;
    if ((src_desc.flags & BINE_SCENE_IMAGE_HAS_PROXY) == 0u ||
        (!depth_to_color && !depth_to_depth && src_depth) || (dst_depth && !depth_to_depth) ||
        (!depth_to_color && src_fmt != dst_fmt) || src_desc.width != dst_desc.width ||
        src_desc.height != dst_desc.height || src_desc.mip_levels != 1 ||
        dst_desc.mip_levels != 1 || src_desc.array_layers != 1 || dst_desc.array_layers != 1 ||
        (!depth_to_color && !depth_to_depth && ShaderResampled(src_desc))) {
        return false;
    }
    const auto found = entries.find(Key(src_desc.uid, 0));
    if (found == entries.end() || !found->second->state.dirty) {
        return false;
    }
    Entry& from = *found->second;
    auto& slot = entries[Key(dst_desc.uid, 0)];
    if (!slot) {
        slot = std::make_unique<Entry>();
        slot->sync_ref = &sync;
        slot->uid = dst_desc.uid;
        slot->level = 0;
        slot->image = OwnedVmaImage(instance.GetDevice(), instance.GetAllocator());
        const auto backing_fmt = static_cast<vk::Format>(
            dst_desc.backing_format ? dst_desc.backing_format : dst_desc.pixel_format);
        auto ci = UpscaleVk::MakeImageInfo2D(
            backing_fmt, std::max(1u, dst_proxy_w), std::max(1u, dst_proxy_h),
            static_cast<vk::ImageUsageFlags>(dst_desc.usage_flags),
            static_cast<vk::ImageCreateFlags>(dst_desc.create_flags));
        slot->image.Create(ci);
        tracked.insert(dst_desc.uid);
    }
    Entry& to = *slot;
    if (from.image.image_ci.extent != to.image.image_ci.extent) {
        return false;
    }
    if (depth_to_color) {
        const auto extent = to.image.image_ci.extent;
        const vk::DeviceSize bytes = vk::DeviceSize(extent.width) * extent.height * 4;
        if (bytes > depth_copy_buffer.SizeBytes()) {
            if (depth_copy_buffer) {
                sync.Finish();
                depth_copy_buffer.Destroy();
            }
            depth_copy_buffer = UpscaleVk::AllocBuffer(
                instance.GetAllocator(), bytes,
                vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst, {},
                VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
            if (!depth_copy_buffer) {
                return false;
            }
        }
        Transition(from, vk::ImageAspectFlagBits::eDepth, vk::ImageLayout::eTransferSrcOptimal,
                   vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferRead);
        Transition(to, vk::ImageAspectFlagBits::eColor, vk::ImageLayout::eTransferDstOptimal,
                   vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferWrite);
        sync.Record([src_image = vk::Image(from.image), dst_image = vk::Image(to.image),
                     buffer = depth_copy_buffer.handle, extent](vk::CommandBuffer cmd) {
            constexpr auto copy_stage = vk::PipelineStageFlagBits2::eCopy;
            const vk::BufferImageCopy from_depth{
                .imageSubresource = {vk::ImageAspectFlagBits::eDepth, 0, 0, 1},
                .imageExtent = extent,
            };
            cmd.copyImageToBuffer(src_image, vk::ImageLayout::eTransferSrcOptimal, buffer,
                                  from_depth);
            UpscaleVk::BarrierBuffer2(cmd, buffer, 0U, VK_WHOLE_SIZE, copy_stage,
                                      vk::AccessFlagBits2::eTransferWrite, copy_stage,
                                      vk::AccessFlagBits2::eTransferRead);
            const vk::BufferImageCopy to_color{
                .imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
                .imageExtent = extent,
            };
            cmd.copyBufferToImage(buffer, dst_image, vk::ImageLayout::eTransferDstOptimal,
                                  to_color);
            UpscaleVk::BarrierBuffer2(cmd, buffer, 0U, VK_WHOLE_SIZE, copy_stage,
                                      vk::AccessFlagBits2::eTransferRead, copy_stage,
                                      vk::AccessFlagBits2::eTransferWrite);
        });
        to.state.ProxyWrite();
        if (debug_log) {
            std::printf("Scene proxy copy: depth %ux%u into R32F\n", src_desc.width,
                        src_desc.height);
        }
        return true;
    }
    const vk::ImageAspectFlags aspect =
        depth_to_depth ? static_cast<vk::ImageAspectFlags>(dst_desc.aspect_mask)
                       : vk::ImageAspectFlags(vk::ImageAspectFlagBits::eColor);
    Transition(from, aspect, vk::ImageLayout::eTransferSrcOptimal,
               vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferRead);
    Transition(to, aspect, vk::ImageLayout::eTransferDstOptimal, vk::PipelineStageFlagBits2::eCopy,
               vk::AccessFlagBits2::eTransferWrite);
    sync.Record([src_image = vk::Image(from.image), dst_image = vk::Image(to.image),
                 extent = to.image.image_ci.extent, aspect](vk::CommandBuffer cmd) {
        const vk::ImageCopy region{
            .srcSubresource = {aspect, 0, 0, 1},
            .dstSubresource = {aspect, 0, 0, 1},
            .extent = extent,
        };
        cmd.copyImage(src_image, vk::ImageLayout::eTransferSrcOptimal, dst_image,
                      vk::ImageLayout::eTransferDstOptimal, region);
    });
    to.state.ProxyWrite();
    return true;
}

u32 SceneTargets::ListTrackedUids(u64* out_uids, u32 max_uids) const {
    const u32 total = static_cast<u32>(tracked.size());
    if (!out_uids || max_uids == 0) {
        return total;
    }
    u32 count = 0;
    for (u64 uid : tracked) {
        if (count >= max_uids) {
            break;
        }
        out_uids[count++] = uid;
    }
    return count;
}

void SceneTargets::EvictUids(std::span<const u64> dead_uids) {
    if (dead_uids.empty()) {
        return;
    }
    std::unordered_set<u64> dead_set(dead_uids.begin(), dead_uids.end());
    std::vector<u64> keys_to_erase;
    for (const auto& [key, entry] : entries) {
        if (dead_set.contains(entry->uid)) {
            keys_to_erase.push_back(key);
        }
    }
    if (keys_to_erase.empty()) {
        return;
    }
    const size_t before = entries.size();
    sync.Finish();
    for (u64 key : keys_to_erase) {
        entries.erase(key);
    }
    for (u64 uid : dead_uids) {
        tracked.erase(uid);
    }
    recent = {};
    std::printf("SceneTargets: cleaned up %zu/%zu stale proxy entries\n", keys_to_erase.size(),
                before);
}

void SceneTargets::CreateResampleResources() {
    const auto device = instance.GetDevice();
    fs_tri_vert = vk::UniqueShaderModule(Vulkan::CompileSPV(FULLSCREEN_VERT, device), device);
    depth_frag = vk::UniqueShaderModule(Vulkan::CompileSPV(DEPTH_RESAMPLE_FRAG, device), device);
    if (instance.IsShaderStencilExportSupported() && !force_stencil_bits) {
        depth_stencil_frag = vk::UniqueShaderModule(
            Vulkan::CompileSPV(DEPTH_STENCIL_RESAMPLE_FRAG, device), device);
    }
    if (!depth_stencil_frag) {
        stencil_bits_frag =
            vk::UniqueShaderModule(Vulkan::CompileSPV(DEPTH_STENCIL_BITS_FRAG, device), device);
    }
    const std::array bindings{
        UpscaleVk::StageBinding(0, vk::DescriptorType::eSampledImage,
                                vk::ShaderStageFlagBits::eFragment),
        UpscaleVk::StageBinding(1, vk::DescriptorType::eSampledImage,
                                vk::ShaderStageFlagBits::eFragment),
    };
    resample_set_layout = UpscaleVk::CreatePushComputeSetLayout(device, bindings);
    resample_layout = UpscaleVk::CreateComputePushLayout(
        device, *resample_set_layout, sizeof(u32), vk::ShaderStageFlagBits::eFragment);
}

vk::Pipeline SceneTargets::ResamplePipeline(vk::Format format, bool stencil) {
    const bool stencil_bits = stencil && !depth_stencil_frag;
    const std::pair key{format, stencil};
    for (const auto& [k, pipeline] : resample_pipelines) {
        if (k == key) {
            return *pipeline;
        }
    }

    vk::PipelineInputAssemblyStateCreateInfo ia_state{};
    ia_state.topology = vk::PrimitiveTopology::eTriangleList;

    vk::PipelineMultisampleStateCreateInfo msaa_state{};
    msaa_state.rasterizationSamples = vk::SampleCountFlagBits::e1;

    vk::StencilOpState stencil_op{};
    stencil_op.failOp = vk::StencilOp::eReplace;
    stencil_op.passOp = vk::StencilOp::eReplace;
    stencil_op.depthFailOp = vk::StencilOp::eReplace;
    stencil_op.compareOp = vk::CompareOp::eAlways;
    stencil_op.compareMask = 0xffU;
    stencil_op.writeMask = 0xffU;

    vk::PipelineDepthStencilStateCreateInfo ds_state{};
    ds_state.depthTestEnable = VK_TRUE;
    ds_state.depthWriteEnable = VK_TRUE;
    ds_state.depthCompareOp = vk::CompareOp::eAlways;
    ds_state.stencilTestEnable = stencil ? VK_TRUE : VK_FALSE;
    ds_state.front = stencil_op;
    ds_state.back = stencil_op;

    const std::array dyn_states{
        vk::DynamicState::eViewportWithCount,
        vk::DynamicState::eScissorWithCount,
        vk::DynamicState::eStencilWriteMask,
        vk::DynamicState::eStencilReference,
    };
    vk::PipelineDynamicStateCreateInfo dyn_state{};
    dyn_state.dynamicStateCount = stencil_bits ? 4U : 2U;
    dyn_state.pDynamicStates = dyn_states.data();

    const vk::ShaderModule chosen_frag =
        stencil ? (stencil_bits ? *stencil_bits_frag : *depth_stencil_frag) : *depth_frag;
    std::array<vk::PipelineShaderStageCreateInfo, 2> stages{};
    stages[0].stage = vk::ShaderStageFlagBits::eVertex;
    stages[0].module = *fs_tri_vert;
    stages[0].pName = "main";
    stages[1].stage = vk::ShaderStageFlagBits::eFragment;
    stages[1].module = chosen_frag;
    stages[1].pName = "main";

    vk::PipelineRenderingCreateInfo rendering{};
    rendering.depthAttachmentFormat = format;
    rendering.stencilAttachmentFormat = stencil ? format : vk::Format::eUndefined;

    vk::PipelineColorBlendStateCreateInfo color_blend{};
    vk::PipelineViewportStateCreateInfo vp_state{};
    vk::PipelineVertexInputStateCreateInfo vi_state{};
    vk::PipelineRasterizationStateCreateInfo rs_state{};
    rs_state.lineWidth = 1.0f;

    vk::GraphicsPipelineCreateInfo gp_info{};
    gp_info.pNext = &rendering;
    gp_info.stageCount = static_cast<u32>(stages.size());
    gp_info.pStages = stages.data();
    gp_info.pVertexInputState = &vi_state;
    gp_info.pInputAssemblyState = &ia_state;
    gp_info.pViewportState = &vp_state;
    gp_info.pRasterizationState = &rs_state;
    gp_info.pMultisampleState = &msaa_state;
    gp_info.pDepthStencilState = &ds_state;
    gp_info.pColorBlendState = &color_blend;
    gp_info.pDynamicState = &dyn_state;
    gp_info.layout = *resample_layout;

    auto pipeline =
        Vulkan::Check(instance.GetDevice().createGraphicsPipelineUnique(VK_NULL_HANDLE, gp_info));
    const auto result = *pipeline;
    resample_pipelines.emplace_back(key, std::move(pipeline));
    return result;
}

void SceneTargets::Resample(vk::Image src, vk::Image dst,
                            const BineSceneNativeImageDesc& native_desc, vk::Extent2D dst_size) {
    const auto device = instance.GetDevice();
    const auto format = static_cast<vk::Format>(
        native_desc.backing_format ? native_desc.backing_format : native_desc.pixel_format);
    const auto aspect_mask = static_cast<vk::ImageAspectFlags>(native_desc.aspect_mask);
    const bool stencil = bool(aspect_mask & vk::ImageAspectFlagBits::eStencil);
    const bool stencil_bits = stencil && !depth_stencil_frag;
    const auto make_view = [&](vk::Image image, vk::ImageAspectFlags aspect,
                               vk::ImageUsageFlags usage) {
        const vk::ImageViewUsageCreateInfo usage_ci{.usage = usage};
        return UpscaleVk::CreateRawView2D(device, image, format, aspect, &usage_ci);
    };
    const auto depth_view =
        make_view(src, vk::ImageAspectFlagBits::eDepth, vk::ImageUsageFlagBits::eSampled);
    const auto stencil_view = stencil ? make_view(src, vk::ImageAspectFlagBits::eStencil,
                                                  vk::ImageUsageFlagBits::eSampled)
                                      : vk::ImageView{};
    const auto target_view =
        make_view(dst, aspect_mask, vk::ImageUsageFlagBits::eDepthStencilAttachment);
    sync.DeferOperation([device, depth_view, stencil_view, target_view] {
        device.destroyImageView(depth_view);
        if (stencil_view) device.destroyImageView(stencil_view);
        device.destroyImageView(target_view);
    });
    const auto pipeline = ResamplePipeline(format, stencil);
    const auto layout = *resample_layout;
    sync.RecordCrumb("scene resample",
                     [=, stencil_zero = stencil_zero](vk::CommandBuffer cmd) {
        const vk::RenderingAttachmentInfo attachment{
            .imageView = target_view,
            .imageLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
            .loadOp = vk::AttachmentLoadOp::eDontCare,
            .storeOp = vk::AttachmentStoreOp::eStore,
        };
        auto stencil_attachment = attachment;
        if (stencil_bits) {
            stencil_attachment.loadOp = vk::AttachmentLoadOp::eClear;
            stencil_attachment.clearValue.depthStencil = vk::ClearDepthStencilValue{0.f, 0};
        }
        cmd.beginRendering({
            .renderArea = {{0, 0}, dst_size},
            .layerCount = 1,
            .pDepthAttachment = &attachment,
            .pStencilAttachment = stencil ? &stencil_attachment : nullptr,
        });
        const std::array infos{
            UpscaleVk::DescriptorView(depth_view, vk::ImageLayout::eShaderReadOnlyOptimal),
            UpscaleVk::DescriptorView(stencil_view, vk::ImageLayout::eShaderReadOnlyOptimal),
        };
        const std::array writes{
            UpscaleVk::ImageWrite(0, vk::DescriptorType::eSampledImage, &infos[0]),
            UpscaleVk::ImageWrite(1, vk::DescriptorType::eSampledImage, &infos[1]),
        };
        cmd.pushDescriptorSetKHR(
            vk::PipelineBindPoint::eGraphics, layout, 0,
            vk::ArrayProxy<const vk::WriteDescriptorSet>(stencil ? 2u : 1u, writes.data()));
        cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline);
        cmd.setViewportWithCount(
            vk::Viewport{0.f, 0.f, float(dst_size.width), float(dst_size.height), 0.f, 1.f});
        cmd.setScissorWithCount(vk::Rect2D{{0, 0}, dst_size});
        if (stencil_bits) {
            const u32 draws = stencil_zero ? 1u : 9u;
            for (u32 bit : {0u, 1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u}) {
                if (bit != 0u && draws == 1u) break;
                cmd.pushConstants(layout, vk::ShaderStageFlagBits::eFragment, 0, sizeof(bit), &bit);
                cmd.setStencilWriteMask(vk::StencilFaceFlagBits::eFrontAndBack, bit);
                cmd.setStencilReference(vk::StencilFaceFlagBits::eFrontAndBack, bit);
                cmd.draw(3, 1, 0, 0);
            }
        } else {
            cmd.draw(3, 1, 0, 0);
        }
        cmd.endRendering();
    });
}

} // namespace BineCore::Upscale
