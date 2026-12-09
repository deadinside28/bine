// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Platform-neutral dynamic-resolution SceneTargets proxy pool & depth/stencil resampler.
#pragma once

#include <bine/gpu_upscale_abi.h>

#include <array>
#include <bitset>
#include <memory>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/types.h"
#include "upscale/owned_vma.h"
#include "upscale/scene_resolution.h"
#include "upscale/upscale_sync.h"
#include "vulkan/instance.h"
#include "vulkan/vk_common.h"

namespace BineCore::Upscale {

class SceneTargets {
public:
    SceneTargets(const Vulkan::Instance& instance, const SyncBridge& sync);
    ~SceneTargets();

    [[nodiscard]] bool DepthProxies() const;
    [[nodiscard]] bool Blittable(vk::Format format) const;
    [[nodiscard]] bool ShaderResampled(const BineSceneNativeImageDesc& native_desc) const;

    void SetNative(SceneResolution::Size scene_native);
    [[nodiscard]] bool SetSize(SceneResolution::Size next);
    void GetState(u32& out_size_w, u32& out_size_h, u32& out_native_w, u32& out_native_h,
                  u64& out_generation) const noexcept;

    [[nodiscard]] bool Tracks(u64 uid) const noexcept {
        return tracked.contains(uid);
    }
    [[nodiscard]] bool ProxyCurrent(u64 uid, u32 level, u32 levels, bool is_depth,
                                    bool allow_depth_proxies) const noexcept;
    [[nodiscard]] bool IsDirty(u64 uid, u32 level) const noexcept;

    [[nodiscard]] bool Attachment(const BineSceneNativeImageDesc& native_desc, u32 proxy_w,
                                  u32 proxy_h, const BineSceneViewDesc& view_desc,
                                  bool& out_needs_native_fill, BineSceneTargetOut& out_target);
    [[nodiscard]] bool Read(const BineSceneNativeImageDesc& native_desc, u32 proxy_w, u32 proxy_h,
                            const BineSceneViewDesc& view_desc, vk::PipelineStageFlags2 dst_stages,
                            vk::AccessFlags2 dst_access, bool& out_needs_native_fill,
                            BineSceneTargetOut& out_target);
    [[nodiscard]] bool SampleProxy(const BineSceneNativeImageDesc& native_desc,
                                   const BineSceneViewDesc& view_desc, bool allow_depth_proxies,
                                   BineSceneTargetOut& out_target);
    [[nodiscard]] vk::ImageLayout PrepareSample(const BineSceneNativeImageDesc& native_desc,
                                                u32 level);

    void RecordCopy(const BineSceneNativeImageDesc& native_desc, u32 level, bool to_native);
    void NoteNativeWrite(u64 uid, u32 level);
    void BeginClear(u64 uid, u32 base_level, u32 level_count);
    void EndClear(u64 uid, u32 base_level, u32 level_count, const float clear_rgba[4]);
    [[nodiscard]] bool CopyProxy(const BineSceneNativeImageDesc& src_desc,
                                 const BineSceneNativeImageDesc& dst_desc, u32 dst_proxy_w,
                                 u32 dst_proxy_h, bool debug_log);

    [[nodiscard]] u32 ListTrackedUids(u64* out_uids, u32 max_uids) const;
    void EvictUids(std::span<const u64> dead_uids);

private:
    struct ViewKey {
        vk::Format format = vk::Format::eUndefined;
        bool is_storage = false;
        u32 swizzle_r = 0, swizzle_g = 0, swizzle_b = 0, swizzle_a = 0;
        bool operator==(const ViewKey&) const = default;
    };

    struct Entry {
        SyncBridge* sync_ref = nullptr;
        u64 uid = 0;
        u32 level = 0;
        OwnedVmaImage image;
        std::vector<std::pair<ViewKey, vk::UniqueImageView>> views;
        vk::ImageLayout layout = vk::ImageLayout::eUndefined;
        SceneResolution::Coherence state;
        ~Entry();
    };

    [[nodiscard]] static constexpr u64 Key(u64 uid, u32 level) noexcept {
        return (uid << 4) | (level & 15u);
    }

    [[nodiscard]] vk::FormatFeatureFlags Features(vk::Format format) const;
    Entry& GetOrCreate(const BineSceneNativeImageDesc& native_desc, u32 level, u32 proxy_w,
                       u32 proxy_h, bool& out_needs_native_fill);
    [[nodiscard]] vk::ImageView View(Entry& e, const BineSceneNativeImageDesc& native_desc,
                                     const BineSceneViewDesc& view_desc);
    void Transition(Entry& e, vk::ImageAspectFlags aspect, vk::ImageLayout layout,
                    vk::PipelineStageFlags2 stages, vk::AccessFlags2 access);
    void CreateResampleResources();
    [[nodiscard]] vk::Pipeline ResamplePipeline(vk::Format format, bool stencil);
    void Resample(vk::Image src, vk::Image dst, const BineSceneNativeImageDesc& native_desc,
                  vk::Extent2D dst_size);

    const Vulkan::Instance& instance;
    SyncBridge sync;
    SceneResolution::Size native{};
    SceneResolution::Size size{};
    u64 generation = 0;
    bool copying = false;
    bool force_stencil_bits = false;
    bool stencil_zero = false;

    mutable std::array<vk::FormatFeatureFlags, 256> format_table{};
    mutable std::bitset<256> format_known{};
    mutable std::unordered_map<vk::Format, vk::FormatFeatureFlags> format_features;

    std::unordered_map<u64, std::unique_ptr<Entry>> entries;
    std::unordered_set<u64> tracked;
    std::array<std::pair<u64, Entry*>, 8> recent{};
    u32 recent_next = 0;

    OwnedVmaBuffer depth_copy_buffer;

    vk::UniqueShaderModule fs_tri_vert;
    vk::UniqueShaderModule depth_frag;
    vk::UniqueShaderModule depth_stencil_frag;
    vk::UniqueShaderModule stencil_bits_frag;
    vk::UniqueDescriptorSetLayout resample_set_layout;
    vk::UniquePipelineLayout resample_layout;
    std::vector<std::pair<std::pair<vk::Format, bool>, vk::UniquePipeline>> resample_pipelines;
};

} // namespace BineCore::Upscale
