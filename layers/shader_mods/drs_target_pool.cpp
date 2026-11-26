// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: internal render-sized target pool for `scale_mode=drs_viewport`.

#include "drs_viewport_internal.h"

namespace BineShaderMods::DrsViewport {

namespace {

uint32_t FindMemoryType(const DeviceCleanupFns& fns, uint32_t type_bits,
                        VkMemoryPropertyFlags properties) {
    if (fns.next_gipa == nullptr || fns.instance == VK_NULL_HANDLE ||
        fns.physical == VK_NULL_HANDLE) {
        return UINT32_MAX;
    }
    const auto get_mem = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        fns.next_gipa(fns.instance, "vkGetPhysicalDeviceMemoryProperties"));
    if (get_mem == nullptr) {
        return UINT32_MAX;
    }
    VkPhysicalDeviceMemoryProperties mem_props{};
    get_mem(fns.physical, &mem_props);
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0 &&
            (mem_props.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool CreateInternalImage(const DeviceCleanupFns& fns, VkFormat format, uint32_t width,
                         uint32_t height, bool is_depth, bool need_storage, InternalImage* out) {
    if (fns.create_image == nullptr || fns.get_image_memory_requirements == nullptr ||
        fns.allocate_memory == nullptr || fns.bind_image_memory == nullptr ||
        fns.create_image_view == nullptr) {
        return false;
    }
    VkImageCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {width, height, 1};
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT;
    if (need_storage && !is_depth) {
        info.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    }
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (fns.create_image(fns.device, &info, nullptr, &out->image) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements req{};
    fns.get_image_memory_requirements(fns.device, out->image, &req);
    const uint32_t mem_type =
        FindMemoryType(fns, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_type == UINT32_MAX) {
        DestroyInternalImage(fns, out);
        return false;
    }
    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = mem_type;
    if (fns.allocate_memory(fns.device, &alloc, nullptr, &out->memory) != VK_SUCCESS ||
        fns.bind_image_memory(fns.device, out->image, out->memory, 0) != VK_SUCCESS) {
        DestroyInternalImage(fns, out);
        return false;
    }
    VkImageViewCreateInfo view_info{};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = out->image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = format;
    const VkImageAspectFlags view_aspect =
        format == VK_FORMAT_S8_UINT
            ? VK_IMAGE_ASPECT_STENCIL_BIT
            : (is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT);
    view_info.subresourceRange = {view_aspect, 0, 1, 0, 1};
    if (fns.create_image_view(fns.device, &view_info, nullptr, &out->view) != VK_SUCCESS) {
        DestroyInternalImage(fns, out);
        return false;
    }
    out->format = format;
    out->width = width;
    out->height = height;
    Frames::NoteImage(out->image, &info);
    Frames::NoteImageView(out->view, out->image, format);
    return true;
}

} // namespace

DeviceCleanupFns CaptureDeviceFns(VkDevice device) {
    const DeviceData& d = Device(device);
    DeviceCleanupFns fns;
    fns.device = d.device != VK_NULL_HANDLE ? d.device : device;
    fns.physical = d.physical;
    fns.instance = d.instance;
    fns.next_gipa = d.next_gipa;
    fns.create_image = d.create_image;
    fns.destroy_image = d.destroy_image;
    fns.get_image_memory_requirements = d.get_image_memory_requirements;
    fns.allocate_memory = d.allocate_memory;
    fns.free_memory = d.free_memory;
    fns.bind_image_memory = d.bind_image_memory;
    fns.create_image_view = d.create_image_view;
    fns.destroy_image_view = d.destroy_image_view;
    fns.destroy_shader_module = d.destroy_shader_module;
    fns.destroy_pipeline = d.destroy_pipeline;
    return fns;
}

void EnsureDevicePoolLocked(GlobalState& state, VkDevice device) {
    auto& pool = state.devices[device];
    if (pool.fns.device == VK_NULL_HANDLE) {
        pool.fns = CaptureDeviceFns(device);
    }
}

bool FormatSupportsBlitLocked(GlobalState& state, VkDevice device, VkFormat format, bool need_src,
                              bool need_dst) {
    if (device == VK_NULL_HANDLE || format == VK_FORMAT_UNDEFINED) {
        return false;
    }
    EnsureDevicePoolLocked(state, device);
    DeviceInternalPool& pool = state.devices[device];
    const uint32_t key = static_cast<uint32_t>(format);
    auto it = pool.format_props.find(key);
    if (it == pool.format_props.end()) {
        VkFormatProperties props{};
        const DeviceCleanupFns& fns = pool.fns;
        if (fns.next_gipa != nullptr && fns.instance != VK_NULL_HANDLE &&
            fns.physical != VK_NULL_HANDLE) {
            const auto get_fmt = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(
                fns.next_gipa(fns.instance, "vkGetPhysicalDeviceFormatProperties"));
            if (get_fmt != nullptr) {
                get_fmt(fns.physical, format, &props);
            }
        }
        it = pool.format_props.emplace(key, props).first;
    }
    const VkFormatFeatureFlags feat = it->second.optimalTilingFeatures;
    if (need_src && (feat & VK_FORMAT_FEATURE_BLIT_SRC_BIT) == 0) {
        return false;
    }
    if (need_dst && (feat & VK_FORMAT_FEATURE_BLIT_DST_BIT) == 0) {
        return false;
    }
    return true;
}

void DestroyInternalImage(const DeviceCleanupFns& fns, InternalImage* img) {
    if (img->view != VK_NULL_HANDLE) {
        Frames::ForgetImageView(img->view);
        if (fns.destroy_image_view != nullptr) {
            fns.destroy_image_view(fns.device, img->view, nullptr);
        }
    }
    if (img->image != VK_NULL_HANDLE) {
        Frames::ForgetImage(img->image);
        if (fns.destroy_image != nullptr) {
            fns.destroy_image(fns.device, img->image, nullptr);
        }
    }
    if (img->memory != VK_NULL_HANDLE && fns.free_memory != nullptr) {
        fns.free_memory(fns.device, img->memory, nullptr);
    }
    *img = InternalImage{};
}

bool AcquireCroppedPair(VkDevice device, uint32_t render_w, uint32_t render_h,
                        uint32_t display_w, uint32_t display_h, VkFormat color_format,
                        VkFormat depth_format, bool need_display_staging, InternalPair* out_pair) {
    DeviceCleanupFns fns;
    uint32_t slot = 0;
    bool need_color = false;
    bool need_depth = false;
    bool need_staging = false;
    std::vector<InternalImage> matured_retired;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        EnsureDevicePoolLocked(state, device);
        DeviceInternalPool& pool = state.devices[device];
        fns = pool.fns;
        const uint64_t gen = ++pool.generation;
        slot = pool.slot_cursor++ % kInternalSlots;
        InternalPair& pair = pool.slots[slot];
        if (pair.color.image != VK_NULL_HANDLE &&
            (pair.color.width != render_w || pair.color.height != render_h ||
             pair.color.format != color_format)) {
            pool.retired.push_back(RetiredImage{pair.color, gen});
            pair.color = InternalImage{};
        }
        if (pair.depth.image != VK_NULL_HANDLE &&
            (pair.depth.width != render_w || pair.depth.height != render_h ||
             pair.depth.format != depth_format)) {
            pool.retired.push_back(RetiredImage{pair.depth, gen});
            pair.depth = InternalImage{};
        }
        const VkFormat staging_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
        if (need_display_staging && pair.display_staging.image != VK_NULL_HANDLE &&
            (pair.display_staging.width != display_w || pair.display_staging.height != display_h ||
             pair.display_staging.format != staging_fmt)) {
            pool.retired.push_back(RetiredImage{pair.display_staging, gen});
            pair.display_staging = InternalImage{};
        }
        for (auto it = pool.retired.begin(); it != pool.retired.end();) {
            if (gen >= it->retire_generation + kInternalSlots) {
                matured_retired.push_back(it->image);
                it = pool.retired.erase(it);
            } else {
                ++it;
            }
        }
        need_color = pair.color.image == VK_NULL_HANDLE;
        need_depth = pair.depth.image == VK_NULL_HANDLE;
        need_staging = need_display_staging && pair.display_staging.image == VK_NULL_HANDLE;
        if (!need_color && !need_depth && !need_staging) {
            *out_pair = pair;
        }
    }
    for (InternalImage& img : matured_retired) {
        DestroyInternalImage(fns, &img);
    }
    if (!need_color && !need_depth && !need_staging) {
        return true;
    }

    InternalImage new_color;
    InternalImage new_depth;
    InternalImage new_staging;
    if (need_color &&
        !CreateInternalImage(fns, color_format, render_w, render_h, false, false, &new_color)) {
        return false;
    }
    if (need_depth &&
        !CreateInternalImage(fns, depth_format, render_w, render_h, true, false, &new_depth)) {
        if (need_color) {
            DestroyInternalImage(fns, &new_color);
        }
        return false;
    }
    if (need_staging && !CreateInternalImage(fns, VK_FORMAT_R16G16B16A16_SFLOAT, display_w,
                                             display_h, false, true, &new_staging)) {
        if (need_color) {
            DestroyInternalImage(fns, &new_color);
        }
        if (need_depth) {
            DestroyInternalImage(fns, &new_depth);
        }
        return false;
    }

    InternalImage orphan_color;
    InternalImage orphan_depth;
    InternalImage orphan_staging;
    bool ok = false;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto dit = state.devices.find(device);
        if (dit == state.devices.end()) {
            orphan_color = new_color;
            orphan_depth = new_depth;
            orphan_staging = new_staging;
        } else {
            InternalPair& pair = dit->second.slots[slot];
            if (need_color) {
                if (pair.color.image == VK_NULL_HANDLE) {
                    pair.color = new_color;
                } else {
                    orphan_color = new_color;
                }
            }
            if (need_depth) {
                if (pair.depth.image == VK_NULL_HANDLE) {
                    pair.depth = new_depth;
                } else {
                    orphan_depth = new_depth;
                }
            }
            if (need_staging) {
                if (pair.display_staging.image == VK_NULL_HANDLE) {
                    pair.display_staging = new_staging;
                } else {
                    orphan_staging = new_staging;
                }
            }
            *out_pair = pair;
            ok = pair.color.image != VK_NULL_HANDLE && pair.depth.image != VK_NULL_HANDLE &&
                 (!need_display_staging || pair.display_staging.image != VK_NULL_HANDLE);
        }
    }
    if (orphan_color.image != VK_NULL_HANDLE) {
        DestroyInternalImage(fns, &orphan_color);
    }
    if (orphan_depth.image != VK_NULL_HANDLE) {
        DestroyInternalImage(fns, &orphan_depth);
    }
    if (orphan_staging.image != VK_NULL_HANDLE) {
        DestroyInternalImage(fns, &orphan_staging);
    }
    return ok;
}

void DestroyDevicePoolResources(DeviceInternalPool& pool) {
    const DeviceCleanupFns& fns = pool.fns;
    for (InternalPair& pair : pool.slots) {
        DestroyInternalImage(fns, &pair.color);
        DestroyInternalImage(fns, &pair.depth);
        DestroyInternalImage(fns, &pair.display_staging);
    }
    for (RetiredImage& entry : pool.retired) {
        DestroyInternalImage(fns, &entry.image);
    }
}

} // namespace BineShaderMods::DrsViewport
