// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: internal render-sized target pool for `scale_mode=drs_viewport`.

#include "drs_viewport_internal.h"
#include "drs_heap.h"
#include "overlay_spirv.h"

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
                        VkFormat depth_format, bool need_display_staging, InternalPair* out_pair,
                        VkFormat motion_format, bool need_transparency, bool need_reactive) {
    DeviceCleanupFns fns;
    uint32_t slot = 0;
    bool need_color = false;
    bool need_depth = false;
    bool need_motion = false;
    bool need_trans = false;
    bool need_react = false;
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
        if (motion_format != VK_FORMAT_UNDEFINED && pair.motion.image != VK_NULL_HANDLE &&
            (pair.motion.width != render_w || pair.motion.height != render_h ||
             pair.motion.format != motion_format)) {
            pool.retired.push_back(RetiredImage{pair.motion, gen});
            pair.motion = InternalImage{};
        }
        if (need_transparency && pair.transparency.image != VK_NULL_HANDLE &&
            (pair.transparency.width != render_w || pair.transparency.height != render_h ||
             pair.transparency.format != VK_FORMAT_R8_UNORM)) {
            pool.retired.push_back(RetiredImage{pair.transparency, gen});
            pair.transparency = InternalImage{};
        }
        if (need_reactive && pair.reactive.image != VK_NULL_HANDLE &&
            (pair.reactive.width != render_w || pair.reactive.height != render_h ||
             pair.reactive.format != VK_FORMAT_R8_UNORM)) {
            pool.retired.push_back(RetiredImage{pair.reactive, gen});
            pair.reactive = InternalImage{};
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
        need_motion = motion_format != VK_FORMAT_UNDEFINED && pair.motion.image == VK_NULL_HANDLE;
        need_trans = need_transparency && pair.transparency.image == VK_NULL_HANDLE;
        need_react = need_reactive && pair.reactive.image == VK_NULL_HANDLE;
        need_staging = need_display_staging && pair.display_staging.image == VK_NULL_HANDLE;
        if (!need_color && !need_depth && !need_motion && !need_trans && !need_react &&
            !need_staging) {
            *out_pair = pair;
        }
    }
    for (InternalImage& img : matured_retired) {
        DestroyInternalImage(fns, &img);
    }
    if (!need_color && !need_depth && !need_motion && !need_trans && !need_react && !need_staging) {
        return true;
    }

    InternalImage new_color;
    InternalImage new_depth;
    InternalImage new_motion;
    InternalImage new_trans;
    InternalImage new_react;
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
    if (need_motion &&
        !CreateInternalImage(fns, motion_format, render_w, render_h, false, false, &new_motion)) {
        if (need_color) {
            DestroyInternalImage(fns, &new_color);
        }
        if (need_depth) {
            DestroyInternalImage(fns, &new_depth);
        }
        return false;
    }
    if (need_trans && !CreateInternalImage(fns, VK_FORMAT_R8_UNORM, render_w, render_h, false,
                                           true, &new_trans)) {
        if (need_color) {
            DestroyInternalImage(fns, &new_color);
        }
        if (need_depth) {
            DestroyInternalImage(fns, &new_depth);
        }
        if (need_motion) {
            DestroyInternalImage(fns, &new_motion);
        }
        return false;
    }
    if (need_react && !CreateInternalImage(fns, VK_FORMAT_R8_UNORM, render_w, render_h, false,
                                           true, &new_react)) {
        if (need_color) {
            DestroyInternalImage(fns, &new_color);
        }
        if (need_depth) {
            DestroyInternalImage(fns, &new_depth);
        }
        if (need_motion) {
            DestroyInternalImage(fns, &new_motion);
        }
        if (need_trans) {
            DestroyInternalImage(fns, &new_trans);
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
        if (need_motion) {
            DestroyInternalImage(fns, &new_motion);
        }
        if (need_trans) {
            DestroyInternalImage(fns, &new_trans);
        }
        if (need_react) {
            DestroyInternalImage(fns, &new_react);
        }
        return false;
    }

    InternalImage orphan_color;
    InternalImage orphan_depth;
    InternalImage orphan_motion;
    InternalImage orphan_trans;
    InternalImage orphan_react;
    InternalImage orphan_staging;
    bool ok = false;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto dit = state.devices.find(device);
        if (dit == state.devices.end()) {
            orphan_color = new_color;
            orphan_depth = new_depth;
            orphan_motion = new_motion;
            orphan_trans = new_trans;
            orphan_react = new_react;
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
            if (need_motion) {
                if (pair.motion.image == VK_NULL_HANDLE) {
                    pair.motion = new_motion;
                } else {
                    orphan_motion = new_motion;
                }
            }
            if (need_trans) {
                if (pair.transparency.image == VK_NULL_HANDLE) {
                    pair.transparency = new_trans;
                } else {
                    orphan_trans = new_trans;
                }
            }
            if (need_react) {
                if (pair.reactive.image == VK_NULL_HANDLE) {
                    pair.reactive = new_react;
                } else {
                    orphan_react = new_react;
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
                 (motion_format == VK_FORMAT_UNDEFINED || pair.motion.image != VK_NULL_HANDLE) &&
                 (!need_transparency || pair.transparency.image != VK_NULL_HANDLE) &&
                 (!need_reactive || pair.reactive.image != VK_NULL_HANDLE) &&
                 (!need_display_staging || pair.display_staging.image != VK_NULL_HANDLE);
        }
    }
    if (orphan_color.image != VK_NULL_HANDLE) {
        DestroyInternalImage(fns, &orphan_color);
    }
    if (orphan_depth.image != VK_NULL_HANDLE) {
        DestroyInternalImage(fns, &orphan_depth);
    }
    if (orphan_motion.image != VK_NULL_HANDLE) {
        DestroyInternalImage(fns, &orphan_motion);
    }
    if (orphan_trans.image != VK_NULL_HANDLE) {
        DestroyInternalImage(fns, &orphan_trans);
    }
    if (orphan_react.image != VK_NULL_HANDLE) {
        DestroyInternalImage(fns, &orphan_react);
    }
    if (orphan_staging.image != VK_NULL_HANDLE) {
        DestroyInternalImage(fns, &orphan_staging);
    }
    return ok;
}

/// Creates the shared layout and both compute pipelines that turn a layer mask buffer into an
/// R8_UNORM image: the 1-bit-per-pixel transparency mask and the byte-value reactive mask. The
/// descriptors are per-slot because both unpacks are recorded into the same command buffer and
/// descriptors are sampled at execution time, not at record time.
bool EnsureUnpackResources(DeviceInternalPool& pool, VkDevice device) {
    if (pool.unpack_attempted) {
        return pool.unpack_pipeline != VK_NULL_HANDLE &&
               pool.reactive_unpack_pipeline != VK_NULL_HANDLE;
    }
    pool.unpack_attempted = true;
    const DeviceData& d = Device(device);
    if (d.create_descriptor_set_layout == nullptr || d.create_pipeline_layout == nullptr ||
        d.create_compute_pipelines == nullptr || d.create_shader_module == nullptr ||
        d.create_descriptor_pool == nullptr || d.allocate_descriptor_sets == nullptr) {
        return false;
    }
    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo dlci{};
    dlci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dlci.bindingCount = 2;
    dlci.pBindings = bindings;
    if (d.create_descriptor_set_layout(device, &dlci, nullptr, &pool.unpack_layout) !=
        VK_SUCCESS) {
        return false;
    }
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &pool.unpack_layout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (d.create_pipeline_layout(device, &plci, nullptr, &pool.unpack_pipe_layout) !=
        VK_SUCCESS) {
        return false;
    }
    const auto create_pipeline = [&](const uint32_t* code, uint32_t bytes, VkPipeline* out) {
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = bytes;
        smci.pCode = code;
        VkShaderModule mod = VK_NULL_HANDLE;
        if (d.create_shader_module(device, &smci, nullptr, &mod) != VK_SUCCESS) {
            return;
        }
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = pool.unpack_pipe_layout;
        d.create_compute_pipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, out);
        if (d.destroy_shader_module != nullptr) {
            d.destroy_shader_module(device, mod, nullptr);
        }
    };
    create_pipeline(BineShaderMods::Overlay::kTransparentUnpackCompData,
                    sizeof(BineShaderMods::Overlay::kTransparentUnpackCompData),
                    &pool.unpack_pipeline);
    create_pipeline(BineShaderMods::Overlay::kReactiveUnpackCompData,
                    sizeof(BineShaderMods::Overlay::kReactiveUnpackCompData),
                    &pool.reactive_unpack_pipeline);
    VkDescriptorPoolSize sizes[2]{
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * kInternalSlots},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * kInternalSlots},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 2 * kInternalSlots;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = sizes;
    if (d.create_descriptor_pool(device, &dpci, nullptr, &pool.unpack_pool) != VK_SUCCESS) {
        return false;
    }
    std::vector<VkDescriptorSetLayout> layouts(2 * kInternalSlots, pool.unpack_layout);
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = pool.unpack_pool;
    dsai.descriptorSetCount = 2 * kInternalSlots;
    dsai.pSetLayouts = layouts.data();
    VkDescriptorSet sets[2 * kInternalSlots]{};
    if (d.allocate_descriptor_sets(device, &dsai, sets) != VK_SUCCESS) {
        return false;
    }
    for (uint32_t i = 0; i < kInternalSlots; ++i) {
        pool.unpack_sets[i] = sets[i];
        pool.reactive_unpack_sets[i] = sets[kInternalSlots + i];
    }
    return pool.unpack_pipeline != VK_NULL_HANDLE &&
           pool.reactive_unpack_pipeline != VK_NULL_HANDLE;
}

bool UnpackReactiveMask(VkDevice device, VkCommandBuffer cmd, uint32_t render_w,
                        uint32_t render_h, const InternalImage& out_img) {
    const DeviceData& d = Device(device);
    const VkBuffer buf = DrsHeap::ReactiveMaskBuffer(device);
    const VkDeviceSize buf_sz = DrsHeap::ReactiveMaskSize(device);
    const VkDeviceSize used =
        static_cast<VkDeviceSize>(render_w) * render_h * sizeof(uint32_t);
    if (buf == VK_NULL_HANDLE || buf_sz == 0 || used == 0 || buf_sz < used ||
        out_img.image == VK_NULL_HANDLE || out_img.view == VK_NULL_HANDLE ||
        d.cmd_bind_pipeline == nullptr || d.cmd_bind_descriptor_sets == nullptr ||
        d.cmd_push_constants == nullptr || d.cmd_dispatch == nullptr ||
        d.cmd_pipeline_barrier == nullptr || d.cmd_fill_buffer == nullptr ||
        d.update_descriptor_sets == nullptr) {
        return false;
    }

    VkPipeline pipe = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        EnsureDevicePoolLocked(state, device);
        DeviceInternalPool& pool = state.devices[device];
        EnsureUnpackResources(pool, device);
        pipe = pool.reactive_unpack_pipeline;
        pipe_layout = pool.unpack_pipe_layout;
        set = pool.reactive_unpack_sets[pool.slot_cursor % kInternalSlots];
    }
    if (pipe == VK_NULL_HANDLE || pipe_layout == VK_NULL_HANDLE || set == VK_NULL_HANDLE) {
        return false;
    }

    const VkDescriptorBufferInfo buf_info{buf, 0, buf_sz};
    const VkDescriptorImageInfo img_info{VK_NULL_HANDLE, out_img.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = set;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[0].pBufferInfo = &buf_info;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = set;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[1].pImageInfo = &img_info;
    d.update_descriptor_sets(device, 2, writes, 0, nullptr);

    VkBufferMemoryBarrier buf_pre{};
    buf_pre.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    buf_pre.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    buf_pre.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    buf_pre.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    buf_pre.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    buf_pre.buffer = buf;
    buf_pre.offset = 0;
    buf_pre.size = used;

    VkImageMemoryBarrier img_pre{};
    img_pre.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    img_pre.srcAccessMask = 0;
    img_pre.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    img_pre.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    img_pre.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    img_pre.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    img_pre.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    img_pre.image = out_img.image;
    img_pre.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    d.cmd_pipeline_barrier(cmd,
                           VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &buf_pre, 1,
                           &img_pre);

    const uint32_t pc[4] = {render_w, render_h, render_w, 0};
    d.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    d.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &set, 0,
                               nullptr);
    d.cmd_push_constants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    d.cmd_dispatch(cmd, (render_w + 7) / 8, (render_h + 7) / 8, 1);

    VkImageMemoryBarrier img_post{};
    img_post.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    img_post.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    img_post.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    img_post.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    img_post.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    img_post.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    img_post.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    img_post.image = out_img.image;
    img_post.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    VkBufferMemoryBarrier buf_to_clear{};
    buf_to_clear.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    buf_to_clear.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    buf_to_clear.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    buf_to_clear.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    buf_to_clear.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    buf_to_clear.buffer = buf;
    buf_to_clear.offset = 0;
    buf_to_clear.size = used;

    d.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           0, 0, nullptr, 1, &buf_to_clear, 1, &img_post);

    d.cmd_fill_buffer(cmd, buf, 0, used, 0);

    VkBufferMemoryBarrier buf_cleared{};
    buf_cleared.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    buf_cleared.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    buf_cleared.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    buf_cleared.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    buf_cleared.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    buf_cleared.buffer = buf;
    buf_cleared.offset = 0;
    buf_cleared.size = used;

    d.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 1, &buf_cleared,
                           0, nullptr);
    return true;
}

bool UnpackTransparentMask(VkDevice device, VkCommandBuffer cmd, uint32_t render_w,
                           uint32_t render_h, uint32_t stride_px, const InternalImage& out_img) {
    const DeviceData& d = Device(device);
    const VkBuffer buf = DrsHeap::TransparentMaskBuffer(device);
    const VkDeviceSize buf_sz = DrsHeap::TransparentMaskSize(device);
    if (buf == VK_NULL_HANDLE || buf_sz == 0 || out_img.image == VK_NULL_HANDLE ||
        out_img.view == VK_NULL_HANDLE || d.cmd_bind_pipeline == nullptr ||
        d.cmd_bind_descriptor_sets == nullptr || d.cmd_push_constants == nullptr ||
        d.cmd_dispatch == nullptr || d.cmd_pipeline_barrier == nullptr ||
        d.cmd_fill_buffer == nullptr || d.update_descriptor_sets == nullptr) {
        return false;
    }

    VkPipeline pipe = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        EnsureDevicePoolLocked(state, device);
        DeviceInternalPool& pool = state.devices[device];
        EnsureUnpackResources(pool, device);
        pipe = pool.unpack_pipeline;
        pipe_layout = pool.unpack_pipe_layout;
        set = pool.unpack_sets[pool.slot_cursor % kInternalSlots];
    }
    if (pipe == VK_NULL_HANDLE || pipe_layout == VK_NULL_HANDLE || set == VK_NULL_HANDLE) {
        return false;
    }

    const VkDescriptorBufferInfo buf_info{buf, 0, buf_sz};
    const VkDescriptorImageInfo img_info{VK_NULL_HANDLE, out_img.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = set;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[0].pBufferInfo = &buf_info;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = set;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[1].pImageInfo = &img_info;
    d.update_descriptor_sets(device, 2, writes, 0, nullptr);

    VkBufferMemoryBarrier buf_pre{};
    buf_pre.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    buf_pre.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    buf_pre.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    buf_pre.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    buf_pre.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    buf_pre.buffer = buf;
    buf_pre.offset = 0;
    buf_pre.size = buf_sz;

    VkImageMemoryBarrier img_pre{};
    img_pre.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    img_pre.srcAccessMask = 0;
    img_pre.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    img_pre.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    img_pre.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    img_pre.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    img_pre.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    img_pre.image = out_img.image;
    img_pre.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    d.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &buf_pre, 1,
                           &img_pre);

    const uint32_t pc[4] = {render_w, render_h, stride_px, 0};
    d.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    d.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &set, 0,
                               nullptr);
    d.cmd_push_constants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    d.cmd_dispatch(cmd, (render_w + 7) / 8, (render_h + 7) / 8, 1);

    VkImageMemoryBarrier img_post{};
    img_post.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    img_post.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    img_post.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    img_post.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    img_post.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    img_post.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    img_post.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    img_post.image = out_img.image;
    img_post.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    VkBufferMemoryBarrier buf_to_clear{};
    buf_to_clear.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    buf_to_clear.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    buf_to_clear.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    buf_to_clear.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    buf_to_clear.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    buf_to_clear.buffer = buf;
    buf_to_clear.offset = 0;
    buf_to_clear.size = buf_sz;

    d.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           0, 0, nullptr, 1, &buf_to_clear, 1, &img_post);

    d.cmd_fill_buffer(cmd, buf, 0, buf_sz, 0);

    VkBufferMemoryBarrier buf_cleared{};
    buf_cleared.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    buf_cleared.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    buf_cleared.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    buf_cleared.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    buf_cleared.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    buf_cleared.buffer = buf;
    buf_cleared.offset = 0;
    buf_cleared.size = buf_sz;

    d.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 1, &buf_cleared,
                           0, nullptr);
    return true;
}

void DestroyDevicePoolResources(DeviceInternalPool& pool) {
    const DeviceCleanupFns& fns = pool.fns;
    const DeviceData& d = Device(fns.device);
    if (pool.unpack_pipeline != VK_NULL_HANDLE && fns.destroy_pipeline != nullptr) {
        fns.destroy_pipeline(fns.device, pool.unpack_pipeline, nullptr);
    }
    if (pool.reactive_unpack_pipeline != VK_NULL_HANDLE && fns.destroy_pipeline != nullptr) {
        fns.destroy_pipeline(fns.device, pool.reactive_unpack_pipeline, nullptr);
    }
    if (pool.unpack_pipe_layout != VK_NULL_HANDLE && d.destroy_pipeline_layout != nullptr) {
        d.destroy_pipeline_layout(fns.device, pool.unpack_pipe_layout, nullptr);
    }
    if (pool.unpack_layout != VK_NULL_HANDLE && d.destroy_descriptor_set_layout != nullptr) {
        d.destroy_descriptor_set_layout(fns.device, pool.unpack_layout, nullptr);
    }
    if (pool.unpack_pool != VK_NULL_HANDLE && d.destroy_descriptor_pool != nullptr) {
        d.destroy_descriptor_pool(fns.device, pool.unpack_pool, nullptr);
    }
    for (InternalPair& pair : pool.slots) {
        DestroyInternalImage(fns, &pair.color);
        DestroyInternalImage(fns, &pair.depth);
        DestroyInternalImage(fns, &pair.motion);
        DestroyInternalImage(fns, &pair.transparency);
        DestroyInternalImage(fns, &pair.reactive);
        DestroyInternalImage(fns, &pair.display_staging);
    }
    for (InternalImage& img : pool.saved_scene_depth) {
        DestroyInternalImage(fns, &img);
    }
    for (RetiredImage& entry : pool.retired) {
        DestroyInternalImage(fns, &entry.image);
    }
}

bool AcquireSavedSceneDepth(VkDevice device, uint32_t width, uint32_t height, VkFormat depth_format,
                            InternalImage* out_img) {
    if (device == VK_NULL_HANDLE || width == 0 || height == 0 ||
        depth_format == VK_FORMAT_UNDEFINED || out_img == nullptr) {
        return false;
    }
    DeviceCleanupFns fns;
    uint32_t slot = 0;
    bool need_create = false;
    std::vector<InternalImage> matured_retired;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        EnsureDevicePoolLocked(state, device);
        DeviceInternalPool& pool = state.devices[device];
        fns = pool.fns;
        const uint64_t gen = ++pool.generation;
        slot = pool.saved_depth_cursor++ % kInternalSlots;
        InternalImage& img = pool.saved_scene_depth[slot];
        if (img.image != VK_NULL_HANDLE &&
            (img.width != width || img.height != height || img.format != depth_format)) {
            pool.retired.push_back(RetiredImage{img, gen});
            img = InternalImage{};
        }
        for (auto it = pool.retired.begin(); it != pool.retired.end();) {
            if (gen >= it->retire_generation + kInternalSlots) {
                matured_retired.push_back(it->image);
                it = pool.retired.erase(it);
            } else {
                ++it;
            }
        }
        need_create = img.image == VK_NULL_HANDLE;
        if (!need_create) {
            *out_img = img;
        }
    }
    for (InternalImage& img : matured_retired) {
        DestroyInternalImage(fns, &img);
    }
    if (!need_create) {
        return true;
    }
    InternalImage new_img;
    if (!CreateInternalImage(fns, depth_format, width, height, true, false, &new_img)) {
        return false;
    }
    InternalImage orphan;
    bool ok = false;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto dit = state.devices.find(device);
        if (dit == state.devices.end()) {
            orphan = new_img;
        } else {
            InternalImage& img = dit->second.saved_scene_depth[slot];
            if (img.image == VK_NULL_HANDLE) {
                img = new_img;
                *out_img = img;
                ok = true;
            } else {
                orphan = new_img;
                *out_img = img;
                ok = true;
            }
        }
    }
    if (orphan.image != VK_NULL_HANDLE) {
        DestroyInternalImage(fns, &orphan);
    }
    return ok;
}

} // namespace BineShaderMods::DrsViewport
