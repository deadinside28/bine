// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: descriptor update templates and VK_EXT_descriptor_buffer (DX12 through
// vkd3d-proton). The frame recorder (shader_frames.h) only sees vkUpdateDescriptorSets and
// vkCmdBindDescriptorSets; D3D12 translation uses neither for most resources:
//
//   * vkUpdateDescriptorSetWithTemplate writes VkDescriptorImageInfo at template offsets;
//     descriptor_buffer_tracker.h keeps the template entries so the layer can read the real views.
//   * VK_EXT_descriptor_buffer writes opaque descriptor bytes into a mapped buffer and binds the
//     buffer/set offsets. The layer remembers the image view behind every descriptor it saw being
//     built by vkGetDescriptorEXT (XXH3-64 of the opaque bytes), tracks the buffer's device address
//     and host mapping, and resolves the bound bytes back to VkImageView when a pass is recorded.
//   * A DX12 bindless heap has no per-element Vulkan binding: the shader receives heap indices in
//     root constants (vkCmdPushConstants). The tracker snapshots those bytes per command buffer so
//     DescriptorBufferImages() can probe the pushed indices in addition to its bounded sampling.
//
// No Vulkan object is created here: the module is a bookkeeping layer over handles. All calls are
// no-ops when the extension or the functions are absent (an application that never enables
// descriptor buffers pays nothing).

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <vulkan/vulkan.h>

namespace BineShaderMods::Descriptors {

/// Device functions the tracker may call itself (lazily, when a pipeline layout/set is bound).
struct Dispatch {
    PFN_vkGetDescriptorSetLayoutSizeEXT get_layout_size = nullptr;
    PFN_vkGetDescriptorSetLayoutBindingOffsetEXT get_binding_offset = nullptr;
    PFN_vkGetDescriptorEXT get_descriptor = nullptr;
};

void SetDispatch(VkDevice device, const Dispatch& dispatch);

/// The descriptor size of `type` from VkPhysicalDeviceDescriptorBufferPropertiesEXT (0 if unknown).
void NoteDescriptorSizes(const VkPhysicalDeviceDescriptorBufferPropertiesEXT& properties);
size_t DescriptorSize(VkDescriptorType type);

/// Image descriptor types a VK_DESCRIPTOR_TYPE_MUTABLE_EXT binding allows
/// (VkMutableDescriptorTypeListEXT).
enum MutableImageBit : uint32_t {
    kMutableSampledImage = 1u << 0,
    kMutableStorageImage = 1u << 1,
    kMutableCombinedImageSampler = 1u << 2,
    kMutableInputAttachment = 1u << 3,
};

/// One image binding of a descriptor buffer set layout, as far as the tracker needs it.
struct LayoutBinding {
    uint32_t binding = 0;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
    uint32_t count = 0;
    VkDeviceSize offset = 0;
    bool offset_known = false;
    /// VK_DESCRIPTOR_TYPE_MUTABLE_EXT: elements are opaque descriptors of any type in the list, so
    /// the element stride is the largest descriptor size of the list, not one image type's size.
    bool is_mutable = false;
    uint32_t mutable_image_mask = 0; ///< MutableImageBit values in the binding's type list
    size_t mutable_stride = 0;       ///< offset between mutable array elements
};

// --- vkCreateDescriptorUpdateTemplate --------------------------------------
struct UpdateTemplateEntry {
    uint32_t binding = 0;
    uint32_t count = 0;
    uint32_t dst_array_element = 0; // partial array updates must replace the same range
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
    size_t offset = 0;
    size_t stride = 0;
};

struct TemplateFastInfo {
    VkDevice device = VK_NULL_HANDLE;
    VkPipelineBindPoint bind_point = VK_PIPELINE_BIND_POINT_MAX_ENUM;
    bool has_image_entries = false;
    bool has_uniform_entries = false;
    std::vector<UpdateTemplateEntry> entries;
};

void NoteUpdateTemplate(VkDevice device, VkDescriptorUpdateTemplate descriptor_template,
                        const VkDescriptorUpdateTemplateCreateInfo* info);
void ForgetUpdateTemplate(VkDescriptorUpdateTemplate descriptor_template);
const TemplateFastInfo* LookupTemplateFast(VkDescriptorUpdateTemplate descriptor_template);
/// The entries of a template, shared: the caller iterates them while another thread may destroy the
/// template (vkDestroyDescriptorUpdateTemplate erases the map node at once, not at device teardown).
std::shared_ptr<const std::vector<UpdateTemplateEntry>> UpdateTemplate(
    VkDescriptorUpdateTemplate descriptor_template);
/// Pipeline bind point recorded with the template (VK_PIPELINE_BIND_POINT_MAX_ENUM when the
/// template is unknown). vkCmdPushDescriptorSetWithTemplate* carries no bind point: the template
/// decides whether the pushed set belongs to graphics or compute.
VkPipelineBindPoint UpdateTemplateBindPoint(VkDescriptorUpdateTemplate descriptor_template);

// --- VK_EXT_descriptor_buffer ----------------------------------------------
void NoteBuffer(VkDevice device, VkBuffer buffer, const VkBufferCreateInfo* info);
void ForgetBuffer(VkBuffer buffer);
void NoteBufferMemory(VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset);
void NoteBufferAddress(VkBuffer buffer, VkDeviceAddress address);
void NoteMemoryMap(VkDeviceMemory memory, void* pointer, VkDeviceSize offset, VkDeviceSize size);
void ForgetMemoryMap(VkDeviceMemory memory);

void NoteDescriptorSetLayout(VkDevice device, VkDescriptorSetLayout set_layout,
                             const VkDescriptorSetLayoutCreateInfo* info);
void ForgetDescriptorSetLayout(VkDescriptorSetLayout set_layout);
void NoteSetLayoutBindingOffset(VkDescriptorSetLayout set_layout, uint32_t binding,
                                VkDeviceSize offset);
void NoteSetLayoutSize(VkDescriptorSetLayout set_layout, VkDeviceSize size);
void NotePipelineLayout(VkDevice device, VkPipelineLayout pipeline_layout,
                        const VkPipelineLayoutCreateInfo* info);
void ForgetPipelineLayout(VkPipelineLayout pipeline_layout);

/// The bytes of one descriptor as vkGetDescriptorEXT wrote them and the image they encode.
void NoteDescriptor(VkDescriptorType type, const void* bytes, size_t size, VkImageView view,
                    VkImageLayout layout);
/// The bytes of one uniform-buffer descriptor as vkGetDescriptorEXT wrote them and its GPU VA.
void NoteUniformDescriptor(VkDescriptorType type, const void* bytes, size_t size,
                           VkDeviceAddress address, VkDeviceSize range);
/// Removes any cached descriptor entries referencing `view` (vkDestroyImageView).
void ForgetImageView(VkDevice device, VkImageView view);
bool ResolveDescriptor(const void* bytes, size_t size, VkImageView* view, VkImageLayout* layout);

void BeginCommandBuffer(VkCommandBuffer command_buffer);
void ForgetCommandBuffer(VkCommandBuffer command_buffer);
/// Snapshots the root constants pushed for a bound descriptor-buffer pipeline; a bindless index
/// reaches the shader this way. `offset` is a byte offset into the push-constant block.
void NotePushConstants(VkCommandBuffer command_buffer, uint32_t offset, uint32_t size,
                       const void* values);
void BindDescriptorBuffers(VkCommandBuffer command_buffer, uint32_t count,
                           const VkDescriptorBufferBindingInfoEXT* bindings);
void SetDescriptorBufferOffsets(VkCommandBuffer command_buffer, VkPipelineBindPoint bind_point,
                                VkPipelineLayout layout, uint32_t first_set, uint32_t set_count,
                                const uint32_t* buffer_indices, const VkDeviceSize* offsets);
/// vkCmdSetDescriptorBufferOffsets2EXT: the same bookkeeping, counted separately in the stats.
void SetDescriptorBufferOffsets2(VkCommandBuffer command_buffer, VkPipelineBindPoint bind_point,
                                 VkPipelineLayout layout, uint32_t first_set, uint32_t set_count,
                                 const uint32_t* buffer_indices, const VkDeviceSize* offsets);

/// One image resolved from the descriptor buffers bound at `bind_point`.
struct BoundImage {
    VkImageView view = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool storage = false;
    uint32_t set = 0;
    uint32_t binding = 0;
};

/// Resolves the descriptor-buffer sets bound for `bind_point` into image views. Bounded work: at
/// most 128 probe elements per binding (pushed indices, 32 head elements and evenly spaced samples
/// that always include the last element) and 256 images per call. Standard image bindings and
/// VK_DESCRIPTOR_TYPE_MUTABLE_EXT bindings whose list allows images are both resolved.
void DescriptorBufferImages(VkCommandBuffer command_buffer, VkPipelineBindPoint bind_point,
                            VkPipelineLayout layout, std::vector<BoundImage>* images);

/// One uniform buffer resolved from the descriptor buffers bound at `bind_point`.
struct BoundUniform {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize range = 0;
    uint32_t set = 0;
    uint32_t binding = 0;
};

/// Resolves uniform-buffer descriptors from the descriptor-buffer sets bound for `bind_point`.
void DescriptorBufferUniforms(VkCommandBuffer command_buffer, VkPipelineBindPoint bind_point,
                              VkPipelineLayout layout, std::vector<BoundUniform>* uniforms);

/// BINE_DESC_BUFFER_STATS=1 diagnostics: a one-line counter block of the descriptor-buffer path
/// (plus the first unique compute-miss push dwords and mutable bindings) written through Log().
/// Read once; off by default, so the counters cost one static branch when unset.
bool StatsEnabled();
/// Classification of one vkGetDescriptorEXT call (the layer reports it even when the descriptor is
/// not cached: a null view still consumes a call of an image type).
void NoteGetDescriptor(VkDescriptorType type);
/// Writes the summary once per process (frame capture window end and device teardown call it).
void PrintStats();

/// Drops every record that belongs to the device (vkDestroyDevice).
void ForgetDevice(VkDevice device);

/// Drops every record (test helper; a process runs one layer instance in practice).
void Reset();

} // namespace BineShaderMods::Descriptors
