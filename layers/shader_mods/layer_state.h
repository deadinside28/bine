// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: what the layer's modules share — the next layer's device functions and the
// mod files by module hash.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

namespace BineShaderMods {

/// Bitmask of Vulkan extensions and features actually enabled on VkDevice at vkCreateDevice time.
/// Forwarded to libbine_upscaler.so / libbine_upscaler_fsr4.so so backends verify enabled VkDevice
/// state (not just VkPhysicalDevice capabilities) without changing frame_plugin.h C ABI.
enum DeviceUpscalerCapBits : uint32_t {
    kDevCapKnown = 1u << 0,
    kDevCapComputeShaderDerivativesExt = 1u << 1,
    kDevCapComputeDerivativeGroupLinear = 1u << 2,
    kDevCapShaderFloat16 = 1u << 3,
    kDevCapShaderInt8 = 1u << 4,
    kDevCapShaderIntegerDotProduct = 1u << 5,
    kDevCapShaderInt16 = 1u << 6,
    kDevCapStorageImageExtendedFormats = 1u << 7,
    kDevCapStorageImageWriteWithoutFormat = 1u << 8,
    kDevCapSubgroupSizeControl = 1u << 9,
    kDevCapComputeFullSubgroups = 1u << 10,
};

/// The next layer's (or the driver's) device functions the layer calls.
struct DeviceData {
    PFN_vkGetDeviceProcAddr next_gdpa = nullptr;
    PFN_vkGetInstanceProcAddr next_gipa = nullptr;
    /// Device identity for a frame plugin (frame_plugin_host.h) and for frame records.
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    PFN_vkGetDeviceQueue get_device_queue = nullptr;
    PFN_vkGetDeviceQueue2 get_device_queue2 = nullptr;
    PFN_vkAllocateCommandBuffers allocate_command_buffers = nullptr;
    PFN_vkResetCommandPool reset_command_pool = nullptr;
    PFN_vkDestroyCommandPool destroy_command_pool = nullptr;
    PFN_vkCreateDescriptorPool create_descriptor_pool = nullptr;
    PFN_vkResetDescriptorPool reset_descriptor_pool = nullptr;
    PFN_vkDestroyDescriptorPool destroy_descriptor_pool = nullptr;
    PFN_vkUpdateDescriptorSetWithTemplate update_descriptor_set_with_template = nullptr;
    PFN_vkUpdateDescriptorSetWithTemplateKHR update_descriptor_set_with_template_khr = nullptr;
    PFN_vkCreateDescriptorUpdateTemplate create_descriptor_update_template = nullptr;
    PFN_vkCreateDescriptorUpdateTemplateKHR create_descriptor_update_template_khr = nullptr;
    PFN_vkDestroyDescriptorUpdateTemplate destroy_descriptor_update_template = nullptr;
    PFN_vkDestroyDescriptorUpdateTemplateKHR destroy_descriptor_update_template_khr = nullptr;
    // VKD3D-Proton / DX12 descriptor buffers (VK_EXT_descriptor_buffer). All optional: an
    // application or driver without the extension keeps them null and the trackers do nothing.
    PFN_vkCreateBuffer create_buffer = nullptr;
    PFN_vkDestroyBuffer destroy_buffer = nullptr;
    PFN_vkBindBufferMemory bind_buffer_memory = nullptr;
    PFN_vkBindBufferMemory2 bind_buffer_memory2 = nullptr;
    PFN_vkGetBufferDeviceAddress get_buffer_device_address = nullptr;
    PFN_vkGetBufferDeviceAddressKHR get_buffer_device_address_khr = nullptr;
    PFN_vkGetBufferDeviceAddressEXT get_buffer_device_address_ext = nullptr;
    PFN_vkMapMemory map_memory = nullptr;
    PFN_vkMapMemory2 map_memory2 = nullptr;
    PFN_vkMapMemory2KHR map_memory2_khr = nullptr;
    PFN_vkUnmapMemory unmap_memory = nullptr;
    PFN_vkUnmapMemory2 unmap_memory2 = nullptr;
    PFN_vkUnmapMemory2KHR unmap_memory2_khr = nullptr;
    PFN_vkFreeMemory free_memory = nullptr;
    PFN_vkCreateDescriptorSetLayout create_descriptor_set_layout = nullptr;
    PFN_vkDestroyDescriptorSetLayout destroy_descriptor_set_layout = nullptr;
    PFN_vkCreatePipelineLayout create_pipeline_layout = nullptr;
    PFN_vkDestroyPipelineLayout destroy_pipeline_layout = nullptr;
    PFN_vkGetDescriptorSetLayoutSizeEXT get_descriptor_set_layout_size_ext = nullptr;
    PFN_vkGetDescriptorSetLayoutBindingOffsetEXT get_descriptor_set_layout_binding_offset_ext =
        nullptr;
    PFN_vkGetDescriptorEXT get_descriptor_ext = nullptr;
    PFN_vkCmdBindDescriptorBuffersEXT cmd_bind_descriptor_buffers_ext = nullptr;
    PFN_vkCmdSetDescriptorBufferOffsetsEXT cmd_set_descriptor_buffer_offsets_ext = nullptr;
    PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements = nullptr;
#ifdef VK_EXT_descriptor_heap
    PFN_vkWriteResourceDescriptorsEXT write_resource_descriptors_ext = nullptr;
    PFN_vkWriteSamplerDescriptorsEXT write_sampler_descriptors_ext = nullptr;
    PFN_vkCmdBindResourceHeapEXT cmd_bind_resource_heap_ext = nullptr;
    PFN_vkCmdBindSamplerHeapEXT cmd_bind_sampler_heap_ext = nullptr;
    PFN_vkCmdPushDataEXT cmd_push_data_ext = nullptr;
#endif
    PFN_vkDestroyDevice destroy = nullptr;
    PFN_vkCreateShaderModule create_shader_module = nullptr;
    PFN_vkDestroyShaderModule destroy_shader_module = nullptr;
    PFN_vkCreateGraphicsPipelines create_graphics_pipelines = nullptr;
    PFN_vkCreateComputePipelines create_compute_pipelines = nullptr;
    PFN_vkCreateRayTracingPipelinesKHR create_ray_tracing_pipelines_khr = nullptr;
    PFN_vkDestroyPipeline destroy_pipeline = nullptr;
    PFN_vkCmdBindPipeline cmd_bind_pipeline = nullptr;
    PFN_vkQueuePresentKHR queue_present = nullptr;
    PFN_vkSetDebugUtilsObjectNameEXT set_object_name = nullptr;
    PFN_vkCreateRenderPass create_render_pass = nullptr;
    PFN_vkCreateRenderPass2 create_render_pass2 = nullptr;
    PFN_vkCreateRenderPass2KHR create_render_pass2_khr = nullptr;
    PFN_vkDestroyRenderPass destroy_render_pass = nullptr;

    // BINE_SHADER_FRAMES (shader_frames.h): frame hooks only; vkGetDeviceProcAddr gives the next
    // layer's functions instead when the variable is unset.
    PFN_vkCreateImage create_image = nullptr;
    PFN_vkDestroyImage destroy_image = nullptr;
    PFN_vkUpdateDescriptorSets update_descriptor_sets = nullptr;
    PFN_vkAllocateDescriptorSets allocate_descriptor_sets = nullptr;
    PFN_vkFreeDescriptorSets free_descriptor_sets = nullptr;
    PFN_vkCmdBindDescriptorSets cmd_bind_descriptor_sets = nullptr;
    PFN_vkCmdPushDescriptorSetKHR cmd_push_descriptor_set_khr = nullptr;
    // Push descriptors through a descriptor update template (DXVK d3d11 path) and the
    // maintenance6 variants. Without these the frame recorder cannot attribute pushed images and
    // the per-binding DRS variant never sees its mask.
    PFN_vkCmdPushDescriptorSetWithTemplateKHR cmd_push_descriptor_set_with_template_khr = nullptr;
#ifdef VK_VERSION_1_4
    PFN_vkCmdPushDescriptorSetWithTemplate cmd_push_descriptor_set_with_template = nullptr;
    PFN_vkCmdPushDescriptorSet2 cmd_push_descriptor_set2 = nullptr;
    PFN_vkCmdPushDescriptorSetWithTemplate2 cmd_push_descriptor_set_with_template2 = nullptr;
#endif
#ifdef VK_KHR_maintenance6
    PFN_vkCmdPushDescriptorSet2KHR cmd_push_descriptor_set2_khr = nullptr;
    PFN_vkCmdPushDescriptorSetWithTemplate2KHR cmd_push_descriptor_set_with_template2_khr =
        nullptr;
#endif
    // Root constants: a DX12 bindless heap passes element indices this way (descriptor_buffer_
    // tracker.h NotePushConstants).
    PFN_vkCmdPushConstants cmd_push_constants = nullptr;
#ifdef VK_VERSION_1_4
    PFN_vkCmdPushConstants2 cmd_push_constants2 = nullptr;
#endif
#ifdef VK_KHR_maintenance6
    PFN_vkCmdPushConstants2KHR cmd_push_constants2_khr = nullptr;
#endif
    // Vulkan 1.4 / maintenance6 descriptor commands: vkd3d-proton binds descriptor buffers with
    // the 2EXT/2 variants when the device supports them.
#ifdef VK_VERSION_1_4
    PFN_vkCmdBindDescriptorSets2 cmd_bind_descriptor_sets2 = nullptr;
#endif
#ifdef VK_KHR_maintenance6
    PFN_vkCmdBindDescriptorSets2KHR cmd_bind_descriptor_sets2_khr = nullptr;
#endif
#ifdef VK_EXT_descriptor_buffer
    PFN_vkCmdSetDescriptorBufferOffsets2EXT cmd_set_descriptor_buffer_offsets2_ext = nullptr;
#endif
    PFN_vkGetSwapchainImagesKHR get_swapchain_images = nullptr;
    PFN_vkCreateSwapchainKHR create_swapchain = nullptr;
    PFN_vkDestroySwapchainKHR destroy_swapchain = nullptr;
    PFN_vkCreateImageView create_image_view = nullptr;
    PFN_vkDestroyImageView destroy_image_view = nullptr;
    PFN_vkCreateFramebuffer create_framebuffer = nullptr;
    PFN_vkDestroyFramebuffer destroy_framebuffer = nullptr;
    PFN_vkBeginCommandBuffer begin_command_buffer = nullptr;
    PFN_vkEndCommandBuffer end_command_buffer = nullptr;
    PFN_vkResetCommandBuffer reset_command_buffer = nullptr;
    PFN_vkFreeCommandBuffers free_command_buffers = nullptr;
    PFN_vkCreateCommandPool create_command_pool = nullptr;
    PFN_vkCmdExecuteCommands cmd_execute_commands = nullptr;
    PFN_vkCmdSetViewport cmd_set_viewport = nullptr;
    PFN_vkCmdSetScissor cmd_set_scissor = nullptr;
    PFN_vkCmdSetViewportWithCount cmd_set_viewport_with_count = nullptr;
    PFN_vkCmdSetViewportWithCountEXT cmd_set_viewport_with_count_ext = nullptr;
    PFN_vkCmdSetScissorWithCount cmd_set_scissor_with_count = nullptr;
    PFN_vkCmdSetScissorWithCountEXT cmd_set_scissor_with_count_ext = nullptr;
    PFN_vkCmdPipelineBarrier cmd_pipeline_barrier = nullptr;
    PFN_vkCmdPipelineBarrier2 cmd_pipeline_barrier2 = nullptr;
    PFN_vkCmdPipelineBarrier2KHR cmd_pipeline_barrier2_khr = nullptr;
    PFN_vkCmdBeginRenderPass cmd_begin_render_pass = nullptr;
    PFN_vkCmdEndRenderPass cmd_end_render_pass = nullptr;
    PFN_vkCmdBeginRenderPass2 cmd_begin_render_pass2 = nullptr;
    PFN_vkCmdEndRenderPass2 cmd_end_render_pass2 = nullptr;
    PFN_vkCmdBeginRenderPass2KHR cmd_begin_render_pass2_khr = nullptr;
    PFN_vkCmdEndRenderPass2KHR cmd_end_render_pass2_khr = nullptr;
    PFN_vkCmdBeginRendering cmd_begin_rendering = nullptr;
    PFN_vkCmdEndRendering cmd_end_rendering = nullptr;
    PFN_vkCmdBeginRenderingKHR cmd_begin_rendering_khr = nullptr;
    PFN_vkCmdEndRenderingKHR cmd_end_rendering_khr = nullptr;
    PFN_vkCmdBindVertexBuffers cmd_bind_vertex_buffers = nullptr;
    PFN_vkCmdBindVertexBuffers2 cmd_bind_vertex_buffers2 = nullptr;
    PFN_vkCmdBindVertexBuffers2EXT cmd_bind_vertex_buffers2_ext = nullptr;
    PFN_vkCmdDraw cmd_draw = nullptr;
    PFN_vkCmdDrawIndexed cmd_draw_indexed = nullptr;
    PFN_vkCmdDrawIndirect cmd_draw_indirect = nullptr;
    PFN_vkCmdDrawIndexedIndirect cmd_draw_indexed_indirect = nullptr;
    PFN_vkCmdDrawIndirectCount cmd_draw_indirect_count = nullptr;
    PFN_vkCmdDrawIndexedIndirectCount cmd_draw_indexed_indirect_count = nullptr;
    PFN_vkCmdDrawIndirectCountKHR cmd_draw_indirect_count_khr = nullptr;
    PFN_vkCmdDrawIndexedIndirectCountKHR cmd_draw_indexed_indirect_count_khr = nullptr;
    PFN_vkCmdDispatch cmd_dispatch = nullptr;
    PFN_vkCmdDispatchIndirect cmd_dispatch_indirect = nullptr;
    PFN_vkCmdTraceRaysKHR cmd_trace_rays_khr = nullptr;
    PFN_vkCmdTraceRaysIndirectKHR cmd_trace_rays_indirect_khr = nullptr;
    PFN_vkCmdTraceRaysIndirect2KHR cmd_trace_rays_indirect2_khr = nullptr;
    PFN_vkCmdUpdateBuffer cmd_update_buffer = nullptr;
    PFN_vkCmdFillBuffer cmd_fill_buffer = nullptr;
    PFN_vkCmdCopyImage cmd_copy_image = nullptr;
    PFN_vkCmdCopyBufferToImage cmd_copy_buffer_to_image = nullptr;
    PFN_vkCmdBlitImage cmd_blit_image = nullptr;
    PFN_vkCmdClearAttachments cmd_clear_attachments = nullptr;
    PFN_vkCmdClearDepthStencilImage cmd_clear_depth_stencil_image = nullptr;
    bool fragment_stores_and_atomics = false;
    uint32_t upscaler_device_caps = 0;
    PFN_vkGetImageMemoryRequirements get_image_memory_requirements = nullptr;
    PFN_vkAllocateMemory allocate_memory = nullptr;
    PFN_vkBindImageMemory bind_image_memory = nullptr;
    PFN_vkCreateSemaphore create_semaphore = nullptr;
    PFN_vkDestroySemaphore destroy_semaphore = nullptr;
    PFN_vkCreateFence create_fence = nullptr;
    PFN_vkDestroyFence destroy_fence = nullptr;
    PFN_vkWaitForFences wait_for_fences = nullptr;
    PFN_vkResetFences reset_fences = nullptr;
    PFN_vkQueueSubmit queue_submit = nullptr;
    PFN_vkQueueSubmit2 queue_submit2 = nullptr;
    PFN_vkQueueSubmit2KHR queue_submit2_khr = nullptr;
};

namespace detail {

struct DeviceTlsCache {
    const void* key = nullptr;
    DeviceData* ptr = nullptr;
    uint64_t epoch = 0;
};

extern thread_local DeviceTlsCache g_device_cache;
/// Bumped whenever a device is registered or destroyed, so a cached dispatch key cannot outlive
/// its DeviceData.
extern std::atomic<uint64_t> g_device_epoch;

/// Device()'s slow path: takes the shared lock and fills the per-thread cache.
DeviceData& DeviceSlow(void* key);

} // namespace detail

/// The device data of `handle` (a VkDevice, VkQueue or VkCommandBuffer: one dispatch key).
/// The map is only searched on a cache miss (a different dispatch key or a new device epoch), so
/// the per-command path is one thread-local compare and one relaxed atomic load.
inline DeviceData& Device(const void* handle) {
    void* const key = *static_cast<void* const*>(handle);
    const uint64_t epoch = detail::g_device_epoch.load(std::memory_order_acquire);
    detail::DeviceTlsCache& cache = detail::g_device_cache;
    if (cache.epoch == epoch && cache.key == key && cache.ptr != nullptr) {
        return *cache.ptr;
    }
    return detail::DeviceSlow(key);
}

/// A module's hash: the name of its dump and of the mod that replaces it.
uint64_t HashCode(const uint32_t* code, size_t bytes);

/// The mod's SPIR-V for `hash`: dir/<name>.spv when the frontend named the module (shader_names.h),
/// else dir/<hash>.spv; empty when BINE_SHADER_MODS has neither or it is not SPIR-V.
std::vector<uint32_t> ReadMod(uint64_t hash);

/// Built-in zero-allocation CPU telemetry sampled only at frame/pass/submit/present/input
/// boundaries via CLOCK_MONOTONIC (never on per-draw hooks).
namespace CpuTelemetry {

struct Snapshot {
    uint32_t layer_cpu_us = 0;
    uint32_t submit_us = 0;
    uint32_t present_us = 0;
    uint32_t input_us = 0;
    uint32_t upscale_us = 0;
};

uint64_t MonoNs() noexcept;
void AddPassNs(uint64_t ns) noexcept;
void AddUpscaleNs(uint64_t ns) noexcept;
uint64_t NestedUpscaleNs() noexcept;
void AddSubmitNs(uint64_t ns) noexcept;
void AddPresentNs(uint64_t ns) noexcept;
void AddInputNs(uint64_t ns) noexcept;
void OnPresentBoundary() noexcept;
Snapshot Read() noexcept;

} // namespace CpuTelemetry

} // namespace BineShaderMods

namespace BineShaderMods {

/// The layer's messages: to BINE_SHADER_MODS_LOG=file when set (a frontend such as Wine may not
/// pass the game's stderr on), else to stderr.
[[gnu::format(printf, 1, 2)]] void Log(const char* format, ...);

} // namespace BineShaderMods
