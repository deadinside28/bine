// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods, BINE_SHADER_FRAMES=N[:K]: what the shader modules are used for in a frame.
// The layer records render passes, draws, dispatches, the images behind their views and the
// descriptor bindings they read and write into a per-command-buffer context, merges the contexts
// at vkQueueSubmit(2) in submission order, and writes one frame at each present between the N-th
// and (N+K-1)-th vkQueuePresentKHR into BINE_SHADER_CATALOG:
//
//   {"type":"frame_pass",...}       a render pass / dynamic-rendering pass: formats, size,
//                                  load/store, whether a target is a swapchain image, position
//   {"type":"frame_pipeline",...}   a pipeline in that pass: module hashes/names, draws,
//                                  vertices/indices/instances, indexed/indirect, full-screen
//                                  triangle, roles
//   {"type":"frame_dispatch",...}   a dispatch outside a pass: pipeline and group counts
//   {"type":"frame_contract",...}   a frame pipeline contract (frame_contract.h): scenario,
//                                  active role, channel qualities, plugin status
//
// The frame lines need BINE_SHADER_CATALOG: they are appended to that file. Without the catalog a
// frame plugin (BINE_FRAME_PIPELINE_PLUGIN, mode != off) still turns the capture on for every
// frame (1..inf), and the module/pipeline/pass facts the roles and contracts are built from are
// kept in memory only: no JSONL is written. BINE_SHADER_FRAMES=N[:K] keeps the test window and is
// ignored only when no catalog names a file (no consumer). Closed frames drop their pass/dispatch
// records; only a scene summary (scale/HDR) survives into the next frame. With neither a plugin
// nor BINE_SHADER_FRAMES the layer's vkGetDeviceProcAddr returns the next layer's functions
// instead of the frame hooks.
//
// BINE_SHADER_FRAMES_SWAPCHAIN=last is a test-only fallback for a headless client without a
// swapchain: the last pass of the frame is taken as the final/swapchain target, and a frame is
// closed at vkQueueSubmit (there is no present to close it).

#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "descriptor_buffer_tracker.h"
#include "drs_perf_flags.h"
#include "shader_roles.h"

namespace BineShaderMods::Frames {

namespace detail {
// Capture settings published once by Settings(): the hot hooks only load these atomics while the
// capture is off instead of entering the lazy Settings() initializer on every draw/bind.
extern std::atomic<bool> g_initialized;
extern std::atomic<bool> g_capture_on;
extern std::atomic<bool> g_capture_endless;
extern std::atomic<bool> g_drs_lightweight;
bool EnabledSlow();
bool EnabledEndless();
bool RecordingActive();
bool RecordingSlow();
} // namespace detail

/// Whether the frame capture is on: BINE_SHADER_FRAMES=N[:K] (windowed) or a frame plugin without
/// it (every frame, in memory only unless BINE_SHADER_CATALOG also names a file).
inline bool Enabled() {
    if (!detail::g_initialized.load(std::memory_order_acquire)) {
        return detail::EnabledSlow(); // first call: builds Settings()
    }
    if (!detail::g_capture_on.load(std::memory_order_relaxed)) {
        return false;
    }
    return detail::g_capture_endless.load(std::memory_order_relaxed)
               ? detail::EnabledEndless()
               : true;
}

/// True when non-lightweight frame capture/interception is active (BindPipeline, Draw*, Dispatch*,
/// Submit* are pure no-ops in drs_lightweight mode).
inline bool InterceptActive() {
    if (!detail::g_initialized.load(std::memory_order_acquire)) {
        return detail::EnabledSlow() && !detail::g_drs_lightweight.load(std::memory_order_relaxed);
    }
    if (!detail::g_capture_on.load(std::memory_order_relaxed) ||
        detail::g_drs_lightweight.load(std::memory_order_relaxed)) {
        return false;
    }
    return detail::g_capture_endless.load(std::memory_order_relaxed)
               ? detail::EnabledEndless()
               : true;
}
/// True when full frame pass/draw/pipeline/barrier capture is active (false in drs_lightweight
/// mode when BINE_DRS_FRAMES_SKIP_UNUSED=1).
inline bool FullCaptureEnabled() {
    if (detail::g_initialized.load(std::memory_order_acquire) &&
        DrsPerf::FramesSkipUnused() &&
        detail::g_drs_lightweight.load(std::memory_order_relaxed)) {
        return false;
    }
    if (!Enabled()) {
        return false;
    }
    return !(DrsPerf::FramesSkipUnused() &&
             detail::g_drs_lightweight.load(std::memory_order_relaxed));
}
/// True while command buffers should still be recorded for the active capture window or plugin.
inline bool Recording() {
    if (!detail::g_initialized.load(std::memory_order_acquire)) {
        return detail::RecordingSlow();
    }
    return detail::g_capture_on.load(std::memory_order_relaxed) && detail::RecordingActive();
}
/// True when `frame` is inside the configured `BINE_SHADER_FRAMES=N[:K]` window (or on every frame
/// when `BINE_SHADER_FRAMES` is not set), so `frame_contract` JSONL lines are only written inside
/// the requested window.
bool CapturingContract(uint64_t frame);
/// True after a windowed BINE_SHADER_FRAMES capture has written its last frame.
bool Finished();

// Command buffer state (vkBeginCommandBuffer / vkResetCommandBuffer).
void BeginCommandBuffer(VkCommandBuffer command_buffer);
void ResetCommandBuffer(VkCommandBuffer command_buffer);
void ForgetCommandBuffer(VkCommandBuffer command_buffer);

// Passes, in recording order.
void BeginRenderPass(VkCommandBuffer command_buffer, const VkRenderPassBeginInfo* info);
void EndRenderPass(VkCommandBuffer command_buffer);
void BeginRendering(VkCommandBuffer command_buffer, const VkRenderingInfo* info);
void EndRendering(VkCommandBuffer command_buffer);

// Pipeline and draw state. The graphics and compute bind points are separate in Vulkan, so a
// compute bind between two graphics draws must not change which pipeline the next draw uses.
// Draw*/Dispatch* return true when an active frame plugin took the pass over and the layer must
// not record the original command (frame_intercept.h).
void BindPipeline(VkCommandBuffer command_buffer, VkPipelineBindPoint bind_point,
                  VkPipeline pipeline);
void BindVertexBuffers(VkCommandBuffer command_buffer, uint32_t first, uint32_t count,
                       const VkBuffer* buffers);
bool Draw(VkCommandBuffer command_buffer, uint32_t vertex_count, uint32_t instance_count,
          bool indexed);
bool DrawIndirect(VkCommandBuffer command_buffer, bool indexed, uint32_t draw_count);
bool DrawIndirectCount(VkCommandBuffer command_buffer, bool indexed);
bool Dispatch(VkCommandBuffer command_buffer, uint32_t group_x, uint32_t group_y,
              uint32_t group_z);
bool DispatchIndirect(VkCommandBuffer command_buffer);
/// vkCmdTraceRaysKHR / vkCmdTraceRaysIndirectKHR / vkCmdTraceRaysIndirect2KHR: recorded as a
/// dispatch with the RAY_TRACING bind point's pipeline and the ray grid as its extent. The return
/// value has the same "a frame plugin replaced it" meaning as Dispatch.
bool TraceRays(VkCommandBuffer command_buffer, uint32_t width, uint32_t height, uint32_t depth);
bool TraceRaysIndirect(VkCommandBuffer command_buffer);

// Resources the frame facts need: image formats/extents, swapchain images, the views/framebuffers
// that point at them, and descriptor bindings (which image a pass reads or writes).
void NoteImage(VkImage image, const VkImageCreateInfo* info);
void ForgetImage(VkImage image);
void NoteSwapchain(VkSwapchainKHR swapchain, const VkSwapchainCreateInfoKHR* info);
void ForgetSwapchain(VkSwapchainKHR swapchain);
void NoteSwapchainImages(VkSwapchainKHR swapchain, uint32_t count, const VkImage* images);
void NoteImageView(VkImageView view, VkImage image, VkFormat format,
                   const VkImageSubresourceRange* subresource = nullptr);
void ForgetImageView(VkImageView view);
void NoteFramebuffer(VkFramebuffer framebuffer, uint32_t count, const VkImageView* views);
void ForgetFramebuffer(VkFramebuffer framebuffer);
void NoteDescriptorWrites(VkDevice device, uint32_t count, const VkWriteDescriptorSet* writes);
/// One vkUpdateDescriptorSetWithTemplate entry: `count` VkDescriptorImageInfo at `image_info`,
/// `stride` bytes apart (0 means tightly packed). Non-image types remove their range.
void NoteDescriptorImages(VkDevice device, VkDescriptorSet set, uint32_t binding, uint32_t first,
                          uint32_t count, VkDescriptorType type, const void* image_info,
                          size_t stride);
/// Batched vkUpdateDescriptorSetWithTemplate update: processes all `entries` under one lock.
void NoteDescriptorTemplateUpdate(VkDevice device, VkDescriptorSet set,
                                  const Descriptors::UpdateTemplateEntry* entries,
                                  size_t entry_count, const void* data);
void RemoveDescriptorRange(VkDescriptorSet set, uint32_t binding, uint32_t first, uint32_t count);
void CopyDescriptorSets(VkDevice device, uint32_t count, const VkCopyDescriptorSet* copies);
void ForgetDescriptorSet(VkDescriptorSet set);
void BindDescriptorSets(VkCommandBuffer command_buffer, VkPipelineBindPoint bind_point,
                        VkPipelineLayout layout, uint32_t first_set, uint32_t count,
                        const VkDescriptorSet* sets, uint32_t dynamic_offset_count,
                        const uint32_t* dynamic_offsets);
void PushDescriptorSet(VkCommandBuffer command_buffer, VkPipelineBindPoint bind_point,
                       VkPipelineLayout layout, uint32_t set, uint32_t count,
                       const VkWriteDescriptorSet* writes);
/// vkCmdPushDescriptorSetWithTemplateKHR / ...2KHR: the template describes which bindings pData
/// writes. DXVK updates its pushed sets this way, so without it the recorder sees no sampled image
/// and the per-binding DRS rewrite has no mask to match. Returns true when at least one image
/// descriptor slot may have changed (or when the template could not be inspected).
bool PushDescriptorSetWithTemplate(VkCommandBuffer command_buffer,
                                   VkPipelineBindPoint bind_point, VkPipelineLayout layout,
                                   uint32_t set, VkDescriptorUpdateTemplate descriptor_template,
                                   const void* data);

// Dynamic viewport/scissor: a composite pass may write the scene into a sub-rectangle of a wider
// output (pillarbox). Static state comes from the pipeline snapshot; these record the dynamic one.
void SetViewport(VkCommandBuffer command_buffer, uint32_t first, uint32_t count,
                 const VkViewport* viewports);
void SetScissor(VkCommandBuffer command_buffer, uint32_t first, uint32_t count,
                const VkRect2D* scissors);

// Image layout transitions recorded by the game, so a pass that runs after an earlier pass knows
// the current layout of the scene colour/depth it reads. Also updated at render-pass boundaries.
void ImageBarriers(uint32_t count, const VkImageMemoryBarrier* barriers);
void ImageBarriers2(uint32_t count, const VkImageMemoryBarrier2* barriers);

// Pool lifetime: a game or a translator (DXVK, vkd3d-proton) resets or destroys command and
// descriptor pools per frame; the recorded bindings/command records of their children must go with
// them instead of growing for the whole session.
void NoteCommandBuffers(VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers);
void ReleaseCommandBuffers(VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers);
void ResetCommandPool(VkCommandPool pool);
void ForgetCommandPool(VkCommandPool pool);
void NoteDescriptorSets(VkDescriptorPool pool, uint32_t count, const VkDescriptorSet* sets);
void ReleaseDescriptorSets(VkDescriptorPool pool, uint32_t count, const VkDescriptorSet* sets);
void ResetDescriptorPool(VkDescriptorPool pool);
void ForgetDescriptorPool(VkDescriptorPool pool);

// Frame boundary: submissions in order, then the present that closes the frame.
void Submit(uint32_t count, const VkSubmitInfo* infos);
void Submit2(uint32_t count, const VkSubmitInfo2* infos);
void Present();

/// Drops all recorded state (device destruction); the capture is process-wide, so a new device
/// starts from present 1 again only when BINE_SHADER_FRAMES is still set.
void Reset();

/// Drops the command records that belong to one VkDevice (a probe device that is destroyed while
/// the real device keeps running must not reset the process-wide capture).
void ForgetDevice(VkDevice device);

/// One image of a recorded pass or descriptor binding, as the frame pipeline sees it.
struct FrameImage {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    /// For images reached through a descriptor: the (set, binding) the shader samples. `set` is
    /// UINT32_MAX for attachments, framebuffer views and bindings the tracker could not attribute;
    /// the DRS per-binding UV rewrite only patches descriptors it can name.
    uint32_t set = UINT32_MAX;
    uint32_t binding = 0;
};

/// Device dispatch information for a frame plugin (frame_plugin_host.h). The proc-addr pointers
/// are the next layer's/driver's, so a plugin calling them cannot re-enter the layer.
struct FrameDeviceInfo {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr;
    PFN_vkGetDeviceProcAddr get_device_proc_addr = nullptr;
    // A graphics insertion outside the render pass needs its own secondary command buffer: the
    // plugin must not record a dispatch inside the game's pass, so the layer records it into a
    // secondary buffer and executes it at the pass end.
    PFN_vkCreateCommandPool create_command_pool = nullptr;
    PFN_vkDestroyCommandPool destroy_command_pool = nullptr;
    PFN_vkAllocateCommandBuffers allocate_command_buffers = nullptr;
    PFN_vkBeginCommandBuffer begin_command_buffer = nullptr;
    PFN_vkEndCommandBuffer end_command_buffer = nullptr;
    PFN_vkCmdExecuteCommands cmd_execute_commands = nullptr;
};

/// One uniform buffer descriptor bound to a pass (Scenario 4 camera UBO tracking). `offset` is the
/// VkDescriptorBufferInfo offset; CollectUniforms adds the dynamic offset recorded at
/// vkCmdBindDescriptorSets, so the camera reader sees the game's actual slice.
struct FrameUniform {
    uint32_t set = 0;
    uint32_t binding = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize range = 0;
    bool dynamic = false;
};

struct SharedCameraData {
    bool valid = false;
    bool has_view = false;
    bool has_proj = false;
    uint32_t set = 0;
    uint32_t binding = 0;
    uint64_t buffer = 0;
    uint64_t offset = 0;
    float view[16] = {0.0f};
    float proj[16] = {0.0f};
    float vp[16] = {0.0f};
};

/// Everything one recorded pass/dispatch tells the frame pipeline: where it sits in the frame,
/// its pipeline roles, its attachments and its bound images. Built under the recorder's lock and
/// handed to frame_intercept.h.
struct FrameInterceptInput {
    bool valid = false;
    bool is_dispatch = false;
    /// A graphics pass whose draws the layer is prepared to replace after the render pass ends.
    /// The contract then omits IN_RENDER_PASS and `command_buffer` is the plugin's secondary buffer.
    bool deferred = false;
    bool is_ray_tracing = false;
    uint64_t frame = 0;
    bool has_jitter_frame = false;
    uint64_t jitter_frame = 0;
    uint32_t pass = 0;      ///< 1-based graphics pass; 0 for a dispatch
    uint32_t passes = 0;    ///< passes recorded in this command buffer so far
    uint32_t after_pass = 0; ///< graphics passes completed before a dispatch
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t swapchain_width = 0;
    uint32_t swapchain_height = 0;
    bool swapchain_target = false;
    bool final_pass = false;
    bool had_hdr_scene = false;
    bool duplicate_scene_frame = false;
    /// Immutable scene snapshot locked before the first 3D draw of the scene.
    bool has_scene_snapshot = false;
    bool scene_is_native_aa = false;
    bool scene_force_history_reset = false;
    uint32_t snapshot_render_width = 0;
    uint32_t snapshot_render_height = 0;
    uint32_t snapshot_display_width = 0;
    uint32_t snapshot_display_height = 0;
    /// Actual jitter applied to rendered 3D scene draws (honest registration; 0,0 if suppressed).
    bool has_applied_jitter = false;
    bool jitter_was_applied = false;
    float applied_jitter_px[2] = {0.0f, 0.0f};
    float applied_prev_jitter_px[2] = {0.0f, 0.0f};
    uint32_t dispatch_groups[3] = {0, 0, 0};
    /// Geometry of the first draw of a graphics pass (a composite is a tiny fullscreen draw).
    uint32_t draw_vertices = 0;
    uint32_t draw_instances = 0;
    bool draw_indexed = false;
    /// The pass's dynamic viewport/scissor, or the pipeline's static state. Pixel convention:
    /// x/y is the top-left, width/height are positive; `viewport_known` is false when neither
    /// state was observed.
    bool viewport_known = false;
    bool viewport_y_flipped = false;
    float viewport_x = 0.0f;
    float viewport_y = 0.0f;
    float viewport_width = 0.0f;
    float viewport_height = 0.0f;
    bool scissor_known = false;
    int32_t scissor_x = 0;
    int32_t scissor_y = 0;
    uint32_t scissor_width = 0;
    uint32_t scissor_height = 0;
    /// The most recent earlier pass in this frame with a colour target and depth (the 3D scene a
    /// composite/tonemap pass reads). Used when descriptor tracking did not expose a sampled
    /// colour: the pass attachments are still an exact observation.
    bool has_scene_color = false;
    FrameImage scene_color;
    bool has_scene_depth = false;
    FrameImage scene_depth;
    bool has_scene_motion = false;
    bool scene_motion_is_object_override = false;
    FrameImage scene_motion;
    bool has_scene_transparency_compose = false;
    FrameImage scene_transparency_compose;
    bool has_scene_reactive = false;
    FrameImage scene_reactive;
    bool has_scene_normals = false;
    FrameImage scene_normals;
    bool has_translator_camera = false;
    uint32_t translator_camera_set = 0;
    uint32_t translator_camera_binding = 0;
    uint32_t translator_camera_offset = 0;
    /// The buffer the frame was recorded into. For a deferred graphics pass `command_buffer`
    /// points at the plugin's secondary buffer, but frame-level bookkeeping must stay keyed by
    /// this owner.
    VkCommandBuffer owner_command_buffer = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    std::vector<RoleVerdict> roles;
    std::vector<FrameImage> colors;
    FrameImage depth;
    bool has_depth = false;
    /// The fragment shader declares a sampled image / input attachment: a composite reads its
    /// scene through one. False for a pass that only renders geometry into a colour target.
    bool fragment_reads_color = false;
    std::vector<FrameImage> sampled;
    std::vector<FrameImage> storage;
    std::vector<FrameUniform> uniforms;
    SharedCameraData shared_camera;
    FrameDeviceInfo device;
};

/// Query helpers used by `drs_viewport.cpp` and `swapchain_upscale.cpp`.
uint64_t CurrentFrame();
FrameDeviceInfo DeviceInfoOf(const void* handle);
void SwapchainExtent(uint32_t* width, uint32_t* height);
bool IsSwapchainView(VkImageView view);
bool IsSwapchainImage(VkImage image);
FrameImage LookupView(VkImageView view, uint32_t fallback_format, VkImageLayout layout);
FrameImage LookupViewAndSwapchain(VkImageView view, uint32_t fallback_format, VkImageLayout layout, bool* out_is_swapchain);
VkImageSubresourceRange LookupViewSubresource(VkImageView view);
std::vector<VkImageView> LookupFramebuffer(VkFramebuffer framebuffer);
void QueryBoundResources(VkCommandBuffer command_buffer, bool is_dispatch,
                         std::vector<FrameImage>* sampled, std::vector<FrameImage>* storage,
                         std::vector<FrameUniform>* uniforms, uint32_t* pass_count,
                         bool* had_hdr_scene);

struct DescriptorDiagnostics {
    uint64_t writes = 0;
    uint64_t image_writes = 0;
    uint64_t template_updates = 0;
    uint64_t binds = 0;
    uint64_t pushes = 0;
    uint64_t push_templates = 0;
    uint64_t push_template_misses = 0;
    uint64_t cmd_misses = 0;
    uint64_t views_missing = 0;
    uint64_t get_descriptor = 0;
    uint64_t set_buffer_offsets = 0;
    uint64_t db_images_resolved = 0;
    uint32_t cmd_sets = 0;
    uint32_t cmd_pushed_sets = 0;
    bool cmd_found = false;
};

void NoteDescriptorBufferGetDescriptor();
void NoteDescriptorBufferSetOffsets();

void GetDescriptorDiagnostics(VkCommandBuffer command_buffer, bool is_dispatch,
                              DescriptorDiagnostics* out);

} // namespace BineShaderMods::Frames
