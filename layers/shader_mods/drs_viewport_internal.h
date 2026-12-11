// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: internal state and module interfaces for `scale_mode=drs_viewport`.

#pragma once

#include "drs_reactive_policy.h"
#include "drs_viewport.h"

#include "drs_cbv_census.h"
#include "drs_perf_flags.h"
#include "drs_frame_verdict.h"
#include "drs_proj_jitter.h"
#include "frame_plugin_host.h"
#include "drs_scene_target.h"
#include "drs_spirv.h"
#include "frame_intercept.h"
#include "frame_plugin_host.h"
#include "implicit_profile.h"
#include "layer_state.h"
#include "shader_catalog.h"
#include "shader_roles.h"
#include "synthesized_upscale.h"
#include "translator_semantics.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>
#include <type_traits>
#include <vector>

#include <vulkan/utility/vk_safe_struct.hpp>

namespace BineShaderMods::DrsViewport {

template <typename T>
inline uint64_t HandleToU64(T h) {
    if constexpr (std::is_pointer_v<T>) {
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h));
    } else {
        return static_cast<uint64_t>(h);
    }
}

template <typename T>
inline T U64ToHandle(uint64_t v) {
    if constexpr (std::is_pointer_v<T>) {
        return reinterpret_cast<T>(static_cast<uintptr_t>(v));
    } else {
        return static_cast<T>(v);
    }
}

struct AtomicPipelineSlot {
    static constexpr uint64_t kUnattempted = 0;
    static constexpr uint64_t kAttemptedNull = UINT64_MAX;
    std::atomic<uint64_t> state{kUnattempted};

    AtomicPipelineSlot() = default;
    AtomicPipelineSlot(const AtomicPipelineSlot& other)
        : state(other.state.load(std::memory_order_relaxed)) {}
    AtomicPipelineSlot& operator=(const AtomicPipelineSlot& other) {
        state.store(other.state.load(std::memory_order_relaxed), std::memory_order_relaxed);
        return *this;
    }
    AtomicPipelineSlot(AtomicPipelineSlot&& other) noexcept
        : state(other.state.load(std::memory_order_relaxed)) {}
    AtomicPipelineSlot& operator=(AtomicPipelineSlot&& other) noexcept {
        state.store(other.state.load(std::memory_order_relaxed), std::memory_order_relaxed);
        return *this;
    }

    VkPipeline Load(bool* out_attempted = nullptr) const {
        const uint64_t v = state.load(std::memory_order_acquire);
        if (out_attempted != nullptr) {
            *out_attempted = (v != kUnattempted);
        }
        return (v == kUnattempted || v == kAttemptedNull)
                   ? VK_NULL_HANDLE
                   : U64ToHandle<VkPipeline>(v);
    }
    VkPipeline LoadVariant() const { return Load(nullptr); }
    void StoreAttempted(VkPipeline p) {
        const uint64_t bits = HandleToU64(p);
        state.store(bits != 0 ? bits : kAttemptedNull, std::memory_order_release);
    }
};

constexpr uint32_t kInternalSlots = 8;

/// Cache key for "every eligible binding" (an unattributed DRS image was sampled). A real key is
/// (set << 32 | binding), so UINT64_MAX cannot collide.
constexpr uint64_t kAllBindingsMaskKey = UINT64_MAX;

struct ImageExtent {
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkImageUsageFlags usage = 0;
    VkDevice device = VK_NULL_HANDLE;
};

struct InternalImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct InternalPair {
    InternalImage color;
    InternalImage depth;
    InternalImage motion;
    InternalImage transparency;
    InternalImage reactive;
    InternalImage display_staging;
};

struct MotionCandidate {
    Frames::FrameImage image;
    uint32_t attachment_index = 0;
    uint32_t pass_index = 0;
    uint32_t draws = 0;
    bool has_depth = false;
    bool is_mrt = false;
    bool mrt_is_velocity = false;
    bool mrt_is_normal = false;
    bool mrt_is_color = false;
};

// A frame counts as a real 3D scene only with at least this many depth-writing draws on its scene
// depth. Default 1; profile key drs_min_scene_depth_writes / env BINE_DRS_MIN_SCENE_DEPTH_WRITES
// (live Metaphor: the load menu has 2 depth-writing draws per frame, the city ~560 -> 16).
uint32_t MinSceneDepthWrites();

struct DepthCandidate {
    Frames::FrameImage image;
    uint32_t depth_writes = 0;
    uint32_t pass_index = 0;
};

struct RetiredImage {
    InternalImage image;
    uint64_t retire_generation = 0;
};

struct DeviceCleanupFns {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkInstance instance = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr next_gipa = nullptr;
    PFN_vkCreateImage create_image = nullptr;
    PFN_vkDestroyImage destroy_image = nullptr;
    PFN_vkGetImageMemoryRequirements get_image_memory_requirements = nullptr;
    PFN_vkAllocateMemory allocate_memory = nullptr;
    PFN_vkFreeMemory free_memory = nullptr;
    PFN_vkBindImageMemory bind_image_memory = nullptr;
    PFN_vkCreateImageView create_image_view = nullptr;
    PFN_vkDestroyImageView destroy_image_view = nullptr;
    PFN_vkDestroyShaderModule destroy_shader_module = nullptr;
    PFN_vkDestroyPipeline destroy_pipeline = nullptr;
};

struct DeviceInternalPool {
    DeviceCleanupFns fns;
    InternalPair slots[kInternalSlots]{};
    InternalImage saved_scene_depth[kInternalSlots]{};
    uint32_t saved_depth_cursor = 0;
    std::vector<RetiredImage> retired;
    std::unordered_map<uint32_t, VkFormatProperties> format_props;
    uint32_t slot_cursor = 0;
    uint64_t generation = 0;
    VkDescriptorSetLayout unpack_layout = VK_NULL_HANDLE;
    VkPipelineLayout unpack_pipe_layout = VK_NULL_HANDLE;
    VkPipeline unpack_pipeline = VK_NULL_HANDLE;
    VkPipeline reactive_unpack_pipeline = VK_NULL_HANDLE;
    VkDescriptorPool unpack_pool = VK_NULL_HANDLE;
    VkDescriptorSet unpack_sets[kInternalSlots]{};
    VkDescriptorSet reactive_unpack_sets[kInternalSlots]{};
    bool unpack_attempted = false;
};

/// The descriptor bindings a draw samples from DRS render targets, as sorted
/// `(uint64_t(set) << 32) | binding` keys. Pipeline variants are cached by this mask, so a shader
/// that also binds material textures only gets the DRS UV rewrite for the bindings that need it.
struct DrsBindingMask {
    std::vector<uint64_t> keys;

    bool operator==(const DrsBindingMask& other) const { return keys == other.keys; }
    bool empty() const { return keys.empty(); }
};

struct DrsBindingMaskHash {
    size_t operator()(const DrsBindingMask& mask) const noexcept {
        // FNV-1a truncated to the native size_t: a 32-bit build only needs a hash, not a checksum.
        size_t h = static_cast<size_t>(0xcbf29ce484222325ull);
        for (const uint64_t key : mask.keys) {
            h ^= static_cast<size_t>(std::hash<uint64_t>{}(key));
            h *= static_cast<size_t>(0x100000001b3ull);
        }
        return h;
    }
};

struct StageDescriptorMappings {
#ifdef VK_EXT_descriptor_heap
    std::vector<VkDescriptorSetAndBindingMappingEXT> mappings;
    std::vector<std::shared_ptr<const VkSamplerCreateInfo>> embedded_samplers;
#endif
};

enum class PushAddressMappingKind : uint8_t {
    kPushAddress = 0,
    kIndirectAddress = 1,
    kHeapPushIndex = 2,
};

struct PushAddressUboBinding {
    uint32_t set = 0;
    uint32_t binding = 0;
    uint32_t push_offset = 0;
    uint32_t heap_offset = 0;
    uint32_t heap_index_stride = 0;
    PushAddressMappingKind kind = PushAddressMappingKind::kPushAddress;
};

struct PendingHeapUboCandidate {
    uint32_t set = 0;
    uint32_t binding = 0;
    uint64_t heap_base = 0;
    uint64_t heap_byte_offset = 0;
};

enum HeapVariantFlags : uint8_t {
    kHeapVarScaledViewport = 1u << 0,
    kHeapVarNativeAaTemporal = 1u << 1,
    kHeapVarPostUpscale = 1u << 2,
    kHeapVarWithObjectMv = 1u << 3,
    kHeapVarWithMipBias = 1u << 4,
    kHeapVarWithReactive = 1u << 5,
};

struct HeapVariantKey {
    uint8_t flags = 0;
    /// Non-zero only when `kHeapVarScaledViewport` is set on a pipeline with a baked static
    /// viewport/scissor, so live preset switches (`0.50 -> 0.33 -> 0.50`) never reuse a stale
    /// baked extent.
    uint32_t baked_render_w = 0;
    uint32_t baked_render_h = 0;

    bool operator==(const HeapVariantKey& o) const noexcept {
        return flags == o.flags && baked_render_w == o.baked_render_w &&
               baked_render_h == o.baked_render_h;
    }
};

struct HeapVariantEntry {
    HeapVariantKey key{};
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool attempted = false;
    bool has_vs_jitter = false;
    bool has_object_mv = false;
    bool has_reactive = false;
};

struct HeapVariantRequest {
    bool scaled_viewport = false;
    bool native_aa_temporal = false;
    bool post_upscale = false;
    bool with_object_mv = false;
    bool with_mip_bias = false;
    bool with_reactive = false;
    bool fallback_to_skinning_reactive = false;
    float pass_scale_x = 0.0f;
    float pass_scale_y = 0.0f;
    uint32_t target_render_w = 0;
    uint32_t target_render_h = 0;
    uint32_t target_display_w = 0;
    uint32_t target_display_h = 0;
};

/// Immutable per-scene parameter snapshot locked before the first 3D draw of a scene.
struct SceneSnapshot {
    bool valid = false;
    uint64_t scene_id = 0;
    uint64_t frame = 0;
    float scale = 1.0f;
    float raw_scale_x = 1.0f;
    float raw_scale_y = 1.0f;
    VkExtent2D render_extent{};
    VkExtent2D scene_extent{};
    VkExtent2D base_render_extent{};
    VkExtent2D base_display_extent{};
    uint64_t jitter_index = 0;
    uint32_t jitter_phases = 8;
    float cur_jitter[2] = {0.0f, 0.0f};
    float prev_jitter[2] = {0.0f, 0.0f};
    bool temporal_scene = false;
    bool is_native_aa = false;
    bool is_scaled = false;
    bool explicit_render = false;
    bool force_history_reset = false;
};

/// Three-stage honest jitter tracking for the current scene:
///   1. `variants_requested`: a 3D scene draw requested a temporal jitter variant;
///   2. `position_rewrite_installed`: the bound variant has `RewritePreRastPositionJitter` installed;
///   3. `bound_and_pushed_draws` / `applied_in_scene`: the rewritten variant was bound AND a
///      non-zero jitter push was actually sent for at least one 3D draw.
struct GraphicsPipelineRecord {
    VkDevice device = VK_NULL_HANDLE;
    VkPipeline original = VK_NULL_HANDLE;
    VkPipeline drs_viewport_only = VK_NULL_HANDLE;
    VkPipeline last_scaled_variant = VK_NULL_HANDLE;
    /// Layer-private pipeline states for lazy per-mask shader variants. `create_info` keeps the
    /// game's state; `scaled_create_info` the same state with the DRS viewport/scissor applied.
    std::unique_ptr<vku::safe_VkGraphicsPipelineCreateInfo> create_info;
    std::unique_ptr<vku::safe_VkGraphicsPipelineCreateInfo> scaled_create_info;
    /// SPIR-V of each stage, shared with the module cache so a module the game destroys after
    /// pipeline creation can still be patched when a new descriptor mask first appears.
    std::vector<std::shared_ptr<const std::vector<uint32_t>>> stage_code;
    std::vector<bool> stage_has_code;
    std::vector<StageDescriptorMappings> stage_mappings;
    std::vector<PushAddressUboBinding> push_address_ubos;
    std::unordered_map<DrsBindingMask, VkPipeline, DrsBindingMaskHash> scaled_variants;
    std::unordered_map<DrsBindingMask, VkPipeline, DrsBindingMaskHash> unscaled_variants;
    std::vector<HeapVariantEntry> heap_variants;
    AtomicPipelineSlot native_aa_jitter;
    std::vector<VkPipeline> vs_jitter_variants;
    std::vector<VkPipeline> obj_mv_variants;
    std::vector<VkPipeline> reactive_variants;
    bool is_descriptor_heap = false;

    const HeapVariantEntry* FindHeapVariant(const HeapVariantKey& key) const noexcept {
        for (const HeapVariantEntry& e : heap_variants) {
            if (e.key == key) {
                return &e;
            }
        }
        return nullptr;
    }

    HeapVariantEntry* FindHeapVariantMutable(const HeapVariantKey& key) noexcept {
        for (HeapVariantEntry& e : heap_variants) {
            if (e.key == key) {
                return &e;
            }
        }
        return nullptr;
    }

    bool HasVsJitterVariant(VkPipeline pipe) const noexcept {
        if (pipe == VK_NULL_HANDLE) {
            return false;
        }
        for (VkPipeline v : vs_jitter_variants) {
            if (v == pipe) {
                return true;
            }
        }
        return false;
    }

    bool HasObjMvVariant(VkPipeline pipe) const noexcept {
        if (pipe == VK_NULL_HANDLE) {
            return false;
        }
        for (VkPipeline v : obj_mv_variants) {
            if (v == pipe) {
                return true;
            }
        }
        return false;
    }

    bool HasReactiveVariant(VkPipeline pipe) const noexcept {
        if (pipe == VK_NULL_HANDLE) {
            return false;
        }
        for (VkPipeline v : reactive_variants) {
            if (v == pipe) {
                return true;
            }
        }
        return false;
    }
    std::vector<VkShaderModule> drs_modules;
    std::vector<VkPipeline> libraries;
    std::vector<VkPipeline> owned_libraries;
    std::vector<VkViewport> static_viewports;
    std::vector<VkRect2D> static_scissors;
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    uint32_t render_w = 0;
    uint32_t render_h = 0;
    uint32_t display_w = 0;
    uint32_t display_h = 0;
    uint32_t fragment_stage_index = UINT32_MAX;
    bool is_library = false;
    bool has_fragment_stage = false;
    bool has_dynamic_viewport = false;
    bool has_dynamic_scissor = false;
    bool has_dynamic_viewport_with_count = false;
    bool has_dynamic_scissor_with_count = false;
    /// At least one stage declares a sampled image; with an empty tracked binding list this means
    /// the descriptor tracker could not attribute the pass, not that it samples nothing.
    bool has_sampled_image_bindings = false;
    bool is_ui = false;
    bool is_depth_only = false;
    bool is_shadow = false;
    bool has_viewport_state = false;
    bool depth_test_off = false;
    bool depth_write_off = false;
    bool depth_compare_known = false;
    VkCompareOp depth_compare = VK_COMPARE_OP_ALWAYS;
    bool skip_vs_jitter = false;
    bool vs_has_matrix = false;
    bool fullscreen_vertex = false;
    bool role_skip_vs_jitter = false;
    bool blend0_on = false;
    std::optional<VkPipelineColorBlendAttachmentState> blend0;
    /// Diagnostics: primary shader role is ui_2d (>= 0.70), regardless of the depth attachment.
    bool role_ui2d = false;
    uint32_t pre_rast_stage_index = UINT32_MAX;
    bool has_pre_rast_stage = false;
    bool has_depth_attachment_info = false;
    bool semantic_skip_vs_jitter = false;
    bool semantic_ui2d = false;
    bool semantic_skybox = false;
    bool semantic_alpha_test_or_proc = false;
    TranslatorSemantics::ModuleSemantics vs_semantics;
    TranslatorSemantics::ModuleSemantics fs_semantics;
    uint64_t catalog_id = 0;
    uint64_t vs_hash = 0;
    uint64_t fs_hash = 0;
};

struct ComputePipelineRecord {
    VkDevice device = VK_NULL_HANDLE;
    VkPipeline original = VK_NULL_HANDLE;
    std::unique_ptr<vku::safe_VkComputePipelineCreateInfo> create_info;
    std::shared_ptr<const std::vector<uint32_t>> stage_code;
    bool has_stage_code = false;
    StageDescriptorMappings stage_mappings;
    std::vector<PushAddressUboBinding> push_address_ubos;
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    std::unordered_map<DrsBindingMask, VkPipeline, DrsBindingMaskHash> variants;
    AtomicPipelineSlot heap_variant;
    AtomicPipelineSlot heap_post_variant;
    bool is_descriptor_heap = false;
    std::vector<VkShaderModule> drs_modules;
    uint32_t local_size[3] = {0, 0, 0};
    /// Mirrors GraphicsPipelineRecord::has_sampled_image_bindings for the compute fallback.
    bool has_sampled_image_bindings = false;
    bool is_ui = false;
};

struct RenderPassRecord {
    std::vector<VkImageLayout> initial_layouts;
    std::vector<VkImageLayout> final_layouts;
    std::vector<VkAttachmentLoadOp> load_ops;
    std::vector<VkFormat> formats;
    std::vector<uint32_t> color_indices;
    uint32_t depth_index = VK_ATTACHMENT_UNUSED;
    bool has_ui_pipeline = false;
    bool has_scene_pipeline = false;
    bool has_shadow_pipeline = false;
    bool has_depth_prepass_pipeline = false;
};

struct PassEntryInputs {
    std::vector<Frames::FrameImage> color_targets;
    Frames::FrameImage depth_target;
    std::vector<Frames::FrameUniform> bound_uniforms;
    VkRenderPass render_pass = VK_NULL_HANDLE;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    bool has_depth = false;
    bool pre_has_depth = false;
    bool swapchain_hit = false;
    bool color_load_preserve = false;
    bool color_load_clear = false;
    bool depth_load_clear = false;
    bool depth_destructive_load = false;
    bool color_is_sdr = false;
    bool color_is_hdr = false;
    bool rp_is_ui = false;
    bool rp_is_shadow_only = false;
    bool update_image_layouts = false;
    bool allow_native_fs = false;

    void ClearKeepCapacity() {
        color_targets.clear();
        depth_target = {};
        bound_uniforms.clear();
        render_pass = VK_NULL_HANDLE;
        framebuffer = VK_NULL_HANDLE;
        has_depth = false;
        pre_has_depth = false;
        swapchain_hit = false;
        color_load_preserve = false;
        color_load_clear = false;
        depth_load_clear = false;
        depth_destructive_load = false;
        color_is_sdr = false;
        color_is_hdr = false;
        rp_is_ui = false;
        rp_is_shadow_only = false;
        update_image_layouts = false;
        allow_native_fs = false;
    }
};

struct CommandState : InlineDrawState {
    bool bound_pipe_obj_mv_probed = false;
    bool bound_pipe_needs_kinematic = false;
    bool bound_pipe_probed_in_cb = false;
    bool bound_pipe_static_vp0 = false;
    bool bound_pipe_static_vp0_neg_h = false;
    uint64_t bound_pipe_obj_mv_epoch = 0;
    uint64_t last_probed_push_seq = UINT64_MAX;
    VkPipeline last_probed_pipe = VK_NULL_HANDLE;
    VkPipeline attempted_pass_uniforms_pipe = VK_NULL_HANDLE;
    size_t synced_proj_jitter_refs = 0;
    bool ds_upscaled_in_frame_cached = false;
    bool ds_frame_is_native_aa_cached = false;
    bool ds_has_cleared_no_draw_cached = false;
    uint32_t cached_base_render_w = 0;
    uint32_t cached_base_render_h = 0;
    uint32_t cached_base_display_w = 0;
    uint32_t cached_base_display_h = 0;
    float cached_scale_x = 1.0f;
    float cached_scale_y = 1.0f;
    PassEntryInputs scratch_pass_inputs;
    VkDevice device = VK_NULL_HANDLE;
    uint64_t recorded_frame = 0;
    uint64_t recorded_jitter_frame = 0;
    bool in_pass = false;
    bool in_drs_pass = false;
    bool in_temporal_pass = false;
    bool pass_is_native_aa = false;
    bool pass_is_3d_scene = false;
    bool captured_pass_uniforms = false;
    bool bound_pipe_has_push_ubos = false;
    bool had_pass_or_dispatch = false;
    bool upscaled_in_cmd = false;
    bool had_drs_scene = false;
    bool had_temporal_scene = false;
    bool had_hdr = false;
    /// This command buffer recorded a pass that renders into a swapchain image: submitting it is
    /// end-of-frame evidence for the early multi-frame-in-flight reset (see BeginRendering).
    bool saw_swapchain_pass = false;
    /// The most recent pass that established last_drs_color/last_drs_any_color wrote several colour
    /// attachments (a G-buffer MRT). Such a target must not be upscaled in place: the other
    /// attachments and the depth stay at render size.
    bool last_scene_pass_mrt = false;
    uint32_t drs_passes = 0;
    /// Full-resolution and DRS-scaled content met in this command buffer (see MixedKind); merged
    /// into DeviceFrameState::mixed_in_frame.
    bool mixed_res = false;
    uint8_t mixed_kind = 0;
    /// DeviceFrameState::fullres_images was non-empty when the current pass began, so draws of a
    /// DRS pass check their sampled images against it.
    bool fullres_known = false;
    VkPipeline fullres_check_pipeline = VK_NULL_HANDLE;
    uint32_t fullres_check_generation = UINT32_MAX;
    uint32_t trace_samples_in_pass = 0;
    uint32_t passive_checks_in_pass = 0;
    /// Debug (skip_pass): drop the draws of the current pass.
    bool debug_skip = false;
    /// Persistent full-resolution image found at draw time (shared lock); moved into
    /// DeviceFrameState::persistent_images under the exclusive lock.
    VkImage pending_persistent_image = VK_NULL_HANDLE;
    /// Begun after the swapchain pass of its frame was recorded (see AdoptCurrentFrameLocked).
    bool began_after_swapchain = false;
    /// The current pass targets the scene / display extent (see EvaluateAndEnterPass).
    bool pass_scene_sized = true;
    /// Descriptor-binding generation and the per-(pass, pipeline) DRS binding mask cache. A mask
    /// query walks descriptor state, so it happens once per bind state, not once per draw.
    uint32_t descriptor_generation = 0;
    bool mask_cache_valid = false;
    VkPipeline mask_cache_pipeline = VK_NULL_HANDLE;
    uint32_t mask_cache_generation = 0;
    DrsBindingMask mask_cache;
    std::unordered_set<VkImage> drs_scaled_images;
    Frames::FrameImage last_drs_color;
    Frames::FrameImage prev_last_drs_color;
    Frames::FrameImage last_drs_any_color;
    Frames::FrameImage last_drs_depth;
    Frames::FrameImage last_drs_normals;
    std::vector<Frames::FrameImage> current_pass_color_targets;
    uint32_t current_pass_mrt_vel_mask = 0;
    uint32_t current_pass_mrt_norm_mask = 0;
    uint32_t current_pass_mrt_col_mask = 0;
    bool has_translator_camera = false;
    uint32_t translator_camera_set = 0;
    uint32_t translator_camera_binding = 0;
    uint32_t translator_camera_offset = 0;
    Frames::FrameImage current_pass_depth;
    bool current_pass_depth_eligible = false;
    uint32_t scene_color_writes = 0;
    std::vector<DepthCandidate> drs_depth_candidates;
    bool obj_mv_cleared_in_frame = false;
    bool obj_mv_wrote_in_frame = false;
    bool obj_mv_cleared_in_cb = false;
    bool obj_mv_wrote_in_cb = false;
    bool reactive_cleared_in_frame = false;
    bool reactive_cleared_in_cb = false;
    bool reactive_wrote_in_cb = false;
    std::unordered_set<VkImage> learned_offscreen_ui_in_cb;
    std::unordered_set<uint64_t> obj_mv_probed_pipes;
    std::vector<MotionCandidate> current_pass_motion_candidates;
    std::vector<MotionCandidate> motion_candidates;
    std::vector<Frames::FrameUniform> last_scene_uniforms;
    uint32_t scene_display_w = 0;
    uint32_t scene_display_h = 0;
    VkRenderPass current_render_pass = VK_NULL_HANDLE;
    VkFramebuffer current_framebuffer = VK_NULL_HANDLE;
    VkPipeline bound_graphics = VK_NULL_HANDLE;
    VkPipeline active_hw_graphics = VK_NULL_HANDLE;
    bool graphics_bound_outside_pass = false;
    VkPipeline bound_compute = VK_NULL_HANDLE;
    VkPipeline active_hw_compute = VK_NULL_HANDLE;
    bool compute_variant_bound = false;
    std::vector<VkViewport> app_viewports;
    std::vector<bool> app_viewport_set;
    std::vector<VkViewport> app_viewports_with_count;
    bool viewport_with_count_ext = false;
    std::vector<VkRect2D> app_scissors;
    std::vector<bool> app_scissor_set;
    std::vector<VkRect2D> app_scissors_with_count;
    bool scissor_with_count_ext = false;
    bool vp_sc_dirty = true;
    bool ds_had_drs_scene_cached = false;
    bool ds_had_temporal_scene_cached = false;
    bool active_hw_has_vs_jitter = false;
    bool bound_pipe_skip_non_drs = false;
    bool bound_pipe_has_sampled_images = true;
    bool bound_pipe_is_ui = false;
    bool bound_pipe_depth_test_off = false;
    bool bound_pipe_depth_write_off = false;
    bool bound_pipe_blend0_on = false;
    bool viewport_jitter_applied = false;
    uint64_t bound_pipe_fs_hash = 0;
    bool has_samplable_drs_images = false;
    bool jitter_suppressed = false;
    bool viewport_y_flipped = false;
    bool viewport_y_known = false;
    bool last_vp_used_with_count = false;
    bool app_viewport_neg_height = false;
    SceneSnapshot scene_snapshot;
    bool native_fs_pending = false;
    bool current_pass_is_mrt = false;
    bool current_pass_color_load_clear = false;
    std::vector<Frames::FrameUniform> current_pass_uniforms;
    std::vector<PendingHeapUboCandidate> current_pass_pending_heap_ubos;
    std::vector<PendingHeapUboCandidate> pending_heap_ubos;
    std::vector<DrsCbvCensus::PassCapture> census_passes;
    uint32_t census_ubo_refs = 0;
    std::vector<PushAddressUboBinding> bound_pipe_push_ubos;
    const std::vector<PushAddressUboBinding>* bound_pipe_push_ubos_ptr = nullptr;
    uint64_t bound_pipe_epoch = 0;
    uint64_t synced_destroy_seq = 0;
    bool cached_heap_mode = false;
    bool cached_jitter_push_active = false;
    float cached_jitter_ndc[2] = {0.0f, 0.0f};
    uint32_t pass_pipe_cache_gen = 1;
    uint32_t pass_pipe_cache_cursor = 0;
    struct PassPipeFastEntry {
        uint32_t gen = 0;
        uint64_t pipe_epoch = 0;
        VkPipeline app_pipe = VK_NULL_HANDLE;
        VkPipeline hw_pipe = VK_NULL_HANDLE;
        const GraphicsPipelineRecord* rec_ptr = nullptr;
        bool has_vs_jitter = false;
        bool has_obj_mv = false;
        bool has_reactive = false;
        bool has_dyn_vp = false;
        bool has_dyn_sc = false;
        bool has_static_vp0 = false;
        bool static_vp0_neg_h = false;
    };
    PassPipeFastEntry pass_pipe_cache[4]{};
    const PassPipeFastEntry* current_pipe_fast = nullptr;
    std::vector<DrsProjJitter::DrawUboRef> proj_jitter_refs;
    DrsProjJitter::CameraProbeHint proj_jitter_camera;
    std::unordered_set<DrsProjJitter::SliceKey, DrsProjJitter::SliceKeyHash>
        proj_jitter_seen_heap_offsets;
    std::unordered_set<uint64_t> proj_jitter_seen_push_addrs;
    uint32_t pending_heap_ubos_draws = 0;
    bool pending_heap_ubos_mrt = false;
    uint32_t best_scene_uniforms_draws = 0;
    bool best_scene_uniforms_mrt = false;
    std::vector<VkImage> current_pass_attachments;
    /// Colour attachment 0 of the current pass (set on entry): the in-place upscale source when
    /// the pass is split at its first UI draw.
    Frames::FrameImage current_pass_color0;
    bool in_dynamic_rendering = false;
    bool rendering_is_khr = false;
    bool has_saved_rendering_info = false;
    VkRenderingFlags saved_rendering_flags = 0;
    VkRect2D saved_render_area{};
    // Render area actually begun after EvaluateAndEnterPass (scaled when the layer shrank the pass).
    VkRect2D entered_render_area{};
    VkRect2D app_render_area{};
    uint32_t saved_layer_count = 1;
    uint32_t saved_view_mask = 0;
    static constexpr uint32_t kInlineSavedColorCap = 8;
    uint32_t saved_color_attachments_count = 0;
    std::array<VkRenderingAttachmentInfo, kInlineSavedColorCap> saved_color_attachments_inline{};
    std::vector<VkRenderingAttachmentInfo> saved_color_attachments;

    const VkRenderingAttachmentInfo* SavedColorAttachmentsPtr() const noexcept {
        return !saved_color_attachments.empty() ? saved_color_attachments.data()
                                                : saved_color_attachments_inline.data();
    }
    uint32_t SavedColorAttachmentsSize() const noexcept {
        return !saved_color_attachments.empty()
                   ? static_cast<uint32_t>(saved_color_attachments.size())
                   : saved_color_attachments_count;
    }
    bool saved_has_depth_attachment = false;
    VkRenderingAttachmentInfo saved_depth_attachment{};
    bool saved_has_stencil_attachment = false;
    VkRenderingAttachmentInfo saved_stencil_attachment{};
    uint32_t pass_display_w = 0;
    uint32_t pass_display_h = 0;
    uint32_t pass_render_w = 0;
    uint32_t pass_render_h = 0;
    std::vector<Frames::FrameImage> scratch_sampled;
    std::vector<Frames::FrameImage> scratch_storage;
    std::vector<Frames::FrameUniform> scratch_uniforms;
    DrsBindingMask scratch_mask;
    struct PassDrawDiag {
        uint32_t draws = 0;
        uint32_t depth_test_off = 0;
        uint32_t depth_write_off = 0;
        uint32_t blend0_on = 0;
        uint32_t ui_draws = 0;
        uint32_t role_ui2d_draws = 0;
        bool pipe_role_ui2d = false;
        uint32_t first_ui_draw_idx = UINT32_MAX;
        uint64_t first_ui_vs_hash = 0;
        uint64_t first_ui_fs_hash = 0;
        uint64_t first_ui_cat_id = 0;
        bool pipe_depth_test_off = false;
        bool pipe_depth_write_off = false;
        bool pipe_blend0_on = false;
        bool pipe_is_ui = false;
        uint64_t pipe_vs_hash = 0;
        uint64_t pipe_fs_hash = 0;
        uint64_t pipe_cat_id = 0;
        VkPipeline last_counted_pipeline = VK_NULL_HANDLE;
        std::vector<VkPipeline> seen_pipelines;
        std::vector<std::pair<uint64_t, uint32_t>> fs_counts;
        size_t last_fs_idx = SIZE_MAX;
    } pass_diag;

    // Perf Round 3 & Round 4: recording state, per-pass cached scales/jitter, and inline dedup.
    static constexpr size_t kInlineProbeDedupeCap = 16;
    uint64_t began_present_epoch = 0;
    uint64_t began_frame_state_epoch = 0;
    uint64_t began_device_frame = 0;
    uint64_t synced_heap_rebuild_seq = 0;
    uint64_t bound_scene_info_sid = 0;
    uint64_t cached_bind_ctx_key = 0;
    uint32_t cached_bind_ctx_gen = 0;
    uint32_t cam_key_probe_refs = 0;
    uint32_t unmerged_drs_dispatches = 0;
    VkPipeline cached_comp_app_pipe = VK_NULL_HANDLE;
    uint64_t cached_comp_pipe_epoch = 0;
    uint32_t cached_comp_local_x = 0;
    uint32_t cached_comp_local_y = 0;
    VkPipeline cached_comp_heap_var = VK_NULL_HANDLE;
    VkPipeline cached_comp_heap_post_var = VK_NULL_HANDLE;
    bool cached_comp_known = false;
    bool cached_comp_is_heap = false;
    bool cached_comp_has_sampled = false;
    bool cached_comp_var_attempted = false;
    bool cached_comp_post_attempted = false;
    bool cached_have_heap_camera = false;
    bool cached_vp_jitter_mode = false;
    bool cached_pass_modes_ready = false;
    bool cached_obj_mv_on = false;
    bool cached_kin_hist_on = false;
    bool cached_cpu_jitter_on = false;
    bool cached_vs_jitter_cfg = false;
    bool cached_jitter_cbv_off = false;
    bool cached_ui_split_off = false;
    bool cached_pass_scales_ready = false;
    bool cached_pass_jitter_ready = false;
    float cached_pass_sx = 1.0f;
    float cached_pass_sy = 1.0f;
    float cached_pass_jx = 0.0f;
    float cached_pass_jy = 0.0f;
    bool bound_pipe_has_dyn_vp_sc = false;
    static constexpr uint8_t kMaxObjMvProbeDrawsPerPipeInCb = 8;
    uint8_t inline_obj_mv_probed_count = 0;
    std::array<uint64_t, kInlineProbeDedupeCap> inline_obj_mv_probed_pipes{};
    uint8_t inline_obj_mv_draw_slots = 0;
    std::array<uint64_t, kInlineProbeDedupeCap> inline_obj_mv_draw_pipes{};
    std::array<uint8_t, kInlineProbeDedupeCap> inline_obj_mv_draw_counts{};
    uint8_t inline_seen_heap_count = 0;
    std::array<DrsProjJitter::SliceKey, kInlineProbeDedupeCap> inline_seen_heap_offsets{};
    uint8_t inline_seen_push_count = 0;
    std::array<uint64_t, kInlineProbeDedupeCap> inline_seen_push_addrs{};

    // Perf Round 5: lock-free EndRendering pass stats buffered on CommandState and flushed
    // lazily when state.mutex is already held (or at EndCommandBuffer / Submit / Pre-UI upscale).
    struct UnflushedClearOp {
        VkImage image = VK_NULL_HANDLE;
        bool is_clear_no_draw = false;
    };
    bool has_unflushed_pass_stats = false;
    bool unflushed_saw_transparent = false;
    bool unflushed_had_jitter_info = false;
    uint32_t unflushed_scene_color_writes = 0;
    SceneJitterTelemetry unflushed_pass_jitter{};
    std::vector<DepthCandidate> unflushed_depth_cands;
    VkImage unflushed_depth_write_color0 = VK_NULL_HANDLE;
    uint8_t unflushed_clear_ops_count = 0;
    std::array<UnflushedClearOp, 16> unflushed_clear_ops{};
};

struct DrsModuleCacheKey {
    VkDevice device = VK_NULL_HANDLE;
    VkShaderModule orig_module = VK_NULL_HANDLE;
    /// Content hash of the original SPIR-V. `orig_module` handles are recycled by drivers, so the
    /// handle alone would let a new module hit the patched words of an older one.
    uint64_t code_hash = 0;
    uint32_t scale_x_bits = 0;
    uint32_t scale_y_bits = 0;
    VkShaderStageFlagBits stage = VK_SHADER_STAGE_FLAG_BITS_MAX_ENUM;
    /// Empty = every eligible 2D image is scaled (bindings unknown); otherwise only these keys.
    std::vector<uint64_t> bindings;
    /// Whether the pass renders through the compressed viewport (see DrsSpirv::Rewrite).
    bool frag_coord_is_render_space = true;

    bool operator==(const DrsModuleCacheKey& o) const {
        return device == o.device && orig_module == o.orig_module && code_hash == o.code_hash &&
               scale_x_bits == o.scale_x_bits && scale_y_bits == o.scale_y_bits &&
               stage == o.stage && bindings == o.bindings &&
               frag_coord_is_render_space == o.frag_coord_is_render_space;
    }
};

struct DrsModuleCacheKeyHash {
    size_t operator()(const DrsModuleCacheKey& k) const noexcept {
        size_t h = std::hash<VkDevice>{}(k.device);
        h ^= std::hash<VkShaderModule>{}(k.orig_module) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<uint64_t>{}(k.code_hash) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(k.scale_x_bits) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(k.scale_y_bits) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(static_cast<uint32_t>(k.stage)) + 0x9e3779b9u + (h << 6) +
             (h >> 2);
        h ^= std::hash<uint32_t>{}(k.frag_coord_is_render_space ? 1u : 0u) + 0x9e3779b9u +
             (h << 6) + (h >> 2);
        for (const uint64_t key : k.bindings) {
            h ^= std::hash<uint64_t>{}(key) + 0x9e3779b9u + (h << 6) + (h >> 2);
        }
        return h;
    }
};

/// Patched SPIR-V words, not a VkShaderModule: the words are reference-counted, so an in-flight
/// variant creation keeps them alive after the game destroys the original module. Modules are
/// created per variant and owned by the pipeline record (`drs_modules`).
struct DrsModuleCacheEntry {
    bool modified = false;
    std::shared_ptr<const std::vector<uint32_t>> words;
};

struct SceneColorExtentCounts {
    uint32_t eligible_final_count = 0;
    uint32_t contradicting_count = 0;
};

constexpr size_t kMaxDiagPassesPerFrame = 32;

struct DiagPassEntry {
    uint32_t w = 0;
    uint32_t h = 0;
    uint32_t n_col = 0;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    bool depth = false;
    bool swap = false;
    bool hdr = false;
    bool drs = false;
    bool ui_bnd = false;
    bool mrt = false;
};

struct PendingFrameVerdict {
    uint64_t frame = 0;
    bool upscaled = false;
    bool had_drs_scene = false;
    uint32_t last_w = 0;
    uint32_t last_h = 0;
    VkFormat last_fmt = VK_FORMAT_UNDEFINED;
    bool passive_3d_returned = false;
    uint32_t drs_passes = 0;
    uint32_t scene_w = 0;
    uint32_t scene_h = 0;
    uint32_t cam_quality = BINE_CHANNEL_MISSING;
    bool spatial_only = true;
    bool mixed = false;
    VkImage depth_src_image = VK_NULL_HANDLE;
    uint32_t depth_src_writes = 0;
    bool scene_rendered = false;
};

struct DeviceFrameState {
    uint64_t current_frame = 1;
    uint64_t presented_frames = 0;
    uint64_t upscaled_frame = UINT64_MAX;
    bool upscaled_in_current_frame = false;
    bool upscaled_submitted_in_frame = false;
    bool had_pass_or_dispatch_in_frame = false;
    bool early_next_frame_active = false;
    std::deque<PendingFrameVerdict> early_prev_queue;
    bool saw_swapchain_pass_in_frame = false;
    bool had_drs_scene_in_frame = false;
    bool had_temporal_scene_in_frame = false;
    bool native_aa_heap_cleared_in_frame = false;
    bool had_hdr_in_frame = false;
    bool prev_frame_spatial_only = false;
    uint32_t prev_frame_cam_quality = BINE_CHANNEL_MISSING;
    bool passive_saw_single_hdr_in_frame = false;
    bool passive_saw_3d_scene_in_frame = false;
    std::array<DiagPassEntry, kMaxDiagPassesPerFrame> diag_passes{};
    uint32_t diag_pass_count = 0;
    uint32_t diag_pass_total = 0;
    uint64_t diag_unresolved_logged_frame = UINT64_MAX;
    std::unordered_map<uint64_t, SceneColorExtentCounts> scene_color_extents;
    /// A command buffer with a swapchain pass was submitted in this frame: a fresh command buffer
    /// that starts a 3D pass after that is the next frame, even before vkQueuePresentKHR.
    bool swapchain_submitted_in_frame = false;
    bool last_scene_pass_mrt_in_frame = false;
    uint32_t drs_passes_in_frame = 0;
    uint32_t scene_display_w_in_frame = 0;
    uint32_t scene_display_h_in_frame = 0;
    /// Device-level scene extent learned from previous frames' DRS scene passes; survives
    /// ResetDeviceFrameStateLocked and is cleared when the swapchain extent changes.
    uint32_t learned_scene_w = 0;
    uint32_t learned_scene_h = 0;
    VkImage learned_scene_depth_image = VK_NULL_HANDLE;
    std::unordered_set<VkImage> offscreen_ui_images;
    std::unordered_set<VkImage> drs_scaled_images;
    /// Scene-sized images written at full resolution (non-DRS pass or unscaled dispatch) in this
    /// frame before the pre-UI upscale. A DRS pass must not render into or sample them.
    std::unordered_set<VkImage> fullres_images;
    /// Scene-sized full-resolution images a DRS pass sampled although no pass of the frame wrote
    /// them (see kMixedPersistent). Kept across frames; checked passively during the veto.
    std::unordered_set<VkImage> persistent_images;
    bool mixed_in_frame = false;
    uint8_t mixed_kind = 0;
    /// Diagnostics; survive ResetDeviceFrameStateLocked and are cleared on present.
    uint32_t rollovers_since_present = 0;
    uint32_t last_presented_drs_passes = UINT32_MAX;
    // Pre-UI log deduplication: the boundary fires on every frame, so log the first run and later
    // only when the result or one of its parameters changes.
    bool pre_ui_logged = false;
    bool pre_ui_log_executed = false;
    uint32_t pre_ui_log_render_w = 0;
    uint32_t pre_ui_log_render_h = 0;
    uint32_t pre_ui_log_display_w = 0;
    uint32_t pre_ui_log_display_h = 0;
    bool post_diag_pending_sample = false;
    Frames::FrameImage post_diag_color_src{};
    static inline std::atomic<bool> post_diag_any_pending{false};
    Frames::FrameImage last_drs_color;
    Frames::FrameImage prev_last_drs_color;
    Frames::FrameImage last_drs_any_color;
    Frames::FrameImage last_drs_depth;
    Frames::FrameImage last_drs_normals;
    bool has_translator_camera = false;
    uint32_t translator_camera_set = 0;
    uint32_t translator_camera_binding = 0;
    uint32_t translator_camera_offset = 0;
    std::vector<DepthCandidate> drs_depth_candidates;
    std::vector<DepthCandidate> recorded_drs_depth_candidates;
    uint32_t recorded_scene_color_writes = 0;
    uint32_t submitted_scene_color_writes = 0;
    uint64_t scene_jitter_index = 1;
    uint64_t last_scene_jitter_index = 1;
    bool ever_saw_depth_writes = false;
    bool ever_saw_scene_rendered = false;
    bool jitter_advanced_in_frame = false;
    VkImage prev_frame_depth_src_image = VK_NULL_HANDLE;
    uint32_t prev_frame_depth_src_writes = 0;
    uint64_t duplicate_frames_count = 0;
    uint32_t consecutive_no_scene_frames = 0;
    const char* diag_gate_reason = "none";
    std::unordered_set<VkImage> cleared_no_draw_images;
    Frames::FrameImage saved_scene_depth_img{};
    VkImage saved_scene_depth_source = VK_NULL_HANDLE;
    uint32_t saved_scene_depth_writes = 0;
    struct DepthClearStats {
        uint32_t clears_attach = 0;
        uint32_t clears_image = 0;
        bool cleared_after_writes = false;
    };
    std::unordered_map<VkImage, DepthClearStats> depth_clear_stats;
    std::unordered_set<VkImage> force_eager_depth_snap_images;
    std::vector<DrsProjJitter::DrawUboRef> recorded_proj_jitter_refs;
    std::string depth_census_logged;
    uint64_t depth_census_last_frame = 0;
    bool depth_census_has_logged = false;
    VkImage depth_census_fast_selected = VK_NULL_HANDLE;
    uint32_t depth_census_fast_writes = 0;
    size_t depth_census_fast_count = 0;
    const char* depth_census_fast_reason = nullptr;
    VkImage motion_census_fast_selected = VK_NULL_HANDLE;
    size_t motion_census_fast_count = 0;
    const char* motion_census_fast_reason = nullptr;
    size_t synced_heap_table_img_count = 0;
    uint32_t synced_heap_table_rw = 0;
    uint32_t synced_heap_table_rh = 0;
    bool saw_transparent_drs_draws = false;
    bool obj_mv_cleared_in_frame = false;
    bool obj_mv_wrote_in_frame = false;
    bool obj_mv_cleared_in_cb = false;
    bool obj_mv_wrote_in_cb = false;
    bool reactive_cleared_in_frame = false;
    bool reactive_cleared_in_cb = false;
    bool reactive_wrote_in_frame = false;
    std::unordered_set<uint64_t> obj_mv_probed_pipes;
    std::vector<MotionCandidate> current_pass_motion_candidates;
    std::vector<MotionCandidate> motion_candidates;
    std::vector<Frames::FrameUniform> last_scene_uniforms;
    uint32_t best_scene_uniforms_draws = 0;
    bool best_scene_uniforms_mrt = false;
    // Resolved at vkQueueSubmit (after DXVK's descriptor sync); survives ResetDeviceFrameStateLocked
    // so the next frame's upscaler can read camera UBOs from HEAP_WITH_PUSH_INDEX descriptors.
    std::vector<Frames::FrameUniform> prev_heap_scene_uniforms;
    uint32_t best_heap_scene_uniforms_draws = 0;
    bool best_heap_scene_uniforms_mrt = false;
    bool viewport_y_flipped_in_frame = false;
    bool viewport_y_known_in_frame = false;
    SceneSnapshot active_scene_snapshot;
    SceneJitterTelemetry scene_jitter;
    /// Persistent across `ResetDeviceFrameStateLocked` (cleared only on device reset): tracks
    /// scene IDs, preset/extent transitions for FSR history reset, and previous scene's actual
    /// applied jitter.
    uint64_t next_scene_id = 0;
    bool has_completed_scene = false;
    VkExtent2D prev_completed_render_extent{};
    VkExtent2D prev_completed_scene_extent{};
    bool prev_completed_native_aa = false;
    bool pending_history_reset = false;
    bool prev_scene_jitter_was_applied = false;
    float prev_scene_applied_jitter[2] = {0.0f, 0.0f};
    DrsProjJitter::FramePatchState proj_jitter_state;
    DrsProjJitter::SharedCameraSnapshot shared_heap_camera;
    std::string motion_census_logged;
    uint64_t motion_census_last_frame = 0;
    bool motion_census_has_logged = false;

    mutable uint64_t heap_sync_mut_epoch = 0;
    mutable size_t heap_sync_img_count = SIZE_MAX;
    mutable uint64_t heap_sync_img_xor = 0;
    mutable uint64_t heap_sync_img_sum = 0;
    mutable float heap_sync_sx = -1.0f;
    mutable float heap_sync_sy = -1.0f;
    uint64_t written_scene_info_id = 0;
    uint32_t written_scene_info_w = 0;
    uint32_t written_scene_info_h = 0;
    bool written_scene_info_yflip = false;
};

constexpr size_t kDrsCmdShardCount = 64;

struct alignas(64) DrsCmdShard {
    std::mutex mutex;
    std::unordered_map<VkCommandBuffer, std::unique_ptr<CommandState>> commands;
};

struct GlobalState {
    std::shared_mutex mutex;
    std::mutex pool_mutex;
    DrsCmdShard cmd_shards[kDrsCmdShardCount];
    std::atomic<uint64_t> cmd_epoch{1};
    std::atomic<uint64_t> rec_cmd_epoch{1};
    std::atomic<uint64_t> pipe_epoch{1};
    std::atomic<uint64_t> destroy_seq{0};
    std::atomic<uint64_t> present_epoch{1};
    std::atomic<uint64_t> frame_state_epoch{1};
    struct DestroyedImageEntry {
        uint64_t seq = 0;
        VkImage image = VK_NULL_HANDLE;
    };
    struct DestroyedViewEntry {
        uint64_t seq = 0;
        VkImageView view = VK_NULL_HANDLE;
    };
    std::deque<DestroyedImageEntry> destroyed_images;
    std::deque<DestroyedViewEntry> destroyed_views;
    std::unordered_map<VkDevice, DeviceInternalPool> devices;
    std::unordered_map<VkDevice, DeviceFrameState> device_frames;
    std::unordered_map<VkImage, ImageExtent> images;
    std::unordered_map<VkRenderPass, RenderPassRecord> render_passes;
    std::unordered_map<VkShaderModule, std::shared_ptr<const std::vector<uint32_t>>> shader_modules;
    std::unordered_map<VkShaderModule, StageDescriptorMappings> shader_module_mappings;
    std::unordered_map<DrsModuleCacheKey, DrsModuleCacheEntry, DrsModuleCacheKeyHash>
        drs_module_cache;
    std::unordered_map<VkPipeline, GraphicsPipelineRecord> graphics_pipelines;
    std::unordered_map<VkPipeline, ComputePipelineRecord> compute_pipelines;
    std::unordered_map<VkCommandPool, std::unordered_set<VkCommandBuffer>> command_pool_buffers;
    static constexpr size_t kLayoutShards = 32;
    struct alignas(64) DrsLayoutShard {
        mutable std::mutex mutex;
        std::unordered_map<VkImage, VkImageLayout> map;
    };
    DrsLayoutShard layout_shards[kLayoutShards];

    template <typename H>
    static uint64_t HandleBits(H h) noexcept {
        if constexpr (std::is_pointer_v<H>) {
            return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h));
        } else {
            return static_cast<uint64_t>(h);
        }
    }
    static size_t LayoutShardIdx(VkImage img) noexcept {
        const uint64_t v = HandleBits(img);
        return static_cast<size_t>((v >> 4) ^ (v >> 13)) & (kLayoutShards - 1);
    }
    void SetImageLayout(VkImage img, VkImageLayout layout) {
        if (img == VK_NULL_HANDLE || layout == VK_IMAGE_LAYOUT_UNDEFINED) return;
        DrsLayoutShard& sh = layout_shards[LayoutShardIdx(img)];
        std::scoped_lock lk{sh.mutex};
        auto [it, inserted] = sh.map.try_emplace(img, layout);
        if (!inserted && it->second != layout) {
            it->second = layout;
        }
    }
    VkImageLayout GetImageLayout(VkImage img, VkImageLayout fallback = VK_IMAGE_LAYOUT_UNDEFINED) const {
        if (img == VK_NULL_HANDLE) return fallback;
        const DrsLayoutShard& sh = layout_shards[LayoutShardIdx(img)];
        std::scoped_lock lk{sh.mutex};
        const auto it = sh.map.find(img);
        return it != sh.map.end() ? it->second : fallback;
    }
    void EraseImageLayout(VkImage img) {
        if (img == VK_NULL_HANDLE) return;
        DrsLayoutShard& sh = layout_shards[LayoutShardIdx(img)];
        std::scoped_lock lk{sh.mutex};
        sh.map.erase(img);
    }
    void ClearImageLayouts() {
        for (size_t i = 0; i < kLayoutShards; ++i) {
            std::scoped_lock lk{layout_shards[i].mutex};
            layout_shards[i].map.clear();
        }
    }

    uint32_t largest_color_w = 0;
    uint32_t largest_color_h = 0;
    mutable uint32_t last_swapchain_w = 0;
    mutable uint32_t last_swapchain_h = 0;
    std::mutex pipe_cache_mutex;
    std::vector<std::shared_ptr<void>> pipe_caches;
};

CommandState* FastRecordingCommandState(GlobalState& state, VkCommandBuffer cmd);
CommandState* LockCommandState(GlobalState& state, VkCommandBuffer cmd,
                               std::unique_lock<std::mutex>* guard, bool create_if_missing);
CommandState* RecordingCommandStateFast(GlobalState& state, VkCommandBuffer cmd,
                                        bool create_if_missing = false);
void ResetCommandStateKeepCapacity(CommandState& cs);
void RefreshCommandPassFastState(const DeviceFrameState* ds, CommandState& cs);
void RecomputeDrawFastState(CommandState& cs, uint64_t known_omv_epoch = 0) noexcept;
void ReconcileCommandDestroyedHandlesLocked(const GlobalState& state, CommandState& cs);



// Shared state accessors (defined in drs_viewport.cpp).
GlobalState& State();
DeviceFrameState& FrameStateForLocked(GlobalState& state, VkDevice device);
extern std::atomic<uint32_t> patched_shaders;
extern thread_local bool in_pre_ui_insertion;

// Format, extent, and geometry helpers (defined in drs_pass_common.cpp).
bool IsSdrDisplayFormat(VkFormat format);
bool SupportsStorageAugment(VkFormat format);
bool IsCompressibleDrsColorFormat(VkFormat format);
bool IsFinalSceneColorFormat(VkFormat format);
bool IsSupportedUpscalerColorFormat(VkFormat format);
bool IsSupportedUpscalerDepthFormat(VkFormat format);
bool IsPowerOfTwoExtent(uint32_t value);
bool IsImageEligibleForDrsLocked(const GlobalState& state, VkImage image, bool is_depth);
bool IsImageEligibleForStorageOutputLocked(const GlobalState& state, VkImage image);
bool IsImageEligibleForBlitDrsLocked(const GlobalState& state, VkImage image);
bool HasMatchingEligibleSceneColorImageLocked(const GlobalState& state, VkDevice device,
                                              uint32_t target_w, uint32_t target_h);
VkImageAspectFlags AspectMaskForBarrier(VkFormat format);
void ResolveExtentsLocked(const GlobalState& state, uint32_t hint_w, uint32_t hint_h,
                          uint32_t* out_render_w, uint32_t* out_render_h, uint32_t* out_display_w,
                          uint32_t* out_display_h, float* out_scale_x, float* out_scale_y,
                          float* out_raw_scale_x = nullptr, float* out_raw_scale_y = nullptr);
bool MatchFullSceneTarget(uint32_t target_w, uint32_t target_h, uint32_t base_display_w,
                          uint32_t base_display_h, uint32_t base_render_w, uint32_t base_render_h,
                          float raw_scale_x, float raw_scale_y, uint32_t scene_display_w,
                          uint32_t scene_display_h, bool has_depth_or_hdr, bool allow_scene_size,
                          uint32_t* out_pass_display_w, uint32_t* out_pass_display_h,
                          uint32_t* out_pass_render_w, uint32_t* out_pass_render_h);
VkRect2D ScaleRect(const VkRect2D& rect, float scale_x, float scale_y, uint32_t render_w,
                   uint32_t render_h, uint32_t display_w, uint32_t display_h);
VkViewport ScaleViewport(const VkViewport& vp, float scale_x, float scale_y, float jitter_x,
                         float jitter_y);

// Internal target pool (defined in drs_target_pool.cpp).
DeviceCleanupFns CaptureDeviceFns(VkDevice device);
void EnsureDevicePoolLocked(GlobalState& state, VkDevice device);
bool FormatSupportsBlitLocked(GlobalState& state, VkDevice device, VkFormat format, bool need_src,
                              bool need_dst);
void DestroyInternalImage(const DeviceCleanupFns& fns, InternalImage* img);
bool AcquireCroppedPair(VkDevice device, uint32_t render_w, uint32_t render_h,
                        uint32_t display_w, uint32_t display_h, VkFormat color_format,
                        VkFormat depth_format, bool need_display_staging, InternalPair* out_pair,
                        VkFormat motion_format = VK_FORMAT_UNDEFINED,
                        bool need_transparency = false, bool need_reactive = false);
bool AcquireSavedSceneDepth(VkDevice device, uint32_t width, uint32_t height, VkFormat depth_format,
                            InternalImage* out_img);
bool UnpackTransparentMask(VkDevice device, VkCommandBuffer cmd, uint32_t render_w,
                           uint32_t render_h, uint32_t stride_px, const InternalImage& out_img);
bool UnpackReactiveMask(VkDevice device, VkCommandBuffer cmd, uint32_t render_w,
                        uint32_t render_h, const InternalImage& out_img);
void DestroyDevicePoolResources(DeviceInternalPool& pool);

// Pipeline & shader variant cache (defined in drs_pipeline_cache.cpp).
VkPipeline GetOrCreateMaskedGraphicsVariant(VkPipeline original, const DrsBindingMask& mask,
                                            bool scaled_viewport, float pass_scale_x = 0.0f,
                                            float pass_scale_y = 0.0f);
VkPipeline GetOrCreateMaskedComputeVariant(VkPipeline original, const DrsBindingMask& mask);
VkPipeline GetOrCreateHeapGraphicsVariant(VkPipeline original, const HeapVariantRequest& req,
                                          HeapVariantEntry* out_entry = nullptr);
VkPipeline GetOrCreateHeapGraphicsVariant(VkPipeline original, bool scaled_viewport,
                                          bool post_upscale, float pass_scale_x = 0.0f,
                                          float pass_scale_y = 0.0f,
                                          bool with_object_mv = false,
                                          bool with_mip_bias = false,
                                          bool with_reactive = false);
VkPipeline GetOrCreateNativeAaGraphicsVariant(VkPipeline original,
                                              bool* out_has_vs_jitter = nullptr);
/// Profile key `drs_native_aa` / env `BINE_DRS_NATIVE_AA` (default `1`): enables explicit FSR 3.1
/// Native AA (`temporal_scene = true, is_scaled = false`) when `render_scale == 1.0`.
bool NativeAaEnabled();
/// Profile key `drs_honest_jitter` / env `BINE_DRS_HONEST_JITTER` (default `1`): reports only the
/// actual 3D jitter applied to rendered draws (`0,0` when suppressed or unapplied) to the contract.
bool HonestJitterEnabled();
/// Profile key `drs_scene_snapshot` / env `BINE_DRS_SCENE_SNAPSHOT` (default `1`): locks an
/// immutable `SceneSnapshot` before the first 3D draw of each scene.
bool SceneSnapshotEnabled();
bool IsNativeAaModeActive();
bool DrsMipBiasEnabled();
float DrsMipBiasExtra();
/// Profile key `fsr_reactive` / `BINE_FSR_REACTIVE`: `generated` (default) writes the reactive
/// mask from the blend contribution of transparent scene draws, `off` keeps it disabled.
bool ReactiveMaskEnabled();
bool ReactiveSplitEnabled();
inline bool ObjectMvEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("BINE_FSR_OBJECT_MV");
        return env == nullptr || std::strcmp(env, "0") != 0;
    }();
    return enabled;
}
VkPipeline GetOrCreateHeapComputeVariant(VkPipeline original, bool post_upscale = false);
std::vector<uint64_t> FindEligibleHeapImageBindings(
    const std::vector<VkDescriptorSetAndBindingMappingEXT>& mappings);
uint32_t ChooseUnusedHeapSynthSet(
    const std::vector<VkDescriptorSetAndBindingMappingEXT>& mappings);
void* BuildHeapExtendedStagePnext(
    const void* orig_pnext,
    const std::vector<VkDescriptorSetAndBindingMappingEXT>& base_mappings,
    const std::vector<DrsSpirv::HeapPatchedBinding>& patched_bindings,
    std::vector<VkDescriptorSetAndBindingMappingEXT>* out_mappings,
    VkShaderDescriptorSetAndBindingMappingInfoEXT* out_map_info,
    void** out_kept_pnext_to_free);
bool IsDrsImage(const CommandState& cs, const DeviceFrameState* ds, VkImage image);
bool BuildDrsBindingMask(const CommandState& cs, const DeviceFrameState* ds,
                         const std::vector<Frames::FrameImage>& sampled, DrsBindingMask* mask);

inline void MergeDepthCandidate(std::vector<DepthCandidate>& dst, const Frames::FrameImage& img,
                                uint32_t writes, uint32_t pass_idx) {
    if (img.image == VK_NULL_HANDLE || writes == 0) {
        return;
    }
    for (DepthCandidate& c : dst) {
        if (c.image.image == img.image) {
            c.depth_writes += writes;
            if (img.view != VK_NULL_HANDLE) {
                c.image = img;
            }
            c.pass_index = std::max(c.pass_index, pass_idx);
            return;
        }
    }
    DepthCandidate c;
    c.image = img;
    c.depth_writes = writes;
    c.pass_index = pass_idx;
    dst.push_back(c);
}

// Common pass / frame / viewport helpers (defined in drs_pass_common.cpp).
void ApplyActiveViewportScissor(VkCommandBuffer cmd);
void SyncLayerJitterPush(VkCommandBuffer cmd);
void ResetDeviceFrameStateLocked(DeviceFrameState& ds, VkDevice device,
                                 bool preserve_early_queue = false);
void ResetAllFrameStatesLocked(GlobalState& state);
void SyncFrameNumberLocked(DeviceFrameState& ds, VkDevice device);
void LogPreUiMrtSkipOnce();
void LogAllBindingsFallbackOnce(VkCommandBuffer cmd, size_t sampled_count, size_t drs_images_count,
                                size_t mask_count, uint32_t stage_count, size_t lib_count,
                                bool has_frag_stage, bool is_dispatch = false);
constexpr uint32_t kMinDepthSnapshotDraws = 2;

bool CopySceneDepthSnapshot(VkCommandBuffer cmd, VkDevice device,
                            const Frames::FrameImage& src_depth, VkImageLayout src_old_layout,
                            uint32_t copy_w, uint32_t copy_h, uint32_t writes);
void MaybeSnapshotPassDepthEnd(VkCommandBuffer cmd, VkDevice pass_dev, uint64_t pass_rec_frame,
                               const Frames::FrameImage& pass_depth, uint32_t pass_depth_writes);
struct SplitDepthTarget {
    Frames::FrameImage image;
    VkImageSubresourceRange subresource{0, 0, 1, 0, 1};
};
template <typename T>
inline unsigned long long HandleBits(T h) {
    if constexpr (std::is_pointer_v<T>) {
        return static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(h));
    } else {
        return static_cast<unsigned long long>(h);
    }
}
void TryRunSynthesizedUpscalerBeforeUi(VkCommandBuffer cmd, bool upscale_depth = false,
                                       const Frames::FrameImage* split_color = nullptr,
                                       const SplitDepthTarget* split_depth = nullptr,
                                       bool* out_depth_blitted = nullptr);
void FlushUnmergedPassStatsLocked(CommandState& cs, DeviceFrameState& ds);
void EvaluateAndEnterPass(VkCommandBuffer cmd, VkRect2D* render_area,
                          const PassEntryInputs& inputs,
                          CommandState* known_cs = nullptr,
                          const DeviceData* known_dev = nullptr);
void EndPassCommonLocked(VkCommandBuffer cmd, CommandState& cs);
struct DrsScaleGeometry {
    VkExtent2D display{};
    VkExtent2D render{};
    float raw_x = 1.0f;
    float raw_y = 1.0f;
};
void SyncHeapTableLocked(const GlobalState& state, VkDevice device, DeviceFrameState& ds,
                         DrsScaleGeometry base = {});
namespace detail {
extern std::atomic<int32_t> g_diagnostics_interval;
uint32_t DiagnosticsIntervalSlow();
} // namespace detail
inline uint32_t DiagnosticsInterval() {
    const int32_t v = detail::g_diagnostics_interval.load(std::memory_order_relaxed);
    return v >= 0 ? static_cast<uint32_t>(v) : detail::DiagnosticsIntervalSlow();
}

/// How full-resolution and DRS-scaled content met in one frame. Each makes the pre-UI upscale show
/// a wrong picture (typically the top-left 1/scale of the scene zoomed to full screen), so such a
/// frame is not upscaled and DRS is vetoed (Verdict::Reason::MixedResolution).
enum MixedKind : uint8_t {
    kMixedNone = 0,
    /// A non-DRS pass or unscaled dispatch wrote into an image holding DRS-scaled content.
    kMixedOverwrite = 1,
    /// A DRS pass would render into an attachment holding full-resolution content.
    kMixedAttach = 2,
    /// A DRS pass or scaled dispatch sampled an image holding full-resolution content.
    kMixedSample = 3,
    /// A scaled dispatch wrote into a storage image holding full-resolution content.
    kMixedStorage = 4,
    /// A DRS pass sampled a scene-sized image not rendered in this frame: a persistent
    /// full-resolution copy of an earlier scene that the game composites again.
    kMixedPersistent = 5,
};
const char* MixedKindName(uint8_t kind);
/// BINE_DRS_MIXED_GUARD / profile `drs_mixed_guard`: 1 (default) acts on mixed frames, 0 only
/// detects and logs them.
bool MixedGuardEnabled();
void NoteMixedLocked(CommandState& cs, DeviceFrameState* ds, VkCommandBuffer cmd, uint8_t kind,
                     uint32_t w, uint32_t h, VkFormat fmt);

/// Frame event trace (recorded only with `diagnostics` on). The last frames of events are dumped
/// on a mixed frame, on a suspicious upscale and when the DRS pass count of presented frames
/// changes regime; dumps are rate-limited.
enum TraceKind : uint16_t {
    kTraceBeginCb = 1,
    kTracePass = 2,
    kTraceDispatch = 3,
    kTraceRollover = 4,
    kTraceUpscale = 5,
    kTraceUpscaleSkip = 6,
    kTraceSubmit = 7,
    kTracePresent = 8,
    kTraceMixed = 9,
    /// A draw sampled an image (first few per pass); flags kTfTouchesDrs when it is DRS-scaled.
    kTraceSample = 10,
    /// A command buffer begun before the early rollover joined the current frame.
    kTraceAdopt = 11,
    /// Pass-end draw statistics (emitted in EndPassCommonLocked when TraceEnabled()).
    kTracePassEnd = 12,
    /// Debug: an image removed from the DRS heap table (arg: 1 pass write, 2 compute write, 3 split).
    kTraceTableDel = 13,
};
enum TraceFlags : uint32_t {
    kTfDrs = 1u << 0,
    kTfDepth = 1u << 1,
    kTfSwap = 1u << 2,
    kTfHdr = 1u << 3,
    kTfUiBoundary = 1u << 4,
    kTfMrt = 1u << 5,
    kTfAlreadyUpscaled = 1u << 6,
    kTfHadDrsScene = 1u << 7,
    kTfVetoed = 1u << 8,
    kTfFullSceneColor = 1u << 9,
    kTfTargetsEligible = 1u << 10,
    kTfFullSceneDepth = 1u << 11,
    kTfAttachFullres = 1u << 12,
    kTfLoadPreserve = 1u << 13,
    kTfMixed = 1u << 14,
    kTfTouchesDrs = 1u << 15,
    kTfOtherFrame = 1u << 16,
    kTfPipeUi = 1u << 17,
    kTfRpUi = 1u << 18,
    kTfOffscreenSdr = 1u << 19,
    kTfMaySampleLastDrs = 1u << 20,
    kTfUiNative = 1u << 21,
};
inline bool TraceEnabled() { return DiagnosticsInterval() > 0; }
void TraceEvent(uint16_t kind, VkCommandBuffer cmd, uint64_t rec_frame, uint64_t cur_frame,
                uint32_t w, uint32_t h, VkFormat fmt, uint32_t flags, uint32_t arg,
                VkImage image = VK_NULL_HANDLE);
void TracePassEnd(VkCommandBuffer cmd, const CommandState& cs);
void DumpTrace(const char* why, uint64_t frame, bool force = false);
void PollTraceDump(uint64_t frame);
void ResetPassDiagCounters(CommandState& cs);
/// Per-presented-frame counters reported by MaybeLogDiagStatus.
void NoteFrameDiag(bool mixed, uint32_t rollovers);
/// Takes and resets the counters since the previous status line; seconds since layer start.
void TakeFrameDiagCounters(uint32_t* mixed_frames, uint32_t* rollovers, double* seconds);
/// BeforeDraw of a DRS pass: flags the frame mixed when a bound sampled image is full-resolution.
void CheckDrsDrawSamplesFullres(VkCommandBuffer cmd);
/// BeforeDraw during a MixedResolution veto: reports whether the draw samples a known persistent
/// full-resolution image (Verdict::NoteMixedPersistentSeen).
/// Draws per pass that PassivePersistentCheck may inspect during a MixedResolution veto.
constexpr uint32_t kMaxPassiveChecksPerPass = 4;
void PassivePersistentCheck(VkCommandBuffer cmd);
/// Moves CommandState::pending_persistent_image into the device set (exclusive lock held).
void MergePendingPersistentLocked(CommandState& cs, DeviceFrameState& ds);
/// A command buffer that began before the early next-frame rollover and has recorded no scene
/// work joins the current frame instead of keeping the previous frame number.
void AdoptCurrentFrameLocked(CommandState& cs, DeviceFrameState& ds);
/// OnPresent (state lock held): per-frame counters, PRESENT trace event and regime-change dumps.
void OnPresentDiagLocked(DeviceFrameState& ds, bool upscaled, uint32_t drs_passes, bool mixed,
                         bool early);
void LogDiagUnresolvedLocked(DeviceFrameState& ds, const char* reason, uint64_t frame);
void MaybeLogDiagStatus(uint64_t frame, uint32_t drs_passes, bool upscaled, uint32_t cam_quality,
                        bool spatial_only, bool vetoed, const char* veto_reason,
                        uint32_t display_w, uint32_t display_h, uint32_t scene_w, uint32_t scene_h,
                        VkImage depth_src_image = VK_NULL_HANDLE, uint32_t depth_src_writes = 0,
                        uint64_t dup_frames = 0, const char* gate_reason = nullptr);

} // namespace BineShaderMods::DrsViewport
