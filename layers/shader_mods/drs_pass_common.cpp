// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: shared pass entry/exit, pre-UI upscaler boundary, and viewport/scissor
// scaling for `scale_mode=drs_viewport`.

#include "drs_viewport_internal.h"
#include "drs_cbv_census.h"
#include "drs_heap.h"
#include "drs_profile.h"
#include "implicit_profile.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace BineShaderMods::DrsViewport {

bool IsSdrDisplayFormat(VkFormat format) {
    switch (format) {
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        return true;
    default:
        return false;
    }
}

bool AllColorTargetsSdr(const std::vector<Frames::FrameImage>& color_targets) {
    if (color_targets.empty()) {
        return false;
    }
    for (const Frames::FrameImage& col : color_targets) {
        if (!IsSdrDisplayFormat(col.format)) {
            return false;
        }
    }
    return true;
}

bool UiLayersNativeEnabled() {
    static const bool enabled = [] {
        const char* value =
            ImplicitProfile::Lookup("BINE_DRS_UI_LAYERS_NATIVE", "drs_ui_layers_native");
        return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

bool SupportsStorageAugment(VkFormat format) {
    return format == VK_FORMAT_R16G16B16A16_SFLOAT || format == VK_FORMAT_R8G8B8A8_UNORM ||
           format == VK_FORMAT_R32G32B32A32_SFLOAT;
}

bool IsCompressibleDrsColorFormat(VkFormat format) {
    switch (format) {
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R16G16B16A16_UNORM:
    case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8_UNORM:
        return true;
    default:
        return false;
    }
}

bool IsFinalSceneColorFormat(VkFormat format) {
    switch (format) {
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R16G16B16A16_UNORM:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
        return true;
    default:
        return false;
    }
}

bool IsSupportedUpscalerColorFormat(VkFormat format) {
    return format == VK_FORMAT_R16G16B16A16_SFLOAT || format == VK_FORMAT_R8G8B8A8_UNORM;
}

bool IsSupportedUpscalerDepthFormat(VkFormat format) {
    switch (format) {
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R16_UNORM:
        return true;
    default:
        return false;
    }
}

bool IsPowerOfTwoExtent(uint32_t value) { return value != 0 && (value & (value - 1)) == 0; }

bool IsImageEligibleForDrsLocked(const GlobalState& state, VkImage image, bool /*is_depth*/) {
    if (image == VK_NULL_HANDLE) {
        return false;
    }
    const auto it = state.images.find(image);
    if (it == state.images.end()) {
        return true; // external/swapchain image without vkCreateImage record
    }
    if (it->second.samples != VK_SAMPLE_COUNT_1_BIT ||
        (it->second.usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0) {
        return false;
    }
    if ((it->second.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0) {
        return false;
    }
    return true;
}

bool IsImageEligibleForStorageOutputLocked(const GlobalState& state, VkImage image) {
    if (!IsImageEligibleForDrsLocked(state, image, false)) {
        return false;
    }
    const auto it = state.images.find(image);
    if (it == state.images.end()) {
        return true;
    }
    return (it->second.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0;
}

bool IsImageEligibleForBlitDrsLocked(const GlobalState& state, VkImage image) {
    if (image == VK_NULL_HANDLE) {
        return false;
    }
    const auto it = state.images.find(image);
    if (it == state.images.end()) {
        return true;
    }
    if (it->second.samples != VK_SAMPLE_COUNT_1_BIT ||
        (it->second.usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0) {
        return false;
    }
    return (it->second.usage &
            (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) ==
           (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
}

/// True when a depth-only pass is allowed to enter DRS: a same-size final scene colour image is
/// already known (DXVK/vkd3d-proton create scene targets during swapchain/device init), or no
/// same-size non-compressible colour attachment has been observed yet.
bool HasMatchingEligibleSceneColorImageLocked(const GlobalState& state, VkDevice device,
                                              uint32_t target_w, uint32_t target_h) {
    if (target_w == 0 || target_h == 0) {
        return false;
    }
    if (device != VK_NULL_HANDLE) {
        const auto dev_it = state.device_frames.find(device);
        if (dev_it == state.device_frames.end()) {
            return true;
        }
        const uint64_t key = (static_cast<uint64_t>(target_w) << 32) | target_h;
        const auto ext_it = dev_it->second.scene_color_extents.find(key);
        if (ext_it == dev_it->second.scene_color_extents.end()) {
            return true;
        }
        if (ext_it->second.eligible_final_count > 0) {
            return true;
        }
        return ext_it->second.contradicting_count == 0;
    }
    bool contradicting = false;
    for (const auto& [img, ext] : state.images) {
        if (ext.width != target_w || ext.height != target_h ||
            (ext.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0) {
            continue;
        }
        if (ext.samples != VK_SAMPLE_COUNT_1_BIT ||
            (ext.usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0) {
            continue;
        }
        if (IsFinalSceneColorFormat(ext.format) &&
            IsImageEligibleForDrsLocked(state, img, false)) {
            return true;
        }
        if (!IsCompressibleDrsColorFormat(ext.format) ||
            !IsImageEligibleForDrsLocked(state, img, false)) {
            contradicting = true;
        }
    }
    return !contradicting;
}

uint32_t MinSceneDepthWrites() {
    static const uint32_t value = [] {
        const char* v = ImplicitProfile::Lookup("BINE_DRS_MIN_SCENE_DEPTH_WRITES",
                                                "drs_min_scene_depth_writes");
        const long n = v != nullptr ? std::strtol(v, nullptr, 10) : 0;
        return n > 0 ? static_cast<uint32_t>(n) : 1u;
    }();
    return value;
}

namespace {

bool LookupSwitchDefaultOn(const char* env_name, const char* profile_key) {
    const char* v = ImplicitProfile::Lookup(env_name, profile_key);
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 &&
           std::strcmp(v, "false") != 0 && std::strcmp(v, "no") != 0;
}

} // namespace

// Rollback switches (all default to 1 / enabled):
//   - BINE_DRS_NATIVE_AA / profile `drs_native_aa`: explicit FSR 3.1 Native AA at scale = 1.0.
//   - BINE_DRS_HONEST_JITTER / profile `drs_honest_jitter`: pass only actually-applied 3D jitter
//     to frame_contract / vs_jpx (0,0 when suppressed or unapplied).
//   - BINE_DRS_SCENE_SNAPSHOT / profile `drs_scene_snapshot`: lock immutable SceneSnapshot per scene.
bool NativeAaEnabled() {
    static const bool enabled = LookupSwitchDefaultOn("BINE_DRS_NATIVE_AA", "drs_native_aa");
    return enabled;
}

bool HonestJitterEnabled() {
    static const bool enabled =
        LookupSwitchDefaultOn("BINE_DRS_HONEST_JITTER", "drs_honest_jitter");
    return enabled;
}

bool SceneSnapshotEnabled() {
    static const bool enabled =
        LookupSwitchDefaultOn("BINE_DRS_SCENE_SNAPSHOT", "drs_scene_snapshot");
    return enabled;
}

bool IsNativeAaModeActive() {
    if (!NativeAaEnabled() || !FramePipeline::Synthesized::Active() ||
        !FramePipeline::Synthesized::TemporalBackendConfigured() || !FramePipeline::Requested()) {
        return false;
    }
    uint32_t exp_rw = 0, exp_rh = 0;
    if (FramePipeline::Synthesized::ExplicitRenderResolution(&exp_rw, &exp_rh)) {
        return false;
    }
    const float rscale = FramePipeline::Synthesized::RenderScale();
    return std::fabs(rscale - 1.0f) <= 1e-4f;
}

bool DrsMipBiasEnabled() {
    static const bool enabled = [] {
        const char* v = ImplicitProfile::Lookup("BINE_DRS_MIP_BIAS", "drs_mip_bias");
        if (v == nullptr || v[0] == '\0') {
            return true;
        }
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 &&
               std::strcmp(v, "false") != 0 && std::strcmp(v, "no") != 0;
    }();
    return enabled;
}

bool ReactiveMaskEnabled() {
    static const bool enabled = [] {
        const char* v = ImplicitProfile::Lookup("BINE_FSR_REACTIVE", "fsr_reactive");
        if (v == nullptr || v[0] == '\0') {
            return true;
        }
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 &&
               std::strcmp(v, "false") != 0 && std::strcmp(v, "no") != 0;
    }();
    return enabled;
}

bool ReactiveSplitEnabled() {
    static const bool enabled =
        LookupSwitchDefaultOn("BINE_FSR_REACTIVE_SPLIT", "fsr_reactive_split");
    return enabled;
}

float DrsMipBiasExtra() {    static const float extra = [] {
        const char* v =
            ImplicitProfile::Lookup("BINE_DRS_MIP_BIAS_EXTRA", "drs_mip_bias_extra");
        if (v == nullptr || v[0] == '\0') {
            return 0.0f;
        }
        char* end = nullptr;
        const float parsed = std::strtof(v, &end);
        if (end == v || !std::isfinite(parsed)) {
            Log("bine-shader-mods: invalid drs_mip_bias_extra=%s, using 0.0\n", v);
            return 0.0f;
        }
        return parsed;
    }();
    return extra;
}

VkImageAspectFlags AspectMaskForBarrier(VkFormat format) {
    if (format == VK_FORMAT_S8_UINT) {
        return VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    if (format == VK_FORMAT_D24_UNORM_S8_UINT || format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
        format == VK_FORMAT_D16_UNORM_S8_UINT) {
        return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    if (IsDepthFormat(static_cast<uint32_t>(format))) {
        return VK_IMAGE_ASPECT_DEPTH_BIT;
    }
    return VK_IMAGE_ASPECT_COLOR_BIT;
}

void ResolveExtentsLocked(const GlobalState& state, uint32_t hint_w, uint32_t hint_h,
                          uint32_t* out_render_w, uint32_t* out_render_h, uint32_t* out_display_w,
                          uint32_t* out_display_h, float* out_scale_x, float* out_scale_y,
                          float* out_raw_scale_x, float* out_raw_scale_y) {
    uint32_t display_w = 0;
    uint32_t display_h = 0;
    if (!FramePipeline::Synthesized::ExplicitDisplayResolution(&display_w, &display_h)) {
        Frames::SwapchainExtent(&display_w, &display_h);
        if (display_w != 0 && display_h != 0) {
            state.last_swapchain_w = display_w;
            state.last_swapchain_h = display_h;
        } else if (state.last_swapchain_w != 0 && state.last_swapchain_h != 0) {
            display_w = state.last_swapchain_w;
            display_h = state.last_swapchain_h;
        } else {
            const char* swap_env = std::getenv("BINE_SHADER_FRAMES_SWAPCHAIN");
            if (swap_env != nullptr && std::strcmp(swap_env, "last") == 0) {
                display_w = state.largest_color_w != 0 ? state.largest_color_w : hint_w;
                display_h = state.largest_color_h != 0 ? state.largest_color_h : hint_h;
            }
        }
    }
    uint32_t render_w = 0;
    uint32_t render_h = 0;
    const float rscale = FramePipeline::Synthesized::RenderScale();
    const bool explicit_render =
        FramePipeline::Synthesized::ExplicitRenderResolution(&render_w, &render_h);
    if (!explicit_render) {
        if (rscale > 0.0f && rscale < 1.0f && display_w != 0 && display_h != 0) {
            render_w = FramePipeline::Synthesized::ScaledEven(display_w, rscale);
            render_h = FramePipeline::Synthesized::ScaledEven(display_h, rscale);
        } else {
            render_w = display_w;
            render_h = display_h;
        }
    }
    float sx = 1.0f;
    float sy = 1.0f;
    if (display_w != 0 && display_h != 0 && render_w != 0 && render_h != 0) {
        sx = static_cast<float>(render_w) / static_cast<float>(display_w);
        sy = static_cast<float>(render_h) / static_cast<float>(display_h);
    }
    // The un-rounded factor every pass target is scaled with. Synthesized::ResolveExtents applies
    // ScaledEven(display, RenderScale()) to the scene target; a nested/letterboxed target must use
    // the same factor, not the already quantized base render/display ratio, or the two paths round
    // the render extent differently (e.g. 1284 vs 1286) and the shader UV scale no longer matches
    // the compressed viewport.
    float raw_sx = sx;
    float raw_sy = sy;
    if (display_w != 0 && display_h != 0) {
        if (explicit_render) {
            raw_sx = static_cast<float>(render_w) / static_cast<float>(display_w);
            raw_sy = static_cast<float>(render_h) / static_cast<float>(display_h);
        } else if (rscale > 0.0f && rscale < 1.0f) {
            raw_sx = rscale;
            raw_sy = rscale;
        }
    }
    *out_render_w = render_w;
    *out_render_h = render_h;
    *out_display_w = display_w;
    *out_display_h = display_h;
    *out_scale_x = sx;
    *out_scale_y = sy;
    if (out_raw_scale_x != nullptr) {
        *out_raw_scale_x = raw_sx;
    }
    if (out_raw_scale_y != nullptr) {
        *out_raw_scale_y = raw_sy;
    }
}

/// Checks whether a pass target `(target_w, target_h)` is either exact display size, a
/// letterboxed/pillarboxed full-scene target inside a wider/taller swapchain (e.g. 1920x1080 3D
/// scene inside a 2560x1080 ultrawide swapchain in Metaphor: ReFantazio), or a scene-sized
/// internal render target the game upscales later (1280x720 inside a 1920x1080 window), and
/// outputs the pass's effective display and scaled render extents.
bool MatchFullSceneTarget(uint32_t target_w, uint32_t target_h, uint32_t base_display_w,
                          uint32_t base_display_h, uint32_t base_render_w, uint32_t base_render_h,
                          float raw_scale_x, float raw_scale_y, uint32_t scene_display_w,
                          uint32_t scene_display_h, bool has_depth_or_hdr, bool allow_scene_size,
                          uint32_t* out_pass_display_w, uint32_t* out_pass_display_h,
                          uint32_t* out_pass_render_w, uint32_t* out_pass_render_h) {
    if (!IsFullSceneTargetExtent(target_w, target_h, base_display_w, base_display_h,
                                 scene_display_w, scene_display_h, has_depth_or_hdr,
                                 allow_scene_size)) {
        return false;
    }
    if (target_w == base_display_w && target_h == base_display_h) {
        *out_pass_display_w = base_display_w;
        *out_pass_display_h = base_display_h;
        *out_pass_render_w = base_render_w;
        *out_pass_render_h = base_render_h;
        return base_render_w < base_display_w || base_render_h < base_display_h;
    }
    // Scale each target with the un-rounded factor: Synthesized::ResolveExtents derives the
    // contract render extent as ScaledEven(display, RenderScale()), so a nested scene target must
    // round identically. Using the quantized base render/display ratio here drifted by one e.g.
    // 1284 (viewport) vs 1286 (frame contract) and shifted the compressed image.
    const uint32_t rw = FramePipeline::Synthesized::ScaledEven(target_w, raw_scale_x);
    const uint32_t rh = FramePipeline::Synthesized::ScaledEven(target_h, raw_scale_y);
    *out_pass_display_w = target_w;
    *out_pass_display_h = target_h;
    *out_pass_render_w = rw;
    *out_pass_render_h = rh;
    return rw < target_w || rh < target_h;
}

VkRect2D ScaleRect(const VkRect2D& rect, float scale_x, float scale_y, uint32_t render_w,
                   uint32_t render_h, uint32_t display_w, uint32_t display_h) {
    if (rect.offset.x == 0 && rect.offset.y == 0 && rect.extent.width == display_w &&
        rect.extent.height == display_h && render_w != 0 && render_h != 0) {
        return VkRect2D{{0, 0}, {render_w, render_h}};
    }
    const int64_t scaled_ox =
        std::llround(static_cast<double>(rect.offset.x) * static_cast<double>(scale_x));
    const int64_t scaled_oy =
        std::llround(static_cast<double>(rect.offset.y) * static_cast<double>(scale_y));
    const int64_t max_ox = render_w != 0 ? static_cast<int64_t>(render_w) : 0x7fffffffLL;
    const int64_t max_oy = render_h != 0 ? static_cast<int64_t>(render_h) : 0x7fffffffLL;
    const int32_t ox = static_cast<int32_t>(std::clamp<int64_t>(scaled_ox, 0, max_ox));
    const int32_t oy = static_cast<int32_t>(std::clamp<int64_t>(scaled_oy, 0, max_oy));

    uint32_t ew = 0;
    if (rect.extent.width > 0) {
        const int64_t raw_w =
            std::llround(static_cast<double>(rect.extent.width) * static_cast<double>(scale_x));
        const uint64_t clamped_w = static_cast<uint64_t>(std::max<int64_t>(1, raw_w));
        if (render_w != 0) {
            const uint64_t avail_w =
                static_cast<uint64_t>(ox) < render_w ? render_w - static_cast<uint64_t>(ox) : 0;
            ew = static_cast<uint32_t>(std::min<uint64_t>(clamped_w, avail_w));
        } else {
            ew = static_cast<uint32_t>(std::min<uint64_t>(clamped_w, 0x7fffffffULL));
        }
    }
    uint32_t eh = 0;
    if (rect.extent.height > 0) {
        const int64_t raw_h =
            std::llround(static_cast<double>(rect.extent.height) * static_cast<double>(scale_y));
        const uint64_t clamped_h = static_cast<uint64_t>(std::max<int64_t>(1, raw_h));
        if (render_h != 0) {
            const uint64_t avail_h =
                static_cast<uint64_t>(oy) < render_h ? render_h - static_cast<uint64_t>(oy) : 0;
            eh = static_cast<uint32_t>(std::min<uint64_t>(clamped_h, avail_h));
        } else {
            eh = static_cast<uint32_t>(std::min<uint64_t>(clamped_h, 0x7fffffffULL));
        }
    }
    return VkRect2D{{ox, oy}, {ew, eh}};
}

VkViewport ScaleViewport(const VkViewport& vp, float scale_x, float scale_y, float jitter_x,
                         float jitter_y) {
    VkViewport out = vp;
    out.x = vp.x * scale_x + jitter_x;
    out.y = vp.y * scale_y + jitter_y;
    out.width = vp.width * scale_x;
    out.height = vp.height * scale_y;
    return out;
}

void ApplyActiveViewportScissor(VkCommandBuffer cmd) {
    if (DrsPerf::CmdRecordFast()) {
        GlobalState& state = State();
        if (CommandState* cs = FastRecordingCommandState(state, cmd); cs != nullptr) {
            if (!cs->in_pass) {
                return;
            }
            const bool prev_dirty = cs->vp_sc_dirty;
            cs->vp_sc_dirty = false;
            if (cs->bound_graphics == VK_NULL_HANDLE) {
                if (prev_dirty) {
                    RecomputeDrawFastState(*cs);
                }
                return;
            }
            if (cs->bound_pipe_has_dyn_vp_sc && cs->app_viewports_with_count.empty() &&
                cs->app_scissors_with_count.empty() &&
                (!cs->in_drs_pass || cs->cached_pass_scales_ready)) {
                const bool has_vp0 =
                    cs->app_viewports.size() == 1 && cs->app_viewport_set.size() >= 1 &&
                    cs->app_viewport_set[0];
                const bool has_sc0 =
                    cs->app_scissors.size() == 1 && cs->app_scissor_set.size() >= 1 &&
                    cs->app_scissor_set[0];
                const bool vp0_y_changed =
                    has_vp0 && cs->in_temporal_pass && cs->pass_is_3d_scene &&
                    (!cs->viewport_y_known ||
                     cs->viewport_y_flipped != (cs->app_viewports[0].height < 0.0f));
                if ((has_vp0 || cs->app_viewports.empty()) &&
                    (has_sc0 || cs->app_scissors.empty()) && !vp0_y_changed) {
                    const bool prev_vj = cs->viewport_jitter_applied;
                    const bool want_jitter =
                        cs->in_drs_pass && cs->pass_is_3d_scene && !cs->jitter_suppressed &&
                        !cs->bound_pipe_depth_test_off && cs->cached_vp_jitter_mode &&
                        cs->pass_render_w != 0 && cs->pass_display_w != 0;
                    cs->viewport_jitter_applied = want_jitter;
                    if (prev_dirty || prev_vj != want_jitter) {
                        RecomputeDrawFastState(*cs);
                    }
                    const DeviceData& d = Device(cmd);
                    if (has_vp0 && d.cmd_set_viewport != nullptr) {
                        const float jx =
                            (want_jitter && cs->cached_pass_jitter_ready) ? cs->cached_pass_jx
                                                                          : 0.0f;
                        const float jy =
                            (want_jitter && cs->cached_pass_jitter_ready) ? cs->cached_pass_jy
                                                                          : 0.0f;
                        const VkViewport vp =
                            cs->in_drs_pass
                                ? ScaleViewport(cs->app_viewports[0], cs->cached_pass_sx,
                                                cs->cached_pass_sy, jx, jy)
                                : cs->app_viewports[0];
                        d.cmd_set_viewport(cmd, 0, 1, &vp);
                    }
                    if (has_sc0 && d.cmd_set_scissor != nullptr) {
                        const VkRect2D sc =
                            cs->in_drs_pass
                                ? ScaleRect(cs->app_scissors[0], cs->cached_pass_sx,
                                            cs->cached_pass_sy, cs->pass_render_w,
                                            cs->pass_render_h, cs->pass_display_w,
                                            cs->pass_display_h)
                                : cs->app_scissors[0];
                        d.cmd_set_scissor(cmd, 0, 1, &sc);
                    }
                    return;
                }
            }
            cs->vp_sc_dirty = prev_dirty;
        }
    }
    struct ViewportSpan {
        uint32_t first = 0;
        uint32_t count = 0;
        VkViewport items[16]{};
        std::vector<VkViewport> overflow;
    };
    struct ScissorSpan {
        uint32_t first = 0;
        uint32_t count = 0;
        VkRect2D items[16]{};
        std::vector<VkRect2D> overflow;
    };
    ViewportSpan vp_spans_stack[4];
    std::vector<ViewportSpan> vp_spans_extra;
    uint32_t vp_span_count = 0;
    VkViewport vp_with_count_stack[16]{};
    std::vector<VkViewport> vp_with_count_extra;
    uint32_t vp_with_count_n = 0;
    bool use_vp_count = false;
    bool use_vp_count_ext = false;

    ScissorSpan sc_spans_stack[4];
    std::vector<ScissorSpan> sc_spans_extra;
    uint32_t sc_span_count = 0;
    VkRect2D sc_with_count_stack[16]{};
    std::vector<VkRect2D> sc_with_count_extra;
    uint32_t sc_with_count_n = 0;
    bool use_sc_count = false;
    bool use_sc_count_ext = false;

    bool in_drs = false;
    bool in_temporal = false;
    bool is_3d_scene = false;
    bool jitter_suppressed = false;
    bool want_jitter = false;
    bool has_snap_jitter = false;
    float snap_jitter[2] = {0.0f, 0.0f};
    uint64_t snap_scene_id = 0;
    VkDevice vp_dev = VK_NULL_HANDLE;
    bool new_y_flipped_val = false;
    uint64_t eff_frame = 0;
    uint32_t render_w = 0;
    uint32_t render_h = 0;
    uint32_t display_w = 0;
    uint32_t display_h = 0;
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    bool y_flipped_changed = false;
    {
        GlobalState& state = State();
        CommandState* cs = RecordingCommandStateFast(state, cmd);
        if (cs == nullptr || !cs->in_pass) {
            return;
        }
        cs->vp_sc_dirty = false;
        in_drs = cs->in_drs_pass;
        in_temporal = cs->in_temporal_pass;
        is_3d_scene = cs->pass_is_3d_scene;
        jitter_suppressed = cs->jitter_suppressed;
        vp_dev = cs->device;
        if (cs->scene_snapshot.valid && SceneSnapshotEnabled()) {
            has_snap_jitter = true;
            snap_jitter[0] = cs->scene_snapshot.cur_jitter[0];
            snap_jitter[1] = cs->scene_snapshot.cur_jitter[1];
            snap_scene_id = cs->scene_snapshot.scene_id;
        }
        eff_frame = cs->scene_snapshot.valid ? cs->scene_snapshot.jitter_index
                                             : cs->recorded_jitter_frame;
        std::shared_lock<std::shared_mutex> opt_state_guard;
        if (eff_frame == 0 && cs->device != VK_NULL_HANDLE) {
            opt_state_guard = std::shared_lock<std::shared_mutex>{state.mutex};
            const auto ds_it = state.device_frames.find(cs->device);
            if (ds_it != state.device_frames.end()) {
                eff_frame = ds_it->second.scene_jitter_index;
            }
        }
        if (cs->pass_display_w != 0 && cs->pass_display_h != 0 && cs->pass_render_w != 0 &&
            cs->pass_render_h != 0) {
            display_w = cs->pass_display_w;
            display_h = cs->pass_display_h;
            render_w = cs->pass_render_w;
            render_h = cs->pass_render_h;
            scale_x = static_cast<float>(render_w) / static_cast<float>(display_w);
            scale_y = static_cast<float>(render_h) / static_cast<float>(display_h);
        } else {
            if (!opt_state_guard.owns_lock()) {
                opt_state_guard = std::shared_lock<std::shared_mutex>{state.mutex};
            }
            ResolveExtentsLocked(state, cs->pass_display_w, cs->pass_display_h, &render_w,
                                 &render_h, &display_w, &display_h, &scale_x, &scale_y);
        }

        if (cs->bound_graphics == VK_NULL_HANDLE) {
            return;
        }
        const GraphicsPipelineRecord* pipe_ptr = nullptr;
        const uint64_t cur_pipe_epoch = state.pipe_epoch.load(std::memory_order_acquire);
        if (cs->current_pipe_fast != nullptr &&
            cs->current_pipe_fast->app_pipe == cs->bound_graphics &&
            cs->current_pipe_fast->pipe_epoch == cur_pipe_epoch &&
            cs->current_pipe_fast->rec_ptr != nullptr) {
            pipe_ptr = cs->current_pipe_fast->rec_ptr;
        } else {
            if (!opt_state_guard.owns_lock()) {
                opt_state_guard = std::shared_lock<std::shared_mutex>{state.mutex};
            }
            const auto pipe_it = state.graphics_pipelines.find(cs->bound_graphics);
            if (pipe_it == state.graphics_pipelines.end()) {
                return;
            }
            pipe_ptr = &pipe_it->second;
        }
        const GraphicsPipelineRecord& pipe = *pipe_ptr;
        want_jitter = in_drs && is_3d_scene && !jitter_suppressed && !pipe.depth_test_off &&
                      FramePipeline::Synthesized::ViewportJitterInjection() &&
                      render_w != 0 && display_w != 0;
        cs->viewport_jitter_applied = want_jitter;
        RecomputeDrawFastState(*cs);
        const bool using_drs_clone =
            cs->active_hw_graphics != VK_NULL_HANDLE && cs->active_hw_graphics != pipe.original;

        auto alloc_vp_span = [&]() -> ViewportSpan& {
            if (vp_span_count < 4) {
                ViewportSpan& s = vp_spans_stack[vp_span_count++];
                s.first = 0;
                s.count = 0;
                return s;
            }
            vp_spans_extra.emplace_back();
            ++vp_span_count;
            return vp_spans_extra.back();
        };
        auto alloc_sc_span = [&]() -> ScissorSpan& {
            if (sc_span_count < 4) {
                ScissorSpan& s = sc_spans_stack[sc_span_count++];
                s.first = 0;
                s.count = 0;
                return s;
            }
            sc_spans_extra.emplace_back();
            ++sc_span_count;
            return sc_spans_extra.back();
        };
        auto note_active_vp0_sign = [&](bool neg_h) {
            cs->app_viewport_neg_height = neg_h;
            if (in_temporal && is_3d_scene) {
                if (!cs->viewport_y_known || cs->viewport_y_flipped != neg_h) {
                    y_flipped_changed = true;
                }
                cs->viewport_y_known = true;
                cs->viewport_y_flipped = neg_h;
                new_y_flipped_val = neg_h;
                RecomputeDrawFastState(*cs);
            }
        };
        auto push_vp_item = [&](ViewportSpan& span, const VkViewport& item) {
            if (span.overflow.empty() && span.count < 16) {
                span.items[span.count++] = item;
            } else {
                if (span.overflow.empty()) {
                    span.overflow.assign(span.items, span.items + span.count);
                }
                span.overflow.push_back(item);
                span.count = static_cast<uint32_t>(span.overflow.size());
            }
        };
        auto push_sc_item = [&](ScissorSpan& span, const VkRect2D& item) {
            if (span.overflow.empty() && span.count < 16) {
                span.items[span.count++] = item;
            } else {
                if (span.overflow.empty()) {
                    span.overflow.assign(span.items, span.items + span.count);
                }
                span.overflow.push_back(item);
                span.count = static_cast<uint32_t>(span.overflow.size());
            }
        };

        if (pipe.has_dynamic_viewport_with_count) {
            if (!cs->app_viewports_with_count.empty()) {
                use_vp_count = true;
                use_vp_count_ext = cs->viewport_with_count_ext;
                vp_with_count_n = static_cast<uint32_t>(cs->app_viewports_with_count.size());
                note_active_vp0_sign(cs->app_viewports_with_count[0].height < 0.0f);
                if (vp_with_count_n <= 16) {
                    std::memcpy(vp_with_count_stack, cs->app_viewports_with_count.data(),
                                vp_with_count_n * sizeof(VkViewport));
                } else {
                    vp_with_count_extra = cs->app_viewports_with_count;
                }
            }
        } else if (pipe.has_dynamic_viewport) {
            if (!cs->app_viewports.empty() && !cs->app_viewport_set.empty() &&
                cs->app_viewport_set[0]) {
                note_active_vp0_sign(cs->app_viewports[0].height < 0.0f);
            }
            size_t idx = 0;
            while (idx < cs->app_viewports.size() && idx < cs->app_viewport_set.size()) {
                if (!cs->app_viewport_set[idx]) {
                    ++idx;
                    continue;
                }
                ViewportSpan& span = alloc_vp_span();
                span.first = static_cast<uint32_t>(idx);
                while (idx < cs->app_viewports.size() && idx < cs->app_viewport_set.size() &&
                       cs->app_viewport_set[idx]) {
                    push_vp_item(span, cs->app_viewports[idx]);
                    ++idx;
                }
            }
        } else if (!pipe.static_viewports.empty()) {
            note_active_vp0_sign(pipe.static_viewports[0].height < 0.0f);
            if (in_drs && using_drs_clone) {
                ViewportSpan& span = alloc_vp_span();
                span.first = 0;
                for (const VkViewport& vp : pipe.static_viewports) {
                    push_vp_item(span, vp);
                }
            }
        }

        if (pipe.has_dynamic_scissor_with_count) {
            if (!cs->app_scissors_with_count.empty()) {
                use_sc_count = true;
                use_sc_count_ext = cs->scissor_with_count_ext;
                sc_with_count_n = static_cast<uint32_t>(cs->app_scissors_with_count.size());
                if (sc_with_count_n <= 16) {
                    std::memcpy(sc_with_count_stack, cs->app_scissors_with_count.data(),
                                sc_with_count_n * sizeof(VkRect2D));
                } else {
                    sc_with_count_extra = cs->app_scissors_with_count;
                }
            }
        } else if (pipe.has_dynamic_scissor) {
            size_t idx = 0;
            while (idx < cs->app_scissors.size() && idx < cs->app_scissor_set.size()) {
                if (!cs->app_scissor_set[idx]) {
                    ++idx;
                    continue;
                }
                ScissorSpan& span = alloc_sc_span();
                span.first = static_cast<uint32_t>(idx);
                while (idx < cs->app_scissors.size() && idx < cs->app_scissor_set.size() &&
                       cs->app_scissor_set[idx]) {
                    push_sc_item(span, cs->app_scissors[idx]);
                    ++idx;
                }
            }
        } else if (in_drs && using_drs_clone && !pipe.static_scissors.empty()) {
            ScissorSpan& span = alloc_sc_span();
            span.first = 0;
            for (const VkRect2D& sc : pipe.static_scissors) {
                push_sc_item(span, sc);
            }
        }
    }

    const DeviceData& d = Device(cmd);
    VkViewport* vp_wc_ptr = vp_with_count_n <= 16 ? vp_with_count_stack : vp_with_count_extra.data();
    VkRect2D* sc_wc_ptr = sc_with_count_n <= 16 ? sc_with_count_stack : sc_with_count_extra.data();
    auto span_vp_ptr = [](ViewportSpan& s) {
        return s.overflow.empty() ? s.items : s.overflow.data();
    };
    auto span_sc_ptr = [](ScissorSpan& s) {
        return s.overflow.empty() ? s.items : s.overflow.data();
    };

    if (in_drs) {
        float jitter[2] = {0.0f, 0.0f};
        float prev_jitter[2] = {0.0f, 0.0f};
        if (want_jitter) {
            if (has_snap_jitter) {
                jitter[0] = snap_jitter[0];
                jitter[1] = snap_jitter[1];
            } else {
                const uint32_t phases =
                    FramePipeline::Synthesized::JitterPhases(render_w, display_w);
                FramePipeline::Synthesized::JitterPixels(
                    eff_frame != 0 ? eff_frame : Frames::CurrentFrame(), phases, jitter,
                    prev_jitter);
            }
        }
        for (uint32_t i = 0; i < vp_with_count_n; ++i) {
            vp_wc_ptr[i] = ScaleViewport(vp_wc_ptr[i], scale_x, scale_y, jitter[0], jitter[1]);
        }
        for (uint32_t si = 0; si < vp_span_count; ++si) {
            ViewportSpan& span = si < 4 ? vp_spans_stack[si] : vp_spans_extra[si - 4];
            VkViewport* p = span_vp_ptr(span);
            for (uint32_t j = 0; j < span.count; ++j) {
                p[j] = ScaleViewport(p[j], scale_x, scale_y, jitter[0], jitter[1]);
            }
        }
        for (uint32_t i = 0; i < sc_with_count_n; ++i) {
            sc_wc_ptr[i] =
                ScaleRect(sc_wc_ptr[i], scale_x, scale_y, render_w, render_h, display_w, display_h);
        }
        for (uint32_t si = 0; si < sc_span_count; ++si) {
            ScissorSpan& span = si < 4 ? sc_spans_stack[si] : sc_spans_extra[si - 4];
            VkRect2D* p = span_sc_ptr(span);
            for (uint32_t j = 0; j < span.count; ++j) {
                p[j] = ScaleRect(p[j], scale_x, scale_y, render_w, render_h, display_w, display_h);
            }
        }
    }
    if (use_vp_count && vp_with_count_n > 0) {
        const auto fn = use_vp_count_ext ? d.cmd_set_viewport_with_count_ext
                                         : d.cmd_set_viewport_with_count;
        if (fn != nullptr) {
            fn(cmd, vp_with_count_n, vp_wc_ptr);
        }
    } else if (d.cmd_set_viewport != nullptr) {
        for (uint32_t si = 0; si < vp_span_count; ++si) {
            ViewportSpan& span = si < 4 ? vp_spans_stack[si] : vp_spans_extra[si - 4];
            if (span.count > 0) {
                d.cmd_set_viewport(cmd, span.first, span.count, span_vp_ptr(span));
            }
        }
    }
    if (use_sc_count && sc_with_count_n > 0) {
        const auto fn = use_sc_count_ext ? d.cmd_set_scissor_with_count_ext
                                         : d.cmd_set_scissor_with_count;
        if (fn != nullptr) {
            fn(cmd, sc_with_count_n, sc_wc_ptr);
        }
    } else if (d.cmd_set_scissor != nullptr) {
        for (uint32_t si = 0; si < sc_span_count; ++si) {
            ScissorSpan& span = si < 4 ? sc_spans_stack[si] : sc_spans_extra[si - 4];
            if (span.count > 0) {
                d.cmd_set_scissor(cmd, span.first, span.count, span_sc_ptr(span));
            }
        }
    }
    if (y_flipped_changed) {
        if (vp_dev != VK_NULL_HANDLE && snap_scene_id != 0 && render_w != 0 && render_h != 0) {
            DrsHeap::WriteSceneObjectMvInfo(vp_dev, snap_scene_id, render_w, render_h,
                                            new_y_flipped_val);
        }
        SyncLayerJitterPush(cmd);
    }
}

void ResetDeviceFrameStateLocked(DeviceFrameState& ds, VkDevice device, bool preserve_early_queue) {
    State().frame_state_epoch.fetch_add(1, std::memory_order_acq_rel);
    ds.upscaled_in_current_frame = false;
    ds.upscaled_submitted_in_frame = false;
    ds.had_pass_or_dispatch_in_frame = false;
    if (!preserve_early_queue) {
        ds.early_next_frame_active = false;
        ds.early_prev_queue.clear();
    }
    ds.saw_swapchain_pass_in_frame = false;
    ds.swapchain_submitted_in_frame = false;
    ds.last_scene_pass_mrt_in_frame = false;
    ds.passive_saw_single_hdr_in_frame = false;
    ds.passive_saw_3d_scene_in_frame = false;
    ds.diag_pass_count = 0;
    ds.diag_pass_total = 0;
    ds.diag_unresolved_logged_frame = UINT64_MAX;
    ds.diag_gate_reason = "none";
    ds.upscaled_frame = UINT64_MAX;
    ds.had_drs_scene_in_frame = false;
    ds.had_temporal_scene_in_frame = false;
    ds.native_aa_heap_cleared_in_frame = false;
    ds.had_hdr_in_frame = false;
    ds.drs_passes_in_frame = 0;
    ds.scene_display_w_in_frame = 0;
    ds.scene_display_h_in_frame = 0;
    ds.drs_scaled_images.clear();
    ds.synced_heap_table_img_count = 0;
    ds.synced_heap_table_rw = 0;
    ds.synced_heap_table_rh = 0;
    ds.motion_candidates.clear();
    ds.saw_transparent_drs_draws = false;
    ds.obj_mv_cleared_in_frame = false;
    ds.obj_mv_wrote_in_frame = false;
    ds.reactive_cleared_in_frame = false;
    ds.reactive_wrote_in_frame = false;
    DrsHeap::AdvanceTableRingSlot(device);
    ds.fullres_images.clear();
    ds.mixed_in_frame = false;
    ds.mixed_kind = kMixedNone;
    ds.last_drs_color = Frames::FrameImage{};
    ds.last_drs_any_color = Frames::FrameImage{};
    ds.last_drs_depth = Frames::FrameImage{};
    ds.last_drs_normals = Frames::FrameImage{};
    ds.has_translator_camera = false;
    ds.drs_depth_candidates.clear();
    ds.recorded_drs_depth_candidates.clear();
    ds.recorded_scene_color_writes = 0;
    ds.submitted_scene_color_writes = 0;
    ds.jitter_advanced_in_frame = false;
    ds.last_scene_uniforms.clear();
    ds.best_scene_uniforms_draws = 0;
    ds.best_scene_uniforms_mrt = false;
    ds.best_heap_scene_uniforms_draws = 0;
    ds.best_heap_scene_uniforms_mrt = false;
    ds.viewport_y_flipped_in_frame = false;
    ds.viewport_y_known_in_frame = false;
    ds.active_scene_snapshot = SceneSnapshot{};
    ds.scene_jitter = SceneJitterTelemetry{};
    ds.cleared_no_draw_images.clear();
    ds.saved_scene_depth_img = Frames::FrameImage{};
    ds.saved_scene_depth_source = VK_NULL_HANDLE;
    ds.saved_scene_depth_writes = 0;
    ds.depth_clear_stats.clear();
    ds.recorded_proj_jitter_refs.clear();
    ds.post_diag_pending_sample = false;
    ds.post_diag_color_src = Frames::FrameImage{};
    if (DeviceFrameState::post_diag_any_pending.exchange(false, std::memory_order_acq_rel)) {
        DrsPerf::InvalidateInlineFastGuard();
    }
    FramePipeline::Synthesized::SetDrsUpscaledInFrame(false, UINT64_MAX, device);
    FramePipeline::Synthesized::SetDrsPassesInFrame(0, device);
}

void ResetAllFrameStatesLocked(GlobalState& state) {
    for (auto& [dev, ds] : state.device_frames) {
        ++ds.presented_frames;
        ResetDeviceFrameStateLocked(ds, dev);
        ds.current_frame = ds.presented_frames + 1;
    }
    state.present_epoch.fetch_add(1, std::memory_order_acq_rel);
    FramePipeline::Synthesized::SetDrsUpscaledInFrame(false, UINT64_MAX, VK_NULL_HANDLE);
    FramePipeline::Synthesized::SetDrsPassesInFrame(0, VK_NULL_HANDLE);
}

void SyncFrameNumberLocked(DeviceFrameState& ds, VkDevice device) {
    const uint64_t expected_frame = ds.presented_frames + 1 + ds.early_prev_queue.size();
    if (ds.current_frame != expected_frame) {
        ResetDeviceFrameStateLocked(ds, device, !ds.early_prev_queue.empty());
        ds.current_frame = expected_frame;
        State().present_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
}

namespace detail {
std::atomic<int32_t> g_diagnostics_interval{-1};
uint32_t DiagnosticsIntervalSlow() {
    const int32_t cur = g_diagnostics_interval.load(std::memory_order_acquire);
    if (cur >= 0) {
        return static_cast<uint32_t>(cur);
    }
    const char* value = ImplicitProfile::Lookup("BINE_UPSCALER_DIAGNOSTICS", "diagnostics");
    const uint32_t interval =
        (value == nullptr || value[0] == '\0')
            ? 0u
            : static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
    g_diagnostics_interval.store(static_cast<int32_t>(interval), std::memory_order_release);
    return interval;
}
} // namespace detail

void LogDiagUnresolvedLocked(DeviceFrameState& ds, const char* reason, uint64_t frame) {
    if (DiagnosticsInterval() == 0 || ds.diag_unresolved_logged_frame == frame) {
        return;
    }
    static uint64_t logged_count = 0;
    static uint64_t last_logged_frame = 0;
    if (logged_count >= 5 && frame < last_logged_frame + 300) {
        return;
    }
    ++logged_count;
    last_logged_frame = frame;
    ds.diag_unresolved_logged_frame = frame;

    char buf[2048];
    int pos = std::snprintf(
        buf, sizeof(buf),
        "bine-shader-mods: drs_viewport: diag unresolved reason=%s frame=%llu passes=%u/%u:",
        reason != nullptr ? reason : "unknown", static_cast<unsigned long long>(frame),
        ds.diag_pass_count, ds.diag_pass_total);
    if (pos < 0) {
        return;
    }
    size_t offset = static_cast<size_t>(pos);
    for (uint32_t i = 0; i < ds.diag_pass_count && offset + 1 < sizeof(buf); ++i) {
        const DiagPassEntry& p = ds.diag_passes[i];
        const int n = std::snprintf(
            buf + offset, sizeof(buf) - offset,
            " [%u]%ux%u(c=%u,fmt=%d,d=%d,sw=%d,hdr=%d,drs=%d,ui=%d,mrt=%d)", i, p.w, p.h,
            p.n_col, static_cast<int>(p.fmt), p.depth ? 1 : 0, p.swap ? 1 : 0, p.hdr ? 1 : 0,
            p.drs ? 1 : 0, p.ui_bnd ? 1 : 0, p.mrt ? 1 : 0);
        if (n <= 0) {
            break;
        }
        offset = std::min(offset + static_cast<size_t>(n), sizeof(buf) - 1);
    }
    Log("%s\n", buf);
}

void MaybeLogDiagStatus(uint64_t frame, uint32_t drs_passes, bool upscaled, uint32_t cam_quality,
                        bool spatial_only, bool vetoed, const char* veto_reason,
                        uint32_t display_w, uint32_t display_h, uint32_t scene_w,
                        uint32_t scene_h, VkImage depth_src_image, uint32_t depth_src_writes,
                        uint64_t dup_frames, const char* gate_reason) {
    const uint32_t raw_interval = DiagnosticsInterval();
    if (raw_interval == 0 && !DrsProfile::Enabled()) {
        return;
    }
    const uint32_t interval = std::max<uint32_t>(raw_interval, 120u);
    static std::atomic<uint64_t> presented_count{0};
    static std::atomic<bool> logged_cam_found{false};
    const uint64_t n = presented_count.fetch_add(1, std::memory_order_relaxed);
    const bool cam_found_first =
        cam_quality != BINE_CHANNEL_MISSING &&
        !logged_cam_found.exchange(true, std::memory_order_relaxed);
    if (n % interval != 0 && !cam_found_first) {
        return;
    }
    const char* cam_str = "missing";
    if (cam_quality == BINE_CHANNEL_EXACT) {
        cam_str = "exact";
    } else if (cam_quality == BINE_CHANNEL_ESTIMATED) {
        cam_str = "estimated";
    }
    uint32_t mixed_frames = 0;
    uint32_t rollovers = 0;
    double seconds = 0.0;
    TakeFrameDiagCounters(&mixed_frames, &rollovers, &seconds);
    const std::string prof = DrsProfile::TakeSummary();
    char cam_buf[256] = "";
    if (cam_quality != BINE_CHANNEL_MISSING) {
        const FramePipeline::Synthesized::CameraSanity s =
            FramePipeline::Synthesized::LastCameraSanity();
        if (s.valid) {
            std::snprintf(cam_buf, sizeof(cam_buf),
                          " cam_ubo=s%u:b%u:+0x%llx@0x%llx cam_src=%s vp_d=%.4g stuck=%d pos_d=%.4g",
                          s.set, s.binding, static_cast<unsigned long long>(s.offset),
                          static_cast<unsigned long long>(s.buffer),
                          s.from_shared ? "shared" : "first_draw",
                          static_cast<double>(s.vp_max_delta), s.vp_stuck ? 1 : 0,
                          static_cast<double>(s.pos_delta));
        }
    }
    const unsigned long long depth_img_id =
        depth_src_image != VK_NULL_HANDLE
            ? static_cast<unsigned long long>((reinterpret_cast<uint64_t>(depth_src_image) >> 4) &
                                              0xfffffu)
            : 0ull;
    Log("bine-shader-mods: drs_viewport: diag frame=%llu drs_passes=%u upscaled=%d cam=%s "
        "spatial=%d veto=%d(%s) drs_gate=%s display=%ux%u scene=%ux%u depth_src=%05llx(w=%u) dup=%llu "
        "patched=%u mixed=%u/%u rollovers=%u t=%.3f%s%s%s\n",
        static_cast<unsigned long long>(frame), drs_passes, upscaled ? 1 : 0, cam_str,
        spatial_only ? 1 : 0, vetoed ? 1 : 0, veto_reason != nullptr ? veto_reason : "none",
        gate_reason != nullptr ? gate_reason : "none",
        display_w, display_h, scene_w, scene_h, depth_img_id, depth_src_writes,
        static_cast<unsigned long long>(dup_frames),
        patched_shaders.load(std::memory_order_relaxed), mixed_frames, interval, rollovers,
        seconds, cam_buf, prof.empty() ? "" : " ", prof.c_str());
}

void LogPreUiMrtSkipOnce() {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        Log("bine-shader-mods: drs_viewport: pre-UI upscale skipped at an MRT boundary: the "
            "last scene target is a multi-attachment G-buffer, and upscaling attachment 0 in "
            "place would leave the other attachments and the depth at render size\n");
    }
}

namespace {

enum class FsrMotionMode {
    kAuto = 0,
    kOff = 1,
    kForced = 2,
};

struct FsrMotionConfig {
    FsrMotionMode mode = FsrMotionMode::kAuto;
    VkFormat forced_format = VK_FORMAT_UNDEFINED;
    uint32_t forced_attachment = UINT32_MAX;
    std::string raw;
};

VkFormat ParseVelocityFormatName(const std::string& raw) {
    std::string s;
    s.reserve(raw.size());
    for (unsigned char c : raw) {
        if (c != ' ' && c != '\t') {
            s.push_back(static_cast<char>(std::tolower(c)));
        }
    }
    if (s == "rg16f" || s == "r16g16_sfloat" || s == "vk_format_r16g16_sfloat") {
        return VK_FORMAT_R16G16_SFLOAT;
    }
    if (s == "rg32f" || s == "r32g32_sfloat" || s == "vk_format_r32g32_sfloat") {
        return VK_FORMAT_R32G32_SFLOAT;
    }
    if (s == "rg16_snorm" || s == "rg16snorm" || s == "r16g16_snorm" ||
        s == "vk_format_r16g16_snorm") {
        return VK_FORMAT_R16G16_SNORM;
    }
    return VK_FORMAT_UNDEFINED;
}

const char* VelocityFormatName(VkFormat fmt) {
    switch (fmt) {
    case VK_FORMAT_R16G16_SFLOAT:
        return "R16G16_SFLOAT";
    case VK_FORMAT_R32G32_SFLOAT:
        return "R32G32_SFLOAT";
    case VK_FORMAT_R16G16_SNORM:
        return "R16G16_SNORM";
    default:
        return "UNKNOWN";
    }
}

const FsrMotionConfig& GetFsrMotionConfig() {
    static const FsrMotionConfig cfg = [] {
        FsrMotionConfig out;
        const char* val = ImplicitProfile::Lookup("BINE_FSR_MOTION_TARGET", "fsr_motion_target");
        if (val == nullptr || val[0] == '\0') {
            out.raw = "auto";
            return out;
        }
        out.raw = val;
        std::string lower;
        for (unsigned char c : out.raw) {
            if (c != ' ' && c != '\t') {
                lower.push_back(static_cast<char>(std::tolower(c)));
            }
        }
        if (lower == "auto") {
            out.mode = FsrMotionMode::kAuto;
        } else if (lower == "off" || lower == "none" || lower == "0") {
            out.mode = FsrMotionMode::kOff;
        } else {
            const size_t at = lower.find('@');
            if (at != std::string::npos) {
                out.mode = FsrMotionMode::kForced;
                out.forced_format = ParseVelocityFormatName(lower.substr(0, at));
                const std::string idx_str = lower.substr(at + 1);
                if (!idx_str.empty()) {
                    char* end = nullptr;
                    const unsigned long idx = std::strtoul(idx_str.c_str(), &end, 10);
                    if (end != idx_str.c_str() && *end == '\0') {
                        out.forced_attachment = static_cast<uint32_t>(idx);
                    }
                }
            }
        }
        return out;
    }();
    return cfg;
}

Frames::FrameImage SelectMotionTarget(const std::vector<MotionCandidate>& candidates,
                                      uint32_t display_w, uint32_t display_h,
                                      DeviceFrameState& ds, uint64_t frame) {
    const FsrMotionConfig& cfg = GetFsrMotionConfig();
    Frames::FrameImage chosen;
    const char* selected_desc = "none";
    const char* reason = "no_candidates";
    if (cfg.mode == FsrMotionMode::kOff) {
        reason = "disabled";
    } else if (cfg.mode == FsrMotionMode::kForced) {
        if (cfg.forced_format == VK_FORMAT_UNDEFINED || cfg.forced_attachment == UINT32_MAX) {
            reason = "invalid_spec";
        } else {
            for (const MotionCandidate& mc : candidates) {
                if (mc.attachment_index == cfg.forced_attachment &&
                    mc.image.format == cfg.forced_format && mc.draws > 0 &&
                    mc.image.width == display_w && mc.image.height == display_h) {
                    chosen = mc.image;
                    selected_desc = VelocityFormatName(mc.image.format);
                    reason = "forced";
                    break;
                }
            }
            if (chosen.image == VK_NULL_HANDLE) {
                reason = "forced_not_found";
            }
        }
    } else {
        std::vector<const MotionCandidate*> valid;
        for (const MotionCandidate& mc : candidates) {
            if (mc.has_depth && mc.is_mrt && mc.draws > 0 && mc.image.width == display_w &&
                mc.image.height == display_h) {
                bool dup = false;
                for (const MotionCandidate* v : valid) {
                    if (v->image.image == mc.image.image &&
                        v->attachment_index == mc.attachment_index) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    valid.push_back(&mc);
                }
            }
        }
        if (valid.size() == 1) {
            chosen = valid[0]->image;
            selected_desc = VelocityFormatName(chosen.format);
            reason = "auto_mrt";
        } else if (valid.size() > 1) {
            std::vector<const MotionCandidate*> sem_vel;
            std::vector<const MotionCandidate*> non_norm_col;
            for (const MotionCandidate* v : valid) {
                if (v->mrt_is_velocity) {
                    sem_vel.push_back(v);
                }
                if (!v->mrt_is_normal && !v->mrt_is_color) {
                    non_norm_col.push_back(v);
                }
            }
            if (sem_vel.size() == 1) {
                chosen = sem_vel[0]->image;
                selected_desc = VelocityFormatName(chosen.format);
                reason = "auto_mrt_semantic_vel";
            } else if (!sem_vel.empty()) {
                const MotionCandidate* best = sem_vel[0];
                for (const MotionCandidate* v : sem_vel) {
                    if (v->draws > best->draws) {
                        best = v;
                    }
                }
                chosen = best->image;
                selected_desc = VelocityFormatName(chosen.format);
                reason = "auto_mrt_semantic_vel";
            } else if (non_norm_col.size() == 1) {
                chosen = non_norm_col[0]->image;
                selected_desc = VelocityFormatName(chosen.format);
                reason = "auto_mrt_filtered";
            } else {
                reason = "ambiguous";
            }
        } else if (!candidates.empty()) {
            for (const MotionCandidate& mc : candidates) {
                if (mc.mrt_is_velocity && mc.draws > 0 && mc.image.width == display_w &&
                    mc.image.height == display_h) {
                    chosen = mc.image;
                    selected_desc = VelocityFormatName(chosen.format);
                    reason = "semantic_non_mrt_vel";
                    break;
                }
            }
            if (chosen.image == VK_NULL_HANDLE) {
                reason = "unvalidated_non_mrt";
            }
        }
    }

    const uint32_t motion_diag_iv = DiagnosticsInterval();
    const bool motion_periodic_due =
        (motion_diag_iv > 0 || DrsProfile::Enabled()) && ds.motion_census_has_logged &&
        frame >= ds.motion_census_last_frame + 600ull;
    const bool motion_fast_unchanged =
        motion_diag_iv == 0 && ds.motion_census_has_logged && !motion_periodic_due &&
        ds.motion_census_fast_selected == chosen.image &&
        ds.motion_census_fast_reason == reason;
    ds.motion_census_fast_selected = chosen.image;
    ds.motion_census_fast_count = candidates.size();
    ds.motion_census_fast_reason = reason;
    if (!motion_fast_unchanged &&
        (motion_diag_iv > 0 || !candidates.empty() || cfg.mode == FsrMotionMode::kForced)) {
        std::vector<std::string> candidate_keys;
        candidate_keys.reserve(candidates.size());
        for (const MotionCandidate& mc : candidates) {
            char kbuf[64];
            std::snprintf(kbuf, sizeof(kbuf), "%s@%u(z=%d,mrt=%d)",
                          VelocityFormatName(mc.image.format), mc.attachment_index,
                          mc.has_depth ? 1 : 0, mc.is_mrt ? 1 : 0);
            candidate_keys.emplace_back(kbuf);
        }
        std::sort(candidate_keys.begin(), candidate_keys.end());
        candidate_keys.erase(std::unique(candidate_keys.begin(), candidate_keys.end()),
                             candidate_keys.end());
        std::string dedup_key = "mode=" + cfg.raw + " selected=" + selected_desc +
                                " reason=" + reason + " set=[";
        for (size_t i = 0; i < candidate_keys.size(); ++i) {
            if (i > 0) {
                dedup_key += ",";
            }
            dedup_key += candidate_keys[i];
        }
        dedup_key += "]";

        const bool changed = !ds.motion_census_has_logged || ds.motion_census_logged != dedup_key;
        const bool periodic = motion_periodic_due;
        if (changed || periodic) {
            std::string summary = "mode=" + cfg.raw + " selected=" + selected_desc +
                                  " reason=" + reason + " candidates=[";
            for (size_t i = 0; i < candidates.size(); ++i) {
                const MotionCandidate& mc = candidates[i];
                if (i > 0) {
                    summary += ",";
                }
                char buf[96];
                std::snprintf(buf, sizeof(buf), "%s@%u(p=%u,d=%u,z=%d,mrt=%d)",
                              VelocityFormatName(mc.image.format), mc.attachment_index,
                              mc.pass_index, mc.draws, mc.has_depth ? 1 : 0, mc.is_mrt ? 1 : 0);
                summary += buf;
            }
            summary += "]";
            ds.motion_census_logged = std::move(dedup_key);
            ds.motion_census_last_frame = frame;
            ds.motion_census_has_logged = true;
            Log("bine-shader-mods: drs_viewport: fsr_motion_census frame=%llu %s\n",
                static_cast<unsigned long long>(frame), summary.c_str());
        }
    }
    return chosen;
}

Frames::FrameImage SelectSceneDepthLocked(DeviceFrameState& ds, const CommandState& cs,
                                          uint64_t frame, uint32_t* out_writes) {
    std::vector<DepthCandidate> combined;
    combined.reserve(ds.drs_depth_candidates.size() + ds.recorded_drs_depth_candidates.size() +
                     cs.drs_depth_candidates.size() + 1);
    auto add_cand = [&](const Frames::FrameImage& img, uint32_t writes, uint32_t pass_idx) {
        if (img.image == VK_NULL_HANDLE) {
            return;
        }
        for (DepthCandidate& c : combined) {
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
        combined.push_back(c);
    };
    auto max_cand = [&](const Frames::FrameImage& img, uint32_t writes, uint32_t pass_idx) {
        if (img.image == VK_NULL_HANDLE) {
            return;
        }
        for (DepthCandidate& c : combined) {
            if (c.image.image == img.image) {
                c.depth_writes = std::max(c.depth_writes, writes);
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
        combined.push_back(c);
    };
    for (const DepthCandidate& c : ds.drs_depth_candidates) {
        add_cand(c.image, c.depth_writes, c.pass_index);
    }
    for (const DepthCandidate& c : ds.recorded_drs_depth_candidates) {
        max_cand(c.image, c.depth_writes, c.pass_index);
    }
    for (const DepthCandidate& c : cs.drs_depth_candidates) {
        max_cand(c.image, c.depth_writes, c.pass_index);
    }
    if (cs.in_temporal_pass && cs.current_pass_depth.image != VK_NULL_HANDLE) {
        add_cand(cs.current_pass_depth, cs.current_pass_depth_writes, ds.diag_pass_total);
    }

    Frames::FrameImage chosen;
    uint32_t best_writes = 0;
    const char* reason = "fallback_last_depth";
    for (const DepthCandidate& c : combined) {
        if (c.image.view == VK_NULL_HANDLE || c.depth_writes == 0) {
            continue;
        }
        if (c.depth_writes >= best_writes) {
            best_writes = c.depth_writes;
            chosen = c.image;
        }
    }
    if (best_writes > 0) {
        reason = "most_depth_writes";
    } else {
        chosen = cs.last_drs_depth.image != VK_NULL_HANDLE ? cs.last_drs_depth : ds.last_drs_depth;
        if (ds.ever_saw_depth_writes) {
            reason = "duplicate_no_depth_writes";
        }
    }
    if (out_writes != nullptr) {
        *out_writes = best_writes;
    }

    const uint32_t depth_diag_iv = DiagnosticsInterval();
    const bool depth_periodic_due =
        (depth_diag_iv > 0 || DrsProfile::Enabled()) && ds.depth_census_has_logged &&
        frame >= ds.depth_census_last_frame + 600ull;
    const bool depth_fast_unchanged =
        depth_diag_iv == 0 && ds.depth_census_has_logged && !depth_periodic_due &&
        ds.depth_census_fast_selected == chosen.image &&
        ds.depth_census_fast_reason == reason;
    ds.depth_census_fast_selected = chosen.image;
    ds.depth_census_fast_writes = best_writes;
    ds.depth_census_fast_count = combined.size();
    ds.depth_census_fast_reason = reason;
    if (!depth_fast_unchanged && (depth_diag_iv > 0 || !combined.empty())) {
        auto img_id = [](VkImage img) -> unsigned long long {
            return img != VK_NULL_HANDLE
                       ? static_cast<unsigned long long>((reinterpret_cast<uint64_t>(img) >> 4) &
                                                         0xfffffu)
                       : 0ull;
        };
        char sel_buf[64];
        std::snprintf(sel_buf, sizeof(sel_buf), "%05llx(w=%u)", img_id(chosen.image), best_writes);
        char dedup_buf[96];
        std::snprintf(dedup_buf, sizeof(dedup_buf), "selected=%05llx reason=%s",
                      img_id(chosen.image), reason);
        std::string dedup_key{dedup_buf};
        const bool changed = !ds.depth_census_has_logged || ds.depth_census_logged != dedup_key;
        const bool periodic = depth_periodic_due;
        if (changed || periodic) {
            std::string summary = std::string("selected=") + sel_buf + " reason=" + reason +
                                  " candidates=[";
            for (size_t i = 0; i < combined.size(); ++i) {
                const DepthCandidate& c = combined[i];
                if (i > 0) {
                    summary += ",";
                }
                char cbuf[96];
                std::snprintf(cbuf, sizeof(cbuf), "%05llx(w=%u,p=%u,%ux%u,fmt=%d)",
                              img_id(c.image.image), c.depth_writes, c.pass_index,
                              c.image.width, c.image.height, static_cast<int>(c.image.format));
                summary += cbuf;
            }
            summary += "]";
            ds.depth_census_logged = std::move(dedup_key);
            ds.depth_census_last_frame = frame;
            ds.depth_census_has_logged = true;
            Log("bine-shader-mods: drs_viewport: fsr_depth_census frame=%llu %s\n",
                static_cast<unsigned long long>(frame), summary.c_str());
        }
    }
    return chosen;
}

/// Clears a per-frame DRS mask buffer and publishes the write to fragment shaders. The object-MV
/// buffer uses `0xFFFFFFFF` as its "not written" sentinel; the reactive buffer is a byte value.
bool ClearDrsMaskBuffer(VkCommandBuffer cmd, const DeviceData& d, VkBuffer buffer,
                        VkDeviceSize clear_bytes, uint32_t fill_value) {
    if (buffer == VK_NULL_HANDLE || clear_bytes == 0 || d.cmd_fill_buffer == nullptr ||
        d.cmd_pipeline_barrier == nullptr) {
        return false;
    }
    d.cmd_fill_buffer(cmd, buffer, 0, clear_bytes, fill_value);
    VkBufferMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.buffer = buffer;
    b.offset = 0;
    b.size = clear_bytes;
    d.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 1, &b, 0,
                           nullptr);
    return true;
}

} // namespace

/// One-time diagnostic for an untracked sampling pass (see BeforeDraw/BeforeDispatch).
/// Leaving 2D samples unscaled avoids corrupting LUTs, color ramps, and material textures.
void LogAllBindingsFallbackOnce(VkCommandBuffer cmd, size_t sampled_count, size_t drs_images_count,
                                size_t mask_count, uint32_t stage_count, size_t lib_count,
                                bool has_frag_stage, bool is_dispatch) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        Frames::DescriptorDiagnostics diag{};
        Frames::GetDescriptorDiagnostics(cmd, is_dispatch, &diag);
        Log("bine-shader-mods: drs_viewport: no tracked image descriptors for a sampling pass; "
            "leaving 2D samples unscaled to avoid corrupting LUTs/assets "
            "(sampled=%zu drs_imgs=%zu mask=%zu stages=%u libs=%zu frag=%d cmd_found=%d "
            "cmd_sets=%u cmd_pushed=%u writes=%llu img_writes=%llu tmpl_upd=%llu binds=%llu "
            "pushes=%llu push_tmpl=%llu push_tmpl_miss=%llu cmd_miss=%llu views_miss=%llu "
            "get_desc=%llu set_buf_off=%llu db_imgs=%llu)\n",
            sampled_count, drs_images_count, mask_count, stage_count, lib_count,
            has_frag_stage ? 1 : 0, diag.cmd_found ? 1 : 0, diag.cmd_sets, diag.cmd_pushed_sets,
            static_cast<unsigned long long>(diag.writes),
            static_cast<unsigned long long>(diag.image_writes),
            static_cast<unsigned long long>(diag.template_updates),
            static_cast<unsigned long long>(diag.binds),
            static_cast<unsigned long long>(diag.pushes),
            static_cast<unsigned long long>(diag.push_templates),
            static_cast<unsigned long long>(diag.push_template_misses),
            static_cast<unsigned long long>(diag.cmd_misses),
            static_cast<unsigned long long>(diag.views_missing),
            static_cast<unsigned long long>(diag.get_descriptor),
            static_cast<unsigned long long>(diag.set_buffer_offsets),
            static_cast<unsigned long long>(diag.db_images_resolved));
    }
}

void FlushUnmergedPassStatsLocked(CommandState& cs, DeviceFrameState& ds) {
    if (!cs.has_unflushed_pass_stats) {
        return;
    }
    cs.has_unflushed_pass_stats = false;
    const bool same_frame = (cs.recorded_frame == 0 || cs.recorded_frame == ds.current_frame);
    if (same_frame) {
        if (cs.unflushed_had_jitter_info && cs.unflushed_pass_jitter.applied_in_scene) {
            ds.scene_jitter.applied_in_scene = true;
            ds.scene_jitter.applied_jitter_px[0] = cs.unflushed_pass_jitter.applied_jitter_px[0];
            ds.scene_jitter.applied_jitter_px[1] = cs.unflushed_pass_jitter.applied_jitter_px[1];
            ds.scene_jitter.applied_ndc[0] = cs.unflushed_pass_jitter.applied_ndc[0];
            ds.scene_jitter.applied_ndc[1] = cs.unflushed_pass_jitter.applied_ndc[1];
            ds.scene_jitter.applied_y_flipped = cs.unflushed_pass_jitter.applied_y_flipped;
        }
        for (uint8_t i = 0; i < cs.unflushed_clear_ops_count; ++i) {
            const auto& op = cs.unflushed_clear_ops[i];
            if (op.image != VK_NULL_HANDLE) {
                if (op.is_clear_no_draw) {
                    ds.cleared_no_draw_images.insert(op.image);
                } else {
                    ds.cleared_no_draw_images.erase(op.image);
                }
            }
        }
        for (const DepthCandidate& dc : cs.unflushed_depth_cands) {
            MergeDepthCandidate(ds.recorded_drs_depth_candidates, dc.image, dc.depth_writes,
                                ds.diag_pass_total);
        }
        if (DrsPerf::StateSyncFixR5() && cs.unflushed_depth_write_color0 != VK_NULL_HANDLE) {
            ds.offscreen_ui_images.erase(cs.unflushed_depth_write_color0);
        }
        ds.recorded_scene_color_writes += cs.unflushed_scene_color_writes;
        if (cs.unflushed_saw_transparent) {
            ds.saw_transparent_drs_draws = true;
        }
        for (size_t ri = cs.synced_proj_jitter_refs; ri < cs.proj_jitter_refs.size(); ++ri) {
            if (ds.recorded_proj_jitter_refs.size() >= 64) {
                break;
            }
            ds.recorded_proj_jitter_refs.push_back(cs.proj_jitter_refs[ri]);
        }
        cs.ds_has_cleared_no_draw_cached = !ds.cleared_no_draw_images.empty();
    }
    cs.synced_proj_jitter_refs = cs.proj_jitter_refs.size();
    cs.unflushed_had_jitter_info = false;
    cs.unflushed_pass_jitter = {};
    cs.unflushed_clear_ops_count = 0;
    cs.unflushed_depth_write_color0 = VK_NULL_HANDLE;
    cs.unflushed_depth_cands.clear();
    cs.unflushed_scene_color_writes = 0;
    cs.unflushed_saw_transparent = false;
}

bool CopySceneDepthSnapshot(VkCommandBuffer cmd, VkDevice device,
                            const Frames::FrameImage& src_depth, VkImageLayout src_old_layout,
                            uint32_t copy_w, uint32_t copy_h, uint32_t writes) {
    if (device == VK_NULL_HANDLE || src_depth.image == VK_NULL_HANDLE || copy_w == 0 ||
        copy_h == 0 || !IsSupportedUpscalerDepthFormat(src_depth.format)) {
        return false;
    }
    const DeviceData& d = Device(cmd);
    if (d.cmd_pipeline_barrier == nullptr || d.cmd_copy_image == nullptr) {
        return false;
    }
    InternalImage saved_img{};
    VkImageLayout saved_old_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto ds_it = state.device_frames.find(device);
        if (ds_it != state.device_frames.end()) {
            const Frames::FrameImage& cur = ds_it->second.saved_scene_depth_img;
            if (cur.image != VK_NULL_HANDLE && cur.width == copy_w && cur.height == copy_h &&
                cur.format == src_depth.format) {
                saved_img.image = cur.image;
                saved_img.view = cur.view;
                saved_img.format = cur.format;
                saved_img.width = cur.width;
                saved_img.height = cur.height;
                saved_old_layout = cur.layout != VK_IMAGE_LAYOUT_UNDEFINED
                                       ? cur.layout
                                       : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
        }
    }
    if (saved_img.image == VK_NULL_HANDLE &&
        !AcquireSavedSceneDepth(device, copy_w, copy_h, src_depth.format, &saved_img)) {
        return false;
    }

    const VkImageAspectFlags aspect = AspectMaskForBarrier(src_depth.format);
    const bool depth_only_layout =
        src_old_layout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL ||
        src_old_layout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
    const VkImageAspectFlags src_aspect = depth_only_layout ? VK_IMAGE_ASPECT_DEPTH_BIT : aspect;
    const bool narrow_r5 = DrsPerf::DepthSnapFastR5();
    constexpr VkPipelineStageFlags kDepthSnapStages =
        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    constexpr VkAccessFlags kDepthSnapAccess =
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    VkImageMemoryBarrier pre_b[2]{};
    for (int i = 0; i < 2; ++i) {
        pre_b[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        pre_b[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_b[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_b[i].subresourceRange = {aspect, 0, 1, 0, 1};
    }
    pre_b[0].subresourceRange.aspectMask = src_aspect;
    pre_b[0].srcAccessMask =
        narrow_r5 ? kDepthSnapAccess : (VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT);
    pre_b[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    pre_b[0].oldLayout = src_old_layout;
    pre_b[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    pre_b[0].image = src_depth.image;
    pre_b[1].srcAccessMask = saved_old_layout == VK_IMAGE_LAYOUT_UNDEFINED
                                 ? 0u
                                 : (VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
    pre_b[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    pre_b[1].oldLayout = saved_old_layout;
    pre_b[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    pre_b[1].image = saved_img.image;
    d.cmd_pipeline_barrier(cmd,
                           narrow_r5 ? kDepthSnapStages : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT),
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre_b);

    VkImageCopy region{};
    region.srcSubresource = {src_aspect, 0, 0, 1};
    region.dstSubresource = {src_aspect, 0, 0, 1};
    region.extent = {copy_w, copy_h, 1};
    d.cmd_copy_image(cmd, src_depth.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, saved_img.image,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    VkImageMemoryBarrier post_b[2]{};
    for (int i = 0; i < 2; ++i) {
        post_b[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        post_b[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post_b[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post_b[i].subresourceRange = {aspect, 0, 1, 0, 1};
    }
    post_b[1].subresourceRange.aspectMask = src_aspect;
    post_b[0].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    post_b[0].dstAccessMask =
        narrow_r5 ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT)
                  : VK_ACCESS_SHADER_READ_BIT;
    post_b[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    post_b[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    post_b[0].image = saved_img.image;
    post_b[1].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    post_b[1].dstAccessMask =
        narrow_r5 ? kDepthSnapAccess : (VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    post_b[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    post_b[1].newLayout = src_old_layout;
    post_b[1].image = src_depth.image;
    d.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           narrow_r5 ? kDepthSnapStages : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT), 0, 0,
                           nullptr, 0, nullptr, 2, post_b);

    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    DeviceFrameState& ds = FrameStateForLocked(state, device);
    ds.saved_scene_depth_img = Frames::FrameImage{
        saved_img.image, saved_img.view, src_depth.format, copy_w, copy_h,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    ds.saved_scene_depth_source = src_depth.image;
    ds.saved_scene_depth_writes = writes;
    return true;
}

void MaybeSnapshotPassDepthEnd(VkCommandBuffer cmd, VkDevice pass_dev, uint64_t pass_rec_frame,
                               const Frames::FrameImage& pass_depth, uint32_t pass_depth_writes) {
    if (pass_dev == VK_NULL_HANDLE || pass_depth.image == VK_NULL_HANDLE ||
        pass_depth_writes < kMinDepthSnapshotDraws ||
        !IsSupportedUpscalerDepthFormat(pass_depth.format) || DrsProfile::DepthSnapOff()) {
        return;
    }
    VkImageLayout old_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    uint32_t snap_w = 0;
    uint32_t snap_h = 0;
    uint32_t this_writes = 0;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        const auto ds_it = state.device_frames.find(pass_dev);
        if (ds_it == state.device_frames.end()) {
            return;
        }
        const DeviceFrameState& ds = ds_it->second;
        if (pass_rec_frame != 0 && pass_rec_frame != ds.current_frame) {
            return;
        }
        uint32_t best_writes = 0;
        if (DrsPerf::DepthSnapFastR5()) {
            if (ds.force_eager_depth_snap_images.count(pass_depth.image) == 0) {
                return;
            }
            std::pair<VkImage, uint32_t> stack_writes[16];
            size_t stack_n = 0;
            auto upsert_add = [&](VkImage img, uint32_t w) {
                if (img == VK_NULL_HANDLE || w == 0) return;
                for (size_t i = 0; i < stack_n; ++i) {
                    if (stack_writes[i].first == img) {
                        stack_writes[i].second += w;
                        return;
                    }
                }
                if (stack_n < 16) {
                    stack_writes[stack_n++] = {img, w};
                }
            };
            auto upsert_max = [&](VkImage img, uint32_t w) {
                if (img == VK_NULL_HANDLE || w == 0) return;
                for (size_t i = 0; i < stack_n; ++i) {
                    if (stack_writes[i].first == img) {
                        stack_writes[i].second = std::max(stack_writes[i].second, w);
                        return;
                    }
                }
                if (stack_n < 16) {
                    stack_writes[stack_n++] = {img, w};
                }
            };
            upsert_max(pass_depth.image, pass_depth_writes);
            for (const DepthCandidate& c : ds.drs_depth_candidates) {
                upsert_add(c.image.image, c.depth_writes);
            }
            for (const DepthCandidate& c : ds.recorded_drs_depth_candidates) {
                upsert_max(c.image.image, c.depth_writes);
            }
            for (size_t i = 0; i < stack_n; ++i) {
                best_writes = std::max(best_writes, stack_writes[i].second);
                if (stack_writes[i].first == pass_depth.image) {
                    this_writes = stack_writes[i].second;
                }
            }
        } else {
            std::unordered_map<VkImage, uint32_t> img_writes;
            for (const DepthCandidate& c : ds.drs_depth_candidates) {
                img_writes[c.image.image] += c.depth_writes;
            }
            for (const DepthCandidate& c : ds.recorded_drs_depth_candidates) {
                uint32_t& w = img_writes[c.image.image];
                w = std::max(w, c.depth_writes);
            }
            for (const auto& [img, w] : img_writes) {
                best_writes = std::max(best_writes, w);
            }
            if (const auto wit = img_writes.find(pass_depth.image); wit != img_writes.end()) {
                this_writes = wit->second;
            }
        }
        if (this_writes < kMinDepthSnapshotDraws || this_writes < best_writes) {
            return;
        }
        if (ds.saved_scene_depth_source == pass_depth.image &&
            ds.saved_scene_depth_writes >= this_writes) {
            return;
        }
        uint32_t rw = 0, rh = 0, dw = 0, dh = 0;
        float sx = 1.0f, sy = 1.0f, raw_sx = 1.0f, raw_sy = 1.0f;
        if (SceneSnapshotEnabled() && ds.active_scene_snapshot.valid) {
            rw = ds.active_scene_snapshot.base_render_extent.width;
            rh = ds.active_scene_snapshot.base_render_extent.height;
            dw = ds.active_scene_snapshot.base_display_extent.width;
            dh = ds.active_scene_snapshot.base_display_extent.height;
            raw_sx = ds.active_scene_snapshot.raw_scale_x;
            raw_sy = ds.active_scene_snapshot.raw_scale_y;
        } else {
            ResolveExtentsLocked(state, pass_depth.width, pass_depth.height, &rw, &rh, &dw, &dh,
                                 &sx, &sy, &raw_sx, &raw_sy);
        }
        if (pass_depth.width != 0 && pass_depth.height != 0 &&
            (pass_depth.width != dw || pass_depth.height != dh)) {
            rw = FramePipeline::Synthesized::ScaledEven(pass_depth.width, raw_sx);
            rh = FramePipeline::Synthesized::ScaledEven(pass_depth.height, raw_sy);
        }
        snap_w = (rw > 0 && rw < pass_depth.width) ? rw : pass_depth.width;
        snap_h = (rh > 0 && rh < pass_depth.height) ? rh : pass_depth.height;
        if (snap_w == 0 || snap_h == 0) {
            return;
        }
        if (const VkImageLayout known_lay_ = state.GetImageLayout(pass_depth.image); known_lay_ != VK_IMAGE_LAYOUT_UNDEFINED) { old_layout = known_lay_; } else if (pass_depth.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
            old_layout = pass_depth.layout;
        }
    }
    {
        static std::atomic<uint32_t> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) % 2000 == 0) {
            Log("bine-shader-mods: drs_viewport: depth_snap_end img=%llx fmt=%u %ux%u snap=%ux%u old_layout=%d pass_layout=%d writes=%u\n",
                (unsigned long long)(uint64_t)(pass_depth.image) & 0xfffffull,
                static_cast<unsigned>(pass_depth.format), pass_depth.width, pass_depth.height, snap_w,
                snap_h, static_cast<int>(old_layout), static_cast<int>(pass_depth.layout), this_writes);
        }
    }
    CopySceneDepthSnapshot(cmd, pass_dev, pass_depth, old_layout, snap_w, snap_h, this_writes);
}

void TryRunSynthesizedUpscalerBeforeUi(VkCommandBuffer cmd, bool upscale_depth,
                                       const Frames::FrameImage* split_color,
                                       const SplitDepthTarget* split_depth,
                                       bool* out_depth_blitted) {
    const uint64_t up_cpu_t0 = CpuTelemetry::MonoNs();
    struct UpCpuScope { uint64_t t0; ~UpCpuScope() { CpuTelemetry::AddUpscaleNs(CpuTelemetry::MonoNs() - t0); } } up_cpu_scope{up_cpu_t0};
    if (out_depth_blitted != nullptr) {
        *out_depth_blitted = false;
    }
    Frames::FrameImage color_src;
    Frames::FrameImage depth_src;
    Frames::FrameImage depth_dst;
    VkImageSubresourceRange depth_dst_subresource{0, 0, 1, 0, 1};
    Frames::FrameImage motion_src;
    Frames::FrameImage normals_src;
    bool has_translator_camera = false;
    uint32_t translator_camera_set = 0;
    uint32_t translator_camera_binding = 0;
    uint32_t translator_camera_offset = 0;
    bool has_reactive_writes = false;
    VkImageLayout color_old_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkImageLayout depth_old_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkImageLayout depth_dst_old_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout motion_old_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    uint32_t render_w = 0;
    uint32_t render_h = 0;
    uint32_t display_w = 0;
    uint32_t display_h = 0;
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    std::vector<Frames::FrameUniform> scene_uniforms;
    std::vector<DrsProjJitter::DrawUboRef> record_cam_refs;
    DrsProjJitter::SharedCameraSnapshot shared_heap_camera;
    uint32_t drs_passes = 0;
    bool had_hdr = false;
    Frames::FrameImage diag_fsr_out{};
    bool viewport_y_flipped = false;
    bool can_run_plugin = false;
    bool use_staging_blit = false;
    bool can_blit_depth = false;
    bool has_transparent_draws = false;
    bool has_obj_mv_writes = false;
    bool is_duplicate_frame = false;
    bool using_saved_depth = false;
    bool scene_is_native_aa = false;
    bool has_scene_snapshot = false;
    bool scene_force_history_reset = false;
    uint64_t scene_id = 0;
    bool honest_jitter_active = HonestJitterEnabled();
    bool actual_jitter_applied = false;
    float actual_cur_jitter[2] = {0.0f, 0.0f};
    float actual_prev_jitter[2] = {0.0f, 0.0f};
    float actual_ndc_jitter[2] = {0.0f, 0.0f};
    DrsProjJitter::FramePatchState cam_probe_state{};
    VkDevice device = VK_NULL_HANDLE;
    uint64_t eff_frame = 0;
    uint64_t jitter_frame = 0;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs_ptr = LockCommandState(state, cmd, &cmd_guard, false);
        if (cs_ptr == nullptr) {
            return;
        }
        const CommandState& cs = *cs_ptr;
        device = cs.device != VK_NULL_HANDLE ? cs.device : Device(cmd).device;
        if (device == VK_NULL_HANDLE) {
            return;
        }
        DeviceFrameState& ds = FrameStateForLocked(state, device);
        SyncFrameNumberLocked(ds, device);
        FlushUnmergedPassStatsLocked(*cs_ptr, ds);
        eff_frame = cs.recorded_frame != 0 ? cs.recorded_frame : ds.current_frame;
        if (cs.scene_jitter.applied_in_scene) {
            viewport_y_flipped = cs.scene_jitter.applied_y_flipped;
        } else if (ds.scene_jitter.applied_in_scene) {
            viewport_y_flipped = ds.scene_jitter.applied_y_flipped;
        } else if (cs.viewport_y_known) {
            viewport_y_flipped = cs.viewport_y_flipped;
        } else if (ds.viewport_y_known_in_frame) {
            viewport_y_flipped = ds.viewport_y_flipped_in_frame;
        } else {
            viewport_y_flipped = cs.viewport_y_flipped || ds.viewport_y_flipped_in_frame;
        }
        const SceneSnapshot snap =
            cs.scene_snapshot.valid
                ? cs.scene_snapshot
                : ((ds.active_scene_snapshot.valid && ds.active_scene_snapshot.frame == eff_frame)
                       ? ds.active_scene_snapshot
                       : SceneSnapshot{});
        has_scene_snapshot = SceneSnapshotEnabled() && snap.valid;
        scene_is_native_aa =
            has_scene_snapshot ? snap.is_native_aa
                               : (cs.pass_is_native_aa || IsNativeAaModeActive());
        scene_force_history_reset =
            (has_scene_snapshot && snap.force_history_reset) || ds.pending_history_reset;
        scene_id = snap.scene_id;
        const bool already_upscaled =
            cs.upscaled_in_cmd ||
            (ds.upscaled_in_current_frame && ds.upscaled_frame == eff_frame);
        const bool had_drs_scene = cs.had_drs_scene || ds.had_drs_scene_in_frame;
        const bool had_temporal_scene =
            had_drs_scene || cs.had_temporal_scene || ds.had_temporal_scene_in_frame;
        const bool last_pass_mrt = cs.last_scene_pass_mrt || ds.last_scene_pass_mrt_in_frame;
        color_src =
            cs.last_drs_color.image != VK_NULL_HANDLE ? cs.last_drs_color : ds.last_drs_color;
        if (color_src.image == VK_NULL_HANDLE && !last_pass_mrt) {
            // The any-colour fallback exists for sRGB/packed/non-storage final scene targets.
            // An MRT G-buffer must not use it: its attachment 0 is not the final scene colour.
            color_src = cs.last_drs_any_color.image != VK_NULL_HANDLE ? cs.last_drs_any_color
                                                                      : ds.last_drs_any_color;
        }
        uint32_t depth_src_writes = 0;
        depth_src = SelectSceneDepthLocked(ds, cs, eff_frame, &depth_src_writes);
        const VkImage selected_depth_orig_img = depth_src.image;
        if (depth_src.image != VK_NULL_HANDLE &&
            ds.saved_scene_depth_source == depth_src.image &&
            ds.saved_scene_depth_img.image != VK_NULL_HANDLE) {
            using_saved_depth = true;
            depth_src = ds.saved_scene_depth_img;
            depth_src_writes = std::max(depth_src_writes, ds.saved_scene_depth_writes);
        }
        // A pass split at its first UI draw upscales its own target: the UI is about to be drawn
        // into it, and "the last scene colour" may be another (e.g. cleared, unused) DRS image.
        if (split_color != nullptr && split_color->image != VK_NULL_HANDLE &&
            split_color->view != VK_NULL_HANDLE) {
            color_src = *split_color;
        }
        // Part of this frame's scene is full-resolution: the render-size corner the upscaler
        // would crop is not the whole scene, so the upscaled frame would show a zoomed corner.
        if (!already_upscaled && had_drs_scene && (cs.mixed_res || ds.mixed_in_frame)) {
            const uint8_t kind = cs.mixed_kind != kMixedNone ? cs.mixed_kind : ds.mixed_kind;
            TraceEvent(kTraceUpscaleSkip, cmd, eff_frame, ds.current_frame, color_src.width,
                       color_src.height, color_src.format, 0, kind);
            LogDiagUnresolvedLocked(ds, "mixed_resolution", ds.current_frame);
            if (MixedGuardEnabled()) {
                Verdict::NoteUnresolved(device, Verdict::Reason::MixedResolution,
                                        color_src.width, color_src.height, color_src.format);
                return;
            }
        }
        if (already_upscaled || !had_temporal_scene || color_src.image == VK_NULL_HANDLE ||
            depth_src.image == VK_NULL_HANDLE) {
            if (!already_upscaled && had_drs_scene && depth_src_writes > 0) {
                ds.diag_gate_reason = "boundary_missing";
                LogDiagUnresolvedLocked(ds, "boundary_failed", ds.current_frame);
                Verdict::NoteUnresolved(device, Verdict::Reason::BoundaryFailed, color_src.width,
                                        color_src.height, color_src.format);
            }
            return;
        }
        const bool color_was_shrunk =
            cs.drs_scaled_images.count(color_src.image) != 0 ||
            ds.drs_scaled_images.count(color_src.image) != 0;
        if (!color_was_shrunk && !scene_is_native_aa) {
            if (!already_upscaled && had_drs_scene && depth_src_writes > 0) {
                ds.diag_gate_reason = "color_not_shrunk";
                LogDiagUnresolvedLocked(ds, "boundary_failed", ds.current_frame);
                Verdict::NoteUnresolved(device, Verdict::Reason::BoundaryFailed, color_src.width,
                                        color_src.height, color_src.format);
            }
            return;
        }
        if (scene_is_native_aa && depth_src_writes == 0) {
            ds.diag_gate_reason = "no_depth_writes";
            return;
        }
        ds.prev_frame_depth_src_image = depth_src.image;
        ds.prev_frame_depth_src_writes = depth_src_writes;
        const bool scene_rendered_so_far = (depth_src_writes > 0);
        if (split_color != nullptr && !scene_rendered_so_far) {
            ds.diag_gate_reason = "no_depth_writes";
            return;
        }
        if (!scene_rendered_so_far &&
            ds.cleared_no_draw_images.count(color_src.image) != 0) {
            ds.diag_gate_reason = "cleared_no_draw";
            return;
        }
        is_duplicate_frame = (!scene_rendered_so_far && ds.ever_saw_scene_rendered);
        if (!scene_rendered_so_far && !is_duplicate_frame) {
            ds.diag_gate_reason = "no_depth_writes";
            return;
        }
        if (is_duplicate_frame) {
            jitter_frame = ds.last_scene_jitter_index;
        } else {
            if (depth_src_writes > 0) {
                ds.ever_saw_depth_writes = true;
            }
            if (scene_rendered_so_far) {
                ds.ever_saw_scene_rendered = true;
            }
            jitter_frame =
                cs.recorded_jitter_frame != 0 ? cs.recorded_jitter_frame : ds.scene_jitter_index;
            ds.last_scene_jitter_index = jitter_frame;
            if (!ds.jitter_advanced_in_frame) {
                ds.scene_jitter_index = jitter_frame + 1;
                ds.jitter_advanced_in_frame = true;
            }
        }
        const bool final_scene_fmt = IsFinalSceneColorFormat(color_src.format);
        // Validate format compatibility, sample count and non-transient usage BEFORE recording any
        // barriers or copy/blit commands.
        const bool direct_storage_eligible =
            color_src.view != VK_NULL_HANDLE && depth_src.view != VK_NULL_HANDLE &&
            IsSupportedUpscalerColorFormat(color_src.format) &&
            IsImageEligibleForStorageOutputLocked(state, color_src.image);
        const bool blit_formats_ok =
            FormatSupportsBlitLocked(state, device, color_src.format, true, true) &&
            FormatSupportsBlitLocked(state, device, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        const bool staging_blit_eligible =
            !direct_storage_eligible && final_scene_fmt && depth_src.view != VK_NULL_HANDLE &&
            IsImageEligibleForBlitDrsLocked(state, color_src.image) && blit_formats_ok;
        const bool color_blit_eligible =
            final_scene_fmt && IsImageEligibleForBlitDrsLocked(state, color_src.image) &&
            (direct_storage_eligible || blit_formats_ok);
        if ((!direct_storage_eligible && !staging_blit_eligible && !color_blit_eligible) ||
            !IsSupportedUpscalerDepthFormat(depth_src.format) ||
            (!using_saved_depth && !IsImageEligibleForDrsLocked(state, depth_src.image, true))) {
            if (had_drs_scene) {
                LogDiagUnresolvedLocked(ds, "boundary_failed", ds.current_frame);
                Verdict::NoteUnresolved(device, Verdict::Reason::BoundaryFailed, color_src.width,
                                        color_src.height, color_src.format);
            }
            return;
        }
        can_run_plugin = direct_storage_eligible || staging_blit_eligible;
        if (scene_is_native_aa && !can_run_plugin) {
            return;
        }
        use_staging_blit = !direct_storage_eligible;
        can_blit_depth = upscale_depth && !scene_is_native_aa &&
                         (using_saved_depth || IsImageEligibleForBlitDrsLocked(state, depth_src.image)) &&
                         FormatSupportsBlitLocked(state, device, depth_src.format, false, false);
        float raw_scale_x = 1.0f, raw_scale_y = 1.0f;
        uint32_t max_display_w = 0, max_display_h = 0;
        if (has_scene_snapshot && snap.scene_extent.width != 0 && snap.scene_extent.height != 0 &&
            snap.render_extent.width != 0 && snap.render_extent.height != 0) {
            display_w = snap.scene_extent.width;
            display_h = snap.scene_extent.height;
            render_w = snap.render_extent.width;
            render_h = snap.render_extent.height;
            raw_scale_x = snap.raw_scale_x;
            raw_scale_y = snap.raw_scale_y;
            max_display_w = snap.base_display_extent.width != 0 ? snap.base_display_extent.width
                                                                : display_w;
            max_display_h = snap.base_display_extent.height != 0 ? snap.base_display_extent.height
                                                                 : display_h;
            if (color_src.width != 0 && color_src.height != 0 &&
                (color_src.width != display_w || color_src.height != display_h)) {
                display_w = color_src.width;
                display_h = color_src.height;
                render_w = scene_is_native_aa
                               ? display_w
                               : FramePipeline::Synthesized::ScaledEven(display_w, raw_scale_x);
                render_h = scene_is_native_aa
                               ? display_h
                               : FramePipeline::Synthesized::ScaledEven(display_h, raw_scale_y);
            }
            scale_x = static_cast<float>(render_w) / static_cast<float>(display_w);
            scale_y = static_cast<float>(render_h) / static_cast<float>(display_h);
        } else {
            ResolveExtentsLocked(state, color_src.width, color_src.height, &render_w, &render_h,
                                 &display_w, &display_h, &scale_x, &scale_y, &raw_scale_x,
                                 &raw_scale_y);
            max_display_w = display_w;
            max_display_h = display_h;
            if (color_src.width != 0 && color_src.height != 0 &&
                (color_src.width != display_w || color_src.height != display_h)) {
                display_w = color_src.width;
                display_h = color_src.height;
                render_w = scene_is_native_aa
                               ? display_w
                               : FramePipeline::Synthesized::ScaledEven(display_w, raw_scale_x);
                render_h = scene_is_native_aa
                               ? display_h
                               : FramePipeline::Synthesized::ScaledEven(display_h, raw_scale_y);
            }
        }
        if (max_display_w != 0 && max_display_h != 0 &&
            (color_src.width > max_display_w || color_src.height > max_display_h ||
             depth_src.width > max_display_w || depth_src.height > max_display_h)) {
            if (had_drs_scene) {
                LogDiagUnresolvedLocked(ds, "boundary_failed", ds.current_frame);
                Verdict::NoteUnresolved(device, Verdict::Reason::BoundaryFailed, color_src.width,
                                        color_src.height, color_src.format);
            }
            return;
        }
        const bool invalid_extents =
            render_w == 0 || render_h == 0 || display_w == 0 || display_h == 0 ||
            render_w > display_w || render_h > display_h ||
            (!scene_is_native_aa && render_w == display_w && render_h == display_h) ||
            (scene_is_native_aa && (render_w != display_w || render_h != display_h));
        if (invalid_extents) {
            if (had_drs_scene) {
                LogDiagUnresolvedLocked(ds, "boundary_failed", ds.current_frame);
                Verdict::NoteUnresolved(device, Verdict::Reason::BoundaryFailed, color_src.width,
                                        color_src.height, color_src.format);
            }
            return;
        }
        if (can_blit_depth) {
            if (split_depth != nullptr && split_depth->image.image != VK_NULL_HANDLE) {
                depth_dst = split_depth->image;
                depth_dst_subresource = split_depth->subresource;
            } else if (!using_saved_depth) {
                depth_dst = depth_src;
                depth_dst_subresource = {AspectMaskForBarrier(depth_src.format), 0, 1, 0, 1};
            } else {
                can_blit_depth = false;
            }
        }
        if (can_blit_depth) {
            const uint32_t mip = depth_dst_subresource.baseMipLevel;
            const uint32_t dst_mip_w =
                depth_dst.width != 0 ? std::max(1u, depth_dst.width >> mip) : 0u;
            const uint32_t dst_mip_h =
                depth_dst.height != 0 ? std::max(1u, depth_dst.height >> mip) : 0u;
            const bool same_as_saved_snapshot =
                using_saved_depth && depth_dst.image == ds.saved_scene_depth_img.image;
            const bool dst_extent_ok =
                depth_dst.image != VK_NULL_HANDLE && !same_as_saved_snapshot &&
                dst_mip_w >= display_w && dst_mip_h >= display_h;
            const bool dst_format_ok =
                IsSupportedUpscalerDepthFormat(depth_dst.format) &&
                FormatSupportsBlitLocked(state, device, depth_dst.format, false, false) &&
                (AspectMaskForBarrier(depth_dst.format) & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
            bool dst_usage_ok = true;
            if (const auto img_it = state.images.find(depth_dst.image);
                img_it != state.images.end()) {
                dst_usage_ok =
                    img_it->second.samples == VK_SAMPLE_COUNT_1_BIT &&
                    (img_it->second.usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) == 0 &&
                    (img_it->second.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0;
            }
            if (const VkImageLayout known_lay_ = state.GetImageLayout(depth_dst.image); known_lay_ != VK_IMAGE_LAYOUT_UNDEFINED) { depth_dst_old_layout = known_lay_; } else if (depth_dst.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                depth_dst_old_layout = depth_dst.layout;
            }
            const bool dst_layout_ok =
                depth_dst_old_layout != VK_IMAGE_LAYOUT_UNDEFINED &&
                depth_dst_old_layout != VK_IMAGE_LAYOUT_PREINITIALIZED;
            if (!dst_extent_ok || !dst_format_ok || !dst_usage_ok || !dst_layout_ok) {
                can_blit_depth = false;
            }
        }
        if (is_duplicate_frame) {
            actual_jitter_applied = ds.prev_scene_jitter_was_applied;
            if (actual_jitter_applied) {
                actual_cur_jitter[0] = ds.prev_scene_applied_jitter[0];
                actual_cur_jitter[1] = ds.prev_scene_applied_jitter[1];
                actual_prev_jitter[0] = ds.prev_scene_applied_jitter[0];
                actual_prev_jitter[1] = ds.prev_scene_applied_jitter[1];
            }
        } else {
            const SceneJitterTelemetry& jt =
                cs.scene_jitter.applied_in_scene ? cs.scene_jitter : ds.scene_jitter;
            actual_jitter_applied = jt.applied_in_scene;
            if (actual_jitter_applied) {
                actual_cur_jitter[0] = jt.applied_jitter_px[0];
                actual_cur_jitter[1] = jt.applied_jitter_px[1];
                actual_ndc_jitter[0] = jt.applied_ndc[0];
                actual_ndc_jitter[1] = jt.applied_ndc[1];
                if (ds.has_completed_scene) {
                    actual_prev_jitter[0] =
                        ds.prev_scene_jitter_was_applied ? ds.prev_scene_applied_jitter[0] : 0.0f;
                    actual_prev_jitter[1] =
                        ds.prev_scene_jitter_was_applied ? ds.prev_scene_applied_jitter[1] : 0.0f;
                } else if (has_scene_snapshot) {
                    actual_prev_jitter[0] = snap.prev_jitter[0];
                    actual_prev_jitter[1] = snap.prev_jitter[1];
                } else {
                    const uint32_t ph =
                        FramePipeline::Synthesized::JitterPhases(render_w, display_w);
                    float dummy_cur[2] = {0.0f, 0.0f};
                    FramePipeline::Synthesized::JitterPixels(jitter_frame, ph, dummy_cur,
                                                             actual_prev_jitter);
                }
            }
        }
        if (const VkImageLayout known_lay_ = state.GetImageLayout(color_src.image); known_lay_ != VK_IMAGE_LAYOUT_UNDEFINED) { color_old_layout = known_lay_; } else if (color_src.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
            color_old_layout = color_src.layout;
        }
        if (using_saved_depth) {
            depth_old_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        } else if (const VkImageLayout known_lay_ = state.GetImageLayout(depth_src.image); known_lay_ != VK_IMAGE_LAYOUT_UNDEFINED) { depth_old_layout = known_lay_; } else if (depth_src.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
            depth_old_layout = depth_src.layout;
        }
        if (DiagnosticsInterval() > 0) {
            static std::atomic<uint32_t> depth_diag_n{0};
            if ((depth_diag_n.fetch_add(1, std::memory_order_relaxed) % 600u) == 0u) {
                const auto cst_it = ds.depth_clear_stats.find(selected_depth_orig_img);
                const uint32_t clears_attach =
                    cst_it != ds.depth_clear_stats.end() ? cst_it->second.clears_attach : 0u;
                const uint32_t clears_image =
                    cst_it != ds.depth_clear_stats.end() ? cst_it->second.clears_image : 0u;
                const bool cleared_after =
                    cst_it != ds.depth_clear_stats.end() ? cst_it->second.cleared_after_writes
                                                         : false;
                Log("bine-shader-mods: drs_viewport: depth_diag img=%05llx fmt=%d %ux%u old_layout=%d saved=%d tracked=%d clears_attach=%u clears_image=%u after_writes=%d\n",
                    static_cast<unsigned long long>((reinterpret_cast<uint64_t>(depth_src.image) >> 4) & 0xfffffu),
                    static_cast<int>(depth_src.format), depth_src.width, depth_src.height,
                    static_cast<int>(depth_old_layout), using_saved_depth ? 1 : 0,
                    state.GetImageLayout(selected_depth_orig_img) != VK_IMAGE_LAYOUT_UNDEFINED ? static_cast<int>(state.GetImageLayout(selected_depth_orig_img)) : -1,
                    clears_attach, clears_image, cleared_after ? 1 : 0);
            }
        }
        std::vector<MotionCandidate> all_motion = ds.motion_candidates;
        all_motion.insert(all_motion.end(), cs.motion_candidates.begin(),
                          cs.motion_candidates.end());
        motion_src = SelectMotionTarget(all_motion, display_w, display_h, ds, eff_frame);
        if (motion_src.image != VK_NULL_HANDLE) {
            if (const VkImageLayout known_lay_ = state.GetImageLayout(motion_src.image); known_lay_ != VK_IMAGE_LAYOUT_UNDEFINED) { motion_old_layout = known_lay_; } else if (motion_src.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                motion_old_layout = motion_src.layout;
            }
        }
        scene_uniforms =
            !cs.last_scene_uniforms.empty() ? cs.last_scene_uniforms : ds.last_scene_uniforms;
        if (scene_uniforms.empty() && !ds.prev_heap_scene_uniforms.empty()) {
            scene_uniforms = ds.prev_heap_scene_uniforms;
        }
        if (cs_ptr->unmerged_drs_dispatches > 0) {
            ds.drs_passes_in_frame += cs_ptr->unmerged_drs_dispatches;
            cs_ptr->unmerged_drs_dispatches = 0;
            FramePipeline::Synthesized::SetDrsPassesInFrame(ds.drs_passes_in_frame, device);
        }
        shared_heap_camera = ds.shared_heap_camera;
        const bool already_have_fresh_cam =
            DrsPerf::ProjJitterFastR4() && shared_heap_camera.valid &&
            shared_heap_camera.scene_frame == eff_frame;
        cam_probe_state = ds.proj_jitter_state;
        cam_probe_state.frame = UINT64_MAX;
        if (!already_have_fresh_cam) {
            for (const DrsProjJitter::DrawUboRef& r : ds.recorded_proj_jitter_refs) {
                if (r.scene_frame != 0 && r.scene_frame != eff_frame) {
                    continue;
                }
                if (record_cam_refs.size() >= 64) {
                    break;
                }
                DrsProjJitter::DrawUboRef copy_r = r;
                copy_r.for_object_mv_probe = false;
                record_cam_refs.push_back(copy_r);
            }
            for (size_t ri = cs.synced_proj_jitter_refs; ri < cs.proj_jitter_refs.size(); ++ri) {
                const DrsProjJitter::DrawUboRef& r = cs.proj_jitter_refs[ri];
                if (r.scene_frame != 0 && r.scene_frame != eff_frame) {
                    continue;
                }
                if (record_cam_refs.size() >= 64) {
                    break;
                }
                DrsProjJitter::DrawUboRef copy_r = r;
                copy_r.for_object_mv_probe = false;
                record_cam_refs.push_back(copy_r);
            }
            if (record_cam_refs.empty()) {
                for (const DrsProjJitter::DrawUboRef& r : cs.proj_jitter_refs) {
                    if (r.scene_frame != 0 && r.scene_frame != eff_frame) {
                        continue;
                    }
                    if (record_cam_refs.size() >= 64) {
                        break;
                    }
                    DrsProjJitter::DrawUboRef copy_r = r;
                    copy_r.for_object_mv_probe = false;
                    record_cam_refs.push_back(copy_r);
                }
            }
        }
        drs_passes = std::max(cs.drs_passes, ds.drs_passes_in_frame);
        had_hdr = cs.had_hdr || ds.had_hdr_in_frame;
        has_transparent_draws = cs.saw_transparent_drs_draws || ds.saw_transparent_drs_draws;
        has_reactive_writes =
            has_transparent_draws || cs.reactive_wrote_in_cb || ds.reactive_wrote_in_frame;
        has_obj_mv_writes = cs.obj_mv_wrote_in_cb || ds.obj_mv_wrote_in_frame;
        normals_src = cs.last_drs_normals.image != VK_NULL_HANDLE ? cs.last_drs_normals
                                                                  : ds.last_drs_normals;
        if (cs.has_translator_camera) {
            has_translator_camera = true;
            translator_camera_set = cs.translator_camera_set;
            translator_camera_binding = cs.translator_camera_binding;
            translator_camera_offset = cs.translator_camera_offset;
        } else if (ds.has_translator_camera) {
            has_translator_camera = true;
            translator_camera_set = ds.translator_camera_set;
            translator_camera_binding = ds.translator_camera_binding;
            translator_camera_offset = ds.translator_camera_offset;
        }
    }
    bool recovered_fresh_record_cam = false;
    if (!record_cam_refs.empty()) {
        DrsProjJitter::SharedCameraSnapshot record_cam;
        DrsProfile::Scope prof_proj{DrsProfile::kProjJitter};
        if (!DrsPerf::ProjJitterFastR4() && cam_probe_state.camera_key.valid) {
            std::vector<DrsProjJitter::DrawUboRef> key_refs;
            key_refs.reserve(4);
            for (const DrsProjJitter::DrawUboRef& r : record_cam_refs) {
                if (r.set == cam_probe_state.camera_key.set &&
                    r.binding == cam_probe_state.camera_key.binding) {
                    key_refs.push_back(r);
                }
            }
            if (!key_refs.empty()) {
                DrsProjJitter::SubmitAndPatch(device, eff_frame, key_refs, viewport_y_flipped,
                                              &cam_probe_state, /*shared_camera_only=*/true,
                                              /*apply_patch=*/false, &record_cam);
            }
        }
        if (!record_cam.valid) {
            cam_probe_state.frame = UINT64_MAX;
            DrsProjJitter::SubmitAndPatch(device, eff_frame, record_cam_refs, viewport_y_flipped,
                                          &cam_probe_state, /*shared_camera_only=*/true,
                                          /*apply_patch=*/false, &record_cam);
        }
        if (record_cam.valid) {
            record_cam.scene_frame = eff_frame;
            shared_heap_camera = record_cam;
            recovered_fresh_record_cam = true;
        }
    }
    if (shared_heap_camera.valid && shared_heap_camera.scene_frame != 0 &&
        shared_heap_camera.scene_frame != eff_frame && !scene_uniforms.empty()) {
        // Never pair a stale shared_heap_camera from an earlier frame with the current frame's
        // rendered color/depth when current-frame scene UBOs are available.
        shared_heap_camera = DrsProjJitter::SharedCameraSnapshot{};
    }

    const uint32_t copy_color_w =
        color_src.width != 0 ? std::min(render_w, color_src.width) : render_w;
    const uint32_t copy_color_h =
        color_src.height != 0 ? std::min(render_h, color_src.height) : render_h;
    const uint32_t copy_depth_w =
        depth_src.width != 0 ? std::min(render_w, depth_src.width) : render_w;
    const uint32_t copy_depth_h =
        depth_src.height != 0 ? std::min(render_h, depth_src.height) : render_h;
    if (copy_color_w == 0 || copy_color_h == 0 || copy_depth_w == 0 || copy_depth_h == 0) {
        return;
    }

    const DeviceData& d = Device(cmd);
    if (d.cmd_pipeline_barrier == nullptr || d.cmd_copy_image == nullptr) {
        return;
    }
    const bool use_blit_input = use_staging_blit;
    if (use_blit_input && d.cmd_blit_image == nullptr) {
        return;
    }
    const VkFormat internal_color_fmt =
        use_blit_input ? VK_FORMAT_R16G16B16A16_SFLOAT : color_src.format;
    const bool need_display_staging = use_staging_blit && can_run_plugin && d.cmd_blit_image != nullptr;

    const bool has_motion_src =
        can_run_plugin && !is_duplicate_frame && motion_src.image != VK_NULL_HANDLE &&
        motion_src.view != VK_NULL_HANDLE;
    const VkBuffer obj_mv_buf = DrsHeap::ObjectMvBuffer(device);
    const bool has_obj_mv_override =
        can_run_plugin && !is_duplicate_frame && !has_motion_src && has_obj_mv_writes &&
        obj_mv_buf != VK_NULL_HANDLE && d.cmd_copy_buffer_to_image != nullptr;
    const VkFormat acquire_motion_fmt =
        has_motion_src ? motion_src.format
                       : (has_obj_mv_override ? VK_FORMAT_R16G16_SFLOAT : VK_FORMAT_UNDEFINED);
    const bool has_transparent_mask =
        can_run_plugin && has_transparent_draws &&
        DrsHeap::TransparentMaskBuffer(device) != VK_NULL_HANDLE;
    const bool has_reactive_mask =
        can_run_plugin && has_reactive_writes && ReactiveMaskEnabled() &&
        DrsHeap::ReactiveMaskBuffer(device) != VK_NULL_HANDLE;
    InternalPair cropped;
    if (!AcquireCroppedPair(device, render_w, render_h, display_w, display_h, internal_color_fmt,
                            depth_src.format, need_display_staging, &cropped,
                            acquire_motion_fmt, has_transparent_mask, has_reactive_mask)) {
        return;
    }

    const VkImageAspectFlags depth_barrier_aspect = AspectMaskForBarrier(depth_src.format);

    // 1. Transition source colour/depth(/motion) to TRANSFER_SRC and internal cropped targets to TRANSFER_DST.
    VkImageMemoryBarrier pre_barriers[6]{};
    for (int i = 0; i < 6; ++i) {
        pre_barriers[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        pre_barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    }
    pre_barriers[0].srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT;
    pre_barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    pre_barriers[0].oldLayout = color_old_layout;
    pre_barriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    pre_barriers[0].image = color_src.image;
    pre_barriers[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    pre_barriers[1].srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT;
    pre_barriers[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    pre_barriers[1].oldLayout = depth_old_layout;
    pre_barriers[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    pre_barriers[1].image = depth_src.image;
    pre_barriers[1].subresourceRange = {depth_barrier_aspect, 0, 1, 0, 1};

    pre_barriers[2].srcAccessMask = 0;
    pre_barriers[2].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    pre_barriers[2].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    pre_barriers[2].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    pre_barriers[2].image = cropped.color.image;
    pre_barriers[2].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    pre_barriers[3].srcAccessMask = 0;
    pre_barriers[3].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    pre_barriers[3].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    pre_barriers[3].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    pre_barriers[3].image = cropped.depth.image;
    pre_barriers[3].subresourceRange = {depth_barrier_aspect, 0, 1, 0, 1};

    uint32_t pre_count = 4;
    if (has_motion_src) {
        pre_barriers[4].srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT;
        pre_barriers[4].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        pre_barriers[4].oldLayout = motion_old_layout;
        pre_barriers[4].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        pre_barriers[4].image = motion_src.image;
        pre_barriers[4].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        pre_barriers[5].srcAccessMask = 0;
        pre_barriers[5].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        pre_barriers[5].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        pre_barriers[5].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        pre_barriers[5].image = cropped.motion.image;
        pre_barriers[5].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        pre_count = 6;
    } else if (has_obj_mv_override) {
        pre_barriers[4].srcAccessMask = 0;
        pre_barriers[4].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        pre_barriers[4].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        pre_barriers[4].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        pre_barriers[4].image = cropped.motion.image;
        pre_barriers[4].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        pre_count = 5;
    }

    VkBufferMemoryBarrier obj_mv_pre_barrier{};
    if (has_obj_mv_override) {
        obj_mv_pre_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        obj_mv_pre_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        obj_mv_pre_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        obj_mv_pre_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        obj_mv_pre_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        obj_mv_pre_barrier.buffer = obj_mv_buf;
        obj_mv_pre_barrier.offset = 0;
        obj_mv_pre_barrier.size = std::min<VkDeviceSize>(
            static_cast<VkDeviceSize>(render_w) * render_h * sizeof(uint32_t),
            DrsHeap::ObjectMvSize(device));
    }

    d.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, 0, nullptr, has_obj_mv_override ? 1u : 0u,
                           has_obj_mv_override ? &obj_mv_pre_barrier : nullptr, pre_count,
                           pre_barriers);

    // 2. Copy/blit the (0, 0, render_w, render_h) DRS subregion into the render-sized inputs.
    if (use_blit_input) {
        // Non-storage / sRGB scene targets (e.g. R8G8B8A8_SRGB, B10G11R11) convert cleanly to
        // linear R16G16B16A16_SFLOAT via 1:1 nearest blit without MUTABLE_FORMAT or STORAGE VUIDs.
        VkImageBlit color_blit{};
        color_blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        color_blit.srcOffsets[0] = {0, 0, 0};
        color_blit.srcOffsets[1] = {static_cast<int32_t>(copy_color_w),
                                    static_cast<int32_t>(copy_color_h), 1};
        color_blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        color_blit.dstOffsets[0] = {0, 0, 0};
        color_blit.dstOffsets[1] = {static_cast<int32_t>(copy_color_w),
                                    static_cast<int32_t>(copy_color_h), 1};
        d.cmd_blit_image(cmd, color_src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         cropped.color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &color_blit,
                         VK_FILTER_NEAREST);
    } else {
        VkImageCopy color_copy{};
        color_copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        color_copy.srcOffset = {0, 0, 0};
        color_copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        color_copy.dstOffset = {0, 0, 0};
        color_copy.extent = {copy_color_w, copy_color_h, 1};
        d.cmd_copy_image(cmd, color_src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         cropped.color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &color_copy);
    }

    VkImageCopy depth_copy{};
    depth_copy.srcSubresource = {depth_barrier_aspect, 0, 0, 1};
    depth_copy.srcOffset = {0, 0, 0};
    depth_copy.dstSubresource = {depth_barrier_aspect, 0, 0, 1};
    depth_copy.dstOffset = {0, 0, 0};
    depth_copy.extent = {copy_depth_w, copy_depth_h, 1};
    d.cmd_copy_image(cmd, depth_src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     cropped.depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &depth_copy);

    if (has_motion_src) {
        VkImageCopy motion_copy{};
        motion_copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        motion_copy.srcOffset = {0, 0, 0};
        motion_copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        motion_copy.dstOffset = {0, 0, 0};
        motion_copy.extent = {render_w, render_h, 1};
        d.cmd_copy_image(cmd, motion_src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         cropped.motion.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                         &motion_copy);
    } else if (has_obj_mv_override) {
        uint32_t obj_mv_stride = render_w;
        uint32_t recorded_stride = 0;
        if (scene_id != 0 &&
            DrsHeap::ReadSceneObjectMvInfo(device, scene_id, &recorded_stride, nullptr, nullptr) &&
            recorded_stride >= render_w) {
            obj_mv_stride = recorded_stride;
        }
        VkBufferImageCopy obj_copy{};
        obj_copy.bufferOffset = 0;
        obj_copy.bufferRowLength = obj_mv_stride;
        obj_copy.bufferImageHeight = render_h;
        obj_copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        obj_copy.imageOffset = {0, 0, 0};
        obj_copy.imageExtent = {render_w, render_h, 1};
        d.cmd_copy_buffer_to_image(cmd, obj_mv_buf, cropped.motion.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &obj_copy);
    }

    // 3. Transition cropped colour/depth(/motion) to SHADER_READ_ONLY_OPTIMAL and restore source layouts.
    VkImageMemoryBarrier post_barriers[6]{};
    for (int i = 0; i < 6; ++i) {
        post_barriers[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        post_barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post_barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    }
    post_barriers[0].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    post_barriers[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    post_barriers[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    post_barriers[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    post_barriers[0].image = cropped.color.image;
    post_barriers[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    post_barriers[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    post_barriers[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    post_barriers[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    post_barriers[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    post_barriers[1].image = cropped.depth.image;
    post_barriers[1].subresourceRange = {depth_barrier_aspect, 0, 1, 0, 1};

    post_barriers[2].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    post_barriers[2].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    post_barriers[2].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    post_barriers[2].newLayout = color_old_layout;
    post_barriers[2].image = color_src.image;
    post_barriers[2].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    post_barriers[3].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    post_barriers[3].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    post_barriers[3].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    post_barriers[3].newLayout = depth_old_layout;
    post_barriers[3].image = depth_src.image;
    post_barriers[3].subresourceRange = {depth_barrier_aspect, 0, 1, 0, 1};

    uint32_t post_count = 4;
    if (has_motion_src) {
        post_barriers[4].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        post_barriers[4].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        post_barriers[4].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        post_barriers[4].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        post_barriers[4].image = cropped.motion.image;
        post_barriers[4].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        post_barriers[5].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        post_barriers[5].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        post_barriers[5].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        post_barriers[5].newLayout = motion_old_layout;
        post_barriers[5].image = motion_src.image;
        post_barriers[5].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        post_count = 6;
    } else if (has_obj_mv_override) {
        post_barriers[4].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        post_barriers[4].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        post_barriers[4].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        post_barriers[4].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        post_barriers[4].image = cropped.motion.image;
        post_barriers[4].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        post_count = 5;
    }

    d.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                           0, 0, nullptr, 0, nullptr, post_count, post_barriers);

    // 4. Build the synthesized upscaler intercept input and invoke the plugin when views/format are
    //    plugin-eligible.
    const uint64_t jitter_idx = jitter_frame != 0 ? jitter_frame : eff_frame;
    bool executed = false;
    bool spatial_only = true;
    uint32_t cam_quality = BINE_CHANNEL_MISSING;
    if (can_run_plugin) {
        std::vector<Frames::FrameImage> dummy_sampled;
        std::vector<Frames::FrameImage> dummy_storage;
        std::vector<Frames::FrameUniform> bound_uniforms;
        uint32_t pass_count = 0;
        bool frame_had_hdr = false;
        Frames::QueryBoundResources(cmd, false, &dummy_sampled, &dummy_storage, &bound_uniforms,
                                    &pass_count, &frame_had_hdr);

        Frames::FrameInterceptInput input;
        input.valid = true;
        input.is_dispatch = true;
        input.frame = eff_frame;
        input.has_jitter_frame = true;
        input.jitter_frame = jitter_idx;
        input.passes = pass_count;
        input.after_pass = pass_count;
        input.width = display_w;
        input.height = display_h;
        input.swapchain_width = display_w;
        input.swapchain_height = display_h;
        input.had_hdr_scene = had_hdr || frame_had_hdr;
        input.duplicate_scene_frame = is_duplicate_frame;
        input.has_scene_snapshot = has_scene_snapshot;
        input.scene_is_native_aa = scene_is_native_aa;
        input.scene_force_history_reset = scene_force_history_reset;
        input.snapshot_render_width = render_w;
        input.snapshot_render_height = render_h;
        input.snapshot_display_width = display_w;
        input.snapshot_display_height = display_h;
        if (honest_jitter_active) {
            input.has_applied_jitter = true;
            input.jitter_was_applied = actual_jitter_applied;
            input.applied_jitter_px[0] = actual_cur_jitter[0];
            input.applied_jitter_px[1] = actual_cur_jitter[1];
            input.applied_prev_jitter_px[0] = actual_prev_jitter[0];
            input.applied_prev_jitter_px[1] = actual_prev_jitter[1];
        }
        input.viewport_y_flipped = viewport_y_flipped;
        input.dispatch_groups[0] = (display_w + 7) / 8;
        input.dispatch_groups[1] = (display_h + 7) / 8;
        input.dispatch_groups[2] = 1;
        input.command_buffer = cmd;
        input.owner_command_buffer = cmd;
        input.device = Frames::DeviceInfoOf(cmd);
        input.roles.push_back(
            RoleVerdict{"drs_pre_ui", 0.95f, {"synthesized DRS upscaler insertion before ui_2d"}});

        Frames::FrameImage cropped_color_slot;
        cropped_color_slot.image = cropped.color.image;
        cropped_color_slot.view = cropped.color.view;
        cropped_color_slot.format = cropped.color.format;
        cropped_color_slot.width = render_w;
        cropped_color_slot.height = render_h;
        cropped_color_slot.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        Frames::FrameImage cropped_depth_slot;
        cropped_depth_slot.image = cropped.depth.image;
        cropped_depth_slot.view = cropped.depth.view;
        cropped_depth_slot.format = cropped.depth.format;
        cropped_depth_slot.width = render_w;
        cropped_depth_slot.height = render_h;
        cropped_depth_slot.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        Frames::FrameImage output_color_slot = color_src;
        if (need_display_staging) {
            output_color_slot.image = cropped.display_staging.image;
            output_color_slot.view = cropped.display_staging.view;
            output_color_slot.format = cropped.display_staging.format;
            output_color_slot.width = display_w;
            output_color_slot.height = display_h;
            output_color_slot.layout = VK_IMAGE_LAYOUT_UNDEFINED;
        } else {
            output_color_slot.width = display_w;
            output_color_slot.height = display_h;
            output_color_slot.layout = color_old_layout;
        }
        diag_fsr_out = output_color_slot;

        input.sampled.push_back(cropped_color_slot);
        input.sampled.push_back(cropped_depth_slot);
        if (has_motion_src || has_obj_mv_override) {
            Frames::FrameImage cropped_motion_slot;
            cropped_motion_slot.image = cropped.motion.image;
            cropped_motion_slot.view = cropped.motion.view;
            cropped_motion_slot.format = cropped.motion.format;
            cropped_motion_slot.width = render_w;
            cropped_motion_slot.height = render_h;
            cropped_motion_slot.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            input.has_scene_motion = true;
            input.scene_motion_is_object_override = has_obj_mv_override;
            input.scene_motion = cropped_motion_slot;
        }
        uint32_t mask_stride = render_w;
        if (scene_id != 0) {
            uint32_t recorded_stride = 0;
            if (DrsHeap::ReadSceneObjectMvInfo(device, scene_id, &recorded_stride, nullptr,
                                               nullptr) &&
                recorded_stride >= render_w) {
                mask_stride = recorded_stride;
            }
        }
        if (has_transparent_mask &&
            UnpackTransparentMask(device, cmd, render_w, render_h, mask_stride,
                                  cropped.transparency)) {
            Frames::FrameImage cropped_trans_slot;
            cropped_trans_slot.image = cropped.transparency.image;
            cropped_trans_slot.view = cropped.transparency.view;
            cropped_trans_slot.format = cropped.transparency.format;
            cropped_trans_slot.width = render_w;
            cropped_trans_slot.height = render_h;
            cropped_trans_slot.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            input.has_scene_transparency_compose = true;
            input.scene_transparency_compose = cropped_trans_slot;
        }
        if (has_reactive_mask &&
            UnpackReactiveMask(device, cmd, render_w, render_h, cropped.reactive)) {
            Frames::FrameImage cropped_reactive_slot;
            cropped_reactive_slot.image = cropped.reactive.image;
            cropped_reactive_slot.view = cropped.reactive.view;
            cropped_reactive_slot.format = cropped.reactive.format;
            cropped_reactive_slot.width = render_w;
            cropped_reactive_slot.height = render_h;
            cropped_reactive_slot.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            input.has_scene_reactive = true;
            input.scene_reactive = cropped_reactive_slot;
        }
        if (normals_src.image != VK_NULL_HANDLE && normals_src.view != VK_NULL_HANDLE) {
            input.has_scene_normals = true;
            input.scene_normals = normals_src;
        }
        if (has_translator_camera) {
            input.has_translator_camera = true;
            input.translator_camera_set = translator_camera_set;
            input.translator_camera_binding = translator_camera_binding;
            input.translator_camera_offset = translator_camera_offset;
        }
        input.storage.push_back(output_color_slot);
        input.uniforms = !scene_uniforms.empty() ? scene_uniforms : bound_uniforms;
        if (shared_heap_camera.valid) {
            input.shared_camera.valid = true;
            input.shared_camera.has_view = shared_heap_camera.has_view;
            input.shared_camera.has_proj = shared_heap_camera.has_proj;
            input.shared_camera.set = shared_heap_camera.set;
            input.shared_camera.binding = shared_heap_camera.binding;
            input.shared_camera.buffer = shared_heap_camera.buffer;
            input.shared_camera.offset = shared_heap_camera.offset;
            std::memcpy(input.shared_camera.view, shared_heap_camera.view,
                        sizeof(input.shared_camera.view));
            std::memcpy(input.shared_camera.proj, shared_heap_camera.proj,
                        sizeof(input.shared_camera.proj));
            std::memcpy(input.shared_camera.vp, shared_heap_camera.vp,
                        sizeof(input.shared_camera.vp));
        }

        in_pre_ui_insertion = true;
        FramePipeline::Synthesized::SetDrsPreUiInsertion(true);
        FramePipeline::Synthesized::SetDrsPatchedShaders(
            patched_shaders.load(std::memory_order_relaxed));
        FramePipeline::Synthesized::SetDrsPassesInFrame(drs_passes, device);
        {
            const FramePipeline::Synthesized::JitterMode jmode =
                FramePipeline::Synthesized::ActiveJitterMode();
            const char* jmode_name = "off";
            switch (jmode) {
            case FramePipeline::Synthesized::JitterMode::kViewport:
                jmode_name = "viewport";
                break;
            case FramePipeline::Synthesized::JitterMode::kProjection:
                jmode_name = "projection";
                break;
            case FramePipeline::Synthesized::JitterMode::kProjectionCpu:
                jmode_name = "projection_cpu";
                break;
            default:
                break;
            }
            float vs_jpx[2] = {0.0f, 0.0f};
            float vs_jndc[2] = {0.0f, 0.0f};
            if (honest_jitter_active) {
                if (actual_jitter_applied && render_w > 0 && render_h > 0) {
                    vs_jpx[0] = actual_cur_jitter[0];
                    vs_jpx[1] = actual_cur_jitter[1];
                    if (actual_ndc_jitter[0] != 0.0f || actual_ndc_jitter[1] != 0.0f) {
                        vs_jndc[0] = actual_ndc_jitter[0];
                        vs_jndc[1] = actual_ndc_jitter[1];
                    } else {
                        vs_jndc[0] = 2.0f * vs_jpx[0] / static_cast<float>(render_w);
                        vs_jndc[1] = (viewport_y_flipped ? -2.0f : 2.0f) * vs_jpx[1] /
                                     static_cast<float>(render_h);
                    }
                }
            } else if (jmode != FramePipeline::Synthesized::JitterMode::kNone && render_w > 0 &&
                       render_h > 0 && display_w > 0) {
                float prev_jpx[2] = {0.0f, 0.0f};
                const uint32_t phases =
                    FramePipeline::Synthesized::JitterPhases(render_w, display_w);
                FramePipeline::Synthesized::JitterPixels(jitter_idx, phases, vs_jpx, prev_jpx);
                vs_jndc[0] = 2.0f * vs_jpx[0] / static_cast<float>(render_w);
                vs_jndc[1] = (viewport_y_flipped ? -2.0f : 2.0f) * vs_jpx[1] /
                             static_cast<float>(render_h);
            }
            const char* cam_src = shared_heap_camera.valid
                                      ? "shared_camera"
                                      : (!input.uniforms.empty() ? "ubo_scan" : "missing");
            FramePipeline::SetCaptureMeta(
                vs_jndc[0], vs_jndc[1], vs_jpx[0], vs_jpx[1], jmode_name, cam_src,
                viewport_y_flipped ? 1u : 0u);
        }
        executed = FramePipeline::Intercept(input);
        TraceEvent(executed ? kTraceUpscale : kTraceUpscaleSkip, cmd, eff_frame, 0, render_w,
                   render_h, color_src.format, 0, executed ? drs_passes : 100u, color_src.image);
        FramePipeline::Synthesized::SetDrsPreUiInsertion(false);
        in_pre_ui_insertion = false;
        if (executed) {
            const FramePipeline::Synthesized::Camera cam =
                FramePipeline::Synthesized::CameraFor(input);
            cam_quality = cam.quality;
            spatial_only = cam.quality == BINE_CHANNEL_MISSING;
        }

        if (executed && need_display_staging) {
            VkImageMemoryBarrier stage_pre[2]{};
            for (int i = 0; i < 2; ++i) {
                stage_pre[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                stage_pre[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                stage_pre[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                stage_pre[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            }
            stage_pre[0].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            stage_pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            stage_pre[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            stage_pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            stage_pre[0].image = cropped.display_staging.image;

            stage_pre[1].srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            stage_pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            stage_pre[1].oldLayout = color_old_layout;
            stage_pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            stage_pre[1].image = color_src.image;

            d.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2,
                                   stage_pre);

            VkImageBlit region{};
            region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.srcOffsets[0] = {0, 0, 0};
            region.srcOffsets[1] = {static_cast<int32_t>(display_w),
                                    static_cast<int32_t>(display_h), 1};
            region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.dstOffsets[0] = {0, 0, 0};
            region.dstOffsets[1] = {static_cast<int32_t>(display_w),
                                    static_cast<int32_t>(display_h), 1};
            d.cmd_blit_image(cmd, cropped.display_staging.image,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, color_src.image,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, VK_FILTER_NEAREST);

            VkImageMemoryBarrier stage_post{};
            stage_post.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            stage_post.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            stage_post.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            stage_post.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            stage_post.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            stage_post.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            stage_post.newLayout = color_old_layout;
            stage_post.image = color_src.image;
            stage_post.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            d.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1,
                                   &stage_post);
        }
    }

    bool blit_fallback = false;
    if (!executed && !scene_is_native_aa && d.cmd_blit_image != nullptr) {
        VkImageMemoryBarrier blit_pre[2]{};
        for (int i = 0; i < 2; ++i) {
            blit_pre[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            blit_pre[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            blit_pre[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            blit_pre[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        }
        blit_pre[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        blit_pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        blit_pre[0].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        blit_pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        blit_pre[0].image = cropped.color.image;

        blit_pre[1].srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        blit_pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        blit_pre[1].oldLayout = color_old_layout;
        blit_pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        blit_pre[1].image = color_src.image;

        d.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2,
                               blit_pre);

        VkImageBlit region{};
        region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.srcOffsets[0] = {0, 0, 0};
        region.srcOffsets[1] = {static_cast<int32_t>(copy_color_w),
                                static_cast<int32_t>(copy_color_h), 1};
        region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.dstOffsets[0] = {0, 0, 0};
        region.dstOffsets[1] = {static_cast<int32_t>(display_w),
                                static_cast<int32_t>(display_h), 1};
        d.cmd_blit_image(cmd, cropped.color.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         color_src.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region,
                         VK_FILTER_LINEAR);

        VkImageMemoryBarrier blit_post[2]{};
        for (int i = 0; i < 2; ++i) {
            blit_post[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            blit_post[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            blit_post[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            blit_post[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        }
        blit_post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        blit_post[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        blit_post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        blit_post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        blit_post[0].image = cropped.color.image;

        blit_post[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        blit_post[1].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        blit_post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        blit_post[1].newLayout = color_old_layout;
        blit_post[1].image = color_src.image;

        d.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 2,
                               blit_post);
        blit_fallback = true;
    }

    if (executed || blit_fallback) {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs_ptr = LockCommandState(state, cmd, &cmd_guard, false);
        DeviceFrameState& ds = FrameStateForLocked(state, device);
        if (recovered_fresh_record_cam && shared_heap_camera.valid) {
            ds.shared_heap_camera = shared_heap_camera;
            const uint64_t jf = jitter_frame != 0 ? jitter_frame : ds.scene_jitter_index;
            if (cam_probe_state.camera_key.valid) {
                ds.proj_jitter_state.camera_key = cam_probe_state.camera_key;
                ds.proj_jitter_state.camera_frame = jf;
            }
            if (DrsPerf::ProjJitterFastR4()) {
                ds.proj_jitter_state.frame = jf;
                ds.proj_jitter_state.camera_found = true;
            }
        }
        if (cs_ptr != nullptr) {
            cs_ptr->upscaled_in_cmd = true;
            cs_ptr->ds_upscaled_in_frame_cached = true;
            cs_ptr->ds_frame_is_native_aa_cached = scene_is_native_aa;
            cs_ptr->drs_scaled_images.erase(color_src.image);
            cs_ptr->last_scene_pass_mrt = false;
            ++cs_ptr->pass_pipe_cache_gen;
            cs_ptr->current_pipe_fast = nullptr;
            RecomputeDrawFastState(*cs_ptr);
        }
        ds.upscaled_in_current_frame = true;
        ds.upscaled_frame = ds.current_frame;
        ds.had_drs_scene_in_frame = false;
        ds.had_temporal_scene_in_frame = false;
        ds.last_scene_pass_mrt_in_frame = false;
        ds.prev_frame_spatial_only = executed ? spatial_only : true;
        ds.prev_frame_cam_quality =
            executed ? cam_quality : static_cast<uint32_t>(BINE_CHANNEL_MISSING);
        if (!is_duplicate_frame) {
            ds.prev_scene_jitter_was_applied = actual_jitter_applied;
            ds.prev_scene_applied_jitter[0] =
                actual_jitter_applied ? actual_cur_jitter[0] : 0.0f;
            ds.prev_scene_applied_jitter[1] =
                actual_jitter_applied ? actual_cur_jitter[1] : 0.0f;
        }
        if (executed) {
            ds.has_completed_scene = true;
            ds.prev_completed_render_extent = {render_w, render_h};
            ds.prev_completed_scene_extent = {display_w, display_h};
            ds.prev_completed_native_aa = scene_is_native_aa;
            ds.pending_history_reset = false;
        }
        if (!scene_is_native_aa) {
            ds.drs_scaled_images.erase(color_src.image); ds.synced_heap_table_img_count = 0;
            DrsHeap::NoteUpscaledSource(device, color_src.image);
        }
        static const bool post_diag_enabled = []() {
            const char* env = std::getenv("BINE_DRS_POST_DIAG");
            return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
        }();
        if (post_diag_enabled) {
            static std::atomic<uint32_t> post_diag_n{0};
            if ((post_diag_n.fetch_add(1, std::memory_order_relaxed) % 120u) == 0u) {
                const VkImage post_copy_img =
                    (executed && use_staging_blit) ? color_src.image : diag_fsr_out.image;
                const VkImageView post_copy_view =
                    (executed && use_staging_blit) ? color_src.view : diag_fsr_out.view;
                Log("bine-shader-mods: drs_post_diag: frame=%llu color_src=(0x%llx,0x%llx,%ux%u,fmt=%d) "
                    "fsr_out=(0x%llx,0x%llx,%ux%u) post_copy=(0x%llx,0x%llx,staging=%d,executed=%d)\n",
                    static_cast<unsigned long long>(ds.current_frame),
                    HandleBits(color_src.image), HandleBits(color_src.view),
                    color_src.width, color_src.height, static_cast<int>(color_src.format),
                    HandleBits(diag_fsr_out.image),
                    HandleBits(diag_fsr_out.view), diag_fsr_out.width,
                    diag_fsr_out.height, HandleBits(post_copy_img),
                    HandleBits(post_copy_view), use_staging_blit ? 1 : 0,
                    executed ? 1 : 0);
                ds.post_diag_pending_sample = true;
                ds.post_diag_color_src = color_src;
                DeviceFrameState::post_diag_any_pending.store(true, std::memory_order_release);
                DrsPerf::InvalidateInlineFastGuard();
            }
        }
        FramePipeline::Synthesized::SetDrsUpscaledInFrame(true, ds.upscaled_frame, device);
        const bool log_executed = executed;
        if (!ds.pre_ui_logged || ds.pre_ui_log_executed != log_executed ||
            ds.pre_ui_log_render_w != render_w || ds.pre_ui_log_render_h != render_h ||
            ds.pre_ui_log_display_w != display_w || ds.pre_ui_log_display_h != display_h) {
            ds.pre_ui_logged = true;
            ds.pre_ui_log_executed = log_executed;
            ds.pre_ui_log_render_w = render_w;
            ds.pre_ui_log_render_h = render_h;
            ds.pre_ui_log_display_w = display_w;
            ds.pre_ui_log_display_h = display_h;
            Log("bine-shader-mods: drs_viewport: pre-UI %s (%ux%u -> %ux%u, "
                "drs_passes=%u, patched_shaders=%u)\n",
                executed ? "upscaler executed" : "fallback linear blit executed",
                render_w, render_h, display_w, display_h, drs_passes,
                patched_shaders.load(std::memory_order_relaxed));
        }
    }
    if ((executed || blit_fallback) && can_blit_depth && d.cmd_blit_image != nullptr &&
        depth_dst.image != VK_NULL_HANDLE && cropped.depth.image != VK_NULL_HANDLE &&
        depth_dst.image != cropped.depth.image) {
        // Nearest-blit the render-size depth region into the full display-size game depth
        // attachment so UI draws inside a split pass test against full-resolution depth.
        const VkImageAspectFlags dst_barrier_aspect = AspectMaskForBarrier(depth_dst.format);
        VkImageMemoryBarrier depth_pre[2]{};
        for (int i = 0; i < 2; ++i) {
            depth_pre[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            depth_pre[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            depth_pre[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        }
        depth_pre[0].subresourceRange = {depth_barrier_aspect, 0, 1, 0, 1};
        depth_pre[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        depth_pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        depth_pre[0].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        depth_pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        depth_pre[0].image = cropped.depth.image;

        depth_pre[1].subresourceRange = {dst_barrier_aspect, depth_dst_subresource.baseMipLevel, 1,
                                         depth_dst_subresource.baseArrayLayer, 1};
        depth_pre[1].srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        depth_pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        depth_pre[1].oldLayout = depth_dst_old_layout;
        depth_pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        depth_pre[1].image = depth_dst.image;

        d.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2,
                               depth_pre);

        VkImageBlit depth_blit{};
        depth_blit.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
        depth_blit.srcOffsets[0] = {0, 0, 0};
        depth_blit.srcOffsets[1] = {static_cast<int32_t>(copy_depth_w),
                                    static_cast<int32_t>(copy_depth_h), 1};
        depth_blit.dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT,
                                     depth_dst_subresource.baseMipLevel,
                                     depth_dst_subresource.baseArrayLayer, 1};
        depth_blit.dstOffsets[0] = {0, 0, 0};
        depth_blit.dstOffsets[1] = {static_cast<int32_t>(display_w),
                                    static_cast<int32_t>(display_h), 1};
        d.cmd_blit_image(cmd, cropped.depth.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         depth_dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &depth_blit,
                         VK_FILTER_NEAREST);

        VkImageMemoryBarrier depth_post[2]{};
        for (int i = 0; i < 2; ++i) {
            depth_post[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            depth_post[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            depth_post[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        }
        depth_post[0].subresourceRange = {depth_barrier_aspect, 0, 1, 0, 1};
        depth_post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        depth_post[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        depth_post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        depth_post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        depth_post[0].image = cropped.depth.image;

        depth_post[1].subresourceRange = {dst_barrier_aspect, depth_dst_subresource.baseMipLevel, 1,
                                          depth_dst_subresource.baseArrayLayer, 1};
        depth_post[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        depth_post[1].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        depth_post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        depth_post[1].newLayout = depth_dst_old_layout;
        depth_post[1].image = depth_dst.image;

        d.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 2,
                               depth_post);
        if (out_depth_blitted != nullptr) {
            *out_depth_blitted = true;
        }
        {
            GlobalState& state = State();
            std::scoped_lock guard{state.mutex};
            DeviceFrameState& ds = FrameStateForLocked(state, device);
            ds.drs_scaled_images.erase(depth_dst.image); ds.synced_heap_table_img_count = 0;
        }
        DrsHeap::NoteUpscaledSource(device, depth_dst.image);
    }
    if (executed || blit_fallback) {
        DrsHeap::SyncTablesToCmd(cmd, device, d.cmd_update_buffer, d.cmd_pipeline_barrier);
        if (DrsPerf::StateSyncFixR5()) {
            if (CommandState* cs_sync = RecordingCommandStateFast(State(), cmd);
                cs_sync != nullptr) {
                cs_sync->synced_heap_rebuild_seq = DrsHeap::TableRebuildSeq();
            }
        }
        DrsHeap::RestoreAppHeapState(cmd);
    }
}

void EvaluateAndEnterPass(VkCommandBuffer cmd, VkRect2D* render_area,
                          const PassEntryInputs& inputs,
                          CommandState* known_cs,
                          const DeviceData* known_dev) {
    struct PassCpuScope {
        uint64_t t0 = CpuTelemetry::MonoNs();
        uint64_t up0 = CpuTelemetry::NestedUpscaleNs();
        ~PassCpuScope() {
            const uint64_t dt = CpuTelemetry::MonoNs() - t0;
            const uint64_t nested = CpuTelemetry::NestedUpscaleNs() - up0;
            if (dt > nested) CpuTelemetry::AddPassNs(dt - nested);
        }
    } pass_cpu_scope{};
    DrsProfile::Scope prof_scope{DrsProfile::kPass};
    const bool fast_r5 = DrsPerf::BindPassFastR5();
    const bool skip_classic_frames =
        fast_r5 && DrsPerf::FramesSkipUnused() && !Frames::InterceptActive() &&
        ((known_cs != nullptr && known_cs->cached_heap_mode) ||
         (known_dev != nullptr && DrsHeap::HeapMode(known_dev->device)));
    bool trigger_pre_ui_upscale = false;
    std::vector<Frames::FrameImage> pre_sampled;
    if (!skip_classic_frames && !inputs.swapchain_hit && !inputs.color_load_preserve &&
        inputs.color_is_sdr && !inputs.has_depth && !inputs.color_is_hdr) {
        std::vector<Frames::FrameImage> dummy_storage;
        Frames::QueryBoundResources(cmd, false, &pre_sampled, &dummy_storage, nullptr, nullptr,
                                    nullptr);
    }
    bool pre_clear_copy_needed = false;
    VkDevice pre_clear_dev = VK_NULL_HANDLE;
    Frames::FrameImage pre_clear_src{};
    VkImageLayout pre_clear_old_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    uint32_t pre_clear_w = 0;
    uint32_t pre_clear_h = 0;
    uint32_t pre_clear_writes = 0;
    const bool check_destructive_depth =
        DrsPerf::DepthSnapFastR5()
            ? (inputs.depth_destructive_load && !DrsProfile::DepthSnapOff())
            : inputs.depth_load_clear;
    if (!inputs.swapchain_hit && inputs.has_depth && check_destructive_depth &&
        inputs.depth_target.image != VK_NULL_HANDLE &&
        IsSupportedUpscalerDepthFormat(inputs.depth_target.format)) {
        GlobalState& state = State();
        std::shared_lock guard{state.mutex};
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = (fast_r5 && known_cs != nullptr)
                               ? known_cs
                               : LockCommandState(state, cmd, &cmd_guard, false);
        if (cs != nullptr) {
            const VkDevice dev =
                cs->device != VK_NULL_HANDLE
                    ? cs->device
                    : (known_dev != nullptr ? known_dev->device : Device(cmd).device);
            if (dev != VK_NULL_HANDLE) {
                const auto ds_it = state.device_frames.find(dev);
                if (ds_it != state.device_frames.end()) {
                    const DeviceFrameState& ds = ds_it->second;
                    if (cs->recorded_frame == 0 || cs->recorded_frame == ds.current_frame) {
                        uint32_t cand_writes = 0;
                        for (const DepthCandidate& c : ds.drs_depth_candidates) {
                            if (c.image.image == inputs.depth_target.image) {
                                cand_writes = std::max(cand_writes, c.depth_writes);
                            }
                        }
                        for (const DepthCandidate& c : ds.recorded_drs_depth_candidates) {
                            if (c.image.image == inputs.depth_target.image) {
                                cand_writes = std::max(cand_writes, c.depth_writes);
                            }
                        }
                        for (const DepthCandidate& c : cs->drs_depth_candidates) {
                            if (c.image.image == inputs.depth_target.image) {
                                cand_writes = std::max(cand_writes, c.depth_writes);
                            }
                        }
                        if (cand_writes > 0 &&
                            (ds.saved_scene_depth_source != inputs.depth_target.image ||
                             cand_writes > ds.saved_scene_depth_writes)) {
                            uint32_t rw = 0, rh = 0, dw = 0, dh = 0;
                            float sx = 1.0f, sy = 1.0f, raw_sx = 1.0f, raw_sy = 1.0f;
                            if (SceneSnapshotEnabled() && ds.active_scene_snapshot.valid) {
                                rw = ds.active_scene_snapshot.base_render_extent.width;
                                rh = ds.active_scene_snapshot.base_render_extent.height;
                                dw = ds.active_scene_snapshot.base_display_extent.width;
                                dh = ds.active_scene_snapshot.base_display_extent.height;
                                raw_sx = ds.active_scene_snapshot.raw_scale_x;
                                raw_sy = ds.active_scene_snapshot.raw_scale_y;
                            } else {
                                ResolveExtentsLocked(state, inputs.depth_target.width,
                                                     inputs.depth_target.height, &rw, &rh, &dw,
                                                     &dh, &sx, &sy, &raw_sx, &raw_sy);
                            }
                            if (inputs.depth_target.width != 0 && inputs.depth_target.height != 0 &&
                                (inputs.depth_target.width != dw ||
                                 inputs.depth_target.height != dh)) {
                                rw = FramePipeline::Synthesized::ScaledEven(
                                    inputs.depth_target.width, raw_sx);
                                rh = FramePipeline::Synthesized::ScaledEven(
                                    inputs.depth_target.height, raw_sy);
                            }
                            pre_clear_w = (rw > 0 && rw < inputs.depth_target.width)
                                              ? rw
                                              : inputs.depth_target.width;
                            pre_clear_h = (rh > 0 && rh < inputs.depth_target.height)
                                              ? rh
                                              : inputs.depth_target.height;
                            if (pre_clear_w > 0 && pre_clear_h > 0) {
                                pre_clear_copy_needed = true;
                                pre_clear_dev = dev;
                                pre_clear_src = inputs.depth_target;
                                pre_clear_writes = cand_writes;
                                if (const VkImageLayout known_lay_ = state.GetImageLayout(pre_clear_src.image); known_lay_ != VK_IMAGE_LAYOUT_UNDEFINED) { pre_clear_old_layout = known_lay_; } else if (pre_clear_src.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                                    pre_clear_old_layout = pre_clear_src.layout;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (pre_clear_copy_needed) {
        CopySceneDepthSnapshot(cmd, pre_clear_dev, pre_clear_src, pre_clear_old_layout,
                               pre_clear_w, pre_clear_h, pre_clear_writes);
    }
    {
        GlobalState& state = State();
        CommandState& cs = (fast_r5 && known_cs != nullptr)
                               ? *known_cs
                               : *RecordingCommandStateFast(state, cmd, true);
        std::scoped_lock guard{state.mutex};
        if (cs.device == VK_NULL_HANDLE) {
            cs.device = known_dev != nullptr ? known_dev->device : Device(cmd).device;
        }
        const VkDevice device = cs.device;
        DeviceFrameState& ds = FrameStateForLocked(state, device);
        SyncFrameNumberLocked(ds, device);
        AdoptCurrentFrameLocked(cs, ds);
        FlushUnmergedPassStatsLocked(cs, ds);
        MergePendingPersistentLocked(cs, ds);
        cs.ds_had_drs_scene_cached = ds.had_drs_scene_in_frame;
        cs.ds_had_temporal_scene_cached = ds.had_temporal_scene_in_frame;
        cs.jitter_suppressed = ds.prev_frame_spatial_only;
        // A draw-time detection (BeforeDraw only holds the shared lock) reaches the frame here.
        if (cs.mixed_res && (cs.recorded_frame == 0 || cs.recorded_frame == ds.current_frame)) {
            ds.mixed_in_frame = true;
            if (ds.mixed_kind == kMixedNone) {
                ds.mixed_kind = cs.mixed_kind;
            }
        }

        bool bound_pipe_is_ui = false;
        bool bound_pipe_is_shadow = false;
        if (cs.bound_graphics != VK_NULL_HANDLE && (!fast_r5 || cs.graphics_bound_outside_pass)) {
            const auto pit = state.graphics_pipelines.find(cs.bound_graphics);
            if (pit != state.graphics_pipelines.end()) {
                bound_pipe_is_ui = pit->second.is_ui;
                bound_pipe_is_shadow = pit->second.is_shadow;
            }
        }
        // Only a pipeline bound outside a pass proves what this pass renders. DXVK binds inside
        // vkCmdBeginRendering, leaving the previous pass's UI pipeline attached here; trusting it
        // would open a false pre-UI boundary in the middle of the 3D scene.
        const bool pass_pipe_is_ui = bound_pipe_is_ui && cs.graphics_bound_outside_pass;
        const bool pass_pipe_is_shadow = bound_pipe_is_shadow && cs.graphics_bound_outside_pass;
        // If frame N+1 already started early in another command buffer, a trailing swapchain
        // pass of frame N (in a fresh command buffer with no 3D scene of its own) must not
        // read frame N+1's in-progress scene state (including frame N+1's drs_scaled_images,
        // which would DRS-scale UV by 0.5x on frame N's already-upscaled swapchain blit!).
        if (ds.early_next_frame_active && !ds.early_prev_queue.empty() &&
            ds.current_frame == ds.presented_frames + 1 + ds.early_prev_queue.size() &&
            inputs.swapchain_hit && !cs.had_pass_or_dispatch && !cs.had_drs_scene &&
            !cs.had_temporal_scene && ds.early_prev_queue.front().upscaled) {
            cs.recorded_frame = ds.early_prev_queue.front().frame;
            ++cs.pass_pipe_cache_gen;
            cs.current_pipe_fast = nullptr;
            cs.cached_heap_mode = DrsHeap::HeapMode(device);
            cs.in_pass = true;
            cs.in_drs_pass = false;
            cs.in_temporal_pass = false;
            cs.pass_is_native_aa = false;
            cs.pass_is_3d_scene = false;
            cs.upscaled_in_cmd = true;
            cs.saw_swapchain_pass = true;
            cs.had_pass_or_dispatch = true;
            cs.drs_scaled_images.clear();
            cs.has_samplable_drs_images = false;
            cs.vp_sc_dirty = true;
            cs.viewport_jitter_applied = false;
            cs.ds_upscaled_in_frame_cached = true;
            ++cs.descriptor_generation;
            cs.mask_cache_valid = false;
            ResetPassDiagCounters(cs);
            RefreshCommandPassFastState(&ds, cs);
            RecomputeDrawFastState(cs);
            return;
        }
        if (inputs.swapchain_hit) {
            cs.saw_swapchain_pass = true;
        }

        uint32_t target_w = render_area->extent.width;
        uint32_t target_h = render_area->extent.height;
        cs.current_pass_color0 =
            inputs.color_targets.empty() ? Frames::FrameImage{} : inputs.color_targets[0];
        if (!inputs.color_targets.empty() && inputs.color_targets[0].width != 0 &&
            inputs.color_targets[0].height != 0) {
            target_w = inputs.color_targets[0].width;
            target_h = inputs.color_targets[0].height;
        } else if (inputs.color_targets.empty() && inputs.has_depth &&
                   inputs.depth_target.image != VK_NULL_HANDLE && inputs.depth_target.width != 0 &&
                   inputs.depth_target.height != 0) {
            target_w = inputs.depth_target.width;
            target_h = inputs.depth_target.height;
        }
        uint32_t base_render_w = 0, base_render_h = 0, base_display_w = 0, base_display_h = 0;
        float scale_x = 1.0f, scale_y = 1.0f;
        float raw_scale_x = 1.0f, raw_scale_y = 1.0f;
        bool native_aa_mode = false;
        const bool snapshot_enabled = SceneSnapshotEnabled();
        if (snapshot_enabled && ds.active_scene_snapshot.valid &&
            ds.active_scene_snapshot.frame == ds.current_frame &&
            !(ds.saw_swapchain_pass_in_frame || ds.swapchain_submitted_in_frame)) {
            base_render_w = ds.active_scene_snapshot.base_render_extent.width;
            base_render_h = ds.active_scene_snapshot.base_render_extent.height;
            base_display_w = ds.active_scene_snapshot.base_display_extent.width;
            base_display_h = ds.active_scene_snapshot.base_display_extent.height;
            raw_scale_x = ds.active_scene_snapshot.raw_scale_x;
            raw_scale_y = ds.active_scene_snapshot.raw_scale_y;
            scale_x = base_display_w != 0
                          ? static_cast<float>(base_render_w) / static_cast<float>(base_display_w)
                          : 1.0f;
            scale_y = base_display_h != 0
                          ? static_cast<float>(base_render_h) / static_cast<float>(base_display_h)
                          : 1.0f;
            native_aa_mode = ds.active_scene_snapshot.is_native_aa;
        } else {
            ResolveExtentsLocked(state, target_w, target_h, &base_render_w, &base_render_h,
                                 &base_display_w, &base_display_h, &scale_x, &scale_y, &raw_scale_x,
                                 &raw_scale_y);
            native_aa_mode = IsNativeAaModeActive();
        }

        const bool is_depth_only_prepass = inputs.color_targets.empty() && inputs.has_depth &&
                                           inputs.depth_target.image != VK_NULL_HANDLE;
        const bool targets_within_display =
            base_display_w == 0 || base_display_h == 0 ||
            ((inputs.color_targets.empty() ||
              (inputs.color_targets[0].width <= base_display_w &&
               inputs.color_targets[0].height <= base_display_h)) &&
             (!inputs.has_depth || (inputs.depth_target.width <= base_display_w &&
                                    inputs.depth_target.height <= base_display_h)));
        const bool targets_eligible =
            !inputs.color_targets.empty() && targets_within_display &&
            IsCompressibleDrsColorFormat(inputs.color_targets[0].format) &&
            IsImageEligibleForDrsLocked(state, inputs.color_targets[0].image, false) &&
            (!inputs.has_depth ||
             (IsSupportedUpscalerDepthFormat(inputs.depth_target.format) &&
              IsImageEligibleForDrsLocked(state, inputs.depth_target.image, true)));
        const bool depth_target_square_pot =
            target_w == target_h && target_w != 0 && (target_w & (target_w - 1)) == 0;
        const bool depth_matches_scene_color =
            (!fast_r5 || is_depth_only_prepass)
                ? HasMatchingEligibleSceneColorImageLocked(state, device, target_w, target_h)
                : false;

        const bool swapchain_seen_in_frame =
            ds.saw_swapchain_pass_in_frame || ds.swapchain_submitted_in_frame;
        if (swapchain_seen_in_frame && !inputs.swapchain_hit && !pass_pipe_is_ui &&
            !inputs.rp_is_ui) {
            uint32_t tmp_dw = 0, tmp_dh = 0, tmp_rw = 0, tmp_rh = 0;
            const bool depth_extent_match = IsFullSceneTargetExtent(
                target_w, target_h, base_display_w, base_display_h, 0, 0, true, true);
            const bool color_extent_match = IsFullSceneTargetExtent(
                target_w, target_h, base_display_w, base_display_h, 0, 0, true, inputs.has_depth);
            const bool rollover_depth_prepass =
                is_depth_only_prepass && !depth_target_square_pot && !pass_pipe_is_shadow &&
                !inputs.rp_is_shadow_only && depth_matches_scene_color && targets_within_display &&
                IsSupportedUpscalerDepthFormat(inputs.depth_target.format) &&
                IsImageEligibleForDrsLocked(state, inputs.depth_target.image, true) &&
                (MatchFullSceneTarget(target_w, target_h, base_display_w, base_display_h,
                                      base_render_w, base_render_h, raw_scale_x, raw_scale_y, 0, 0,
                                      true, true, &tmp_dw, &tmp_dh, &tmp_rw, &tmp_rh) ||
                 (native_aa_mode && depth_extent_match));
            const bool rollover_color_scene =
                !inputs.color_targets.empty() && targets_eligible &&
                (inputs.has_depth || inputs.color_is_hdr) &&
                (MatchFullSceneTarget(target_w, target_h, base_display_w, base_display_h,
                                      base_render_w, base_render_h, raw_scale_x, raw_scale_y, 0, 0,
                                      true, inputs.has_depth, &tmp_dw, &tmp_dh, &tmp_rw, &tmp_rh) ||
                 (native_aa_mode && color_extent_match));
            if (rollover_depth_prepass || rollover_color_scene) {
                const Frames::FrameImage prev_buf =
                    ds.last_drs_any_color.image != VK_NULL_HANDLE ? ds.last_drs_any_color
                                                                  : ds.last_drs_depth;
                PendingFrameVerdict pv{};
                pv.frame = ds.current_frame;
                pv.upscaled = ds.upscaled_in_current_frame;
                pv.had_drs_scene = ds.had_drs_scene_in_frame;
                pv.last_w = prev_buf.width;
                pv.last_h = prev_buf.height;
                pv.last_fmt = prev_buf.format;
                pv.passive_3d_returned = ds.passive_saw_3d_scene_in_frame;
                pv.drs_passes = ds.drs_passes_in_frame;
                pv.scene_w = ds.scene_display_w_in_frame;
                pv.scene_h = ds.scene_display_h_in_frame;
                pv.cam_quality = ds.prev_frame_cam_quality;
                pv.spatial_only = ds.prev_frame_spatial_only;
                pv.mixed = ds.mixed_in_frame;
                pv.depth_src_image = ds.prev_frame_depth_src_image;
                pv.depth_src_writes = ds.prev_frame_depth_src_writes;
                bool had_writes = ds.prev_frame_depth_src_writes >= MinSceneDepthWrites();
                VkImage best_depth_img = VK_NULL_HANDLE;
                uint32_t best_depth_writes = 0;
                for (const DepthCandidate& dc : ds.drs_depth_candidates) {
                    if (dc.depth_writes > 0) {
                        if (dc.depth_writes >= best_depth_writes) {
                            best_depth_writes = dc.depth_writes;
                            best_depth_img = dc.image.image;
                        }
                    }
                }
                for (const DepthCandidate& dc : ds.recorded_drs_depth_candidates) {
                    if (dc.depth_writes > 0) {
                        if (dc.depth_writes >= best_depth_writes) {
                            best_depth_writes = dc.depth_writes;
                            best_depth_img = dc.image.image;
                        }
                    }
                }
                had_writes = had_writes || best_depth_writes >= MinSceneDepthWrites();
                pv.scene_rendered = had_writes;
                if (had_writes) {
                    ds.ever_saw_depth_writes = true;
                    ds.ever_saw_scene_rendered = true;
                    ds.consecutive_no_scene_frames = 0;
                    if (best_depth_img != VK_NULL_HANDLE) {
                        ds.learned_scene_depth_image = best_depth_img;
                    }
                } else {
                    ++ds.consecutive_no_scene_frames;
                    if (ds.consecutive_no_scene_frames >= 4) {
                        ds.learned_scene_depth_image = VK_NULL_HANDLE;
                    }
                    if (ds.consecutive_no_scene_frames >= 8) {
                        ds.ever_saw_scene_rendered = false;
                        ds.ever_saw_depth_writes = false;
                    }
                }
                if (!ds.jitter_advanced_in_frame && had_writes) {
                    ds.last_scene_jitter_index = ds.scene_jitter_index;
                    ++ds.scene_jitter_index;
                }
                ++ds.rollovers_since_present;
                TraceEvent(kTraceRollover, cmd, cs.recorded_frame, ds.current_frame, target_w,
                           target_h,
                           !inputs.color_targets.empty() ? inputs.color_targets[0].format
                                                         : inputs.depth_target.format,
                           rollover_depth_prepass ? kTfFullSceneDepth : kTfFullSceneColor,
                           ds.drs_passes_in_frame);
                if (ds.early_prev_queue.size() >= 8) {
                    ds.early_prev_queue.pop_front();
                }
                ds.early_prev_queue.push_back(pv);
                ResetDeviceFrameStateLocked(ds, device, /*preserve_early_queue=*/true);
                ds.current_frame = ds.presented_frames + 1 + ds.early_prev_queue.size();
                state.present_epoch.fetch_add(1, std::memory_order_acq_rel);
                ds.early_next_frame_active = true;
                cs.recorded_frame = ds.current_frame;
                cs.recorded_jitter_frame = ds.scene_jitter_index;
                cs.proj_jitter_camera = DrsProjJitter::MakeCameraProbeHint(
                    ds.proj_jitter_state, cs.recorded_jitter_frame);
                cs.upscaled_in_cmd = false;
                cs.had_drs_scene = false;
                cs.had_temporal_scene = false;
                cs.scene_snapshot = SceneSnapshot{};
                cs.scene_jitter = SceneJitterTelemetry{};
                cs.had_hdr = false;
                cs.saw_swapchain_pass = false;
                cs.last_scene_pass_mrt = false;
                cs.drs_passes = 0;
                cs.drs_scaled_images.clear();
                cs.last_drs_color = Frames::FrameImage{};
                cs.last_drs_any_color = Frames::FrameImage{};
                cs.last_drs_depth = Frames::FrameImage{};
                cs.current_pass_depth = Frames::FrameImage{};
                cs.current_pass_depth_writes = 0;
                cs.current_pass_scene_color_writes = 0;
                cs.scene_color_writes = 0;
                cs.drs_depth_candidates.clear();
                cs.current_pass_motion_candidates.clear();
                cs.motion_candidates.clear();
                cs.saw_transparent_drs_draws = false;
                cs.last_scene_uniforms.clear();
                cs.pending_heap_ubos.clear();
                cs.pending_heap_ubos_draws = 0;
                cs.pending_heap_ubos_mrt = false;
                cs.best_scene_uniforms_draws = 0;
                cs.best_scene_uniforms_mrt = false;
                cs.viewport_y_flipped = false;
                cs.viewport_y_known = false;
                cs.has_samplable_drs_images = false;
                cs.scene_display_w = 0;
                cs.scene_display_h = 0;
                cs.ds_had_drs_scene_cached = false;
                cs.ds_had_temporal_scene_cached = false;
                cs.jitter_suppressed = ds.prev_frame_spatial_only;
                cs.mixed_res = false;
                cs.mixed_kind = kMixedNone;
                ResolveExtentsLocked(state, target_w, target_h, &base_render_w, &base_render_h,
                                     &base_display_w, &base_display_h, &scale_x, &scale_y,
                                     &raw_scale_x, &raw_scale_y);
                native_aa_mode = IsNativeAaModeActive();
            }
        }
        if (inputs.swapchain_hit) {
            ds.saw_swapchain_pass_in_frame = true;
        }

        if (cs.recorded_frame == 0) {
            cs.recorded_frame = ds.current_frame;
        }
        const uint64_t cur_frame = cs.recorded_frame;
        if (ds.presented_frames == 0) {
            DrsCbvCensus::PollTrigger(device, cur_frame);
        }
        ds.had_pass_or_dispatch_in_frame = true;
        ++cs.pass_pipe_cache_gen;
        cs.current_pipe_fast = nullptr;
        cs.cached_heap_mode = DrsHeap::HeapMode(device);
        cs.in_pass = true;
        cs.in_drs_pass = false;
        cs.in_temporal_pass = false;
        cs.pass_is_native_aa = false;
        cs.pass_is_3d_scene = false;
        cs.captured_pass_uniforms = false;
        cs.current_pass_draws = 0;
        cs.current_pass_has_draws = false;
        cs.native_fs_pending = false;
        cs.trace_samples_in_pass = 0;
        cs.passive_checks_in_pass = 0;
        ResetPassDiagCounters(cs);
        cs.current_pass_is_mrt = inputs.color_targets.size() > 1;
        cs.current_pass_color_load_clear = inputs.color_load_clear;
        cs.current_pass_uniforms.clear();
        cs.current_pass_pending_heap_ubos.clear();
        cs.current_pass_attachments.clear();
        for (const Frames::FrameImage& col : inputs.color_targets) {
            if (col.image != VK_NULL_HANDLE) {
                cs.current_pass_attachments.push_back(col.image);
            }
        }
        if (inputs.has_depth && inputs.depth_target.image != VK_NULL_HANDLE) {
            cs.current_pass_attachments.push_back(inputs.depth_target.image);
        }
        cs.had_pass_or_dispatch = true;
        cs.vp_sc_dirty = true;
        cs.viewport_jitter_applied = false;
        ++cs.descriptor_generation;
        cs.mask_cache_valid = false;
        if (inputs.render_pass != VK_NULL_HANDLE) {
            cs.current_render_pass = inputs.render_pass;
            cs.current_framebuffer = inputs.framebuffer;
        }

        if (base_display_w != 0 && base_display_h != 0 &&
            (ds.learned_scene_w > base_display_w || ds.learned_scene_h > base_display_h)) {
            ds.learned_scene_w = 0;
            ds.learned_scene_h = 0;
            ds.learned_scene_depth_image = VK_NULL_HANDLE;
        }
        const bool already_upscaled =
            cs.upscaled_in_cmd || (ds.upscaled_in_current_frame && ds.upscaled_frame == cur_frame);
        const bool had_drs_scene = cs.had_drs_scene || ds.had_drs_scene_in_frame;
        const bool had_temporal_scene =
            had_drs_scene || cs.had_temporal_scene || ds.had_temporal_scene_in_frame;
        const bool had_hdr = cs.had_hdr || ds.had_hdr_in_frame;
        const uint32_t eff_scene_w =
            cs.scene_display_w != 0
                ? cs.scene_display_w
                : (ds.scene_display_w_in_frame != 0 ? ds.scene_display_w_in_frame
                                                    : ds.learned_scene_w);
        const uint32_t eff_scene_h =
            cs.scene_display_h != 0
                ? cs.scene_display_h
                : (ds.scene_display_h_in_frame != 0 ? ds.scene_display_h_in_frame
                                                    : ds.learned_scene_h);
        const Frames::FrameImage eff_last_color =
            cs.last_drs_color.image != VK_NULL_HANDLE ? cs.last_drs_color : ds.last_drs_color;
        const Frames::FrameImage eff_last_any_color =
            cs.last_drs_any_color.image != VK_NULL_HANDLE ? cs.last_drs_any_color
                                                          : ds.last_drs_any_color;
        const Frames::FrameImage eff_last_depth =
            cs.last_drs_depth.image != VK_NULL_HANDLE ? cs.last_drs_depth : ds.last_drs_depth;
        const bool eff_last_pass_mrt =
            cs.last_scene_pass_mrt || ds.last_scene_pass_mrt_in_frame;
        const bool pre_ui_color_available =
            eff_last_color.image != VK_NULL_HANDLE ||
            (!eff_last_pass_mrt && eff_last_any_color.image != VK_NULL_HANDLE);
        if (cs.unmerged_drs_dispatches > 0) {
            ds.drs_passes_in_frame += cs.unmerged_drs_dispatches;
            cs.unmerged_drs_dispatches = 0;
        }
        FramePipeline::Synthesized::SetDrsUpscaledInFrame(
            already_upscaled, already_upscaled ? cur_frame : UINT64_MAX, device);
        FramePipeline::Synthesized::SetDrsPassesInFrame(
            std::max(cs.drs_passes, ds.drs_passes_in_frame), device);

        if (inputs.update_image_layouts) {
            for (const Frames::FrameImage& col : inputs.color_targets) {
                if (col.image != VK_NULL_HANDLE && col.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                    state.SetImageLayout(col.image, col.layout);
                }
            }
            if (inputs.has_depth && inputs.depth_target.image != VK_NULL_HANDLE &&
                inputs.depth_target.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                state.SetImageLayout(inputs.depth_target.image, inputs.depth_target.layout);
            }
        }

        uint32_t pass_display_w = base_display_w;
        uint32_t pass_display_h = base_display_h;
        uint32_t pass_render_w = base_render_w;
        uint32_t pass_render_h = base_render_h;
        const bool is_full_scene_color =
            !inputs.color_targets.empty() &&
            MatchFullSceneTarget(target_w, target_h, base_display_w, base_display_h, base_render_w,
                                 base_render_h, raw_scale_x, raw_scale_y, eff_scene_w,
                                 eff_scene_h, inputs.has_depth || inputs.color_is_hdr,
                                 inputs.has_depth, &pass_display_w, &pass_display_h,
                                 &pass_render_w, &pass_render_h);
        const bool is_full_scene_depth =
            is_depth_only_prepass &&
            MatchFullSceneTarget(target_w, target_h, base_display_w, base_display_h, base_render_w,
                                 base_render_h, raw_scale_x, raw_scale_y, eff_scene_w,
                                 eff_scene_h, true, true, &pass_display_w, &pass_display_h,
                                 &pass_render_w, &pass_render_h);
        const bool is_native_aa_scene_color =
            native_aa_mode && !is_full_scene_color && !inputs.color_targets.empty() &&
            IsFullSceneTargetExtent(target_w, target_h, base_display_w, base_display_h,
                                    eff_scene_w, eff_scene_h,
                                    inputs.has_depth || inputs.color_is_hdr, inputs.has_depth);
        const bool is_native_aa_scene_depth =
            native_aa_mode && !is_full_scene_depth && is_depth_only_prepass &&
            IsFullSceneTargetExtent(target_w, target_h, base_display_w, base_display_h,
                                    eff_scene_w, eff_scene_h, true, true);
        if (is_native_aa_scene_color || is_native_aa_scene_depth) {
            pass_display_w = target_w;
            pass_display_h = target_h;
            pass_render_w = target_w;
            pass_render_h = target_h;
        }

        cs.cached_base_render_w = base_render_w;
        cs.cached_base_render_h = base_render_h;
        cs.cached_base_display_w = base_display_w;
        cs.cached_base_display_h = base_display_h;
        cs.cached_scale_x = scale_x;
        cs.cached_scale_y = scale_y;
        cs.ds_upscaled_in_frame_cached = already_upscaled;
        cs.ds_frame_is_native_aa_cached =
            (cs.scene_snapshot.valid && cs.scene_snapshot.is_native_aa) ||
            (ds.prev_completed_native_aa && already_upscaled);
        cs.ds_has_cleared_no_draw_cached = !ds.cleared_no_draw_images.empty();
        cs.pass_display_w = pass_display_w;
        cs.pass_display_h = pass_display_h;
        cs.pass_render_w = pass_render_w;
        cs.pass_render_h = pass_render_h;
        cs.pass_scene_sized =
            is_full_scene_color || is_full_scene_depth || is_native_aa_scene_color ||
            is_native_aa_scene_depth || inputs.swapchain_hit ||
            (eff_scene_w != 0 && target_w == eff_scene_w && target_h == eff_scene_h) ||
            (target_w == base_display_w && target_h == base_display_h);
        cs.current_pass_depth = (inputs.has_depth && inputs.depth_target.image != VK_NULL_HANDLE)
                                    ? inputs.depth_target
                                    : Frames::FrameImage{};
        cs.current_pass_depth_writes = 0;
        cs.current_pass_depth_eligible =
            inputs.has_depth && inputs.depth_target.image != VK_NULL_HANDLE &&
            !depth_target_square_pot && !pass_pipe_is_shadow && !inputs.rp_is_shadow_only &&
            IsSupportedUpscalerDepthFormat(inputs.depth_target.format) && targets_within_display &&
            (is_full_scene_depth || is_full_scene_color || is_native_aa_scene_depth ||
             is_native_aa_scene_color);

        bool samples_last_drs_color = false;
        const VkImage check_color_img =
            eff_last_color.image != VK_NULL_HANDLE
                ? eff_last_color.image
                : (!eff_last_pass_mrt ? eff_last_any_color.image : VK_NULL_HANDLE);
        if (!pre_sampled.empty() && check_color_img != VK_NULL_HANDLE) {
            for (const Frames::FrameImage& s : pre_sampled) {
                if (s.image == check_color_img) {
                    samples_last_drs_color = true;
                    break;
                }
            }
        }
        auto is_shader_readable_layout = [&](VkImage img) -> bool {
            if (img == VK_NULL_HANDLE) {
                return false;
            }
            const VkImageLayout lay = state.GetImageLayout(img);
            return lay == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
                   lay == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL ||
                   lay == VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL ||
                   lay == VK_IMAGE_LAYOUT_GENERAL;
        };
        const VkImage layout_check_img =
            check_color_img != VK_NULL_HANDLE ? check_color_img : eff_last_any_color.image;
        bool last_color_shader_readable =
            layout_check_img != VK_NULL_HANDLE && is_shader_readable_layout(layout_check_img);
        if (!last_color_shader_readable) {
            auto has_readable_scaled_color = [&](const std::unordered_set<VkImage>& scaled_set) {
                for (VkImage img : scaled_set) {
                    if (img == VK_NULL_HANDLE || img == eff_last_depth.image ||
                        img == ds.learned_scene_depth_image ||
                        img == ds.saved_scene_depth_img.image) {
                        continue;
                    }
                    if (const auto img_it = state.images.find(img);
                        img_it != state.images.end() &&
                        (AspectMaskForBarrier(img_it->second.format) & VK_IMAGE_ASPECT_COLOR_BIT) ==
                            0) {
                        continue;
                    }
                    if (is_shader_readable_layout(img)) {
                        return true;
                    }
                }
                return false;
            };
            last_color_shader_readable =
                has_readable_scaled_color(cs.drs_scaled_images) ||
                has_readable_scaled_color(ds.drs_scaled_images);
        }
        const bool may_sample_last_drs_color =
            samples_last_drs_color || last_color_shader_readable;
        const bool offscreen_clear_sdr_non_consumer =
            !inputs.swapchain_hit && !inputs.color_load_preserve && inputs.color_is_sdr &&
            !inputs.has_depth && !inputs.color_is_hdr && !may_sample_last_drs_color;
        // In heap mode, offscreen 8-bit SDR passes without depth are UI/HUD layers rather than
        // 3D scene passes and must stay at full resolution.
        const bool ui_layers_native_pass =
            !inputs.swapchain_hit && !inputs.has_depth &&
            AllColorTargetsSdr(inputs.color_targets) && DrsHeap::HeapMode(device) &&
            UiLayersNativeEnabled();
        bool is_learned_offscreen_ui = false;
        if (!inputs.swapchain_hit &&
            (!inputs.has_depth || (DrsPerf::StateSyncFixR5() && !inputs.color_is_hdr))) {
            for (const Frames::FrameImage& col : inputs.color_targets) {
                if (col.image != VK_NULL_HANDLE && ds.offscreen_ui_images.count(col.image) != 0) {
                    is_learned_offscreen_ui = true;
                    break;
                }
            }
        } else if (inputs.has_depth && !DrsPerf::StateSyncFixR5()) {
            for (const Frames::FrameImage& col : inputs.color_targets) {
                if (col.image != VK_NULL_HANDLE) {
                    ds.offscreen_ui_images.erase(col.image);
                }
            }
        }
        const bool allow_depth_learned_ui =
            DrsPerf::StateSyncFixR5() && is_learned_offscreen_ui && !inputs.color_is_hdr;
        const bool is_offscreen_ui_pass =
            !inputs.swapchain_hit && (!inputs.has_depth || allow_depth_learned_ui) &&
            (inputs.rp_is_ui || pass_pipe_is_ui || is_learned_offscreen_ui);

        const bool pass_blocks_ui_boundary =
            !inputs.swapchain_hit &&
            ((inputs.has_depth && inputs.depth_target.image != VK_NULL_HANDLE) ||
             inputs.color_targets.size() > 1 || inputs.color_is_hdr);
        // UI is composited into a colour image (RGBA / BGRA / RGB10A2 / packed float). A one- or
        // two-channel target (R32_SFLOAT luminance, R16G16 velocity, ...) is still scene work:
        // treating it as the boundary upscales mid-scene, and the scene passes after it then
        // draw full-resolution content into DRS-scaled images (zoomed composite, giant light
        // shafts, doubled world-space text).
        const bool target_can_hold_ui =
            !inputs.color_targets.empty() &&
            (IsSdrDisplayFormat(inputs.color_targets[0].format) ||
             IsFinalSceneColorFormat(inputs.color_targets[0].format));
        const bool is_display_or_scene_color =
            is_full_scene_color || is_native_aa_scene_color ||
            (!inputs.color_targets.empty() && target_w == base_display_w &&
             target_h == base_display_h);
        const bool is_ui_boundary =
            !pass_blocks_ui_boundary &&
            (inputs.swapchain_hit ||
             (!(is_learned_offscreen_ui && !inputs.color_load_preserve) && target_can_hold_ui &&
              (inputs.rp_is_ui || pass_pipe_is_ui ||
               (had_temporal_scene && !inputs.has_depth && !inputs.color_is_hdr &&
                is_display_or_scene_color &&
                (inputs.color_load_preserve ||
                 (inputs.color_is_sdr && had_hdr && may_sample_last_drs_color))))));

        const bool depth_is_learned =
            inputs.has_depth && ds.learned_scene_depth_image != VK_NULL_HANDLE &&
            inputs.depth_target.image == ds.learned_scene_depth_image;
        const bool no_scene_suppressed =
            ds.consecutive_no_scene_frames >= 4 && !depth_is_learned;
        const bool depth_reentry_matches = eff_last_color.image == VK_NULL_HANDLE ||
                                           inputs.depth_target.image == eff_last_depth.image;
        const bool depth_prepass_eligible =
            is_depth_only_prepass && !depth_target_square_pot && !pass_pipe_is_shadow &&
            !inputs.rp_is_shadow_only && depth_reentry_matches && depth_matches_scene_color &&
            targets_within_display && IsSupportedUpscalerDepthFormat(inputs.depth_target.format) &&
            IsImageEligibleForDrsLocked(state, inputs.depth_target.image, true) &&
            !no_scene_suppressed;

        // An attachment that already holds full-resolution content of this frame (written by a
        // non-DRS pass or unscaled dispatch) cannot be continued at render size.
        bool attach_fullres = false;
        if (!ds.fullres_images.empty()) {
            for (VkImage img : cs.current_pass_attachments) {
                if (ds.fullres_images.count(img) != 0) {
                    attach_fullres = true;
                    break;
                }
            }
        }
        const bool block_drs_mixed = attach_fullres && MixedGuardEnabled();

        if (Verdict::Vetoed(device)) {
            const bool passive_mrt_matches_extent =
                eff_scene_w == 0 || eff_scene_h == 0 ||
                (target_w == eff_scene_w && target_h == eff_scene_h);
            if (inputs.color_targets.size() > 1 && is_full_scene_color && inputs.has_depth &&
                passive_mrt_matches_extent) {
                // An MRT pass invalidates any prior single-color HDR candidate (mirrors
                // eff_last_pass_mrt), preventing menu frames with MRT from falsely clearing veto.
                ds.passive_saw_single_hdr_in_frame = false;
            } else if (inputs.color_targets.size() == 1 && inputs.color_is_hdr &&
                       is_full_scene_color && targets_eligible &&
                       IsSupportedUpscalerColorFormat(inputs.color_targets[0].format) &&
                       IsImageEligibleForStorageOutputLocked(state, inputs.color_targets[0].image)) {
                ds.passive_saw_single_hdr_in_frame = true;
            } else if (ds.passive_saw_single_hdr_in_frame && !pass_blocks_ui_boundary &&
                       !offscreen_clear_sdr_non_consumer &&
                       (inputs.swapchain_hit || inputs.rp_is_ui || pass_pipe_is_ui ||
                        (!inputs.has_depth && !inputs.color_is_hdr && is_display_or_scene_color &&
                         (inputs.color_load_preserve || inputs.color_is_sdr)))) {
                ds.passive_saw_3d_scene_in_frame = true;
            }
        }

        size_t diag_entry_idx = kMaxDiagPassesPerFrame;
        if (DiagnosticsInterval() > 0) {
            ++ds.diag_pass_total;
            cs.debug_skip = DrsProfile::SkipPass() > 0 &&
                            ds.diag_pass_total == static_cast<uint32_t>(DrsProfile::SkipPass());
            if (ds.diag_pass_count < kMaxDiagPassesPerFrame) {
                diag_entry_idx = ds.diag_pass_count++;
                DiagPassEntry& entry = ds.diag_passes[diag_entry_idx];
                entry.w = target_w;
                entry.h = target_h;
                entry.n_col = static_cast<uint32_t>(inputs.color_targets.size());
                entry.fmt = !inputs.color_targets.empty()
                                ? inputs.color_targets[0].format
                                : (inputs.has_depth ? inputs.depth_target.format
                                                    : VK_FORMAT_UNDEFINED);
                entry.depth = inputs.has_depth;
                entry.swap = inputs.swapchain_hit;
                entry.hdr = inputs.color_is_hdr;
                entry.drs = false;
                entry.ui_bnd = is_ui_boundary;
                entry.mrt = inputs.color_targets.size() > 1;
            }
        }

        auto lock_or_bind_scene_snapshot = [&](bool pass_is_scaled, bool pass_is_native) {
            if (!ds.active_scene_snapshot.valid || ds.active_scene_snapshot.frame != cur_frame) {
                SceneSnapshot snap{};
                snap.valid = true;
                snap.scene_id = ++ds.next_scene_id;
                snap.frame = cur_frame;
                uint32_t exp_rw = 0, exp_rh = 0;
                snap.explicit_render =
                    FramePipeline::Synthesized::ExplicitRenderResolution(&exp_rw, &exp_rh);
                snap.scale = pass_is_native ? 1.0f : FramePipeline::Synthesized::RenderScale();
                snap.raw_scale_x = pass_is_native ? 1.0f : raw_scale_x;
                snap.raw_scale_y = pass_is_native ? 1.0f : raw_scale_y;
                snap.render_extent = {pass_render_w, pass_render_h};
                snap.scene_extent = {pass_display_w, pass_display_h};
                snap.base_render_extent = {base_render_w, base_render_h};
                snap.base_display_extent = {base_display_w, base_display_h};
                snap.jitter_index = cs.recorded_jitter_frame != 0 ? cs.recorded_jitter_frame
                                                                  : ds.scene_jitter_index;
                snap.jitter_phases =
                    FramePipeline::Synthesized::JitterPhases(pass_render_w, pass_display_w);
                FramePipeline::Synthesized::JitterPixels(snap.jitter_index, snap.jitter_phases,
                                                         snap.cur_jitter, snap.prev_jitter);
                snap.temporal_scene = true;
                snap.is_native_aa = pass_is_native;
                snap.is_scaled = pass_is_scaled;
                const bool preset_changed =
                    ds.has_completed_scene &&
                    (ds.prev_completed_render_extent.width != snap.render_extent.width ||
                     ds.prev_completed_render_extent.height != snap.render_extent.height ||
                     ds.prev_completed_scene_extent.width != snap.scene_extent.width ||
                     ds.prev_completed_scene_extent.height != snap.scene_extent.height ||
                     ds.prev_completed_native_aa != snap.is_native_aa);
                if (preset_changed) {
                    ds.pending_history_reset = true;
                }
                snap.force_history_reset = ds.pending_history_reset;
                ds.active_scene_snapshot = snap;
            }
            cs.scene_snapshot = ds.active_scene_snapshot;
            if (cs.recorded_jitter_frame == 0) {
                cs.recorded_jitter_frame = cs.scene_snapshot.jitter_index;
            }
        };

        auto prepare_temporal_3d_buffers = [&]() {
            if (!cs.pass_is_3d_scene || !DrsHeap::HeapMode(device) || pass_render_w == 0 ||
                pass_render_h == 0) {
                return;
            }
            const DeviceData& dev_data = known_dev != nullptr ? *known_dev : Device(cmd);
            const uint64_t sid = cs.scene_snapshot.scene_id != 0 ? cs.scene_snapshot.scene_id : 1u;
            if (!DrsPerf::BindPassFastR4() || ds.written_scene_info_id != sid ||
                ds.written_scene_info_w != pass_render_w ||
                ds.written_scene_info_h != pass_render_h ||
                ds.written_scene_info_yflip != cs.viewport_y_flipped) {
                DrsHeap::WriteSceneObjectMvInfo(device, sid, pass_render_w, pass_render_h,
                                                cs.viewport_y_flipped);
                ds.written_scene_info_id = sid;
                ds.written_scene_info_w = pass_render_w;
                ds.written_scene_info_h = pass_render_h;
                ds.written_scene_info_yflip = cs.viewport_y_flipped;
            }
            if (!DrsPerf::BindPassFastR4() || cs.bound_scene_info_sid != sid) {
                DrsHeap::BindSceneObjectMvInfoCmd(cmd, device, sid, dev_data.cmd_update_buffer,
                                                  dev_data.cmd_pipeline_barrier);
                cs.bound_scene_info_sid = sid;
            }
            const bool need_obj_mv_clear =
                !cs.obj_mv_cleared_in_cb && !ds.obj_mv_cleared_in_frame;
            const bool need_reactive_clear =
                ReactiveMaskEnabled() && !cs.reactive_cleared_in_cb && !ds.reactive_cleared_in_frame;
            if ((need_obj_mv_clear || need_reactive_clear) &&
                dev_data.cmd_fill_buffer != nullptr && dev_data.cmd_pipeline_barrier != nullptr) {
                const bool can_frag_bda =
                    dev_data.fragment_stores_and_atomics && DrsHeap::UseHash64(device) &&
                    dev_data.create_shader_module != nullptr;
                if (need_obj_mv_clear && ObjectMvEnabled() && can_frag_bda) {
                    DrsHeap::ObjectMvAddress(device);
                }
                if (need_reactive_clear && can_frag_bda) {
                    DrsHeap::ReactiveMaskAddress(device);
                }
                const VkDeviceSize mask_bytes =
                    static_cast<VkDeviceSize>(pass_render_w) * pass_render_h * sizeof(uint32_t);
                if (need_obj_mv_clear &&
                    ClearDrsMaskBuffer(
                        cmd, dev_data, DrsHeap::ObjectMvBuffer(device),
                        std::min(mask_bytes, DrsHeap::ObjectMvSize(device)), 0xFFFFFFFFu)) {
                    cs.obj_mv_cleared_in_cb = true;
                    ds.obj_mv_cleared_in_frame = true;
                }
                if (need_reactive_clear &&
                    ClearDrsMaskBuffer(
                        cmd, dev_data, DrsHeap::ReactiveMaskBuffer(device),
                        std::min(mask_bytes, DrsHeap::ReactiveMaskSize(device)), 0u)) {
                    cs.reactive_cleared_in_cb = true;
                    ds.reactive_cleared_in_frame = true;
                }
            }
        };

        bool recorded_mrt = false;
        if (is_ui_boundary && !already_upscaled && had_temporal_scene &&
            pre_ui_color_available && eff_last_depth.image != VK_NULL_HANDLE) {
            trigger_pre_ui_upscale = true;
        } else if (is_ui_boundary && !already_upscaled && had_temporal_scene &&
                   !pre_ui_color_available && eff_last_pass_mrt) {
            if (had_drs_scene) {
                LogPreUiMrtSkipOnce();
                LogDiagUnresolvedLocked(ds, "mrt_boundary", cur_frame);
                Verdict::NoteUnresolved(device, Verdict::Reason::MrtBoundary, target_w, target_h,
                                        eff_last_any_color.format != VK_FORMAT_UNDEFINED
                                            ? eff_last_any_color.format
                                            : (!inputs.color_targets.empty()
                                                   ? inputs.color_targets[0].format
                                                   : VK_FORMAT_UNDEFINED));
            }
            cs.upscaled_in_cmd = true;
            ds.upscaled_in_current_frame = true;
            ds.upscaled_frame = cur_frame;
            FramePipeline::Synthesized::SetDrsUpscaledInFrame(true, cur_frame, device);
        } else if (!already_upscaled && !is_ui_boundary &&
                   (is_full_scene_depth || is_native_aa_scene_depth) && depth_prepass_eligible &&
                   (!is_full_scene_depth || !block_drs_mixed) && !Verdict::Vetoed(device)) {
            const bool pass_is_scaled = is_full_scene_depth;
            const bool pass_is_native = is_native_aa_scene_depth && !pass_is_scaled;
            lock_or_bind_scene_snapshot(pass_is_scaled, pass_is_native);
            cs.in_temporal_pass = true;
            cs.pass_is_native_aa = pass_is_native;
            cs.in_drs_pass = pass_is_scaled;
            cs.pass_is_3d_scene = true;
            cs.native_fs_pending = false;
            ++ds.drs_passes_in_frame;
            cs.drs_passes = ds.drs_passes_in_frame;
            FramePipeline::Synthesized::SetDrsPassesInFrame(ds.drs_passes_in_frame, device);
            if (pass_is_scaled) {
                const float pass_sx = pass_display_w != 0
                                          ? static_cast<float>(pass_render_w) / pass_display_w
                                          : scale_x;
                const float pass_sy = pass_display_h != 0
                                          ? static_cast<float>(pass_render_h) / pass_display_h
                                          : scale_y;
                *render_area = ScaleRect(*render_area, pass_sx, pass_sy, pass_render_w,
                                         pass_render_h, pass_display_w, pass_display_h);
                cs.drs_scaled_images.insert(inputs.depth_target.image);
                ds.drs_scaled_images.insert(inputs.depth_target.image);
                cs.had_drs_scene = true;
                ds.had_drs_scene_in_frame = true;
            } else if (DrsHeap::HeapMode(device) && !ds.native_aa_heap_cleared_in_frame) {
                DrsHeap::NoteDrsRenderTargets(device, {}, 1.0f, 1.0f);
                DrsHeap::SetMipLodBias(device, 0.0f);
                ds.native_aa_heap_cleared_in_frame = true;
            }
            prepare_temporal_3d_buffers();
            cs.had_temporal_scene = true;
            ds.had_temporal_scene_in_frame = true;
            cs.last_drs_depth = inputs.depth_target;
            ds.last_drs_depth = inputs.depth_target;
            cs.current_pass_depth = inputs.depth_target;
            cs.current_pass_depth_writes = 0;
            cs.scene_display_w = pass_display_w;
            cs.scene_display_h = pass_display_h;
            ds.scene_display_w_in_frame = pass_display_w;
            ds.scene_display_h_in_frame = pass_display_h;
            ds.learned_scene_w = pass_display_w;
            ds.learned_scene_h = pass_display_h;
            if (!inputs.bound_uniforms.empty()) {
                cs.current_pass_uniforms = inputs.bound_uniforms;
                if (cs.last_scene_uniforms.empty()) {
                    cs.last_scene_uniforms = inputs.bound_uniforms;
                    ds.last_scene_uniforms = inputs.bound_uniforms;
                }
            }
        } else if (!already_upscaled && !is_ui_boundary && !offscreen_clear_sdr_non_consumer &&
                   !ui_layers_native_pass && !is_offscreen_ui_pass && !no_scene_suppressed &&
                   (inputs.has_depth || had_temporal_scene ||
                    (inputs.color_is_hdr && ds.ever_saw_depth_writes)) &&
                   (is_full_scene_color || is_native_aa_scene_color) && targets_eligible &&
                   (!is_full_scene_color || !block_drs_mixed) && !Verdict::Vetoed(device)) {
            const bool pass_is_scaled = is_full_scene_color;
            const bool pass_is_native = is_native_aa_scene_color && !pass_is_scaled;
            lock_or_bind_scene_snapshot(pass_is_scaled, pass_is_native);
            cs.in_temporal_pass = true;
            cs.pass_is_native_aa = pass_is_native;
            cs.in_drs_pass = pass_is_scaled;
            cs.pass_is_3d_scene = inputs.has_depth;
            ++ds.drs_passes_in_frame;
            cs.drs_passes = ds.drs_passes_in_frame;
            FramePipeline::Synthesized::SetDrsPassesInFrame(ds.drs_passes_in_frame, device);
            if (inputs.color_is_hdr) {
                cs.had_hdr = true;
                ds.had_hdr_in_frame = true;
            }
            if (pass_is_scaled) {
                const float pass_sx = pass_display_w != 0
                                          ? static_cast<float>(pass_render_w) / pass_display_w
                                          : scale_x;
                const float pass_sy = pass_display_h != 0
                                          ? static_cast<float>(pass_render_h) / pass_display_h
                                          : scale_y;
                const auto& color = inputs.color_targets.front();
                cs.native_fs_pending =
                    inputs.allow_native_fs && !inputs.has_depth && !inputs.swapchain_hit &&
                    inputs.color_targets.size() == 1 && !IsFinalSceneColorFormat(color.format) &&
                    DrsHeap::HeapMode(device) && render_area->offset.x == 0 &&
                    render_area->offset.y == 0 && render_area->extent.width == color.width &&
                    render_area->extent.height == color.height &&
                    cs.drs_scaled_images.count(color.image) == 0 &&
                    ds.drs_scaled_images.count(color.image) == 0;
                if (!cs.native_fs_pending) {
                    *render_area = ScaleRect(*render_area, pass_sx, pass_sy, pass_render_w,
                                             pass_render_h, pass_display_w, pass_display_h);
                }
                for (const Frames::FrameImage& col : inputs.color_targets) {
                    if (!cs.native_fs_pending && col.image != VK_NULL_HANDLE &&
                        IsImageEligibleForDrsLocked(state, col.image, false)) {
                        cs.drs_scaled_images.insert(col.image);
                        ds.drs_scaled_images.insert(col.image);
                    }
                }
            } else {
                cs.native_fs_pending = false;
                if (DrsHeap::HeapMode(device) && !ds.native_aa_heap_cleared_in_frame) {
                    DrsHeap::NoteDrsRenderTargets(device, {}, 1.0f, 1.0f);
                    DrsHeap::SetMipLodBias(device, 0.0f);
                    ds.native_aa_heap_cleared_in_frame = true;
                }
            }
            prepare_temporal_3d_buffers();
            cs.current_pass_color_targets = inputs.color_targets;
            cs.current_pass_mrt_vel_mask = 0;
            cs.current_pass_mrt_norm_mask = 0;
            cs.current_pass_mrt_col_mask = 0;
            for (uint32_t att_i = 0; att_i < inputs.color_targets.size(); ++att_i) {
                const Frames::FrameImage& col = inputs.color_targets[att_i];
                if (col.image != VK_NULL_HANDLE && col.view != VK_NULL_HANDLE &&
                    col.width == target_w && col.height == target_h &&
                    (col.format == VK_FORMAT_R16G16_SFLOAT ||
                     col.format == VK_FORMAT_R32G32_SFLOAT ||
                     col.format == VK_FORMAT_R16G16_SNORM)) {
                    MotionCandidate mc;
                    mc.image = col;
                    mc.attachment_index = att_i;
                    mc.pass_index = ds.diag_pass_total;
                    mc.has_depth = inputs.has_depth;
                    mc.is_mrt = inputs.color_targets.size() >= 2;
                    cs.current_pass_motion_candidates.push_back(mc);
                }
            }
            const bool mrt_scene_target = inputs.color_targets.size() > 1;
            const bool final_scene_fmt =
                IsFinalSceneColorFormat(inputs.color_targets[0].format);
            const bool mrt_matches_scene_extent =
                eff_scene_w == 0 || eff_scene_h == 0 ||
                (target_w == eff_scene_w && target_h == eff_scene_h);
            const bool mrt_invalidates_color =
                inputs.has_depth ||
                (eff_last_color.image == VK_NULL_HANDLE && cs.last_drs_color.image == VK_NULL_HANDLE);
            if (mrt_scene_target) {
                recorded_mrt = true;
                if (mrt_matches_scene_extent && mrt_invalidates_color) {
                    cs.last_scene_pass_mrt = true;
                    if (cs.had_temporal_scene || ds.last_drs_color.image == VK_NULL_HANDLE) {
                        ds.last_scene_pass_mrt_in_frame = true;
                        ds.last_drs_color = Frames::FrameImage{};
                    }
                    cs.last_drs_color = Frames::FrameImage{};
                    cs.last_drs_any_color = inputs.color_targets[0];
                    if (ds.last_drs_any_color.image == VK_NULL_HANDLE || cs.had_temporal_scene) {
                        ds.last_drs_any_color = inputs.color_targets[0];
                    }
                }
            } else if (final_scene_fmt) {
                cs.last_scene_pass_mrt = false;
                ds.last_scene_pass_mrt_in_frame = false;
                if (IsSupportedUpscalerColorFormat(inputs.color_targets[0].format) &&
                    IsImageEligibleForStorageOutputLocked(state,
                                                          inputs.color_targets[0].image)) {
                    if (cs.last_drs_color.image != inputs.color_targets[0].image &&
                        cs.last_drs_color.image != VK_NULL_HANDLE) {
                        cs.prev_last_drs_color = cs.last_drs_color;
                    }
                    if (ds.last_drs_color.image != inputs.color_targets[0].image &&
                        ds.last_drs_color.image != VK_NULL_HANDLE) {
                        ds.prev_last_drs_color = ds.last_drs_color;
                    }
                    cs.last_drs_color = inputs.color_targets[0];
                    ds.last_drs_color = inputs.color_targets[0];
                } else {
                    cs.last_drs_color = Frames::FrameImage{};
                    ds.last_drs_color = Frames::FrameImage{};
                }
                cs.last_drs_any_color = inputs.color_targets[0];
                ds.last_drs_any_color = inputs.color_targets[0];
            }
            if (inputs.has_depth && inputs.depth_target.image != VK_NULL_HANDLE) {
                if (pass_is_scaled) {
                    cs.drs_scaled_images.insert(inputs.depth_target.image);
                    ds.drs_scaled_images.insert(inputs.depth_target.image);
                    cs.had_drs_scene = true;
                    ds.had_drs_scene_in_frame = true;
                }
                cs.had_temporal_scene = true;
                ds.had_temporal_scene_in_frame = true;
                cs.last_drs_depth = inputs.depth_target;
                ds.last_drs_depth = inputs.depth_target;
                cs.current_pass_depth = inputs.depth_target;
                cs.current_pass_depth_writes = 0;
                cs.scene_display_w = pass_display_w;
                cs.scene_display_h = pass_display_h;
                ds.scene_display_w_in_frame = pass_display_w;
                ds.scene_display_h_in_frame = pass_display_h;
                ds.learned_scene_w = pass_display_w;
                ds.learned_scene_h = pass_display_h;
                if (!inputs.bound_uniforms.empty()) {
                    cs.current_pass_uniforms = inputs.bound_uniforms;
                    if (cs.last_scene_uniforms.empty()) {
                        cs.last_scene_uniforms = inputs.bound_uniforms;
                        ds.last_scene_uniforms = inputs.bound_uniforms;
                    }
                }
            }
        } else if (!already_upscaled && !is_ui_boundary && had_drs_scene &&
                   is_full_scene_color && !targets_eligible) {
            const uint32_t fmt_w =
                !inputs.color_targets.empty() ? inputs.color_targets[0].width : target_w;
            const uint32_t fmt_h =
                !inputs.color_targets.empty() ? inputs.color_targets[0].height : target_h;
            const VkFormat fmt =
                !inputs.color_targets.empty() ? inputs.color_targets[0].format
                                              : VK_FORMAT_UNDEFINED;
            Verdict::NoteUnresolved(device, Verdict::Reason::IneligibleChainBreak, fmt_w, fmt_h,
                                    fmt);
        }
        if (diag_entry_idx < kMaxDiagPassesPerFrame) {
            DiagPassEntry& entry = ds.diag_passes[diag_entry_idx];
            entry.drs = cs.in_drs_pass;
            entry.mrt = recorded_mrt || inputs.color_targets.size() > 1;
        }
        // Mixed-resolution bookkeeping, before the pre-UI upscale only: afterwards the scene
        // targets legitimately hold display-size content.
        const VkFormat pass_fmt = !inputs.color_targets.empty() ? inputs.color_targets[0].format
                                                                : inputs.depth_target.format;
        if (!already_upscaled && !inputs.swapchain_hit && !is_ui_boundary && !native_aa_mode) {
            const bool would_drs =
                !Verdict::Vetoed(device) &&
                ((is_full_scene_depth && depth_prepass_eligible) ||
                 (!offscreen_clear_sdr_non_consumer && !ui_layers_native_pass &&
                  !is_offscreen_ui_pass && !no_scene_suppressed &&
                  (inputs.has_depth || had_drs_scene ||
                   (inputs.color_is_hdr && ds.ever_saw_depth_writes)) &&
                  is_full_scene_color && targets_eligible));
            if (Verdict::Vetoed(device)) {
                ds.diag_gate_reason = "veto";
            } else if (no_scene_suppressed && (is_full_scene_depth || is_full_scene_color)) {
                ds.diag_gate_reason = "no_scene_depth_writes";
            } else if (attach_fullres && would_drs) {
                ds.diag_gate_reason = "mixed_attach";
            } else if (is_offscreen_ui_pass && is_full_scene_color) {
                ds.diag_gate_reason = "offscreen_ui";
            }
            if (attach_fullres && would_drs) {
                NoteMixedLocked(cs, &ds, cmd, kMixedAttach, target_w, target_h, pass_fmt);
            }
            if (!cs.in_drs_pass) {
                const bool scene_extent =
                    is_full_scene_color || is_full_scene_depth ||
                    (eff_scene_w != 0 && target_w == eff_scene_w && target_h == eff_scene_h) ||
                    (target_w == base_display_w && target_h == base_display_h);
                // A command buffer kept from an older frame may still list that frame's images.
                const bool cs_current =
                    cs.recorded_frame == 0 || cs.recorded_frame == ds.current_frame;
                for (VkImage img : cs.current_pass_attachments) {
                    if ((cs_current && cs.drs_scaled_images.count(img) != 0) ||
                        ds.drs_scaled_images.count(img) != 0) {
                        NoteMixedLocked(cs, &ds, cmd, kMixedOverwrite, target_w, target_h,
                                        pass_fmt);
                        if (MixedGuardEnabled()) {
                            // Consumers must sample it unscaled, and it is no upscale source.
                            cs.drs_scaled_images.erase(img);
                            if (ds.drs_scaled_images.erase(img) > 0) { ds.synced_heap_table_img_count = 0; }
                            for (Frames::FrameImage* f :
                                 {&cs.last_drs_color, &ds.last_drs_color, &cs.last_drs_any_color,
                                  &ds.last_drs_any_color, &cs.last_drs_depth,
                                  &ds.last_drs_depth}) {
                                if (f->image == img) {
                                    *f = Frames::FrameImage{};
                                }
                            }
                        }
                    }
                    if (scene_extent) {
                        ds.fullres_images.insert(img);
                    }
                }
            }
        }
        cs.fullres_known = !ds.fullres_images.empty();
        if (!cs.in_drs_pass && !cs.pass_is_native_aa && !inputs.swapchain_hit &&
            DrsHeap::HeapMode(device)) {
            VkImage stack_written[12];
            size_t written_n = 0;
            for (const Frames::FrameImage& col : inputs.color_targets) {
                if (col.image != VK_NULL_HANDLE && written_n < 11) {
                    stack_written[written_n++] = col.image;
                }
            }
            if (inputs.has_depth && inputs.depth_target.image != VK_NULL_HANDLE && written_n < 12) {
                const VkImageLayout dl = inputs.depth_target.layout;
                const bool depth_read_only =
                    dl == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL ||
                    dl == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL ||
                    dl == VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL ||
                    dl == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                if (!depth_read_only) {
                    stack_written[written_n++] = inputs.depth_target.image;
                }
            }
            VkImage stack_removed[12];
            size_t removed_n = 0;
            for (size_t wi = 0; wi < written_n; ++wi) {
                const VkImage img = stack_written[wi];
                if (already_upscaled &&
                    (ds.drs_scaled_images.count(img) > 0 || DrsHeap::IsUpscaledSource(device, img))) {
                    DrsHeap::NoteUpscaledSource(device, img);
                    continue;
                }
                cs.drs_scaled_images.erase(img);
                if (ds.drs_scaled_images.erase(img) > 0) {
                    ds.synced_heap_table_img_count = 0;
                }
                stack_removed[removed_n++] = img;
            }
            if (removed_n > 0) {
                if (TraceEnabled()) {
                    for (size_t ri = 0; ri < removed_n; ++ri) {
                        TraceEvent(kTraceTableDel, cmd, cs.recorded_frame, ds.current_frame, 0, 0,
                                   VK_FORMAT_UNDEFINED, 0, 1, stack_removed[ri]);
                    }
                }
                if (DrsPerf::BindPassFastR4()) {
                    DrsHeap::NoteNonDrsImageWrites(device, stack_removed, removed_n);
                } else {
                    DrsHeap::NoteNonDrsImageWrites(
                        device, std::vector<VkImage>(stack_removed, stack_removed + removed_n));
                }
            }
        }
        if (cs.in_drs_pass) {
            SyncHeapTableLocked(state, device, ds,
                                {{base_display_w, base_display_h}, {base_render_w, base_render_h},
                                 raw_scale_x, raw_scale_y});
        }
        if (DrsHeap::HeapMode(device) && DrsCbvCensus::IsCapturing(device, cur_frame)) {
            DrsCbvCensus::PassCapture cap;
            cap.is_compute = false;
            cap.width = target_w;
            cap.height = target_h;
            cap.flags = (cs.in_drs_pass ? DrsCbvCensus::kFlagDrs : 0u) |
                        (cs.pass_is_3d_scene ? DrsCbvCensus::kFlagScene : 0u) |
                        (cs.current_pass_is_mrt ? DrsCbvCensus::kFlagMrt : 0u) |
                        (inputs.has_depth ? DrsCbvCensus::kFlagDepth : 0u) |
                        (inputs.swapchain_hit ? DrsCbvCensus::kFlagSwap : 0u) |
                        (inputs.color_is_hdr ? DrsCbvCensus::kFlagHdr : 0u);
            cs.census_passes.push_back(std::move(cap));
        }
        if (TraceEnabled()) {
            uint32_t flags = 0;
            flags |= cs.in_drs_pass ? kTfDrs : 0u;
            flags |= inputs.has_depth ? kTfDepth : 0u;
            flags |= inputs.swapchain_hit ? kTfSwap : 0u;
            flags |= inputs.color_is_hdr ? kTfHdr : 0u;
            flags |= is_ui_boundary ? kTfUiBoundary : 0u;
            flags |= inputs.color_targets.size() > 1 ? kTfMrt : 0u;
            flags |= already_upscaled ? kTfAlreadyUpscaled : 0u;
            flags |= had_drs_scene ? kTfHadDrsScene : 0u;
            flags |= Verdict::Vetoed(device) ? kTfVetoed : 0u;
            flags |= is_full_scene_color ? kTfFullSceneColor : 0u;
            flags |= targets_eligible ? kTfTargetsEligible : 0u;
            flags |= is_full_scene_depth ? kTfFullSceneDepth : 0u;
            flags |= attach_fullres ? kTfAttachFullres : 0u;
            flags |= inputs.color_load_preserve ? kTfLoadPreserve : 0u;
            flags |= cs.mixed_res ? kTfMixed : 0u;
            flags |= cs.recorded_frame != ds.current_frame ? kTfOtherFrame : 0u;
            flags |= pass_pipe_is_ui ? kTfPipeUi : 0u;
            flags |= inputs.rp_is_ui ? kTfRpUi : 0u;
            flags |= offscreen_clear_sdr_non_consumer ? kTfOffscreenSdr : 0u;
            flags |= may_sample_last_drs_color ? kTfMaySampleLastDrs : 0u;
            flags |= ui_layers_native_pass ? kTfUiNative : 0u;
            TraceEvent(kTracePass, cmd, cs.recorded_frame, ds.current_frame, target_w, target_h,
                       pass_fmt, flags, ds.drs_passes_in_frame,
                       !inputs.color_targets.empty() ? inputs.color_targets[0].image
                                                     : inputs.depth_target.image);
        }
        bool any_other_drs_image = false;
        if (!(DrsPerf::BindPassFastR4() && cs.cached_heap_mode)) {
            auto is_current_att = [&](VkImage img) {
                return std::find(cs.current_pass_attachments.begin(),
                                 cs.current_pass_attachments.end(),
                                 img) != cs.current_pass_attachments.end();
            };
            for (VkImage img : cs.drs_scaled_images) {
                if (!is_current_att(img)) {
                    any_other_drs_image = true;
                    break;
                }
            }
            if (!any_other_drs_image &&
                (cs.recorded_frame == 0 || ds.current_frame == cs.recorded_frame)) {
                for (VkImage img : ds.drs_scaled_images) {
                    if (!is_current_att(img)) {
                        any_other_drs_image = true;
                        break;
                    }
                }
            }
        }
        cs.has_samplable_drs_images = any_other_drs_image;
        cs.ds_upscaled_in_frame_cached =
            cs.upscaled_in_cmd || (ds.upscaled_in_current_frame && ds.upscaled_frame == cur_frame);
        RefreshCommandPassFastState(&ds, cs);
        RecomputeDrawFastState(cs);
    }

    if (trigger_pre_ui_upscale) {
        TryRunSynthesizedUpscalerBeforeUi(cmd);
        GlobalState& state = State();
        std::shared_lock<std::shared_mutex> s_guard{state.mutex};
        std::unique_lock<std::mutex> c_guard;
        if (CommandState* cs_upd = LockCommandState(state, cmd, &c_guard, false);
            cs_upd != nullptr) {
            const auto ds_it = cs_upd->device != VK_NULL_HANDLE
                                   ? state.device_frames.find(cs_upd->device)
                                   : state.device_frames.end();
            const DeviceFrameState* ds_ptr =
                ds_it != state.device_frames.end() ? &ds_it->second : nullptr;
            RefreshCommandPassFastState(ds_ptr, *cs_upd);
        }
    }
    if (DrsPerf::BindPassFastR4()) {
        CommandState* fcs =
            (fast_r5 && known_cs != nullptr) ? known_cs : RecordingCommandStateFast(State(), cmd);
        if (fcs != nullptr) {
            if (fcs->cached_heap_mode) {
                const uint64_t tseq = DrsHeap::TableRebuildSeq();
                if (fcs->synced_heap_rebuild_seq != tseq) {
                    const DeviceData& dev_data = known_dev != nullptr ? *known_dev : Device(cmd);
                    if (dev_data.device != VK_NULL_HANDLE) {
                        DrsHeap::SyncTablesToCmd(cmd, dev_data.device, dev_data.cmd_update_buffer,
                                                 dev_data.cmd_pipeline_barrier);
                        fcs->synced_heap_rebuild_seq = tseq;
                    }
                }
            }
        } else {
            const DeviceData& dev_data = Device(cmd);
            if (dev_data.device != VK_NULL_HANDLE && DrsHeap::HeapMode(dev_data.device)) {
                DrsHeap::SyncTablesToCmd(cmd, dev_data.device, dev_data.cmd_update_buffer,
                                         dev_data.cmd_pipeline_barrier);
            }
        }
    } else {
        const DeviceData& dev_data = Device(cmd);
        if (dev_data.device != VK_NULL_HANDLE && DrsHeap::HeapMode(dev_data.device)) {
            DrsHeap::SyncTablesToCmd(cmd, dev_data.device, dev_data.cmd_update_buffer,
                                     dev_data.cmd_pipeline_barrier);
        }
    }
}

void RefreshCommandPassFastState(const DeviceFrameState* ds, CommandState& cs) {
    cs.cached_vp_jitter_mode = FramePipeline::Synthesized::ViewportJitterInjection();
    if (DrsPerf::BindPassFastR4()) {
        cs.cached_obj_mv_on = ObjectMvEnabled();
        cs.cached_kin_hist_on = DrsProjJitter::KinematicHistoryEnabled();
        cs.cached_cpu_jitter_on = FramePipeline::Synthesized::ProjectionCpuJitterInjection();
        cs.cached_vs_jitter_cfg = FramePipeline::Synthesized::ConfiguredProjectionVsJitter();
        cs.cached_jitter_cbv_off = DrsProfile::JitterCbvOff();
        cs.cached_ui_split_off = DrsProfile::UiSplitOff();
        cs.cached_pass_modes_ready = true;
    } else {
        cs.cached_pass_modes_ready = false;
    }
    cs.cached_have_heap_camera =
        ds != nullptr && ds->shared_heap_camera.valid && !ds->prev_heap_scene_uniforms.empty();
    if (cs.in_drs_pass && cs.pass_display_w != 0 && cs.pass_display_h != 0 &&
        cs.pass_render_w != 0 && cs.pass_render_h != 0) {
        cs.cached_pass_sx =
            static_cast<float>(cs.pass_render_w) / static_cast<float>(cs.pass_display_w);
        cs.cached_pass_sy =
            static_cast<float>(cs.pass_render_h) / static_cast<float>(cs.pass_display_h);
        cs.cached_pass_scales_ready = true;
        if (cs.pass_is_3d_scene && !cs.jitter_suppressed && cs.cached_vp_jitter_mode) {
            if (cs.scene_snapshot.valid && SceneSnapshotEnabled()) {
                cs.cached_pass_jx = cs.scene_snapshot.cur_jitter[0];
                cs.cached_pass_jy = cs.scene_snapshot.cur_jitter[1];
                cs.cached_pass_jitter_ready = true;
            } else {
                uint64_t eff_frame = cs.recorded_jitter_frame;
                if (eff_frame == 0) {
                    eff_frame = ds != nullptr ? ds->current_frame : Frames::CurrentFrame();
                }
                const uint32_t phases =
                    FramePipeline::Synthesized::JitterPhases(cs.pass_render_w, cs.pass_display_w);
                float jitter[2] = {0.0f, 0.0f};
                float prev_jitter[2] = {0.0f, 0.0f};
                FramePipeline::Synthesized::JitterPixels(eff_frame, phases, jitter, prev_jitter);
                cs.cached_pass_jx = jitter[0];
                cs.cached_pass_jy = jitter[1];
                cs.cached_pass_jitter_ready = true;
            }
        } else {
            cs.cached_pass_jx = 0.0f;
            cs.cached_pass_jy = 0.0f;
            cs.cached_pass_jitter_ready = false;
        }
    } else {
        cs.cached_pass_scales_ready = false;
        cs.cached_pass_jx = 0.0f;
        cs.cached_pass_jy = 0.0f;
        cs.cached_pass_jitter_ready = false;
    }
}

void SyncHeapTableLocked(const GlobalState& state, VkDevice device, DeviceFrameState& ds,
                         DrsScaleGeometry base) {
    if (!DrsHeap::HeapMode(device) || Verdict::Vetoed(device) || DrsProfile::ForceOff() ||
        ds.drs_scaled_images.empty()) {
        return;
    }
    const VkExtent2D scene = ds.scene_display_w_in_frame != 0 && ds.scene_display_h_in_frame != 0
        ? VkExtent2D{ds.scene_display_w_in_frame, ds.scene_display_h_in_frame}
        : VkExtent2D{ds.learned_scene_w, ds.learned_scene_h};
    if (base.display.width == 0 || base.display.height == 0) {
        float unused_x = 1.0f, unused_y = 1.0f;
        ResolveExtentsLocked(state, scene.width, scene.height, &base.render.width,
                             &base.render.height, &base.display.width, &base.display.height,
                             &unused_x, &unused_y, &base.raw_x, &base.raw_y);
    }
    // PRE and POST tables serve several passes. Use the scene extent both at pass entry and
    // submission so local attachment rounding cannot replace the scene's scale.
    if (scene.width != 0 && scene.height != 0 &&
        (scene.width != base.display.width || scene.height != base.display.height)) {
        base.display = scene;
        base.render = {FramePipeline::Synthesized::ScaledEven(scene.width, base.raw_x),
                       FramePipeline::Synthesized::ScaledEven(scene.height, base.raw_y)};
    }
    if (base.display.width == 0 || base.display.height == 0 ||
        base.render.width == 0 || base.render.height == 0) {
        return;
    }
    const float sx = static_cast<float>(base.render.width) / base.display.width;
    const float sy = static_cast<float>(base.render.height) / base.display.height;
    if (DrsPerf::HeapFast() && std::isnan(DrsProfile::MipBiasOverride())) {
        const uint64_t mut_ep = DrsHeap::TableMutationEpoch();
        const size_t cnt = ds.drs_scaled_images.size();
        uint64_t xh = 0;
        uint64_t sh = 0;
        for (VkImage img : ds.drs_scaled_images) {
            uint64_t v = HandleToU64(img);
            v ^= v >> 33;
            v *= 0xff51afd7ed558ccdull;
            v ^= v >> 33;
            xh ^= v;
            sh += v;
        }
        if (ds.heap_sync_mut_epoch == mut_ep && ds.heap_sync_img_count == cnt &&
            ds.heap_sync_img_xor == xh && ds.heap_sync_img_sum == sh &&
            std::fabs(ds.heap_sync_sx - sx) <= 1e-4f &&
            std::fabs(ds.heap_sync_sy - sy) <= 1e-4f) {
            return;
        }
        ds.heap_sync_mut_epoch = mut_ep;
        ds.heap_sync_img_count = cnt;
        ds.heap_sync_img_xor = xh;
        ds.heap_sync_img_sum = sh;
        ds.heap_sync_sx = sx;
        ds.heap_sync_sy = sy;
    }
    if (DiagnosticsInterval() > 0) {
        // Diagnostics: a DRS target larger than the frame's scene extent (e.g. display-sized) is
        // suspicious — anything sampling it gets the DRS UV scale.
        static std::mutex logged_mutex;
        static std::unordered_set<VkImage> logged;
        for (VkImage img : ds.drs_scaled_images) {
            const auto it = state.images.find(img);
            if (it == state.images.end()) {
                continue;
            }
            const uint32_t scene_w = ds.scene_display_w_in_frame;
            const uint32_t scene_h = ds.scene_display_h_in_frame;
            if (scene_w != 0 && (it->second.width > scene_w || it->second.height > scene_h)) {
                std::scoped_lock lg{logged_mutex};
                if (logged.insert(img).second) {
                    Log("bine-shader-mods: drs_viewport: suspicious DRS target img=%05llx %ux%u fmt=%d "
                        "scene=%ux%u frame=%llu\n",
                        static_cast<unsigned long long>((HandleToU64(img) >> 4) & 0xfffffu),
                        it->second.width, it->second.height, static_cast<int>(it->second.format),
                        scene_w, scene_h, static_cast<unsigned long long>(ds.current_frame));
                }
            }
        }
    }
    if (!DrsPerf::HeapFast() &&
        ds.synced_heap_table_img_count == ds.drs_scaled_images.size() &&
        ds.synced_heap_table_rw == base.render.width &&
        ds.synced_heap_table_rh == base.render.height) {
        return;
    }
    ds.synced_heap_table_img_count = ds.drs_scaled_images.size();
    ds.synced_heap_table_rw = base.render.width;
    ds.synced_heap_table_rh = base.render.height;
    DrsHeap::NoteDrsRenderTargets(device, ds.drs_scaled_images, sx, sy);
    float mip_bias = 0.0f;
    if (DrsMipBiasEnabled() && !Verdict::Vetoed(device) && !DrsProfile::ForceOff() &&
        sx > 0.0f && sx < 1.0f) {
        mip_bias = std::log2(sx) + DrsMipBiasExtra();
    }
    if (const float ov = DrsProfile::MipBiasOverride(); !std::isnan(ov)) {
        mip_bias = ov;
    }
    DrsHeap::SetMipLodBias(device, mip_bias);
}

void ResetPassDiagCounters(CommandState& cs) {
    if (cs.pass_diag.draws == 0 && cs.pass_diag.seen_pipelines.empty() &&
        cs.pass_diag.fs_counts.empty()) {
        cs.pass_diag.first_ui_draw_idx = UINT32_MAX;
        cs.pass_diag.last_counted_pipeline = VK_NULL_HANDLE;
        cs.pass_diag.last_fs_idx = SIZE_MAX;
        return;
    }
    cs.pass_diag.draws = 0;
    cs.pass_diag.depth_test_off = 0;
    cs.pass_diag.depth_write_off = 0;
    cs.pass_diag.blend0_on = 0;
    cs.pass_diag.ui_draws = 0;
    cs.pass_diag.role_ui2d_draws = 0;
    cs.pass_diag.first_ui_draw_idx = UINT32_MAX;
    cs.pass_diag.first_ui_vs_hash = 0;
    cs.pass_diag.first_ui_fs_hash = 0;
    cs.pass_diag.first_ui_cat_id = 0;
    cs.pass_diag.last_counted_pipeline = VK_NULL_HANDLE;
    cs.pass_diag.seen_pipelines.clear();
    cs.pass_diag.fs_counts.clear();
    cs.pass_diag.last_fs_idx = SIZE_MAX;
}

void EndPassCommonLocked(VkCommandBuffer cmd, CommandState& cs) {
    ++cs.pass_pipe_cache_gen;
    cs.current_pipe_fast = nullptr;
    cs.debug_skip = false;
    if (TraceEnabled() && cs.in_pass) {
        TracePassEnd(cmd, cs);
    }
    if (cs.in_temporal_pass && cs.pass_is_3d_scene && !cs.current_pass_uniforms.empty()) {
        const bool better_pass =
            cs.last_scene_uniforms.empty() ||
            (cs.current_pass_is_mrt && !cs.best_scene_uniforms_mrt &&
             cs.current_pass_draws >= 4) ||
            (cs.current_pass_is_mrt == cs.best_scene_uniforms_mrt &&
             cs.current_pass_draws > cs.best_scene_uniforms_draws);
        if (better_pass) {
            cs.last_scene_uniforms = cs.current_pass_uniforms;
            cs.best_scene_uniforms_draws = cs.current_pass_draws;
            cs.best_scene_uniforms_mrt = cs.current_pass_is_mrt;
        }
    }
    if (cs.in_temporal_pass && cs.pass_is_3d_scene && !cs.current_pass_pending_heap_ubos.empty()) {
        const bool better_heap_pass =
            cs.pending_heap_ubos.empty() ||
            (cs.current_pass_is_mrt && !cs.pending_heap_ubos_mrt &&
             cs.current_pass_draws >= 4) ||
            (cs.current_pass_is_mrt == cs.pending_heap_ubos_mrt &&
             cs.current_pass_draws > cs.pending_heap_ubos_draws);
        if (better_heap_pass) {
            cs.pending_heap_ubos = cs.current_pass_pending_heap_ubos;
            cs.pending_heap_ubos_draws = cs.current_pass_draws;
            cs.pending_heap_ubos_mrt = cs.current_pass_is_mrt;
        }
    }
    if (cs.in_temporal_pass && !cs.current_pass_motion_candidates.empty()) {
        const uint32_t pass_draws = std::max(cs.pass_diag.draws, cs.current_pass_draws);
        if (pass_draws > 0) {
            for (MotionCandidate& mc : cs.current_pass_motion_candidates) {
                mc.draws = pass_draws;
                if (mc.attachment_index < 32u) {
                    const uint32_t bit = 1u << mc.attachment_index;
                    mc.mrt_is_velocity = (cs.current_pass_mrt_vel_mask & bit) != 0;
                    mc.mrt_is_normal = (cs.current_pass_mrt_norm_mask & bit) != 0;
                    mc.mrt_is_color = (cs.current_pass_mrt_col_mask & bit) != 0;
                }
                cs.motion_candidates.push_back(mc);
            }
        }
    }
    if (cs.in_temporal_pass && cs.current_pass_mrt_norm_mask != 0 &&
        !cs.current_pass_color_targets.empty()) {
        for (uint32_t att_i = 0; att_i < cs.current_pass_color_targets.size() && att_i < 32u;
             ++att_i) {
            if ((cs.current_pass_mrt_norm_mask & (1u << att_i)) != 0 &&
                cs.current_pass_color_targets[att_i].image != VK_NULL_HANDLE &&
                cs.current_pass_color_targets[att_i].view != VK_NULL_HANDLE) {
                cs.last_drs_normals = cs.current_pass_color_targets[att_i];
                break;
            }
        }
    }
    if (cs.in_temporal_pass && cs.current_pass_depth.image != VK_NULL_HANDLE &&
        cs.current_pass_depth_writes > 0) {
        bool merged = false;
        for (DepthCandidate& dc : cs.drs_depth_candidates) {
            if (dc.image.image == cs.current_pass_depth.image) {
                dc.depth_writes += cs.current_pass_depth_writes;
                if (cs.current_pass_depth.view != VK_NULL_HANDLE) {
                    dc.image = cs.current_pass_depth;
                }
                merged = true;
                break;
            }
        }
        if (!merged) {
            DepthCandidate dc;
            dc.image = cs.current_pass_depth;
            dc.depth_writes = cs.current_pass_depth_writes;
            cs.drs_depth_candidates.push_back(dc);
        }
    }
    cs.current_pass_depth = Frames::FrameImage{};
    cs.current_pass_depth_eligible = false;
    cs.current_pass_depth_writes = 0;
    if (cs.in_temporal_pass && cs.current_pass_scene_color_writes > 0) {
        cs.scene_color_writes += cs.current_pass_scene_color_writes;
    }
    cs.current_pass_scene_color_writes = 0;
    cs.current_pass_motion_candidates.clear();
    cs.current_pass_color_targets.clear();
    cs.current_pass_mrt_vel_mask = 0;
    cs.current_pass_mrt_norm_mask = 0;
    cs.current_pass_mrt_col_mask = 0;
    cs.in_pass = false;
    cs.in_drs_pass = false;
    cs.in_temporal_pass = false;
    cs.pass_is_native_aa = false;
    cs.pass_is_3d_scene = false;
    cs.graphics_bound_outside_pass = false;
    cs.current_pass_attachments.clear();
    cs.in_dynamic_rendering = false;
    cs.rendering_is_khr = false;
    cs.has_saved_rendering_info = false;
    cs.saved_color_attachments_count = 0;
    cs.saved_color_attachments.clear();
    cs.saved_has_depth_attachment = false;
    cs.saved_has_stencil_attachment = false;
    cs.current_pass_uniforms.clear();
    cs.current_pass_pending_heap_ubos.clear();
    cs.current_pass_draws = 0;
    cs.current_pass_is_mrt = false;
    ResetPassDiagCounters(cs);
    cs.has_samplable_drs_images = !cs.drs_scaled_images.empty() || cs.ds_had_drs_scene_cached;
    cs.attempted_pass_uniforms_pipe = VK_NULL_HANDLE;
    cs.last_probed_push_seq = UINT64_MAX;
    cs.last_probed_pipe = VK_NULL_HANDLE;
    ++cs.descriptor_generation;
    cs.mask_cache_valid = false;
    cs.cached_pass_scales_ready = false;
    cs.cached_pass_jitter_ready = false;
    cs.cached_pass_modes_ready = false;
    RecomputeDrawFastState(cs);
}

} // namespace BineShaderMods::DrsViewport
