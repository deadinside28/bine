// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: extent predicate shared by `scale_mode=drs_viewport` pass selection and its
// unit test. Header-only so the offline test can link it without the Vulkan layer.
//
// A graphics pass target is the full 3D scene when it is the display extent, when it is a
// letterboxed/pillarboxed scene target sharing one display dimension (1920x1080 inside a
// 2560x1080 swapchain), or when it is a scene-sized internal render target that the game itself
// upscales later (Metaphor renders 1280x720 inside a 1920x1080 window). UI needs its own
// resolution, so the caller additionally vetoes passes on the UI boundary.

#pragma once

#include <cstdint>

namespace BineShaderMods::DrsViewport {

/// Whether `target_w x target_h` is the pre-UI 3D scene (or post-FX) target for a display of
/// `display_w x display_h`. `scene_w x scene_h` is the extent of an earlier accepted scene pass
/// (0 when none was recorded yet). `has_depth_or_hdr` marks colour targets that can only be a 3D
/// scene; `allow_scene_size` enables the internal-resolution branch for passes that carry a depth
/// attachment (a colour-only post-FX pass at 1280x720 must not bootstrap the scene extent).
inline bool IsFullSceneTargetExtent(uint32_t target_w, uint32_t target_h, uint32_t display_w,
                                    uint32_t display_h, uint32_t scene_w, uint32_t scene_h,
                                    bool has_depth_or_hdr, bool allow_scene_size) {
    if (target_w == 0 || target_h == 0 || display_w == 0 || display_h == 0) {
        return false;
    }
    // Oversized buffers (e.g. 3840x2160 on a 2560x1080 swapchain) are never the display target.
    if (target_w > display_w || target_h > display_h) {
        return false;
    }
    if (target_w == display_w && target_h == display_h) {
        if (scene_w != 0 && scene_h != 0 && (scene_w != display_w || scene_h != display_h)) {
            return false;
        }
        return true;
    }
    if (scene_w != 0 && scene_h != 0 && target_w == scene_w && target_h == scene_h) {
        return true;
    }
    if (!has_depth_or_hdr) {
        return false;
    }
    // Letterboxed/pillarboxed 3D scene: a 16:9 scene target sharing one dimension with a 21:9
    // swapchain (1920x1080 inside 2560x1080).
    if (target_w >= 640 && target_h >= 360 && target_w != target_h &&
        (target_w == display_w || target_h == display_h)) {
        return true;
    }
    if (!allow_scene_size) {
        return false;
    }
    // Scene-sized internal target: the game renders 3D below the display resolution and upscales
    // it itself. Square buffers are shadow-map faces/atlases; targets below half the display in
    // either dimension are probes/low-res effects; a different aspect ratio is a shadow atlas or
    // an offscreen effect target, not the main scene (letterboxed scenes are handled above).
    if (target_w < 640 || target_h < 360 || target_w == target_h) {
        return false;
    }
    if (static_cast<uint64_t>(target_w) * 2u < display_w ||
        static_cast<uint64_t>(target_h) * 2u < display_h) {
        return false;
    }
    const uint64_t target_ratio = static_cast<uint64_t>(target_w) * display_h;
    const uint64_t display_ratio = static_cast<uint64_t>(target_h) * display_w;
    const uint64_t tolerance = static_cast<uint64_t>(display_w) * display_h / 16u;
    const uint64_t delta = target_ratio > display_ratio ? target_ratio - display_ratio
                                                        : display_ratio - target_ratio;
    return delta <= tolerance;
}

} // namespace BineShaderMods::DrsViewport
