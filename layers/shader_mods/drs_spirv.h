// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: modular SPIR-V rewriter for `scale_mode=drs_viewport`.
//
// When a pre-UI 3D or post-FX pass renders into the top-left (0..render_w, 0..render_h) subregion
// of a physical (display_w x display_h) VkImage, downstream pre-UI fragment and compute shaders
// that sample the 2D scene buffer with normalized UV coordinates (`OpImageSampleImplicitLod`,
// `OpImageSampleExplicitLod`, `OpImageGather`, `OpImageSampleProj*`) must map UV in [0, 1] into
// the active subregion [0, scale_x] x [0, scale_y]. Integer texel fetches (`OpImageFetch`,
// `OpImageRead`, `OpImageWrite`) and `gl_FragCoord` already address (0..render_w, 0..render_h)
// directly and are left untouched; `OpImageQuerySize` / `OpImageQuerySizeLod` on eligible 2D
// images are scaled by (scale_x, scale_y) so shaders deriving UVs or bounds from `textureSize` /
// `imageSize` see the active DRS extent. Non-2D images (3D LUTs, cubemaps, 1D, buffers) and
// depth-comparison shadow samplers (`Depth=1` / `OpImageSample*Dref*`) are never modified.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace BineShaderMods::DrsSpirv {

struct RewriteResult {
    std::vector<uint32_t> words;
    uint32_t patched_samples = 0;
    uint32_t patched_queries = 0;
    bool modified = false;
};

/// Rewrites a fragment or compute SPIR-V module (`code`, `size_bytes`) for DRS subregion sampling
/// with scale factors (`scale_x`, `scale_y`) in (0, 1]. Returns `modified = false` (and empty
/// `words`) when the module is not a fragment/compute shader, has no eligible 2D image operations,
/// or `scale_x == 1 && scale_y == 1`.
///
/// `drs_bindings` names the descriptor bindings that actually hold DRS-compressed render targets,
/// as `(uint64_t(set) << 32) | binding`. Only samples and size queries of those bindings are
/// rewritten: material textures, alpha masks and LUTs in the same shader keep their UVs. A
/// nullptr means "every eligible 2D image" (the conservative fallback for descriptor systems
/// whose bindings cannot be attributed).
///
/// `frag_coord_is_render_space` says whether the pass renders through the compressed viewport.
/// Inside such a pass a gl_FragCoord-derived coordinate already covers [0, scale], so scaling it
/// again would sample outside the subregion. A pass that reads a DRS image without being
/// compressed itself addresses the full display extent with gl_FragCoord, and its coordinate does
/// need the scale factor.
RewriteResult Rewrite(const uint32_t* code, size_t size_bytes, float scale_x, float scale_y,
                      const std::vector<uint64_t>* drs_bindings,
                      bool frag_coord_is_render_space = true);

RewriteResult Rewrite(const uint32_t* code, size_t size_bytes, float scale_x, float scale_y);

} // namespace BineShaderMods::DrsSpirv
