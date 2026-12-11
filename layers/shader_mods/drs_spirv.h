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

struct HeapPatchedBinding {
    uint32_t orig_set = 0;
    uint32_t orig_binding = 0;
    uint32_t synth_set = 0;
    uint32_t synth_binding = 0;
};

struct HeapRewriteResult {
    std::vector<uint32_t> words;
    std::vector<HeapPatchedBinding> patched_bindings;
    uint32_t patched_samples = 0;
    uint32_t patched_queries = 0;
    bool modified = false;
};

/// Rewrites a fragment or compute SPIR-V module (`code`, `size_bytes`) for heap-mode DRS:
/// for each eligible sampled 2D image binding (optionally restricted to `eligible_bindings`),
/// adds a synthetic std140 uniform block variable at `(synth_set, synth_binding_base + i)` of
/// `descriptor_words` uint32 words, computes its FNV-1a hash at function entry, and scans the
/// DRS descriptor table at `table_bda` via `PhysicalStorageBuffer` to obtain the runtime `vec2`
/// scale (falling back to `(1.0, 1.0)` if not found).
/// When `mip_bias_bda != 0` (fragment shaders only), also adds `Bias` from `mip_bias_bda` to
/// implicit-LOD `OpImageSample*` calls on non-depth/non-MS textures, skipping DRS render targets
/// (`scale < 1.0`).
HeapRewriteResult RewriteHeapTable(const uint32_t* code, size_t size_bytes, uint64_t table_bda,
                                   uint32_t descriptor_words, uint32_t synth_set,
                                   uint32_t synth_binding_base = 0,
                                   const std::vector<uint64_t>* eligible_bindings = nullptr,
                                   bool frag_coord_is_render_space = true,
                                   bool scalarize_subgroup = false,
                                   bool use_hash64 = true,
                                   uint64_t mip_bias_bda = 0,
                                   const std::vector<uint64_t>* surface_uv_bindings = nullptr);

struct FragMipBiasRewriteResult {
    std::vector<uint32_t> words;
    uint32_t patched_samples = 0;
    bool modified = false;
};

/// Standalone fragment-shader mip-LOD bias rewriter for 3D scene shaders that have no eligible
/// 2D bindings for `RewriteHeapTable` (e.g. only 2DArray/Cube/3D textures). Loads `float` bias
/// from `mip_bias_bda` via `PhysicalStorageBuffer` and adds `Bias` to implicit-LOD samples.
FragMipBiasRewriteResult RewriteFragMipBias(
    const uint32_t* code, size_t size_bytes, uint64_t mip_bias_bda,
    const std::vector<uint64_t>* surface_uv_bindings = nullptr);

struct VertexJitterRewriteResult {
    std::vector<uint32_t> words;
    bool modified = false;
    bool skipped_existing_push_overlap = false;
};

/// Rewrites a pre-rasterization SPIR-V module (Vertex, TessellationEvaluation, or Geometry) to
/// apply `Position.xy += jitter_ndc.xy * Position.w` from `PushConstant` byte offset
/// `push_offset` (default 248, 8 bytes = vec2) before every `OpReturn` in the entry point
/// (Vertex/TessEval) or before every `OpEmitVertex`/`OpEmitStreamVertex` (Geometry).
VertexJitterRewriteResult RewritePreRastPositionJitter(const uint32_t* code, size_t size_bytes,
                                                       uint32_t push_offset = 248);

struct FragTransparentMaskRewriteResult {
    std::vector<uint32_t> words;
    bool modified = false;
};

/// Rewrites a Fragment SPIR-V module to record `1` bit per pixel into a `uint32_t` bitmask at
/// `mask_bda` (using `uint32_t` pixel stride read from `stride_bda`) before every `OpReturn` in
/// the fragment entry point. Requires `PhysicalStorageBuffer` and `fragmentStoresAndAtomics`.
FragTransparentMaskRewriteResult RewriteFragTransparentMask(const uint32_t* code,
                                                            size_t size_bytes, uint64_t mask_bda,
                                                            uint64_t stride_bda);

/// How the value written to the reactive target is derived from the fragment's colour output.
/// Selects the contribution of each surviving fragment to the reactive mask.
enum class ReactiveValueMode : uint32_t {
    kAlpha = 0,          ///< Standard alpha blend: write the source alpha.
    kLuminance = 1,      ///< Additive blend: write the source luminance (the added energy).
    kAlphaLuminance = 2, ///< `SRC_ALPHA / ONE`: write `alpha * luminance`.
    kMaxAlphaLuma = 3,   ///< Unknown blend: `max(alpha, luminance)`.
    kConstant = 4,       ///< Opaque deformation without a usable motion vector.
};

/// Rewrites a Fragment SPIR-V module to write `max(value, existing)` per pixel (a `uint32_t` per
/// pixel, later unpacked to R8_UNORM) into the buffer at `value_bda` before every `OpReturn` in
/// the fragment entry point. `stride_bda` points at the two words written by
/// `SetObjectMvInfo` (`render_w`, `render_h | y_flipped << 31`). Requires
/// `PhysicalStorageBuffer`, `fragmentStoresAndAtomics` and `shaderInt64`.
FragTransparentMaskRewriteResult RewriteFragReactiveMask(const uint32_t* code, size_t size_bytes,
                                                         uint64_t value_bda, uint64_t stride_bda,
                                                         ReactiveValueMode mode,
                                                         uint32_t max_pixels, float weight = 1.0f);

struct PreRastObjectMvRewriteResult {
    std::vector<uint32_t> words;
    uint32_t loc_cur_clip = 0;
    uint32_t loc_prev_clip = 0;
    bool modified = false;
};

/// Rewrites a Vertex SPIR-V module to compute unjittered `cur_clip` (`gl_Position`) and
/// `prev_clip = M_prev * inverse(M_cur) * cur_clip` from the UBO at `(ubo_set, ubo_binding)` at
/// `cur_byte_offset` and `prev_byte_offset`, exporting them at `loc_cur_clip` and `loc_prev_clip`.
PreRastObjectMvRewriteResult RewritePreRastObjectMv(const uint32_t* code, size_t size_bytes,
                                                    uint32_t ubo_set, uint32_t ubo_binding,
                                                    uint32_t cur_byte_offset,
                                                    uint32_t prev_byte_offset, bool transposed);

/// Rewrites a 3D Vertex SPIR-V module whose UBO `(ubo_set, ubo_binding)` holds only the
/// current-frame matrix / bone palette (no in-UBO previous-frame copy) to look up the
/// CPU-recorded previous-frame 4x4 matrix (and optional bone palette) from a BDA hash-ring table
/// at `kinematic_table_bda` (keyed by the 64-bit FNV-1a hash of the 16 words at `cur_byte_offset`),
/// exporting `loc_cur_clip` and `loc_prev_clip` for `RewriteFragObjectMv`.
PreRastObjectMvRewriteResult RewritePreRastKinematicHistoryMv(
    const uint32_t* code, size_t size_bytes, uint32_t ubo_set, uint32_t ubo_binding,
    uint32_t cur_byte_offset, bool transposed, uint64_t kinematic_table_bda,
    bool has_bone_palette = false, uint32_t bone_set = 0, uint32_t bone_binding = 0,
    uint32_t bone_byte_offset = 0, uint32_t bone_stride = 64,
    bool require_bone_motion = false);

struct FragObjectMvRewriteResult {
    std::vector<uint32_t> words;
    bool modified = false;
};

/// Rewrites a Fragment SPIR-V module to read `loc_cur_clip` / `loc_prev_clip`, compute
/// `(cur_ndc - prev_ndc) * 0.5 * vec2(render_w, y_sign * render_h)` packed as `packHalf2x16`,
/// and store it into `obj_mv_bda + idx * 4` (with `render_w` at `info_bda + 8` and
/// `(render_h | (y_flipped << 31))` at `info_bda + 12`) before every `OpReturn`.
FragObjectMvRewriteResult RewriteFragObjectMv(const uint32_t* code, size_t size_bytes,
                                              uint32_t loc_cur_clip, uint32_t loc_prev_clip,
                                              uint64_t obj_mv_bda, uint64_t info_bda,
                                              uint32_t max_pixels);

} // namespace BineShaderMods::DrsSpirv
