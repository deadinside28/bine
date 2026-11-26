// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: what a shader is for. The rules are a table in shader_roles.cpp; each one
// answers "does this look like <role>, and why" with a confidence, so a catalog line never hides
// the guess behind a single label. Pipeline facts (attachment formats, depth state, blending)
// sharpen the guess: a fragment shader without colour outputs is a depth-only pass, but only a
// D32 target without colour attachments makes it a shadow pass.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "spirv_info.h"

namespace BineShaderMods {

/// What a pass looks like from the frame it is in (BINE_SHADER_FRAMES). The static facts say what a
/// shader could be; these say what it was used for: a final pass into the swapchain, a full-screen
/// triangle in an HDR target the size of the swapchain, a square depth-only target, three colour
/// targets, many small draws in a half-size target.
struct FrameFacts {
    bool known = false;
    bool is_dispatch = false; ///< true for compute dispatches (frame_dispatch)
    uint32_t frame = 0;
    uint32_t pass = 0;       ///< 1-based for graphics passes, 0 for compute dispatches
    uint32_t passes = 0;     ///< graphics passes in the frame
    uint32_t after_pass = 0; ///< graphics passes completed before this compute dispatch
    uint32_t dispatch_groups[3] = {0, 0, 0};
    bool swapchain_target = false;
    bool final_pass = false;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t swapchain_width = 0;
    uint32_t swapchain_height = 0;
    bool scale_known = false; ///< swapchain_width/height were known
    float scale_x = 0.0f;
    float scale_y = 0.0f;
    uint32_t scene_width = 0;  ///< resolution of the preceding colour scene pass (input size)
    uint32_t scene_height = 0;
    bool had_hdr_scene = false; ///< an earlier colour pass in this frame used an HDR format
    uint32_t color_count = 0;   ///< colour attachments of the pass
    uint32_t depth_count = 0;
    uint32_t draws = 0;          ///< draw calls in the pass (all pipelines)
    uint32_t pipeline_draws = 0; ///< draw calls using this pipeline in the pass
    uint64_t vertices = 0;
    uint64_t indices = 0;
    bool fullscreen_triangle = false; ///< this pipeline was drawn as 3 vertices without vertex buffers
    bool indexed = false;
    bool indirect = false;
};

/// The parts of a graphics pipeline the layer saw at creation (VkFormat values; 0 is undefined).
struct PipelineFacts {
    bool valid = false;
    std::vector<uint32_t> color_formats;
    uint32_t depth_format = 0;
    uint32_t stencil_format = 0;
    bool depth_test = false;
    bool depth_write = false;
    bool depth_compare_known = false;
    bool depth_known = false; ///< pDepthStencilState was there and is not overridden by dynamic state
    uint32_t depth_compare = 0; ///< VkCompareOp
    bool dynamic_depth = false;
    bool dynamic_topology = false;
    bool blend_known = false;
    bool blend_dynamic = false; ///< colour blend enable is dynamic, so blend_known is false
    bool blend_any = false;
    std::vector<bool> blend_enabled; ///< per colour attachment
    uint32_t topology = 0;           ///< VkPrimitiveTopology
    uint32_t samples = 1;
    bool fullscreen_vertex = false; ///< the pipeline's vertex stage has no per-vertex inputs
    bool has_vertex_stage = false;
    bool has_fragment_stage = false;
    bool has_compute_stage = false;
    /// Frame context (BINE_SHADER_FRAMES) for role rules; null outside a captured frame.
    const FrameFacts* frame = nullptr;
};

struct RoleVerdict {
    std::string role;
    float confidence = 0.0f;
    std::vector<std::string> reasons;
};

/// The roles `module` plays, best first, with reasons; `pipeline` may be null (offline tool, or a
/// module record written before any pipeline used it).
std::vector<RoleVerdict> Classify(const ModuleInfo& module, const PipelineFacts* pipeline);

/// A vertex stage that may draw a generated full-screen triangle: no per-vertex inputs, writes
/// Position and reads no vertex data from buffers (engines that pull vertices from storage or
/// texel buffers, like the PS4 path's v2 modules, have no vertex inputs either).
bool LooksFullscreenVertex(const ModuleInfo& module);

/// Vulkan helpers shared with the catalog's JSON writer (values are ABI constants, no calls).
bool IsDepthFormat(uint32_t format);
bool IsHdrFormat(uint32_t format);
std::string FormatName(uint32_t format);
std::string CompareOpName(uint32_t op);
std::string TopologyName(uint32_t topology);
std::string LoadOpName(uint32_t op);
std::string StoreOpName(uint32_t op);

} // namespace BineShaderMods
