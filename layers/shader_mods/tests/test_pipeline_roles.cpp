// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// Pipeline facts change a module's role: the same fragment shader is a shadow pass in a D32-only
// pipeline, and a G-buffer in an HDR one. The offline tool has no pipelines, so this checks the
// refinement the layer applies (shader_roles.h) directly.

#include <cstdio>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "shader_roles.h"

using namespace BineShaderMods;

namespace {

bool Has(const std::vector<RoleVerdict>& roles, const char* name, float at_least) {
    for (const RoleVerdict& verdict : roles) {
        if (verdict.role == name && verdict.confidence >= at_least) {
            return true;
        }
    }
    return false;
}

int Fail(const char* what) {
    std::fprintf(stderr, "test_pipeline_roles: FAIL: %s\n", what);
    return 1;
}

Descriptor MakeSampled2D(uint32_t binding, uint32_t reads) {
    Descriptor d;
    d.set = 0;
    d.binding = binding;
    d.kind = DescriptorKind::SampledImage;
    d.dim = "2d";
    d.reads = reads;
    return d;
}

Descriptor MakeStorage2D(uint32_t binding, const char* format, uint32_t writes) {
    Descriptor d;
    d.set = 0;
    d.binding = binding;
    d.kind = DescriptorKind::StorageImage;
    d.dim = "2d";
    d.image_format = format;
    d.writes = writes;
    return d;
}

ShaderIo MakeIo(int32_t location, const char* type) {
    ShaderIo io;
    io.location = location;
    io.type = type;
    io.width = 32;
    return io;
}

} // namespace

int main() {
    ModuleInfo fragment;
    fragment.stage = Stage::Fragment;
    fragment.entry = "main";
    fragment.color_outputs = 0;
    fragment.frag_depth = true;

    PipelineFacts shadow;
    shadow.valid = true;
    shadow.depth_format = VK_FORMAT_D32_SFLOAT;
    shadow.depth_known = true;
    shadow.depth_test = true;
    shadow.depth_write = true;
    std::vector<RoleVerdict> roles = Classify(fragment, &shadow);
    if (!Has(roles, "shadow", 0.9f)) {
        return Fail("D32 without colour attachments is not a shadow role");
    }
    if (!Has(roles, "depth_only", 0.8f)) {
        return Fail("a fragment shader without colour outputs is not depth_only");
    }

    ModuleInfo gbuffer = fragment;
    gbuffer.color_outputs = 3;
    gbuffer.frag_depth = false;
    PipelineFacts hdr;
    hdr.valid = true;
    hdr.color_formats = {VK_FORMAT_R16G16B16A16_SFLOAT};
    hdr.depth_format = VK_FORMAT_D32_SFLOAT;
    hdr.depth_test = true;
    hdr.depth_write = false;
    roles = Classify(gbuffer, &hdr);
    if (!Has(roles, "gbuffer", 0.9f)) {
        return Fail("3 colour outputs are not a gbuffer");
    }
    if (!Has(roles, "hdr_scene", 0.6f)) {
        return Fail("RGBA16F is not an HDR scene");
    }

    ModuleInfo ui = fragment;
    ui.color_outputs = 1;
    ui.frag_depth = false;
    ui.regular_inputs = 2;
    PipelineFacts blended;
    blended.valid = true;
    blended.color_formats = {VK_FORMAT_R8G8B8A8_UNORM};
    blended.blend_known = true;
    blended.blend_any = true;
    blended.depth_known = true;
    blended.depth_test = false;
    blended.depth_write = false;
    roles = Classify(ui, &blended);
    if (!Has(roles, "ui_2d", 0.7f)) {
        return Fail("a single blended depth-less target is not ui_2d");
    }

    // Frame context (BINE_SHADER_FRAMES): the same facts, sharpened by where the pass sits.
    FrameFacts square;
    square.known = true;
    square.pass = 1;
    square.passes = 3;
    square.color_count = 0;
    square.depth_count = 1;
    square.width = 1024;
    square.height = 1024;
    square.swapchain_width = 1920;
    square.swapchain_height = 1080;
    square.scale_known = true;
    shadow.frame = &square;
    roles = Classify(fragment, &shadow);
    if (!Has(roles, "shadow", 0.92f)) {
        return Fail("a square depth-only pass in a frame is not a strong shadow role");
    }

    FrameFacts gbuffer_frame;
    gbuffer_frame.known = true;
    gbuffer_frame.pass = 2;
    gbuffer_frame.passes = 3;
    gbuffer_frame.color_count = 3;
    gbuffer_frame.width = 960;
    gbuffer_frame.height = 540;
    gbuffer_frame.swapchain_width = 1920;
    gbuffer_frame.swapchain_height = 1080;
    gbuffer_frame.scale_known = true;
    gbuffer_frame.scale_x = 0.5f;
    gbuffer_frame.scale_y = 0.5f;
    gbuffer_frame.draws = 1;
    hdr.frame = &gbuffer_frame;
    roles = Classify(gbuffer, &hdr);
    if (!Has(roles, "gbuffer", 0.9f)) {
        return Fail("a frame pass with 3 colour targets is not a gbuffer");
    }

    ModuleInfo tonemap = fragment;
    tonemap.color_outputs = 1;
    tonemap.frag_depth = false;
    tonemap.ops.exp_log = 1;
    FrameFacts tonemap_frame;
    tonemap_frame.known = true;
    tonemap_frame.pass = 3;
    tonemap_frame.passes = 3;
    tonemap_frame.swapchain_target = true;
    tonemap_frame.final_pass = true;
    tonemap_frame.color_count = 1;
    tonemap_frame.width = 1920;
    tonemap_frame.height = 1080;
    tonemap_frame.swapchain_width = 1920;
    tonemap_frame.swapchain_height = 1080;
    tonemap_frame.scale_known = true;
    tonemap_frame.scale_x = 1.0f;
    tonemap_frame.scale_y = 1.0f;
    tonemap_frame.draws = 1;
    tonemap_frame.fullscreen_triangle = true;
    PipelineFacts tonemap_pipeline;
    tonemap_pipeline.valid = true;
    tonemap_pipeline.color_formats = {VK_FORMAT_R16G16B16A16_SFLOAT};
    tonemap_pipeline.frame = &tonemap_frame;
    roles = Classify(tonemap, &tonemap_pipeline);
    if (!Has(roles, "tonemap", 0.85f)) {
        return Fail("a full-screen HDR triangle at swapchain size is not a frame tonemap");
    }

    FrameFacts final_frame;
    final_frame.known = true;
    final_frame.pass = 3;
    final_frame.passes = 3;
    final_frame.swapchain_target = true;
    final_frame.final_pass = true;
    final_frame.color_count = 1;
    final_frame.width = 1920;
    final_frame.height = 1080;
    final_frame.swapchain_width = 1920;
    final_frame.swapchain_height = 1080;
    final_frame.scale_known = true;
    final_frame.scale_x = 1.0f;
    final_frame.scale_y = 1.0f;
    final_frame.draws = 32;
    blended.frame = &final_frame;
    roles = Classify(ui, &blended);
    if (!Has(roles, "ui_2d", 0.8f)) {
        return Fail("many draws in the final swapchain pass are not a strong ui_2d");
    }

    FrameFacts half;
    half.known = true;
    half.pass = 2;
    half.passes = 3;
    half.color_count = 1;
    half.width = 960;
    half.height = 540;
    half.swapchain_width = 1920;
    half.swapchain_height = 1080;
    half.scale_known = true;
    half.scale_x = 0.5f;
    half.scale_y = 0.5f;
    half.draws = 32;
    PipelineFacts effect;
    effect.valid = true;
    effect.color_formats = {VK_FORMAT_R16G16B16A16_SFLOAT};
    effect.frame = &half;
    roles = Classify(ui, &effect);
    if (!Has(roles, "particles", 0.6f)) {
        return Fail("many draws in a half-size target are not a frame particles role");
    }

    // Temporal compute upscaler vs same-res TAA resolved via FrameFacts resolution deltas.
    ModuleInfo temporal_cs;
    temporal_cs.stage = Stage::Compute;
    temporal_cs.entry = "main";
    temporal_cs.local_size[0] = 8;
    temporal_cs.local_size[1] = 8;
    temporal_cs.local_size[2] = 1;
    temporal_cs.push_bytes = 32;
    temporal_cs.descriptors = {
        MakeSampled2D(0, 5),
        MakeSampled2D(1, 1),
        MakeSampled2D(2, 1),
        MakeSampled2D(3, 1),
        MakeStorage2D(4, "rgba16f", 1),
        MakeStorage2D(5, "rgba16f", 1),
    };
    temporal_cs.ops.samples = 8;
    temporal_cs.ops.fetches = 6;
    temporal_cs.ops.clamps = 8;
    temporal_cs.ops.image_writes = 2;

    FrameFacts upscale_dispatch;
    upscale_dispatch.known = true;
    upscale_dispatch.is_dispatch = true;
    upscale_dispatch.passes = 3;
    upscale_dispatch.after_pass = 1;
    upscale_dispatch.scene_width = 960;
    upscale_dispatch.scene_height = 540;
    upscale_dispatch.width = 1920;
    upscale_dispatch.height = 1080;
    upscale_dispatch.swapchain_width = 1920;
    upscale_dispatch.swapchain_height = 1080;
    upscale_dispatch.scale_known = true;
    upscale_dispatch.scale_x = 1.0f;
    upscale_dispatch.scale_y = 1.0f;
    PipelineFacts up_pipe;
    up_pipe.valid = true;
    up_pipe.frame = &upscale_dispatch;
    roles = Classify(temporal_cs, &up_pipe);
    if (!Has(roles, "compute_upscaler", 0.85f)) {
        return Fail("960x540 -> 1920x1080 temporal compute dispatch is not compute_upscaler >= 0.85");
    }

    FrameFacts taa_dispatch = upscale_dispatch;
    taa_dispatch.scene_width = 1920;
    taa_dispatch.scene_height = 1080;
    PipelineFacts taa_pipe;
    taa_pipe.valid = true;
    taa_pipe.frame = &taa_dispatch;
    roles = Classify(temporal_cs, &taa_pipe);
    if (!Has(roles, "taa", 0.85f)) {
        return Fail("same-res temporal compute dispatch is not taa >= 0.85");
    }
    if (Has(roles, "compute_upscaler", 0.80f)) {
        return Fail("same-res temporal compute dispatch must not boost compute_upscaler >= 0.80");
    }

    // Rational (no Pow/Exp/Log) HDR scene -> SDR fullscreen tonemap.
    ModuleInfo rational_tm = fragment;
    rational_tm.color_outputs = 1;
    rational_tm.frag_depth = false;
    rational_tm.regular_inputs = 1;
    rational_tm.inputs = {MakeIo(0, "vec2")};
    rational_tm.descriptors = {MakeSampled2D(0, 1)};
    rational_tm.ops.samples = 1;
    rational_tm.ops.exp_log = 0;
    rational_tm.ops.loops = 0;
    FrameFacts rational_frame;
    rational_frame.known = true;
    rational_frame.pass = 2;
    rational_frame.passes = 3;
    rational_frame.color_count = 1;
    rational_frame.fullscreen_triangle = true;
    rational_frame.had_hdr_scene = true;
    rational_frame.scene_width = 1920;
    rational_frame.scene_height = 1080;
    rational_frame.width = 1920;
    rational_frame.height = 1080;
    rational_frame.swapchain_width = 1920;
    rational_frame.swapchain_height = 1080;
    rational_frame.scale_known = true;
    rational_frame.scale_x = 1.0f;
    rational_frame.scale_y = 1.0f;
    PipelineFacts tm_pipe;
    tm_pipe.valid = true;
    tm_pipe.fullscreen_vertex = true;
    tm_pipe.color_formats = {VK_FORMAT_B8G8R8A8_SRGB};
    tm_pipe.blend_known = true;
    tm_pipe.blend_any = false;
    tm_pipe.depth_known = true;
    tm_pipe.depth_test = false;
    tm_pipe.depth_write = false;
    tm_pipe.frame = &rational_frame;
    roles = Classify(rational_tm, &tm_pipe);
    if (!Has(roles, "tonemap", 0.80f)) {
        return Fail("HDR scene -> SDR fullscreen pass without Pow/Exp/Log is not tonemap >= 0.80");
    }

    // Late blended 2D UI batch.
    ModuleInfo ui_fs = fragment;
    ui_fs.color_outputs = 1;
    ui_fs.frag_depth = false;
    ui_fs.regular_inputs = 2;
    ui_fs.inputs = {MakeIo(0, "vec2"), MakeIo(1, "vec4")};
    ui_fs.descriptors = {MakeSampled2D(0, 1)};
    ui_fs.ops.samples = 1;
    FrameFacts ui_frame = final_frame;
    ui_frame.draws = 12;
    ui_frame.pipeline_draws = 12;
    ui_frame.fullscreen_triangle = false;
    PipelineFacts ui_pipe = blended;
    ui_pipe.fullscreen_vertex = false;
    ui_pipe.color_formats = {VK_FORMAT_B8G8R8A8_UNORM};
    ui_pipe.frame = &ui_frame;
    roles = Classify(ui_fs, &ui_pipe);
    if (!Has(roles, "ui_2d", 0.85f)) {
        return Fail("late blended 2D quad batch is not ui_2d >= 0.85");
    }

    // A denoiser with many auxiliary inputs and a neighbourhood kernel must keep the denoiser
    // role even where a frame-level upscaler/TAA rule would otherwise claim the pass. This pins
    // the DenoiserKernel exclusion added for ML denoisers (DLSS-RR/NRD shape).
    ModuleInfo denoiser_cs;
    denoiser_cs.stage = Stage::Compute;
    denoiser_cs.entry = "main";
    denoiser_cs.local_size[0] = 8;
    denoiser_cs.local_size[1] = 8;
    denoiser_cs.local_size[2] = 1;
    denoiser_cs.descriptors = {
        MakeSampled2D(0, 4), MakeSampled2D(1, 4), MakeSampled2D(2, 4), MakeSampled2D(3, 4),
        MakeSampled2D(4, 4), MakeSampled2D(5, 4), MakeStorage2D(6, "rgba16f", 1),
        MakeStorage2D(7, "rgba16f", 1),
    };
    denoiser_cs.ops.samples = 30;
    denoiser_cs.ops.clamps = 8;
    denoiser_cs.ops.branches = 7;
    denoiser_cs.ops.loops = 2;
    denoiser_cs.ops.image_writes = 2;
    roles = Classify(denoiser_cs, &up_pipe);
    if (!Has(roles, "denoiser", 0.85f)) {
        return Fail("many-input compute denoiser is not denoiser >= 0.85");
    }
    if (Has(roles, "compute_upscaler", 0.80f)) {
        return Fail("many-input compute denoiser is still reported as compute_upscaler");
    }
    roles = Classify(denoiser_cs, &taa_pipe);
    if (!Has(roles, "denoiser", 0.85f)) {
        return Fail("same-res many-input compute denoiser is not denoiser >= 0.85");
    }
    if (Has(roles, "taa", 0.80f)) {
        return Fail("many-input compute denoiser is still reported as taa");
    }

    // The same denoiser shape with a single storage output. The old inline guard in
    // RuleComputeUpscaler only excluded >= 2 storage images, so this case exercises the
    // DenoiserKernel exclusion itself: without it the pass would be called a temporal upscaler.
    ModuleInfo denoiser_one_out = denoiser_cs;
    denoiser_one_out.descriptors.pop_back();
    denoiser_one_out.ops.image_writes = 1;
    roles = Classify(denoiser_one_out, &up_pipe);
    if (!Has(roles, "denoiser", 0.85f)) {
        return Fail("single-output compute denoiser is not denoiser >= 0.85");
    }
    // 0.60, not 0.80: without the static guard RuleComputeUpscaler alone would still report a
    // 0.75 "strong kernel" upscaler, and only the frame-level rule would push it to 0.90.
    if (Has(roles, "compute_upscaler", 0.60f)) {
        return Fail("single-output compute denoiser is still reported as compute_upscaler");
    }
    roles = Classify(denoiser_one_out, &taa_pipe);
    if (!Has(roles, "denoiser", 0.85f)) {
        return Fail("same-res single-output compute denoiser is not denoiser >= 0.85");
    }
    if (Has(roles, "taa", 0.80f)) {
        return Fail("single-output compute denoiser is still reported as taa");
    }

    // The fragment form with a shadow sampler: six 2D inputs plus sampler2DShadow, a 4-tap
    // bilateral filter and history refinement. The shadow sampler must not hide it from the
    // denoiser rule nor turn it into TAA.
    ModuleInfo denoiser_fs;
    denoiser_fs.stage = Stage::Fragment;
    denoiser_fs.entry = "main";
    denoiser_fs.color_outputs = 1;
    denoiser_fs.frag_coord = true;
    denoiser_fs.descriptors = {
        MakeSampled2D(0, 1), MakeSampled2D(1, 1), MakeSampled2D(2, 1),
        MakeSampled2D(3, 1), MakeSampled2D(4, 1), MakeSampled2D(5, 1),
    };
    Descriptor shadow_sampler = MakeSampled2D(6, 1);
    shadow_sampler.depth = true;
    denoiser_fs.descriptors.push_back(shadow_sampler);
    denoiser_fs.ops.samples = 25;
    denoiser_fs.ops.clamps = 8;
    denoiser_fs.ops.branches = 3;
    denoiser_fs.ops.loops = 1;
    PipelineFacts denoiser_pipe;
    denoiser_pipe.valid = true;
    denoiser_pipe.fullscreen_vertex = true;
    denoiser_pipe.color_formats = {VK_FORMAT_R16G16B16A16_SFLOAT};
    denoiser_pipe.blend_known = true;
    denoiser_pipe.blend_any = false;
    denoiser_pipe.depth_known = true;
    denoiser_pipe.depth_test = false;
    denoiser_pipe.depth_write = false;
    roles = Classify(denoiser_fs, &denoiser_pipe);
    if (!Has(roles, "denoiser", 0.85f)) {
        return Fail("full-screen fragment denoiser with a shadow sampler is not denoiser >= 0.85");
    }
    if (Has(roles, "taa", 0.60f)) {
        return Fail("full-screen fragment denoiser is still reported as taa");
    }

    // Bindless compute denoiser (vkd3d-proton DXR 1.1 descriptor heap): 2D, 3D and cube
    // runtime_array sampled images share (set=1, binding=1). The unused 3D/cube heap views must
    // not disqualify the 2D denoiser kernel, both when 5+ 2D views are present and when all 2D
    // reads go through one bindless 2D runtime_array.
    auto make_bindless_sampled = [](uint32_t set, uint32_t binding, const char* dim,
                                    uint32_t reads) {
        Descriptor d;
        d.set = set;
        d.binding = binding;
        d.kind = DescriptorKind::SampledImage;
        d.dim = dim;
        d.arrayed = true;
        d.runtime_array = true;
        d.reads = reads;
        return d;
    };

    ModuleInfo bindless_multi_denoiser = denoiser_cs;
    bindless_multi_denoiser.descriptors.push_back(make_bindless_sampled(1, 1, "2d", 8));
    bindless_multi_denoiser.descriptors.push_back(make_bindless_sampled(1, 1, "3d", 0));
    bindless_multi_denoiser.descriptors.push_back(make_bindless_sampled(1, 1, "cube", 0));
    roles = Classify(bindless_multi_denoiser, &up_pipe);
    if (!Has(roles, "denoiser", 0.85f)) {
        return Fail("bindless multi-2D + 3D/cube heap compute denoiser is not denoiser >= 0.85");
    }
    if (Has(roles, "compute_upscaler", 0.60f) || Has(roles, "taa", 0.60f)) {
        return Fail("bindless multi-2D compute denoiser was misclassified as upscaler/taa");
    }

    ModuleInfo bindless_single_heap_denoiser;
    bindless_single_heap_denoiser.stage = Stage::Compute;
    bindless_single_heap_denoiser.entry = "main";
    bindless_single_heap_denoiser.local_size[0] = 8;
    bindless_single_heap_denoiser.local_size[1] = 8;
    bindless_single_heap_denoiser.local_size[2] = 1;
    bindless_single_heap_denoiser.descriptors = {
        make_bindless_sampled(1, 1, "2d", 28),
        make_bindless_sampled(1, 1, "3d", 0),
        make_bindless_sampled(1, 1, "cube", 0),
        MakeStorage2D(0, "rgba16f", 1),
    };
    bindless_single_heap_denoiser.ops.samples = 28;
    bindless_single_heap_denoiser.ops.clamps = 10;
    bindless_single_heap_denoiser.ops.branches = 8;
    bindless_single_heap_denoiser.ops.loops = 2;
    bindless_single_heap_denoiser.ops.image_writes = 1;
    roles = Classify(bindless_single_heap_denoiser, &taa_pipe);
    if (!Has(roles, "denoiser", 0.85f)) {
        return Fail("bindless shared-(1,1) runtime_array compute denoiser is not denoiser >= 0.85");
    }
    if (Has(roles, "compute_upscaler", 0.60f) || Has(roles, "taa", 0.60f)) {
        return Fail("bindless shared-(1,1) compute denoiser was misclassified as upscaler/taa");
    }

    // Pure-2D bindless compute denoiser (sampled_bindless_2d == 1, no 3D/cube descriptors in the
    // module at all, sampled_2d_reads >= 8) must also classify as denoiser >= 0.85.
    ModuleInfo bindless_pure_2d_denoiser;
    bindless_pure_2d_denoiser.stage = Stage::Compute;
    bindless_pure_2d_denoiser.entry = "main";
    bindless_pure_2d_denoiser.local_size[0] = 8;
    bindless_pure_2d_denoiser.local_size[1] = 8;
    bindless_pure_2d_denoiser.local_size[2] = 1;
    bindless_pure_2d_denoiser.descriptors = {
        make_bindless_sampled(1, 1, "2d", 10),
        MakeStorage2D(0, "rgba16f", 1),
    };
    bindless_pure_2d_denoiser.ops.samples = 10;
    bindless_pure_2d_denoiser.ops.clamps = 8;
    bindless_pure_2d_denoiser.ops.branches = 7;
    bindless_pure_2d_denoiser.ops.loops = 2;
    bindless_pure_2d_denoiser.ops.image_writes = 1;
    roles = Classify(bindless_pure_2d_denoiser, &up_pipe);
    if (!Has(roles, "denoiser", 0.85f)) {
        return Fail("pure-2D bindless runtime_array compute denoiser is not denoiser >= 0.85");
    }
    if (Has(roles, "compute_upscaler", 0.60f) || Has(roles, "taa", 0.60f)) {
        return Fail("pure-2D bindless compute denoiser was misclassified as upscaler/taa");
    }

    // Negatives: a bindless 2D+3D/cube shader that actually reads from the 3D or cube heap must
    // NOT be classified as a denoiser.
    ModuleInfo bindless_active_3d = bindless_single_heap_denoiser;
    bindless_active_3d.descriptors[1].reads = 2;
    roles = Classify(bindless_active_3d, &taa_pipe);
    if (Has(roles, "denoiser", 0.10f)) {
        return Fail("bindless shader with active 3D reads was classified as denoiser");
    }

    ModuleInfo bindless_active_cube = bindless_single_heap_denoiser;
    bindless_active_cube.descriptors[2].reads = 2;
    roles = Classify(bindless_active_cube, &taa_pipe);
    if (Has(roles, "denoiser", 0.10f)) {
        return Fail("bindless shader with active cubemap reads was classified as denoiser");
    }

    // Negatives: a real 3D volumetric or cubemap shader (fixed 3D/cube descriptor, or a 3D/cube
    // runtime_array WITHOUT a 2D bindless heap) must NOT be classified as a denoiser.
    Descriptor fixed_3d = MakeSampled2D(8, 4);
    fixed_3d.dim = "3d";
    ModuleInfo volumetric_cs = denoiser_cs;
    volumetric_cs.descriptors.push_back(fixed_3d);
    roles = Classify(volumetric_cs, &taa_pipe);
    if (Has(roles, "denoiser", 0.10f)) {
        return Fail("compute shader with a fixed 3D volumetric texture was classified as denoiser");
    }

    Descriptor fixed_cube = MakeSampled2D(8, 4);
    fixed_cube.dim = "cube";
    ModuleInfo cubemap_cs = denoiser_cs;
    cubemap_cs.descriptors.push_back(fixed_cube);
    roles = Classify(cubemap_cs, &taa_pipe);
    if (Has(roles, "denoiser", 0.10f)) {
        return Fail("compute shader with a fixed cubemap texture was classified as denoiser");
    }

    ModuleInfo runtime_3d_no_2d_heap = denoiser_cs;
    runtime_3d_no_2d_heap.descriptors.push_back(make_bindless_sampled(1, 1, "3d", 4));
    roles = Classify(runtime_3d_no_2d_heap, &taa_pipe);
    if (Has(roles, "denoiser", 0.10f)) {
        return Fail("3D runtime_array shader without a 2D heap was classified as denoiser");
    }

    ModuleInfo runtime_cube_no_2d_heap = denoiser_cs;
    runtime_cube_no_2d_heap.descriptors.push_back(make_bindless_sampled(1, 1, "cube", 4));
    roles = Classify(runtime_cube_no_2d_heap, &up_pipe);
    if (Has(roles, "denoiser", 0.10f) || Has(roles, "compute_upscaler", 0.10f)) {
        return Fail("cube runtime_array shader without a 2D heap lost its 3D/negative status");
    }

    // RT stages (rt_raygen, rt_hit, rt_trace) and inline RayQuery compute/fragment shaders must
    // never be claimed by denoiser, TAA, compute_upscaler or spatial upscaler rules.
    ModuleInfo rgen;
    rgen.stage = Stage::RayGen;
    rgen.entry = "main";
    rgen.ray_tracing = true;
    rgen.acceleration_structure = true;
    rgen.ops.ray_queries = 2;
    rgen.ops.trace_rays = 1;
    roles = Classify(rgen, nullptr);
    if (!Has(roles, "rt_raygen", 0.90f) || !Has(roles, "rt_trace", 0.85f)) {
        return Fail("RayGen shader did not receive rt_raygen and rt_trace roles");
    }

    for (Stage rt_stage :
         {Stage::Intersect, Stage::AnyHit, Stage::ClosestHit, Stage::Miss, Stage::Callable}) {
        ModuleInfo hit;
        hit.stage = rt_stage;
        hit.entry = "main";
        hit.ray_tracing = true;
        roles = Classify(hit, nullptr);
        if (!Has(roles, "rt_hit", 0.85f)) {
            return Fail("RT hit/miss/callable stage did not receive rt_hit role");
        }
        for (const RoleVerdict& verdict : roles) {
            for (const std::string& reason : verdict.reasons) {
                if (reason == "0 ray query/trace operation(s)") {
                    return Fail("RuleRayTrace emitted '0 ray query/trace operation(s)'");
                }
            }
        }
    }

    ModuleInfo ray_query_denoiser_like = denoiser_cs;
    ray_query_denoiser_like.ray_query = true;
    ray_query_denoiser_like.acceleration_structure = true;
    ray_query_denoiser_like.ops.ray_queries = 3;
    roles = Classify(ray_query_denoiser_like, &up_pipe);
    if (!Has(roles, "rt_trace", 0.85f)) {
        return Fail("RayQuery compute shader did not receive rt_trace");
    }
    if (Has(roles, "denoiser", 0.10f) || Has(roles, "compute_upscaler", 0.10f) ||
        Has(roles, "taa", 0.10f)) {
        return Fail("RayQuery compute shader was claimed by denoiser/compute_upscaler/taa");
    }
    roles = Classify(ray_query_denoiser_like, &taa_pipe);
    if (Has(roles, "denoiser", 0.10f) || Has(roles, "taa", 0.10f)) {
        return Fail("same-res RayQuery compute shader was claimed by denoiser/taa");
    }

    ModuleInfo ray_query_upscaler_like = temporal_cs;
    ray_query_upscaler_like.ray_query = true;
    ray_query_upscaler_like.ops.ray_queries = 2;
    roles = Classify(ray_query_upscaler_like, &up_pipe);
    if (Has(roles, "compute_upscaler", 0.10f) || Has(roles, "taa", 0.10f)) {
        return Fail("RayQuery temporal compute shader was claimed by compute_upscaler/taa");
    }

    ModuleInfo ray_query_frag = denoiser_fs;
    ray_query_frag.ray_query = true;
    ray_query_frag.ops.ray_queries = 2;
    ray_query_frag.ops.gathers = 4;
    roles = Classify(ray_query_frag, &denoiser_pipe);
    if (!Has(roles, "rt_trace", 0.85f)) {
        return Fail("RayQuery fragment shader did not receive rt_trace");
    }
    if (Has(roles, "denoiser", 0.10f) || Has(roles, "upscaler", 0.10f) ||
        Has(roles, "taa", 0.10f)) {
        return Fail("RayQuery fragment shader was claimed by denoiser/upscaler/taa");
    }

    std::printf("test_pipeline_roles: OK\n");
    return 0;
}
