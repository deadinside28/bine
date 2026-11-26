// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: the role table behind shader_roles.h. Add a role by adding a row to `rules`
// and a function that fills the reasons; nothing else in the layer knows role names.

#include "shader_roles.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>

#include <vulkan/vulkan.h>

namespace BineShaderMods {

namespace {

struct Facts {
    const ModuleInfo& module;
    const PipelineFacts* pipeline;
    uint32_t sampled_images = 0;
    uint32_t sampled_2d = 0;
    uint32_t sampled_3d = 0;
    uint32_t sampled_cube = 0;
    /// Subsets of the counts above whose descriptors are unbounded runtime arrays (bindless
    /// heaps). A vkd3d-proton heap declares 2D, 3D and cube textures in the same shader, so a
    /// real 3D/cube sample cannot be told from a heap element by its dimension alone.
    uint32_t sampled_bindless_2d = 0;
    uint32_t sampled_bindless_3d = 0;
    uint32_t sampled_bindless_cube = 0;
    uint32_t sampled_2d_reads = 0;
    uint32_t sampled_3d_reads = 0;
    uint32_t sampled_cube_reads = 0;
    bool bindless_heap = false; ///< 2D and 3D/cube runtime arrays in one shader (descriptor heap)
    uint32_t sampled_depth = 0;
    uint32_t storage_images = 0;
    uint32_t storage_2d = 0;
    uint32_t storage_3d = 0;
    uint32_t hdr_storage_outputs = 0;
    uint32_t ldr_storage_outputs = 0;
    uint32_t max_image_reads = 0;
    uint32_t texel_buffers = 0;
    uint32_t samplers = 0;
    uint32_t uniform_buffers = 0;
    uint32_t storage_buffers = 0;
    uint32_t input_attachments = 0;
    uint32_t color_attachments = 0;
    uint32_t vec2_inputs = 0;
    uint32_t vec4_inputs = 0;
    bool single_uv_fragment = false;
    bool has_normal_input = false;
    bool has_blend_weights = false;
    bool fullscreen_vertex = false;
    bool fullscreen_fragment = false;
    bool is_vertex = false;
    bool is_fragment = false;
    bool is_compute = false;
    bool workgroup_2d = false;
    bool is_3d_compute = false;
    bool is_mip_pyramid = false;
    bool is_blend = false;
};

void AddReason(std::vector<std::string>* reasons, const char* text) {
    reasons->push_back(text);
}

[[gnu::format(printf, 2, 3)]] void AddReasonF(std::vector<std::string>* reasons,
                                              const char* format, ...) {
    char text[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(text, sizeof(text), format, args);
    va_end(args);
    reasons->push_back(text);
}

bool StartsWith(const std::string& text, const char* prefix) {
    return text.rfind(prefix, 0) == 0;
}

bool IsHdrImageFormatName(const std::string& format) {
    return format == "rgba16f" || format == "rgba32f" || format == "r11f_g11f_b10f" ||
           format == "rg16f" || format == "r16f";
}

bool IsLdrImageFormatName(const std::string& format) {
    return format == "rgba8" || format == "rgb10_a2" || format == "rgba8_snorm";
}

bool IsSdrDisplayFormat(uint32_t format) {
    switch (static_cast<VkFormat>(format)) {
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

uint32_t AbsDiff(uint32_t a, uint32_t b) { return a > b ? a - b : b - a; }

Facts Gather(const ModuleInfo& module, const PipelineFacts* pipeline) {
    Facts facts{module, pipeline};
    for (const Descriptor& descriptor : module.descriptors) {
        switch (descriptor.kind) {
        case DescriptorKind::SampledImage:
            ++facts.sampled_images;
            if (descriptor.depth) {
                ++facts.sampled_depth;
            } else if (descriptor.dim == "2d") {
                ++facts.sampled_2d;
                facts.sampled_2d_reads += descriptor.reads;
                if (descriptor.runtime_array) {
                    ++facts.sampled_bindless_2d;
                }
            } else if (descriptor.dim == "3d") {
                ++facts.sampled_3d;
                facts.sampled_3d_reads += descriptor.reads;
                if (descriptor.runtime_array) {
                    ++facts.sampled_bindless_3d;
                }
            } else if (descriptor.dim == "cube") {
                ++facts.sampled_cube;
                facts.sampled_cube_reads += descriptor.reads;
                if (descriptor.runtime_array) {
                    ++facts.sampled_bindless_cube;
                }
            }
            if (descriptor.reads > facts.max_image_reads) {
                facts.max_image_reads = descriptor.reads;
            }
            break;
        case DescriptorKind::StorageImage:
            ++facts.storage_images;
            if (descriptor.dim == "2d") {
                ++facts.storage_2d;
            } else if (descriptor.dim == "3d") {
                ++facts.storage_3d;
            }
            if (!descriptor.non_writable) {
                if (IsHdrImageFormatName(descriptor.image_format)) {
                    ++facts.hdr_storage_outputs;
                } else if (IsLdrImageFormatName(descriptor.image_format)) {
                    ++facts.ldr_storage_outputs;
                }
            } else if (descriptor.reads > facts.max_image_reads) {
                facts.max_image_reads = descriptor.reads;
            }
            break;
        case DescriptorKind::TexelBuffer:
            ++facts.texel_buffers;
            break;
        case DescriptorKind::Sampler:
            ++facts.samplers;
            break;
        case DescriptorKind::UniformBuffer:
            ++facts.uniform_buffers;
            break;
        case DescriptorKind::StorageBuffer:
            ++facts.storage_buffers;
            break;
        case DescriptorKind::InputAttachment:
            ++facts.input_attachments;
            break;
        default:
            break;
        }
    }
    // A bindless descriptor heap: vkd3d-proton declares the 2D, 3D and cube sampled images of the
    // DXR heap as unbounded runtime arrays in the same shader (or a pure-2D runtime array when the
    // 3D/cube heap variables were stripped by the compiler). The heap is either one set/binding
    // shared by different dimensions or runtime-array bindings without fixed 3D/cube views; in
    // both cases a real volumetric/cubemap shader (a fixed view, a pure 3D/cube runtime array
    // without 2D, or any 3D/cube reads) stays distinguishable.
    if (facts.sampled_bindless_2d > 0) {
        bool shared_binding = false;
        for (const Descriptor& b : module.descriptors) {
            if (b.kind != DescriptorKind::SampledImage || (b.dim != "3d" && b.dim != "cube")) {
                continue;
            }
            bool aliases_2d_heap = false;
            for (const Descriptor& a : module.descriptors) {
                if (a.runtime_array && a.kind == DescriptorKind::SampledImage && a.dim == "2d" &&
                    a.set == b.set && a.binding == b.binding) {
                    aliases_2d_heap = true;
                    break;
                }
            }
            if (aliases_2d_heap) {
                shared_binding = true;
                // GLSL collapses an unindexed unsized sampler3D/Cube[] alias on the same
                // (set, binding) to array=1; count it as a heap view when it aliases a 2D
                // runtime_array binding.
                if (!b.runtime_array) {
                    if (b.dim == "3d") {
                        ++facts.sampled_bindless_3d;
                    } else {
                        ++facts.sampled_bindless_cube;
                    }
                }
            }
        }
        // Split across bindings (or pure-2D runtime array): every 3D/cube view in the shader is a
        // heap element, not one fixed texture the shader really samples as a volume or cubemap.
        const bool all_heap = facts.sampled_bindless_3d + facts.sampled_bindless_cube ==
                              facts.sampled_3d + facts.sampled_cube;
        facts.bindless_heap = shared_binding || all_heap;
    }
    for (const ShaderIo& input : module.inputs) {
        if (input.location < 0) {
            continue;
        }
        if (StartsWith(input.type, "vec2")) {
            ++facts.vec2_inputs;
        } else if (StartsWith(input.type, "vec4")) {
            ++facts.vec4_inputs;
        }
        if (input.semantic == "NORMAL" || input.name == "NORMAL" || input.name == "in_normal") {
            facts.has_normal_input = true;
        }
        if (StartsWith(input.semantic, "BLENDWEIGHT") || StartsWith(input.semantic, "BLENDINDICES")) {
            facts.has_blend_weights = true;
        }
    }
    facts.color_attachments =
        pipeline != nullptr ? static_cast<uint32_t>(pipeline->color_formats.size()) : 0;
    facts.is_vertex = module.stage == Stage::Vertex;
    facts.is_fragment = module.stage == Stage::Fragment;
    facts.is_compute = module.stage == Stage::Compute;
    facts.is_blend = pipeline != nullptr && pipeline->valid && pipeline->blend_known && pipeline->blend_any;
    if (pipeline != nullptr && pipeline->valid) {
        facts.fullscreen_vertex = pipeline->fullscreen_vertex;
    } else if (facts.is_vertex) {
        facts.fullscreen_vertex = LooksFullscreenVertex(module);
    }
    if (facts.is_fragment) {
        facts.fullscreen_fragment =
            (pipeline != nullptr && pipeline->valid && pipeline->fullscreen_vertex) ||
            (module.frag_coord && module.regular_inputs <= 2) || module.regular_inputs == 0;
        if (!module.frag_depth && module.color_outputs == 1 && module.ops.discard == 0 &&
            module.regular_inputs == 1) {
            for (const ShaderIo& input : module.inputs) {
                if (input.location >= 0 && StartsWith(input.type, "vec2")) {
                    facts.single_uv_fragment = true;
                    break;
                }
            }
        }
    }
    if (facts.is_compute) {
        const uint32_t heap_cube = facts.bindless_heap ? facts.sampled_bindless_cube : 0;
        facts.workgroup_2d = module.local_size[0] >= 4 && module.local_size[1] >= 4 &&
                             module.local_size[2] == 1;
        facts.is_3d_compute = module.local_size[2] > 1 || facts.storage_3d > 0 ||
                              facts.sampled_cube > heap_cube || facts.sampled_cube_reads > 0;
        facts.is_mip_pyramid = module.ops.atomics > 0 || facts.storage_2d >= 5 ||
                               (module.local_size[1] <= 1 && module.ops.barriers >= 6);
    }
    return facts;
}

bool RuleRayGen(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const ModuleInfo& module = facts.module;
    if (module.stage != Stage::RayGen) {
        return false;
    }
    *confidence = 0.95f;
    AddReason(reasons, "ray generation stage: the dispatch that launches this frame's rays");
    return true;
}

bool RuleRayTrace(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const ModuleInfo& module = facts.module;
    if (!module.ray_query && !module.ray_tracing && module.ops.ray_queries == 0) {
        return false;
    }
    *confidence = 0.90f;
    if (module.ops.ray_queries != 0) {
        AddReasonF(reasons, "%u ray query/trace operation(s)", module.ops.ray_queries);
    } else if (module.ray_query) {
        AddReason(reasons, "ray query shader");
    } else {
        AddReason(reasons, "ray tracing shader");
    }
    if (module.ops.trace_rays != 0) {
        AddReasonF(reasons, "%u OpTraceRayKHR: shader-binding-table ray launch",
                   module.ops.trace_rays);
    }
    if (module.acceleration_structure) {
        AddReason(reasons, "declares an acceleration-structure descriptor/type");
    }
    return true;
}

bool RuleRayHit(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const ModuleInfo& module = facts.module;
    const char* stage = nullptr;
    switch (module.stage) {
    case Stage::Intersect:
        stage = "intersect";
        break;
    case Stage::AnyHit:
        stage = "anyhit";
        break;
    case Stage::ClosestHit:
        stage = "closesthit";
        break;
    case Stage::Miss:
        stage = "miss";
        break;
    case Stage::Callable:
        stage = "callable";
        break;
    default:
        return false;
    }
    *confidence = 0.90f;
    AddReasonF(reasons, "%s shader: part of an RT pipeline's shader binding table", stage);
    return true;
}

bool RuleFullscreenVertex(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    if (!facts.is_vertex || !LooksFullscreenVertex(facts.module)) {
        return false;
    }
    *confidence = 0.8f;
    AddReason(reasons, "vertex stage without per-vertex inputs");
    if (facts.module.vertex_index) {
        AddReason(reasons, "reads VertexIndex: a generated full-screen triangle or quad");
    }
    AddReason(reasons, "writes Position");
    return true;
}

bool RuleDepthOnly(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    if (!facts.is_fragment || facts.module.color_outputs != 0) {
        return false;
    }
    *confidence = facts.module.frag_depth ? 0.85f : 0.7f;
    AddReason(reasons, "fragment stage without colour outputs");
    if (facts.module.frag_depth) {
        AddReason(reasons, "writes FragDepth");
    }
    return true;
}

bool RuleShadow(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const PipelineFacts* pipeline = facts.pipeline;
    if (pipeline == nullptr || !pipeline->valid || !pipeline->color_formats.empty() ||
        !IsDepthFormat(pipeline->depth_format) ||
        (!pipeline->depth_test && !pipeline->depth_write && !pipeline->dynamic_depth)) {
        return false;
    }
    *confidence = 0.9f;
    AddReason(reasons, "pipeline has a depth target and no colour attachments");
    AddReasonF(reasons, "depth format %s", FormatName(pipeline->depth_format).c_str());
    if (pipeline->depth_known && pipeline->depth_write) {
        AddReason(reasons, "depth writes on");
    }
    if (pipeline->depth_known && pipeline->depth_test) {
        AddReason(reasons, "depth test on");
    }
    return true;
}

bool RuleGbuffer(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    if (!facts.is_fragment || facts.module.color_outputs < 2) {
        return false;
    }
    if (facts.module.color_outputs >= 3) {
        *confidence = 0.9f;
        AddReasonF(reasons, "MRT: %u colour outputs", facts.module.color_outputs);
    } else {
        *confidence = 0.55f;
        AddReason(reasons, "2 colour outputs (a small G-buffer or forward+ pair)");
    }
    return true;
}

bool RuleLighting(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const ModuleInfo& module = facts.module;
    if (!facts.is_fragment || !facts.fullscreen_fragment || module.color_outputs != 1 ||
        module.ops.samples < 4 || facts.storage_images != 0) {
        return false;
    }
    *confidence = module.ops.samples >= 8 ? 0.8f : 0.65f;
    AddReason(reasons, "full-screen pass");
    AddReasonF(reasons, "%u texture samples", module.ops.samples);
    AddReason(reasons, "one colour output");
    if (facts.sampled_images >= 2) {
        AddReasonF(reasons, "%u sampled images (G-buffer / shadow inputs)", facts.sampled_images);
    }
    return true;
}

bool RuleTonemap(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const ModuleInfo& module = facts.module;
    const PipelineFacts* pipeline = facts.pipeline;
    const bool depth_write = pipeline != nullptr && pipeline->valid && pipeline->depth_known &&
                             pipeline->depth_write;
    if (depth_write || facts.sampled_cube != 0 || facts.sampled_depth != 0 || module.frag_depth ||
        module.ops.discard != 0) {
        return false;
    }
    if (facts.is_fragment) {
        const bool pass_shape = facts.fullscreen_fragment ||
                                (facts.single_uv_fragment &&
                                 (module.ops.exp_log >= 2 || facts.sampled_3d == 1));
        if (!pass_shape || module.color_outputs != 1 || facts.storage_images != 0 ||
            facts.is_blend) {
            return false;
        }
        // Analytical tone curve (Pow/Exp/Log) with up to 3 2D inputs (scene + bloom + exposure/LUT).
        if (module.ops.exp_log > 0 && module.ops.loops == 0 && facts.sampled_3d == 0 &&
            facts.sampled_2d <= 3 && module.ops.samples <= 6) {
            *confidence = (pipeline != nullptr && pipeline->valid && pipeline->fullscreen_vertex)
                              ? 0.75f
                              : 0.65f;
            AddReason(reasons,
                      facts.fullscreen_fragment
                          ? "full-screen fragment pass with one colour output"
                          : "single vec2 UV fragment pass with one colour output");
            AddReasonF(reasons, "%u Pow/Exp/Log operations", module.ops.exp_log);
            AddReasonF(reasons, "%u texture samples", module.ops.samples);
            return true;
        }
        // 3D LUT colour-grading / tonemap pass (curve may be baked into the 3D LUT).
        if (facts.sampled_3d == 1 && facts.sampled_2d >= 1 && facts.sampled_2d <= 3 &&
            module.ops.samples >= 2 && module.ops.samples <= 10 && module.ops.loops <= 1) {
            *confidence = module.ops.exp_log > 0 ? 0.75f : 0.70f;
            AddReasonF(reasons, "full-screen fragment sampling %u 2D + 1 3D LUT texture(s)",
                       facts.sampled_2d);
            AddReasonF(reasons, "%u texture samples, %u Pow/Exp/Log", module.ops.samples,
                       module.ops.exp_log);
            return true;
        }
        return false;
    }
    if (facts.is_compute && facts.workgroup_2d && !facts.is_mip_pyramid && !facts.is_3d_compute &&
        facts.storage_2d == 1 && module.ops.image_writes == 1 && facts.sampled_3d == 1 &&
        facts.sampled_2d >= 1 && facts.sampled_2d <= 3 && module.ops.samples >= 2 &&
        module.ops.samples <= 12 && module.ops.loops <= 2) {
        *confidence = (module.ops.exp_log > 0 || facts.ldr_storage_outputs > 0) ? 0.72f : 0.65f;
        AddReasonF(reasons, "2D compute %ux%u sampling %u 2D + 3D LUT -> 1 storage output",
                   module.local_size[0], module.local_size[1], facts.sampled_2d);
        if (facts.ldr_storage_outputs > 0) {
            AddReason(reasons, "writes LDR/display storage format (RGBA8 / RGB10A2)");
        }
        return true;
    }
    return false;
}

bool RulePostfx(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const ModuleInfo& module = facts.module;
    if (!facts.is_fragment || !facts.fullscreen_fragment || module.color_outputs != 1 ||
        module.ops.samples > 3 || facts.storage_images != 0 || module.ops.discard != 0) {
        return false;
    }
    *confidence = 0.55f;
    AddReason(reasons, "full-screen pass with one colour output");
    AddReasonF(reasons, "%u texture samples", module.ops.samples);
    if (facts.sampled_images == 1) {
        AddReason(reasons, "one sampled image: a blit, tonemap or simple effect");
    }
    return true;
}

bool RuleUi(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const ModuleInfo& module = facts.module;
    const PipelineFacts* pipeline = facts.pipeline;
    if (facts.is_fragment) {
        if (pipeline != nullptr && pipeline->valid && pipeline->depth_known &&
            pipeline->blend_any && !pipeline->depth_test && !pipeline->depth_write &&
            pipeline->color_formats.size() == 1 && module.color_outputs == 1 &&
            module.ops.samples <= 2 && module.regular_inputs <= 4 &&
            module.ops.loops == 0) {
            // A pass with a depth attachment and either a full-screen triangle or an HDR target is
            // a 3D/deferred/post pass that happens to disable depth test/write, not a 2D UI pass.
            if (pipeline->depth_format != 0 &&
                (pipeline->fullscreen_vertex || IsHdrFormat(pipeline->color_formats[0]))) {
                return false;
            }
            const bool strong_2d = !pipeline->fullscreen_vertex && !module.frag_coord &&
                                   module.regular_inputs >= 2 &&
                                   IsSdrDisplayFormat(pipeline->color_formats[0]);
            if (pipeline->depth_format != 0) {
                *confidence = 0.55f;
            } else {
                *confidence = strong_2d ? 0.80f : 0.75f;
            }
            AddReason(reasons, "one blended colour target, no depth test or write");
            if (IsSdrDisplayFormat(pipeline->color_formats[0])) {
                AddReasonF(reasons, "SDR/display format %s",
                           FormatName(pipeline->color_formats[0]).c_str());
            }
            AddReasonF(reasons, "one colour output, %u vertex inputs, %u texture samples",
                       module.regular_inputs, module.ops.samples);
            return true;
        }
        if ((pipeline == nullptr || !pipeline->valid) && module.color_outputs == 1 &&
            module.ops.samples <= 1 && module.regular_inputs >= 1 &&
            module.regular_inputs <= 3 && !module.frag_coord && module.ops.discard == 0 &&
            module.ops.derivatives == 0 && module.ops.atomics == 0 && module.ops.loops == 0 &&
            facts.sampled_3d == 0 && facts.sampled_cube == 0) {
            const bool quad_2d_attrs = facts.sampled_2d <= 1 && facts.vec2_inputs >= 1 &&
                                       facts.vec4_inputs >= 1 && module.ops.exp_log <= 3 &&
                                       module.ops.total < 96;
            *confidence = quad_2d_attrs ? 0.55f : 0.35f;
            AddReason(reasons, "2D-looking fragment shader: 1-3 vertex inputs, one colour output");
            if (quad_2d_attrs) {
                AddReason(reasons, "vec2+vec4 inputs with <=1 2D sampler and no derivatives (UI/ImGui-like)");
            } else {
                AddReason(reasons, "no FragCoord, discard or derivatives (static guess: UI or a "
                                   "simple forward material)");
            }
            return true;
        }
        return false;
    }
    if (facts.is_vertex && module.position_output && module.regular_inputs >= 1 &&
        module.regular_inputs <= 3 && !module.vertex_index && !facts.has_normal_input &&
        !facts.has_blend_weights && module.ops.samples == 0 && module.ops.dot <= 4 &&
        module.ops.matrix <= 1) {
        bool vec2_out = false;
        bool vec4_out = false;
        for (const ShaderIo& output : module.outputs) {
            vec2_out = vec2_out || StartsWith(output.type, "vec2");
            vec4_out = vec4_out || StartsWith(output.type, "vec4");
        }
        if (vec2_out && vec4_out) {
            if (pipeline != nullptr && pipeline->valid && pipeline->blend_any &&
                pipeline->depth_known && !pipeline->depth_test && !pipeline->depth_write &&
                pipeline->depth_format == 0) {
                *confidence = 0.75f;
                AddReason(reasons, "2D vertex shader in blended pass without depth write");
            } else {
                *confidence = facts.vec2_inputs >= 1 && facts.vec4_inputs >= 1 ? 0.55f : 0.40f;
                AddReason(reasons, "2D vertex stage with low dot/matrix math and vec2+vec4 outputs");
            }
            return true;
        }
    }
    return false;
}

bool RuleParticles(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const ModuleInfo& module = facts.module;
    if (facts.is_vertex && module.point_size_output) {
        const PipelineFacts* pipeline = facts.pipeline;
        if (pipeline != nullptr && pipeline->valid &&
            pipeline->topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST) {
            *confidence = 0.7f;
            AddReason(reasons, "vertex stage writes PointSize with point-list topology");
            return true;
        }
        return false; // DXVK writes PointSize in ordinary vertex shaders too
    }
    if (facts.is_fragment && module.ops.discard > 0 && module.color_outputs == 1 &&
        facts.pipeline != nullptr && facts.pipeline->valid && facts.pipeline->depth_known &&
        facts.pipeline->blend_any && !facts.pipeline->depth_write) {
        *confidence = 0.45f;
        AddReason(reasons, "blended fragment with discard and no depth write");
        AddReason(reasons, "particles or another transparent effect (low confidence)");
        return true;
    }
    if (facts.is_compute && module.ops.atomics > 0 && facts.storage_buffers >= 1 &&
        facts.sampled_images + facts.storage_images == 0) {
        *confidence = 0.45f;
        AddReasonF(reasons, "compute with %u atomics and %u storage buffers",
                   module.ops.atomics, facts.storage_buffers);
        AddReason(reasons, "particle simulation or another buffer-only compute pass");
        return true;
    }
    return false;
}

bool RuleComputeResample(const Facts& facts, std::vector<std::string>* reasons,
                         float* confidence) {
    const ModuleInfo& module = facts.module;
    if (!facts.is_compute || module.local_size[0] == 0 || module.local_size[1] <= 1 ||
        facts.sampled_images > 2 ||
        (module.ops.samples == 0 && module.ops.image_reads == 0) ||
        module.ops.image_writes == 0 || module.ops.atomics != 0) {
        return false;
    }
    *confidence = 0.65f;
    AddReasonF(reasons, "compute %ux%ux%u workgroup", module.local_size[0], module.local_size[1],
               module.local_size[2]);
    AddReasonF(reasons, "reads %u image(s) and writes %u storage image(s)",
               module.ops.samples + module.ops.image_reads, module.ops.image_writes);
    AddReason(reasons, "no atomics");
    return true;
}

bool DenoiserKernel(const Facts& facts);

bool RuleComputeUpscaler(const Facts& facts, std::vector<std::string>* reasons,
                         float* confidence) {
    const ModuleInfo& module = facts.module;
    if (!facts.is_compute || facts.is_mip_pyramid || facts.is_3d_compute ||
        facts.storage_2d == 0 || facts.storage_2d >= 5 || module.ops.image_writes == 0 ||
        module.ray_query || module.ray_tracing) {
        return false;
    }
    // A denoiser samples far more auxiliary images (depth, normals/roughness, hit distance,
    // several noisy colour inputs, history) and runs a neighbourhood loop; leave it to
    // RuleDenoiser instead of calling the same kernel a temporal upscaler.
    if (DenoiserKernel(facts)) {
        return false;
    }
    if (facts.sampled_2d >= 5 && facts.storage_2d >= 2 && module.ops.loops >= 2 &&
        module.ops.clamps >= 6) {
        return false;
    }
    const bool tile_1d_8x8 =
        module.local_size[0] >= 32 && module.local_size[1] == 1 && module.local_size[2] == 1;
    if (!facts.workgroup_2d && !tile_1d_8x8) {
        return false;
    }
    const bool has_params = module.push_bytes > 0 || facts.uniform_buffers > 0;
    // Branch A: temporal upscaler (color + depth + motion + history [+ reactive/LUT] -> 1..4 outputs).
    if (facts.sampled_2d >= 3 && facts.sampled_3d == 0 && (has_params || facts.sampled_2d >= 5)) {
        const bool strong_kernel =
            facts.sampled_2d >= 6 || module.ops.samples >= 20 ||
            (facts.max_image_reads >= 6 && module.ops.clamps >= 8) ||
            (module.ops.fetches > 0 && module.ops.samples > module.ops.fetches &&
             module.ops.clamps >= 4);
        *confidence = strong_kernel ? 0.75f : (facts.sampled_2d >= 5 || module.push_bytes >= 16 ? 0.65f : 0.55f);
        AddReasonF(reasons, "%u 2D sampled inputs (%u max reads/input), %u clamps",
                   facts.sampled_2d, facts.max_image_reads, module.ops.clamps);
        if (module.ops.fetches > 0) {
            AddReasonF(reasons, "mixes %u texelFetch and %u sampled lookups", module.ops.fetches,
                       module.ops.samples - module.ops.fetches);
        }
        AddReasonF(reasons, "%u 2D storage output(s) (%ux%ux%u workgroup)", facts.storage_2d,
                   module.local_size[0], module.local_size[1], module.local_size[2]);
        return true;
    }
    // Branch B: spatial reconstruction / EASU / Lanczos / RCAS-like upscaler.
    if (facts.sampled_2d >= 1 && facts.sampled_2d <= 2 && facts.sampled_3d == 0 &&
        facts.storage_2d <= 2 && has_params &&
        (module.ops.gathers >= 3 ||
         (module.ops.samples >= 12 && module.ops.loops == 0 && module.ops.clamps >= 4))) {
        *confidence = 0.70f;
        AddReasonF(reasons,
                   "spatial compute upscaler/sharpen: %u gathers, %u samples, %u clamps",
                   module.ops.gathers, module.ops.samples, module.ops.clamps);
        AddReasonF(reasons, "%u 2D storage output(s) (%ux%ux%u workgroup)", facts.storage_2d,
                   module.local_size[0], module.local_size[1], module.local_size[2]);
        return true;
    }
    return false;
}

bool RuleSpatialUpscaler(const Facts& facts, std::vector<std::string>* reasons,
                         float* confidence) {
    const ModuleInfo& module = facts.module;
    if (!facts.is_fragment || !(facts.fullscreen_fragment || facts.single_uv_fragment) ||
        facts.is_blend || module.color_outputs != 1 || facts.storage_images != 0 ||
        facts.sampled_3d != 0 || facts.sampled_cube != 0 || facts.sampled_2d == 0 ||
        facts.sampled_2d > 2 || module.ops.discard != 0 || module.ray_query ||
        module.ray_tracing) {
        return false;
    }
    if (module.ops.gathers < 3 || module.ops.clamps < 4) {
        return false;
    }
    *confidence = 0.70f;
    AddReasonF(reasons, "full-screen fragment with %u textureGather and %u clamps (EASU-like)",
               module.ops.gathers, module.ops.clamps);
    return true;
}

/// A denoiser (DLSS-RR / NRD / SVGF-shaped): it reads several auxiliary buffers (depth,
/// normals/roughness, hit distance, noisy diffuse/specular, temporal history) and filters a
/// neighbourhood with edge-stopping weights, unlike TAA (fewer inputs, one history feedback),
/// a temporal upscaler (motion+history, few taps) and a blur (one input, no weights).
bool DenoiserKernel(const Facts& facts) {
    const ModuleInfo& module = facts.module;
    // Ray tracing/RayQuery passes are trace dispatches, not screen-space filters: a plugin that
    // replaces a "denoiser" dispatch with a compute pipeline must never swallow a trace.
    if (module.ray_query || module.ray_tracing) {
        return false;
    }
    // A bindless descriptor heap (vkd3d-proton) carries 2D, 3D and cube images in one shader; the
    // non-2D views there are heap elements, not a volume/cubemap the kernel samples. A real
    // volumetric or cubemap shader keeps at least one fixed 3D/cube view (or samples a 3D/cube
    // view without a 2D heap) and is still rejected.
    const uint32_t heap_3d = facts.bindless_heap ? facts.sampled_bindless_3d : 0;
    const uint32_t heap_cube = facts.bindless_heap ? facts.sampled_bindless_cube : 0;
    const bool real_volume = facts.sampled_3d > heap_3d || facts.sampled_3d_reads > 0;
    const bool real_cubemap = facts.sampled_cube > heap_cube || facts.sampled_cube_reads > 0;
    if (real_volume || real_cubemap || module.ops.clamps < 6) {
        return false;
    }
    const bool enough_2d =
        facts.sampled_2d >= 5 ||
        (facts.bindless_heap && facts.sampled_bindless_2d >= 1 &&
         (facts.sampled_2d_reads >= 8 || module.ops.samples >= 24));
    if (facts.is_compute) {
        return enough_2d && module.ops.branches >= 6 &&
               (module.ops.loops >= 2 || module.ops.samples >= 24);
    }
    if (facts.is_fragment) {
        return enough_2d && module.ops.samples >= 16 &&
               (module.ops.loops >= 1 || module.ops.branches >= 8);
    }
    return false;
}

bool RuleDenoiser(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const ModuleInfo& module = facts.module;
    if (!DenoiserKernel(facts)) {
        return false; // a trace dispatch or 3D/cubemap shader is never handed to a denoiser plugin
    }
    if (facts.is_compute) {
        if (facts.is_mip_pyramid || facts.is_3d_compute || facts.storage_2d == 0 ||
            facts.storage_2d > 3 || module.ops.image_writes == 0) {
            return false;
        }
        const bool tile_1d =
            module.local_size[0] >= 32 && module.local_size[1] == 1 && module.local_size[2] == 1;
        if (!facts.workgroup_2d && !tile_1d) {
            return false;
        }
        const bool strong =
            (facts.sampled_2d >= 6 || (facts.bindless_heap && module.ops.samples >= 24)) &&
            module.ops.clamps >= 8;
        *confidence = strong ? 0.90f : 0.86f;
        AddReasonF(reasons, "spatial denoiser: %u 2D inputs (%u samples, %u clamps, %u branches)",
                   facts.sampled_2d, module.ops.samples, module.ops.clamps, module.ops.branches);
        if (facts.bindless_heap &&
            facts.sampled_bindless_3d + facts.sampled_bindless_cube > 0) {
            AddReasonF(reasons,
                       "ignores %u 3D/cube views of a bindless runtime-array heap",
                       facts.sampled_bindless_3d + facts.sampled_bindless_cube);
        }
        AddReasonF(reasons, "%u neighbourhood loop(s), %u storage output(s)",
                   module.ops.loops, facts.storage_2d);
        AddReason(reasons, "reads auxiliary surfaces plus noisy/history colour: a denoiser, not TAA");
        return true;
    }
    if (facts.is_fragment && (facts.fullscreen_fragment || facts.single_uv_fragment) &&
        !facts.is_blend && facts.storage_images == 0 && module.color_outputs == 1) {
        *confidence = 0.85f;
        AddReasonF(reasons,
                   "full-screen denoiser fragment: %u 2D inputs, %u samples, %u clamps",
                   facts.sampled_2d, module.ops.samples, module.ops.clamps);
        AddReason(reasons, "neighbourhood filtering with edge-stopping weights into one colour target");
        return true;
    }
    return false;
}

bool RuleTaa(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {    const ModuleInfo& module = facts.module;
    const PipelineFacts* pipeline = facts.pipeline;
    const bool depth_write = pipeline != nullptr && pipeline->valid && pipeline->depth_known &&
                             pipeline->depth_write;
    if (depth_write || facts.sampled_cube != 0 || facts.sampled_3d != 0 || module.frag_depth ||
        module.ops.discard != 0 || module.ray_query || module.ray_tracing) {
        return false;
    }
    const uint32_t image_ops = module.ops.samples + module.ops.image_reads;
    if (facts.is_compute && !facts.is_mip_pyramid && !facts.is_3d_compute &&
        facts.storage_2d >= 1 && facts.storage_2d <= 3 && module.ops.image_writes >= 1 &&
        facts.sampled_2d >= 3 && facts.sampled_2d <= 6 && image_ops >= 6 && image_ops <= 24 &&
        module.ops.clamps >= 4 && module.ops.loops <= 8) {
        const bool tile_1d =
            module.local_size[0] >= 32 && module.local_size[1] == 1 && module.local_size[2] == 1;
        if (!facts.workgroup_2d && !tile_1d) {
            return false;
        }
        const bool dual_history_write =
            facts.storage_2d >= 2 && module.ops.image_writes >= 2 && facts.sampled_2d <= 5 &&
            module.ops.clamps >= 8;
        *confidence = dual_history_write ? 0.72f : 0.65f;
        AddReasonF(reasons,
                   "temporal compute pass: %u 2D inputs, %u lookups (%u max/input), %u clamps",
                   facts.sampled_2d, image_ops, facts.max_image_reads, module.ops.clamps);
        if (dual_history_write) {
            AddReasonF(reasons, "writes %u storage outputs (colour + history feedback)",
                       facts.storage_2d);
        }
        return true;
    }
    if (facts.is_fragment && (facts.fullscreen_fragment || facts.single_uv_fragment) &&
        !facts.is_blend && module.color_outputs >= 1 && module.color_outputs <= 2 &&
        facts.storage_images == 0 && facts.sampled_2d >= 3 && facts.sampled_2d <= 5 &&
        module.ops.samples >= 6 && module.ops.samples <= 20 && module.ops.clamps >= 6 &&
        module.ops.loops <= 2) {
        *confidence = module.color_outputs == 2 ? 0.78f : 0.65f;
        AddReasonF(reasons,
                   "full-screen temporal fragment: %u 2D inputs, %u samples, %u clamps",
                   facts.sampled_2d, module.ops.samples, module.ops.clamps);
        if (module.color_outputs == 2) {
            AddReason(reasons, "2 colour outputs (resolved colour + next history MRT)");
        }
        return true;
    }
    return false;
}

bool RuleComputeBuffer(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const ModuleInfo& module = facts.module;
    if (!facts.is_compute || facts.storage_buffers == 0 ||
        facts.sampled_images + facts.storage_images + facts.texel_buffers != 0) {
        return false;
    }
    if (facts.storage_buffers >= 2) {
        *confidence = 0.6f;
        AddReasonF(reasons, "compute over %u storage buffers and no images",
                   facts.storage_buffers);
        AddReason(reasons, "skinning, culling or a buffer copy");
    } else {
        *confidence = 0.4f;
        AddReason(reasons, "compute over one storage buffer and no images");
    }
    AddReasonF(reasons, "compute %ux%ux%u workgroup", module.local_size[0], module.local_size[1],
               module.local_size[2]);
    return true;
}

bool RuleComputeGeneric(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    if (!facts.is_compute) {
        return false;
    }
    *confidence = 0.35f;
    AddReasonF(reasons, "compute pass, %u descriptors, %u instructions",
               static_cast<uint32_t>(facts.module.descriptors.size()), facts.module.ops.total);
    return true;
}

bool RuleHdrScene(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    if (facts.pipeline == nullptr || !facts.pipeline->valid) {
        return false;
    }
    for (const uint32_t format : facts.pipeline->color_formats) {
        if (IsHdrFormat(format)) {
            *confidence = 0.6f;
            AddReasonF(reasons, "HDR colour target %s", FormatName(format).c_str());
            return true;
        }
    }
    return false;
}

// --- frame context (BINE_SHADER_FRAMES) ------------------------------------------------------
//
// These rules do not replace the static ones: a module keeps its static role, and the frame adds
// what the pass it was used in says. The same role can appear twice; Classify keeps the stronger
// verdict and appends the reasons.

const FrameFacts* FrameOf(const Facts& facts) {
    return facts.pipeline != nullptr ? facts.pipeline->frame : nullptr;
}

bool FramePassIntoSwapchain(const FrameFacts* frame) {
    return frame != nullptr && frame->known && frame->swapchain_target && frame->final_pass;
}

bool FrameScaleAbout(const FrameFacts* frame, float limit) {
    return frame != nullptr && frame->scale_known && frame->scale_x <= limit &&
           frame->scale_y <= limit;
}

bool FrameHdrTarget(const Facts& facts) {
    if (facts.pipeline == nullptr || !facts.pipeline->valid) {
        return false;
    }
    for (const uint32_t format : facts.pipeline->color_formats) {
        if (IsHdrFormat(format)) {
            return true;
        }
    }
    return false;
}

bool FrameSdrTarget(const Facts& facts) {
    if (facts.pipeline == nullptr || !facts.pipeline->valid ||
        facts.pipeline->color_formats.empty()) {
        return false;
    }
    for (const uint32_t format : facts.pipeline->color_formats) {
        if (!IsSdrDisplayFormat(format)) {
            return false;
        }
    }
    return true;
}

bool FrameUpscales(const FrameFacts* frame) {
    return frame != nullptr && frame->known && frame->width > 0 && frame->height > 0 &&
           frame->scene_width > 0 && frame->scene_height > 0 &&
           static_cast<uint64_t>(frame->width) * 100 >= static_cast<uint64_t>(frame->scene_width) * 112 &&
           static_cast<uint64_t>(frame->height) * 100 >= static_cast<uint64_t>(frame->scene_height) * 112;
}

bool FrameSameRes(const FrameFacts* frame) {
    return frame != nullptr && frame->known && frame->width > 0 && frame->height > 0 &&
           frame->scene_width > 0 && frame->scene_height > 0 &&
           AbsDiff(frame->width, frame->scene_width) <= 16 &&
           AbsDiff(frame->height, frame->scene_height) <= 16;
}

bool FrameLate(const FrameFacts* frame) {
    if (frame == nullptr || !frame->known) {
        return false;
    }
    if (frame->is_dispatch) {
        return frame->passes >= 1 && frame->after_pass >= 1 &&
               frame->after_pass + 2 >= frame->passes;
    }
    return frame->final_pass || (frame->passes >= 2 && frame->pass >= frame->passes - 1);
}

bool RuleFrameUiFinal(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const FrameFacts* frame = FrameOf(facts);
    if (frame == nullptr || !frame->known || frame->is_dispatch) {
        return false;
    }
    const bool depth_write = facts.pipeline != nullptr && facts.pipeline->valid &&
                             facts.pipeline->depth_known && facts.pipeline->depth_write;
    if (depth_write) {
        return false;
    }
    if (facts.is_fragment) {
        if (facts.module.color_outputs != 1 || facts.module.frag_depth ||
            facts.module.ops.discard != 0 || facts.module.ops.samples > 4) {
            return false;
        }
    } else if (facts.is_vertex) {
        if (facts.fullscreen_vertex || facts.module.ops.matrix > 1 ||
            facts.module.regular_inputs == 0) {
            return false;
        }
    } else {
        return false;
    }
    const bool swapchain_final = FramePassIntoSwapchain(frame);
    const bool late_display_overlay =
        !swapchain_final && frame->passes >= 2 && frame->pass == frame->passes &&
        frame->color_count == 1 && frame->depth_count == 0 && facts.is_blend &&
        frame->scale_known && frame->scale_x >= 0.98f && frame->scale_y >= 0.98f;
    if (!swapchain_final && !late_display_overlay) {
        return false;
    }
    // A lone full-screen triangle in the final pass is a composite/tonemap, not a UI batch.
    if (frame->fullscreen_triangle && frame->draws < 8) {
        return false;
    }
    if (swapchain_final && (facts.is_blend || frame->draws >= 8)) {
        *confidence = frame->draws >= 8 ? 0.88f : 0.82f;
    } else if (late_display_overlay && frame->draws >= 2) {
        *confidence = 0.80f;
    } else {
        *confidence = 0.55f;
    }
    if (swapchain_final) {
        AddReasonF(reasons, "frame pass %u/%u draws into the swapchain (the frame's final pass)",
                   frame->pass, frame->passes);
    } else {
        AddReasonF(reasons, "final full-res blended pass %u/%u without depth", frame->pass,
                   frame->passes);
    }
    AddReasonF(reasons, "%u pass draw(s) (%u pipeline draw(s)): UI or overlay", frame->draws,
               frame->pipeline_draws);
    return true;
}

bool RuleFrameTonemap(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const FrameFacts* frame = FrameOf(facts);
    if (frame == nullptr || !frame->known || !frame->scale_known ||
        frame->scale_x < 0.95f || frame->scale_y < 0.95f) {
        return false;
    }
    if (!frame->is_dispatch && facts.is_fragment && frame->fullscreen_triangle &&
        frame->color_count == 1 && !facts.is_blend && facts.module.ops.discard == 0 &&
        !facts.module.frag_depth && facts.sampled_cube == 0 && facts.sampled_depth == 0) {
        // Case 1: HDR fullscreen triangle with tone-curve / LUT ops.
        if (facts.fullscreen_fragment && frame->scale_x >= 0.99f && frame->scale_y >= 0.99f &&
            (facts.module.ops.exp_log > 0 || facts.sampled_3d == 1) && FrameHdrTarget(facts)) {
            *confidence = 0.85f;
            AddReasonF(reasons,
                       "frame pass %u/%u: a full-screen triangle into an HDR target the size of the "
                       "swapchain",
                       frame->pass, frame->passes);
            AddReasonF(reasons, "%u Pow/Exp/Log, %u 3D LUT: tone mapping",
                       facts.module.ops.exp_log, facts.sampled_3d);
            return true;
        }
        // Case 2: HDR scene -> SDR / swapchain display pass at the end of the frame (resilient
        // even when the tone curve uses a rational polynomial without Pow/Exp/Log).
        const bool pass_shape = facts.fullscreen_fragment || facts.single_uv_fragment;
        const bool to_display = FrameSdrTarget(facts) ||
                                (frame->swapchain_target && !FrameHdrTarget(facts));
        if (pass_shape && FrameLate(frame) && frame->had_hdr_scene && to_display &&
            facts.sampled_2d >= 1 && facts.sampled_2d <= 4 && facts.module.ops.samples <= 12) {
            if (facts.module.ops.exp_log > 0 || facts.sampled_3d == 1) {
                *confidence = 0.90f;
            } else if (facts.module.ops.loops == 0 && facts.sampled_2d <= 3) {
                *confidence = 0.82f;
            } else {
                return false;
            }
            AddReasonF(reasons,
                       "frame pass %u/%u: HDR scene -> SDR/display full-screen pass at %ux%u",
                       frame->pass, frame->passes, frame->width, frame->height);
            AddReasonF(reasons, "%u 2D inputs, %u 3D LUT, %u Pow/Exp/Log",
                       facts.sampled_2d, facts.sampled_3d, facts.module.ops.exp_log);
            return true;
        }
    }
    if (frame->is_dispatch && facts.is_compute && !facts.is_mip_pyramid && !facts.is_3d_compute &&
        FrameLate(frame) && frame->had_hdr_scene && facts.ldr_storage_outputs >= 1 &&
        facts.sampled_2d >= 1 && facts.sampled_2d <= 3 &&
        (facts.module.ops.exp_log > 0 || facts.sampled_3d == 1)) {
        *confidence = 0.85f;
        AddReasonF(reasons,
                   "compute dispatch after pass %u/%u: HDR scene -> LDR storage output at %ux%u",
                   frame->after_pass, frame->passes, frame->width, frame->height);
        return true;
    }
    return false;
}

bool RuleFrameUpscaler(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const FrameFacts* frame = FrameOf(facts);
    if (!FrameUpscales(frame) || !FrameLate(frame) || facts.module.ray_query ||
        facts.module.ray_tracing) {
        return false;
    }
    if (DenoiserKernel(facts)) {
        return false; // RuleDenoiser owns this pass, even when it sits late in the frame.
    }
    if (frame->is_dispatch && facts.is_compute && !facts.is_mip_pyramid && !facts.is_3d_compute &&
        facts.storage_2d >= 1 && facts.sampled_2d >= 1 && facts.module.ops.image_writes >= 1) {
        const bool temporal_or_kernel = facts.sampled_2d >= 3 || facts.module.ops.gathers >= 3 ||
                                        facts.max_image_reads >= 4;
        *confidence = temporal_or_kernel ? 0.90f : 0.82f;
        AddReasonF(reasons, "dispatch after pass %u/%u: input scene %ux%u -> output %ux%u",
                   frame->after_pass, frame->passes, frame->scene_width, frame->scene_height,
                   frame->width, frame->height);
        AddReasonF(reasons, "%u 2D sampled input(s) (%u max reads/input), %u clamps",
                   facts.sampled_2d, facts.max_image_reads, facts.module.ops.clamps);
        return true;
    }
    return false;
}

bool RuleFrameSpatialUpscaler(const Facts& facts, std::vector<std::string>* reasons,
                              float* confidence) {
    const FrameFacts* frame = FrameOf(facts);
    if (!FrameUpscales(frame) || !FrameLate(frame) || frame->is_dispatch || !facts.is_fragment ||
        !frame->fullscreen_triangle || !(facts.fullscreen_fragment || facts.single_uv_fragment) ||
        frame->color_count != 1 || facts.is_blend || facts.sampled_2d == 0 ||
        facts.sampled_3d != 0 || facts.sampled_cube != 0 || facts.module.ray_query ||
        facts.module.ray_tracing) {
        return false;
    }
    if (facts.module.ops.gathers < 3 && facts.max_image_reads < 6 && facts.sampled_2d < 3) {
        return false;
    }
    *confidence = 0.85f;
    AddReasonF(reasons, "frame pass %u/%u: full-screen spatial/temporal upscale %ux%u -> %ux%u",
               frame->pass, frame->passes, frame->scene_width, frame->scene_height, frame->width,
               frame->height);
    return true;
}

bool RuleFrameTaa(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const FrameFacts* frame = FrameOf(facts);
    if (!FrameSameRes(frame) || !FrameLate(frame) || facts.sampled_2d < 3 ||
        facts.sampled_2d > 6 || facts.sampled_3d != 0 || facts.sampled_cube != 0 ||
        facts.module.ray_query || facts.module.ray_tracing) {
        return false;
    }
    if (DenoiserKernel(facts)) {
        return false; // A denoiser with history is not TAA; keep the denoiser verdict.
    }
    const uint32_t image_ops = facts.module.ops.samples + facts.module.ops.image_reads;
    if (image_ops < 5) {
        return false;
    }
    const bool has_temporal_ops =
        facts.module.ops.clamps >= 4 || facts.max_image_reads >= 5 ||
        facts.module.push_bytes > 0 || facts.uniform_buffers > 0;
    if (!has_temporal_ops) {
        return false;
    }
    if (frame->is_dispatch && facts.is_compute && !facts.is_mip_pyramid && !facts.is_3d_compute &&
        facts.storage_2d >= 1 && facts.module.ops.image_writes >= 1) {
        *confidence = 0.88f;
        AddReasonF(reasons,
                   "same-resolution compute temporal pass after pass %u/%u (%ux%u -> %ux%u)",
                   frame->after_pass, frame->passes, frame->scene_width, frame->scene_height,
                   frame->width, frame->height);
        AddReasonF(reasons, "%u 2D inputs, %u lookups, %u clamps", facts.sampled_2d, image_ops,
                   facts.module.ops.clamps);
        return true;
    }
    if (!frame->is_dispatch && facts.is_fragment && frame->fullscreen_triangle &&
        (facts.fullscreen_fragment || facts.single_uv_fragment) && !facts.is_blend &&
        frame->color_count >= 1 && frame->color_count <= 2 &&
        (FrameHdrTarget(facts) || frame->color_count == 2)) {
        *confidence = 0.88f;
        AddReasonF(reasons, "same-resolution temporal pass %u/%u (%ux%u -> %ux%u)", frame->pass,
                   frame->passes, frame->scene_width, frame->scene_height, frame->width,
                   frame->height);
        AddReasonF(reasons, "%u 2D inputs, %u lookups, %u clamps", facts.sampled_2d, image_ops,
                   facts.module.ops.clamps);
        return true;
    }
    return false;
}

bool RuleFrameComposite(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const FrameFacts* frame = FrameOf(facts);
    if (!facts.is_fragment || frame == nullptr || !frame->known || !frame->fullscreen_triangle ||
        !frame->scale_known || frame->scale_x < 0.99f || frame->scale_y < 0.99f ||
        !FrameHdrTarget(facts)) {
        return false;
    }
    if (facts.module.ops.exp_log != 0) {
        return false; // RuleFrameTonemap has the better answer
    }
    *confidence = 0.7f;
    AddReasonF(reasons,
               "frame pass %u/%u: a full-screen triangle into an HDR target the size of the "
               "swapchain",
               frame->pass, frame->passes);
    AddReason(reasons, "composition/blit, not a tone curve (no Pow/Exp/Log)");
    return true;
}

bool RuleFrameShadow(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const FrameFacts* frame = FrameOf(facts);
    if (!facts.is_fragment || frame == nullptr || !frame->known || facts.pipeline == nullptr ||
        frame->color_count != 0 || frame->depth_count == 0 ||
        !IsDepthFormat(facts.pipeline->depth_format)) {
        return false;
    }
    const bool square = frame->width == frame->height && frame->width != 0;
    const bool power_of_two = square && (frame->width & (frame->width - 1)) == 0;
    if (!square || !power_of_two) {
        return false;
    }
    *confidence = 0.92f;
    AddReasonF(reasons, "frame pass %u/%u: square power-of-two depth-only target %ux%u",
               frame->pass, frame->passes, frame->width, frame->height);
    AddReason(reasons, "shadow map or another depth-only render target");
    return true;
}

bool RuleFrameGbuffer(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const FrameFacts* frame = FrameOf(facts);
    if (!facts.is_fragment || frame == nullptr || !frame->known || frame->color_count < 3) {
        return false;
    }
    *confidence = 0.9f;
    AddReasonF(reasons, "frame pass %u/%u has %u colour attachments (G-buffer)",
               frame->pass, frame->passes, frame->color_count);
    return true;
}

bool RuleFrameParticles(const Facts& facts, std::vector<std::string>* reasons, float* confidence) {
    const FrameFacts* frame = FrameOf(facts);
    if (!facts.is_fragment || frame == nullptr || !frame->known || frame->swapchain_target ||
        frame->draws < 16 || !FrameScaleAbout(frame, 0.55f)) {
        return false;
    }
    *confidence = 0.6f;
    AddReasonF(reasons,
               "frame pass %u/%u: %u draw calls in a %ux%u target (at most ~0.55 of the "
               "swapchain)",
               frame->pass, frame->passes, frame->draws, frame->width, frame->height);
    AddReason(reasons, "particles or another many-small-draw effect");
    return true;
}

using RuleFunction = bool (*)(const Facts&, std::vector<std::string>*, float*);

struct Rule {
    const char* role;
    RuleFunction apply;
};

// The table: add roles here, keep each test's reasons short and factual.
constexpr Rule rules[] = {
    {"rt_raygen", RuleRayGen},
    {"rt_hit", RuleRayHit},
    {"rt_trace", RuleRayTrace},
    {"fullscreen_vertex", RuleFullscreenVertex},
    {"depth_only", RuleDepthOnly},
    {"shadow", RuleShadow},
    {"gbuffer", RuleGbuffer},
    {"lighting_composite", RuleLighting},
    {"tonemap", RuleTonemap},
    {"postfx", RulePostfx},
    {"ui_2d", RuleUi},
    {"particles", RuleParticles},
    {"compute_resample", RuleComputeResample},
    {"compute_upscaler", RuleComputeUpscaler},
    {"denoiser", RuleDenoiser},
    {"upscaler", RuleSpatialUpscaler},
    {"taa", RuleTaa},
    {"compute_buffer", RuleComputeBuffer},
    {"compute_pass", RuleComputeGeneric},
    {"hdr_scene", RuleHdrScene},
    // Frame context (BINE_SHADER_FRAMES): the same roles, sharpened by where the shader was used.
    {"ui_2d", RuleFrameUiFinal},
    {"tonemap", RuleFrameTonemap},
    {"compute_upscaler", RuleFrameUpscaler},
    {"upscaler", RuleFrameSpatialUpscaler},
    {"taa", RuleFrameTaa},
    {"postfx", RuleFrameComposite},
    {"shadow", RuleFrameShadow},
    {"gbuffer", RuleFrameGbuffer},
    {"particles", RuleFrameParticles},
};

} // namespace

std::vector<RoleVerdict> Classify(const ModuleInfo& module, const PipelineFacts* pipeline) {
    const Facts facts = Gather(module, pipeline);
    std::vector<RoleVerdict> verdicts;
    for (const Rule& rule : rules) {
        RoleVerdict verdict;
        verdict.role = rule.role;
        if (rule.apply(facts, &verdict.reasons, &verdict.confidence)) {
            verdicts.push_back(std::move(verdict));
        }
    }
    // A role can come from both a static and a frame rule: keep one verdict with the strongest
    // confidence and all reasons.
    std::vector<RoleVerdict> merged;
    for (RoleVerdict& verdict : verdicts) {
        auto it = std::find_if(merged.begin(), merged.end(), [&](const RoleVerdict& other) {
            return other.role == verdict.role;
        });
        if (it == merged.end()) {
            merged.push_back(std::move(verdict));
            continue;
        }
        if (verdict.confidence > it->confidence) {
            it->confidence = verdict.confidence;
        }
        it->reasons.insert(it->reasons.end(), verdict.reasons.begin(), verdict.reasons.end());
    }
    std::stable_sort(merged.begin(), merged.end(),
                     [](const RoleVerdict& a, const RoleVerdict& b) {
                         return a.confidence > b.confidence;
                     });
    if (merged.empty()) {
        merged.push_back(RoleVerdict{"unknown", 0.2f,
                                     {"no heuristic matched this shader's features"}});
    }
    if (merged.size() > 4) {
        merged.resize(4);
    }
    return merged;
}

bool IsDepthFormat(uint32_t format) {
    switch (static_cast<VkFormat>(format)) {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_X8_D24_UNORM_PACK32:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_S8_UINT:
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return true;
    default:
        return false;
    }
}

bool IsHdrFormat(uint32_t format) {
    switch (static_cast<VkFormat>(format)) {
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_R32G32B32_SFLOAT:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
        return true;
    default:
        return false;
    }
}

std::string FormatName(uint32_t format) {
    switch (static_cast<VkFormat>(format)) {
    case VK_FORMAT_UNDEFINED:
        return "UNDEFINED";
    case VK_FORMAT_R8_UNORM:
        return "R8_UNORM";
    case VK_FORMAT_R8G8_UNORM:
        return "R8G8_UNORM";
    case VK_FORMAT_R8G8B8A8_UNORM:
        return "R8G8B8A8_UNORM";
    case VK_FORMAT_R8G8B8A8_SRGB:
        return "R8G8B8A8_SRGB";
    case VK_FORMAT_R8G8B8A8_SNORM:
        return "R8G8B8A8_SNORM";
    case VK_FORMAT_B8G8R8A8_UNORM:
        return "B8G8R8A8_UNORM";
    case VK_FORMAT_B8G8R8A8_SRGB:
        return "B8G8R8A8_SRGB";
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        return "A2B10G10R10_UNORM_PACK32";
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
        return "A2R10G10B10_UNORM_PACK32";
    case VK_FORMAT_R16_UNORM:
        return "R16_UNORM";
    case VK_FORMAT_R16G16_UNORM:
        return "R16G16_UNORM";
    case VK_FORMAT_R16G16B16A16_UNORM:
        return "R16G16B16A16_UNORM";
    case VK_FORMAT_R16_SFLOAT:
        return "R16_SFLOAT";
    case VK_FORMAT_R16G16_SFLOAT:
        return "R16G16_SFLOAT";
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        return "R16G16B16A16_SFLOAT";
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        return "B10G11R11_UFLOAT_PACK32";
    case VK_FORMAT_R32_SFLOAT:
        return "R32_SFLOAT";
    case VK_FORMAT_R32G32_SFLOAT:
        return "R32G32_SFLOAT";
    case VK_FORMAT_R32G32B32_SFLOAT:
        return "R32G32B32_SFLOAT";
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        return "R32G32B32A32_SFLOAT";
    case VK_FORMAT_R8_UINT:
        return "R8_UINT";
    case VK_FORMAT_R16_UINT:
        return "R16_UINT";
    case VK_FORMAT_R16G16_UINT:
        return "R16G16_UINT";
    case VK_FORMAT_R32_UINT:
        return "R32_UINT";
    case VK_FORMAT_R32G32_UINT:
        return "R32G32_UINT";
    case VK_FORMAT_D16_UNORM:
        return "D16_UNORM";
    case VK_FORMAT_X8_D24_UNORM_PACK32:
        return "X8_D24_UNORM_PACK32";
    case VK_FORMAT_D32_SFLOAT:
        return "D32_SFLOAT";
    case VK_FORMAT_S8_UINT:
        return "S8_UINT";
    case VK_FORMAT_D16_UNORM_S8_UINT:
        return "D16_UNORM_S8_UINT";
    case VK_FORMAT_D24_UNORM_S8_UINT:
        return "D24_UNORM_S8_UINT";
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return "D32_SFLOAT_S8_UINT";
    default:
        return "VK_FORMAT_" + std::to_string(format);
    }
}

std::string CompareOpName(uint32_t op) {
    switch (static_cast<VkCompareOp>(op)) {
    case VK_COMPARE_OP_NEVER:
        return "never";
    case VK_COMPARE_OP_LESS:
        return "less";
    case VK_COMPARE_OP_EQUAL:
        return "equal";
    case VK_COMPARE_OP_LESS_OR_EQUAL:
        return "less_or_equal";
    case VK_COMPARE_OP_GREATER:
        return "greater";
    case VK_COMPARE_OP_NOT_EQUAL:
        return "not_equal";
    case VK_COMPARE_OP_GREATER_OR_EQUAL:
        return "greater_or_equal";
    case VK_COMPARE_OP_ALWAYS:
        return "always";
    default:
        return "unknown";
    }
}

std::string TopologyName(uint32_t topology) {
    switch (static_cast<VkPrimitiveTopology>(topology)) {
    case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
        return "point_list";
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
        return "line_list";
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
        return "line_strip";
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
        return "triangle_list";
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
        return "triangle_strip";
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
        return "triangle_fan";
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
        return "line_list_with_adjacency";
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
        return "line_strip_with_adjacency";
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
        return "triangle_list_with_adjacency";
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
        return "triangle_strip_with_adjacency";
    case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST:
        return "patch_list";
    default:
        return "unknown";
    }
}

std::string LoadOpName(uint32_t op) {
    switch (static_cast<VkAttachmentLoadOp>(op)) {
    case VK_ATTACHMENT_LOAD_OP_LOAD:
        return "load";
    case VK_ATTACHMENT_LOAD_OP_CLEAR:
        return "clear";
    case VK_ATTACHMENT_LOAD_OP_DONT_CARE:
        return "dont_care";
    default:
        return "unknown";
    }
}

std::string StoreOpName(uint32_t op) {
    switch (static_cast<VkAttachmentStoreOp>(op)) {
    case VK_ATTACHMENT_STORE_OP_STORE:
        return "store";
    case VK_ATTACHMENT_STORE_OP_DONT_CARE:
        return "dont_care";
    default:
        return "unknown";
    }
}

} // namespace BineShaderMods

namespace BineShaderMods {

bool LooksFullscreenVertex(const ModuleInfo& module) {
    if (module.stage != Stage::Vertex || module.regular_inputs != 0 || !module.position_output) {
        return false;
    }
    for (const Descriptor& descriptor : module.descriptors) {
        if (descriptor.kind == DescriptorKind::StorageBuffer ||
            descriptor.kind == DescriptorKind::TexelBuffer) {
            return false; // vertex pulling
        }
    }
    return true;
}

} // namespace BineShaderMods
