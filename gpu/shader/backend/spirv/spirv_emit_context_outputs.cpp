// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// The SPIR-V module state of one shader: types and constants, the interface (push data,
// builtins, attributes per stage), buffers, images and samplers, LDS, and helper functions
// (10/11-bit floats, DMA reads through the pg table, paged buffer pointers).
#include <numbers>
#include <string_view>
#include <tuple>

#include <spirv/unified1/spirv.hpp11>

#include <boost/container/static_vector.hpp>
#include <fmt/format.h>

#include "common/div_ceil.h"
#include "common/assert.h"
#include "shader/frontend/fetch_shader.h"
#include "shader/ir/attribute.h"
#include "shader/ir/microinstruction.h"
#include "shader/runtime_info.h"
#include "shader/backend/spirv/spirv_emit_context.h"

#include "shader/backend/spirv/spirv_emit_context_util.h"

namespace Shader::Backend::SPIRV {
using Detail::GetAttributeType;
using Detail::NumVertices;


void EmitContext::DefineVertexBlock() {
    std::array<Id, 8> zeros{};
    zeros.fill(f32_zero_value);
    const auto make_output = [&](spv::BuiltIn builtin, Id spv_type) {
        return DefineVariable(spv_type, builtin, spv::StorageClass::Output);
    };
    output_position = make_output(spv::BuiltIn::Position, F32.Get(4));
    const bool clip_emulated = profile.needs_clip_distance_emulation &&
                               hw_stage == HwStage::Vertex && sw_stage == SwStage::Vertex;
    const auto distance_output = [&](spv::BuiltIn builtin) {
        const Id array_type{TypeArray(F32.Get(1), ConstU32(8U))};
        return DefineVariable(array_type, builtin, spv::StorageClass::Output,
                              ConstantComposite(array_type, zeros));
    };
    if (info.stores.GetAny(IR::Attribute::ClipDistance) && !clip_emulated) {
        clip_distances = distance_output(spv::BuiltIn::ClipDistance);
    }
    if (info.stores.GetAny(IR::Attribute::CullDistance)) {
        cull_distances = distance_output(spv::BuiltIn::CullDistance);
    }
    if (info.stores.GetAny(IR::Attribute::PointSize)) {
        output_point_size = make_output(spv::BuiltIn::PointSize, F32.Get(1));
    }
    if (info.stores.GetAny(IR::Attribute::RenderTargetIndex)) {
        output_layer = make_output(spv::BuiltIn::Layer, U32.Get(1));
    }
    if (info.stores.GetAny(IR::Attribute::ViewportIndex)) {
        output_viewport_index = make_output(spv::BuiltIn::ViewportIndex, U32.Get(1));
    }
}

void Shader::Backend::SPIRV::EmitContext::DefineOutputs() {
    switch (sw_stage) {
    default:
        UNREACHABLE();
    case SwStage::Vertex: {
        DefineVertexBlock();
        if (hw_stage == Shader::HwStage::Local) {
            const u32 attrs = Common::AlignUp(runtime_info.hw.ls.ls_stride, 16) >> 4;
            if (attrs != 0) {
                const Id element{TypeArray(F32.Get(4), ConstU32(attrs))};
                output_attr_array = DefineOutput(element, 0);
                Name(output_attr_array, "out_attrs");
            }
            break;
        }
        const bool emulate_clip =
            hw_stage == HwStage::Vertex && profile.needs_clip_distance_emulation &&
            info.stores.GetAny(IR::Attribute::ClipDistance);
        u32 used = 0;
        for (u32 slot = 0; slot < IR::NumParams; ++slot) {
            const IR::Attribute usage{IR::Attribute::Param0 + slot};
            if (!info.stores.GetAny(usage)) {
                continue;
            }
            const u32 width = info.stores.NumComponents(usage);
            const u32 location = slot + (emulate_clip ? 1 : 0);
            const Id spv_id{DefineOutput(F32[width], location)};
            Name(spv_id, fmt::format("out_attr{}", slot));
            output_params[slot] = GetAttributeInfo(::Gcn::NumberFormat::Float, spv_id, width, true);
            ++used;
        }
        if (VertexMotion()) {
            const auto add_motion = [&](Id& target, u32 location, const char* label) {
                target = DefineOutput(F32.Get(4), location);
                Name(target, label);
            };
            add_motion(motion_out_cur, MotionVectors::CurrentLocation, "mv_cur");
            add_motion(motion_out_prev, MotionVectors::PreviousLocation, "mv_prev");
        }
        if (emulate_clip) {
            clip_distances = Id{DefineOutput(F32[MaxEmulatedClipDistances], 0)};
            output_params[used] = GetAttributeInfo(::Gcn::NumberFormat::Float, clip_distances,
                                                   MaxEmulatedClipDistances, true);
            Name(clip_distances, fmt::format("cldist_attr{}", 0));
        }
        break;
    }
    case SwStage::TessellationControl: {
        const auto level_output = [&](bool stored, Id& target, spv::BuiltIn builtin,
                                      u32 count) {
            if (!stored) {
                return;
            }
            const Id array{TypeArray(F32.Get(1), ConstU32(count))};
            target = DefineOutput(array, std::nullopt, builtin);
            Decorate(target, spv::Decoration::Patch);
        };
        level_output(info.stores_tess_level_outer, output_tess_level_outer,
                     spv::BuiltIn::TessLevelOuter, 4U);
        level_output(info.stores_tess_level_inner, output_tess_level_inner,
                     spv::BuiltIn::TessLevelInner, 2U);
        const u32 attrs = Common::AlignUp(runtime_info.sw.tcs.hs_output_cp_stride, 16) >> 4;
        if (attrs != 0) {
            const Id element{TypeArray(F32.Get(4), ConstU32(attrs))};
            const Id patch{
                TypeArray(element, ConstU32(runtime_info.sw.tcs.NumOutputControlPoints()))};
            output_attr_array = DefineOutput(patch, 0);
            Name(output_attr_array, "out_attrs");
        }
        for (size_t patch_slot = 0; patch_slot < 30; ++patch_slot) {
            if (!(info.uses_patches & (1U << patch_slot))) {
                continue;
            }
            const Id patch_output{DefineOutput(F32.Get(4), attrs + patch_slot)};
            Decorate(patch_output, spv::Decoration::Patch);
            Name(patch_output, fmt::format("patch_out{}", patch_slot));
            patches[patch_slot] = patch_output;
        }
        break;
    }
    case SwStage::TessellationEval: {
        DefineVertexBlock();
        for (u32 slot = 0; slot < IR::NumParams; ++slot) {
            const IR::Attribute usage{IR::Attribute::Param0 + slot};
            if (!info.stores.GetAny(usage)) {
                continue;
            }
            const u32 width = info.stores.NumComponents(usage);
            const Id spv_id{DefineOutput(F32[width], slot)};
            Name(spv_id, fmt::format("out_attr{}", slot));
            output_params[slot] = GetAttributeInfo(::Gcn::NumberFormat::Float, spv_id, width, true);
        }
        break;
    }
    case SwStage::Fragment: {
        const auto builtin_output = [&](spv::BuiltIn builtin, Id spv_type) {
            return DefineVariable(spv_type, builtin, spv::StorageClass::Output);
        };
        if (info.stores.Get(IR::Attribute::Depth)) {
            frag_depth = builtin_output(spv::BuiltIn::FragDepth, F32.Get(1));
        }
        if (info.stores.Get(IR::Attribute::SampleMask)) {
            sample_mask = builtin_output(spv::BuiltIn::SampleMask,
                                         TypeArray(U32.Get(1), u32_one_value));
        }
        if (info.stores.Get(IR::Attribute::StencilRef) && profile.supports_shader_stencil_export) {
            stencil_ref = builtin_output(spv::BuiltIn::FragStencilRefEXT, S32.Get(1));
        }
        u32 written = 0;
        for (u32 target = 0; target < IR::NumRenderTargets; ++target) {
            const IR::Attribute usage{IR::Attribute::RenderTarget0 + target};
            if (!info.stores.GetAny(usage)) {
                continue;
            }
            const u32 width = info.stores.NumComponents(usage);
            const ::Gcn::NumberFormat nfmt{runtime_info.hw.fs.color_buffers[target].num_format};
            const Id element{GetAttributeType(*this, nfmt)[width]};
            Id spv_id;
            if (runtime_info.hw.fs.dual_source_blending) {
                spv_id = DefineOutput(element, 0);
                Decorate(spv_id, spv::Decoration::Index, target);
            } else {
                spv_id = DefineOutput(element, target);
            }
            Name(spv_id, fmt::format("frag_color{}", target));
            frag_outputs[target] = GetAttributeInfo(nfmt, spv_id, width, true);
            ++written;
        }
        if (FragmentMotion() && !Sirit::ValidId(frag_outputs[MotionVectors::Output].id)) {
            motion_frag_out = DefineOutput(U32.Get(2), MotionVectors::Output);
            motion_in_cur = DefineInput(F32.Get(4), MotionVectors::CurrentLocation);
            motion_in_prev = DefineInput(F32.Get(4), MotionVectors::PreviousLocation);
            Name(motion_frag_out, "motion_vector");
        }
        // Dual source blending: at most the two sources.
        ASSERT_MSG(!runtime_info.hw.fs.dual_source_blending || written <= 2,
                   "Dual source blending requires at most two MRT exports");
        break;
    }
    case SwStage::Geometry: {
        DefineVertexBlock();
        for (u32 copy_attr = 0; copy_attr < info.gs_copy_data.num_attrs; ++copy_attr) {
            const Id output_id{DefineOutput(F32.Get(4), copy_attr)};
            Name(output_id, fmt::format("out_attr{}", copy_attr));
            output_params[copy_attr] =
                GetAttributeInfo(::Gcn::NumberFormat::Float, output_id, 4, true);
        }
        break;
    }
    case SwStage::Compute:
        break;
    }
}

/// The push constant block (PushData): viewport transform, user data registers, buffer
/// offsets, motion parameter, scene size.
void Shader::Backend::SPIRV::EmitContext::DefinePushDataBlock() {
    const Id struct_type{Name(TypeStruct(F32.Get(1), F32.Get(1), F32.Get(1), F32.Get(1), U32.Get(4), U32.Get(4), U32.Get(4),
                                         U32.Get(4), U32.Get(4), U32.Get(4), U32.Get(2), U32.Get(1), U32.Get(1)),
                              "AuxData")};
    Decorate(struct_type, spv::Decoration::Block);
    struct Member {
        u32 index;
        const char* name;
        u32 offset;
    };
    static constexpr std::array Members{
        Member{PushData::XOffsetIndex, "xoffset", 0U},
        Member{PushData::YOffsetIndex, "yoffset", 4U},
        Member{PushData::XScaleIndex, "xscale", 8U},
        Member{PushData::YScaleIndex, "yscale", 12U},
        Member{PushData::UdRegsIndex + 0, "ud_regs0", 16U},
        Member{PushData::UdRegsIndex + 1, "ud_regs1", 32U},
        Member{PushData::UdRegsIndex + 2, "ud_regs2", 48U},
        Member{PushData::UdRegsIndex + 3, "ud_regs3", 64U},
        Member{PushData::BufOffsetIndex + 0, "buf_offsets0", 80U},
        Member{PushData::BufOffsetIndex + 1, "buf_offsets1", 96U},
        Member{PushData::BufOffsetIndex + 2, "buf_offsets2", 112U},
        Member{PushData::MotionParamIndex, "motion_param", 120U},
        Member{PushData::SceneSizeIndex, "scene_size", 124U},
    };
    for (const Member& field : Members) {
        MemberName(struct_type, field.index, field.name);
        MemberDecorate(struct_type, field.index, spv::Decoration::Offset, field.offset);
    }
    Name(push_data_block = DefineVar(struct_type, spv::StorageClass::PushConstant), "push_data");
    interfaces.push_back(push_data_block);
}

EmitContext::BufferSpv EmitContext::DefineBuffer(bool written, bool coherent, u32 shift,
                                                 BufferType kind, Id element_type) {
    const Id runtime_array{TypeRuntimeArray(element_type)};
    // (Types are shared between buffers: decorate them once.)
    const Id block{TypeStruct(runtime_array)};
    const bool seen =
        std::ranges::find(buf_type_ids, runtime_array.value, &Id::value) != buf_type_ids.end();
    if (!seen) {
        Decorate(runtime_array, spv::Decoration::ArrayStride, 1u << shift);
        Decorate(block, spv::Decoration::Block);
        MemberName(block, 0, "data");
        MemberDecorate(block, 0, spv::Decoration::Offset, 0U);
        buf_type_ids.push_back(runtime_array);
    }
    constexpr auto storage_class = spv::StorageClass::StorageBuffer;
    const Id block_pointer{TypePointer(storage_class, block)};
    const Id element_pointer = TypePointer(storage_class, element_type);
    const Id spv_id{AddGlobalVariable(block_pointer, storage_class)};
    Decorate(spv_id, spv::Decoration::Binding, binding.unified);
    Decorate(spv_id, spv::Decoration::DescriptorSet, 0U);
    if (!written) {
        Decorate(spv_id, spv::Decoration::NonWritable);
    } else if (coherent) {
        // Shared between invocations (V# MTYPE): no caching across barriers.
        Decorate(spv_id, spv::Decoration::Coherent);
    }
    struct NamedBuffer {
        BufferType kind;
        const char* label;
    };
    static constexpr std::array named{
        NamedBuffer{BufferType::GdsBuffer, "gds_buffer"},
        NamedBuffer{BufferType::Flatbuf, "srt_flatbuf"},
        NamedBuffer{BufferType::ClipPlanes, "clip_planes"},
        NamedBuffer{BufferType::BdaPagetable, "bda_pagetable"},
        NamedBuffer{BufferType::FaultBuffer, "fault_buffer"},
        NamedBuffer{BufferType::SharedMemory, "ssbo_shmem"},
    };
    const auto found = std::ranges::find_if(named, [kind](const NamedBuffer& entry) {
        return entry.kind == kind;
    });
    if (found != named.end()) {
        Name(spv_id, found->label);
    } else {
        Name(spv_id, fmt::format("ssbo_{}", SlotAt(binding.buffer, 0)));
    }
    interfaces.push_back(spv_id);
    return {spv_id, element_pointer};
}

void EmitContext::DefineBuffers() {
    for (const auto& res : info.buffers) {
        const auto sharp = res.GetSharp(info);
        // MTYPE 3: shared between invocations (and LDS lowered to a buffer).
        const bool is_coherent =
            res.buffer_type == BufferType::SharedMemory || sharp.mtype == 3;

        if (res.buffer_type == BufferType::Flatbuf) {
            flatbuf_index = buffers.size();
        } else if (res.buffer_type == BufferType::BdaPagetable) {
            bda_pagetable_index = buffers.size();
        } else if (res.buffer_type == BufferType::FaultBuffer) {
            fault_buffer_index = buffers.size();
        }

        // One view per element spv_type the shader uses.
        auto& view = buffers.emplace_back(TakeSlot(binding.buffer), res.buffer_type);
        // BB_LAYER_MEMORY: the descriptor holds the pg table rec (read as U32).
        view.paged = res.buffer_type == BufferType::Guest &&
                           IsPagedBuffer(profile.paged_buffers, sharp, res.is_formatted,
                                         info.pgm_hash);
        if (view.paged) {
            view.Alias(PointerType::U32) =
                DefineBuffer(false, false, 2, res.buffer_type, U32.Get(1));
            ++binding.unified;
            continue;
        }
        if (True(res.used_types & IR::Type::U64)) {
            view.Alias(PointerType::U64) =
                DefineBuffer(res.is_written, is_coherent, 3, res.buffer_type, U64);
        }
        if (True(res.used_types & IR::Type::U32)) {
            view.Alias(PointerType::U32) =
                DefineBuffer(res.is_written, is_coherent, 2, res.buffer_type, U32.Get(1));
        }
        if (True(res.used_types & IR::Type::F32)) {
            view.Alias(PointerType::F32) =
                DefineBuffer(res.is_written, is_coherent, 2, res.buffer_type, F32.Get(1));
        }
        if (True(res.used_types & IR::Type::U16)) {
            view.Alias(PointerType::U16) =
                DefineBuffer(res.is_written, is_coherent, 1, res.buffer_type, U16);
        }
        if (True(res.used_types & IR::Type::U8)) {
            view.Alias(PointerType::U8) =
                DefineBuffer(res.is_written, is_coherent, 0, res.buffer_type, U8);
        }
        ++binding.unified;
    }
}

/// The SPIR-V format of a storage image used with atomics (others are read without format).
spv::ImageFormat GetFormat(const ::Gcn::Image& image) {
    using ::Gcn::DataFormat;
    using ::Gcn::NumberFormat;
    struct Entry {
        DataFormat data_format;
        NumberFormat num_format;
        spv::ImageFormat format;
    };
    static constexpr std::array Formats{
        Entry{DataFormat::Format32, NumberFormat::Uint, spv::ImageFormat::R32ui},
        Entry{DataFormat::Format32, NumberFormat::Sint, spv::ImageFormat::R32i},
        Entry{DataFormat::Format32, NumberFormat::Float, spv::ImageFormat::R32f},
        Entry{DataFormat::Format32_32, NumberFormat::Float, spv::ImageFormat::Rg32f},
        Entry{DataFormat::Format32_32, NumberFormat::Uint, spv::ImageFormat::Rg32ui},
        Entry{DataFormat::Format32_32_32_32, NumberFormat::Uint, spv::ImageFormat::Rgba32ui},
        Entry{DataFormat::Format16, NumberFormat::Float, spv::ImageFormat::R16f},
        Entry{DataFormat::Format16, NumberFormat::Uint, spv::ImageFormat::R16ui},
        Entry{DataFormat::Format16_16, NumberFormat::Float, spv::ImageFormat::Rg16f},
        Entry{DataFormat::Format16_16, NumberFormat::Snorm, spv::ImageFormat::Rg16Snorm},
        Entry{DataFormat::Format8_8, NumberFormat::Unorm, spv::ImageFormat::Rg8},
        Entry{DataFormat::Format16_16_16_16, NumberFormat::Float, spv::ImageFormat::Rgba16f},
        Entry{DataFormat::Format16_16_16_16, NumberFormat::Unorm, spv::ImageFormat::Rgba16},
        Entry{DataFormat::Format8, NumberFormat::Unorm, spv::ImageFormat::R8},
        Entry{DataFormat::Format8_8_8_8, NumberFormat::Unorm, spv::ImageFormat::Rgba8},
        Entry{DataFormat::Format8_8_8_8, NumberFormat::Uint, spv::ImageFormat::Rgba8ui},
        Entry{DataFormat::Format10_11_11, NumberFormat::Float, spv::ImageFormat::R11fG11fB10f},
        Entry{DataFormat::Format32_32_32_32, NumberFormat::Float, spv::ImageFormat::Rgba32f},
    };
    for (const Entry& entry : Formats) {
        if (image.GetDataFmt() == entry.data_format && image.GetNumberFmt() == entry.num_format) {
            return entry.format;
        }
    }
    UNREACHABLE_MSG("Unknown storage format data_format={}, num_format={}", image.GetDataFmt(),
                    image.GetNumberFmt());
}

Id ImageType(EmitContext& context, const ImageResource& res, Id sampled_type) {
    const auto image = res.GetSharp(context.info);
    const auto format = res.is_atomic ? GetFormat(image) : spv::ImageFormat::Unknown;
    const auto spv_type = image.GetViewType(res.is_array);
    const u32 sampled = res.is_written ? 2 : 1;
    switch (spv_type) {
    case ::Gcn::ImageType::Color1D:
        return context.TypeImage(sampled_type, spv::Dim::Dim1D, false, false, false, sampled, format);
    case ::Gcn::ImageType::Color1DArray:
        return context.TypeImage(sampled_type, spv::Dim::Dim1D, false, true, false, sampled, format);
    case ::Gcn::ImageType::Color2D:
        return context.TypeImage(sampled_type, spv::Dim::Dim2D, false, false, false, sampled, format);
    case ::Gcn::ImageType::Color2DArray:
        return context.TypeImage(sampled_type, spv::Dim::Dim2D, false, true, false, sampled, format);
    case ::Gcn::ImageType::Color2DMsaa:
        return context.TypeImage(sampled_type, spv::Dim::Dim2D, false, false, true, sampled, format);
    case ::Gcn::ImageType::Color3D:
        return context.TypeImage(sampled_type, spv::Dim::Dim3D, false, false, false, sampled, format);
    default:
        break;
    }
    UNREACHABLE_MSG("Invalid texture spv_type {}", spv_type);
}

void Shader::Backend::SPIRV::EmitContext::DefineImagesAndSamplers() {
    const auto image_pointer = [&](Id pointee) {
        return TypePointer(spv::StorageClass::UniformConstant, pointee);
    };
    for (const auto& image_res : info.images) {
        const auto descriptor = image_res.GetSharp(info);
        const auto num_format = descriptor.GetNumberFmt();
        const bool integer = ::Gcn::IsInteger(num_format);
        const bool storage = image_res.is_written;
        const auto mip_mode = image_res.mip_fallback_mode;
        const VectorIds& component_types = GetAttributeType(*this, num_format);
        const Id sample_type = component_types[1];
        const Id spv_image{ImageType(*this, image_res, sample_type)};

        const u32 view_count = image_res.NumBindings(info);
        Id pointee = spv_image;
        if (mip_mode == MipStorageFallbackMode::DynamicIndex) {
            pointee = TypeArray(pointee, ConstU32(view_count));
        }

        const Id object{AddGlobalVariable(image_pointer(pointee),
                                          spv::StorageClass::UniformConstant)};
        const u32 slot = binding.unified;
        binding.unified += view_count;
        Decorate(object, spv::Decoration::Binding, slot);
        Decorate(object, spv::Decoration::DescriptorSet, 0U);
        const char* kind = "img";
        Name(object, fmt::format("{}_{}{}", hw_stage, kind, images.size()));
        const Id sampled = storage ? sample_type : TypeSampledImage(spv_image);
        images.push_back({
            .data_types = &component_types,
            .id = object,
            .sampled_type = sampled,
            .image_type = spv_image,
            .view_type = descriptor.GetViewType(image_res.is_array),
            .is_integer = integer,
            .is_storage = storage,
            .mip_fallback_mode = mip_mode,
        });
        interfaces.push_back(object);
    }
    const bool any_atomic = std::ranges::any_of(info.images, [](const ImageResource& entry) {
        return entry.is_atomic;
    });
    if (any_atomic) {
        const auto image_ptr = [&](Id component) {
            return TypePointer(spv::StorageClass::Image, component);
        };
        image_u32 = image_ptr(U32.Get(1));
        image_f32 = image_ptr(F32.Get(1));
    }
    if (!info.samplers.empty()) {
        sampler_type = TypeSampler();
        sampler_pointer_type = image_pointer(sampler_type);
        for (const auto& sampler_res : info.samplers) {
            const Id object{
                AddGlobalVariable(sampler_pointer_type, spv::StorageClass::UniformConstant)};
            Decorate(object, spv::Decoration::Binding, binding.unified++);
            Decorate(object, spv::Decoration::DescriptorSet, 0U);
            Name(object, fmt::format("{}_{}{}", hw_stage, "samp", samplers.size()));
            samplers.push_back(object);
            interfaces.push_back(object);
        }
    }
}

void Shader::Backend::SPIRV::EmitContext::DefineSharedMemory() {
    const auto type_count = std::popcount(static_cast<u32>(info.shared_types));
    if (type_count == 0) {
        return;
    }
    ASSERT(info.hw_stage == HwStage::Compute);
    const u32 lds_bytes =
        runtime_info.hw.cs.shared_memory_size + info.shared_memory_scratch_size;

    const auto make_type = [&](IR::Type usage, Id scalar, u32 element_bytes,
                               std::string_view label) -> std::tuple<Id, Id, Id> {
        if (!True(info.shared_types & usage)) {
            return {};
        }
        const u32 element_count{Common::DivCeil(lds_bytes, element_bytes)};
        const Id array{TypeArray(scalar, ConstU32(element_count))};
        const bool aliased = type_count > 1;
        Id block = array;
        if (aliased) {
            block = TypeStruct(array);
            Decorate(block, spv::Decoration::Block);
            MemberDecorate(block, 0u, spv::Decoration::Offset, 0u);
            Decorate(array, spv::Decoration::ArrayStride, element_bytes);
        }
        const Id block_pointer = TypePointer(spv::StorageClass::Workgroup, block);
        const Id element_pointer = TypePointer(spv::StorageClass::Workgroup, scalar);
        const Id variable = AddGlobalVariable(block_pointer, spv::StorageClass::Workgroup);
        Name(variable, label);
        interfaces.push_back(variable);
        if (aliased) {
            Decorate(variable, spv::Decoration::Aliased);
        }
        return {variable, element_pointer, block_pointer};
    };
    struct SharedType {
        IR::Type usage;
        Id scalar;
        u32 bytes;
        const char* label;
        Id EmitContext::*memory;
        Id EmitContext::*info_id;
        Id EmitContext::*pointer;
    };
    const std::array shared{
        SharedType{IR::Type::U16, U16, 2u, "shared_mem_u16", &EmitContext::shared_memory_u16,
                   &EmitContext::shared_u16, &EmitContext::shared_memory_u16_type},
        SharedType{IR::Type::U32, U32.Get(1), 4u, "shared_mem_u32",
                   &EmitContext::shared_memory_u32, &EmitContext::shared_u32,
                   &EmitContext::shared_memory_u32_type},
        SharedType{IR::Type::U64, U64, 8u, "shared_mem_u64", &EmitContext::shared_memory_u64,
                   &EmitContext::shared_u64, &EmitContext::shared_memory_u64_type},
    };
    for (const SharedType& entry : shared) {
        std::tie(this->*entry.memory, this->*entry.info_id, this->*entry.pointer) =
            make_type(entry.usage, entry.scalar, entry.bytes, entry.label);
    }
}

/// F32 to an unsigned float with a 5-bit exponent (11 or 10 bits): zero for negatives,
/// NaN/infinity kept, denormals below 2^-14, overflowing mantissas rounding up the exponent.
Id Shader::Backend::SPIRV::EmitContext::DefineFloat32ToUfloatM5(
    u32 frac_bits, const std::string_view label) {
    const auto function_type{TypeFunction(U32.Get(1), F32.Get(1))};
    const auto function{OpFunction(U32.Get(1), spv::FunctionControlMask::MaskNone, function_type)};
    const auto input_value{OpFunctionParameter(F32.Get(1))};
    Name(function, label);
    AddLabel();

    const auto raw_value{OpBitcast(U32.Get(1), input_value)};
    const auto exponent{
        OpBitcast(S32.Get(1), OpBitFieldSExtract(U32.Get(1), raw_value, ConstU32(23U), ConstU32(8U)))};
    const auto sign{OpBitFieldUExtract(U32.Get(1), raw_value, ConstU32(31U), ConstU32(1U))};

    const auto is_zero{OpLogicalOr(U1.Get(1), OpIEqual(U1.Get(1), raw_value, ConstU32(0U)),
                                   OpIEqual(U1.Get(1), sign, ConstU32(1U)))};
    const auto is_nan{OpIsNan(U1.Get(1), input_value)};
    const auto is_inf{OpIsInf(U1.Get(1), input_value)};
    const auto is_denorm{OpSLessThanEqual(U1.Get(1), exponent, ConstS32(-15))};

    const auto denorm_mantissa{OpConvertFToU(
        U32.Get(1),
        OpRoundEven(F32.Get(1), OpFMul(F32.Get(1), input_value,
                                   ConstF32(static_cast<float>(1 << (frac_bits + 14))))))};
    const auto denorm_overflow{
        OpINotEqual(U1.Get(1), OpShiftRightLogical(U32.Get(1), denorm_mantissa, ConstU32(frac_bits)),
                    ConstU32(0U))};
    const auto denorm{
        OpSelect(U32.Get(1), denorm_overflow, ConstU32(1U << frac_bits), denorm_mantissa)};

    const auto norm_mantissa{OpConvertFToU(
        U32.Get(1),
        OpRoundEven(F32.Get(1),
                    OpLdexp(F32.Get(1), input_value,
                            OpISub(S32.Get(1), ConstS32(static_cast<int>(frac_bits)), exponent))))};
    const auto norm_overflow{
        OpUGreaterThanEqual(U1.Get(1), norm_mantissa, ConstU32(2U << frac_bits))};
    const auto norm_final_mantissa{OpBitwiseAnd(
        U32.Get(1),
        OpSelect(U32.Get(1), norm_overflow, OpShiftRightLogical(U32.Get(1), norm_mantissa, ConstU32(1U)),
                 norm_mantissa),
        ConstU32((1U << frac_bits) - 1))};
    const auto norm_final_exponent{OpBitcast(
        U32.Get(1),
        OpIAdd(S32.Get(1),
               OpSelect(S32.Get(1), norm_overflow, OpIAdd(S32.Get(1), exponent, ConstS32(1)), exponent),
               ConstS32(15)))};
    const auto norm{OpBitFieldInsert(U32.Get(1), norm_final_mantissa, norm_final_exponent,
                                     ConstU32(frac_bits), ConstU32(5U))};

    const auto result{OpSelect(U32.Get(1), is_zero, ConstU32(0U),
                               OpSelect(U32.Get(1), is_nan, ConstU32(31u << frac_bits | 1U),
                                        OpSelect(U32.Get(1), is_inf, ConstU32(31U << frac_bits),
                                                 OpSelect(U32.Get(1), is_denorm, denorm, norm))))};

    OpReturnValue(result);
    OpFunctionEnd();
    return function;
}

/// An unsigned float with a 5-bit exponent to F32.
Id EmitContext::DefineUfloatM5ToFloat32(u32 frac_bits, const std::string_view name) {
    const auto function_type{TypeFunction(F32.Get(1), U32.Get(1))};
    const auto function{OpFunction(F32.Get(1), spv::FunctionControlMask::MaskNone, function_type)};
    const auto input_value{OpFunctionParameter(U32.Get(1))};
    Name(function, name);
    AddLabel();

    const Id exponent{OpBitFieldUExtract(U32.Get(1), input_value, ConstU32(frac_bits), ConstU32(5U))};
    const Id mantissa{OpBitFieldUExtract(U32.Get(1), input_value, ConstU32(0U), ConstU32(frac_bits))};
    const Id mantissa_f{OpConvertUToF(F32.Get(1), mantissa)};
    const Id a{OpSelect(F32.Get(1), OpINotEqual(U1.Get(1), mantissa, u32_zero_value),
                        OpFMul(F32.Get(1), ConstF32(1.f / (1 << (14 + frac_bits))), mantissa_f),
                        f32_zero_value)};
    const Id b{OpBitcast(F32.Get(1), OpBitwiseOr(U32.Get(1), mantissa, ConstU32(0x7f800000U)))};
    const Id exponent_c{OpISub(U32.Get(1), exponent, ConstU32(15U))};
    const Id scale_a{
        OpFDiv(F32.Get(1), ConstF32(1.f),
               OpConvertUToF(F32.Get(1), OpShiftLeftLogical(U32.Get(1), u32_one_value,
                                                        OpSNegate(U32.Get(1), exponent_c))))};
    const Id scale_b{OpConvertUToF(F32.Get(1), OpShiftLeftLogical(U32.Get(1), u32_one_value, exponent_c))};
    const Id scale{
        OpSelect(F32.Get(1), OpSLessThan(U1.Get(1), exponent_c, u32_zero_value), scale_a, scale_b)};
    const Id c{OpFMul(F32.Get(1), scale,
                      OpFAdd(F32.Get(1), ConstF32(1.f),
                             OpFDiv(F32.Get(1), mantissa_f, ConstF32(f32(1 << frac_bits)))))};
    const Id result{OpSelect(F32.Get(1), OpIEqual(U1.Get(1), exponent, u32_zero_value), a,
                             OpSelect(F32.Get(1), OpIEqual(U1.Get(1), exponent, ConstU32(31U)), b, c))};
    OpReturnValue(result);
    OpFunctionEnd();
    return function;
}

/// DMA: the host address of a guest address through the pg table; on a pg not resident,
/// the fault buffer gets the pg's bit and the result is 0.
Id Shader::Backend::SPIRV::EmitContext::DefineGetBdaPointer() {
    const auto page_shift{Constant(U64, static_cast<u64>(profile.sparse_page_shift))};
    const auto bit_mask64{
        Constant(U64, static_cast<u64>((1u << profile.sparse_page_shift) - 1))};

    const auto function_type{TypeFunction(U64, U64)};
    const auto function{OpFunction(U64, spv::FunctionControlMask::MaskNone, function_type)};
    const auto address{OpFunctionParameter(U64)};
    Name(function, "get_bda_pointer");
    AddLabel();

    const auto fault_block{OpLabel()};
    const auto resident_block{OpLabel()};
    const auto join_block{OpLabel()};

    const auto pg{OpShiftRightLogical(U64, address, page_shift)};
    const auto page32{OpUConvert(U32.Get(1), pg)}; // the fault buffer's bit (all of the space)
    // The table covers [PageTableBase, +PageTableSpan) only: outside it, not resident.
    const auto window{OpISub(U64, address, Constant(U64, PageTableBase))};
    const auto in_window{OpULessThan(U1.Get(1), window, Constant(U64, PageTableSpan))};
    const auto entry_index{OpSelect(
        U32.Get(1), in_window, OpUConvert(U32.Get(1), OpShiftRightLogical(U64, window, page_shift)),
        u32_zero_value)};
    const auto& table_buffer{buffers[bda_pagetable_index]};
    const auto [table_id, table_pointer] = table_buffer.Alias(PointerType::U64);
    const auto table_address{OpAccessChain(table_pointer, table_id, u32_zero_value, entry_index)};
    const auto table_entry{OpSelect(U64, in_window, OpLoad(U64, table_address), u64_zero_value)};

    const auto missing{OpIEqual(U1.Get(1), table_entry, u64_zero_value)};
    OpSelectionMerge(join_block, spv::SelectionControlMask::MaskNone);
    OpBranchConditional(missing, fault_block, resident_block);

    AddLabel(fault_block);
    const auto& faults{buffers[fault_buffer_index]};
    const auto [fault_id, fault_pointer] = faults.Alias(PointerType::U32);
    const auto fault_word{OpShiftRightLogical(U32.Get(1), page32, ConstU32(5U))};
    const auto fault_bit{OpBitwiseAnd(U32.Get(1), page32, ConstU32(31U))};
    const auto bit_mask{OpShiftLeftLogical(U32.Get(1), u32_one_value, fault_bit)};
    const auto fault_address{
        OpAccessChain(fault_pointer, fault_id, u32_zero_value, fault_word)};
    const auto bits{OpLoad(U32.Get(1), fault_address)};
    const auto bits_set{OpBitwiseOr(U32.Get(1), bits, bit_mask)};
    OpStore(fault_address, bits_set);

    const auto missing_result{u64_zero_value};
    OpBranch(join_block);

    AddLabel(resident_block);
    const auto page_offset{OpBitwiseAnd(U64, address, bit_mask64)};
    const auto physical{OpIAdd(U64, table_entry, page_offset)};
    OpBranch(join_block);

    AddLabel(join_block);
    const auto pointer{OpPhi(U64, physical, resident_block, missing_result, fault_block)};
    OpReturnValue(pointer);
    OpFunctionEnd();
    return function;
}

/// A constant read through a 64-bit pointer: by DMA, or else the flat user data slot (or 0).
Id Shader::Backend::SPIRV::EmitContext::DefineReadConst(bool dynamic) {
    const auto function_type =
        dynamic ? TypeFunction(U32.Get(1), U32.Get(2), U32.Get(1))
                : TypeFunction(U32.Get(1), U32.Get(2), U32.Get(1), U32.Get(1));
    const auto function{OpFunction(U32.Get(1), spv::FunctionControlMask::MaskNone, function_type)};
    const auto packed{OpFunctionParameter(U32.Get(2))};
    const auto dword_offset{OpFunctionParameter(U32.Get(1))};
    const auto flat_slot{!dynamic ? OpFunctionParameter(U32.Get(1)) : Id{}};
    Name(function, dynamic ? "read_const_dynamic" : "read_const");
    AddLabel();

    const auto low{OpUConvert(U64, OpCompositeExtract(U32.Get(1), packed, 0))};
    const auto high{OpUConvert(U64, OpCompositeExtract(U32.Get(1), packed, 1))};
    const auto high_shifted{OpShiftLeftLogical(U64, high, ConstU32(32U))};
    const auto guest{OpBitwiseOr(U64, low, high_shifted)};
    const auto byte_offset{OpShiftLeftLogical(U32.Get(1), dword_offset, ConstU32(2U))};
    const auto address{OpIAdd(U64, guest, OpUConvert(U64, byte_offset))};

    const auto dword = EmitDwordMemoryRead(address, [&]() {
        return dynamic ? u32_zero_value : EmitFlatbufferLoad(flat_slot);
    });

    OpReturnValue(dword);
    OpFunctionEnd();
    return function;
}

void Shader::Backend::SPIRV::EmitContext::DefineFunctions() {
    const bool pack = info.uses_pack_10_11_11;
    const bool unpack = info.uses_unpack_10_11_11;
    if (pack) {
        f32_to_uf11 = DefineFloat32ToUfloatM5(6, "f32_to_uf11");
        f32_to_uf10 = DefineFloat32ToUfloatM5(5, "f32_to_uf10");
    }
    if (unpack) {
        const auto make_unpack = [&](u32 bits, const char* label) {
            return DefineUfloatM5ToFloat32(bits, label);
        };
        uf11_to_f32 = make_unpack(6, "uf11_to_f32");
        uf10_to_f32 = make_unpack(5, "uf10_to_f32");
    }
    get_bda_pointer = info.uses_dma ? DefineGetBdaPointer() : Id{};

    const bool immediate = True(info.readconst_types & Info::ReadConstType::Immediate);
    const bool dynamic = True(info.readconst_types & Info::ReadConstType::Dynamic);
    if (immediate) {
        LOG_DEBUG(Render_Recompiler, "Shader {:#x} reads an immediate constant", info.pgm_hash);
        read_const = DefineReadConst(false);
    }
    if (dynamic) {
        LOG_DEBUG(Render_Recompiler, "Shader {:#x} reads a dynamic constant", info.pgm_hash);
        read_const_dynamic = DefineReadConst(true);
    }
}


Id EmitContext::PhysicalPointer(Id pointee) {
    auto [it, added] = physical_pointer_types.try_emplace(pointee.value);
    if (added) {
        it->second = TypePointer(spv::StorageClass::PhysicalStorageBuffer, pointee);
    }
    return it->second;
}

namespace {

/// The rec: {guest address lo, hi, size, write-through, trash address lo, hi,
///              guest pg-table start (entries), reserved}.
EmitContext::BufferDefinition::PagedRecord LoadPagedRecord(
    EmitContext& context, const EmitContext::BufferDefinition& buffer) {
    const auto [rec, record_pointer] = buffer.Alias(EmitContext::PointerType::U32);
    const auto word = [&](u32 i) {
        return context.OpLoad(context.U32.Get(1), context.OpAccessChain(record_pointer, rec,
                                                        context.u32_zero_value, context.ConstU32(i)));
    };
    const auto wide = [&](Id lo, Id hi) {
        return context.OpBitwiseOr(context.U64, context.OpUConvert(context.U64, lo),
                               context.OpShiftLeftLogical(context.U64, context.OpUConvert(context.U64, hi),
                                                      context.ConstU32(32U)));
    };
    return {.base = wide(word(0), word(1)),
            .size = word(2),
            .write = word(3),
            .trash = wide(word(4), word(5)),
            .table_start = word(6)};
}

} // Anonymous namespace

void EmitContext::DefinePagedRecords() {
    for (auto& buffer : buffers) {
        if (buffer.paged) {
            buffer.record = LoadPagedRecord(*this, buffer);
        }
    }
}

EmitContext::PagedAccess EmitContext::PagedPointer(const BufferDefinition& buffer, Id byte_offset,
                                                   u32 access_bytes, Id pointee, bool guest_write) {
    if (access_bytes == 4) {
        return PagedDwords(buffer, byte_offset, 1, pointee, guest_write)[0];
    }
    // Programs without a prologue (none known) read the rec here.
    const auto rec =
        Sirit::ValidId(buffer.record.base) ? buffer.record : LoadPagedRecord(*this, buffer);
    // Within the buffer: offset < size and offset + access <= size (PS4 range checking: reads
    // outside give zero, writes outside are dropped).
    // Subtraction avoids accepting a wrapped offset + access_bytes at the 4 GiB boundary.
    Id in_range = OpLogicalAnd(
        U1.Get(1), OpULessThanEqual(U1.Get(1), ConstU32(access_bytes), rec.size),
        OpULessThanEqual(U1.Get(1), byte_offset, OpISub(U32.Get(1), rec.size, ConstU32(access_bytes))));
    if (guest_write) {
        in_range = OpLogicalAnd(U1.Get(1), in_range, OpINotEqual(U1.Get(1), rec.write, u32_zero_value));
    }
    const Id address = OpIAdd(U64, rec.base, OpUConvert(U64, byte_offset));
    const u32 shift = profile.sparse_page_shift;
    // The table covers [PageTableBase, +PageTableSpan) only: outside it, as out of range.
    const Id window = OpISub(U64, address, Constant(U64, PageTableBase));
    in_range = OpLogicalAnd(U1.Get(1), in_range,
                            OpULessThan(U1.Get(1), window, Constant(U64, PageTableSpan)));
    const Id pg =
        OpUConvert(U32.Get(1), OpShiftRightLogical(U64, window, Constant(U64, u64{shift})));
    const auto [table, table_pointer] = buffers[bda_pagetable_index].Alias(PointerType::U64);
    const Id table_index = guest_write ? OpIAdd(U32.Get(1), pg, rec.table_start) : pg;
    // Reject the access before indexing too: a wrapped/out-of-range offset can address a pg
    // beyond the table, even though the final pointer would select trash.
    const Id safe_index = OpSelect(U32.Get(1), in_range, table_index, u32_zero_value);
    const Id entry = OpLoad(U64, OpAccessChain(table_pointer, table, u32_zero_value, safe_index));
    const Id guard = OpLogicalAnd(U1.Get(1), in_range, OpINotEqual(U1.Get(1), entry, u64_zero_value));
    const Id in_page = OpBitwiseAnd(U64, address, Constant(U64, (u64{1} << shift) - 1));
    const Id target = OpSelect(U64, guard, OpIAdd(U64, entry, in_page), rec.trash);
    return {OpConvertUToPtr(PhysicalPointer(pointee), target), guard};
}

boost::container::static_vector<EmitContext::PagedAccess, 4> EmitContext::PagedDwords(
    const BufferDefinition& buffer, Id byte_offset, u32 count, Id pointee, bool guest_write) {
    ASSERT(count >= 1 && count <= 4);
    const auto rec =
        Sirit::ValidId(buffer.record.base) ? buffer.record : LoadPagedRecord(*this, buffer);
    const u32 shift = profile.sparse_page_shift;
    const auto [table, table_pointer] = buffers[bda_pagetable_index].Alias(PointerType::U64);
    const Id write_on =
        guest_write ? OpINotEqual(U1.Get(1), rec.write, u32_zero_value) : Id{};
    // The pg of a guest address (in the table's window or not) and its entry. The index is
    // checked against the window only: the buffer's range is checked per dword below, and a dword
    // in range shares its pg (and so its window) with the first or the last one.
    struct Lookup {
        Id window;
        Id pg;
        Id entry;
    };
    const auto lookup = [&](Id address) {
        const Id window = OpISub(U64, address, Constant(U64, PageTableBase));
        const Id in_window = OpULessThan(U1.Get(1), window, Constant(U64, PageTableSpan));
        const Id pg =
            OpUConvert(U32.Get(1), OpShiftRightLogical(U64, window, Constant(U64, u64{shift})));
        const Id table_index = guest_write ? OpIAdd(U32.Get(1), pg, rec.table_start) : pg;
        const Id safe_index = OpSelect(U32.Get(1), in_window, table_index, u32_zero_value);
        const Id entry =
            OpLoad(U64, OpAccessChain(table_pointer, table, u32_zero_value, safe_index));
        return Lookup{window, pg, entry};
    };
    const Id first_address = OpIAdd(U64, rec.base, OpUConvert(U64, byte_offset));
    const Lookup first = lookup(first_address);
    // 4-aligned dwords: up to 16 bytes, so at most two pages (the first and the last dword's).
    const Lookup last =
        count == 1 ? first
                   : lookup(OpIAdd(U64, first_address, Constant(U64, u64{(count - 1) * 4})));
    const Id page_mask = Constant(U64, (u64{1} << shift) - 1);
    const Id dword_limit = OpISub(U32.Get(1), rec.size, ConstU32(4U));
    const Id fits_dword = OpULessThanEqual(U1.Get(1), ConstU32(4U), rec.size);
    const Id pointer_type = PhysicalPointer(pointee);
    boost::container::static_vector<PagedAccess, 4> accesses;
    for (u32 i = 0; i < count; ++i) {
        const Id offset_i = i == 0 ? byte_offset : OpIAdd(U32.Get(1), byte_offset, ConstU32(i * 4));
        const Id address_i =
            i == 0 ? first_address : OpIAdd(U64, first_address, Constant(U64, u64{i * 4}));
        // Within the buffer (PS4 range checking per dword: reads outside give zero, writes
        // outside are dropped); subtraction avoids a wrapped offset + 4 at the 4 GiB boundary.
        Id in_range = OpLogicalAnd(U1.Get(1), fits_dword,
                                   OpULessThanEqual(U1.Get(1), offset_i, dword_limit));
        if (guest_write) {
            in_range = OpLogicalAnd(U1.Get(1), in_range, write_on);
        }
        Id window = first.window;
        Id entry = first.entry;
        if (i != 0 && count > 1) {
            const Id window_offset_i = OpISub(U64, address_i, Constant(U64, PageTableBase));
            const Id page_i = OpUConvert(
                U32.Get(1), OpShiftRightLogical(U64, window_offset_i, Constant(U64, u64{shift})));
            entry = OpSelect(U64, OpIEqual(U1.Get(1), page_i, first.pg), first.entry, last.entry);
            window = window_offset_i;
        }
        in_range = OpLogicalAnd(U1.Get(1), in_range,
                                OpULessThan(U1.Get(1), window, Constant(U64, PageTableSpan)));
        const Id guard = OpLogicalAnd(U1.Get(1), in_range, OpINotEqual(U1.Get(1), entry, u64_zero_value));
        const Id in_page = OpBitwiseAnd(U64, address_i, page_mask);
        const Id target = OpSelect(U64, guard, OpIAdd(U64, entry, in_page), rec.trash);
        accesses.push_back({OpConvertUToPtr(pointer_type, target), guard});
    }
    return accesses;
}

} // namespace Shader::Backend::SPIRV
