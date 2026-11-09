// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Reads and writes of the shader's interface: user data (push constants), the flattened user
// data, constant buffers, input/output attributes and builtins, tessellation attributes and
// patches, and bound loads/stores (bound buffers, or the page table for paged ones).
#include <bit>

#include <magic_enum/magic_enum.hpp>

#include "common/assert.h"
#include "core/emulator_settings.h"
#include "shader/abi_v2/spec_constants.h"
#include "shader/ir/attribute.h"
#include "shader/ir/microinstruction.h"
#include "shader/ir/patch.h"
#include "shader/runtime_info.h"
#include "shader/backend/spirv/emit_spirv_instructions.h"
#include "shader/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {
namespace {
using PointerType = EmitContext::PointerType;
using PointerSize = EmitContext::PointerSize;
} // Anonymous namespace

/// The scalar type of an output attribute, and whether stores bitcast to it.
static std::pair<Id, bool> OutputAttrComponentType(EmitContext& context, IR::Attribute attribute) {
    if (IR::IsParam(attribute)) {
        const u32 slot{u32(attribute) - u32(IR::Attribute::Param0)};
        const auto& details{context.output_params.at(slot)};
        return {details.component_type, details.is_integer};
    }
    if (IR::IsMrt(attribute)) {
        const u32 slot{u32(attribute) - u32(IR::Attribute::RenderTarget0)};
        const auto& details{context.frag_outputs.at(slot)};
        return {details.component_type, details.is_integer};
    }
    switch (attribute) {
    case IR::Attribute::Depth:
    case IR::Attribute::PointSize:
    case IR::Attribute::CullDistance:
    case IR::Attribute::ClipDistance:
    case IR::Attribute::Position0:
        return std::pair<Id, bool>{context.F32[1], false};
    case IR::Attribute::SampleMask:
    case IR::Attribute::ViewportIndex:
    case IR::Attribute::RenderTargetIndex:
        return std::pair<Id, bool>{context.U32[1], true};
    case IR::Attribute::StencilRef:
        return std::pair<Id, bool>{context.S32[1], true};
    default:
        UNREACHABLE_MSG("Write attribute {}", attribute);
    }
}

/// The user data registers the shader reads are packed into the push data (uvec4s).
Id EmitGetUserData(EmitContext& context, IR::ScalarReg reg) {
    const u32 slot = SlotAt(context.binding.user_data, context.info.ud_mask.Index(reg));
    const u32 vec_index = PushData::UdRegsIndex + (slot >> 2);
    const Id reg_ptr{context.OpAccessChain(context.TypePointer(spv::StorageClass::PushConstant, context.U32[1]),
                                      context.push_data_block, context.ConstU32(vec_index),
                                      context.ConstU32(slot & 3))};
    const Id reg_value{context.OpLoad(context.U32[1], reg_ptr)};
    context.Name(reg_value, fmt::format("ud_{}", u32(reg)));
    return reg_value;
}

/// Flattened reads come from the flat bound; without a slot (and DMA enabled) a dynamic read
/// through the page table.
Id EmitReadConst(EmitContext& context, IR::Inst* instruction, Id addr, Id offset) {
    const u32 flatbuf_off_dw = instruction->Flags<u32>();
    if (!EmulatorSettings.IsDirectMemoryAccessEnabled()) {
        return context.EmitFlatbufferLoad(context.ConstU32(flatbuf_off_dw));
    }
    if (flatbuf_off_dw == 0) {
        return context.OpFunctionCall(context.U32[1], context.read_const_dynamic, addr, offset);
    } else {
        return context.EmitFlatbufferLoad(context.ConstU32(flatbuf_off_dw));
    }
}

Id EmitReadConstBuffer(EmitContext& context, u32 buf_index, Id slot) {
    const auto& bound = context.buffers[buf_index];
    if (const Id offset = bound.Offset(PointerSize::B32); Sirit::ValidId(offset)) {
        slot = context.OpIAdd(context.U32[1], slot, offset);
    }
    const auto [id, ptr_type] = bound.Alias(PointerType::U32);
    const Id ptr{context.OpAccessChain(ptr_type, id, context.u32_zero_value, slot)};
    const Id result{context.OpLoad(context.U32[1], ptr)};
    return result;
}

Id EmitGetAttribute(EmitContext& context, IR::Attribute attribute, u32 component, u32 slot) {
    if (IR::IsParam(attribute)) {
        const u32 input_slot{u32(attribute) - u32(IR::Attribute::Param0)};
        const auto& input{context.input_params.at(input_slot)};
        const Id value = [&] {
            if (input.is_array) {
                ASSERT(input.num_components > 1);
                if (input.is_loaded) {
                    return context.OpCompositeExtract(input.component_type, input.id_array[slot],
                                                  component);
                } else {
                    return context.OpLoad(input.component_type,
                                      context.OpAccessChain(input.pointer_type, input.id,
                                                        context.ConstU32(slot), context.ConstU32(component)));
                }
            } else {
                ASSERT(!input.is_loaded);
                if (input.num_components > 1) {
                    return context.OpLoad(
                        input.component_type,
                        context.OpAccessChain(input.pointer_type, input.id, context.ConstU32(component)));
                } else {
                    return context.OpLoad(input.component_type, input.id);
                }
            }
        }();
        return input.is_integer ? context.OpBitcast(context.F32[1], value) : value;
    }
    if (IR::IsBarycentricCoord(attribute) && attribute != IR::Attribute::BaryCoordPullModel &&
        context.profile.supports_fragment_shader_barycentric) {
        ++component;
    }
    switch (attribute) {
    case IR::Attribute::Position0:
        ASSERT(context.sw_stage == SwStage::Geometry);
        return context.OpLoad(context.F32[1],
                          context.OpAccessChain(context.input_f32, context.gl_in, context.ConstU32(slot),
                                            context.ConstU32(0U), context.ConstU32(component)));
    case IR::Attribute::FragCoord: {
        const Id value = context.OpLoad(context.F32[1],
            context.OpAccessChain(context.input_f32, context.frag_coord, context.ConstU32(component)));
        if (component >= 2) return value;
        // Shaders byte_addr native-size textures: on a reduced framebuffer, pixel coordinates
        // are scaled back to the native size.
        const Id packed = context.OpLoad(context.U32[1], context.OpAccessChain(
            context.TypePointer(spv::StorageClass::PushConstant, context.U32[1]),
            context.push_data_block, context.ConstU32(PushData::SceneSizeIndex)));
        const Id dimension = component == 0
            ? context.OpBitwiseAnd(context.U32[1], packed, context.ConstU32(65535u))
            : context.OpShiftRightLogical(context.U32[1], packed, context.ConstU32(16u));
        const Id native = context.ConstU32(component == 0 ? 1920u : 1080u);
        const Id safe = context.OpSelect(context.U32[1],
            context.OpIEqual(context.U1[1], dimension, context.u32_zero_value), native, dimension);
        return context.OpFMul(context.F32[1], value, context.OpFDiv(context.F32[1],
            context.OpConvertUToF(context.F32[1], native), context.OpConvertUToF(context.F32[1], safe)));
    }
    case IR::Attribute::TessellationEvaluationPointU:
        return context.OpLoad(context.F32[1],
                          context.OpAccessChain(context.input_f32, context.tess_coord, context.u32_zero_value));
    case IR::Attribute::TessellationEvaluationPointV:
        return context.OpLoad(context.F32[1],
                          context.OpAccessChain(context.input_f32, context.tess_coord, context.ConstU32(1U)));
    case IR::Attribute::BaryCoordSmooth:
        if (context.profile.supports_amd_shader_explicit_vertex_parameter) {
            return context.OpLoad(context.F32[1], context.OpAccessChain(context.input_f32, context.bary_coord_smooth,
                                                            context.ConstU32(component)));
        } else {
            return context.OpCompositeExtract(context.F32[1], context.OpLoad(context.F32[3], context.bary_coord), component);
        }
    case IR::Attribute::BaryCoordSmoothCentroid:
        if (context.profile.supports_amd_shader_explicit_vertex_parameter) {
            return context.OpLoad(context.F32[1],
                              context.OpAccessChain(context.input_f32, context.bary_coord_smooth_centroid,
                                                context.ConstU32(component)));
        } else {
            return context.OpCompositeExtract(
                context.F32[1], context.OpInterpolateAtCentroid(context.F32[3], context.bary_coord), component);
        }
    case IR::Attribute::BaryCoordSmoothSample:
        if (context.profile.supports_amd_shader_explicit_vertex_parameter) {
            return context.OpLoad(
                context.F32[1],
                context.OpAccessChain(context.input_f32, context.bary_coord_smooth_sample, context.ConstU32(component)));
        } else {
            return context.OpCompositeExtract(
                context.F32[1],
                context.OpInterpolateAtSample(context.F32[3], context.bary_coord,
                                          context.OpLoad(context.U32[1], context.sample_index)),
                component);
        }
    case IR::Attribute::BaryCoordNoPersp:
        return context.OpLoad(context.F32[1], context.OpAccessChain(context.input_f32, context.bary_coord_nopersp,
                                                        context.ConstU32(component)));
    case IR::Attribute::BaryCoordNoPerspSample:
        return context.OpLoad(
            context.F32[1],
            context.OpAccessChain(context.input_f32, context.bary_coord_nopersp_sample, context.ConstU32(component)));
    case IR::Attribute::BaryCoordPullModel: {
        ASSERT_MSG(component < 3, "Invalid BaryCoordPullModel component {}", component);

        if (context.profile.supports_amd_shader_explicit_vertex_parameter) {
            return context.OpLoad(
                context.F32[1],
                context.OpAccessChain(context.input_f32, context.bary_coord_pull_model, context.ConstU32(component)));
        }

        // Pull model: I/W, J/W and 1/W. FragCoord.w is 1/W, and the perspective barycentrics
        // times it give the first two.
        const Id inv_w = context.OpLoad(
            context.F32[1], context.OpAccessChain(context.input_f32, context.frag_coord, context.ConstU32(3U)));
        if (component == 2) {
            return inv_w;
        }
        const Id ij =
            context.OpCompositeExtract(context.F32[1], context.OpLoad(context.F32[3], context.bary_coord), component + 1);
        return context.OpFMul(context.F32[1], ij, inv_w);
    }
    default:
        UNREACHABLE_MSG("Read attribute {}", attribute);
    }
}

Id EmitGetAttributeU1(EmitContext& context, IR::Attribute attribute, u32 component) {
    ASSERT(component == 0);
    switch (attribute) {
    case IR::Attribute::IsFrontFace:
        return context.OpLoad(context.U1[1], context.front_facing);
    case IR::Attribute::IsHelperInvocation:
        return context.OpLoad(context.U1[1], context.helper_invocation);
    default:
        UNREACHABLE_MSG("Unsupported U1 attribute {}", attribute);
    }
}

Id EmitGetAttributeU32(EmitContext& context, IR::Attribute attribute, u32 component) {
    switch (attribute) {
    case IR::Attribute::VertexId:
        return context.OpLoad(context.U32[1], context.vertex_index);
    case IR::Attribute::InstanceId:
        return context.OpLoad(context.U32[1], context.instance_id);
    case IR::Attribute::BaseVertex:
        return context.OpLoad(context.U32[1], context.base_vertex);
    case IR::Attribute::BaseInstance:
        return context.OpLoad(context.U32[1], context.base_instance);
    case IR::Attribute::WorkgroupIndex:
        return context.workgroup_index_id;
    case IR::Attribute::WorkgroupId:
        return context.OpCompositeExtract(context.U32[1], context.OpLoad(context.U32[3], context.workgroup_id), component);
    case IR::Attribute::LocalInvocationId:
        return context.OpCompositeExtract(context.U32[1], context.OpLoad(context.U32[3], context.local_invocation_id),
                                      component);
    case IR::Attribute::LocalInvocationIndex:
        return context.OpLoad(context.U32[1], context.local_invocation_index);
    case IR::Attribute::SampleIndex:
        return context.OpLoad(context.U32[1], context.sample_index);
    case IR::Attribute::SampleMask:
        return context.OpLoad(context.U32[1],
                          context.OpAccessChain(context.input_u32, context.sample_mask_in, context.u32_zero_value));
    case IR::Attribute::RenderTargetIndex:
        return context.OpLoad(context.U32[1], context.output_layer);
    case IR::Attribute::PrimitiveId:
        return context.OpLoad(context.U32[1], context.primitive_id);
    case IR::Attribute::InvocationId:
        ASSERT(context.info.sw_stage == SwStage::Geometry ||
               context.info.sw_stage == SwStage::TessellationControl);
        return context.OpLoad(context.U32[1], context.invocation_id);
    case IR::Attribute::SubgroupLtMask:
        return context.OpLoad(
            context.U32[1], context.OpAccessChain(context.input_u32, context.subgroup_lt_mask, context.ConstU32(component)));
    case IR::Attribute::PatchVertices:
        ASSERT(context.info.sw_stage == SwStage::TessellationControl);
        return context.OpLoad(context.U32[1], context.patch_vertices);
    case IR::Attribute::PackedHullInvocationInfo: {
        ASSERT(context.info.sw_stage == SwStage::TessellationControl);
        // Patch id in the VGT group [7:0] (0 here: addresses are within the lod), output
        // control point [12:8]. A passthrough shader runs once per lod on GCN but once per
        // control point here: all of them see 0.
        if (context.runtime_info.sw.tcs.IsPassthrough()) {
            return context.u32_zero_value;
        } else {
            const Id invocation_id = context.OpLoad(context.U32[1], context.invocation_id);
            return context.OpShiftLeftLogical(context.U32[1], invocation_id, context.ConstU32(8u));
        }
    }
    default:
        UNREACHABLE_MSG("Read U32 attribute {}", attribute);
    }
}

Id EmitGetOutputAttribute(EmitContext& context, IR::Attribute attribute, u32 component) {
    const u32 slot{u32(attribute) - u32(IR::Attribute::RenderTarget0)};
    const auto& details{context.frag_outputs.at(slot)};
    ASSERT(details.num_components > component);
    Id value;
    if (details.num_components == 1) {
        value = context.OpLoad(details.component_type, details.id);
    } else {
        value = context.OpLoad(
            details.component_type,
            context.OpAccessChain(details.pointer_type, details.id, context.ConstU32(component)));
    }
    if (details.is_integer) {
        value = context.OpBitcast(context.F32[1], value);
    }
    return value;
}

void EmitSetAttribute(EmitContext& context, IR::Attribute attribute, Id value, u32 element) {
    const auto store_component = [&](Id ptr) {
        const auto [component_type, is_integer] = OutputAttrComponentType(context, attribute);
        if (is_integer) {
            context.OpStore(ptr, context.OpBitcast(component_type, value));
        } else {
            context.OpStore(ptr, value);
        }
    };
    if (IR::IsParam(attribute)) {
        const u32 attr_index{u32(attribute) - u32(IR::Attribute::Param0)};
        if (context.hw_stage == HwStage::Local) {
            const auto component_ptr = context.TypePointer(spv::StorageClass::Output, context.F32[1]);
            return store_component(context.OpAccessChain(component_ptr, context.output_attr_array,
                                              context.ConstU32(attr_index), context.ConstU32(element)));
        } else {
            const auto& details{context.output_params.at(attr_index)};
            ASSERT(details.num_components > 0);
            if (details.num_components == 1) {
                return store_component(details.id);
            } else {
                return store_component(
                    context.OpAccessChain(details.pointer_type, details.id, context.ConstU32(element)));
            }
        }
    }
    if (IR::IsMrt(attribute)) {
        const u32 slot{u32(attribute) - u32(IR::Attribute::RenderTarget0)};
        const auto& details{context.frag_outputs.at(slot)};
        if (!AbiV2::Enabled() && element < 3 &&
            context.runtime_info.hw.fs.color_buffers[slot].blend_self_scale) {
            // GCN's factor-scaled min/max blend: min/max(src*src, dst*dst).
            value = context.OpFMul(context.F32[1], value, value);
        }
        if (details.num_components == 1) {
            return store_component(details.id);
        } else {
            return store_component(context.OpAccessChain(details.pointer_type, details.id, context.ConstU32(element)));
        }
    }
    switch (attribute) {
    case IR::Attribute::Position0:
        return store_component(
            context.OpAccessChain(context.output_f32, context.output_position, context.ConstU32(element)));
    case IR::Attribute::ClipDistance:
        return store_component(
            context.OpAccessChain(context.output_f32, context.clip_distances, context.ConstU32(element)));
    case IR::Attribute::CullDistance:
        return store_component(
            context.OpAccessChain(context.output_f32, context.cull_distances, context.ConstU32(element)));
    case IR::Attribute::PointSize:
        return store_component(context.output_point_size);
    case IR::Attribute::RenderTargetIndex:
        return store_component(context.output_layer);
    case IR::Attribute::ViewportIndex:
        return store_component(context.output_viewport_index);
    case IR::Attribute::Depth:
        return store_component(context.frag_depth);
    case IR::Attribute::SampleMask:
        return store_component(context.OpAccessChain(context.output_u32, context.sample_mask, context.u32_zero_value));
    case IR::Attribute::StencilRef:
        if (context.profile.supports_shader_stencil_export) {
            return store_component(context.stencil_ref);
        }
        return;
    default:
        UNREACHABLE_MSG("Write attribute {}", attribute);
    }
}

Id EmitGetTessGenericAttribute(EmitContext& context, Id vertex_index, Id attr_index, Id comp_index) {
    const auto attr_comp_ptr = context.TypePointer(spv::StorageClass::Input, context.F32[1]);
    return context.OpLoad(context.F32[1], context.OpAccessChain(attr_comp_ptr, context.input_attr_array,
                                                    vertex_index, attr_index, comp_index));
}

Id EmitReadTcsGenericOuputAttribute(EmitContext& context, Id vertex_index, Id attr_index,
                                    Id comp_index) {
    const auto attr_comp_ptr = context.TypePointer(spv::StorageClass::Output, context.F32[1]);
    return context.OpLoad(context.F32[1], context.OpAccessChain(attr_comp_ptr, context.output_attr_array,
                                                    vertex_index, attr_index, comp_index));
}

void EmitSetTcsGenericAttribute(EmitContext& context, Id value, Id attr_index, Id comp_index) {
    // The control point is the invocation's.
    const auto component_ptr = context.TypePointer(spv::StorageClass::Output, context.F32[1]);
    Id ptr =
        context.OpAccessChain(component_ptr, context.output_attr_array,
                          context.OpLoad(context.U32[1], context.invocation_id), attr_index, comp_index);
    context.OpStore(ptr, value);
}

Id EmitGetPatch(EmitContext& context, IR::Patch lod) {
    const u32 slot{IR::GenericPatchIndex(lod)};
    const Id element{context.ConstU32(IR::GenericPatchElement(lod))};
    const Id type{context.sw_stage == SwStage::TessellationControl ? context.output_f32 : context.input_f32};
    const Id ptr{context.OpAccessChain(type, context.patches.at(slot), element)};
    return context.OpLoad(context.F32[1], ptr);
}

void EmitSetPatch(EmitContext& context, IR::Patch lod, Id value) {
    const Id ptr{[&] {
        if (IR::IsGeneric(lod)) {
            const u32 slot{IR::GenericPatchIndex(lod)};
            const Id element{context.ConstU32(IR::GenericPatchElement(lod))};
            return context.OpAccessChain(context.output_f32, context.patches.at(slot), element);
        }
        switch (lod) {
        case IR::Patch::TessellationLodRight:
        case IR::Patch::TessellationLodBottom:
        case IR::Patch::TessellationLodLeft:
        case IR::Patch::TessellationLodTop: {
            const u32 slot{static_cast<u32>(lod) - u32(IR::Patch::TessellationLodLeft)};
            const Id index_id{context.ConstU32(slot)};
            return context.OpAccessChain(context.output_f32, context.output_tess_level_outer, index_id);
        }
        case IR::Patch::TessellationLodInteriorU:
            return context.OpAccessChain(context.output_f32, context.output_tess_level_inner,
                                     context.u32_zero_value);
        case IR::Patch::TessellationLodInteriorV:
            return context.OpAccessChain(context.output_f32, context.output_tess_level_inner, context.ConstU32(1u));
        default:
            UNREACHABLE_MSG("Patch {}", u32(lod));
        }
    }()};
    context.OpStore(ptr, value);
}

/// The bound slot with the binding's offset below the alignment (push data) added.
static Id WithBufferOffset(EmitContext& context, const EmitContext::BufferDefinition& bound,
                           PointerSize size, Id byte_addr) {
    if (const Id offset = bound.Offset(size); Sirit::ValidId(offset)) {
        byte_addr = context.OpIAdd(context.U32[1], byte_addr, offset);
    }
    return byte_addr;
}

// BB_LAYER_MEMORY: accesses of paged buffers (EmitContext::PagedPointer). `slot` is in
// units of the access (as for the bound buffers); zero is read where the guard fails.
static Id PagedLoad(EmitContext& context, const EmitContext::BufferDefinition& bound, Id slot,
                    u32 bytes, Id type, Id zero) {
    const Id offset_bytes =
        context.OpShiftLeftLogical(context.U32[1], slot, context.ConstU32(u32(std::countr_zero(bytes))));
    const auto access = context.PagedPointer(bound, offset_bytes, bytes, type);
    const Id value = context.OpLoad(type, access.pointer, spv::MemoryAccessMask::Aligned, bytes);
    return context.OpSelect(type, access.guard, value, zero);
}

/// The game's bound copy shader: its destinations include data the CPU reads, so the guest
/// bytes are written as well as the VRAM view (other shaders keep the mirror bookkeeping).
static bool IsBufferCopyShader(const EmitContext& context) {
    return context.profile.buffer_copy_shader_hash != 0 &&
           context.info.pgm_hash == context.profile.buffer_copy_shader_hash;
}

static void PagedStore(EmitContext& context, const EmitContext::BufferDefinition& bound, Id slot,
                       u32 bytes, Id type, Id value) {
    const Id offset_bytes =
        context.OpShiftLeftLogical(context.U32[1], slot, context.ConstU32(u32(std::countr_zero(bytes))));
    const auto access = context.PagedPointer(bound, offset_bytes, bytes, type);
    context.OpStore(access.pointer, value, spv::MemoryAccessMask::Aligned, bytes);
    if (IsBufferCopyShader(context)) {
        const auto guest = context.PagedPointer(bound, offset_bytes, bytes, type, true);
        context.OpStore(guest.pointer, value, spv::MemoryAccessMask::Aligned, bytes);
    }
}

/// 32-bit loads of N consecutive dwords.
template <u32 N, PointerType alias>
static Id EmitLoadBufferB32xN(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr) {
    const auto& bound_buffer = context.buffers[buf_index];
    byte_addr = WithBufferOffset(context, bound_buffer, PointerSize::B32, byte_addr);
    const auto& component_types = alias == PointerType::U32 ? context.U32 : context.F32;
    const auto [id, ptr_type] = bound_buffer.Alias(alias);

    boost::container::static_vector<Id, N> loaded_ids;
    if (bound_buffer.paged) {
        // One page table lookup for the dwords of a page (PagedDwords).
        const Id zero = alias == PointerType::U32 ? context.u32_zero_value : context.f32_zero_value;
        const Id offset_bytes = context.OpShiftLeftLogical(context.U32[1], byte_addr, context.ConstU32(2U));
        for (const auto& access : context.PagedDwords(bound_buffer, offset_bytes, N, component_types[1])) {
            const Id value =
                context.OpLoad(component_types[1], access.pointer, spv::MemoryAccessMask::Aligned, 4U);
            loaded_ids.push_back(context.OpSelect(component_types[1], access.guard, value, zero));
        }
        return N == 1 ? loaded_ids[0] : context.OpCompositeConstruct(component_types[N], loaded_ids);
    }
    for (u32 i = 0; i < N; i++) {
        const Id address_i = i == 0 ? byte_addr : context.OpIAdd(context.U32[1], byte_addr, context.ConstU32(i));
        const Id address_ptr = context.OpAccessChain(ptr_type, id, context.u32_zero_value, address_i);
        const Id loaded_i = context.OpLoad(component_types[1], address_ptr);
        loaded_ids.push_back(loaded_i);
    }

    const Id result = N == 1 ? loaded_ids[0] : context.OpCompositeConstruct(component_types[N], loaded_ids);
    return result;
}

/// An 8/16/64-bit load; `zero` makes the value of failed paged reads, `first_index` is the
/// bound struct's member slot constant.
template <typename MakeZero>
static Id LoadScalar(EmitContext& context, u32 buf_index, Id byte_addr, PointerSize size, PointerType alias,
                     u32 bytes, Id type, MakeZero&& zero, Id first_index) {
    const auto& bound = context.buffers[buf_index];
    byte_addr = WithBufferOffset(context, bound, size, byte_addr);
    if (bound.paged) {
        return PagedLoad(context, bound, byte_addr, bytes, type, zero());
    }
    const auto [id, ptr_type] = bound.Alias(alias);
    const Id ptr{context.OpAccessChain(ptr_type, id, first_index, byte_addr)};
    return context.OpLoad(type, ptr);
}

static void StoreScalar(EmitContext& context, u32 buf_index, Id byte_addr, PointerSize size,
                        PointerType alias, u32 bytes, Id type, Id value, Id first_index) {
    const auto& bound = context.buffers[buf_index];
    byte_addr = WithBufferOffset(context, bound, size, byte_addr);
    if (bound.paged) {
        PagedStore(context, bound, byte_addr, bytes, type, value);
        return;
    }
    const auto [id, ptr_type] = bound.Alias(alias);
    const Id ptr{context.OpAccessChain(ptr_type, id, first_index, byte_addr)};
    context.OpStore(ptr, value);
}

Id EmitLoadBufferU8(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr) {
    return LoadScalar(context, buf_index, byte_addr, PointerSize::B8, PointerType::U8, 1, context.U8,
                      [&] { return context.Constant(context.U8, 0U); }, context.u32_zero_value);
}

Id EmitLoadBufferU16(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr) {
    return LoadScalar(context, buf_index, byte_addr, PointerSize::B16, PointerType::U16, 2, context.U16,
                      [&] { return context.Constant(context.U16, 0U); }, context.u32_zero_value);
}

Id EmitLoadBufferU32(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr) {
    return EmitLoadBufferB32xN<1, PointerType::U32>(context, instruction, buf_index, byte_addr);
}

Id EmitLoadBufferU32x2(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr) {
    return EmitLoadBufferB32xN<2, PointerType::U32>(context, instruction, buf_index, byte_addr);
}

Id EmitLoadBufferU32x3(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr) {
    return EmitLoadBufferB32xN<3, PointerType::U32>(context, instruction, buf_index, byte_addr);
}

Id EmitLoadBufferU32x4(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr) {
    return EmitLoadBufferB32xN<4, PointerType::U32>(context, instruction, buf_index, byte_addr);
}

Id EmitLoadBufferU64(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr) {
    return LoadScalar(context, buf_index, byte_addr, PointerSize::B64, PointerType::U64, 8, context.U64,
                      [&] { return context.u64_zero_value; }, context.u64_zero_value);
}

Id EmitLoadBufferF32(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr) {
    return EmitLoadBufferB32xN<1, PointerType::F32>(context, instruction, buf_index, byte_addr);
}

Id EmitLoadBufferF32x2(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr) {
    return EmitLoadBufferB32xN<2, PointerType::F32>(context, instruction, buf_index, byte_addr);
}

Id EmitLoadBufferF32x3(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr) {
    return EmitLoadBufferB32xN<3, PointerType::F32>(context, instruction, buf_index, byte_addr);
}

Id EmitLoadBufferF32x4(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr) {
    return EmitLoadBufferB32xN<4, PointerType::F32>(context, instruction, buf_index, byte_addr);
}

Id EmitLoadBufferFormatF32(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr) {
    UNREACHABLE_MSG("SPIR-V instruction");
}

template <u32 N, PointerType alias>
static void EmitStoreBufferB32xN(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr,
                                 Id value) {
    const auto& bound_buffer = context.buffers[buf_index];
    byte_addr = WithBufferOffset(context, bound_buffer, PointerSize::B32, byte_addr);
    const auto& component_types = alias == PointerType::U32 ? context.U32 : context.F32;
    const auto [id, ptr_type] = bound_buffer.Alias(alias);

    if (bound_buffer.paged) {
        // One page table lookup for the dwords of a page (PagedDwords), the VRAM view's and
        // (the game's bound copy shader) the guest bytes'.
        const Id offset_bytes = context.OpShiftLeftLogical(context.U32[1], byte_addr, context.ConstU32(2U));
        const auto value_at = [&](u32 i) {
            return N == 1 ? value : context.OpCompositeExtract(component_types[1], value, i);
        };
        const auto store_all = [&](bool guest_write) {
            const auto accesses =
                context.PagedDwords(bound_buffer, offset_bytes, N, component_types[1], guest_write);
            for (u32 i = 0; i < N; i++) {
                context.OpStore(accesses[i].pointer, value_at(i), spv::MemoryAccessMask::Aligned, 4U);
            }
        };
        store_all(false);
        if (IsBufferCopyShader(context)) {
            store_all(true);
        }
        return;
    }
    for (u32 i = 0; i < N; i++) {
        const Id address_i = i == 0 ? byte_addr : context.OpIAdd(context.U32[1], byte_addr, context.ConstU32(i));
        const Id value_i = N == 1 ? value : context.OpCompositeExtract(component_types[1], value, i);
        const Id address_ptr = context.OpAccessChain(ptr_type, id, context.u32_zero_value, address_i);
        context.OpStore(address_ptr, value_i);
    }
}

void EmitStoreBufferU8(EmitContext& context, IR::Inst*, u32 buf_index, Id byte_addr, Id value) {
    StoreScalar(context, buf_index, byte_addr, PointerSize::B8, PointerType::U8, 1, context.U8, value,
                context.u32_zero_value);
}

void EmitStoreBufferU16(EmitContext& context, IR::Inst*, u32 buf_index, Id byte_addr, Id value) {
    StoreScalar(context, buf_index, byte_addr, PointerSize::B16, PointerType::U16, 2, context.U16, value,
                context.u32_zero_value);
}

void EmitStoreBufferU32(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr, Id value) {
    EmitStoreBufferB32xN<1, PointerType::U32>(context, instruction, buf_index, byte_addr, value);
}

void EmitStoreBufferU32x2(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr, Id value) {
    EmitStoreBufferB32xN<2, PointerType::U32>(context, instruction, buf_index, byte_addr, value);
}

void EmitStoreBufferU32x3(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr, Id value) {
    EmitStoreBufferB32xN<3, PointerType::U32>(context, instruction, buf_index, byte_addr, value);
}

void EmitStoreBufferU32x4(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr, Id value) {
    EmitStoreBufferB32xN<4, PointerType::U32>(context, instruction, buf_index, byte_addr, value);
}

void EmitStoreBufferU64(EmitContext& context, IR::Inst*, u32 buf_index, Id byte_addr, Id value) {
    StoreScalar(context, buf_index, byte_addr, PointerSize::B64, PointerType::U64, 8, context.U64, value,
                context.u64_zero_value);
}

void EmitStoreBufferF32(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr, Id value) {
    EmitStoreBufferB32xN<1, PointerType::F32>(context, instruction, buf_index, byte_addr, value);
}

void EmitStoreBufferF32x2(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr, Id value) {
    EmitStoreBufferB32xN<2, PointerType::F32>(context, instruction, buf_index, byte_addr, value);
}

void EmitStoreBufferF32x3(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr, Id value) {
    EmitStoreBufferB32xN<3, PointerType::F32>(context, instruction, buf_index, byte_addr, value);
}

void EmitStoreBufferF32x4(EmitContext& context, IR::Inst* instruction, u32 buf_index, Id byte_addr, Id value) {
    EmitStoreBufferB32xN<4, PointerType::F32>(context, instruction, buf_index, byte_addr, value);
}

void EmitStoreBufferFormatF32(EmitContext& context, IR::Inst* instruction, u32 buf_index,
                              Id byte_addr, Id value) {
    UNREACHABLE_MSG("SPIR-V has no format-converting store");
}

// Register accesses are gone after SSA construction: the remaining emitters are stubs.
#define BB_DEAD_EMIT(name) void name(EmitContext&) { UNREACHABLE_MSG("SSA removed it"); }
BB_DEAD_EMIT(EmitGetScalarRegister)
BB_DEAD_EMIT(EmitSetScalarRegister)
BB_DEAD_EMIT(EmitGetVectorRegister)
BB_DEAD_EMIT(EmitSetVectorRegister)
BB_DEAD_EMIT(EmitSetVirtualRegister)
BB_DEAD_EMIT(EmitGetVirtualRegister)
BB_DEAD_EMIT(EmitSetGotoVariable)
BB_DEAD_EMIT(EmitGetGotoVariable)
#undef BB_DEAD_EMIT

} // namespace Shader::Backend::SPIRV
