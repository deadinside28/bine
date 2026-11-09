// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// SPIR-V module state of one shader, part 1: types and constants, spec constants, the push
// data block and the per-stage inputs. The outputs, buffers, images, LDS and helper functions
// are defined in spirv_emit_context_outputs.cpp.
#include <array>
#include <numbers>
#include <string_view>

#include "common/assert.h"
#include "common/div_ceil.h"
#include "shader/backend/spirv/spirv_emit_context.h"
#include "shader/backend/spirv/spirv_emit_context_util.h"
#include "shader/frontend/fetch_shader.h"
#include "shader/ir/attribute.h"
#include "shader/ir/microinstruction.h"
#include "shader/runtime_info.h"

#include <boost/container/static_vector.hpp>
#include <fmt/format.h>
#include <spirv/unified1/spirv.hpp11>

namespace Shader::Backend::SPIRV {
using Detail::GetAttributeType;
using Detail::NumVertices;

EmitContext::EmitContext(const Profile& shader_profile, const RuntimeInfo& shader_runtime,
                         Info& shader_info, Bindings& bindings_out)
    : Sirit::Module(shader_profile.supported_spirv), info{shader_info},
      runtime_info{shader_runtime}, profile{shader_profile}, hw_stage{info.hw_stage},
      sw_stage{info.sw_stage}, binding{bindings_out} {
    const bool physical = info.uses_dma || info.uses_paged_buffers || VertexMotion();
    SetMemoryModel(physical ? spv::AddressingModel::PhysicalStorageBuffer64
                            : spv::AddressingModel::Logical,
                   spv::MemoryModel::GLSL450);
    AddCapability(spv::Capability::Shader);
    String(fmt::format("{:#x}", info.pgm_hash));

    const std::array defines{&EmitContext::DefineArithmeticTypes, &EmitContext::DefineInterfaces,
                             &EmitContext::DefineSharedMemory,    &EmitContext::DefineBuffers,
                             &EmitContext::DefineImagesAndSamplers,
                             &EmitContext::DefineFunctions};
    for (const auto define : defines) {
        (this->*define)();
    }
}

EmitContext::~EmitContext() {}

Id EmitContext::Def(const IR::Value& val) {
    if (!val.IsImmediate()) {
        return val.Inst()->Definition<Id>();
    }
    switch (val.Type()) {
    case IR::Type::StringLiteral:
        return String(val.StringLiteral());
    case IR::Type::F64:
        return Constant(F64[1], val.F64());
    case IR::Type::F32:
        return ConstF32(val.F32());
    case IR::Type::U64:
        return Constant(U64, val.U64());
    case IR::Type::U32:
        return ConstU32(val.U32());
    case IR::Type::U1:
        return val.U1() ? true_value : false_value;
    case IR::Type::Void:
        return Id{};
    default:
        UNREACHABLE_MSG("Immediate type {}", val.Type());
    }
}

void EmitContext::DefineArithmeticTypes() {
    const auto scalar = [this](Id object, const char* tag) { return Name(object, tag); };
    void_id = scalar(TypeVoid(), "void_id");
    U1[1] = scalar(TypeBool(), "bool_id");
    U8 = scalar(TypeUInt(8), "u8_id");
    S8 = scalar(TypeSInt(8), "i8_id");
    U16 = scalar(TypeUInt(16), "u16_id");
    S16 = scalar(TypeSInt(16), "i16_id");
    if (info.uses_fp16) {
        F16[1] = scalar(TypeFloat(16), "f16_id");
    }
    if (info.uses_fp64) {
        F64[1] = scalar(TypeFloat(64), "f64_id");
    }
    F32[1] = scalar(TypeFloat(32), "f32_id");
    S32[1] = scalar(TypeSInt(32), "i32_id");
    U32[1] = scalar(TypeUInt(32), "u32_id");
    U64 = scalar(TypeUInt(64), "u64_id");

    for (u32 width = 2; width <= 4; ++width) {
        const auto vector = [&](Id component, const char* prefix) {
            return Name(TypeVector(component, width), fmt::format("{}vec{}_id", prefix, width));
        };
        if (info.uses_fp16) {
            F16[width] = vector(F16[1], "f16");
        }
        if (info.uses_fp64) {
            F64[width] = vector(F64[1], "f64");
        }
        F32[width] = vector(F32[1], "f32");
        S32[width] = vector(S32[1], "i32");
        U32[width] = vector(U32[1], "u32");
        U1[width] = vector(U1[1], "b");
    }

    const auto boolean = [this](Id type, bool set) {
        return set ? ConstantTrue(type) : ConstantFalse(type);
    };
    true_value = boolean(U1[1], true);
    false_value = boolean(U1[1], false);
    const auto integer = [this](Id type, u64 number) { return Constant(type, number); };
    u8_one_value = integer(U8, 1);
    u8_zero_value = integer(U8, 0);
    u16_zero_value = integer(U16, 0);
    u64_one_value = integer(U64, 1);
    u64_zero_value = integer(U64, 0);
    u32_one_value = ConstU32(1U);
    u32_zero_value = ConstU32(0U);
    f32_zero_value = ConstF32(0.0f);

    pi_x2 = ConstF32(2.0f * float{std::numbers::pi});

    const auto interface_ptr = [this](Id pointee, spv::StorageClass storage) {
        return TypePointer(storage, pointee);
    };
    input_f32 = Name(interface_ptr(F32[1], spv::StorageClass::Input), "input_f32");
    input_u32 = Name(interface_ptr(U32[1], spv::StorageClass::Input), "input_u32");
    input_s32 = Name(interface_ptr(S32[1], spv::StorageClass::Input), "input_s32");
    output_f32 = Name(interface_ptr(F32[1], spv::StorageClass::Output), "output_f32");
    output_u32 = Name(interface_ptr(U32[1], spv::StorageClass::Output), "output_u32");
    output_s32 = Name(interface_ptr(S32[1], spv::StorageClass::Output), "output_s32");

    struct PairResult {
        Id EmitContext::*slot;
        Id low;
        Id high;
        const char* tag;
    };
    const std::array results{
        PairResult{&EmitContext::full_result_i32x2, S32[1], S32[1], "full_result_i32x2"},
        PairResult{&EmitContext::full_result_u32x2, U32[1], U32[1], "full_result_u32x2"},
        PairResult{&EmitContext::frexp_result_f32, F32[1], S32[1], "frexp_result_f32"},
    };
    for (const PairResult& entry : results) {
        this->*entry.slot = Name(TypeStruct(entry.low, entry.high), entry.tag);
    }
    if (info.uses_fp64) {
        const std::array<Id, 2> fields{F64[1], S32[1]};
        frexp_result_f64 = Name(TypeStruct(fields[0], fields[1]), "frexp_result_f64");
    }
    if (info.uses_dma) {
        physical_pointer_type_u32 =
            interface_ptr(U32[1], spv::StorageClass::PhysicalStorageBuffer);
    }
}

void EmitContext::DefineInterfaces() {
    const std::array stages{&EmitContext::DefinePushDataBlock, &EmitContext::DefineInputs,
                            &EmitContext::DefineOutputs};
    for (const auto define : stages) {
        (this->*define)();
    }
}

Id EmitContext::SpecConstantU32(u32 constant_id) {
    if (const auto found = spec_constants.find(constant_id); found != spec_constants.end()) {
        return found->second;
    }
    // The default is the id: distinct ids must produce distinct declarations (Sirit merges
    // identical OpSpecConstant words); the pipeline always overrides the value.
    const Id object{SpecConstant(U32[1], constant_id)};
    Decorate(object, spv::Decoration::SpecId, constant_id);
    spec_constants.emplace(constant_id, object);
    return object;
}

EmitContext::SpirvAttribute EmitContext::GetAttributeInfo(::Gcn::NumberFormat fmt, Id object,
                                                          u32 components, bool output,
                                                          bool loaded, bool array) {
    const auto scalar = GetNumberClass(fmt);
    if (scalar == ::Gcn::NumberClass::Float) {
        return {object, output ? output_f32 : input_f32, F32[1], components, false, loaded, array};
    }
    if (scalar == ::Gcn::NumberClass::Uint) {
        return {object, output ? output_u32 : input_u32, U32[1], components, true, loaded, array};
    }
    if (scalar == ::Gcn::NumberClass::Sint) {
        return {object, output ? output_s32 : input_s32, S32[1], components, true, loaded, array};
    }
    UNREACHABLE_MSG("Invalid attribute type {}", fmt);
}

/// A V#'s size in bytes from the flat user data (stride * records, or records for stride 0).
Id EmitContext::GetBufferSize(const u32 index) {
    const auto& flat{buffers[flatbuf_index]};
    ASSERT(flat.buffer_type == BufferType::Flatbuf);
    const auto [flat_id, u32_pointer] = flat.Alias(PointerType::U32);

    const auto word = [&](u32 slot) {
        return OpLoad(U32[1], OpAccessChain(u32_pointer, flat_id, u32_zero_value, ConstU32(slot)));
    };
    const auto record_stride{OpBitFieldUExtract(U32[1], word(index + 1), ConstU32(16u),
                                                ConstU32(14u))};
    const auto record_count{word(index + 2)};

    const auto no_stride{OpIEqual(U1[1], record_stride, u32_zero_value)};
    const auto packed{OpIMul(U32[1], record_count, record_stride)};
    return OpSelect(U32[1], no_stride, record_count, packed);
}

/// The byte offset of each guest buffer below the host's alignment (bound aligned down), from
/// the push data.
void EmitContext::DefineBufferProperties() {
    if (!profile.needs_buffer_offsets) {
        return;
    }
    const auto shift_offset = [&](IR::Type ty, u32 right_shift, PointerSize size, const char* unit,
                                  Id base, u32 bind, BufferDefinition& bound,
                                  const BufferResource& buf_info) {
        if (!True(buf_info.used_types & ty)) {
            return;
        }
        const Id shifted{OpShiftRightLogical(U32[1], base, ConstU32(right_shift))};
        Name(shifted, fmt::format("buf{}_{}_off", bind, unit));
        bound.Offset(size) = shifted;
    };
    for (u32 slot = 0; slot < buffers.size(); ++slot) {
        auto& bound = buffers[slot];
        if (bound.buffer_type != BufferType::Guest) {
            continue;
        }
        const auto& buf_info = info.buffers[slot];
        const u32 bind = bound.binding;
        const u32 word_index = PushData::BufOffsetIndex + (bind >> 4);
        const u32 component = (bind & 0xf) >> 2;
        const u32 bit = (bind & 0x3) << 3;
        const Id address{OpAccessChain(TypePointer(spv::StorageClass::PushConstant, U32[1]),
                                       push_data_block, ConstU32(word_index),
                                       ConstU32(component))};
        const Id packed{OpLoad(U32[1], address)};
        const Id base{OpBitFieldUExtract(U32[1], packed, ConstU32(bit), ConstU32(8U))};
        Name(base, fmt::format("buf{}_off", bind));
        bound.Offset(PointerSize::B8) = base;
        shift_offset(IR::Type::U16, 1U, PointerSize::B16, "word", base, bind, bound, buf_info);
        shift_offset(IR::Type::U32, 2U, PointerSize::B32, "dword", base, bind, bound, buf_info);
        shift_offset(IR::Type::U64, 3U, PointerSize::B64, "qword", base, bind, bound, buf_info);
    }
}

/// Per-vertex values of attributes read per vertex (AMD explicit vertex parameter).
void EmitContext::DefineAmdPerVertexAttribs() {
    if (!profile.supports_amd_shader_explicit_vertex_parameter) {
        return;
    }
    for (s32 slot = 0; slot < runtime_info.hw.fs.num_inputs; ++slot) {
        const auto& in = runtime_info.hw.fs.inputs[slot];
        if (in.IsDefault() || info.fs_interpolation[slot].primary != Qualifier::PerVertex ||
            !info.loads.GetAny(IR::Attribute::Param0 + slot)) {
            continue;
        }
        auto& param = input_params[slot];
        for (u32 vertex = 0; vertex < 3; ++vertex) {
            param.id_array[vertex] = OpInterpolateAtVertexAMD(
                F32[param.num_components], param.id, ConstU32(vertex));
        }
        param.is_loaded = true;
    }
}

/// The flat workgroup index: x + y * nx + z * nx * ny.
void EmitContext::DefineWorkgroupIndex() {
    const auto part = [&](Id vector, u32 component) {
        return OpCompositeExtract(U32[1], vector, component);
    };
    const Id group{OpLoad(U32[3], workgroup_id)};
    const Id counts{OpLoad(U32[3], num_workgroups_id)};
    const Id wg_x{part(group, 0)};
    const Id wg_y{part(group, 1)};
    const Id wg_z{part(group, 2)};
    const Id count_x{part(counts, 0)};
    const Id count_y{part(counts, 1)};
    const Id plane{OpIMul(U32[1], wg_y, count_x)};
    const Id volume{OpIMul(U32[1], wg_z, OpIMul(U32[1], count_x, count_y))};
    workgroup_index_id = OpIAdd(U32[1], OpIAdd(U32[1], wg_x, plane), volume);
    Name(workgroup_index_id, "workgroup_index");
}

void EmitContext::DefineInputs() {
    const auto stage_input = [&](Id spv_type, spv::BuiltIn builtin) {
        return DefineVariable(spv_type, builtin, spv::StorageClass::Input);
    };
    const auto flat_input = [&](Id& target, Id spv_type, spv::BuiltIn builtin) {
        target = stage_input(spv_type, builtin);
        Decorate(target, spv::Decoration::Flat);
    };
    if (info.uses_lane_id) {
        flat_input(subgroup_local_invocation_id, U32.Get(1),
                   spv::BuiltIn::SubgroupLocalInvocationId);
    }
    if (info.loads.GetAny(IR::Attribute::SubgroupLtMask)) {
        flat_input(subgroup_lt_mask, U32.Get(4), spv::BuiltIn::SubgroupLtMask);
    }
    const auto define_patch_inputs = [&](u32 stride) {
        const u32 attrs = Common::AlignUp(stride, 16) >> 4;
        if (attrs > 0) {
            const Id per_vertex{TypeArray(F32[4], ConstU32(attrs))};
            // The input patch size is not known statically: 32, as glslang does.
            input_attr_array = DefineInput(TypeArray(per_vertex, ConstU32(32u)), 0);
            Name(input_attr_array, "in_attrs");
        }
        return attrs;
    };
    switch (sw_stage) {
    case SwStage::Vertex: {
        vertex_index = stage_input(U32.Get(1), spv::BuiltIn::VertexIndex);
        instance_id = stage_input(U32.Get(1), spv::BuiltIn::InstanceIndex);
        struct BaseInput {
            IR::Attribute usage;
            Id EmitContext::*slot;
            spv::BuiltIn builtin;
        };
        const std::array base_inputs{
            BaseInput{IR::Attribute::BaseVertex, &EmitContext::base_vertex,
                      spv::BuiltIn::BaseVertex},
            BaseInput{IR::Attribute::BaseInstance, &EmitContext::base_instance,
                      spv::BuiltIn::BaseInstance},
        };
        for (const BaseInput& entry : base_inputs) {
            if (info.loads.Get(entry.usage)) {
                this->*entry.slot = stage_input(U32.Get(1), entry.builtin);
            }
        }

        const auto fetch_shader = Gcn::ParseFetchShader(info);
        if (!fetch_shader) {
            break;
        }
        for (const auto& attr : fetch_shader->attributes) {
            ASSERT(attr.semantic < IR::NumParams);
            const auto sharp = attr.GetSharp(info);
            const Id value_type{GetAttributeType(*this, sharp.GetNumberFmt())[4]};
            Id bound_id{DefineInput(value_type, attr.semantic)};
            const bool instanced = attr.GetStepRate() != Gcn::VertexAttribute::InstanceIdType::None;
            Name(bound_id, fmt::format("vs_{}attr{}", instanced ? "instance_" : "in_", attr.semantic));
            input_params[attr.semantic] = GetAttributeInfo(sharp.GetNumberFmt(), bound_id, 4, false);
        }
        break;
    }
    case SwStage::Fragment: {
        const bool needs_frag_coord =
            FragmentMotion() || info.loads.GetAny(IR::Attribute::FragCoord) ||
            (info.loads.GetAny(IR::Attribute::BaryCoordPullModel) &&
             !profile.supports_amd_shader_explicit_vertex_parameter);
        if (needs_frag_coord) {
            frag_coord = stage_input(F32.Get(4), spv::BuiltIn::FragCoord);
        }
        if (info.loads.Get(IR::Attribute::IsFrontFace)) {
            front_facing = stage_input(U1.Get(1), spv::BuiltIn::FrontFacing);
        }
        if (info.loads.GetAny(IR::Attribute::RenderTargetIndex)) {
            output_layer = stage_input(U32.Get(1), spv::BuiltIn::Layer);
            Decorate(output_layer, spv::Decoration::Flat);
        }
        if (info.loads.Get(IR::Attribute::SampleIndex)) {
            flat_input(sample_index, U32.Get(1), spv::BuiltIn::SampleId);
        }
        if (info.loads.Get(IR::Attribute::IsHelperInvocation)) {
            const auto invocation = spv::BuiltIn::HelperInvocation;
            helper_invocation = stage_input(U1.Get(1), invocation);
        }
        if (info.loads.Get(IR::Attribute::SampleMask)) {
            sample_mask_in = stage_input(TypeArray(U32[1], u32_one_value),
                                         spv::BuiltIn::SampleMask);
        }

        struct BaryInput {
            IR::Attribute usage;
            Id EmitContext::*field;
            spv::BuiltIn amd;
            spv::BuiltIn khr;
            u32 amd_components;
            u32 khr_components;
            bool shares_coord;
            bool needs_sample;
        };
        static constexpr BaryInput bary_inputs[] = {
            {IR::Attribute::BaryCoordSmooth, &EmitContext::bary_coord_smooth,
             spv::BuiltIn::BaryCoordSmoothAMD, spv::BuiltIn::BaryCoordKHR, 2, 3, true, false},
            {IR::Attribute::BaryCoordSmoothCentroid, &EmitContext::bary_coord_smooth_centroid,
             spv::BuiltIn::BaryCoordSmoothCentroidAMD, spv::BuiltIn::BaryCoordKHR, 2, 3, true,
             false},
            {IR::Attribute::BaryCoordSmoothSample, &EmitContext::bary_coord_smooth_sample,
             spv::BuiltIn::BaryCoordSmoothSampleAMD, spv::BuiltIn::BaryCoordKHR, 2, 3, true, true},
            {IR::Attribute::BaryCoordPullModel, &EmitContext::bary_coord_pull_model,
             spv::BuiltIn::BaryCoordPullModelAMD, spv::BuiltIn::BaryCoordKHR, 3, 3, true, false},
            {IR::Attribute::BaryCoordNoPersp, &EmitContext::bary_coord_nopersp,
             spv::BuiltIn::BaryCoordNoPerspAMD, spv::BuiltIn::BaryCoordNoPerspKHR, 2, 3, false,
             false},
            {IR::Attribute::BaryCoordNoPerspSample, &EmitContext::bary_coord_nopersp_sample,
             spv::BuiltIn::BaryCoordNoPerspSampleAMD, spv::BuiltIn::BaryCoordNoPerspKHR, 2, 3,
             false, false},
        };
        for (const BaryInput& entry : bary_inputs) {
            if (!info.loads.GetAny(entry.usage)) {
                continue;
            }
            if (profile.supports_amd_shader_explicit_vertex_parameter) {
                this->*entry.field = DefineVariable(
                    F32[entry.amd_components], entry.amd, spv::StorageClass::Input);
                continue;
            }
            if (!profile.supports_fragment_shader_barycentric) {
                continue;
            }
            if (entry.shares_coord && ValidId(bary_coord)) {
                continue;
            }
            const Id target{
                DefineVariable(F32[entry.khr_components], entry.khr, spv::StorageClass::Input)};
            if (entry.shares_coord) {
                bary_coord = target;
            } else {
                this->*entry.field = target;
            }
            if (entry.needs_sample && !ValidId(sample_index)) {
                sample_index = stage_input(U32.Get(1), spv::BuiltIn::SampleId);
                Decorate(sample_index, spv::Decoration::Flat);
            }
        }

        const bool clip_inputs = runtime_info.hw.fs.clip_distance_emulation;
        // Emulated clip distances come as the last input (location 0, the others after it).
        const auto input_count = runtime_info.hw.fs.num_inputs - (clip_inputs ? 1 : 0);

        for (s32 slot = 0; slot < input_count; ++slot) {
            const auto& in = runtime_info.hw.fs.inputs[slot];
            if (in.IsDefault()) {
                continue;
            }
            const IR::Attribute usage = IR::Attribute::Param0 + slot;
            // An interpolator the shader does not read needs no input: two SPI_PS_INPUT_CNTL
            // slots may share an OFFSET (the game does: one is left unused), and two SPIR-V
            // inputs at one Location are invalid (VUID-StandaloneSpirv-OpEntryPoint-08721).
            if (!info.loads.GetAny(usage)) {
                continue;
            }
            const u32 components = info.loads.NumComponents(usage);
            const auto [interp, auxiliary] = info.fs_interpolation[slot];
            const Id value_type = F32[components];
            const u32 location = in.param_index + (clip_inputs ? 1 : 0);
            Id bound_id;
            if (interp == Qualifier::PerVertex &&
                profile.supports_fragment_shader_barycentric) {
                bound_id = Name(DefineInput(TypeArray(value_type, ConstU32(3U)), location),
                               fmt::format("fs_in_attr{}_p", slot));
            } else {
                bound_id = Name(DefineInput(value_type, location), fmt::format("fs_in_attr{}", slot));
            }
            if (interp == Qualifier::PerVertex) {
                const auto per_vertex_deco =
                    profile.supports_amd_shader_explicit_vertex_parameter
                        ? spv::Decoration::ExplicitInterpAMD
                        : spv::Decoration::PerVertexKHR;
                Decorate(bound_id, per_vertex_deco);
            } else if (interp != Qualifier::Smooth) {
                const auto interp_deco = interp == Qualifier::Flat
                                             ? spv::Decoration::Flat
                                             : spv::Decoration::NoPerspective;
                Decorate(bound_id, interp_deco);
            }
            if (auxiliary != Qualifier::None) {
                const auto aux_deco = auxiliary == Qualifier::Centroid
                                          ? spv::Decoration::Centroid
                                          : spv::Decoration::Sample;
                Decorate(bound_id, aux_deco);
            }
            input_params[slot] =
                GetAttributeInfo(::Gcn::NumberFormat::Float, bound_id, components, false, false,
                                 interp == Qualifier::PerVertex);
        }

        if (clip_inputs) {
            const auto clip_type = F32[MaxEmulatedClipDistances];
            const auto clip_attr =
                Name(DefineInput(clip_type, 0), fmt::format("cldist_attr{}", 0));
            input_params[input_count] = GetAttributeInfo(
                ::Gcn::NumberFormat::Float, clip_attr, MaxEmulatedClipDistances, false);
        }
        break;
    }
    case SwStage::Compute: {
        const bool needs_group = info.loads.GetAny(IR::Attribute::WorkgroupIndex);
        if (needs_group || info.loads.GetAny(IR::Attribute::WorkgroupId)) {
            workgroup_id = stage_input(U32.Get(3), spv::BuiltIn::WorkgroupId);
        }
        struct ComputeInput {
            IR::Attribute usage;
            Id EmitContext::*slot;
            spv::BuiltIn builtin;
            Id spv_type;
        };
        const std::array group_inputs{
            ComputeInput{IR::Attribute::WorkgroupIndex, &EmitContext::num_workgroups_id,
                         spv::BuiltIn::NumWorkgroups, U32.Get(3)},
            ComputeInput{IR::Attribute::LocalInvocationId, &EmitContext::local_invocation_id,
                         spv::BuiltIn::LocalInvocationId, U32.Get(3)},
        };
        for (const ComputeInput& entry : group_inputs) {
            if (info.loads.GetAny(entry.usage)) {
                this->*entry.slot = stage_input(entry.spv_type, entry.builtin);
            }
        }
        if (info.loads.Get(IR::Attribute::LocalInvocationIndex)) {
            local_invocation_index =
                stage_input(U32.Get(1), spv::BuiltIn::LocalInvocationIndex);
        }
        break;
    }
    case SwStage::Geometry: {
        const auto primitive = spv::BuiltIn::PrimitiveId;
        primitive_id = stage_input(U32.Get(1), primitive);
        const Id clip_array{TypeArray(F32[1], ConstU32(1u))};
        const auto block_type = Name(TypeStruct(F32[4], F32[1], clip_array), "gl_PerVertex");
        const std::array<const char*, 3> field_names{"gl_Position", "gl_PointSize",
                                                     "gl_ClipDistance"};
        const std::array field_builtins{spv::BuiltIn::Position, spv::BuiltIn::PointSize,
                                        spv::BuiltIn::ClipDistance};
        for (u32 field = 0; field < field_names.size(); ++field) {
            MemberName(block_type, field, field_names[field]);
            MemberDecorate(block_type, field, spv::Decoration::BuiltIn,
                           static_cast<u32>(field_builtins[field]));
        }
        Decorate(block_type, spv::Decoration::Block);
        const auto vertex_count = NumVertices(runtime_info.hw.gs.in_primitive);
        const auto vertex_type = TypeArray(block_type, ConstU32(vertex_count));
        gl_in = Name(DefineVar(vertex_type, spv::StorageClass::Input), "gl_in");
        interfaces.push_back(gl_in);

        const auto param_count = runtime_info.hw.gs.in_vertex_data_size / 4 - 1u;
        for (int param = 0; param < param_count; ++param) {
            const Id value_type{TypeArray(F32[4], ConstU32(vertex_count))};
            const Id bound_id{DefineInput(value_type, param)};
            Name(bound_id, fmt::format("gs_in_attr{}", param));
            input_params[param] =
                GetAttributeInfo(::Gcn::NumberFormat::Float, bound_id, 4, false, false, true);
        }
        break;
    }
    case SwStage::TessellationControl: {
        invocation_id = stage_input(U32.Get(1), spv::BuiltIn::InvocationId);
        patch_vertices = stage_input(U32.Get(1), spv::BuiltIn::PatchVertices);
        primitive_id = stage_input(U32.Get(1), spv::BuiltIn::PrimitiveId);

        define_patch_inputs(runtime_info.sw.tcs.ls_stride);
        break;
    }
    case SwStage::TessellationEval: {
        const auto coord = spv::BuiltIn::TessCoord;
        tess_coord = DefineInput(F32[3], std::nullopt, coord);
        const auto primitive = spv::BuiltIn::PrimitiveId;
        primitive_id = stage_input(U32.Get(1), primitive);

        const u32 base_location =
            define_patch_inputs(runtime_info.sw.tes.hs_output_cp_stride);
        for (size_t slot = 0; slot < 30; ++slot) {
            if (!(info.uses_patches & (1U << slot))) {
                continue;
            }
            const Id patch_var{DefineInput(F32[4], base_location + slot)};
            Decorate(patch_var, spv::Decoration::Patch);
            Name(patch_var, fmt::format("patch_in{}", slot));
            patches[slot] = patch_var;
        }
        break;
    }
    default:
        break;
    }
}

} // namespace Shader::Backend::SPIRV
