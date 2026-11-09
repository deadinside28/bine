// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// The SPIR-V backend's driver: each IR instruction goes to its Emit<Opcode> function (operands
// converted by the function's parameter types), the abstract syntax list becomes structured
// control flow, and the module gets its capabilities, entry point, execution modes and float
// controls.
#include <span>
#include <vector>
#include <type_traits>
#include <utility>
#include <mutex>

#include "common/func_traits.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "shader/ir/program.h"
#include "shader/runtime_info.h"
#include "shader/ir/basic_block.h"
#include "shader/backend/spirv/emit_spirv.h"
#include "shader/backend/spirv/spirv_emit_context.h"
#include "shader/backend/spirv/emit_spirv_instructions.h"

#include <magic_enum/magic_enum.hpp>

namespace Shader::Backend::SPIRV {

namespace {

// Instruction dispatch.

/// An IR operand as the Emit function's parameter type.
template <typename ArgType>
ArgType ConvertArg(EmitContext& c, const IR::Value& operand) {
    if constexpr (std::is_same_v<ArgType, const IR::Value&>) {
        return operand;
    } else if constexpr (std::is_same_v<ArgType, Id>) {
        return c.Def(operand);
    } else if constexpr (std::is_same_v<ArgType, u32>) {
        return operand.U32();
    } else if constexpr (std::is_same_v<ArgType, u64>) {
        return operand.U64();
    } else if constexpr (std::is_same_v<ArgType, bool>) {
        return operand.U1();
    } else if constexpr (std::is_same_v<ArgType, IR::VectorReg>) {
        return operand.VectorReg();
    } else if constexpr (std::is_same_v<ArgType, IR::Attribute>) {
        return operand.Attribute();
    } else if constexpr (std::is_same_v<ArgType, IR::ScalarReg>) {
        return operand.ScalarReg();
    } else if constexpr (std::is_same_v<ArgType, IR::Patch>) {
        return operand.Patch();
    } else if constexpr (std::is_same_v<ArgType, const char*>) {
        return operand.StringLiteral();
    }
    UNREACHABLE();
}

template <auto emit_fn, typename... CallArgs>
void StoreDefinition(EmitContext& c, IR::Inst* instr, CallArgs... call_args) {
    instr->SetDefinition<Id>(emit_fn(c, std::forward<CallArgs>(call_args)...));
}

/// Calls `func` (taking the context, optionally the instruction, then the operands); an Id
/// result becomes the instruction's definition.
template <auto emit_fn, bool with_inst, size_t... Index>
void Call(EmitContext& c, IR::Inst* instr, std::index_sequence<Index...>) {
    using FnTraits = Common::FuncTraits<decltype(emit_fn)>;
    if constexpr (std::is_same_v<typename FnTraits::ReturnType, Id>) {
        if constexpr (with_inst) {
            StoreDefinition<emit_fn>(
                c, instr, instr,
                ConvertArg<typename FnTraits::template ArgType<Index + 2>>(c, instr->Arg(Index))...);
        } else {
            StoreDefinition<emit_fn>(
                c, instr,
                ConvertArg<typename FnTraits::template ArgType<Index + 1>>(c, instr->Arg(Index))...);
        }
    } else {
        if constexpr (with_inst) {
            emit_fn(c, instr,
                 ConvertArg<typename FnTraits::template ArgType<Index + 2>>(c, instr->Arg(Index))...);
        } else {
            emit_fn(c, ConvertArg<typename FnTraits::template ArgType<Index + 1>>(c, instr->Arg(Index))...);
        }
    }
}

template <auto emit_fn>
void Call(EmitContext& c, IR::Inst* instr) {
    using FnTraits = Common::FuncTraits<decltype(emit_fn)>;
    static_assert(FnTraits::NUM_ARGS >= 1, "Insufficient arguments");
    if constexpr (FnTraits::NUM_ARGS == 1) {
        Call<emit_fn, false>(c, instr, std::make_index_sequence<0>{});
    } else {
        constexpr bool with_inst =
            std::is_same_v<typename FnTraits::template ArgType<1>, IR::Inst*>;
        Call<emit_fn, with_inst>(
            c, instr, std::make_index_sequence<FnTraits::NUM_ARGS - (with_inst ? 2 : 1)>{});
    }
}

void Dispatch(EmitContext& c, IR::Inst* instr) {
    switch (instr->GetOpcode()) {
#define OPCODE(opcode_name, unused_result, ...)                                                    \
    case IR::Opcode::opcode_name:                                                                  \
        return Call<&Emit##opcode_name>(c, instr);
#include "shader/ir/opcodes.inc"
#undef OPCODE
    }
    UNREACHABLE_MSG("Invalid opcode {}", instr->GetOpcode());
}

/// The SPIR-V type of a phi (its IR type is in its flags).
Id PhiType(const EmitContext& c, IR::Type type) {
    switch (type) {
    case IR::Type::U32x3:
        return c.U32[3];
    case IR::Type::U1:
        return c.U1[1];
    case IR::Type::U32x2:
        return c.U32[2];
    case IR::Type::U32:
        return c.U32[1];
    case IR::Type::U32x4:
        return c.U32[4];
    case IR::Type::F32:
        return c.F32[1];
    case IR::Type::U64:
        return c.U64;
    default:
        UNREACHABLE_MSG("Phi node type {}", type);
    }
}

// Control flow.

/// Emits the syntax list: blocks with their instructions, and the merges and branches of ifs,
/// loops, breaks and returns.
void VisitSyntax(EmitContext& c, const IR::Program& program) {
    using Kind = IR::AbstractSyntaxNode::Type;
    IR::Block* previous_block{};
    for (const IR::AbstractSyntaxNode& entry : program.syntax_list) {
        switch (entry.type) {
        case Kind::Block: {
            const Id label{entry.data.block->Definition<Id>()};
            if (previous_block != nullptr) {
                c.OpBranch(label);
            }
            previous_block = entry.data.block;
            c.AddLabel(label);
            for (IR::Inst& instruction : entry.data.block->Instructions()) {
                Dispatch(c, &instruction);
            }
            // Phis name the block that ends a predecessor, which may be a later label.
            c.first_to_last_label_map[label.value] = c.last_label;
            break;
        }
        case Kind::If: {
            const Id body_label{entry.data.if_node.body->Definition<Id>()};
            const Id merge_label{entry.data.if_node.merge->Definition<Id>()};
            c.OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
            c.OpBranchConditional(c.Def(entry.data.if_node.cond), body_label, merge_label);
            break;
        }
        case Kind::Loop: {
            const Id continue_label{entry.data.loop.continue_block->Definition<Id>()};
            const Id body_label{entry.data.loop.body->Definition<Id>()};
            const Id endloop_label{entry.data.loop.merge->Definition<Id>()};
            c.OpLoopMerge(endloop_label, continue_label, spv::LoopControlMask::MaskNone);
            c.OpBranch(body_label);
            break;
        }
        case Kind::Break: {
            const Id skip_label{entry.data.break_node.skip->Definition<Id>()};
            const Id break_label{entry.data.break_node.merge->Definition<Id>()};
            c.OpBranchConditional(c.Def(entry.data.break_node.cond), break_label, skip_label);
            break;
        }
        case Kind::EndIf:
            if (previous_block != nullptr) {
                c.OpBranch(entry.data.end_if.merge->Definition<Id>());
            }
            break;
        case Kind::Repeat: {
            const Id merge_label{entry.data.repeat.merge->Definition<Id>()};
            const Id cond{c.Def(entry.data.repeat.cond)};
            const Id loop_header_label{entry.data.repeat.loop_header->Definition<Id>()};
            c.OpBranchConditional(cond, loop_header_label, merge_label);
            break;
        }
        case Kind::Return:
            c.OpReturn();
            break;
        case Kind::Unreachable:
            c.OpUnreachable();
            break;
        }
        if (entry.type != Kind::Block) {
            previous_block = nullptr;
        }
    }
}

Id BuildMain(EmitContext& c, const IR::Program& program) {
    const Id function_type{c.TypeFunction(c.void_id)};
    const Id main{c.OpFunction(c.void_id, spv::FunctionControlMask::MaskNone, function_type)};
    for (IR::Block* const block : program.blocks) {
        block->SetDefinition(c.OpLabel());
    }
    VisitSyntax(c, program);
    c.OpFunctionEnd();
    return main;
}

/// Phis were emitted before their operands' definitions existed: fill them now, in order.
void FillPhis(const IR::Program& program, EmitContext& c) {
    auto it{program.blocks.front()->begin()};
    size_t block_number{0};
    c.PatchDeferredPhi([&](u32 phi_arg, Id first_parent) {
        if (phi_arg == 0) {
            ++it;
            while (it == program.blocks[block_number]->end() ||
                   it->GetOpcode() != IR::Opcode::Phi) {
                ++block_number;
                it = program.blocks[block_number]->begin();
            }
        }
        ASSERT(it != program.blocks[block_number]->end());
        const Id value = c.Def(it->Arg(phi_arg));
        const Id parent = c.first_to_last_label_map[first_parent.value];
        return std::make_pair(value, parent);
    });
}

// Module setup.

spv::ExecutionMode InputMode(::Gcn::PrimitiveType type) {
    switch (type) {
    case ::Gcn::PrimitiveType::PointList:
        return spv::ExecutionMode::InputPoints;
    case ::Gcn::PrimitiveType::LineStrip:
    case ::Gcn::PrimitiveType::LineList:
        return spv::ExecutionMode::InputLines;
    case ::Gcn::PrimitiveType::RectList:
    case ::Gcn::PrimitiveType::TriangleStrip:
    case ::Gcn::PrimitiveType::TriangleList:
        return spv::ExecutionMode::Triangles;
    case ::Gcn::PrimitiveType::AdjTriangleList:
        return spv::ExecutionMode::InputTrianglesAdjacency;
    case ::Gcn::PrimitiveType::AdjLineList:
        return spv::ExecutionMode::InputLinesAdjacency;
    default:
        UNREACHABLE_MSG("Unknown input primitive type {}", u32(type));
    }
}

spv::ExecutionMode OutputMode(::Gcn::GsOutputPrimitiveType type) {
    switch (type) {
    case ::Gcn::GsOutputPrimitiveType::PointList:
        return spv::ExecutionMode::OutputVertices;
    case ::Gcn::GsOutputPrimitiveType::LineStrip:
        return spv::ExecutionMode::OutputLineStrip;
    case ::Gcn::GsOutputPrimitiveType::TriangleStrip:
        return spv::ExecutionMode::OutputTriangleStrip;
    default:
        UNREACHABLE_MSG("Unknown output primitive type {}", u32(type));
    }
}

spv::ExecutionMode TessMode(::Gcn::TessellationType primitive) {
    switch (primitive) {
    case ::Gcn::TessellationType::Isoline:
        return spv::ExecutionMode::Isolines;
    case ::Gcn::TessellationType::Triangle:
        return spv::ExecutionMode::Triangles;
    case ::Gcn::TessellationType::Quad:
        return spv::ExecutionMode::Quads;
    }
    UNREACHABLE_MSG("Tessellation primitive {}", magic_enum::enum_name(primitive));
}

spv::ExecutionMode TessMode(::Gcn::TessellationPartitioning spacing) {
    if (spacing == ::Gcn::TessellationPartitioning::Pow2) {
        // Rounds factors to powers of 2: no Vulkan equivalent, integer spacing is closest.
        LOG_WARNING(Render_Vulkan, "Tessellation partitioning Pow2 has no Vulkan equivalent, "
                                   "falling back to SpacingEqual");
        return spv::ExecutionMode::SpacingEqual;
    }
    switch (spacing) {
    case ::Gcn::TessellationPartitioning::FracEven:
        return spv::ExecutionMode::SpacingFractionalEven;
    case ::Gcn::TessellationPartitioning::Integer:
        return spv::ExecutionMode::SpacingEqual;
    case ::Gcn::TessellationPartitioning::FracOdd:
        return spv::ExecutionMode::SpacingFractionalOdd;
    default:
        break;
    }
    UNREACHABLE_MSG("Tessellation spacing {}", magic_enum::enum_name(spacing));
}

void DeclareCapabilities(const Info& shader_info, const Profile& profile,
                         const RuntimeInfo& runtime_info, EmitContext& c) {
    using spv::Capability;
    c.AddCapability(Capability::Image1D);
    c.AddCapability(Capability::Sampled1D);
    c.AddCapability(Capability::ImageQuery);
    c.AddCapability(Capability::Int8);
    c.AddCapability(Capability::Int16);
    c.AddCapability(Capability::Int64);
    c.AddCapability(Capability::StorageBuffer8BitAccess);
    c.AddCapability(Capability::StorageBuffer16BitAccess);
    if (shader_info.uses_fp64) {
        c.AddCapability(Capability::Float64);
    }
    if (shader_info.uses_fp16) {
        c.AddCapability(Capability::Float16);
    }
    if (shader_info.has_storage_images) {
        c.AddCapability(Capability::StorageImageExtendedFormats);
        c.AddCapability(Capability::StorageImageReadWithoutFormat);
        c.AddCapability(Capability::StorageImageWriteWithoutFormat);
        if (profile.supports_image_load_store_lod) {
            c.AddExtension("SPV_AMD_shader_image_load_store_lod");
            c.AddCapability(Capability::ImageReadWriteLodAMD);
        }
    }
    if (shader_info.has_image_gather) {
        c.AddCapability(Capability::ImageGatherExtended);
    }
    if (shader_info.has_image_query) {
        c.AddCapability(Capability::ImageQuery);
    }
    const bool float_min_max =
        (shader_info.uses_image_atomic_float_min_max && profile.supports_image_fp32_atomic_min_max) ||
        (shader_info.uses_buffer_atomic_float_min_max && profile.supports_buffer_fp32_atomic_min_max);
    if (float_min_max) {
        c.AddExtension("SPV_EXT_shader_atomic_float_min_max");
        c.AddCapability(Capability::AtomicFloat32MinMaxEXT);
    }
    if (shader_info.uses_lane_id) {
        c.AddCapability(Capability::GroupNonUniform);
    }
    if (shader_info.uses_group_quad) {
        c.AddCapability(Capability::GroupNonUniformQuad);
    }
    if (shader_info.uses_group_shuffle) {
        c.AddCapability(Capability::GroupNonUniformShuffle);
    }
    if (shader_info.uses_group_ballot || shader_info.loads.Get(IR::Attribute::SubgroupLtMask)) {
        c.AddCapability(Capability::GroupNonUniformBallot);
    }
    if (shader_info.uses_shader_clock) {
        if (c.profile.supports_shader_subgroup_clock) {
            c.AddExtension("SPV_KHR_shader_clock");
            c.AddCapability(Capability::ShaderClockKHR);
        } else {
            LOG_WARNING(Render_Recompiler,
                        "Shader requires support for ShaderClockKHR capability"
                        " that your Vulkan instance does not advertise. Results may vary");
        }
    }
    const auto sw_stage = shader_info.sw_stage;
    if (sw_stage == SwStage::Vertex) {
        c.AddExtension("SPV_KHR_shader_draw_parameters");
        c.AddCapability(Capability::DrawParameters);
    }
    if (sw_stage == SwStage::Geometry) {
        c.AddCapability(Capability::Geometry);
    }
    if (shader_info.hw_stage == HwStage::Fragment) {
        if (profile.supports_amd_shader_explicit_vertex_parameter) {
            c.AddExtension("SPV_AMD_shader_explicit_vertex_parameter");
        } else if (profile.supports_fragment_shader_barycentric) {
            c.AddExtension("SPV_KHR_fragment_shader_barycentric");
            c.AddCapability(Capability::FragmentBarycentricKHR);
            c.AddCapability(Capability::InterpolationFunction);
        }
        const auto& addr = runtime_info.hw.fs.addr_flags;
        const bool per_sample_barycentrics =
            !profile.supports_amd_shader_explicit_vertex_parameter &&
            profile.supports_fragment_shader_barycentric &&
            shader_info.loads.Get(IR::Attribute::BaryCoordSmoothSample);
        if (shader_info.loads.Get(IR::Attribute::SampleIndex) || addr.linear_sample_ena ||
            addr.persp_sample_ena || per_sample_barycentrics) {
            c.AddCapability(Capability::SampleRateShading);
        }
        if (shader_info.loads.GetAny(IR::Attribute::RenderTargetIndex)) {
            c.AddCapability(Capability::Geometry);
        }
        if (shader_info.stores.Get(IR::Attribute::StencilRef) && profile.supports_shader_stencil_export) {
            c.AddExtension("SPV_EXT_shader_stencil_export");
            c.AddCapability(Capability::StencilExportEXT);
        }
    }
    if (sw_stage == SwStage::TessellationControl || sw_stage == SwStage::TessellationEval) {
        c.AddCapability(Capability::Tessellation);
    }
    if (sw_stage == SwStage::Vertex || sw_stage == SwStage::TessellationControl ||
        sw_stage == SwStage::TessellationEval) {
        if (shader_info.stores.GetAny(IR::Attribute::RenderTargetIndex)) {
            c.AddCapability(Capability::ShaderLayer);
        }
        if (shader_info.stores.GetAny(IR::Attribute::ViewportIndex)) {
            c.AddCapability(Capability::ShaderViewportIndex);
        }
    } else if (sw_stage == SwStage::Geometry && shader_info.stores.GetAny(IR::Attribute::ViewportIndex)) {
        c.AddCapability(Capability::MultiViewport);
    }
    if (shader_info.uses_dma || shader_info.uses_paged_buffers || c.VertexMotion()) {
        c.AddCapability(Capability::PhysicalStorageBufferAddresses);
        c.AddExtension("SPV_KHR_physical_storage_buffer");
    }
    const auto shared_type_count = std::popcount(static_cast<u32>(shader_info.shared_types));
    if (shared_type_count > 1 && profile.supports_workgroup_explicit_memory_layout) {
        c.AddExtension("SPV_KHR_workgroup_memory_explicit_layout");
        c.AddCapability(Capability::WorkgroupMemoryExplicitLayoutKHR);
        c.AddCapability(Capability::WorkgroupMemoryExplicitLayout16BitAccessKHR);
    }
    if (shader_info.uses_buffer_int64_atomics || shader_info.uses_shared_int64_atomics) {
        ASSERT_MSG(!shader_info.uses_buffer_int64_atomics || c.profile.supports_buffer_int64_atomics,
                   "Shader requires support for atomic Int64 buffer operations that your "
                   "Vulkan instance does not advertise");
        ASSERT_MSG(!shader_info.uses_shared_int64_atomics || c.profile.supports_shared_int64_atomics,
                   "Shader requires support for atomic Int64 shared memory operations that "
                   "your Vulkan instance does not advertise");
        c.AddCapability(Capability::Int64Atomics);
    }
}

void DeclareEntryPoint(const Info& shader_info, EmitContext& c, Id main) {
    const std::span interfaces(c.interfaces.data(), c.interfaces.size());
    const auto& rt = c.runtime_info;
    spv::ExecutionModel model{};
    switch (shader_info.sw_stage) {
    case SwStage::Compute: {
        model = spv::ExecutionModel::GLCompute;
        const auto& size = rt.hw.cs.workgroup_size;
        c.AddExecutionMode(main, spv::ExecutionMode::LocalSize, size[0], size[1], size[2]);
        break;
    }
    case SwStage::TessellationControl:
        model = spv::ExecutionModel::TessellationControl;
        c.AddCapability(spv::Capability::Tessellation);
        c.AddExecutionMode(main, spv::ExecutionMode::OutputVertices,
                           rt.sw.tcs.NumOutputControlPoints());
        break;
    case SwStage::Vertex:
        model = spv::ExecutionModel::Vertex;
        break;
    case SwStage::TessellationEval:
        model = spv::ExecutionModel::TessellationEvaluation;
        c.AddExecutionMode(main, TessMode(rt.sw.tes.tess_partitioning));
        c.AddExecutionMode(main, TessMode(rt.sw.tes.tess_type));
        c.AddExecutionMode(main,
                           rt.sw.tes.tess_topology == ::Gcn::TessellationTopology::TriangleCcw
                               ? spv::ExecutionMode::VertexOrderCcw
                               : spv::ExecutionMode::VertexOrderCw);
        break;
    case SwStage::Fragment:
        model = spv::ExecutionModel::Fragment;
        c.AddExecutionMode(main, c.profile.lower_left_origin_mode
                                      ? spv::ExecutionMode::OriginLowerLeft
                                      : spv::ExecutionMode::OriginUpperLeft);
        if (shader_info.has_discard) {
            c.AddCapability(spv::Capability::DemoteToHelperInvocation);
        }
        if (shader_info.stores.GetAny(IR::Attribute::Depth)) {
            c.AddExecutionMode(main, spv::ExecutionMode::DepthReplacing);
        }
        break;
    case SwStage::Geometry:
        model = spv::ExecutionModel::Geometry;
        c.AddExecutionMode(main, InputMode(rt.hw.gs.in_primitive));
        c.AddExecutionMode(main, spv::ExecutionMode::OutputVertices, rt.hw.gs.output_vertices);
        c.AddExecutionMode(main, OutputMode(rt.hw.gs.out_primitive[0]));
        c.AddExecutionMode(main, spv::ExecutionMode::Invocations, rt.hw.gs.num_invocations);
        break;
    default:
        UNREACHABLE_MSG("Stage {}", u32(shader_info.hw_stage));
    }
    c.AddEntryPoint(model, main, "main", interfaces);
}

// Float controls (SPV_KHR_float_controls): the shader's denorm, rounding and inf/nan modes
// where the host supports them per width.

void WarnOnce(std::once_flag& flag, const char* message) {
    std::call_once(flag, [message] { LOG_WARNING(Render_Vulkan, "{}", message); });
}

/// The mode for `width` if supported (with its capability), else a warning once.
void EnableFloatMode(EmitContext& c, Id main, bool supported, spv::Capability capability,
                     spv::ExecutionMode mode, u32 width, std::once_flag& warned,
                     const char* unsupported) {
    if (!supported) {
        WarnOnce(warned, unsupported);
        return;
    }
    c.AddCapability(capability);
    c.AddExecutionMode(main, mode, width);
}

void DeclareDenormMode(EmitContext& c, const Profile& profile, const RuntimeInfo& runtime_info,
                       Id main) {
    using enum ::Gcn::FpDenormMode;
    static std::once_flag f32_flush, mixed, f16_flush, f64_flush, f16_keep, f64_keep;
    const auto mode32 = runtime_info.props.fp_denorm_mode32;
    if (mode32 != InOutFlush) {
        LOG_WARNING(Render_Vulkan, "Unknown FP denorm mode {}", u32(mode32));
    } else {
        EnableFloatMode(c, main, profile.support_fp32_denorm_flush,
                        spv::Capability::DenormFlushToZero,
                        spv::ExecutionMode::DenormFlushToZero, 32U, f32_flush,
                        "Float32 denorm flushing is not supported by the GPU");
    }
    if (!c.info.uses_fp16 && !c.info.uses_fp64) {
        return;
    }
    const auto mode16_64 = runtime_info.props.fp_denorm_mode16_64;
    if (mode16_64 != mode32 && !profile.supports_denorm_behavior_independence) {
        WarnOnce(mixed, "Float32 and Float16/64 denorm modes are different but the GPU does "
                        "not support that");
        return;
    }
    if (mode16_64 == InOutAllow) {
        EnableFloatMode(c, main, profile.support_fp16_denorm_preserve,
                        spv::Capability::DenormPreserve, spv::ExecutionMode::DenormPreserve, 16U,
                        f16_keep, "Float16 denorm preserving is not supported by the GPU");
        EnableFloatMode(c, main, profile.support_fp64_denorm_preserve,
                        spv::Capability::DenormPreserve, spv::ExecutionMode::DenormPreserve, 64U,
                        f64_keep, "Float64 denorm preserving is not supported by the GPU");
    } else if (mode16_64 == InOutFlush) {
        EnableFloatMode(c, main, profile.support_fp16_denorm_flush,
                        spv::Capability::DenormFlushToZero,
                        spv::ExecutionMode::DenormFlushToZero, 16U, f16_flush,
                        "Float16 denorm flushing is not supported by the GPU");
        EnableFloatMode(c, main, profile.support_fp64_denorm_flush,
                        spv::Capability::DenormFlushToZero,
                        spv::ExecutionMode::DenormFlushToZero, 64U, f64_flush,
                        "Float64 denorm flushing is not supported by the GPU");
    } else {
        LOG_WARNING(Render_Vulkan, "Unknown Float16/64 denorm mode {}", u32(mode16_64));
    }
}

void DeclareRoundingMode(EmitContext& c, const Profile& profile,
                         const RuntimeInfo& runtime_info, Id main) {
    using enum ::Gcn::FpRoundMode;
    static std::once_flag f32_rtz, mixed, f16_rtz, f64_rtz;
    const auto mode32 = runtime_info.props.fp_round_mode32;
    if (mode32 == ToZero) {
        EnableFloatMode(c, main, profile.support_fp32_round_to_zero,
                        spv::Capability::RoundingModeRTZ, spv::ExecutionMode::RoundingModeRTZ, 32U,
                        f32_rtz, "Float32 rounding to zero is not supported by the GPU");
    } else if (mode32 != NearestEven) {
        LOG_WARNING(Render_Vulkan, "Unimplemented FP rounding mode {}",
                    magic_enum::enum_name(mode32));
    }
    if (!c.info.uses_fp16 && !c.info.uses_fp64) {
        return;
    }
    const auto mode16_64 = runtime_info.props.fp_round_mode16_64;
    if (mode16_64 != mode32 && !profile.supports_rounding_mode_independence) {
        WarnOnce(mixed, "Float32 and Float16/64 rounding modes are different but the GPU does "
                        "not support that");
        return;
    }
    if (mode16_64 != ToZero) {
        if (mode16_64 != NearestEven) {
            LOG_WARNING(Render_Vulkan, "Unknown Float16/64 rounding mode {}", u32(mode16_64));
        }
        return;
    }
    if (c.info.uses_fp16) {
        EnableFloatMode(c, main, profile.support_fp16_round_to_zero,
                        spv::Capability::RoundingModeRTZ, spv::ExecutionMode::RoundingModeRTZ, 16U,
                        f16_rtz, "Float16 rounding to zero is not supported by the GPU");
    }
    if (c.info.uses_fp64) {
        EnableFloatMode(c, main, profile.support_fp64_round_to_zero,
                        spv::Capability::RoundingModeRTZ, spv::ExecutionMode::RoundingModeRTZ, 64U,
                        f64_rtz, "Float64 rounding to zero is not supported by the GPU");
    }
}

void DeclareInfNanPreserveMode(EmitContext& c, const Profile& profile, Id main) {
    static std::once_flag f32_warned, f16_warned, f64_warned;
    if (profile.support_fp16_signed_zero_inf_nan_preserve ||
        profile.support_fp32_signed_zero_inf_nan_preserve ||
        profile.support_fp64_signed_zero_inf_nan_preserve) {
        c.AddCapability(spv::Capability::SignedZeroInfNanPreserve);
    }
    const auto add = [&](bool supported, u32 width, std::once_flag& warned, const char* message) {
        if (supported) {
            c.AddExecutionMode(main, spv::ExecutionMode::SignedZeroInfNanPreserve, width);
        } else {
            WarnOnce(warned, message);
        }
    };
    add(profile.support_fp32_signed_zero_inf_nan_preserve, 32U, f32_warned,
        "Float32 signed zero/inf/nan preserve mode is not supported by the GPU");
    if (c.info.uses_fp16) {
        add(profile.support_fp16_signed_zero_inf_nan_preserve, 16U, f16_warned,
            "Float16 signed zero/inf/nan preserve mode is not supported by the GPU");
    }
    if (c.info.uses_fp64) {
        add(profile.support_fp64_signed_zero_inf_nan_preserve, 64U, f64_warned,
            "Float64 signed zero/inf/nan preserve mode is not supported by the GPU");
    }
}

void DeclareFloatMode(EmitContext& c, const Profile& profile, const RuntimeInfo& runtime_info,
                      Id main) {
    c.AddExtension("SPV_KHR_float_controls");
    DeclareRoundingMode(c, profile, runtime_info, main);
    DeclareDenormMode(c, profile, runtime_info, main);
    DeclareInfNanPreserveMode(c, profile, main);
}

} // namespace

std::vector<u32> EmitSPIRV(Profile const& profile, RuntimeInfo const& runtime_info,
                           IR::Program const& ir_program, Bindings& binding) {
    EmitContext context{profile, runtime_info, ir_program.info, binding};
    const Id main{BuildMain(context, ir_program)};
    DeclareEntryPoint(ir_program.info, context, main);
    DeclareCapabilities(ir_program.info, profile, runtime_info, context);
    DeclareFloatMode(context, profile, runtime_info, main);
    FillPhis(ir_program, context);
    SkipSlots(binding.user_data, ir_program.info.ud_mask.NumRegs());
    return context.Assemble();
}

// Instructions of the driver itself.

Id EmitPhi(EmitContext& c, IR::Inst* phi) {
    const size_t arg_count{phi->NumArgs()};
    boost::container::small_vector<Id, 32> parents;
    parents.reserve(arg_count);
    for (size_t i = 0; i < arg_count; ++i) {
        parents.push_back(phi->PhiBlock(i)->Definition<Id>());
    }
    const Id phi_type{PhiType(c, phi->Flags<IR::Type>())};
    return c.DeferredOpPhi(phi_type, std::span(parents.data(), parents.size()));
}

void EmitVoid(EmitContext&) {}

Id EmitConditionRef(EmitContext& c, const IR::Value& value) {
    const Id id{c.Def(value)};
    ASSERT_MSG(Sirit::ValidId(id), "Forward identity declaration");
    return id;
}

Id EmitGetPcLo(EmitContext& c, const IR::Value& value) {
    const Id id{c.Def(value)};
    ASSERT_MSG(Sirit::ValidId(id), "Forward identity declaration");
    return id;
}

Id EmitGetSpecConstant(EmitContext& c, u32 spec_id) {
    return c.SpecConstantU32(spec_id);
}

// Register accesses are gone after SSA construction.

#define UNREACHABLE_INSTRUCTION(name)                                                              \
    void Emit##name(EmitContext&) {                                                                \
        UNREACHABLE_MSG("Unreachable instruction");                                                \
    }

UNREACHABLE_INSTRUCTION(GetScc)
UNREACHABLE_INSTRUCTION(GetExec)
UNREACHABLE_INSTRUCTION(GetVcc)
UNREACHABLE_INSTRUCTION(GetVccLo)
UNREACHABLE_INSTRUCTION(GetVccHi)
UNREACHABLE_INSTRUCTION(GetM0)
UNREACHABLE_INSTRUCTION(SetScc)
UNREACHABLE_INSTRUCTION(SetExec)
UNREACHABLE_INSTRUCTION(SetVcc)
UNREACHABLE_INSTRUCTION(SetVccLo)
UNREACHABLE_INSTRUCTION(SetVccHi)
UNREACHABLE_INSTRUCTION(SetM0)

#undef UNREACHABLE_INSTRUCTION

} // namespace Shader::Backend::SPIRV
