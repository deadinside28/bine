// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Prologue and epilogue code (per-vertex attributes, workgroup index, buffer properties; the
// depth range and clip space conversions, object motion vectors, the UI edge stretch), discard,
// geometry emission, debug printf and the clock.
#include "shader/ir/debug_print.h"
#include "shader/ir/microinstruction.h"
#include "shader/backend/spirv/emit_spirv_instructions.h"
#include "shader/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {

void EmitPrologue(EmitContext& c) {
    const bool fragment = c.hw_stage == HwStage::Fragment;
    if (fragment) {
        c.DefineAmdPerVertexAttribs();
    }
    const bool wants_workgroup = c.info.loads.Get(IR::Attribute::WorkgroupIndex);
    if (wants_workgroup) {
        c.DefineWorkgroupIndex();
    }
    c.DefinePagedRecords();
    c.DefineBufferProperties();
}

namespace {

/// [-1, 1] depth (the PS4 range when set) to Vulkan's [0, 1]: z = (z + w) / 2.
void ConvertDepthMode(EmitContext& c) {
    const Id scalar{c.F32[1]};
    const Id position{c.OpLoad(c.F32[4], c.output_position)};
    const Id z{c.OpCompositeExtract(scalar, position, 2u)};
    const Id w{c.OpCompositeExtract(scalar, position, 3u)};
    const Id half{c.Constant(scalar, 0.5f)};
    const Id depth01{c.OpFMul(scalar, c.OpFAdd(scalar, z, w), half)};
    const Id moved{c.OpCompositeInsert(c.F32[4], depth01, position, 2u)};
    c.OpStore(c.output_position, moved);
}

Id LoadPushFloat(EmitContext& c, Id type, u32 index) {
    const Id pointer_type{c.TypePointer(spv::StorageClass::PushConstant, type)};
    const Id at{c.OpAccessChain(pointer_type, c.push_data_block, c.ConstU32(index))};
    return c.OpLoad(type, at);
}

/// With clipping disabled the shader outputs window coordinates: back to clip space through
/// the viewport transform in the push data (the viewport is the maximum the host allows).
void ConvertPositionToClipSpace(EmitContext& c) {
    ASSERT_MSG(!c.info.stores.GetAny(IR::Attribute::ViewportIndex),
               "Multi-viewport with shader clip space conversion not yet implemented.");
    const Id scalar{c.F32[1]};
    const Id position{c.OpLoad(c.F32[4], c.output_position)};
    const Id x{c.OpCompositeExtract(scalar, position, 0u)};
    const Id y{c.OpCompositeExtract(scalar, position, 1u)};
    const Id z{c.OpCompositeExtract(scalar, position, 2u)};
    const Id w{c.OpCompositeExtract(scalar, position, 3u)};
    const Id xoff{LoadPushFloat(c, scalar, PushData::XOffsetIndex)};
    const Id yoff{LoadPushFloat(c, scalar, PushData::YOffsetIndex)};
    const Id xscale{LoadPushFloat(c, scalar, PushData::XScaleIndex)};
    const Id yscale{LoadPushFloat(c, scalar, PushData::YScaleIndex)};
    const Id vport_h =
        c.Constant(scalar, float(std::min<u32>(c.profile.max_viewport_height / 2, 8_KB)));
    const Id wnd_y = c.OpFAdd(scalar, c.OpFMul(scalar, y, yscale), yoff);
    const Id one{c.Constant(scalar, 1.f)};
    const Id ndc_y = c.OpFSub(scalar, c.OpFDiv(scalar, wnd_y, vport_h), one);
    const Id vport_w =
        c.Constant(scalar, float(std::min<u32>(c.profile.max_viewport_width / 2, 8_KB)));
    const Id wnd_x = c.OpFAdd(scalar, c.OpFMul(scalar, x, xscale), xoff);
    const Id ndc_x = c.OpFSub(scalar, c.OpFDiv(scalar, wnd_x, vport_w), one);
    const Id vector{c.OpCompositeConstruct(c.F32[4], std::array<Id, 4>({ndc_x, ndc_y, z, w}))};
    c.OpStore(c.output_position, vector);
}

// Object motion vectors (runtime_info.h, MotionVectors). The vertex shader stores its
// clip position for this frame and loads the one of the previous frame (same draw, same
// vertex), both by buffer device address. Disabled accesses are branched around: a shared
// scratch element would race between all the inactive vertex invocations.
void EmitVertexMotion(EmitContext& c) {
    const Id u32_type = c.U32[1];
    const Id position = c.OpLoad(c.F32[4], c.output_position);
    const Id param_ptr = c.OpAccessChain(c.TypePointer(spv::StorageClass::PushConstant, u32_type),
                                         c.push_data_block, c.ConstU32(PushData::MotionParamIndex));
    const Id param_index = c.OpLoad(u32_type, param_ptr);
    const auto address = [&](u64 base, Id index, u32 stride) {
        const Id base_id = c.Constant(c.U64, base);
        const Id index64 = c.OpUConvert(c.U64, index);
        const Id offset = c.OpIMul(c.U64, index64, c.Constant(c.U64, u64(stride)));
        return c.OpIAdd(c.U64, base_id, offset);
    };
    const Id u32x4_ptr = c.TypePointer(spv::StorageClass::PhysicalStorageBuffer, c.U32[4]);
    const Id f32x4_ptr = c.TypePointer(spv::StorageClass::PhysicalStorageBuffer, c.F32[4]);
    const Id params = c.OpLoad(
        c.U32[4],
        c.OpConvertUToPtr(u32x4_ptr, address(MotionVectors::params_address, param_index, 32)),
        spv::MemoryAccessMask::Aligned, 16u);
    const Id store_base = c.OpCompositeExtract(u32_type, params, 0u);
    const Id load_base = c.OpCompositeExtract(u32_type, params, 1u);
    const Id vertices = c.OpCompositeExtract(u32_type, params, 2u);
    const Id flags = c.OpCompositeExtract(u32_type, params, 3u);
    const Id offsets = c.OpLoad(
        c.U32[4],
        c.OpConvertUToPtr(u32x4_ptr,
                          address(MotionVectors::params_address + 16, param_index, 32)),
        spv::MemoryAccessMask::Aligned, 16u);
    const Id first_vertex = c.OpCompositeExtract(u32_type, offsets, 0u);
    const Id first_instance = c.OpCompositeExtract(u32_type, offsets, 1u);
    const Id instances = c.OpCompositeExtract(u32_type, offsets, 2u);
    const Id vertex =
        c.OpISub(u32_type, c.OpLoad(u32_type, c.vertex_index), first_vertex);
    const Id instance =
        c.OpISub(u32_type, c.OpLoad(u32_type, c.instance_id), first_instance);
    const Id bool_type = c.U1[1];
    const Id in_range =
        c.OpLogicalAnd(bool_type, c.OpULessThan(bool_type, vertex, vertices),
                       c.OpULessThan(bool_type, instance, instances));
    const Id slot = c.OpIAdd(u32_type, vertex, c.OpIMul(u32_type, instance, vertices));
    const auto flag = [&](u32 bit) {
        const Id masked = c.OpBitwiseAnd(u32_type, flags, c.ConstU32(bit));
        return c.OpLogicalAnd(bool_type, in_range,
                              c.OpINotEqual(bool_type, masked, c.u32_zero_value));
    };
    const Id do_store = flag(MotionVectors::FlagStore);
    const Id do_load = flag(MotionVectors::FlagLoad);
    const Id store_label = c.OpLabel();
    const Id store_merge = c.OpLabel();
    c.OpSelectionMerge(store_merge, spv::SelectionControlMask::MaskNone);
    c.OpBranchConditional(do_store, store_label, store_merge);
    c.AddLabel(store_label);
    const Id store_address = address(MotionVectors::positions_address,
                                     c.OpIAdd(u32_type, store_base, slot), 16);
    // Indexed draws may invoke the same vertex more than once. Atomic component stores
    // avoid write/write races; all these invocations produce the same clip position.
    const Id scalar_ptr = c.TypePointer(spv::StorageClass::PhysicalStorageBuffer, u32_type);
    const Id scope = c.ConstU32(static_cast<u32>(spv::Scope::Device));
    for (u32 i = 0; i < 4; ++i) {
        const Id ptr = c.OpConvertUToPtr(
            scalar_ptr, c.OpIAdd(c.U64, store_address, c.Constant(c.U64, u64(i * 4))));
        const Id component = c.OpCompositeExtract(c.F32[1], position, i);
        c.OpAtomicExchange(u32_type, ptr, scope, c.u32_zero_value, c.OpBitcast(u32_type, component));
    }
    c.OpBranch(store_merge);
    c.AddLabel(store_merge);

    const Id load_label = c.OpLabel();
    const Id load_merge = c.OpLabel();
    c.OpSelectionMerge(load_merge, spv::SelectionControlMask::MaskNone);
    c.OpBranchConditional(do_load, load_label, load_merge);
    c.AddLabel(load_label);
    const Id load_slot = c.OpIAdd(u32_type, load_base, slot);
    const Id loaded = c.OpLoad(
        c.F32[4],
        c.OpConvertUToPtr(f32x4_ptr, address(MotionVectors::positions_address, load_slot, 16)),
        spv::MemoryAccessMask::Aligned, 16u);
    c.OpBranch(load_merge);
    c.AddLabel(load_merge);
    Id previous = c.OpPhi(c.F32[4], position, store_merge, loaded, load_label);
    const Id valid = c.OpSelect(c.F32[1], do_load, c.Constant(c.F32[1], 1.0f),
                                c.Constant(c.F32[1], 0.0f));
    previous = c.OpCompositeInsert(c.F32[4], valid, previous, 2u);
    c.OpStore(c.motion_out_cur, position);
    c.OpStore(c.motion_out_prev, previous);
}

// Screen-space motion (previous minus current, pixels) through the viewport scale; z = valid.
void EmitFragmentMotion(EmitContext& c) {
    const Id f32_type = c.F32[1];
    const Id current = c.OpLoad(c.F32[4], c.motion_in_cur);
    const Id previous = c.OpLoad(c.F32[4], c.motion_in_prev);
    const auto push = [&](u32 index) {
        const Id pointer{c.OpAccessChain(c.TypePointer(spv::StorageClass::PushConstant, f32_type),
                                         c.push_data_block, c.ConstU32(index))};
        return c.OpLoad(f32_type, pointer);
    };
    const Id xscale = push(PushData::XScaleIndex);
    const Id yscale = push(PushData::YScaleIndex);
    const auto ndc = [&](Id clip, u32 component) {
        return c.OpFDiv(f32_type, c.OpCompositeExtract(f32_type, clip, component),
                        c.OpCompositeExtract(f32_type, clip, 3u));
    };
    const Id dx =
        c.OpFMul(f32_type, c.OpFSub(f32_type, ndc(previous, 0u), ndc(current, 0u)), xscale);
    const Id dy =
        c.OpFMul(f32_type, c.OpFSub(f32_type, ndc(previous, 1u), ndc(current, 1u)), yscale);
    const Id zero = c.Constant(f32_type, 0.0f);
    const Id epsilon = c.Constant(f32_type, 1e-5f);
    const Id previous_w = c.OpCompositeExtract(f32_type, previous, 3u);
    const Id current_w = c.OpCompositeExtract(f32_type, current, 3u);
    const Id front = c.OpLogicalAnd(c.U1[1],
                                    c.OpFOrdGreaterThan(c.U1[1], previous_w, epsilon),
                                    c.OpFOrdGreaterThan(c.U1[1], current_w, epsilon));
    const Id valid = c.OpSelect(f32_type, front,
                                c.OpCompositeExtract(f32_type, previous, 2u), zero);
    // Uninstrumented draws can overwrite the final scene depth after this pixel was
    // written. Preserve depth so the compose pass can reject an occluded vector.
    const Id depth =
        c.OpCompositeExtract(f32_type, c.OpLoad(c.F32[4], c.frag_coord), 2u);
    // R32G32_UINT (8 bytes a pixel, not 16): the vector as two halves; the depth, full
    // precision, with the sign bit set where a vector was written (a cleared target has none).
    const Id vector = c.OpCompositeConstruct(c.F32[2], c.OpSelect(f32_type, front, dx, zero),
                                             c.OpSelect(f32_type, front, dy, zero));
    const Id u32_type = c.U32[1];
    const Id written = c.OpFOrdGreaterThan(c.U1[1], valid, c.Constant(f32_type, 0.99f));
    const Id depth_masked =
        c.OpBitwiseAnd(u32_type, c.OpBitcast(u32_type, depth), c.ConstU32(0x7fffffffu));
    const Id written_bits =
        c.OpSelect(u32_type, written, c.ConstU32(0x80000000u), c.ConstU32(0u));
    const Id depth_bits = c.OpBitwiseOr(u32_type, depth_masked, written_bits);
    c.OpStore(c.motion_frag_out,
              c.OpCompositeConstruct(c.U32[2], c.OpPackHalf2x16(u32_type, vector), depth_bits));
}

// The game's UI on an output of another aspect ratio (UiComposition::EdgeParam): with
// motion_param set, a vertex in a corner of the game's 16:9 screen or past it (on or beyond its
// edges in both x and y: normalized edges, 16 bits each) goes to that corner of the output, so
// that full-screen fills and backgrounds (the game draws some a little larger than its screen)
// cover the output; and (subtitles' backdrops, lower screen) a vertex on a side edge. What the
// HUD moved past one edge only stays where it is.
void EmitUiEdgeStretch(EmitContext& c) {
    const Id f32 = c.F32[1];
    const Id u32 = c.U32[1];
    const Id b1 = c.U1[1];
    const Id param = c.OpLoad(u32, c.OpAccessChain(
        c.TypePointer(spv::StorageClass::PushConstant, u32), c.push_data_block,
        c.ConstU32(PushData::MotionParamIndex)));
    const Id on = c.OpINotEqual(b1, param, c.u32_zero_value);
    const Id unit = c.Constant(f32, 1.0f / 65535.0f);
    const Id ex_shifted = c.OpShiftRightLogical(u32, param, c.ConstU32(16u));
    const Id ex = c.OpFMul(f32, c.OpConvertUToF(f32, ex_shifted), unit);
    const Id ey_low = c.OpBitwiseAnd(u32, param, c.ConstU32(65534u));
    const Id ey_shifted = c.OpShiftRightLogical(u32, ey_low, c.ConstU32(1u));
    const Id ey = c.OpFMul(f32, c.OpConvertUToF(f32, ey_shifted), c.Constant(f32, 1.0f / 32767.0f));
    const Id y_down =
        c.OpINotEqual(b1, c.OpBitwiseAnd(u32, param, c.ConstU32(1u)), c.u32_zero_value);
    const Id position = c.OpLoad(c.F32[4], c.output_position);
    const Id x = c.OpCompositeExtract(f32, position, 0u);
    const Id y = c.OpCompositeExtract(f32, position, 1u);
    const Id w = c.OpFAbs(f32, c.OpCompositeExtract(f32, position, 3u));
    // On the edge (within 0.002: a pixel of the 1080 lines, two of the 1920 columns) or past it.
    const auto out = [&](Id v, Id edge) {
        const Id distance = c.OpFSub(f32, edge, c.Constant(f32, 0.002f));
        return c.OpFOrdGreaterThanEqual(b1, c.OpFAbs(f32, v), c.OpFMul(f32, w, distance));
    };
    // On the edge only (up to two pixels past it: Scaleform's anti-aliasing fringe): a band the
    // movie draws from edge to edge of its screen (the subtitles' backdrop) has its inner vertices
    // there. What the port moved to the edges (the HUD's groups) lies further out.
    const auto at = [&](Id v, Id edge) {
        const Id distance = c.OpFAdd(f32, edge, c.Constant(f32, 0.004f));
        return c.OpLogicalAnd(b1, out(v, edge),
                              c.OpFOrdLessThanEqual(b1, c.OpFAbs(f32, v),
                                                    c.OpFMul(f32, w, distance)));
    };
    // The band's vertices on a side edge only in the lower part of the screen (y past 0.4 of
    // its half height: the subtitles), not anywhere: the HUD's groups moved toward the edges put
    // some of their vertices on the 16:9 screen's edge by chance (a glyph, a frame), which went
    // to the output's edge (white streaks across the HUD at 21:9). Top and bottom edges: corners
    // only, for the same reason (the HUD moved up and down on taller outputs).
    const Id neg_y = c.OpFNegate(f32, y);
    const Id towards_bottom = c.OpSelect(f32, y_down, y, neg_y);
    const Id lower =
        c.OpFOrdGreaterThan(b1, towards_bottom, c.OpFMul(f32, w, c.Constant(f32, 0.4f)));
    const Id corner = c.OpLogicalAnd(b1, out(x, ex), out(y, ey));
    const Id lower_side = c.OpLogicalAnd(b1, lower, at(x, ex));
    const Id snap_x = c.OpLogicalAnd(b1, on, c.OpLogicalOr(b1, corner, lower_side));
    const Id snap_y = c.OpLogicalAnd(b1, on, corner);
    // v * |w| / |v|: the output's edge on v's side.
    const auto snap = [&](Id v, Id when) {
        const Id scaled = c.OpFMul(f32, v, w);
        return c.OpSelect(f32, when, c.OpFDiv(f32, scaled, c.OpFAbs(f32, v)), v);
    };
    const Id y_snapped = snap(y, snap_y);
    const Id x_snapped = snap(x, snap_x);
    c.OpStore(c.output_position,
              c.OpCompositeInsert(c.F32[4], y_snapped,
                                  c.OpCompositeInsert(c.F32[4], x_snapped, position, 0u), 1u));
}

} // namespace

void EmitEpilogue(EmitContext& c) {
    const bool vertex = c.hw_stage == HwStage::Vertex;
    const bool has_vertex_motion = Sirit::ValidId(c.motion_out_cur);
    if (has_vertex_motion) {
        EmitVertexMotion(c);
    }
    const bool has_fragment_motion = Sirit::ValidId(c.motion_frag_out);
    if (has_fragment_motion) {
        EmitFragmentMotion(c);
    }
    if (vertex) {
        const auto& vs = c.runtime_info.hw.vs;
        if (vs.emulate_depth_negative_one_to_one) {
            ConvertDepthMode(c);
        }
        if (vs.clip_disable) {
            ConvertPositionToClipSpace(c);
        } else if (!has_vertex_motion) {
            // Any vertex shader can draw the UI (Scaleform's, the HUD's gauges and icons); outside
            // the UI motion_param is 0 and this does nothing.
            EmitUiEdgeStretch(c);
        }
    }
}

/// Discard demotes to a helper invocation (derivatives stay defined).
void EmitDiscard(EmitContext& c) {
    c.OpDemoteToHelperInvocationEXT();
}

void EmitDiscardCond(EmitContext& c, Id condition) {
    const Id dead{ c.OpLabel() };
    const Id done{ c.OpLabel() };
    c.OpSelectionMerge(done, spv::SelectionControlMask::MaskNone);
    c.OpBranchConditional(condition, dead, done);
    c.AddLabel(dead);
    c.OpDemoteToHelperInvocationEXT();
    c.OpBranch(done);
    c.AddLabel(done);
}

void EmitEmitVertex(EmitContext& c) {
    c.OpEmitVertex();
}

void EmitEmitPrimitive(EmitContext& c) {
    c.OpEndPrimitive();
}

void EmitEmitVertex(EmitContext&, const IR::Value&) {
    UNREACHABLE_MSG("Geometry streams");
}

void EmitEndPrimitive(EmitContext&, const IR::Value&) {
    UNREACHABLE_MSG("Geometry streams");
}

void EmitDebugPrint(EmitContext& c, IR::Inst* inst, Id fmt, Id arg0, Id arg1, Id arg2, Id arg3) {
    const IR::DebugPrintFlags print_flags = inst->Flags<IR::DebugPrintFlags>();
    std::array<Id, IR::DEBUGPRINT_NUM_FORMAT_ARGS> values = {arg0, arg1, arg2, arg3};
    const std::span<Id> used(values.data(), print_flags.num_args);
    c.OpDebugPrintf(fmt, used);
}

/// s_memtime: the subgroup clock where supported, otherwise a constant.
Id EmitMemtime(EmitContext& c) {
    if (!c.profile.supports_shader_subgroup_clock) {
        return c.Constant(c.U64, 1U);
    }
    return c.OpReadClockKHR(c.U64,
                            c.ConstU32(std::to_underlying(spv::Scope::Subgroup)));
}

} // namespace Shader::Backend::SPIRV
