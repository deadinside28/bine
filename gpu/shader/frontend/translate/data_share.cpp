// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// DS: LDS (and GDS) reads, writes, atomics, swizzles and the append/consume counters, and the
// lane reads/writes of VOP2/VOP1. Fragment shaders on GCN use LDS only as per-lane scratch
// (offsets in 256-byte lanes' slices): there it becomes scratch VGPRs.
#include "shader/frontend/translate/translate.h"
#include "shader/ir/reg.h"
#include "shader/runtime_info.h"

namespace Shader::Gcn {

void Translator::EmitDataShare(const GcnInst& lf_inst) {
    switch (lf_inst.opcode) {
    case Opcode::DS_ADD_U32:
        return DS_OP(lf_inst, AtomicOp::Add, false);
    case Opcode::DS_ADD_U64:
        return DS_OP<IR::U64>(lf_inst, AtomicOp::Add, false);
    case Opcode::DS_SUB_U32:
        return DS_OP(lf_inst, AtomicOp::Sub, false);
    case Opcode::DS_INC_U32:
        return DS_OP(lf_inst, AtomicOp::Inc, false);
    case Opcode::DS_DEC_U32:
        return DS_OP(lf_inst, AtomicOp::Dec, false);
    case Opcode::DS_MIN_I32:
        return DS_OP(lf_inst, AtomicOp::Smin, false);
    case Opcode::DS_MAX_I32:
        return DS_OP(lf_inst, AtomicOp::Smax, false);
    case Opcode::DS_MIN_U32:
        return DS_OP(lf_inst, AtomicOp::Umin, false);
    case Opcode::DS_MAX_U32:
        return DS_OP(lf_inst, AtomicOp::Umax, false);
    case Opcode::DS_AND_B32:
        return DS_OP(lf_inst, AtomicOp::And, false);
    case Opcode::DS_OR_B32:
        return DS_OP(lf_inst, AtomicOp::Or, false);
    case Opcode::DS_XOR_B32:
        return DS_OP(lf_inst, AtomicOp::Xor, false);
    case Opcode::DS_ADD_RTN_U32:
        return DS_OP(lf_inst, AtomicOp::Add, true);
    case Opcode::DS_SUB_RTN_U32:
        return DS_OP(lf_inst, AtomicOp::Sub, true);
    case Opcode::DS_MIN_RTN_U32:
        return DS_OP(lf_inst, AtomicOp::Umin, true);
    case Opcode::DS_MAX_RTN_U32:
        return DS_OP(lf_inst, AtomicOp::Umax, true);
    case Opcode::DS_AND_RTN_B32:
        return DS_OP(lf_inst, AtomicOp::And, true);
    case Opcode::DS_OR_RTN_B32:
        return DS_OP(lf_inst, AtomicOp::Or, true);
    case Opcode::DS_XOR_RTN_B32:
        return DS_OP(lf_inst, AtomicOp::Xor, true);
    case Opcode::DS_CMPST_B32:
        return DS_CMPST(32, false, lf_inst);
    case Opcode::DS_CMPST_RTN_B32:
        return DS_CMPST(32, true, lf_inst);
    case Opcode::DS_CMPST_B64:
        return DS_CMPST(64, false, lf_inst);
    case Opcode::DS_CMPST_RTN_B64:
        return DS_CMPST(64, true, lf_inst);
    case Opcode::DS_WRITE_B16:
        return DS_WRITE(16, false, false, false, lf_inst);
    case Opcode::DS_WRITE_B32:
        return DS_WRITE(32, false, false, false, lf_inst);
    case Opcode::DS_WRITE2_B32:
        return DS_WRITE(32, false, true, false, lf_inst);
    case Opcode::DS_WRITE2ST64_B32:
        return DS_WRITE(32, false, true, true, lf_inst);
    case Opcode::DS_WRITE_B64:
        return DS_WRITE(64, false, false, false, lf_inst);
    case Opcode::DS_WRITE2_B64:
        return DS_WRITE(64, false, true, false, lf_inst);
    case Opcode::DS_WRITE2ST64_B64:
        return DS_WRITE(64, false, true, true, lf_inst);
    case Opcode::DS_READ_U16:
        return DS_READ(16, false, false, false, lf_inst);
    case Opcode::DS_READ_B32:
        return DS_READ(32, false, false, false, lf_inst);
    case Opcode::DS_READ2_B32:
        return DS_READ(32, false, true, false, lf_inst);
    case Opcode::DS_READ2ST64_B32:
        return DS_READ(32, false, true, true, lf_inst);
    case Opcode::DS_READ_B64:
        return DS_READ(64, false, false, false, lf_inst);
    case Opcode::DS_READ2_B64:
        return DS_READ(64, false, true, false, lf_inst);
    case Opcode::DS_READ2ST64_B64:
        return DS_READ(64, false, true, true, lf_inst);
    case Opcode::DS_SWIZZLE_B32:
        return DS_SWIZZLE_B32(lf_inst);
    case Opcode::DS_CONSUME:
        return DS_CONSUME(lf_inst);
    case Opcode::DS_APPEND:
        return DS_APPEND(lf_inst);
    default:
        LogMissingOpcode(lf_inst);
    }
}

void Translator::V_READFIRSTLANE_B32(const GcnInst& lf_inst) {
    const IR::U32 lf_value{GetSrc(lf_inst.src[0])};
    SetDst(lf_inst.dst[0], ir.ReadFirstLane(lf_value));
}

void Translator::V_READLANE_B32(const GcnInst& lf_inst) {
    ASSERT(lf_inst.src[0].field == OperandField::VectorGPR);
    const IR::U32 lf_value{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_lane{GetSrc(lf_inst.src[1])};
    SetDst(lf_inst.dst[0], ir.ReadLane(lf_value, lf_lane));
}

void Translator::V_WRITELANE_B32(const GcnInst& lf_inst) {
    const IR::VectorReg lf_dst{lf_inst.dst[0].code};
    const IR::U32 lf_value{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_lane{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_old_value{GetSrc(lf_inst.dst[0])};
    ir.SetVectorReg(lf_dst, ir.WriteLane(lf_old_value, lf_value, lf_lane));
}

namespace {

/// The 16-bit offset of DS instructions (offset1:offset0).
u32 DsOffset(const GcnInst& lf_inst) {
    return (u32(lf_inst.control.ds.offset1) << 8u) + u32(lf_inst.control.ds.offset0);
}

/// Writes VGPR `data` (a pair for 64 bits) to LDS at `addr`.
void WriteLds(IR::IREmitter& ir, int lf_bit_size, IR::VectorReg lf_data, const IR::U32& lf_addr,
              bool lf_is_gds) {
    switch (lf_bit_size) {
    case 64:
        ir.WriteShared(
            64,
            ir.PackUint2x32(ir.CompositeConstruct(ir.GetVectorReg(lf_data), ir.GetVectorReg(lf_data + 1))),
            lf_addr, lf_is_gds);
        break;
    case 32:
        ir.WriteShared(32, ir.GetVectorReg(lf_data), lf_addr, lf_is_gds);
        break;
    case 16:
        ir.WriteShared(16, ir.UConvert(16, ir.GetVectorReg(lf_data)), lf_addr, lf_is_gds);
        break;
    }
}

/// Stores an LDS read to VGPRs from `dst` on (two for 64 bits), advancing it.
void SetLdsResult(IR::IREmitter& ir, int lf_bit_size, const IR::Value& lf_data, IR::VectorReg& lf_dst) {
    switch (lf_bit_size) {
    case 64: {
        const auto lf_halves = ir.UnpackUint2x32(IR::U64{lf_data});
        ir.SetVectorReg(lf_dst++, IR::U32{ir.CompositeExtract(lf_halves, 0)});
        ir.SetVectorReg(lf_dst++, IR::U32{ir.CompositeExtract(lf_halves, 1)});
        break;
    }
    case 32:
        ir.SetVectorReg(lf_dst++, IR::U32{lf_data});
        break;
    case 16:
        ir.SetVectorReg(lf_dst++, IR::U32{ir.UConvert(32, IR::U16{lf_data})});
        break;
    }
}

} // namespace

template <typename T>
void Translator::DS_OP(const GcnInst& lf_inst, AtomicOp lf_op, bool lf_rtn) {
    const bool lf_is_gds = lf_inst.control.ds.gds;
    const IR::U32 lf_addr{GetSrc(lf_inst.src[0])};
    const T lf_data = [&] {
        if (lf_op == AtomicOp::Inc || lf_op == AtomicOp::Dec) {
            return T{};
        }
        if constexpr (std::is_same_v<T, IR::U32>) {
            return GetSrc(lf_inst.src[1]);
        } else {
            return GetSrc64(lf_inst.src[1]);
        }
    }();
    const IR::U32 lf_address = ir.IAdd(lf_addr, ir.Imm32(DsOffset(lf_inst)));
    const T lf_original = [&] -> T {
        switch (lf_op) {
        case AtomicOp::Add:
            return ir.SharedAtomicIAdd(lf_address, lf_data, lf_is_gds);
        case AtomicOp::Sub:
            return ir.SharedAtomicISub(lf_address, lf_data, lf_is_gds);
        case AtomicOp::Umin:
        case AtomicOp::Smin:
            return ir.SharedAtomicIMin(lf_address, lf_data, lf_op == AtomicOp::Smin, lf_is_gds);
        case AtomicOp::Umax:
        case AtomicOp::Smax:
            return ir.SharedAtomicIMax(lf_address, lf_data, lf_op == AtomicOp::Smax, lf_is_gds);
        case AtomicOp::And:
            return ir.SharedAtomicAnd(lf_address, lf_data, lf_is_gds);
        case AtomicOp::Or:
            return ir.SharedAtomicOr(lf_address, lf_data, lf_is_gds);
        case AtomicOp::Xor:
            return ir.SharedAtomicXor(lf_address, lf_data, lf_is_gds);
        case AtomicOp::Inc:
            return ir.SharedAtomicInc<T>(lf_address, lf_is_gds);
        case AtomicOp::Dec:
            return ir.SharedAtomicDec<T>(lf_address, lf_is_gds);
        default:
            UNREACHABLE();
        }
    }();
    if (!lf_rtn) {
        return;
    }
    if constexpr (std::is_same_v<T, IR::U32>) {
        SetDst(lf_inst.dst[0], lf_original);
    } else {
        SetDst64(lf_inst.dst[0], lf_original);
    }
}

void Translator::DS_CMPST(int lf_bit_size, bool lf_rtn, const GcnInst& lf_inst) {
    const bool lf_is_gds = lf_inst.control.ds.gds;
    const IR::U32 lf_addr{GetSrc(lf_inst.src[0])};
    const IR::U32 lf_address = ir.IAdd(lf_addr, ir.Imm32(DsOffset(lf_inst)));
    if (lf_bit_size == 64) {
        const IR::U64 lf_cmp{GetSrc64(lf_inst.src[1])};
        const IR::U64 lf_value{GetSrc64(lf_inst.src[2])};
        const IR::U64 lf_original = ir.SharedAtomicCmpSwap(lf_address, lf_value, lf_cmp, lf_is_gds);
        if (lf_rtn) {
            SetDst64(lf_inst.dst[0], lf_original);
        }
        return;
    }
    const IR::U32 lf_cmp{GetSrc(lf_inst.src[1])};
    const IR::U32 lf_value{GetSrc(lf_inst.src[2])};
    const IR::U32 lf_original = ir.SharedAtomicCmpSwap(lf_address, lf_value, lf_cmp, lf_is_gds);
    if (lf_rtn) {
        SetDst(lf_inst.dst[0], lf_original);
    }
}

void Translator::DS_WRITE(int lf_bit_size, bool lf_is_signed, bool lf_is_pair, bool lf_stride64,
                          const GcnInst& lf_inst) {
    const bool lf_is_gds = lf_inst.control.ds.gds;
    const IR::U32 lf_addr{ir.GetVectorReg(IR::VectorReg(lf_inst.src[0].code))};
    const IR::VectorReg lf_data0{lf_inst.src[1].code};
    const IR::VectorReg lf_data1{lf_inst.src[2].code};
    const u32 lf_offset = DsOffset(lf_inst);
    if (info.hw_stage == HwStage::Fragment) {
        ASSERT_MSG(!lf_is_pair && lf_bit_size == 32 && lf_offset % 256 == 0,
                   "Unexpected shared memory offset alignment: {}", lf_offset);
        ir.SetVectorReg(GetScratchVgpr(lf_offset), ir.GetVectorReg(lf_data0));
        return;
    }
    if (!lf_is_pair) {
        const IR::U32 lf_addr0 = ir.IAdd(lf_addr, ir.Imm32(lf_offset));
        WriteLds(ir, lf_bit_size, lf_data0, lf_addr0, lf_is_gds);
        return;
    }
    // Two writes, the offsets in elements (of 64 elements with ST64).
    const u32 lf_scale = (lf_bit_size == 32 ? 4 : 8) * (lf_stride64 ? 64 : 1);
    const IR::U32 lf_addr0 = ir.IAdd(lf_addr, ir.Imm32(u32(lf_inst.control.ds.offset0 * lf_scale)));
    WriteLds(ir, lf_bit_size, lf_data0, lf_addr0, lf_is_gds);
    const IR::U32 lf_addr1 = ir.IAdd(lf_addr, ir.Imm32(u32(lf_inst.control.ds.offset1 * lf_scale)));
    WriteLds(ir, lf_bit_size, lf_data1, lf_addr1, lf_is_gds);
}

void Translator::DS_READ(int lf_bit_size, bool lf_is_signed, bool lf_is_pair, bool lf_stride64,
                         const GcnInst& lf_inst) {
    const bool lf_is_gds = lf_inst.control.ds.gds;
    const IR::U32 lf_addr{ir.GetVectorReg(IR::VectorReg(lf_inst.src[0].code))};
    IR::VectorReg lf_dst{lf_inst.dst[0].code};
    const u32 lf_offset = DsOffset(lf_inst);
    if (info.hw_stage == HwStage::Fragment) {
        ASSERT_MSG(!lf_is_pair && lf_bit_size == 32 && lf_offset % 256 == 0,
                   "Unexpected shared memory offset alignment: {}", lf_offset);
        ir.SetVectorReg(lf_dst, ir.GetVectorReg(GetScratchVgpr(lf_offset)));
        return;
    }
    if (!lf_is_pair) {
        const IR::U32 lf_addr0 = ir.IAdd(lf_addr, ir.Imm32(lf_offset));
        SetLdsResult(ir, lf_bit_size, ir.LoadShared(lf_bit_size, lf_is_signed, lf_addr0, lf_is_gds), lf_dst);
        return;
    }
    const u32 lf_scale = (lf_bit_size == 32 ? 4 : 8) * (lf_stride64 ? 64 : 1);
    const IR::U32 lf_addr0 = ir.IAdd(lf_addr, ir.Imm32(u32(lf_inst.control.ds.offset0 * lf_scale)));
    SetLdsResult(ir, lf_bit_size, ir.LoadShared(lf_bit_size, lf_is_signed, lf_addr0, lf_is_gds), lf_dst);
    const IR::U32 lf_addr1 = ir.IAdd(lf_addr, ir.Imm32(u32(lf_inst.control.ds.offset1 * lf_scale)));
    SetLdsResult(ir, lf_bit_size, ir.LoadShared(lf_bit_size, lf_is_signed, lf_addr1, lf_is_gds), lf_dst);
}

/// Quad permute mode (offset1 bit 7: four 2-bit lane selects in offset0), or bitmask mode
/// within 32 lanes (and/or/xor masks).
void Translator::DS_SWIZZLE_B32(const GcnInst& lf_inst) {
    const u8 lf_offset0 = lf_inst.control.ds.offset0;
    const u8 lf_offset1 = lf_inst.control.ds.offset1;
    const IR::U32 lf_src{GetSrc(lf_inst.src[0])};
    if (lf_offset1 & 0x80) {
        if (lf_offset0 == 0x0 || lf_offset0 == 0x55 || lf_offset0 == 0xAA || lf_offset0 == 0xFF) {
            SetDst(lf_inst.dst[0], ir.QuadBroadcast(lf_src, ir.Imm32(lf_offset0 & 3)));
            return;
        }
        const IR::U32 lf_lane_id = ir.LaneId();
        const IR::U32 lf_id_in_quad = ir.BitwiseAnd(lf_lane_id, ir.Imm32(3));
        const IR::U32 lf_base = ir.ShiftLeftLogical(lf_id_in_quad, ir.Imm32(1));
        const IR::U32 lf_select = ir.BitFieldExtract(ir.Imm32(lf_offset0), lf_base, ir.Imm32(2));
        const IR::U32 lf_quad_base = ir.BitwiseAnd(lf_lane_id, ir.Imm32(~3u));
        SetDst(lf_inst.dst[0], ir.Shuffle(lf_src, ir.BitwiseOr(lf_quad_base, lf_select)));
        return;
    }
    const u8 lf_and_mask = (lf_offset0 & 0x1f) | (~u8{0} << 5);
    const u8 lf_or_mask = (lf_offset0 >> 5) | ((lf_offset1 & 0x3) << 3);
    const u8 lf_xor_mask = lf_offset1 >> 2;
    if (lf_or_mask == 0u && lf_and_mask == 255u) {
        SetDst(lf_inst.dst[0], ir.ShuffleXor(lf_src, ir.Imm32(lf_xor_mask)));
        return;
    }
    const IR::U32 lf_lane_id = ir.LaneId();
    const IR::U32 lf_local = ir.BitwiseAnd(lf_lane_id, ir.Imm32(31u));
    const IR::U32 lf_half = ir.BitwiseAnd(lf_lane_id, ir.Imm32(~31u));
    const IR::U32 lf_index = ir.BitwiseXor(
        ir.BitwiseOr(ir.BitwiseAnd(lf_local, ir.Imm32(lf_and_mask)), ir.Imm32(lf_or_mask)),
        ir.Imm32(lf_xor_mask));
    SetDst(lf_inst.dst[0], ir.Shuffle(lf_src, ir.BitwiseOr(lf_index, lf_half)));
}

/// The counter's GDS address: M0[31:16] plus the instruction offset, in dwords.
static IR::U32 GdsCounterAddress(IR::IREmitter& ir, const GcnInst& lf_inst) {
    const IR::U32 lf_base = ir.BitFieldExtract(ir.GetM0(), ir.Imm32(16), ir.Imm32(16));
    const IR::U32 lf_gds_offset = ir.IAdd(lf_base, ir.Imm32(DsOffset(lf_inst)));
    return ir.ShiftRightLogical(lf_gds_offset, ir.Imm32(2u));
}

void Translator::DS_APPEND(const GcnInst& lf_inst) {
    SetDst(lf_inst.dst[0], ir.DataAppend(GdsCounterAddress(ir, lf_inst)));
}

void Translator::DS_CONSUME(const GcnInst& lf_inst) {
    SetDst(lf_inst.dst[0], ir.DataConsume(GdsCounterAddress(ir, lf_inst)));
}

} // namespace Shader::Gcn
