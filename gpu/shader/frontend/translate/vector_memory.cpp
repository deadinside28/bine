// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// MUBUF/MTBUF buffer loads, stores and atomics, and MIMG image loads, stores, atomics, samples,
// gathers and queries. Resources are passed as the dwords of their sharps (found and bound by
// the resource passes); sample addresses as all the GCN address registers the modifiers may use
// (resolved once the image type is known).
#include <bit>

#include <boost/container/static_vector.hpp>

#include "shader/frontend/translate/translate.h"

namespace Shader::Gcn {

void Translator::EmitVectorMemory(const GcnInst& lf_inst) {
    switch (lf_inst.opcode) {
    // The guest invalidates the L1 before a later read sees writes made by other workgroups;
    // a device-scope memory barrier makes the host's caches coherent at that point.
    case Opcode::BUFFER_WBINVL1_SC:
    case Opcode::BUFFER_WBINVL1:
        ir.DeviceMemoryBarrier();
        return;
    // Buffer loads: dwords, format (typed by the instruction or the buffer), bytes and shorts.
    case Opcode::TBUFFER_LOAD_FORMAT_X:
        return BUFFER_LOAD(1, true, false, lf_inst);
    case Opcode::TBUFFER_LOAD_FORMAT_XY:
        return BUFFER_LOAD(2, true, false, lf_inst);
    case Opcode::TBUFFER_LOAD_FORMAT_XYZ:
        return BUFFER_LOAD(3, true, false, lf_inst);
    case Opcode::TBUFFER_LOAD_FORMAT_XYZW:
        return BUFFER_LOAD(4, true, false, lf_inst);
    case Opcode::BUFFER_LOAD_FORMAT_X:
        return BUFFER_LOAD(1, false, true, lf_inst);
    case Opcode::BUFFER_LOAD_FORMAT_XY:
        return BUFFER_LOAD(2, false, true, lf_inst);
    case Opcode::BUFFER_LOAD_FORMAT_XYZ:
        return BUFFER_LOAD(3, false, true, lf_inst);
    case Opcode::BUFFER_LOAD_FORMAT_XYZW:
        return BUFFER_LOAD(4, false, true, lf_inst);
    case Opcode::BUFFER_LOAD_UBYTE:
        return BUFFER_LOAD(1, false, false, lf_inst, 8, false);
    case Opcode::BUFFER_LOAD_SBYTE:
        return BUFFER_LOAD(1, false, false, lf_inst, 8, true);
    case Opcode::BUFFER_LOAD_USHORT:
        return BUFFER_LOAD(1, false, false, lf_inst, 16, false);
    case Opcode::BUFFER_LOAD_SSHORT:
        return BUFFER_LOAD(1, false, false, lf_inst, 16, true);
    case Opcode::BUFFER_LOAD_DWORD:
        return BUFFER_LOAD(1, false, false, lf_inst);
    case Opcode::BUFFER_LOAD_DWORDX2:
        return BUFFER_LOAD(2, false, false, lf_inst);
    case Opcode::BUFFER_LOAD_DWORDX3:
        return BUFFER_LOAD(3, false, false, lf_inst);
    case Opcode::BUFFER_LOAD_DWORDX4:
        return BUFFER_LOAD(4, false, false, lf_inst);
    // Buffer stores
    case Opcode::BUFFER_STORE_FORMAT_X:
        return BUFFER_STORE(1, false, true, lf_inst);
    case Opcode::BUFFER_STORE_FORMAT_XY:
        return BUFFER_STORE(2, false, true, lf_inst);
    case Opcode::BUFFER_STORE_FORMAT_XYZ:
        return BUFFER_STORE(3, false, true, lf_inst);
    case Opcode::BUFFER_STORE_FORMAT_XYZW:
        return BUFFER_STORE(4, false, true, lf_inst);
    case Opcode::TBUFFER_STORE_FORMAT_X:
        return BUFFER_STORE(1, true, false, lf_inst);
    case Opcode::TBUFFER_STORE_FORMAT_XY:
        return BUFFER_STORE(2, true, false, lf_inst);
    case Opcode::TBUFFER_STORE_FORMAT_XYZ:
        return BUFFER_STORE(3, true, false, lf_inst);
    case Opcode::TBUFFER_STORE_FORMAT_XYZW:
        return BUFFER_STORE(4, true, false, lf_inst);
    case Opcode::BUFFER_STORE_BYTE:
        return BUFFER_STORE(1, false, false, lf_inst, 8);
    case Opcode::BUFFER_STORE_SHORT:
        return BUFFER_STORE(1, false, false, lf_inst, 16);
    case Opcode::BUFFER_STORE_DWORD:
        return BUFFER_STORE(1, false, false, lf_inst);
    case Opcode::BUFFER_STORE_DWORDX2:
        return BUFFER_STORE(2, false, false, lf_inst);
    case Opcode::BUFFER_STORE_DWORDX3:
        return BUFFER_STORE(3, false, false, lf_inst);
    case Opcode::BUFFER_STORE_DWORDX4:
        return BUFFER_STORE(4, false, false, lf_inst);
    // Buffer atomics
    case Opcode::BUFFER_ATOMIC_ADD:
        return BUFFER_ATOMIC(AtomicOp::Add, lf_inst);
    case Opcode::BUFFER_ATOMIC_SWAP:
        return BUFFER_ATOMIC(AtomicOp::Swap, lf_inst);
    case Opcode::BUFFER_ATOMIC_CMPSWAP:
        return BUFFER_ATOMIC(AtomicOp::CmpSwap, lf_inst);
    case Opcode::BUFFER_ATOMIC_SMIN:
        return BUFFER_ATOMIC(AtomicOp::Smin, lf_inst);
    case Opcode::BUFFER_ATOMIC_SMIN_X2:
        return BUFFER_ATOMIC<IR::U64>(AtomicOp::Smin, lf_inst);
    case Opcode::BUFFER_ATOMIC_UMIN:
        return BUFFER_ATOMIC(AtomicOp::Umin, lf_inst);
    case Opcode::BUFFER_ATOMIC_UMIN_X2:
        return BUFFER_ATOMIC<IR::U64>(AtomicOp::Umin, lf_inst);
    case Opcode::BUFFER_ATOMIC_SMAX:
        return BUFFER_ATOMIC(AtomicOp::Smax, lf_inst);
    case Opcode::BUFFER_ATOMIC_SMAX_X2:
        return BUFFER_ATOMIC<IR::U64>(AtomicOp::Smax, lf_inst);
    case Opcode::BUFFER_ATOMIC_UMAX:
        return BUFFER_ATOMIC(AtomicOp::Umax, lf_inst);
    case Opcode::BUFFER_ATOMIC_UMAX_X2:
        return BUFFER_ATOMIC<IR::U64>(AtomicOp::Umax, lf_inst);
    case Opcode::BUFFER_ATOMIC_AND:
        return BUFFER_ATOMIC(AtomicOp::And, lf_inst);
    case Opcode::BUFFER_ATOMIC_OR:
        return BUFFER_ATOMIC(AtomicOp::Or, lf_inst);
    case Opcode::BUFFER_ATOMIC_XOR:
        return BUFFER_ATOMIC(AtomicOp::Xor, lf_inst);
    case Opcode::BUFFER_ATOMIC_INC:
        return BUFFER_ATOMIC(AtomicOp::Inc, lf_inst);
    case Opcode::BUFFER_ATOMIC_DEC:
        return BUFFER_ATOMIC(AtomicOp::Dec, lf_inst);
    case Opcode::BUFFER_ATOMIC_FMIN:
        return BUFFER_ATOMIC<IR::F32>(AtomicOp::Fmin, lf_inst);
    case Opcode::BUFFER_ATOMIC_FMAX:
        return BUFFER_ATOMIC<IR::F32>(AtomicOp::Fmax, lf_inst);
    case Opcode::BUFFER_ATOMIC_FCMPSWAP:
        return BUFFER_ATOMIC<IR::F32>(AtomicOp::FCmpSwap, lf_inst);
    // Images
    case Opcode::IMAGE_LOAD:
        return IMAGE_LOAD(false, lf_inst);
    case Opcode::IMAGE_LOAD_MIP:
        return IMAGE_LOAD(true, lf_inst);
    case Opcode::IMAGE_STORE:
        return IMAGE_STORE(false, lf_inst);
    case Opcode::IMAGE_STORE_MIP:
        return IMAGE_STORE(true, lf_inst);
    case Opcode::IMAGE_GET_RESINFO:
        return IMAGE_GET_RESINFO(lf_inst);
    case Opcode::IMAGE_GET_LOD:
        return IMAGE_GET_LOD(lf_inst);
    case Opcode::IMAGE_ATOMIC_SWAP:
        return IMAGE_ATOMIC(AtomicOp::Swap, lf_inst);
    case Opcode::IMAGE_ATOMIC_CMPSWAP:
        return IMAGE_ATOMIC(AtomicOp::CmpSwap, lf_inst);
    case Opcode::IMAGE_ATOMIC_ADD:
        return IMAGE_ATOMIC(AtomicOp::Add, lf_inst);
    case Opcode::IMAGE_ATOMIC_SMIN:
        return IMAGE_ATOMIC(AtomicOp::Smin, lf_inst);
    case Opcode::IMAGE_ATOMIC_UMIN:
        return IMAGE_ATOMIC(AtomicOp::Umin, lf_inst);
    case Opcode::IMAGE_ATOMIC_FMIN:
        return IMAGE_ATOMIC(AtomicOp::Fmin, lf_inst);
    case Opcode::IMAGE_ATOMIC_SMAX:
        return IMAGE_ATOMIC(AtomicOp::Smax, lf_inst);
    case Opcode::IMAGE_ATOMIC_FMAX:
        return IMAGE_ATOMIC(AtomicOp::Fmax, lf_inst);
    case Opcode::IMAGE_ATOMIC_UMAX:
        return IMAGE_ATOMIC(AtomicOp::Umax, lf_inst);
    case Opcode::IMAGE_ATOMIC_AND:
        return IMAGE_ATOMIC(AtomicOp::And, lf_inst);
    case Opcode::IMAGE_ATOMIC_OR:
        return IMAGE_ATOMIC(AtomicOp::Or, lf_inst);
    case Opcode::IMAGE_ATOMIC_XOR:
        return IMAGE_ATOMIC(AtomicOp::Xor, lf_inst);
    case Opcode::IMAGE_ATOMIC_INC:
        return IMAGE_ATOMIC(AtomicOp::Inc, lf_inst);
    case Opcode::IMAGE_ATOMIC_DEC:
        return IMAGE_ATOMIC(AtomicOp::Dec, lf_inst);
    case Opcode::IMAGE_SAMPLE_CD:
    case Opcode::IMAGE_SAMPLE_C_LZ_O:
    case Opcode::IMAGE_SAMPLE_C_O:
    case Opcode::IMAGE_SAMPLE_LZ_O:
    case Opcode::IMAGE_SAMPLE_B_O:
    case Opcode::IMAGE_SAMPLE_L_O:
    case Opcode::IMAGE_SAMPLE_D_O:
    case Opcode::IMAGE_SAMPLE_O:
    case Opcode::IMAGE_SAMPLE_C_LZ:
    case Opcode::IMAGE_SAMPLE_C:
    case Opcode::IMAGE_SAMPLE_LZ:
    case Opcode::IMAGE_SAMPLE_B:
    case Opcode::IMAGE_SAMPLE_L:
    case Opcode::IMAGE_SAMPLE_D:
    case Opcode::IMAGE_SAMPLE:
        return IMAGE_SAMPLE(lf_inst);
    case Opcode::IMAGE_GATHER4_C_LZ_O:
    case Opcode::IMAGE_GATHER4_LZ_O:
    case Opcode::IMAGE_GATHER4_C_LZ:
    case Opcode::IMAGE_GATHER4_C_O:
    case Opcode::IMAGE_GATHER4_O:
    case Opcode::IMAGE_GATHER4_C:
    case Opcode::IMAGE_GATHER4_LZ:
    case Opcode::IMAGE_GATHER4_L:
    case Opcode::IMAGE_GATHER4:
        return IMAGE_GATHER(lf_inst);
    default:
        LogMissingOpcode(lf_inst);
    }
}

namespace {

/// Four consecutive SGPRs (a V#, S# or half a T#).
IR::Value Sgpr4(IR::IREmitter& ir, IR::ScalarReg lf_reg) {
    return ir.CompositeConstruct(ir.GetScalarReg(lf_reg), ir.GetScalarReg(lf_reg + 1),
                                 ir.GetScalarReg(lf_reg + 2), ir.GetScalarReg(lf_reg + 3));
}

/// Four consecutive VGPRs (an image address).
template <typename T = IR::U32>
IR::Value Vgpr4(IR::IREmitter& ir, IR::VectorReg lf_reg) {
    return ir.CompositeConstruct(ir.GetVectorReg<T>(lf_reg), ir.GetVectorReg<T>(lf_reg + 1),
                                 ir.GetVectorReg<T>(lf_reg + 2), ir.GetVectorReg<T>(lf_reg + 3));
}

/// A T#: the low half, and the high half unless the instruction uses 128-bit sharps.
struct TSharp {
    IR::Value lf_low;
    IR::Value lf_high;
};

TSharp LoadTSharp(IR::IREmitter& ir, const GcnInst& lf_inst) {
    const IR::ScalarReg lf_reg{lf_inst.src[2].code * 4};
    const IR::Value lf_low = Sgpr4(ir, lf_reg);
    const IR::Value lf_high = lf_inst.control.mimg.r128 ? IR::Value{} : Sgpr4(ir, lf_reg + 4);
    return {lf_low, lf_high};
}

/// The addressing and coherence fields of a MUBUF instruction.
IR::BufferInstInfo MubufInfo(const GcnInst& lf_inst, u32 pc) {
    const auto& lf_mubuf = lf_inst.control.mubuf;
    IR::BufferInstInfo info{};
    info.index_enable.Assign(lf_mubuf.idxen);
    info.voffset_enable.Assign(lf_mubuf.offen);
    info.inst_offset.Assign(lf_mubuf.offset);
    info.globally_coherent.Assign(lf_mubuf.glc);
    info.system_coherent.Assign(lf_mubuf.slc);
    info.pc.Assign(pc);
    return info;
}

/// Typed accesses: the format of the instruction (MTBUF) or of the buffer.
void SetBufferFormat(IR::BufferInstInfo& info, const GcnInst& lf_inst, bool lf_is_inst_typed,
                     bool lf_is_buffer_typed) {
    info.typed.Assign(lf_is_inst_typed || lf_is_buffer_typed);
    if (lf_is_inst_typed) {
        const auto& lf_mtbuf = lf_inst.control.mtbuf;
        info.inst_data_fmt.Assign(static_cast<::Gcn::DataFormat>(lf_mtbuf.dfmt));
        info.inst_num_fmt.Assign(static_cast<::Gcn::NumberFormat>(lf_mtbuf.nfmt));
    } else {
        info.inst_data_fmt.Assign(::Gcn::DataFormat::FormatInvalid);
    }
}

} // namespace

IR::Value Translator::BufferAddress(const GcnInst& lf_inst) {
    const auto& lf_mubuf = lf_inst.control.mubuf;
    const IR::VectorReg lf_vaddr{lf_inst.src[0].code};
    const IR::U32 lf_index = lf_mubuf.idxen ? ir.GetVectorReg(lf_vaddr) : ir.Imm32(0);
    const IR::VectorReg lf_voffset_vgpr = lf_mubuf.idxen ? lf_vaddr + 1 : lf_vaddr;
    const IR::U32 lf_voffset = lf_mubuf.offen ? ir.GetVectorReg(lf_voffset_vgpr) : ir.Imm32(0);
    const IR::U32 lf_soffset{GetSrc(lf_inst.src[3])};
    return ir.CompositeConstruct(lf_index, lf_voffset, lf_soffset);
}

void Translator::BUFFER_LOAD(u32 lf_num_dwords, bool lf_is_inst_typed, bool lf_is_buffer_typed,
                             const GcnInst& lf_inst, u32 lf_scalar_width, bool lf_is_signed) {
    const IR::Value lf_address = BufferAddress(lf_inst);
    IR::BufferInstInfo lf_buffer_info = MubufInfo(lf_inst, pc);
    SetBufferFormat(lf_buffer_info, lf_inst, lf_is_inst_typed, lf_is_buffer_typed);
    const IR::Value lf_handle = Sgpr4(ir, IR::ScalarReg(lf_inst.src[2].code * 4));
    const IR::VectorReg lf_dst{lf_inst.src[1].code};
    if (lf_buffer_info.typed) {
        const IR::Value lf_value = ir.LoadBufferFormat(lf_handle, lf_address, lf_buffer_info);
        for (u32 lf_i = 0; lf_i < lf_num_dwords; lf_i++) {
            ir.SetVectorReg(lf_dst + lf_i, IR::F32{ir.CompositeExtract(lf_value, lf_i)});
        }
        return;
    }
    IR::Value lf_value;
    switch (lf_scalar_width) {
    case 8: {
        const IR::U8 lf_byte = ir.LoadBufferU8(lf_handle, lf_address, lf_buffer_info);
        lf_value = lf_is_signed ? ir.SConvert(32, lf_byte) : ir.UConvert(32, lf_byte);
        break;
    }
    case 16: {
        const IR::U16 lf_half = ir.LoadBufferU16(lf_handle, lf_address, lf_buffer_info);
        lf_value = lf_is_signed ? ir.SConvert(32, lf_half) : ir.UConvert(32, lf_half);
        break;
    }
    case 32:
        lf_value = ir.LoadBufferU32(lf_num_dwords, lf_handle, lf_address, lf_buffer_info);
        break;
    default:
        UNREACHABLE();
    }
    if (lf_num_dwords == 1) {
        ir.SetVectorReg(lf_dst, IR::U32{lf_value});
        return;
    }
    for (u32 lf_i = 0; lf_i < lf_num_dwords; lf_i++) {
        ir.SetVectorReg(lf_dst + lf_i, IR::U32{ir.CompositeExtract(lf_value, lf_i)});
    }
}

void Translator::BUFFER_STORE(u32 lf_num_dwords, bool lf_is_inst_typed, bool lf_is_buffer_typed,
                              const GcnInst& lf_inst, u32 lf_scalar_width) {
    const IR::Value lf_address = BufferAddress(lf_inst);
    IR::BufferInstInfo lf_buffer_info = MubufInfo(lf_inst, pc);
    SetBufferFormat(lf_buffer_info, lf_inst, lf_is_inst_typed, lf_is_buffer_typed);
    const IR::Value lf_handle = Sgpr4(ir, IR::ScalarReg(lf_inst.src[2].code * 4));
    const IR::VectorReg lf_src{lf_inst.src[1].code};
    const bool lf_typed = lf_buffer_info.typed;

    boost::container::static_vector<IR::Value, 4> lf_comps;
    for (u32 lf_i = 0; lf_i < lf_num_dwords; lf_i++) {
        if (lf_typed) {
            lf_comps.push_back(ir.GetVectorReg<IR::F32>(lf_src + lf_i));
        } else {
            lf_comps.push_back(ir.GetVectorReg<IR::U32>(lf_src + lf_i));
        }
    }
    if (lf_typed) {
        // Formatted stores take a vec4.
        while (lf_comps.size() < 4) {
            lf_comps.push_back(ir.Imm32(0.f));
        }
        ir.StoreBufferFormat(lf_handle, lf_address, ir.CompositeConstruct(lf_comps), lf_buffer_info);
        return;
    }
    IR::Value lf_value = lf_num_dwords == 1 ? lf_comps[0] : ir.CompositeConstruct(lf_comps);
    if (lf_scalar_width != 32) {
        lf_value = ir.UConvert(lf_scalar_width, IR::U32{lf_value});
    }
    switch (lf_scalar_width) {
    case 8:
        ir.StoreBufferU8(lf_handle, lf_address, IR::U8{lf_value}, lf_buffer_info);
        break;
    case 16:
        ir.StoreBufferU16(lf_handle, lf_address, IR::U16{lf_value}, lf_buffer_info);
        break;
    case 32:
        ir.StoreBufferU32(lf_num_dwords, lf_handle, lf_address, lf_value, lf_buffer_info);
        break;
    default:
        UNREACHABLE();
    }
}

/// With GLC the previous value is returned to VDATA.
template <typename T>
void Translator::BUFFER_ATOMIC(AtomicOp lf_op, const GcnInst& lf_inst) {
    const IR::VectorReg lf_vdata{lf_inst.src[1].code};
    const IR::Value lf_address = BufferAddress(lf_inst);
    const IR::BufferInstInfo lf_buffer_info = MubufInfo(lf_inst, pc);
    const IR::Value lf_data = [&] -> IR::Value {
        if constexpr (std::is_same_v<T, IR::U64>) {
            return ir.PackUint2x32(ir.CompositeConstruct(ir.GetVectorReg<IR::U32>(lf_vdata),
                                                         ir.GetVectorReg<IR::U32>(lf_vdata + 1)));
        } else {
            return ir.GetVectorReg<T>(lf_vdata);
        }
    }();
    const IR::Value lf_handle = Sgpr4(ir, IR::ScalarReg(lf_inst.src[2].code * 4));
    const IR::Value lf_original = [&] {
        switch (lf_op) {
        case AtomicOp::Swap:
            return ir.BufferAtomicSwap(lf_handle, lf_address, lf_data, lf_buffer_info);
        case AtomicOp::CmpSwap: {
            const IR::Value lf_cmp = ir.GetVectorReg(lf_vdata + 1);
            return ir.BufferAtomicCmpSwap(lf_handle, lf_address, lf_data, lf_cmp, lf_buffer_info);
        }
        case AtomicOp::FCmpSwap: {
            const IR::Value lf_cmp = ir.GetVectorReg(lf_vdata + 1);
            return ir.BufferAtomicFCmpSwap(lf_handle, lf_address, lf_data, lf_cmp, lf_buffer_info);
        }
        case AtomicOp::Add:
            return ir.BufferAtomicIAdd(lf_handle, lf_address, lf_data, lf_buffer_info);
        case AtomicOp::Smin:
        case AtomicOp::Umin:
            return ir.BufferAtomicIMin(lf_handle, lf_address, lf_data, lf_op == AtomicOp::Smin, lf_buffer_info);
        case AtomicOp::Smax:
        case AtomicOp::Umax:
            return ir.BufferAtomicIMax(lf_handle, lf_address, lf_data, lf_op == AtomicOp::Smax, lf_buffer_info);
        case AtomicOp::And:
            return ir.BufferAtomicAnd(lf_handle, lf_address, lf_data, lf_buffer_info);
        case AtomicOp::Or:
            return ir.BufferAtomicOr(lf_handle, lf_address, lf_data, lf_buffer_info);
        case AtomicOp::Xor:
            return ir.BufferAtomicXor(lf_handle, lf_address, lf_data, lf_buffer_info);
        case AtomicOp::Inc:
            return ir.BufferAtomicInc(lf_handle, lf_address, lf_buffer_info);
        case AtomicOp::Dec:
            return ir.BufferAtomicDec(lf_handle, lf_address, lf_buffer_info);
        case AtomicOp::Fmin:
            return ir.BufferAtomicFMin(lf_handle, lf_address, lf_data, lf_buffer_info);
        case AtomicOp::Fmax:
            return ir.BufferAtomicFMax(lf_handle, lf_address, lf_data, lf_buffer_info);
        default:
            UNREACHABLE();
        }
    }();
    if (lf_inst.control.mubuf.glc) {
        if constexpr (std::is_same_v<T, IR::U64>) {
            UNREACHABLE();
        } else {
            ir.SetVectorReg(lf_vdata, T{lf_original});
        }
    }
}

// MIMG

void Translator::IMAGE_LOAD(bool lf_has_mip, const GcnInst& lf_inst) {
    const auto& lf_mimg = lf_inst.control.mimg;
    IR::VectorReg lf_dst{lf_inst.dst[0].code};
    const TSharp lf_tsharp = LoadTSharp(ir, lf_inst);
    const IR::Value body = Vgpr4(ir, IR::VectorReg(lf_inst.src[0].code));
    IR::TextureInstInfo info{};
    info.has_lod.Assign(lf_has_mip);
    info.is_array.Assign(lf_mimg.da);
    info.is_r128.Assign(lf_mimg.r128);
    const IR::Value lf_texel =
        ir.ImageRead(ir.ImageHandle(lf_tsharp.lf_low, lf_tsharp.lf_high), body, {}, {}, info);
    for (u32 lf_i = 0; lf_i < 4; lf_i++) {
        if ((lf_mimg.dmask >> lf_i) & 1) {
            ir.SetVectorReg(lf_dst++, IR::F32{ir.CompositeExtract(lf_texel, lf_i)});
        }
    }
}

void Translator::IMAGE_STORE(bool lf_has_mip, const GcnInst& lf_inst) {
    const auto& lf_mimg = lf_inst.control.mimg;
    IR::VectorReg lf_data{lf_inst.dst[0].code};
    const TSharp lf_tsharp = LoadTSharp(ir, lf_inst);
    const IR::Value body = Vgpr4(ir, IR::VectorReg(lf_inst.src[0].code));
    IR::TextureInstInfo info{};
    info.has_lod.Assign(lf_has_mip);
    info.is_array.Assign(lf_mimg.da);
    info.is_r128.Assign(lf_mimg.r128);
    // The DMASK components come from consecutive VGPRs; the others are 0.
    boost::container::static_vector<IR::F32, 4> lf_comps;
    for (u32 lf_i = 0; lf_i < 4; lf_i++) {
        if ((lf_mimg.dmask >> lf_i) & 1) {
            lf_comps.push_back(ir.GetVectorReg<IR::F32>(lf_data++));
        } else {
            lf_comps.push_back(ir.Imm32(0.f));
        }
    }
    const IR::Value lf_value = ir.CompositeConstruct(lf_comps[0], lf_comps[1], lf_comps[2], lf_comps[3]);
    ir.ImageWrite(ir.ImageHandle(lf_tsharp.lf_low, lf_tsharp.lf_high), body, {}, {}, lf_value, info);
}

void Translator::IMAGE_GET_RESINFO(const GcnInst& lf_inst) {
    const auto& lf_mimg = lf_inst.control.mimg;
    IR::VectorReg lf_dst{lf_inst.dst[0].code};
    const auto lf_flags = ImageResFlags(lf_mimg.dmask);
    const bool lf_has_mips = lf_flags.test(ImageResComponent::MipCount);
    const IR::U32 lf_lod = ir.GetVectorReg(IR::VectorReg(lf_inst.src[0].code));
    const TSharp lf_tsharp = LoadTSharp(ir, lf_inst);
    IR::TextureInstInfo info{};
    info.is_array.Assign(lf_mimg.da);
    info.is_r128.Assign(lf_mimg.r128);
    const IR::Value lf_size = ir.ImageQueryDimension(ir.ImageHandle(lf_tsharp.lf_low, lf_tsharp.lf_high), lf_lod,
                                                  ir.Imm1(lf_has_mips), info);
    const std::array lf_components{lf_flags.test(ImageResComponent::Width),
                                lf_flags.test(ImageResComponent::Height),
                                lf_flags.test(ImageResComponent::Depth), lf_has_mips};
    for (u32 lf_i = 0; lf_i < 4; lf_i++) {
        if (lf_components[lf_i]) {
            ir.SetVectorReg(lf_dst++, IR::U32{ir.CompositeExtract(lf_size, lf_i)});
        }
    }
}

void Translator::IMAGE_ATOMIC(AtomicOp lf_op, const GcnInst& lf_inst) {
    const auto& lf_mimg = lf_inst.control.mimg;
    const IR::VectorReg lf_data{lf_inst.dst[0].code};
    IR::TextureInstInfo info{};
    info.is_array.Assign(lf_mimg.da);
    info.is_r128.Assign(lf_mimg.r128);
    const IR::Value lf_value = ir.GetVectorReg(lf_data);
    const TSharp lf_tsharp = LoadTSharp(ir, lf_inst);
    const IR::Value lf_handle = ir.ImageHandle(lf_tsharp.lf_low, lf_tsharp.lf_high);
    const IR::Value body = Vgpr4(ir, IR::VectorReg(lf_inst.src[0].code));
    const IR::Value lf_previous = [&] {
        switch (lf_op) {
        case AtomicOp::Swap:
            return ir.ImageAtomicExchange(lf_handle, body, lf_value, {});
        case AtomicOp::CmpSwap: {
            const IR::Value lf_cmp = ir.GetVectorReg(lf_data + 1);
            return ir.ImageAtomicCmpSwap(lf_handle, body, lf_value, lf_cmp, info);
        }
        case AtomicOp::Add:
            return ir.ImageAtomicIAdd(lf_handle, body, lf_value, info);
        case AtomicOp::Smin:
            return ir.ImageAtomicIMin(lf_handle, body, lf_value, true, info);
        case AtomicOp::Umin:
            return ir.ImageAtomicUMin(lf_handle, body, lf_value, info);
        case AtomicOp::Smax:
            return ir.ImageAtomicIMax(lf_handle, body, lf_value, true, info);
        case AtomicOp::Umax:
            return ir.ImageAtomicUMax(lf_handle, body, lf_value, info);
        case AtomicOp::Fmax:
            return ir.ImageAtomicFMax(lf_handle, body, lf_value, info);
        case AtomicOp::Fmin:
            return ir.ImageAtomicFMin(lf_handle, body, lf_value, info);
        case AtomicOp::And:
            return ir.ImageAtomicAnd(lf_handle, body, lf_value, info);
        case AtomicOp::Or:
            return ir.ImageAtomicOr(lf_handle, body, lf_value, info);
        case AtomicOp::Xor:
            return ir.ImageAtomicXor(lf_handle, body, lf_value, info);
        case AtomicOp::Inc:
            return ir.ImageAtomicInc(lf_handle, body, lf_value, info);
        case AtomicOp::Dec:
            return ir.ImageAtomicDec(lf_handle, body, lf_value, info);
        default:
            UNREACHABLE();
        }
    }();
    if (lf_mimg.glc) {
        ir.SetVectorReg(lf_data, IR::U32{lf_previous});
    }
}

namespace {

/// ImageSampleRaw with the T#, S# and up to 13 address registers: the four base ones plus one
/// each for offset, bias and compare value, plus six for derivatives (all that the image type
/// could use; missing ones 0).
IR::Value EmitImageSample(IR::IREmitter& ir, const GcnInst& lf_inst, bool lf_gather, u32 pc) {
    const auto& lf_mimg = lf_inst.control.mimg;
    const auto lf_flags = MimgModifierFlags(lf_mimg.mod);
    const IR::VectorReg lf_addr_reg{lf_inst.src[0].code};
    const IR::ScalarReg lf_sampler_reg{lf_inst.src[3].code * 4};

    IR::TextureInstInfo info{};
    info.is_depth.Assign(lf_flags.test(MimgModifier::Pcf));
    info.has_bias.Assign(lf_flags.test(MimgModifier::LodBias));
    info.has_lod_clamp.Assign(lf_flags.test(MimgModifier::LodClamp));
    info.force_level0.Assign(lf_flags.test(MimgModifier::Level0));
    info.has_offset.Assign(lf_flags.test(MimgModifier::Offset));
    info.has_lod.Assign(lf_flags.any(MimgModifier::Lod));
    info.is_array.Assign(lf_mimg.da);
    info.is_unnormalized.Assign(lf_mimg.unrm);
    info.is_r128.Assign(lf_mimg.r128);
    info.pc.Assign(pc);
    if (lf_gather) {
        info.gather_comp.Assign(std::bit_width(lf_mimg.dmask) - 1);
        info.is_gather.Assign(true);
    } else {
        info.has_derivatives.Assign(lf_flags.test(MimgModifier::Derivative));
    }

    const TSharp lf_tsharp = LoadTSharp(ir, lf_inst);
    const IR::Value lf_image_handle = ir.ImageHandle(lf_tsharp.lf_low, lf_tsharp.lf_high);
    const IR::Value lf_sampler_handle = Sgpr4(ir, lf_sampler_reg);

    const int lf_num_addr_regs = 4 + int(info.has_offset) + int(info.has_bias) +
                              int(info.is_depth) + (info.has_derivatives ? 6 : 0);
    const auto lf_addr = [&](int lf_index) -> IR::F32 {
        if (lf_index >= lf_num_addr_regs) {
            return ir.Imm32(0.f);
        }
        return ir.GetVectorReg<IR::F32>(lf_addr_reg + lf_index);
    };
    const IR::Value lf_address1 = ir.CompositeConstruct(lf_addr(0), lf_addr(1), lf_addr(2), lf_addr(3));
    const IR::Value lf_address2 = ir.CompositeConstruct(lf_addr(4), lf_addr(5), lf_addr(6), lf_addr(7));
    const IR::Value lf_address3 = ir.CompositeConstruct(lf_addr(8), lf_addr(9), lf_addr(10), lf_addr(11));
    const IR::Value lf_address4 = lf_addr(12);
    IR::Value lf_texel = ir.ImageSampleRaw(lf_image_handle, lf_sampler_handle, lf_address1, lf_address2,
                                        lf_address3, lf_address4, info);
    if (info.is_depth && !lf_gather) {
        // Depth compares return one value.
        lf_texel = ir.CompositeExtract(lf_texel, 0);
    }
    return lf_texel;
}

} // namespace

void Translator::IMAGE_SAMPLE(const GcnInst& lf_inst) {
    const auto& lf_mimg = lf_inst.control.mimg;
    IR::VectorReg lf_dst{lf_inst.dst[0].code};
    const bool lf_is_depth = MimgModifierFlags(lf_mimg.mod).test(MimgModifier::Pcf);
    const IR::Value lf_texel = EmitImageSample(ir, lf_inst, false, pc);
    for (u32 lf_i = 0; lf_i < 4; lf_i++) {
        if (((lf_mimg.dmask >> lf_i) & 1) == 0) {
            continue;
        }
        IR::F32 lf_value;
        if (lf_is_depth) {
            // The compare result in RGB, 1 in A.
            lf_value = lf_i < 3 ? IR::F32{lf_texel} : ir.Imm32(1.0f);
        } else {
            lf_value = IR::F32{ir.CompositeExtract(lf_texel, lf_i)};
        }
        ir.SetVectorReg(lf_dst++, lf_value);
    }
}

void Translator::IMAGE_GATHER(const GcnInst& lf_inst) {
    const auto& lf_mimg = lf_inst.control.mimg;
    IR::VectorReg lf_dst{lf_inst.dst[0].code};
    // DMASK selects the one component gathered (R for depth).
    ASSERT_MSG(std::popcount(lf_mimg.dmask) == 1, "Unexpected bits in gather dmask");
    ASSERT(!MimgModifierFlags(lf_mimg.mod).test(MimgModifier::Pcf) || lf_mimg.dmask & 1);
    const IR::Value lf_texel = EmitImageSample(ir, lf_inst, true, pc);
    for (u32 lf_i = 0; lf_i < 4; lf_i++) {
        ir.SetVectorReg(lf_dst++, IR::F32{ir.CompositeExtract(lf_texel, lf_i)});
    }
}

void Translator::IMAGE_GET_LOD(const GcnInst& lf_inst) {
    const auto& lf_mimg = lf_inst.control.mimg;
    IR::VectorReg lf_dst{lf_inst.dst[0].code};
    IR::TextureInstInfo info{};
    info.is_array.Assign(lf_mimg.da);
    info.is_r128.Assign(lf_mimg.r128);
    const TSharp lf_tsharp = LoadTSharp(ir, lf_inst);
    const IR::Value body = Vgpr4<IR::F32>(ir, IR::VectorReg(lf_inst.src[0].code));
    const IR::Value lf_lod = ir.ImageQueryLod(ir.ImageHandle(lf_tsharp.lf_low, lf_tsharp.lf_high), body, info);
    if (lf_mimg.dmask & 1) {
        ir.SetVectorReg(lf_dst++, IR::F32{ir.CompositeExtract(lf_lod, 0)});
    }
    if (lf_mimg.dmask & 2) {
        ir.SetVectorReg(lf_dst++, IR::F32{ir.CompositeExtract(lf_lod, 1)});
    }
}

} // namespace Shader::Gcn
