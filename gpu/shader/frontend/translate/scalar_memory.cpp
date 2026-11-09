// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// SMRD: scalar loads through a 64-bit pointer (ReadConst) or a V# (ReadConstBuffer), and the
// clock.
#include "shader/frontend/translate/translate.h"

namespace Shader::Gcn {

namespace {

/// The offset operand is a literal.
constexpr u32 SQ_SRC_LITERAL = 0xFF;

} // namespace

void Translator::EmitScalarMemory(const GcnInst& bine_inst) {
    switch (bine_inst.opcode) {
    case Opcode::S_LOAD_DWORD:
        return S_LOAD_DWORD(1, bine_inst);
    case Opcode::S_LOAD_DWORDX2:
        return S_LOAD_DWORD(2, bine_inst);
    case Opcode::S_LOAD_DWORDX4:
        return S_LOAD_DWORD(4, bine_inst);
    case Opcode::S_LOAD_DWORDX8:
        return S_LOAD_DWORD(8, bine_inst);
    case Opcode::S_LOAD_DWORDX16:
        return S_LOAD_DWORD(16, bine_inst);
    case Opcode::S_BUFFER_LOAD_DWORD:
        return S_BUFFER_LOAD_DWORD(1, bine_inst);
    case Opcode::S_BUFFER_LOAD_DWORDX2:
        return S_BUFFER_LOAD_DWORD(2, bine_inst);
    case Opcode::S_BUFFER_LOAD_DWORDX4:
        return S_BUFFER_LOAD_DWORD(4, bine_inst);
    case Opcode::S_BUFFER_LOAD_DWORDX8:
        return S_BUFFER_LOAD_DWORD(8, bine_inst);
    case Opcode::S_BUFFER_LOAD_DWORDX16:
        return S_BUFFER_LOAD_DWORD(16, bine_inst);
    case Opcode::S_MEMTIME:
        return S_MEMTIME(bine_inst);
    default:
        LogMissingOpcode(bine_inst);
    }
}

namespace {

/// The dword offset of an SMRD access: an immediate dword offset, a literal, or an SGPR in
/// bytes.
IR::U32 SmrdDwordOffset(IR::IREmitter& bine_ir, const GcnInst& bine_inst) {
    const auto& bine_smrd = bine_inst.control.smrd;
    if (bine_smrd.imm) {
        return bine_ir.Imm32(bine_smrd.offset);
    }
    if (bine_smrd.offset == SQ_SRC_LITERAL) {
        return bine_ir.Imm32(bine_inst.src[1].code);
    }
    return bine_ir.ShiftRightLogical(bine_ir.GetScalarReg(IR::ScalarReg(bine_smrd.offset)), bine_ir.Imm32(2));
}

} // namespace

void Translator::S_LOAD_DWORD(int bine_numDwords, const GcnInst& bine_inst) {
    const IR::ScalarReg bine_sbase{bine_inst.src[0].code * 2};
    const IR::U32 bine_dwordOffset = SmrdDwordOffset(ir, bine_inst);
    const IR::Value bine_base =
        ir.CompositeConstruct(ir.GetScalarReg(bine_sbase), ir.GetScalarReg(bine_sbase + 1));
    const IR::ScalarReg bine_dst{bine_inst.dst[0].code};
    for (u32 bine_i = 0; bine_i < u32(bine_numDwords); bine_i++) {
        const IR::U32 bine_index = ir.IAdd(bine_dwordOffset, ir.Imm32(bine_i));
        ir.SetScalarReg(bine_dst + bine_i, ir.ReadConst(bine_base, bine_index));
    }
}

void Translator::S_BUFFER_LOAD_DWORD(int bine_numDwords, const GcnInst& bine_inst) {
    const IR::ScalarReg bine_sbase{bine_inst.src[0].code * 2};
    const IR::U32 bine_dwordOffset = SmrdDwordOffset(ir, bine_inst);
    IR::BufferInstInfo bine_bufferInfo{};
    bine_bufferInfo.pc.Assign(pc);
    const IR::Value bine_vsharp =
        ir.CompositeConstruct(ir.GetScalarReg(bine_sbase), ir.GetScalarReg(bine_sbase + 1),
                              ir.GetScalarReg(bine_sbase + 2), ir.GetScalarReg(bine_sbase + 3));
    const IR::ScalarReg bine_dst{bine_inst.dst[0].code};
    for (u32 bine_i = 0; bine_i < u32(bine_numDwords); bine_i++) {
        const IR::U32 bine_index = ir.IAdd(bine_dwordOffset, ir.Imm32(bine_i));
        ir.SetScalarReg(bine_dst + bine_i, ir.ReadConstBuffer(bine_vsharp, bine_index, bine_bufferInfo));
    }
}

void Translator::S_MEMTIME(const GcnInst& bine_inst) {
    SetDst64(bine_inst.dst[0], ir.Memtime());
}

} // namespace Shader::Gcn
