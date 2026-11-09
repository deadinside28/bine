// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// SOPP program flow: branches and waits are the CFG's (nothing to emit here); barriers, the PC
// read, and geometry shader messages.
#include "common/logging/log.h"
#include "shader/frontend/translate/translate.h"

namespace Shader::Gcn {

void Translator::EmitFlowControl(const GcnInst& bine_inst) {
    switch (bine_inst.opcode) {
    case Opcode::S_GETPC_B64:
        return S_GETPC_B64(bine_inst);
    case Opcode::S_SENDMSG:
        return S_SENDMSG(bine_inst);
    case Opcode::S_BARRIER:
        return S_BARRIER();
    case Opcode::S_TRAP:
    case Opcode::S_SETPRIO:
    [[fallthrough]];
    case Opcode::S_TTRACEDATA:
        LOG_WARNING(Render_Vulkan, "{} instruction!", bine_inst.opcode);
        return;
    case Opcode::S_NOP:
    case Opcode::S_WAITCNT:
    [[fallthrough]];
    case Opcode::S_SETPC_B64:
    case Opcode::S_ENDPGM:
    [[fallthrough]];
    case Opcode::S_CBRANCH_SCC1:
    case Opcode::S_CBRANCH_SCC0:
    [[fallthrough]];
    case Opcode::S_CBRANCH_EXECZ:
    case Opcode::S_CBRANCH_VCCZ:
    [[fallthrough]];
    case Opcode::S_CBRANCH_VCCNZ:
    case Opcode::S_CBRANCH_EXECNZ:
    [[fallthrough]];
    case Opcode::S_BRANCH:
        return;
    default:
        UNREACHABLE();
    }
}

void Translator::S_BARRIER() {
    ir.Barrier();
    return;
}

/// The PC as the program-relative address of the next instruction (GetPcLo; high half 0).
void Translator::S_GETPC_B64(const GcnInst& bine_inst) {
    IR::ScalarReg bine_dst{bine_inst.dst[0].code};
    ir.SetScalarReg(bine_dst + 1U, ir.Imm32(0U));
    ir.SetScalarReg(bine_dst, ir.GetPcLo(ir.Imm32(pc)));
}

void Translator::S_SENDMSG(const GcnInst& bine_inst) {
    const auto& bine_simm = reinterpret_cast<const SendMsgSimm&>(bine_inst.control.sopp.simm);
    switch (bine_simm.msg) {
    case SendMsgSimm::Message::Gs:
        switch (bine_simm.op) {
        case SendMsgSimm::GsOp::Emit:
            ir.EmitVertex();
            break;
        case SendMsgSimm::GsOp::Cut:
            ir.EmitPrimitive();
            break;
        case SendMsgSimm::GsOp::Nop:
            break;
        default:
            UNREACHABLE();
        }
        break;
    case SendMsgSimm::Message::GsDone:
        break;
    default:
        UNREACHABLE();
    }
}

} // namespace Shader::Gcn
