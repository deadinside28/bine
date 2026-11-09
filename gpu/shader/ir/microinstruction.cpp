// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/ir/microinstruction.h"

#include <algorithm>
#include <memory>

#include "shader/ir/basic_block.h"

namespace Shader::IR {

namespace {

/// The operations that write memory, outputs or control state.
constexpr Opcode kSideEffectOps[] = {
    // Image stores and atomics.
    Opcode::ImageAtomicCmpSwap32,
    Opcode::ImageAtomicExchange32,
    Opcode::ImageAtomicXor32,
    Opcode::ImageAtomicOr32,
    Opcode::ImageAtomicAnd32,
    Opcode::ImageAtomicDec32,
    Opcode::ImageAtomicInc32,
    Opcode::ImageAtomicFMin32,
    Opcode::ImageAtomicFMax32,
    Opcode::ImageAtomicUMax32,
    Opcode::ImageAtomicSMax32,
    Opcode::ImageAtomicUMin32,
    Opcode::ImageAtomicSMin32,
    Opcode::ImageAtomicIAdd32,
    Opcode::ImageWrite,
    // Shared memory stores and atomics.
    Opcode::SharedAtomicCmpSwap64,
    Opcode::SharedAtomicCmpSwap32,
    Opcode::SharedAtomicXor64,
    Opcode::SharedAtomicOr64,
    Opcode::SharedAtomicAnd64,
    Opcode::SharedAtomicDec64,
    Opcode::SharedAtomicInc64,
    Opcode::SharedAtomicUMax64,
    Opcode::SharedAtomicSMax64,
    Opcode::SharedAtomicUMin64,
    Opcode::SharedAtomicSMin64,
    Opcode::SharedAtomicISub64,
    Opcode::SharedAtomicIAdd64,
    Opcode::SharedAtomicXor32,
    Opcode::SharedAtomicOr32,
    Opcode::SharedAtomicAnd32,
    Opcode::SharedAtomicDec32,
    Opcode::SharedAtomicInc32,
    Opcode::SharedAtomicUMax32,
    Opcode::SharedAtomicSMax32,
    Opcode::SharedAtomicUMin32,
    Opcode::SharedAtomicSMin32,
    Opcode::SharedAtomicISub32,
    Opcode::SharedAtomicIAdd32,
    Opcode::WriteSharedU64,
    Opcode::WriteSharedU32,
    Opcode::WriteSharedU16,
    // Buffer stores and atomics.
    Opcode::BufferAtomicFCmpSwap32,
    Opcode::BufferAtomicCmpSwap32,
    Opcode::BufferAtomicSwap32,
    Opcode::BufferAtomicXor32,
    Opcode::BufferAtomicOr32,
    Opcode::BufferAtomicAnd32,
    Opcode::BufferAtomicDec32,
    Opcode::BufferAtomicInc32,
    Opcode::BufferAtomicFMax32,
    Opcode::BufferAtomicUMax64,
    Opcode::BufferAtomicUMax32,
    Opcode::BufferAtomicSMax64,
    Opcode::BufferAtomicSMax32,
    Opcode::BufferAtomicFMin32,
    Opcode::BufferAtomicUMin64,
    Opcode::BufferAtomicUMin32,
    Opcode::BufferAtomicSMin64,
    Opcode::BufferAtomicSMin32,
    Opcode::BufferAtomicISub32,
    Opcode::BufferAtomicIAdd64,
    Opcode::BufferAtomicIAdd32,
    Opcode::StoreBufferFormatF32,
    Opcode::StoreBufferF32x4,
    Opcode::StoreBufferF32x3,
    Opcode::StoreBufferF32x2,
    Opcode::StoreBufferF32,
    Opcode::StoreBufferU64,
    Opcode::StoreBufferU32x4,
    Opcode::StoreBufferU32x3,
    Opcode::StoreBufferU32x2,
    Opcode::StoreBufferU32,
    Opcode::StoreBufferU16,
    Opcode::StoreBufferU8,
    // Outputs.
    Opcode::SetPatch,
    Opcode::SetTcsGenericAttribute,
    Opcode::SetAttribute,
    // Control and synchronization.
    Opcode::EmitPrimitive,
    Opcode::EmitVertex,
    Opcode::DebugPrint,
    Opcode::DiscardCond,
    Opcode::Discard,
    Opcode::Epilogue,
    Opcode::Prologue,
    Opcode::ConditionRef,
    Opcode::SubgroupBarrier,
    Opcode::DeviceMemoryBarrier,
    Opcode::WorkgroupMemoryBarrier,
    Opcode::Barrier,
};

} // namespace

Inst::Inst(IR::Opcode op_, u32 flags_) noexcept : op{op_}, flags{flags_} {
    const bool is_phi = op == Opcode::Phi;
    if (!is_phi) {
        std::construct_at(&args);
        return;
    }
    std::construct_at(&phi_args);
}

Inst::Inst(const Inst& source) : op{source.op}, flags{source.flags} {
    ASSERT_MSG(source.op != Opcode::Phi, "copying a phi");
    std::construct_at(&args);
    const size_t count = source.NumArgs();
    for (size_t index = 0; index < count; index++) {
        SetArg(index, source.Arg(index));
    }
}

Inst::~Inst() {
    const bool is_phi = op == Opcode::Phi;
    if (!is_phi) {
        std::destroy_at(&args);
        return;
    }
    std::destroy_at(&phi_args);
}

bool Inst::MayHaveSideEffects() const noexcept {
    const Opcode* last = std::end(kSideEffectOps);
    return std::find(std::begin(kSideEffectOps), last, op) != last;
}

bool Inst::AreAllArgsImmediates() const {
    ASSERT_MSG(op != Opcode::Phi, "immediate test of a phi's arguments");
    const size_t count = NumArgs();
    for (size_t i = 0; i < count; i++) {
        if (!args[i].IsImmediate()) {
            return false;
        }
    }
    return true;
}

IR::Type Inst::Type() const {
    switch (op) {
    default:
        break;
    case Opcode::Phi:
        return Flags<IR::Type>(); // a phi's type is in its flags
    case Opcode::GetVirtualRegister:
        return Arg(0).VirtualReg().type;
    }
    return TypeOf(op);
}

void Inst::SetArg(size_t index, Value value) {
    ASSERT_MSG(index < NumArgs(), "argument {} of {}", index, op);
    Inst* const previous = Arg(index).TryInst();
    if (previous != nullptr) {
        RemoveUse(previous, u32(index));
    }
    Inst* const next = value.TryInst();
    if (next != nullptr) {
        AddUse(next, u32(index));
    }
    if (op != Opcode::Phi) {
        args[index] = value;
        return;
    }
    phi_args[index].second = value;
}

Block* Inst::PhiBlock(size_t index) const {
    ASSERT_MSG(op == Opcode::Phi, "{} is not a phi", op);
    const size_t count = phi_args.size();
    ASSERT_MSG(index < count, "phi argument {} of {}", index, count);
    return phi_args[index].first;
}

void Inst::AddPhiOperand(Block* predecessor, const Value& value) {
    Inst* const used = value.TryInst();
    if (used != nullptr) {
        AddUse(used, u32(phi_args.size()));
    }
    phi_args.emplace_back(predecessor, value);
}

void Inst::Invalidate() {
    const Opcode void_op = Opcode::Void;
    ClearArgs();
    ReplaceOpcode(void_op);
}

void Inst::ClearArgs() {
    if (op != Opcode::Phi) {
        for (u32 i = 0; i < args.size(); ++i) {
            Inst* const used = args[i].TryInst();
            if (used != nullptr) {
                RemoveUse(used, i);
            }
        }
        args.fill(Value{});
        return;
    }
    for (u32 i = 0; i < phi_args.size(); ++i) {
        Inst* const used = phi_args[i].second.TryInst();
        if (used != nullptr) {
            RemoveUse(used, i);
        }
    }
    phi_args.clear();
}

void Inst::ReplaceUses(Value replacement) {
    // SetArg removes the use being walked: take the next one off before it.
    while (!uses.empty()) {
        const IR::Use use = uses.front();
        uses.pop_front();
        DEBUG_ASSERT(use.user->Arg(use.operand).Inst() == this);
        use.user->SetArg(use.operand, replacement);
    }
    Invalidate();
}

void Inst::ReplaceOpcode(IR::Opcode opcode) {
    ASSERT_MSG(opcode != Opcode::Phi, "an instruction cannot become a phi");
    if (op != Opcode::Phi) {
        op = opcode;
        return;
    }
    std::destroy_at(&phi_args);
    std::construct_at(&args);
    op = opcode;
}

void Inst::AddUse(Inst* used, u32 operand) {
    const IR::Use use{this, operand};
    used->uses.push_front(use);
}

void Inst::RemoveUse(Inst* used, u32 operand) {
    const IR::Use use{this, operand};
    used->uses.remove(use);
}

} // namespace Shader::IR
