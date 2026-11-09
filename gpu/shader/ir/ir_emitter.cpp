// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/ir/ir_emitter.h"

#include <array>

#include "shader/ir/debug_print.h"
#include "shader/ir/ir_emitter_impl.h"

namespace Shader::IR {

using Detail::ThrowInvalidType;

// The emitters are one macro call each: the declaration's parameters and the single Inst()
// call stay together, and the repetitive bodies are not repeated in the source.
#define BB_EMIT_RET0(ret, name, op_expr)                                                          \
    ret IREmitter::name() {                                                                       \
        return Inst<ret>(op_expr);                                                                \
    }
#define BB_EMIT_VOID0(name, op_expr)                                                              \
    void IREmitter::name() {                                                                      \
        Inst(op_expr);                                                                            \
    }
#define BB_EMIT_RET(ret, name, decls, op_expr, ...)                                               \
    ret IREmitter::name decls {                                                                   \
        return Inst<ret>(op_expr, __VA_ARGS__);                                                   \
    }
#define BB_EMIT_VOID(name, decls, op_expr, ...)                                                   \
    void IREmitter::name decls {                                                                  \
        Inst(op_expr, __VA_ARGS__);                                                               \
    }
#define BB_EMIT_IMM(ret, name, ptype)                                                             \
    ret IREmitter::name(ptype value) const {                                                      \
        return ret{Value{value}};                                                                 \
    }
#define BB_EMIT_IMM_CAST(ret, name, ptype, cast)                                                  \
    ret IREmitter::name(ptype value) const {                                                      \
        return ret{Value{static_cast<cast>(value)}};                                              \
    }
#define BB_EMIT_BITCAST(dst, src, op)                                                             \
    template <>                                                                                   \
    dst IREmitter::BitCast<dst, src>(const src& value) {                                          \
        return Inst<dst>(Opcode::op, value);                                                      \
    }


// Immediates.

BB_EMIT_IMM(U1, Imm1, bool)
BB_EMIT_IMM(U8, Imm8, u8)
BB_EMIT_IMM(U16, Imm16, u16)
BB_EMIT_IMM(U32, Imm32, u32)
BB_EMIT_IMM_CAST(U32, Imm32, s32, u32)
BB_EMIT_IMM(F32, Imm32, f32)
BB_EMIT_IMM(U64, Imm64, u64)
BB_EMIT_IMM_CAST(U64, Imm64, s64, u64)
BB_EMIT_IMM(F64, Imm64, f64)

// Bit casts.

template <>
U32 IREmitter::BitCast<U32, U1>(const U1& bits) {
    return U32{Select(bits, Imm32(1), Imm32(0))};
}
BB_EMIT_BITCAST(U32, F32, BitCastU32F32)
BB_EMIT_BITCAST(F32, U32, BitCastF32U32)
BB_EMIT_BITCAST(U16, F16, BitCastU16F16)
BB_EMIT_BITCAST(F16, U16, BitCastF16U16)

// Control.

BB_EMIT_RET(U1, ConditionRef, (const U1& value), Opcode::ConditionRef, value)
BB_EMIT_VOID0(Prologue, Opcode::Prologue)
BB_EMIT_VOID0(Epilogue, Opcode::Epilogue)
BB_EMIT_VOID0(Discard, Opcode::Discard)
BB_EMIT_VOID(Discard, (const U1& cond), Opcode::DiscardCond, cond)
BB_EMIT_VOID0(Barrier, Opcode::Barrier)
BB_EMIT_VOID0(WorkgroupMemoryBarrier, Opcode::WorkgroupMemoryBarrier)
BB_EMIT_VOID0(DeviceMemoryBarrier, Opcode::DeviceMemoryBarrier)
BB_EMIT_VOID0(SubgroupBarrier, Opcode::SubgroupBarrier)
BB_EMIT_VOID0(EmitVertex, Opcode::EmitVertex)
BB_EMIT_VOID0(EmitPrimitive, Opcode::EmitPrimitive)
BB_EMIT_RET0(U64, Memtime, Opcode::Memtime)

// DebugPrint: SPIR-V's NonSemantic DebugPrintf (RenderDoc and the validation layers print it).
// `format` is kept as a pointer: it must be a string literal.
void IREmitter::DebugPrint(const char* format,
                           boost::container::small_vector<Value, 5> format_args) {
    ASSERT_MSG(format_args.size() < DEBUGPRINT_NUM_FORMAT_ARGS,
               "DebugPrint takes at most {} format arguments", DEBUGPRINT_NUM_FORMAT_ARGS);
    std::array<Value, DEBUGPRINT_NUM_FORMAT_ARGS> slots;
    for (size_t i = 0; i < slots.size(); ++i) {
        slots[i] = i < format_args.size() ? format_args[i] : Inst(Opcode::Void);
    }
    DebugPrintFlags flags;
    flags.num_args.Assign(u32(format_args.size()));
    Inst(Opcode::DebugPrint, Flags{flags}, Value{format}, slots[0], slots[1], slots[2], slots[3]);
}

// Registers.

U32 IREmitter::GetUserData(IR::ScalarReg index) {
    ASSERT(u32(index) < IR::NumScalarRegs);
    return Inst<U32>(Opcode::GetUserData, index);
}

template <>
U32 IREmitter::GetScalarReg(IR::ScalarReg index) {
    ASSERT(u32(index) < IR::NumScalarRegs);
    return Inst<U32>(Opcode::GetScalarRegister, index);
}
template <>
F32 IREmitter::GetScalarReg(IR::ScalarReg index) {
    return BitCast<F32>(GetScalarReg<U32>(index));
}
template <>
U32 IREmitter::GetVectorReg(IR::VectorReg reg) {
    ASSERT(u32(reg) < IR::NumVectorRegs);
    return Inst<U32>(Opcode::GetVectorRegister, reg);
}
template <>
F32 IREmitter::GetVectorReg(IR::VectorReg index) {
    return BitCast<F32>(GetVectorReg<U32>(index));
}

void IREmitter::SetScalarReg(IR::ScalarReg index, const U32F32& input) {
    ASSERT(index < IR::ScalarReg::Max);
    const U32 bits = input.Type() == Type::F32 ? BitCast<U32>(F32{input}) : U32{input};
    Inst(Opcode::SetScalarRegister, index, bits);
}
void IREmitter::SetVectorReg(IR::VectorReg index, const U32F32& input) {
    ASSERT(index < IR::VectorReg::Max);
    const U32 bits = input.Type() == Type::F32 ? BitCast<U32>(F32{input}) : U32{input};
    Inst(Opcode::SetVectorRegister, index, bits);
}

BB_EMIT_RET(Value, GetVirtualReg, (IR::VirtualReg reg), Opcode::GetVirtualRegister, reg)
BB_EMIT_VOID(SetVirtualReg, (IR::VirtualReg reg, const Value& value),
             Opcode::SetVirtualRegister, reg, value)

BB_EMIT_RET(U1, GetGotoVariable, (u32 id), Opcode::GetGotoVariable, id)
BB_EMIT_VOID(SetGotoVariable, (u32 id, const U1& value), Opcode::SetGotoVariable, id, value)

BB_EMIT_RET0(U1, GetScc, Opcode::GetScc)
BB_EMIT_RET0(U1, GetExec, Opcode::GetExec)
BB_EMIT_RET0(U32, GetVccLo, Opcode::GetVccLo)
BB_EMIT_RET0(U32, GetVccHi, Opcode::GetVccHi)
BB_EMIT_RET0(U32, GetM0, Opcode::GetM0)
BB_EMIT_VOID(SetScc, (const U1& value), Opcode::SetScc, value)
BB_EMIT_VOID(SetExec, (const U1& value), Opcode::SetExec, value)
BB_EMIT_VOID(SetVccLo, (const U32& value), Opcode::SetVccLo, value)
BB_EMIT_VOID(SetVccHi, (const U32& value), Opcode::SetVccHi, value)
BB_EMIT_VOID(SetM0, (const U32& value), Opcode::SetM0, value)

U1 IREmitter::Condition(IR::Condition code) {
    switch (code) {
    case IR::Condition::Execnz:
        return GetExec();
    case IR::Condition::Execz:
        return LogicalNot(GetExec());
    case IR::Condition::Scc1:
        return GetScc();
    case IR::Condition::Scc0:
        return LogicalNot(GetScc());
    case IR::Condition::True:
        return Imm1(true);
    case IR::Condition::False:
        return Imm1(false);
    case IR::Condition::Vccnz:
    case IR::Condition::Vccz: {
        const U1 any = InverseBallot(PackUint2x32(CompositeConstruct(GetVccLo(), GetVccHi())));
        return code == IR::Condition::Vccz ? LogicalNot(any) : any;
    }
    }
    UNREACHABLE_MSG("condition {}", u32(code));
}

// Inputs and outputs.

BB_EMIT_RET(F32, GetAttribute, (IR::Attribute attribute, u32 comp, u32 index),
            Opcode::GetAttribute, attribute, Imm32(comp), Imm32(index))
BB_EMIT_RET(U1, GetAttributeU1, (IR::Attribute attribute, u32 comp), Opcode::GetAttributeU1,
            attribute, Imm32(comp))
BB_EMIT_RET(U32, GetAttributeU32, (IR::Attribute attribute, u32 comp), Opcode::GetAttributeU32,
            attribute, Imm32(comp))
BB_EMIT_VOID(SetAttribute, (IR::Attribute attribute, const F32& value, u32 comp),
             Opcode::SetAttribute, attribute, value, Imm32(comp))
BB_EMIT_RET(F32, GetTessGenericAttribute,
            (const U32& vertex_index, const U32& attr_index, const U32& comp_index),
            Opcode::GetTessGenericAttribute, vertex_index, attr_index, comp_index)
BB_EMIT_VOID(SetTcsGenericAttribute,
             (const F32& value, const U32& attr_index, const U32& comp_index),
             Opcode::SetTcsGenericAttribute, value, attr_index, comp_index)
BB_EMIT_RET(F32, ReadTcsGenericOuputAttribute,
            (const U32& vertex_index, const U32& attr_index, const U32& comp_index),
            Opcode::ReadTcsGenericOuputAttribute, vertex_index, attr_index, comp_index)
BB_EMIT_RET(U32, GetPcLo, (const U32& pc), Opcode::GetPcLo, pc)
BB_EMIT_RET(U32, SpecConstantU32, (u32 spec_id), Opcode::GetSpecConstant, Imm32(spec_id))
BB_EMIT_RET(F32, GetOutputAttribute, (IR::Attribute attribute, u32 comp),
            Opcode::GetOutputAttribute, attribute, Imm32(comp))
BB_EMIT_RET(F32, GetPatch, (IR::Patch patch), Opcode::GetPatch, patch)
BB_EMIT_VOID(SetPatch, (IR::Patch patch, const F32& value), Opcode::SetPatch, patch, value)

// Shared memory.

Value IREmitter::LoadShared(int bits, bool, const U32& disp, bool gds) {
    switch (bits) {
    case 16:
        return Inst<U16>(Opcode::LoadSharedU16, Flags{gds}, disp);
    case 32:
        return Inst<U32>(Opcode::LoadSharedU32, Flags{gds}, disp);
    case 64:
        return Inst<U64>(Opcode::LoadSharedU64, Flags{gds}, disp);
    default:
        UNREACHABLE_MSG("Invalid bit size {}", bits);
    }
}

void IREmitter::WriteShared(int bits, const Value& value, const U32& disp, bool gds) {
    switch (bits) {
    case 16:
        Inst(Opcode::WriteSharedU16, Flags{gds}, disp, value);
        break;
    case 32:
        Inst(Opcode::WriteSharedU32, Flags{gds}, disp, value);
        break;
    case 64:
        Inst(Opcode::WriteSharedU64, Flags{gds}, disp, value);
        break;
    default:
        UNREACHABLE_MSG("Invalid bit size {}", bits);
    }
}

namespace {
/// The 32- and 64-bit opcodes of a shared atomic.
struct AtomicOps {
    Opcode op32;
    Opcode op64;
};
} // namespace

#define BB_SHARED_ATOMIC(name, op)                                                                \
    U32U64 IREmitter::SharedAtomic##name(const U32& addr, const U32U64& packed, bool gds) {       \
        switch (packed.Type()) {                                                                  \
        case Type::U32:                                                                           \
            return Inst<U32>(Opcode::SharedAtomic##op##32, Flags{gds}, addr, packed);             \
        case Type::U64:                                                                           \
            return Inst<U64>(Opcode::SharedAtomic##op##64, Flags{gds}, addr, packed);             \
        default:                                                                                  \
            ThrowInvalidType(packed.Type());                                                      \
        }                                                                                         \
    }
BB_SHARED_ATOMIC(IAdd, IAdd)
BB_SHARED_ATOMIC(ISub, ISub)
BB_SHARED_ATOMIC(And, And)
BB_SHARED_ATOMIC(Or, Or)
BB_SHARED_ATOMIC(Xor, Xor)
#undef BB_SHARED_ATOMIC

U32U64 IREmitter::SharedAtomicIMin(const U32& addr, const U32U64& packed, bool signed_op,
                                   bool gds) {
    switch (packed.Type()) {
    case Type::U32:
        return Inst<U32>(signed_op ? Opcode::SharedAtomicSMin32 : Opcode::SharedAtomicUMin32,
                         Flags{gds}, addr, packed);
    case Type::U64:
        return Inst<U64>(signed_op ? Opcode::SharedAtomicSMin64 : Opcode::SharedAtomicUMin64,
                         Flags{gds}, addr, packed);
    default:
        ThrowInvalidType(packed.Type());
    }
}

U32U64 IREmitter::SharedAtomicIMax(const U32& addr, const U32U64& packed, bool signed_op,
                                   bool gds) {
    switch (packed.Type()) {
    case Type::U32:
        return Inst<U32>(signed_op ? Opcode::SharedAtomicSMax32 : Opcode::SharedAtomicUMax32,
                         Flags{gds}, addr, packed);
    case Type::U64:
        return Inst<U64>(signed_op ? Opcode::SharedAtomicSMax64 : Opcode::SharedAtomicUMax64,
                         Flags{gds}, addr, packed);
    default:
        ThrowInvalidType(packed.Type());
    }
}

U32U64 IREmitter::SharedAtomicCmpSwap(const U32& addr, const U32U64& val,
                                      const U32U64& compare, bool gds) {
    switch (val.Type()) {
    case Type::U32:
        return Inst<U32>(Opcode::SharedAtomicCmpSwap32, Flags{gds}, addr, val, compare);
    case Type::U64:
        return Inst<U64>(Opcode::SharedAtomicCmpSwap64, Flags{gds}, addr, val, compare);
    default:
        ThrowInvalidType(val.Type());
    }
}

template <>
U32 IREmitter::SharedAtomicInc(const U32& addr, bool gds) {
    return Inst<U32>(Opcode::SharedAtomicInc32, Flags{gds}, addr);
}
template <>
U64 IREmitter::SharedAtomicInc(const U32& addr, bool gds) {
    return Inst<U64>(Opcode::SharedAtomicInc64, Flags{gds}, addr);
}
template <>
U32 IREmitter::SharedAtomicDec(const U32& addr, bool gds) {
    return Inst<U32>(Opcode::SharedAtomicDec32, Flags{gds}, addr);
}
template <>
U64 IREmitter::SharedAtomicDec(const U32& addr, bool gds) {
    return Inst<U64>(Opcode::SharedAtomicDec64, Flags{gds}, addr);
}

// Constants and buffers.

BB_EMIT_RET(U32, ReadConst, (const Value& base, const U32& offset), Opcode::ReadConst, base,
            offset)
BB_EMIT_RET(U32, ReadConstBuffer, (const Value& handle, const U32& index, BufferInstInfo info),
            Opcode::ReadConstBuffer, Flags{info}, handle, index)

#define BB_LOAD_BUFFER(ret, name, op)                                                             \
    ret IREmitter::name(const Value& resource, const Value& addr, BufferInstInfo layout) {        \
        return Inst<ret>(Opcode::op, Flags{layout}, resource, addr);                              \
    }
BB_LOAD_BUFFER(U8, LoadBufferU8, LoadBufferU8)
BB_LOAD_BUFFER(U16, LoadBufferU16, LoadBufferU16)
BB_LOAD_BUFFER(U64, LoadBufferU64, LoadBufferU64)
BB_LOAD_BUFFER(Value, LoadBufferFormat, LoadBufferFormatF32)
#undef BB_LOAD_BUFFER

#define BB_LOAD_BUFFER_N(ret, name, op)                                                           \
    Value IREmitter::name(int dwords, const Value& resource, const Value& addr,                   \
                          BufferInstInfo layout) {                                                \
        static constexpr std::array codes{Opcode::op, Opcode::op##x2, Opcode::op##x3,             \
                                          Opcode::op##x4};                                        \
        ASSERT_MSG(dwords >= 1 && dwords <= 4, "Invalid number of dwords {}", dwords);            \
        return Inst(codes[dwords - 1], Flags{layout}, resource, addr);                            \
    }
BB_LOAD_BUFFER_N(Value, LoadBufferU32, LoadBufferU32)
BB_LOAD_BUFFER_N(Value, LoadBufferF32, LoadBufferF32)
#undef BB_LOAD_BUFFER_N

#define BB_STORE_BUFFER(ret, name, op)                                                            \
    void IREmitter::name(const Value& resource, const Value& addr, const ret& data,               \
                         BufferInstInfo layout) {                                                 \
        Inst(Opcode::op, Flags{layout}, resource, addr, data);                                    \
    }
BB_STORE_BUFFER(U8, StoreBufferU8, StoreBufferU8)
BB_STORE_BUFFER(U16, StoreBufferU16, StoreBufferU16)
BB_STORE_BUFFER(U64, StoreBufferU64, StoreBufferU64)
BB_STORE_BUFFER(Value, StoreBufferFormat, StoreBufferFormatF32)
#undef BB_STORE_BUFFER

#define BB_STORE_BUFFER_N(name, op)                                                               \
    void IREmitter::name(int dwords, const Value& resource, const Value& addr,                    \
                         const Value& data, BufferInstInfo layout) {                              \
        static constexpr std::array codes{Opcode::op, Opcode::op##x2, Opcode::op##x3,             \
                                          Opcode::op##x4};                                        \
        ASSERT_MSG(dwords >= 1 && dwords <= 4, "Invalid number of dwords {}", dwords);            \
        Inst(codes[dwords - 1], Flags{layout}, resource, addr, data);                             \
    }
BB_STORE_BUFFER_N(StoreBufferU32, StoreBufferU32)
BB_STORE_BUFFER_N(StoreBufferF32, StoreBufferF32)
#undef BB_STORE_BUFFER_N

#define BB_BUFFER_ATOMIC_RESULT(op, name)                                                         \
    Value IREmitter::name(const Value& resource, const Value& addr, const Value& val,             \
                          BufferInstInfo layout) {                                                \
        return Inst(op, Flags{layout}, resource, addr, val);                                      \
    }
BB_BUFFER_ATOMIC_RESULT(Opcode::BufferAtomicISub32, BufferAtomicISub)
BB_BUFFER_ATOMIC_RESULT(Opcode::BufferAtomicFMin32, BufferAtomicFMin)
BB_BUFFER_ATOMIC_RESULT(Opcode::BufferAtomicFMax32, BufferAtomicFMax)
BB_BUFFER_ATOMIC_RESULT(Opcode::BufferAtomicAnd32, BufferAtomicAnd)
BB_BUFFER_ATOMIC_RESULT(Opcode::BufferAtomicOr32, BufferAtomicOr)
BB_BUFFER_ATOMIC_RESULT(Opcode::BufferAtomicXor32, BufferAtomicXor)
BB_BUFFER_ATOMIC_RESULT(Opcode::BufferAtomicSwap32, BufferAtomicSwap)
#undef BB_BUFFER_ATOMIC_RESULT

Value IREmitter::BufferAtomicIAdd(const Value& resource, const Value& addr, const Value& val,
                                  BufferInstInfo layout) {
    switch (val.Type()) {
    case Type::U32:
        return Inst(Opcode::BufferAtomicIAdd32, Flags{layout}, resource, addr, val);
    case Type::U64:
        return Inst(Opcode::BufferAtomicIAdd64, Flags{layout}, resource, addr, val);
    default:
        UNREACHABLE_MSG("Unreachable type {}", val.Type());
    }
}

Value IREmitter::BufferAtomicIMin(const Value& resource, const Value& addr, const Value& val,
                                  bool signed_op, BufferInstInfo layout) {
    switch (val.Type()) {
    case Type::U32:
        return Inst(signed_op ? Opcode::BufferAtomicSMin32 : Opcode::BufferAtomicUMin32,
                    Flags{layout}, resource, addr, val);
    case Type::U64:
        return Inst(signed_op ? Opcode::BufferAtomicSMin64 : Opcode::BufferAtomicUMin64,
                    Flags{layout}, resource, addr, val);
    default:
        ThrowInvalidType(val.Type());
    }
}

Value IREmitter::BufferAtomicIMax(const Value& resource, const Value& addr, const Value& val,
                                  bool signed_op, BufferInstInfo layout) {
    switch (val.Type()) {
    case Type::U32:
        return Inst(signed_op ? Opcode::BufferAtomicSMax32 : Opcode::BufferAtomicUMax32,
                    Flags{layout}, resource, addr, val);
    case Type::U64:
        return Inst(signed_op ? Opcode::BufferAtomicSMax64 : Opcode::BufferAtomicUMax64,
                    Flags{layout}, resource, addr, val);
    default:
        ThrowInvalidType(val.Type());
    }
}

BB_EMIT_RET(Value, BufferAtomicInc, (const Value& resource, const Value& addr, BufferInstInfo layout),
            Opcode::BufferAtomicInc32, Flags{layout}, resource, addr)
BB_EMIT_RET(Value, BufferAtomicDec, (const Value& resource, const Value& addr, BufferInstInfo layout),
            Opcode::BufferAtomicDec32, Flags{layout}, resource, addr)
BB_EMIT_RET(Value, BufferAtomicCmpSwap,
            (const Value& resource, const Value& addr, const Value& data, const Value& compare,
             BufferInstInfo layout),
            Opcode::BufferAtomicCmpSwap32, Flags{layout}, resource, addr, data, compare)
BB_EMIT_RET(Value, BufferAtomicFCmpSwap,
            (const Value& resource, const Value& addr, const Value& data, const Value& compare,
             BufferInstInfo layout),
            Opcode::BufferAtomicFCmpSwap32, Flags{layout}, resource, addr, data, compare)

U32 IREmitter::DataAppend(const U32& gds_offset) {
    return Inst<U32>(Opcode::DataAppend, gds_offset, GetExec());
}
U32 IREmitter::DataConsume(const U32& gds_offset) {
    return Inst<U32>(Opcode::DataConsume, gds_offset, GetExec());
}

// Lanes and waves.

BB_EMIT_RET0(U32, LaneId, Opcode::LaneId)
BB_EMIT_RET0(U32, WarpId, Opcode::WarpId)
BB_EMIT_RET(U32, QuadBroadcast, (const U32& value, const U32& index), Opcode::QuadBroadcast,
            value, index)
BB_EMIT_RET(U32, Shuffle, (const U32& value, const U32& index), Opcode::Shuffle, value, index)
BB_EMIT_RET(U32, ShuffleXor, (const U32& value, const U32& mask), Opcode::ShuffleXor, value, mask)
BB_EMIT_RET(U32, ReadFirstLane, (const U32& value), Opcode::ReadFirstLane, value)
BB_EMIT_RET(U32, ReadLane, (const U32& value, const U32& lane), Opcode::ReadLane, value, lane)
BB_EMIT_RET(U32, WriteLane, (const U32& value, const U32& write_value, const U32& lane),
            Opcode::WriteLane, value, write_value, lane)
BB_EMIT_RET(U64, Ballot, (const U1& bit), Opcode::Ballot, bit)
BB_EMIT_RET(U32, BallotFindLsb, (const U64& mask), Opcode::BallotFindLsb, mask)
BB_EMIT_RET(U1, InverseBallot, (const U64& mask), Opcode::InverseBallot, mask)
BB_EMIT_RET(U1, GroupAny, (const U1& bit), Opcode::GroupAny, bit)

} // namespace Shader::IR
