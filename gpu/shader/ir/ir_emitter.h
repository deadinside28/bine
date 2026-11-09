// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator IR: building instructions. An emitter appends to a block (or inserts
// before a point in it); each method emits the operation for its operand types.
#pragma once

#include <cstring>
#include <span>
#include <type_traits>

#include <boost/container/small_vector.hpp>

#include "gcn/formats.h"
#include "shader/ir/attribute.h"
#include "shader/ir/basic_block.h"
#include "shader/ir/condition.h"
#include "shader/ir/patch.h"
#include "shader/ir/value.h"

// The emitter's interface is a long list of one-line operations; the macros keep the return type
// and the parameters of each prototype visible without repeating the declaration syntax.
#define BB_IR_EMIT(ret, name, ...) [[nodiscard]] ret name(__VA_ARGS__);
#define BB_IR_EMIT_CONST(ret, name, ...) [[nodiscard]] ret name(__VA_ARGS__) const;
#define BB_IR_EMIT_VOID(name, ...) void name(__VA_ARGS__);
#define BB_IR_EMIT_PLAIN(ret, name, ...) ret name(__VA_ARGS__);

namespace Shader::IR {

class IREmitter {
public:
    IREmitter() = default;
    explicit IREmitter(Block& bine_newBlock)
        : block{&bine_newBlock}, insertion_point{bine_newBlock.end()} {}
    explicit IREmitter(Block& bine_newBlock, Block::iterator bine_position)
        : block{&bine_newBlock}, insertion_point{bine_position} {}

    BB_IR_EMIT_CONST(U1, Imm1, bool bine_value)
    BB_IR_EMIT_CONST(U8, Imm8, u8 bine_value)
    BB_IR_EMIT_CONST(U16, Imm16, u16 bine_value)
    BB_IR_EMIT_CONST(U32, Imm32, u32 bine_value)
    BB_IR_EMIT_CONST(U32, Imm32, s32 bine_value)
    BB_IR_EMIT_CONST(F32, Imm32, f32 bine_value)
    BB_IR_EMIT_CONST(U64, Imm64, u64 bine_value)
    BB_IR_EMIT_CONST(U64, Imm64, s64 bine_value)
    BB_IR_EMIT_CONST(F64, Imm64, f64 bine_value)

    template <typename Dest, typename Source>
    BB_IR_EMIT(Dest, BitCast, const Source& bine_value)

    BB_IR_EMIT_PLAIN(U1, ConditionRef, const U1& bine_value)

    BB_IR_EMIT_VOID(Prologue)
    BB_IR_EMIT_VOID(Epilogue)
    BB_IR_EMIT_VOID(Discard)
    BB_IR_EMIT_VOID(Discard, const U1& bine_cond)
    BB_IR_EMIT_VOID(DebugPrint, const char* bine_fmt, boost::container::small_vector<Value, 5> bine_args)

    BB_IR_EMIT_VOID(Barrier)
    BB_IR_EMIT_VOID(WorkgroupMemoryBarrier)
    BB_IR_EMIT_VOID(DeviceMemoryBarrier)
    BB_IR_EMIT_VOID(SubgroupBarrier)

    BB_IR_EMIT(U32, GetUserData, IR::ScalarReg bine_reg)

    template <typename T = U32>
    BB_IR_EMIT(T, GetScalarReg, IR::ScalarReg bine_reg)
    template <typename T = U32>
    BB_IR_EMIT(T, GetVectorReg, IR::VectorReg bine_reg)
    BB_IR_EMIT_VOID(SetScalarReg, IR::ScalarReg bine_reg, const U32F32& bine_value)
    BB_IR_EMIT_VOID(SetVectorReg, IR::VectorReg bine_reg, const U32F32& bine_value)

    BB_IR_EMIT(Value, GetVirtualReg, IR::VirtualReg bine_reg)
    BB_IR_EMIT_VOID(SetVirtualReg, IR::VirtualReg bine_reg, const Value& bine_value)

    BB_IR_EMIT(U1, GetGotoVariable, u32 bine_id)
    BB_IR_EMIT_VOID(SetGotoVariable, u32 bine_id, const U1& bine_value)

    BB_IR_EMIT(U1, GetScc)
    BB_IR_EMIT(U1, GetExec)
    BB_IR_EMIT(U32, GetVccLo)
    BB_IR_EMIT(U32, GetVccHi)
    BB_IR_EMIT(U32, GetM0)
    BB_IR_EMIT_VOID(SetScc, const U1& bine_value)
    BB_IR_EMIT_VOID(SetExec, const U1& bine_value)
    BB_IR_EMIT_VOID(SetVccLo, const U32& bine_value)
    BB_IR_EMIT_VOID(SetVccHi, const U32& bine_value)
    BB_IR_EMIT_VOID(SetM0, const U32& bine_value)

    BB_IR_EMIT(U1, Condition, IR::Condition bine_cond)

    BB_IR_EMIT(F32, GetAttribute, Attribute bine_attribute, u32 bine_comp = 0, u32 bine_index = 0)
    BB_IR_EMIT(U1, GetAttributeU1, Attribute bine_attribute, u32 bine_comp = 0)
    BB_IR_EMIT(U32, GetAttributeU32, Attribute bine_attribute, u32 bine_comp = 0)
    BB_IR_EMIT_VOID(SetAttribute, Attribute bine_attribute, const F32& bine_value, u32 bine_comp = 0)

    BB_IR_EMIT(F32, GetTessGenericAttribute, const U32& bine_vertexIndex, const U32& bine_attrIndex,
               const U32& bine_compIndex)
    BB_IR_EMIT_VOID(SetTcsGenericAttribute, const F32& bine_value, const U32& bine_attrIndex,
                    const U32& bine_compIndex)

    BB_IR_EMIT(F32, ReadTcsGenericOuputAttribute, const U32& bine_vertexIndex,
               const U32& bine_attrIndex, const U32& bine_compIndex)

    BB_IR_EMIT(U32, GetPcLo, const U32& bine_pc)
    BB_IR_EMIT(U32, SpecConstantU32, u32 bine_specId)
    BB_IR_EMIT(F32, GetOutputAttribute, Attribute bine_attribute, u32 bine_comp = 0)

    BB_IR_EMIT(F32, GetPatch, Patch bine_patch)
    BB_IR_EMIT_VOID(SetPatch, Patch bine_patch, const F32& bine_value)

    BB_IR_EMIT(Value, LoadShared, int bine_bitSize, bool bine_isSigned, const U32& bine_offset,
               bool bine_isGds = false)
    BB_IR_EMIT_VOID(WriteShared, int bine_bitSize, const Value& bine_value, const U32& bine_offset,
                    bool bine_isGds = false)

    BB_IR_EMIT(U32U64, SharedAtomicIAdd, const U32& bine_address, const U32U64& bine_data, bool bine_isGds)
    BB_IR_EMIT(U32U64, SharedAtomicISub, const U32& bine_address, const U32U64& bine_data, bool bine_isGds)
    BB_IR_EMIT(U32U64, SharedAtomicIMin, const U32& bine_address, const U32U64& bine_data, bool bine_isSigned,
               bool bine_isGds)
    BB_IR_EMIT(U32U64, SharedAtomicIMax, const U32& bine_address, const U32U64& bine_data, bool bine_isSigned,
               bool bine_isGds)
    BB_IR_EMIT(U32U64, SharedAtomicAnd, const U32& bine_address, const U32U64& bine_data, bool bine_isGds)
    BB_IR_EMIT(U32U64, SharedAtomicOr, const U32& bine_address, const U32U64& bine_data, bool bine_isGds)
    BB_IR_EMIT(U32U64, SharedAtomicXor, const U32& bine_address, const U32U64& bine_data, bool bine_isGds)
    BB_IR_EMIT(U32U64, SharedAtomicCmpSwap, const U32& bine_address, const U32U64& bine_value,
               const U32U64& bine_cmpValue, bool bine_isGds)

    template <typename T = U32>
    BB_IR_EMIT(T, SharedAtomicInc, const U32& bine_address, bool bine_isGds)
    template <typename T = U32>
    BB_IR_EMIT(T, SharedAtomicDec, const U32& bine_address, bool bine_isGds)

    BB_IR_EMIT(U32, ReadConst, const Value& bine_base, const U32& bine_offset)
    BB_IR_EMIT(U32, ReadConstBuffer, const Value& bine_handle, const U32& bine_index, BufferInstInfo bine_info)

    BB_IR_EMIT(U8, LoadBufferU8, const Value& bine_handle, const Value& bine_address, BufferInstInfo bine_info)
    BB_IR_EMIT(U16, LoadBufferU16, const Value& bine_handle, const Value& bine_address, BufferInstInfo bine_info)
    BB_IR_EMIT(Value, LoadBufferU32, int bine_numDwords, const Value& bine_handle, const Value& bine_address,
               BufferInstInfo bine_info)
    BB_IR_EMIT(U64, LoadBufferU64, const Value& bine_handle, const Value& bine_address, BufferInstInfo bine_info)
    BB_IR_EMIT(Value, LoadBufferF32, int bine_numDwords, const Value& bine_handle, const Value& bine_address,
               BufferInstInfo bine_info)
    BB_IR_EMIT(Value, LoadBufferFormat, const Value& bine_handle, const Value& bine_address,
               BufferInstInfo bine_info)
    BB_IR_EMIT_VOID(StoreBufferU8, const Value& bine_handle, const Value& bine_address, const U8& bine_data,
                    BufferInstInfo bine_info)
    BB_IR_EMIT_VOID(StoreBufferU16, const Value& bine_handle, const Value& bine_address, const U16& bine_data,
                    BufferInstInfo bine_info)
    BB_IR_EMIT_VOID(StoreBufferU32, int bine_numDwords, const Value& bine_handle, const Value& bine_address,
                    const Value& bine_data, BufferInstInfo bine_info)
    BB_IR_EMIT_VOID(StoreBufferU64, const Value& bine_handle, const Value& bine_address, const U64& bine_data,
                    BufferInstInfo bine_info)
    BB_IR_EMIT_VOID(StoreBufferF32, int bine_numDwords, const Value& bine_handle, const Value& bine_address,
                    const Value& bine_data, BufferInstInfo bine_info)
    BB_IR_EMIT_VOID(StoreBufferFormat, const Value& bine_handle, const Value& bine_address,
                    const Value& bine_data, BufferInstInfo bine_info)

    BB_IR_EMIT(Value, BufferAtomicIAdd, const Value& bine_handle, const Value& bine_address,
               const Value& bine_value, BufferInstInfo bine_info)
    BB_IR_EMIT(Value, BufferAtomicISub, const Value& bine_handle, const Value& bine_address,
               const Value& bine_value, BufferInstInfo bine_info)
    BB_IR_EMIT(Value, BufferAtomicIMin, const Value& bine_handle, const Value& bine_address,
               const Value& bine_value, bool bine_isSigned, BufferInstInfo bine_info)
    BB_IR_EMIT(Value, BufferAtomicFMin, const Value& bine_handle, const Value& bine_address,
               const Value& bine_value, BufferInstInfo bine_info)
    BB_IR_EMIT(Value, BufferAtomicIMax, const Value& bine_handle, const Value& bine_address,
               const Value& bine_value, bool bine_isSigned, BufferInstInfo bine_info)
    BB_IR_EMIT(Value, BufferAtomicFMax, const Value& bine_handle, const Value& bine_address,
               const Value& bine_value, BufferInstInfo bine_info)
    BB_IR_EMIT(Value, BufferAtomicInc, const Value& bine_handle, const Value& bine_address,
               BufferInstInfo bine_info)
    BB_IR_EMIT(Value, BufferAtomicDec, const Value& bine_handle, const Value& bine_address,
               BufferInstInfo bine_info)
    BB_IR_EMIT(Value, BufferAtomicAnd, const Value& bine_handle, const Value& bine_address,
               const Value& bine_value, BufferInstInfo bine_info)
    BB_IR_EMIT(Value, BufferAtomicOr, const Value& bine_handle, const Value& bine_address,
               const Value& bine_value, BufferInstInfo bine_info)
    BB_IR_EMIT(Value, BufferAtomicXor, const Value& bine_handle, const Value& bine_address,
               const Value& bine_value, BufferInstInfo bine_info)
    BB_IR_EMIT(Value, BufferAtomicSwap, const Value& bine_handle, const Value& bine_address,
               const Value& bine_value, BufferInstInfo bine_info)
    BB_IR_EMIT(Value, BufferAtomicCmpSwap, const Value& bine_handle, const Value& bine_address,
               const Value& bine_value, const Value& bine_cmpValue, BufferInstInfo bine_info)
    BB_IR_EMIT(Value, BufferAtomicFCmpSwap, const Value& bine_handle, const Value& bine_address,
               const Value& bine_value, const Value& bine_cmpValue, BufferInstInfo bine_info)

    BB_IR_EMIT(U32, DataAppend, const U32& bine_gdsDwOffset)
    BB_IR_EMIT(U32, DataConsume, const U32& bine_gdsDwOffset)
    BB_IR_EMIT(U32, LaneId)
    BB_IR_EMIT(U32, WarpId)
    BB_IR_EMIT(U32, QuadBroadcast, const U32& bine_value, const U32& bine_index)
    BB_IR_EMIT(U32, Shuffle, const U32& bine_value, const U32& bine_index)
    BB_IR_EMIT(U32, ShuffleXor, const U32& bine_value, const U32& bine_mask)
    BB_IR_EMIT(U32, ReadFirstLane, const U32& bine_value)
    BB_IR_EMIT(U32, ReadLane, const U32& bine_value, const U32& bine_lane)
    BB_IR_EMIT(U32, WriteLane, const U32& bine_value, const U32& bine_writeValue, const U32& bine_lane)
    BB_IR_EMIT(U64, Ballot, const U1& bine_bit)
    BB_IR_EMIT(U32, BallotFindLsb, const U64& bine_mask)
    BB_IR_EMIT(U1, InverseBallot, const U64& bine_mask)
    BB_IR_EMIT(U1, GroupAny, const U1& bine_bit)

    BB_IR_EMIT(Value, CompositeConstruct, const Value& bine_e1, const Value& bine_e2)
    BB_IR_EMIT(Value, CompositeConstruct, const Value& bine_e1, const Value& bine_e2, const Value& bine_e3)
    BB_IR_EMIT(Value, CompositeConstruct, const Value& bine_e1, const Value& bine_e2, const Value& bine_e3,
               const Value& bine_e4)
    BB_IR_EMIT(Value, CompositeConstruct, std::span<const Value> bine_values)

    BB_IR_EMIT(Value, CompositeExtract, const Value& bine_vector, size_t bine_element)
    BB_IR_EMIT(Value, CompositeInsert, const Value& bine_vector, const Value& bine_object, size_t bine_element)

    BB_IR_EMIT(Value, CompositeShuffle, const Value& bine_vector1, const Value& bine_vector2, size_t bine_comp0,
               size_t bine_comp1)
    BB_IR_EMIT(Value, CompositeShuffle, const Value& bine_vector1, const Value& bine_vector2, size_t bine_comp0,
               size_t bine_comp1, size_t bine_comp2)
    BB_IR_EMIT(Value, CompositeShuffle, const Value& bine_vector1, const Value& bine_vector2, size_t bine_comp0,
               size_t bine_comp1, size_t bine_comp2, size_t bine_comp3)

    BB_IR_EMIT(Value, Select, const U1& bine_condition, const Value& bine_trueValue,
               const Value& bine_falseValue)

    BB_IR_EMIT(U64, PackUint2x32, const Value& bine_vector)
    BB_IR_EMIT(Value, UnpackUint2x32, const U64& bine_value)
    BB_IR_EMIT(F64, PackDouble2x32, const Value& bine_vector)
    BB_IR_EMIT(Value, UnpackDouble2x32, const F64& bine_value)

    BB_IR_EMIT(U32, Pack2x16, ::Gcn::NumberFormat bine_numberFormat, const Value& bine_vector)
    BB_IR_EMIT(Value, Unpack2x16, ::Gcn::NumberFormat bine_numberFormat, const U32& bine_value)

    BB_IR_EMIT(U32, Pack4x8, ::Gcn::NumberFormat bine_numberFormat, const Value& bine_vector)
    BB_IR_EMIT(Value, Unpack4x8, ::Gcn::NumberFormat bine_numberFormat, const U32& bine_value)

    BB_IR_EMIT(U32, Pack10_11_11, ::Gcn::NumberFormat bine_numberFormat, const Value& bine_vector)
    BB_IR_EMIT(Value, Unpack10_11_11, ::Gcn::NumberFormat bine_numberFormat, const U32& bine_value)

    BB_IR_EMIT(U32, Pack2_10_10_10, ::Gcn::NumberFormat bine_numberFormat, const Value& bine_vector)
    BB_IR_EMIT(Value, Unpack2_10_10_10, ::Gcn::NumberFormat bine_numberFormat, const U32& bine_value)

    BB_IR_EMIT(F32F64, FPAdd, const F32F64& bine_a, const F32F64& bine_b)
    BB_IR_EMIT(F32F64, FPSub, const F32F64& bine_a, const F32F64& bine_b)
    BB_IR_EMIT(F32F64, FPMul, const F32F64& bine_a, const F32F64& bine_b)
    BB_IR_EMIT(F32F64, FPDiv, const F32F64& bine_a, const F32F64& bine_b)
    BB_IR_EMIT(F32F64, FPFma, const F32F64& bine_a, const F32F64& bine_b, const F32F64& bine_c)

    BB_IR_EMIT(F32F64, FPAbs, const F32F64& bine_value)
    BB_IR_EMIT(F32F64, FPNeg, const F32F64& bine_value)
    BB_IR_EMIT(F32F64, FPAbsNeg, const F32F64& bine_value, bool bine_abs, bool bine_neg)

    BB_IR_EMIT(F32, FPCos, const F32& bine_value)
    BB_IR_EMIT(F32, FPSin, const F32& bine_value)
    BB_IR_EMIT(F32, FPExp2, const F32& bine_value)
    BB_IR_EMIT(F32, FPLog2, const F32& bine_value)
    BB_IR_EMIT(F32, FPPow, const F32& bine_x, const F32& bine_y)
    BB_IR_EMIT(F32, FPLdexp, const F32& bine_value, const U32& bine_exp)
    BB_IR_EMIT(F32F64, FPRecip, const F32F64& bine_value)
    BB_IR_EMIT(F32F64, FPRecipSqrt, const F32F64& bine_value)
    BB_IR_EMIT(F32, FPSqrt, const F32& bine_value)
    BB_IR_EMIT(F32F64, FPSaturate, const F32F64& bine_value)
    BB_IR_EMIT(F32F64, FPClamp, const F32F64& bine_value, const F32F64& bine_minValue,
               const F32F64& bine_maxValue)
    BB_IR_EMIT(F32F64, FPRoundEven, const F32F64& bine_value)
    BB_IR_EMIT(F32F64, FPFloor, const F32F64& bine_value)
    BB_IR_EMIT(F32F64, FPCeil, const F32F64& bine_value)
    BB_IR_EMIT(F32F64, FPTrunc, const F32F64& bine_value)
    BB_IR_EMIT(F32F64, FPFract, const F32F64& bine_value)
    BB_IR_EMIT(F32F64, FPFrexpSig, const F32F64& bine_value)
    BB_IR_EMIT(U32, FPFrexpExp, const F32F64& bine_value)

    BB_IR_EMIT(U1, FPEqual, const F32F64& bine_lhs, const F32F64& bine_rhs, bool bine_ordered = true)
    BB_IR_EMIT(U1, FPNotEqual, const F32F64& bine_lhs, const F32F64& bine_rhs, bool bine_ordered = true)
    BB_IR_EMIT(U1, FPLessThanEqual, const F32F64& bine_lhs, const F32F64& bine_rhs, bool bine_ordered = true)
    BB_IR_EMIT(U1, FPGreaterThanEqual, const F32F64& bine_lhs, const F32F64& bine_rhs, bool bine_ordered = true)
    BB_IR_EMIT(U1, FPLessThan, const F32F64& bine_lhs, const F32F64& bine_rhs, bool bine_ordered = true)
    BB_IR_EMIT(U1, FPGreaterThan, const F32F64& bine_lhs, const F32F64& bine_rhs, bool bine_ordered = true)
    BB_IR_EMIT(U1, FPIsNan, const F32F64& bine_value)
    BB_IR_EMIT(U1, FPIsInf, const F32F64& bine_value)
    BB_IR_EMIT(U1, FPCmpClass32, const F32& bine_value, const U32& bine_op)
    BB_IR_EMIT(U1, FPOrdered, const F32F64& bine_lhs, const F32F64& bine_rhs)
    BB_IR_EMIT(U1, FPUnordered, const F32F64& bine_lhs, const F32F64& bine_rhs)
    BB_IR_EMIT(F32F64, FPMax, const F32F64& bine_lhs, const F32F64& bine_rhs)
    BB_IR_EMIT(F32F64, FPMin, const F32F64& bine_lhs, const F32F64& bine_rhs)
    BB_IR_EMIT(F32F64, FPMinTri, const F32F64& bine_a, const F32F64& bine_b, const F32F64& bine_c)
    BB_IR_EMIT(F32F64, FPMaxTri, const F32F64& bine_a, const F32F64& bine_b, const F32F64& bine_c)
    BB_IR_EMIT(F32F64, FPMedTri, const F32F64& bine_a, const F32F64& bine_b, const F32F64& bine_c)

    BB_IR_EMIT(U32U64, IAdd, const U32U64& bine_a, const U32U64& bine_b)
    BB_IR_EMIT(Value, IAddCarry, const U32& bine_a, const U32& bine_b)
    BB_IR_EMIT(U32U64, ISub, const U32U64& bine_a, const U32U64& bine_b)
    BB_IR_EMIT(U32, IMulHi, const U32& bine_a, const U32& bine_b, bool bine_isSigned = false)
    BB_IR_EMIT(U32U64, IMul, const U32U64& bine_a, const U32U64& bine_b)
    BB_IR_EMIT(U32, IDiv, const U32& bine_a, const U32& bine_b, bool bine_isSigned = false)
    BB_IR_EMIT(U32, IMod, const U32& bine_a, const U32& bine_b, bool bine_isSigned = false)
    BB_IR_EMIT(U32U64, INeg, const U32U64& bine_value)
    BB_IR_EMIT(U32, IAbs, const U32& bine_value)
    BB_IR_EMIT(U32U64, ShiftLeftLogical, const U32U64& bine_base, const U32& bine_shift)
    BB_IR_EMIT(U32U64, ShiftRightLogical, const U32U64& bine_base, const U32& bine_shift)
    BB_IR_EMIT(U32U64, ShiftRightArithmetic, const U32U64& bine_base, const U32& bine_shift)
    BB_IR_EMIT(U32U64, BitwiseAnd, const U32U64& bine_a, const U32U64& bine_b)
    BB_IR_EMIT(U32U64, BitwiseOr, const U32U64& bine_a, const U32U64& bine_b)
    BB_IR_EMIT(U32U64, BitwiseXor, const U32U64& bine_a, const U32U64& bine_b)
    BB_IR_EMIT(U32U64, BitFieldInsert, const U32U64& bine_base, const U32U64& bine_insert,
               const U32& bine_offset, const U32& bine_count)
    BB_IR_EMIT(U32, BitFieldExtract, const U32& bine_base, const U32& bine_offset, const U32& bine_count,
               bool bine_isSigned = false)
    BB_IR_EMIT(U32, BitReverse, const U32& bine_value)
    BB_IR_EMIT(U32, BitCount, const U32U64& bine_value)
    BB_IR_EMIT(U32U64, BitwiseNot, const U32U64& bine_value)
    BB_IR_EMIT(U32, MaskedBitCount, const U32& bine_value, const U32& bine_addend, bool bine_hi)

    BB_IR_EMIT(U32, FindSMsb, const U32& bine_value)
    BB_IR_EMIT(U32, FindUMsb, const U32U64& bine_value)
    BB_IR_EMIT(U32, FindILsb, const U32U64& bine_value)
    BB_IR_EMIT(U32, SMin, const U32& bine_a, const U32& bine_b)
    BB_IR_EMIT(U32, UMin, const U32& bine_a, const U32& bine_b)
    BB_IR_EMIT(U32, IMin, const U32& bine_a, const U32& bine_b, bool bine_isSigned)
    BB_IR_EMIT(U32, SMax, const U32& bine_a, const U32& bine_b)
    BB_IR_EMIT(U32, UMax, const U32& bine_a, const U32& bine_b)
    BB_IR_EMIT(U32, IMax, const U32& bine_a, const U32& bine_b, bool bine_isSigned)
    BB_IR_EMIT(U32, SMinTri, const U32& bine_a, const U32& bine_b, const U32& bine_c)
    BB_IR_EMIT(U32, UMinTri, const U32& bine_a, const U32& bine_b, const U32& bine_c)
    BB_IR_EMIT(U32, IMinTri, const U32& bine_a, const U32& bine_b, const U32& bine_c, bool bine_isSigned)
    BB_IR_EMIT(U32, SMaxTri, const U32& bine_a, const U32& bine_b, const U32& bine_c)
    BB_IR_EMIT(U32, UMaxTri, const U32& bine_a, const U32& bine_b, const U32& bine_c)
    BB_IR_EMIT(U32, IMaxTri, const U32& bine_a, const U32& bine_b, const U32& bine_c, bool bine_isSigned)
    BB_IR_EMIT(U32, SMedTri, const U32& bine_a, const U32& bine_b, const U32& bine_c)
    BB_IR_EMIT(U32, UMedTri, const U32& bine_a, const U32& bine_b, const U32& bine_c)
    BB_IR_EMIT(U32, IMedTri, const U32& bine_a, const U32& bine_b, const U32& bine_c, bool bine_isSigned)
    BB_IR_EMIT(U32, SClamp, const U32& bine_value, const U32& bine_min, const U32& bine_max)
    BB_IR_EMIT(U32, UClamp, const U32& bine_value, const U32& bine_min, const U32& bine_max)

    BB_IR_EMIT(U1, ILessThan, const U32U64& bine_lhs, const U32U64& bine_rhs, bool bine_isSigned)
    BB_IR_EMIT(U1, IEqual, const U32U64& bine_lhs, const U32U64& bine_rhs)
    BB_IR_EMIT(U1, ILessThanEqual, const U32U64& bine_lhs, const U32U64& bine_rhs, bool bine_isSigned)
    BB_IR_EMIT(U1, IGreaterThan, const U32U64& bine_lhs, const U32U64& bine_rhs, bool bine_isSigned)
    BB_IR_EMIT(U1, INotEqual, const U32U64& bine_lhs, const U32U64& bine_rhs)
    BB_IR_EMIT(U1, IGreaterThanEqual, const U32U64& bine_lhs, const U32U64& bine_rhs, bool bine_isSigned)

    BB_IR_EMIT(U1, LogicalOr, const U1& bine_a, const U1& bine_b)
    BB_IR_EMIT(U1, LogicalAnd, const U1& bine_a, const U1& bine_b)
    BB_IR_EMIT(U1, LogicalXor, const U1& bine_a, const U1& bine_b)
    BB_IR_EMIT(U1, LogicalNot, const U1& bine_value)

    BB_IR_EMIT(U32U64, ConvertFToS, size_t bine_bitsize, const F32F64& bine_value)
    BB_IR_EMIT(U32U64, ConvertFToU, size_t bine_bitsize, const F32F64& bine_value)
    BB_IR_EMIT(U32U64, ConvertFToI, size_t bine_bitsize, bool bine_isSigned, const F32F64& bine_value)
    BB_IR_EMIT(F32F64, ConvertSToF, size_t bine_destBitsize, size_t bine_srcBitsize, const Value& bine_value)
    BB_IR_EMIT(F32F64, ConvertUToF, size_t bine_destBitsize, size_t bine_srcBitsize, const Value& bine_value)
    BB_IR_EMIT(F32F64, ConvertIToF, size_t bine_destBitsize, size_t bine_srcBitsize, bool bine_isSigned,
               const Value& bine_value)

    BB_IR_EMIT(U8U16U32U64, UConvert, size_t bine_resultBitsize, const U8U16U32U64& bine_value)
    BB_IR_EMIT(U8U16U32U64, SConvert, size_t bine_resultBitsize, const U8U16U32U64& bine_value)
    BB_IR_EMIT(F16F32F64, FPConvert, size_t bine_resultBitsize, const F16F32F64& bine_value)

    BB_IR_EMIT(Value, ImageAtomicIAdd, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_value, TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageAtomicSMin, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_value, TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageAtomicUMin, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_value, TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageAtomicIMin, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_value, bool bine_isSigned, TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageAtomicSMax, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_value, TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageAtomicUMax, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_value, TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageAtomicFMax, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_value, TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageAtomicFMin, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_value, TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageAtomicIMax, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_value, bool bine_isSigned, TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageAtomicInc, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_value, TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageAtomicDec, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_value, TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageAtomicAnd, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_value, TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageAtomicOr, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_value, TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageAtomicXor, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_value, TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageAtomicExchange, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_value, TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageAtomicCmpSwap, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_value, const Value& bine_cmpValue, TextureInstInfo bine_info)

    BB_IR_EMIT(Value, ImageHandle, const Value& bine_tsharpLow, const Value& bine_tsharpHigh)

    BB_IR_EMIT(Value, ImageSampleRaw, const Value& bine_resource, const Value& bine_sampler,
               const Value& bine_addr1, const Value& bine_addr2, const Value& bine_addr3, const Value& bine_addr4,
               TextureInstInfo bine_textureInfo)

    BB_IR_EMIT(Value, ImageSampleImplicitLod, const Value& bine_handle, const Value& bine_body,
               const F32& bine_bias, const Value& bine_offset, TextureInstInfo bine_info)

    BB_IR_EMIT(Value, ImageSampleExplicitLod, const Value& bine_handle, const Value& bine_body,
               const F32& bine_lod, const Value& bine_offset, TextureInstInfo bine_info)

    BB_IR_EMIT(Value, ImageSampleDrefImplicitLod, const Value& bine_handle, const Value& bine_body,
               const F32& bine_dref, const F32& bine_bias, const Value& bine_offset, TextureInstInfo bine_info)

    BB_IR_EMIT(Value, ImageSampleDrefExplicitLod, const Value& bine_resource, const Value& bine_body,
               const F32& bine_depthRef, const F32& bine_level, const Value& bine_disp,
               TextureInstInfo bine_textureInfo)

    BB_IR_EMIT(Value, ImageQueryDimension, const Value& bine_handle, const U32& bine_lod,
               const U1& bine_skipMips, TextureInstInfo bine_info)

    BB_IR_EMIT(Value, ImageQueryLod, const Value& bine_handle, const Value& bine_coords,
               TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageGather, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_offset, TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageGatherDref, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_offset, const F32& bine_dref, TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageGradient, const Value& bine_handle, const Value& bine_coords,
               const Value& bine_derivativesDx, const Value& bine_derivativesDy, const Value& bine_offset,
               const F32& bine_lodClamp, TextureInstInfo bine_info)
    BB_IR_EMIT(Value, ImageRead, const Value& bine_handle, const Value& bine_coords, const U32& bine_lod,
               const U32& bine_multisampling, TextureInstInfo bine_info)
    BB_IR_EMIT_VOID(ImageWrite, const Value& bine_handle, const Value& bine_coords, const U32& bine_lod,
                    const U32& bine_multisampling, const Value& bine_color, TextureInstInfo bine_info)

    BB_IR_EMIT(F32, CubeFaceIndex, const Value& bine_cubeCoords)

    BB_IR_EMIT_VOID(EmitVertex)
    BB_IR_EMIT_VOID(EmitPrimitive)
    BB_IR_EMIT(U64, Memtime)

private:
    /// Flags of an instruction: any trivially copyable value of up to 32 bits used (the
    /// instruction is created with the low 32 bits of it).
    template <typename T>
        requires std::is_trivially_copyable_v<T> && (sizeof(T) <= sizeof(u64))
    struct Flags {
        Flags() = default;
        Flags(T bine_payload) : payload{bine_payload} {}
        T payload;
    };

    template <typename T = Value, typename... Operands>
    T Inst(Opcode bine_opcode, Operands... bine_operands) {
        const auto bine_it = block->PrependNewInst(insertion_point, bine_opcode, {Value{bine_operands}...});
        return T{Value{&*bine_it}};
    }

    template <typename T = Value, typename FlagType, typename... Operands>
    T Inst(Opcode bine_opcode, Flags<FlagType> bine_flags, Operands... bine_operands) {
        u64 bine_raw = 0;
        std::memcpy(&bine_raw, &bine_flags.payload, sizeof(bine_flags.payload));
        const auto bine_it =
            block->PrependNewInst(insertion_point, bine_opcode, {Value{bine_operands}...}, u32(bine_raw));
        return T{Value{&*bine_it}};
    }

    /// The 32-bit or the 64-bit operation, by the operand type.
    template <typename T32, typename T64, typename... Operands>
    Value By32Or64(Type bine_type, Opcode bine_op32, Opcode bine_op64, const Operands&... bine_operands);

    Block* block;
    IR::Block::iterator insertion_point;
};

} // namespace Shader::IR
