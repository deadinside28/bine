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
    explicit IREmitter(Block& new_block)
        : block{&new_block}, insertion_point{new_block.end()} {}
    explicit IREmitter(Block& new_block, Block::iterator position)
        : block{&new_block}, insertion_point{position} {}

    BB_IR_EMIT_CONST(U1, Imm1, bool value)
    BB_IR_EMIT_CONST(U8, Imm8, u8 value)
    BB_IR_EMIT_CONST(U16, Imm16, u16 value)
    BB_IR_EMIT_CONST(U32, Imm32, u32 value)
    BB_IR_EMIT_CONST(U32, Imm32, s32 value)
    BB_IR_EMIT_CONST(F32, Imm32, f32 value)
    BB_IR_EMIT_CONST(U64, Imm64, u64 value)
    BB_IR_EMIT_CONST(U64, Imm64, s64 value)
    BB_IR_EMIT_CONST(F64, Imm64, f64 value)

    template <typename Dest, typename Source>
    BB_IR_EMIT(Dest, BitCast, const Source& value)

    BB_IR_EMIT_PLAIN(U1, ConditionRef, const U1& value)

    BB_IR_EMIT_VOID(Prologue)
    BB_IR_EMIT_VOID(Epilogue)
    BB_IR_EMIT_VOID(Discard)
    BB_IR_EMIT_VOID(Discard, const U1& cond)
    BB_IR_EMIT_VOID(DebugPrint, const char* fmt, boost::container::small_vector<Value, 5> args)

    BB_IR_EMIT_VOID(Barrier)
    BB_IR_EMIT_VOID(WorkgroupMemoryBarrier)
    BB_IR_EMIT_VOID(DeviceMemoryBarrier)
    BB_IR_EMIT_VOID(SubgroupBarrier)

    BB_IR_EMIT(U32, GetUserData, IR::ScalarReg reg)

    template <typename T = U32>
    BB_IR_EMIT(T, GetScalarReg, IR::ScalarReg reg)
    template <typename T = U32>
    BB_IR_EMIT(T, GetVectorReg, IR::VectorReg reg)
    BB_IR_EMIT_VOID(SetScalarReg, IR::ScalarReg reg, const U32F32& value)
    BB_IR_EMIT_VOID(SetVectorReg, IR::VectorReg reg, const U32F32& value)

    BB_IR_EMIT(Value, GetVirtualReg, IR::VirtualReg reg)
    BB_IR_EMIT_VOID(SetVirtualReg, IR::VirtualReg reg, const Value& value)

    BB_IR_EMIT(U1, GetGotoVariable, u32 id)
    BB_IR_EMIT_VOID(SetGotoVariable, u32 id, const U1& value)

    BB_IR_EMIT(U1, GetScc)
    BB_IR_EMIT(U1, GetExec)
    BB_IR_EMIT(U32, GetVccLo)
    BB_IR_EMIT(U32, GetVccHi)
    BB_IR_EMIT(U32, GetM0)
    BB_IR_EMIT_VOID(SetScc, const U1& value)
    BB_IR_EMIT_VOID(SetExec, const U1& value)
    BB_IR_EMIT_VOID(SetVccLo, const U32& value)
    BB_IR_EMIT_VOID(SetVccHi, const U32& value)
    BB_IR_EMIT_VOID(SetM0, const U32& value)

    BB_IR_EMIT(U1, Condition, IR::Condition cond)

    BB_IR_EMIT(F32, GetAttribute, Attribute attribute, u32 comp = 0, u32 index = 0)
    BB_IR_EMIT(U1, GetAttributeU1, Attribute attribute, u32 comp = 0)
    BB_IR_EMIT(U32, GetAttributeU32, Attribute attribute, u32 comp = 0)
    BB_IR_EMIT_VOID(SetAttribute, Attribute attribute, const F32& value, u32 comp = 0)

    BB_IR_EMIT(F32, GetTessGenericAttribute, const U32& vertex_index, const U32& attr_index,
               const U32& comp_index)
    BB_IR_EMIT_VOID(SetTcsGenericAttribute, const F32& value, const U32& attr_index,
                    const U32& comp_index)

    BB_IR_EMIT(F32, ReadTcsGenericOuputAttribute, const U32& vertex_index,
               const U32& attr_index, const U32& comp_index)

    BB_IR_EMIT(U32, GetPcLo, const U32& pc)
    BB_IR_EMIT(U32, SpecConstantU32, u32 spec_id)
    BB_IR_EMIT(F32, GetOutputAttribute, Attribute attribute, u32 comp = 0)

    BB_IR_EMIT(F32, GetPatch, Patch patch)
    BB_IR_EMIT_VOID(SetPatch, Patch patch, const F32& value)

    BB_IR_EMIT(Value, LoadShared, int bit_size, bool is_signed, const U32& offset,
               bool is_gds = false)
    BB_IR_EMIT_VOID(WriteShared, int bit_size, const Value& value, const U32& offset,
                    bool is_gds = false)

    BB_IR_EMIT(U32U64, SharedAtomicIAdd, const U32& address, const U32U64& data, bool is_gds)
    BB_IR_EMIT(U32U64, SharedAtomicISub, const U32& address, const U32U64& data, bool is_gds)
    BB_IR_EMIT(U32U64, SharedAtomicIMin, const U32& address, const U32U64& data, bool is_signed,
               bool is_gds)
    BB_IR_EMIT(U32U64, SharedAtomicIMax, const U32& address, const U32U64& data, bool is_signed,
               bool is_gds)
    BB_IR_EMIT(U32U64, SharedAtomicAnd, const U32& address, const U32U64& data, bool is_gds)
    BB_IR_EMIT(U32U64, SharedAtomicOr, const U32& address, const U32U64& data, bool is_gds)
    BB_IR_EMIT(U32U64, SharedAtomicXor, const U32& address, const U32U64& data, bool is_gds)
    BB_IR_EMIT(U32U64, SharedAtomicCmpSwap, const U32& address, const U32U64& value,
               const U32U64& cmp_value, bool is_gds)

    template <typename T = U32>
    BB_IR_EMIT(T, SharedAtomicInc, const U32& address, bool is_gds)
    template <typename T = U32>
    BB_IR_EMIT(T, SharedAtomicDec, const U32& address, bool is_gds)

    BB_IR_EMIT(U32, ReadConst, const Value& base, const U32& offset)
    BB_IR_EMIT(U32, ReadConstBuffer, const Value& handle, const U32& index, BufferInstInfo info)

    BB_IR_EMIT(U8, LoadBufferU8, const Value& handle, const Value& address, BufferInstInfo info)
    BB_IR_EMIT(U16, LoadBufferU16, const Value& handle, const Value& address, BufferInstInfo info)
    BB_IR_EMIT(Value, LoadBufferU32, int num_dwords, const Value& handle, const Value& address,
               BufferInstInfo info)
    BB_IR_EMIT(U64, LoadBufferU64, const Value& handle, const Value& address, BufferInstInfo info)
    BB_IR_EMIT(Value, LoadBufferF32, int num_dwords, const Value& handle, const Value& address,
               BufferInstInfo info)
    BB_IR_EMIT(Value, LoadBufferFormat, const Value& handle, const Value& address,
               BufferInstInfo info)
    BB_IR_EMIT_VOID(StoreBufferU8, const Value& handle, const Value& address, const U8& data,
                    BufferInstInfo info)
    BB_IR_EMIT_VOID(StoreBufferU16, const Value& handle, const Value& address, const U16& data,
                    BufferInstInfo info)
    BB_IR_EMIT_VOID(StoreBufferU32, int num_dwords, const Value& handle, const Value& address,
                    const Value& data, BufferInstInfo info)
    BB_IR_EMIT_VOID(StoreBufferU64, const Value& handle, const Value& address, const U64& data,
                    BufferInstInfo info)
    BB_IR_EMIT_VOID(StoreBufferF32, int num_dwords, const Value& handle, const Value& address,
                    const Value& data, BufferInstInfo info)
    BB_IR_EMIT_VOID(StoreBufferFormat, const Value& handle, const Value& address,
                    const Value& data, BufferInstInfo info)

    BB_IR_EMIT(Value, BufferAtomicIAdd, const Value& handle, const Value& address,
               const Value& value, BufferInstInfo info)
    BB_IR_EMIT(Value, BufferAtomicISub, const Value& handle, const Value& address,
               const Value& value, BufferInstInfo info)
    BB_IR_EMIT(Value, BufferAtomicIMin, const Value& handle, const Value& address,
               const Value& value, bool is_signed, BufferInstInfo info)
    BB_IR_EMIT(Value, BufferAtomicFMin, const Value& handle, const Value& address,
               const Value& value, BufferInstInfo info)
    BB_IR_EMIT(Value, BufferAtomicIMax, const Value& handle, const Value& address,
               const Value& value, bool is_signed, BufferInstInfo info)
    BB_IR_EMIT(Value, BufferAtomicFMax, const Value& handle, const Value& address,
               const Value& value, BufferInstInfo info)
    BB_IR_EMIT(Value, BufferAtomicInc, const Value& handle, const Value& address,
               BufferInstInfo info)
    BB_IR_EMIT(Value, BufferAtomicDec, const Value& handle, const Value& address,
               BufferInstInfo info)
    BB_IR_EMIT(Value, BufferAtomicAnd, const Value& handle, const Value& address,
               const Value& value, BufferInstInfo info)
    BB_IR_EMIT(Value, BufferAtomicOr, const Value& handle, const Value& address,
               const Value& value, BufferInstInfo info)
    BB_IR_EMIT(Value, BufferAtomicXor, const Value& handle, const Value& address,
               const Value& value, BufferInstInfo info)
    BB_IR_EMIT(Value, BufferAtomicSwap, const Value& handle, const Value& address,
               const Value& value, BufferInstInfo info)
    BB_IR_EMIT(Value, BufferAtomicCmpSwap, const Value& handle, const Value& address,
               const Value& value, const Value& cmp_value, BufferInstInfo info)
    BB_IR_EMIT(Value, BufferAtomicFCmpSwap, const Value& handle, const Value& address,
               const Value& value, const Value& cmp_value, BufferInstInfo info)

    BB_IR_EMIT(U32, DataAppend, const U32& gds_dw_offset)
    BB_IR_EMIT(U32, DataConsume, const U32& gds_dw_offset)
    BB_IR_EMIT(U32, LaneId)
    BB_IR_EMIT(U32, WarpId)
    BB_IR_EMIT(U32, QuadBroadcast, const U32& value, const U32& index)
    BB_IR_EMIT(U32, Shuffle, const U32& value, const U32& index)
    BB_IR_EMIT(U32, ShuffleXor, const U32& value, const U32& mask)
    BB_IR_EMIT(U32, ReadFirstLane, const U32& value)
    BB_IR_EMIT(U32, ReadLane, const U32& value, const U32& lane)
    BB_IR_EMIT(U32, WriteLane, const U32& value, const U32& write_value, const U32& lane)
    BB_IR_EMIT(U64, Ballot, const U1& bit)
    BB_IR_EMIT(U32, BallotFindLsb, const U64& mask)
    BB_IR_EMIT(U1, InverseBallot, const U64& mask)
    BB_IR_EMIT(U1, GroupAny, const U1& bit)

    BB_IR_EMIT(Value, CompositeConstruct, const Value& e1, const Value& e2)
    BB_IR_EMIT(Value, CompositeConstruct, const Value& e1, const Value& e2, const Value& e3)
    BB_IR_EMIT(Value, CompositeConstruct, const Value& e1, const Value& e2, const Value& e3,
               const Value& e4)
    BB_IR_EMIT(Value, CompositeConstruct, std::span<const Value> values)

    BB_IR_EMIT(Value, CompositeExtract, const Value& vector, size_t element)
    BB_IR_EMIT(Value, CompositeInsert, const Value& vector, const Value& object, size_t element)

    BB_IR_EMIT(Value, CompositeShuffle, const Value& vector1, const Value& vector2, size_t comp0,
               size_t comp1)
    BB_IR_EMIT(Value, CompositeShuffle, const Value& vector1, const Value& vector2, size_t comp0,
               size_t comp1, size_t comp2)
    BB_IR_EMIT(Value, CompositeShuffle, const Value& vector1, const Value& vector2, size_t comp0,
               size_t comp1, size_t comp2, size_t comp3)

    BB_IR_EMIT(Value, Select, const U1& condition, const Value& true_value,
               const Value& false_value)

    BB_IR_EMIT(U64, PackUint2x32, const Value& vector)
    BB_IR_EMIT(Value, UnpackUint2x32, const U64& value)
    BB_IR_EMIT(F64, PackDouble2x32, const Value& vector)
    BB_IR_EMIT(Value, UnpackDouble2x32, const F64& value)

    BB_IR_EMIT(U32, Pack2x16, ::Gcn::NumberFormat number_format, const Value& vector)
    BB_IR_EMIT(Value, Unpack2x16, ::Gcn::NumberFormat number_format, const U32& value)

    BB_IR_EMIT(U32, Pack4x8, ::Gcn::NumberFormat number_format, const Value& vector)
    BB_IR_EMIT(Value, Unpack4x8, ::Gcn::NumberFormat number_format, const U32& value)

    BB_IR_EMIT(U32, Pack10_11_11, ::Gcn::NumberFormat number_format, const Value& vector)
    BB_IR_EMIT(Value, Unpack10_11_11, ::Gcn::NumberFormat number_format, const U32& value)

    BB_IR_EMIT(U32, Pack2_10_10_10, ::Gcn::NumberFormat number_format, const Value& vector)
    BB_IR_EMIT(Value, Unpack2_10_10_10, ::Gcn::NumberFormat number_format, const U32& value)

    BB_IR_EMIT(F32F64, FPAdd, const F32F64& a, const F32F64& b)
    BB_IR_EMIT(F32F64, FPSub, const F32F64& a, const F32F64& b)
    BB_IR_EMIT(F32F64, FPMul, const F32F64& a, const F32F64& b)
    BB_IR_EMIT(F32F64, FPDiv, const F32F64& a, const F32F64& b)
    BB_IR_EMIT(F32F64, FPFma, const F32F64& a, const F32F64& b, const F32F64& c)

    BB_IR_EMIT(F32F64, FPAbs, const F32F64& value)
    BB_IR_EMIT(F32F64, FPNeg, const F32F64& value)
    BB_IR_EMIT(F32F64, FPAbsNeg, const F32F64& value, bool abs, bool neg)

    BB_IR_EMIT(F32, FPCos, const F32& value)
    BB_IR_EMIT(F32, FPSin, const F32& value)
    BB_IR_EMIT(F32, FPExp2, const F32& value)
    BB_IR_EMIT(F32, FPLog2, const F32& value)
    BB_IR_EMIT(F32, FPPow, const F32& x, const F32& y)
    BB_IR_EMIT(F32, FPLdexp, const F32& value, const U32& exp)
    BB_IR_EMIT(F32F64, FPRecip, const F32F64& value)
    BB_IR_EMIT(F32F64, FPRecipSqrt, const F32F64& value)
    BB_IR_EMIT(F32, FPSqrt, const F32& value)
    BB_IR_EMIT(F32F64, FPSaturate, const F32F64& value)
    BB_IR_EMIT(F32F64, FPClamp, const F32F64& value, const F32F64& min_value,
               const F32F64& max_value)
    BB_IR_EMIT(F32F64, FPRoundEven, const F32F64& value)
    BB_IR_EMIT(F32F64, FPFloor, const F32F64& value)
    BB_IR_EMIT(F32F64, FPCeil, const F32F64& value)
    BB_IR_EMIT(F32F64, FPTrunc, const F32F64& value)
    BB_IR_EMIT(F32F64, FPFract, const F32F64& value)
    BB_IR_EMIT(F32F64, FPFrexpSig, const F32F64& value)
    BB_IR_EMIT(U32, FPFrexpExp, const F32F64& value)

    BB_IR_EMIT(U1, FPEqual, const F32F64& lhs, const F32F64& rhs, bool ordered = true)
    BB_IR_EMIT(U1, FPNotEqual, const F32F64& lhs, const F32F64& rhs, bool ordered = true)
    BB_IR_EMIT(U1, FPLessThanEqual, const F32F64& lhs, const F32F64& rhs, bool ordered = true)
    BB_IR_EMIT(U1, FPGreaterThanEqual, const F32F64& lhs, const F32F64& rhs, bool ordered = true)
    BB_IR_EMIT(U1, FPLessThan, const F32F64& lhs, const F32F64& rhs, bool ordered = true)
    BB_IR_EMIT(U1, FPGreaterThan, const F32F64& lhs, const F32F64& rhs, bool ordered = true)
    BB_IR_EMIT(U1, FPIsNan, const F32F64& value)
    BB_IR_EMIT(U1, FPIsInf, const F32F64& value)
    BB_IR_EMIT(U1, FPCmpClass32, const F32& value, const U32& op)
    BB_IR_EMIT(U1, FPOrdered, const F32F64& lhs, const F32F64& rhs)
    BB_IR_EMIT(U1, FPUnordered, const F32F64& lhs, const F32F64& rhs)
    BB_IR_EMIT(F32F64, FPMax, const F32F64& lhs, const F32F64& rhs)
    BB_IR_EMIT(F32F64, FPMin, const F32F64& lhs, const F32F64& rhs)
    BB_IR_EMIT(F32F64, FPMinTri, const F32F64& a, const F32F64& b, const F32F64& c)
    BB_IR_EMIT(F32F64, FPMaxTri, const F32F64& a, const F32F64& b, const F32F64& c)
    BB_IR_EMIT(F32F64, FPMedTri, const F32F64& a, const F32F64& b, const F32F64& c)

    BB_IR_EMIT(U32U64, IAdd, const U32U64& a, const U32U64& b)
    BB_IR_EMIT(Value, IAddCarry, const U32& a, const U32& b)
    BB_IR_EMIT(U32U64, ISub, const U32U64& a, const U32U64& b)
    BB_IR_EMIT(U32, IMulHi, const U32& a, const U32& b, bool is_signed = false)
    BB_IR_EMIT(U32U64, IMul, const U32U64& a, const U32U64& b)
    BB_IR_EMIT(U32, IDiv, const U32& a, const U32& b, bool is_signed = false)
    BB_IR_EMIT(U32, IMod, const U32& a, const U32& b, bool is_signed = false)
    BB_IR_EMIT(U32U64, INeg, const U32U64& value)
    BB_IR_EMIT(U32, IAbs, const U32& value)
    BB_IR_EMIT(U32U64, ShiftLeftLogical, const U32U64& base, const U32& shift)
    BB_IR_EMIT(U32U64, ShiftRightLogical, const U32U64& base, const U32& shift)
    BB_IR_EMIT(U32U64, ShiftRightArithmetic, const U32U64& base, const U32& shift)
    BB_IR_EMIT(U32U64, BitwiseAnd, const U32U64& a, const U32U64& b)
    BB_IR_EMIT(U32U64, BitwiseOr, const U32U64& a, const U32U64& b)
    BB_IR_EMIT(U32U64, BitwiseXor, const U32U64& a, const U32U64& b)
    BB_IR_EMIT(U32U64, BitFieldInsert, const U32U64& base, const U32U64& insert,
               const U32& offset, const U32& count)
    BB_IR_EMIT(U32, BitFieldExtract, const U32& base, const U32& offset, const U32& count,
               bool is_signed = false)
    BB_IR_EMIT(U32, BitReverse, const U32& value)
    BB_IR_EMIT(U32, BitCount, const U32U64& value)
    BB_IR_EMIT(U32U64, BitwiseNot, const U32U64& value)
    BB_IR_EMIT(U32, MaskedBitCount, const U32& value, const U32& addend, bool hi)

    BB_IR_EMIT(U32, FindSMsb, const U32& value)
    BB_IR_EMIT(U32, FindUMsb, const U32U64& value)
    BB_IR_EMIT(U32, FindILsb, const U32U64& value)
    BB_IR_EMIT(U32, SMin, const U32& a, const U32& b)
    BB_IR_EMIT(U32, UMin, const U32& a, const U32& b)
    BB_IR_EMIT(U32, IMin, const U32& a, const U32& b, bool is_signed)
    BB_IR_EMIT(U32, SMax, const U32& a, const U32& b)
    BB_IR_EMIT(U32, UMax, const U32& a, const U32& b)
    BB_IR_EMIT(U32, IMax, const U32& a, const U32& b, bool is_signed)
    BB_IR_EMIT(U32, SMinTri, const U32& a, const U32& b, const U32& c)
    BB_IR_EMIT(U32, UMinTri, const U32& a, const U32& b, const U32& c)
    BB_IR_EMIT(U32, IMinTri, const U32& a, const U32& b, const U32& c, bool is_signed)
    BB_IR_EMIT(U32, SMaxTri, const U32& a, const U32& b, const U32& c)
    BB_IR_EMIT(U32, UMaxTri, const U32& a, const U32& b, const U32& c)
    BB_IR_EMIT(U32, IMaxTri, const U32& a, const U32& b, const U32& c, bool is_signed)
    BB_IR_EMIT(U32, SMedTri, const U32& a, const U32& b, const U32& c)
    BB_IR_EMIT(U32, UMedTri, const U32& a, const U32& b, const U32& c)
    BB_IR_EMIT(U32, IMedTri, const U32& a, const U32& b, const U32& c, bool is_signed)
    BB_IR_EMIT(U32, SClamp, const U32& value, const U32& min, const U32& max)
    BB_IR_EMIT(U32, UClamp, const U32& value, const U32& min, const U32& max)

    BB_IR_EMIT(U1, ILessThan, const U32U64& lhs, const U32U64& rhs, bool is_signed)
    BB_IR_EMIT(U1, IEqual, const U32U64& lhs, const U32U64& rhs)
    BB_IR_EMIT(U1, ILessThanEqual, const U32U64& lhs, const U32U64& rhs, bool is_signed)
    BB_IR_EMIT(U1, IGreaterThan, const U32U64& lhs, const U32U64& rhs, bool is_signed)
    BB_IR_EMIT(U1, INotEqual, const U32U64& lhs, const U32U64& rhs)
    BB_IR_EMIT(U1, IGreaterThanEqual, const U32U64& lhs, const U32U64& rhs, bool is_signed)

    BB_IR_EMIT(U1, LogicalOr, const U1& a, const U1& b)
    BB_IR_EMIT(U1, LogicalAnd, const U1& a, const U1& b)
    BB_IR_EMIT(U1, LogicalXor, const U1& a, const U1& b)
    BB_IR_EMIT(U1, LogicalNot, const U1& value)

    BB_IR_EMIT(U32U64, ConvertFToS, size_t bitsize, const F32F64& value)
    BB_IR_EMIT(U32U64, ConvertFToU, size_t bitsize, const F32F64& value)
    BB_IR_EMIT(U32U64, ConvertFToI, size_t bitsize, bool is_signed, const F32F64& value)
    BB_IR_EMIT(F32F64, ConvertSToF, size_t dest_bitsize, size_t src_bitsize, const Value& value)
    BB_IR_EMIT(F32F64, ConvertUToF, size_t dest_bitsize, size_t src_bitsize, const Value& value)
    BB_IR_EMIT(F32F64, ConvertIToF, size_t dest_bitsize, size_t src_bitsize, bool is_signed,
               const Value& value)

    BB_IR_EMIT(U8U16U32U64, UConvert, size_t result_bitsize, const U8U16U32U64& value)
    BB_IR_EMIT(U8U16U32U64, SConvert, size_t result_bitsize, const U8U16U32U64& value)
    BB_IR_EMIT(F16F32F64, FPConvert, size_t result_bitsize, const F16F32F64& value)

    BB_IR_EMIT(Value, ImageAtomicIAdd, const Value& handle, const Value& coords,
               const Value& value, TextureInstInfo info)
    BB_IR_EMIT(Value, ImageAtomicSMin, const Value& handle, const Value& coords,
               const Value& value, TextureInstInfo info)
    BB_IR_EMIT(Value, ImageAtomicUMin, const Value& handle, const Value& coords,
               const Value& value, TextureInstInfo info)
    BB_IR_EMIT(Value, ImageAtomicIMin, const Value& handle, const Value& coords,
               const Value& value, bool is_signed, TextureInstInfo info)
    BB_IR_EMIT(Value, ImageAtomicSMax, const Value& handle, const Value& coords,
               const Value& value, TextureInstInfo info)
    BB_IR_EMIT(Value, ImageAtomicUMax, const Value& handle, const Value& coords,
               const Value& value, TextureInstInfo info)
    BB_IR_EMIT(Value, ImageAtomicFMax, const Value& handle, const Value& coords,
               const Value& value, TextureInstInfo info)
    BB_IR_EMIT(Value, ImageAtomicFMin, const Value& handle, const Value& coords,
               const Value& value, TextureInstInfo info)
    BB_IR_EMIT(Value, ImageAtomicIMax, const Value& handle, const Value& coords,
               const Value& value, bool is_signed, TextureInstInfo info)
    BB_IR_EMIT(Value, ImageAtomicInc, const Value& handle, const Value& coords,
               const Value& value, TextureInstInfo info)
    BB_IR_EMIT(Value, ImageAtomicDec, const Value& handle, const Value& coords,
               const Value& value, TextureInstInfo info)
    BB_IR_EMIT(Value, ImageAtomicAnd, const Value& handle, const Value& coords,
               const Value& value, TextureInstInfo info)
    BB_IR_EMIT(Value, ImageAtomicOr, const Value& handle, const Value& coords,
               const Value& value, TextureInstInfo info)
    BB_IR_EMIT(Value, ImageAtomicXor, const Value& handle, const Value& coords,
               const Value& value, TextureInstInfo info)
    BB_IR_EMIT(Value, ImageAtomicExchange, const Value& handle, const Value& coords,
               const Value& value, TextureInstInfo info)
    BB_IR_EMIT(Value, ImageAtomicCmpSwap, const Value& handle, const Value& coords,
               const Value& value, const Value& cmp_value, TextureInstInfo info)

    BB_IR_EMIT(Value, ImageHandle, const Value& tsharp_low, const Value& tsharp_high)

    BB_IR_EMIT(Value, ImageSampleRaw, const Value& resource, const Value& sampler,
               const Value& addr1, const Value& addr2, const Value& addr3, const Value& addr4,
               TextureInstInfo texture_info)

    BB_IR_EMIT(Value, ImageSampleImplicitLod, const Value& handle, const Value& body,
               const F32& bias, const Value& offset, TextureInstInfo info)

    BB_IR_EMIT(Value, ImageSampleExplicitLod, const Value& handle, const Value& body,
               const F32& lod, const Value& offset, TextureInstInfo info)

    BB_IR_EMIT(Value, ImageSampleDrefImplicitLod, const Value& handle, const Value& body,
               const F32& dref, const F32& bias, const Value& offset, TextureInstInfo info)

    BB_IR_EMIT(Value, ImageSampleDrefExplicitLod, const Value& resource, const Value& body,
               const F32& depth_ref, const F32& level, const Value& disp,
               TextureInstInfo texture_info)

    BB_IR_EMIT(Value, ImageQueryDimension, const Value& handle, const U32& lod,
               const U1& skip_mips, TextureInstInfo info)

    BB_IR_EMIT(Value, ImageQueryLod, const Value& handle, const Value& coords,
               TextureInstInfo info)
    BB_IR_EMIT(Value, ImageGather, const Value& handle, const Value& coords,
               const Value& offset, TextureInstInfo info)
    BB_IR_EMIT(Value, ImageGatherDref, const Value& handle, const Value& coords,
               const Value& offset, const F32& dref, TextureInstInfo info)
    BB_IR_EMIT(Value, ImageGradient, const Value& handle, const Value& coords,
               const Value& derivatives_dx, const Value& derivatives_dy, const Value& offset,
               const F32& lod_clamp, TextureInstInfo info)
    BB_IR_EMIT(Value, ImageRead, const Value& handle, const Value& coords, const U32& lod,
               const U32& multisampling, TextureInstInfo info)
    BB_IR_EMIT_VOID(ImageWrite, const Value& handle, const Value& coords, const U32& lod,
                    const U32& multisampling, const Value& color, TextureInstInfo info)

    BB_IR_EMIT(F32, CubeFaceIndex, const Value& cube_coords)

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
        Flags(T payload_) : payload{payload_} {}
        T payload;
    };

    template <typename T = Value, typename... Operands>
    T Inst(Opcode opcode, Operands... operands) {
        const auto it = block->PrependNewInst(insertion_point, opcode, {Value{operands}...});
        return T{Value{&*it}};
    }

    template <typename T = Value, typename FlagType, typename... Operands>
    T Inst(Opcode opcode, Flags<FlagType> flags, Operands... operands) {
        u64 raw = 0;
        std::memcpy(&raw, &flags.payload, sizeof(flags.payload));
        const auto it =
            block->PrependNewInst(insertion_point, opcode, {Value{operands}...}, u32(raw));
        return T{Value{&*it}};
    }

    /// The 32-bit or the 64-bit operation, by the operand type.
    template <typename T32, typename T64, typename... Operands>
    Value By32Or64(Type type, Opcode op32, Opcode op64, const Operands&... operands);

    Block* block;
    IR::Block::iterator insertion_point;
};

} // namespace Shader::IR
