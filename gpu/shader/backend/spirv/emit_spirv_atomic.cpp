// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Atomics on LDS, buffers and images (device scope, relaxed). Buffers reached through the page
// table (BB_LAYER_MEMORY) get their pointer from it, out of range accesses hitting a trash area
// with a zero result. Float min/max without host support compare the bits as integers by sign.
#include <bit>
#include <cstddef>

#include "shader/backend/spirv/emit_spirv_instructions.h"
#include "shader/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {

namespace {

using PointerSize = EmitContext::PointerSize;
using PointerType = EmitContext::PointerType;
using AtomicIncDecOp = Id (Sirit::Module::*)(Id, Id, Id, Id);
using AtomicOp = Id (Sirit::Module::*)(Id, Id, Id, Id, Id);
using AtomicCmpSwapOp = Id (Sirit::Module::*)(Id, Id, Id, Id, Id, Id, Id);

/// Device scope, no ordering.
std::pair<Id, Id> AtomicArgs(EmitContext& bine_ctx) {
    const Id bine_scope{bine_ctx.ConstU32(static_cast<u32>(spv::Scope::Device))};
    const Id bine_semantics{bine_ctx.u32_zero_value};
    return {bine_scope, bine_semantics};
}

/// The LDS element of 2^shift bytes at byte `offset`.
Id SharedPointer(EmitContext& bine_ctx, Id bine_offset, bool bine_is64) {
    const Id bine_shiftId{bine_ctx.ConstU32(bine_is64 ? 3U : 2U)};
    const Id bine_index{bine_ctx.OpShiftRightLogical(bine_ctx.U32[1], bine_offset, bine_shiftId)};
    return bine_is64 ? bine_ctx.EmitSharedMemoryAccess(bine_ctx.shared_u64, bine_ctx.shared_memory_u64, bine_index)
                 : bine_ctx.EmitSharedMemoryAccess(bine_ctx.shared_u32, bine_ctx.shared_memory_u32, bine_index);
}

Id SharedAtomic(EmitContext& bine_ctx, Id bine_offset, Id bine_value, bool bine_is64, AtomicOp bine_op) {
    const Id bine_pointer{SharedPointer(bine_ctx, bine_offset, bine_is64)};
    const auto [scope, semantics]{AtomicArgs(bine_ctx)};
    return (bine_ctx.*bine_op)(bine_is64 ? bine_ctx.U64 : bine_ctx.U32[1], bine_pointer, scope, semantics, bine_value);
}

Id SharedAtomicIncDec(EmitContext& bine_ctx, Id bine_offset, bool bine_is64, AtomicIncDecOp bine_op) {
    const Id bine_pointer{SharedPointer(bine_ctx, bine_offset, bine_is64)};
    const auto [scope, semantics]{AtomicArgs(bine_ctx)};
    return (bine_ctx.*bine_op)(bine_is64 ? bine_ctx.U64 : bine_ctx.U32[1], bine_pointer, scope, semantics);
}

Id SharedAtomicCmpSwap(EmitContext& bine_ctx, Id bine_offset, Id bine_value, Id bine_cmpValue, bool bine_is64) {
    const Id bine_pointer{SharedPointer(bine_ctx, bine_offset, bine_is64)};
    const auto [scope, semantics]{AtomicArgs(bine_ctx)};
    return bine_ctx.OpAtomicCompareExchange(bine_is64 ? bine_ctx.U64 : bine_ctx.U32[1], bine_pointer, scope, semantics,
                                       semantics, bine_value, bine_cmpValue);
}

/// A buffer atomic's pointer (and, for paged buffers, whether it is in range).
struct AtomicTarget {
    Id pointer;
    Id guard; ///< invalid for bound buffers
};

AtomicTarget BufferPointer(EmitContext& bine_ctx, const EmitContext::BufferDefinition& bine_buffer,
                           PointerType bine_alias, PointerSize bine_size, Id bine_address, u32 bine_bytes, Id bine_type) {
    if (const Id bine_offset = bine_buffer.Offset(bine_size); Sirit::ValidId(bine_offset)) {
        bine_address = bine_ctx.OpIAdd(bine_ctx.U32[1], bine_address, bine_offset);
    }
    if (bine_buffer.paged) {
        const Id bine_byteOffset = bine_ctx.OpShiftLeftLogical(
            bine_ctx.U32[1], bine_address, bine_ctx.ConstU32(u32(std::countr_zero(bine_bytes))));
        const auto bine_access = bine_ctx.PagedPointer(bine_buffer, bine_byteOffset, bine_bytes, bine_type);
        return {bine_access.pointer, bine_access.guard};
    }
    const auto [id, pointer_type] = bine_buffer.Alias(bine_alias);
    return {bine_ctx.OpAccessChain(pointer_type, id, bine_ctx.u32_zero_value, bine_address), Id{}};
}

Id Guarded(EmitContext& bine_ctx, const AtomicTarget& bine_target, Id bine_type, Id bine_result, Id bine_zero) {
    return Sirit::ValidId(bine_target.guard) ? bine_ctx.OpSelect(bine_type, bine_target.guard, bine_result, bine_zero) : bine_result;
}

template <bool is_float = false>
Id BufferAtomicU32(EmitContext& bine_ctx, u32 bine_handle, Id bine_address, Id bine_value, AtomicOp bine_op) {
    const Id bine_type = is_float ? bine_ctx.F32[1] : bine_ctx.U32[1];
    const auto bine_target =
        BufferPointer(bine_ctx, bine_ctx.buffers[bine_handle], is_float ? PointerType::F32 : PointerType::U32,
                      PointerSize::B32, bine_address, 4, bine_type);
    const auto [scope, semantics]{AtomicArgs(bine_ctx)};
    return Guarded(bine_ctx, bine_target, bine_type, (bine_ctx.*bine_op)(bine_type, bine_target.pointer, scope, semantics, bine_value),
                   is_float ? bine_ctx.f32_zero_value : bine_ctx.u32_zero_value);
}

Id BufferAtomicU32IncDec(EmitContext& bine_ctx, u32 bine_handle, Id bine_address, AtomicIncDecOp bine_op) {
    const auto bine_target = BufferPointer(bine_ctx, bine_ctx.buffers[bine_handle], PointerType::U32,
                                      PointerSize::B32, bine_address, 4, bine_ctx.U32[1]);
    const auto [scope, semantics]{AtomicArgs(bine_ctx)};
    return Guarded(bine_ctx, bine_target, bine_ctx.U32[1], (bine_ctx.*bine_op)(bine_ctx.U32[1], bine_target.pointer, scope, semantics),
                   bine_ctx.u32_zero_value);
}

Id BufferAtomicU32CmpSwap(EmitContext& bine_ctx, u32 bine_handle, Id bine_address, Id bine_value, Id bine_cmpValue) {
    const auto bine_target = BufferPointer(bine_ctx, bine_ctx.buffers[bine_handle], PointerType::U32,
                                      PointerSize::B32, bine_address, 4, bine_ctx.U32[1]);
    const auto [scope, semantics]{AtomicArgs(bine_ctx)};
    return Guarded(bine_ctx, bine_target, bine_ctx.U32[1],
                   bine_ctx.OpAtomicCompareExchange(bine_ctx.U32[1], bine_target.pointer, scope, semantics,
                                               semantics, bine_value, bine_cmpValue),
                   bine_ctx.u32_zero_value);
}

Id BufferAtomicU64(EmitContext& bine_ctx, u32 bine_handle, Id bine_address, Id bine_value, AtomicOp bine_op) {
    const auto bine_target = BufferPointer(bine_ctx, bine_ctx.buffers[bine_handle], PointerType::U64,
                                      PointerSize::B64, bine_address, 8, bine_ctx.U64);
    const auto [scope, semantics]{AtomicArgs(bine_ctx)};
    return Guarded(bine_ctx, bine_target, bine_ctx.U64, (bine_ctx.*bine_op)(bine_ctx.U64, bine_target.pointer, scope, semantics, bine_value),
                   bine_ctx.u64_zero_value);
}

Id ImageTexel(EmitContext& bine_ctx, u32 bine_handle, Id bine_coords, Id bine_pointerType) {
    const auto& bine_texture = bine_ctx.images[bine_handle & 0xFFFF];
    return bine_ctx.OpImageTexelPointer(bine_pointerType, bine_texture.id, bine_coords, bine_ctx.ConstU32(0U));
}

Id ImageAtomic(EmitContext& bine_ctx, u32 bine_handle, Id bine_coords, Id bine_value, bool bine_isFloat, AtomicOp bine_op) {
    const Id bine_pointer{ImageTexel(bine_ctx, bine_handle, bine_coords, bine_isFloat ? bine_ctx.image_f32 : bine_ctx.image_u32)};
    const auto [scope, semantics]{AtomicArgs(bine_ctx)};
    return (bine_ctx.*bine_op)(bine_isFloat ? bine_ctx.F32[1] : bine_ctx.U32[1], bine_pointer, scope, semantics, bine_value);
}

/// The sign bit of a float's bits.
Id IsNegative(EmitContext& bine_ctx, Id bine_bits) {
    return bine_ctx.OpINotEqual(
        bine_ctx.U1[1], bine_ctx.OpBitFieldUExtract(bine_ctx.U32[1], bine_bits, bine_ctx.ConstU32(31u), bine_ctx.ConstU32(1u)),
        bine_ctx.u32_zero_value);
}

} // namespace

// LDS

#define SHARED_ATOMIC(name, op)                                                                    \
    Id EmitSharedAtomic##name##32(EmitContext& ctx, Id offset, Id value) {                         \
        return SharedAtomic(ctx, offset, value, false, &Sirit::Module::op);                        \
    }                                                                                              \
    Id EmitSharedAtomic##name##64(EmitContext& ctx, Id offset, Id value) {                         \
        return SharedAtomic(ctx, offset, value, true, &Sirit::Module::op);                         \
    }

SHARED_ATOMIC(IAdd, OpAtomicIAdd)
SHARED_ATOMIC(ISub, OpAtomicISub)
SHARED_ATOMIC(UMax, OpAtomicUMax)
SHARED_ATOMIC(SMax, OpAtomicSMax)
SHARED_ATOMIC(UMin, OpAtomicUMin)
SHARED_ATOMIC(SMin, OpAtomicSMin)
SHARED_ATOMIC(And, OpAtomicAnd)
SHARED_ATOMIC(Or, OpAtomicOr)
SHARED_ATOMIC(Xor, OpAtomicXor)

#undef SHARED_ATOMIC

Id EmitSharedAtomicCmpSwap32(EmitContext& bine_ctx, Id bine_offset, Id bine_value, Id bine_cmpValue) {
    return SharedAtomicCmpSwap(bine_ctx, bine_offset, bine_value, bine_cmpValue, false);
}

Id EmitSharedAtomicCmpSwap64(EmitContext& bine_ctx, Id bine_offset, Id bine_value, Id bine_cmpValue) {
    return SharedAtomicCmpSwap(bine_ctx, bine_offset, bine_value, bine_cmpValue, true);
}

Id EmitSharedAtomicInc32(EmitContext& bine_ctx, Id bine_offset) {
    return SharedAtomicIncDec(bine_ctx, bine_offset, false, &Sirit::Module::OpAtomicIIncrement);
}

Id EmitSharedAtomicInc64(EmitContext& bine_ctx, Id bine_offset) {
    return SharedAtomicIncDec(bine_ctx, bine_offset, true, &Sirit::Module::OpAtomicIIncrement);
}

Id EmitSharedAtomicDec32(EmitContext& bine_ctx, Id bine_offset) {
    return SharedAtomicIncDec(bine_ctx, bine_offset, false, &Sirit::Module::OpAtomicIDecrement);
}

Id EmitSharedAtomicDec64(EmitContext& bine_ctx, Id bine_offset) {
    return SharedAtomicIncDec(bine_ctx, bine_offset, true, &Sirit::Module::OpAtomicIDecrement);
}

// Buffers

#define BUFFER_ATOMIC(name, width, impl, op)                                                       \
    Id EmitBufferAtomic##name##width(EmitContext& ctx, IR::Inst*, u32 handle, Id address,          \
                                     Id value) {                                                   \
        return impl(ctx, handle, address, value, &Sirit::Module::op);                              \
    }

BUFFER_ATOMIC(IAdd, 32, BufferAtomicU32, OpAtomicIAdd)
BUFFER_ATOMIC(IAdd, 64, BufferAtomicU64, OpAtomicIAdd)
BUFFER_ATOMIC(ISub, 32, BufferAtomicU32, OpAtomicISub)
BUFFER_ATOMIC(SMin, 32, BufferAtomicU32, OpAtomicSMin)
BUFFER_ATOMIC(SMin, 64, BufferAtomicU64, OpAtomicSMin)
BUFFER_ATOMIC(UMin, 32, BufferAtomicU32, OpAtomicUMin)
BUFFER_ATOMIC(UMin, 64, BufferAtomicU64, OpAtomicUMin)
BUFFER_ATOMIC(SMax, 32, BufferAtomicU32, OpAtomicSMax)
BUFFER_ATOMIC(SMax, 64, BufferAtomicU64, OpAtomicSMax)
BUFFER_ATOMIC(UMax, 32, BufferAtomicU32, OpAtomicUMax)
BUFFER_ATOMIC(UMax, 64, BufferAtomicU64, OpAtomicUMax)
BUFFER_ATOMIC(And, 32, BufferAtomicU32, OpAtomicAnd)
BUFFER_ATOMIC(Or, 32, BufferAtomicU32, OpAtomicOr)
BUFFER_ATOMIC(Xor, 32, BufferAtomicU32, OpAtomicXor)
BUFFER_ATOMIC(Swap, 32, BufferAtomicU32, OpAtomicExchange)

#undef BUFFER_ATOMIC

Id EmitBufferAtomicInc32(EmitContext& bine_ctx, IR::Inst*, u32 bine_handle, Id bine_address) {
    return BufferAtomicU32IncDec(bine_ctx, bine_handle, bine_address, &Sirit::Module::OpAtomicIIncrement);
}

Id EmitBufferAtomicDec32(EmitContext& bine_ctx, IR::Inst*, u32 bine_handle, Id bine_address) {
    return BufferAtomicU32IncDec(bine_ctx, bine_handle, bine_address, &Sirit::Module::OpAtomicIDecrement);
}

Id EmitBufferAtomicCmpSwap32(EmitContext& bine_ctx, IR::Inst*, u32 bine_handle, Id bine_address, Id bine_value,
                             Id bine_cmpValue) {
    return BufferAtomicU32CmpSwap(bine_ctx, bine_handle, bine_address, bine_value, bine_cmpValue);
}

Id EmitBufferAtomicFCmpSwap32(EmitContext& bine_ctx, IR::Inst*, u32 bine_handle, Id bine_address, Id bine_value,
                              Id bine_cmpValue) {
    const auto bine_u32Value = bine_ctx.OpBitcast(bine_ctx.U32[1], bine_value);
    const auto bine_u32Cmp = bine_ctx.OpBitcast(bine_ctx.U32[1], bine_cmpValue);
    const auto bine_result = BufferAtomicU32CmpSwap(bine_ctx, bine_handle, bine_address, bine_u32Value, bine_u32Cmp);
    return bine_ctx.OpBitcast(bine_ctx.F32[1], bine_result);
}

// Float min/max without host support, on the bits: non-negative floats order like signed
// integers, negative ones in reverse like unsigned ones. (Both atomics are issued.)

Id EmitBufferAtomicFMin32(EmitContext& bine_ctx, IR::Inst* bine_inst, u32 bine_handle, Id bine_address, Id bine_value) {
    if (bine_ctx.profile.supports_buffer_fp32_atomic_min_max) {
        return BufferAtomicU32<true>(bine_ctx, bine_handle, bine_address, bine_value, &Sirit::Module::OpAtomicFMin);
    }
    const auto bine_u32Value = bine_ctx.OpBitcast(bine_ctx.U32[1], bine_value);
    const auto bine_negative = IsNegative(bine_ctx, bine_u32Value);
    return bine_ctx.OpSelect(
        bine_ctx.F32[1], bine_negative,
        EmitBitCastF32U32(bine_ctx, EmitBufferAtomicUMax32(bine_ctx, bine_inst, bine_handle, bine_address, bine_u32Value)),
        EmitBitCastF32U32(bine_ctx, EmitBufferAtomicSMin32(bine_ctx, bine_inst, bine_handle, bine_address, bine_u32Value)));
}

Id EmitBufferAtomicFMax32(EmitContext& bine_ctx, IR::Inst* bine_inst, u32 bine_handle, Id bine_address, Id bine_value) {
    if (bine_ctx.profile.supports_buffer_fp32_atomic_min_max) {
        return BufferAtomicU32<true>(bine_ctx, bine_handle, bine_address, bine_value, &Sirit::Module::OpAtomicFMax);
    }
    const auto bine_u32Value = bine_ctx.OpBitcast(bine_ctx.U32[1], bine_value);
    const auto bine_negative = IsNegative(bine_ctx, bine_u32Value);
    return bine_ctx.OpSelect(
        bine_ctx.F32[1], bine_negative,
        EmitBitCastF32U32(bine_ctx, EmitBufferAtomicUMin32(bine_ctx, bine_inst, bine_handle, bine_address, bine_u32Value)),
        EmitBitCastF32U32(bine_ctx, EmitBufferAtomicSMax32(bine_ctx, bine_inst, bine_handle, bine_address, bine_u32Value)));
}

// Images

#define IMAGE_ATOMIC(name, op)                                                                     \
    Id EmitImageAtomic##name##32(EmitContext& ctx, IR::Inst*, u32 handle, Id coords, Id value) {   \
        return ImageAtomic(ctx, handle, coords, value, false, &Sirit::Module::op);                 \
    }

IMAGE_ATOMIC(IAdd, OpAtomicIAdd)
IMAGE_ATOMIC(SMin, OpAtomicSMin)
IMAGE_ATOMIC(UMin, OpAtomicUMin)
IMAGE_ATOMIC(SMax, OpAtomicSMax)
IMAGE_ATOMIC(UMax, OpAtomicUMax)
IMAGE_ATOMIC(And, OpAtomicAnd)
IMAGE_ATOMIC(Or, OpAtomicOr)
IMAGE_ATOMIC(Xor, OpAtomicXor)
IMAGE_ATOMIC(Exchange, OpAtomicExchange)

#undef IMAGE_ATOMIC

Id EmitImageAtomicCmpSwap32(EmitContext& bine_ctx, IR::Inst*, u32 bine_handle, Id bine_coords, Id bine_value,
                            Id bine_cmpValue) {
    const Id bine_pointer{ImageTexel(bine_ctx, bine_handle, bine_coords, bine_ctx.image_u32)};
    const auto [scope, semantics]{AtomicArgs(bine_ctx)};
    return bine_ctx.OpAtomicCompareExchange(bine_ctx.U32[1], bine_pointer, scope, semantics, semantics, bine_value,
                                       bine_cmpValue);
}

Id EmitImageAtomicFMax32(EmitContext& bine_ctx, IR::Inst* bine_inst, u32 bine_handle, Id bine_coords, Id bine_value) {
    if (bine_ctx.profile.supports_image_fp32_atomic_min_max) {
        return ImageAtomic(bine_ctx, bine_handle, bine_coords, bine_value, true, &Sirit::Module::OpAtomicFMax);
    }
    const auto bine_u32Value = bine_ctx.OpBitcast(bine_ctx.U32[1], bine_value);
    const auto bine_negative = IsNegative(bine_ctx, bine_u32Value);
    return bine_ctx.OpSelect(
        bine_ctx.F32[1], bine_negative,
        EmitBitCastF32U32(bine_ctx, EmitImageAtomicUMin32(bine_ctx, bine_inst, bine_handle, bine_coords, bine_u32Value)),
        EmitBitCastF32U32(bine_ctx, EmitImageAtomicSMax32(bine_ctx, bine_inst, bine_handle, bine_coords, bine_u32Value)));
}

Id EmitImageAtomicFMin32(EmitContext& bine_ctx, IR::Inst* bine_inst, u32 bine_handle, Id bine_coords, Id bine_value) {
    if (bine_ctx.profile.supports_image_fp32_atomic_min_max) {
        return ImageAtomic(bine_ctx, bine_handle, bine_coords, bine_value, true, &Sirit::Module::OpAtomicFMin);
    }
    const auto bine_u32Value = bine_ctx.OpBitcast(bine_ctx.U32[1], bine_value);
    const auto bine_negative = IsNegative(bine_ctx, bine_u32Value);
    return bine_ctx.OpSelect(
        bine_ctx.F32[1], bine_negative,
        EmitBitCastF32U32(bine_ctx, EmitImageAtomicUMax32(bine_ctx, bine_inst, bine_handle, bine_coords, bine_u32Value)),
        EmitBitCastF32U32(bine_ctx, EmitImageAtomicSMin32(bine_ctx, bine_inst, bine_handle, bine_coords, bine_u32Value)));
}

Id EmitImageAtomicInc32(EmitContext&, IR::Inst*, u32, Id, Id) {
    UNREACHABLE_MSG("image atomic inc32");
}

Id EmitImageAtomicDec32(EmitContext&, IR::Inst*, u32, Id, Id) {
    UNREACHABLE_MSG("image atomic dec32");
}

/// (GDS counters are lowered to buffer atomics by the resource patching.)
Id EmitDataAppend(EmitContext& bine_ctx, Id bine_gdsDwOffset, Id bine_exec) {
    UNREACHABLE_MSG("SPIR-V Instruction");
}

Id EmitDataConsume(EmitContext& bine_ctx, Id bine_gdsDwOffset, Id bine_exec) {
    UNREACHABLE_MSG("SPIR-V Instruction");
}

} // namespace Shader::Backend::SPIRV
