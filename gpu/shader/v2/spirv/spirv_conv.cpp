// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Platform-neutral sub-dword buffer access, execution guards, and format conversions.
#include "shader/v2/spirv/spirv_builder.h"

namespace GcnV2::Spirv {

Sirit::Id Builder::LoadSubDword(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                Sirit::Id byte_address, u32 bytes) {
    if (bytes >= 4) {
        return LoadWord(inst, mem, byte_address);
    }
    if (const u32 slot = MemSlot(inst); UsesTableBuffer(slot)) {
        return LoadTableSubDword(slot, byte_address, bytes);
    }
    const Sirit::Id aligned = module_.OpBitwiseAnd(T(Basic::U32), byte_address, ConstU32(~3u));
    const Sirit::Id word = LoadWord(inst, mem, aligned);
    const Sirit::Id shift = module_.OpIMul(
        T(Basic::U32),
        module_.OpBitwiseAnd(T(Basic::U32), byte_address, ConstU32(3u)), ConstU32(8));
    const u32 mask = bytes == 1 ? 0xFFu : 0xFFFFu;
    return module_.OpBitwiseAnd(
        T(Basic::U32), module_.OpShiftRightLogical(T(Basic::U32), word, shift), ConstU32(mask));
}

bool Builder::BeginExecGuard(const Ir::Inst& inst, const Ir::MemInfo& mem, Sirit::Id& merge,
                             Sirit::Id* body_out, Sirit::Id* from_out) {
    return BeginStoreGuard(inst, mem, {}, merge, body_out, from_out);
}

bool Builder::BeginStoreGuard(const Ir::Inst& inst, const Ir::MemInfo& mem, Sirit::Id extra_cond,
                              Sirit::Id& merge, Sirit::Id* body_out, Sirit::Id* from_out) {
    merge = {};
    if (from_out != nullptr) {
        *from_out = {};
    }
    const bool has_exec = mem.exec_arg != Ir::NoArg;
    const bool has_extra = extra_cond.value != 0;
    if (!has_exec && !has_extra) {
        return true;
    }
    const auto args = program_.Args(inst);
    if (has_exec && mem.exec_arg >= args.size()) {
        return Fail("exec_mask", "buffer store without an EXEC operand");
    }
    if (current_block_ == Ir::NoBlock) {
        return Fail("exec_mask", "divergent store outside a block");
    }
    const Ir::Block& block = program_.blocks[current_block_];
    if (!state_machine_ && IsLoopHeader(block.cfg_block) &&
        controls_[block.cfg_block].loop_body_label.value == 0) {
        if (has_exec) {
            return Fail("exec_mask", "divergent store in a loop header");
        }
        return Fail("table_loop_store", "table store in a loop header");
    }
    Sirit::Id cond = extra_cond;
    if (has_exec) {
        const Sirit::Id active = LaneBit(args[mem.exec_arg]);
        cond = has_extra ? module_.OpLogicalAnd(T(Basic::Bool), active, extra_cond) : active;
    }
    if (from_out != nullptr) {
        *from_out = block_exit_labels_[current_block_].value != 0
                        ? block_exit_labels_[current_block_]
                        : CfgLabel(block.cfg_block);
    }
    const Sirit::Id body{module_.OpLabel()};
    if (body_out != nullptr) {
        *body_out = body;
    }
    merge = module_.OpLabel();
    module_.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
    module_.OpBranchConditional(cond, body, merge);
    AddLabel(body);
    block_exit_labels_[current_block_] = body;
    return true;
}

void Builder::EndExecGuard(Sirit::Id merge) {
    if (merge.value != 0) {
        module_.OpBranch(merge);
        AddLabel(merge);
        if (current_block_ != Ir::NoBlock) {
            block_exit_labels_[current_block_] = merge;
        }
    }
}

Sirit::Id Builder::EndExecGuardValue(Sirit::Id merge, Sirit::Id body, Sirit::Id from,
                                     Sirit::Id value) {
    if (merge.value == 0) {
        return value;
    }
    module_.OpBranch(merge);
    AddLabel(merge);
    if (current_block_ != Ir::NoBlock) {
        block_exit_labels_[current_block_] = merge;
    }
    return module_.OpPhi(T(Basic::U32), value, body, ConstU32(0), from);
}

bool Builder::StoreBufferDword(const Ir::Inst& inst, const Ir::MemInfo& mem,
                               Sirit::Id byte_address, Sirit::Id value) {
    if (const u32 slot = MemSlot(inst); UsesTableBuffer(slot)) {
        Sirit::Id in_range{};
        const Sirit::Id pointer =
            TableRangePointer(slot, byte_address, 4u, T(Basic::U32), in_range);
        if (pointer.value == 0) {
            return false;
        }
        Sirit::Id merge{};
        if (!BeginStoreGuard(inst, mem, in_range, merge)) {
            return false;
        }
        module_.OpStore(pointer, AsU32(value), spv::MemoryAccessMask::Aligned, 4u);
        EndExecGuard(merge);
        return true;
    }
    Sirit::Id merge{};
    if (!BeginExecGuard(inst, mem, merge)) {
        return false;
    }
    if (const u32 slot = MemSlot(inst);
        slot != Core::NoResourceSlot && PagedSlot(slot) && custom_emitter_ != nullptr) {
        bool handled = false;
        if (!custom_emitter_->TryEmitPagedBufferStore(*this, slot, byte_address, AsU32(value),
                                                      handled)) {
            return false;
        }
        if (handled) {
            EndExecGuard(merge);
            return true;
        }
    }
    const Sirit::Id buffer = BufferForMem(inst, mem);
    const Sirit::Id index =
        module_.OpShiftRightLogical(T(Basic::U32), byte_address, ConstU32(2));
    const Sirit::Id pointer = module_.OpAccessChain(
        Ptr(spv::StorageClass::StorageBuffer, T(Basic::U32)), buffer, ConstU32(0), index);
    module_.OpStore(pointer, AsU32(value));
    EndExecGuard(merge);
    return true;
}

bool Builder::StoreSubDword(const Ir::Inst& inst, const Ir::MemInfo& mem,
                            Sirit::Id byte_address, u32 bytes, Sirit::Id value) {
    if (bytes >= 4) {
        return StoreBufferDword(inst, mem, byte_address, value);
    }
    if (const u32 slot = MemSlot(inst); UsesTableBuffer(slot)) {
        const Sirit::Id element = T(bytes == 1 ? Basic::U8 : Basic::U16);
        module_.AddCapability(bytes == 1 ? spv::Capability::StorageBuffer8BitAccess
                                         : spv::Capability::StorageBuffer16BitAccess);
        module_.AddExtension(bytes == 1 ? "SPV_KHR_8bit_storage" : "SPV_KHR_16bit_storage");
        Sirit::Id in_range{};
        const Sirit::Id pointer =
            TableRangePointer(slot, byte_address, bytes, element, in_range);
        if (pointer.value == 0) {
            return false;
        }
        Sirit::Id merge{};
        if (!BeginStoreGuard(inst, mem, in_range, merge)) {
            return false;
        }
        module_.OpStore(pointer, module_.OpUConvert(element, AsU32(value)),
                        spv::MemoryAccessMask::Aligned, bytes);
        EndExecGuard(merge);
        return true;
    }
    Sirit::Id merge{};
    if (!BeginExecGuard(inst, mem, merge)) {
        return false;
    }
    const Sirit::Id buffer = BufferForMemElements(inst, mem, bytes);
    const Sirit::Id element = T(bytes == 1 ? Basic::U8 : Basic::U16);
    const Sirit::Id index =
        bytes == 1 ? byte_address
                   : module_.OpShiftRightLogical(T(Basic::U32), byte_address, ConstU32(1));
    const Sirit::Id pointer =
        module_.OpAccessChain(Ptr(spv::StorageClass::StorageBuffer, element), buffer,
                              ConstU32(0), index);
    module_.OpStore(pointer, module_.OpUConvert(element, AsU32(value)));
    EndExecGuard(merge);
    return true;
}

Sirit::Id Builder::ReadComponentConversion(Sirit::Id value, Core::NumberConversion conversion) {
    switch (conversion) {
    case Core::NumberConversion::None:
        return value;
    case Core::NumberConversion::UintToUscaled:
        return NoteType(module_.OpConvertUToF(T(Basic::F32), AsU32(value)), T(Basic::F32));
    case Core::NumberConversion::SintToSscaled:
        return NoteType(module_.OpConvertSToF(T(Basic::F32), AsI32(value)), T(Basic::F32));
    case Core::NumberConversion::UnormToUbnorm:
        return NoteType(
            module_.OpFSub(T(Basic::F32),
                           module_.OpFMul(T(Basic::F32), AsF32(value), ConstF32(2.0f)),
                           ConstF32(1.0f)),
            T(Basic::F32));
    case Core::NumberConversion::Sint8ToSnormNz:
    case Core::NumberConversion::Sint16ToSnormNz: {
        const float inv_max =
            conversion == Core::NumberConversion::Sint8ToSnormNz ? (1.0f / 255.0f)
                                                                 : (1.0f / 65535.0f);
        const Sirit::Id odd = module_.OpIAdd(
            T(Basic::U32),
            module_.OpIMul(T(Basic::U32), AsU32(value), ConstU32(2)), ConstU32(1));
        const Sirit::Id numerator =
            module_.OpConvertSToF(T(Basic::F32), AsI32(odd));
        return NoteType(module_.OpFMul(T(Basic::F32), numerator, ConstF32(inv_max)),
                        T(Basic::F32));
    }
    case Core::NumberConversion::Uint32ToUnorm: {
        const Sirit::Id as_float = module_.OpConvertUToF(T(Basic::F32), AsU32(value));
        return NoteType(
            module_.OpFMul(T(Basic::F32), as_float, ConstF32(1.0f / 4294967295.0f)),
            T(Basic::F32));
    }
    case Core::NumberConversion::SrgbToNorm:
        break;
    }
    Fail("buffer_form", "number conversion " + std::to_string(u32(conversion)));
    return ConstF32(0.0f);
}

Sirit::Id Builder::WriteComponentConversion(Sirit::Id value, Core::NumberConversion conversion) {
    switch (conversion) {
    case Core::NumberConversion::None:
        return value;
    case Core::NumberConversion::UintToUscaled:
        return AsF32(NoteType(module_.OpConvertFToU(T(Basic::U32), AsF32(value)),
                              T(Basic::U32)));
    case Core::NumberConversion::SintToSscaled:
        return AsF32(NoteType(module_.OpConvertFToS(T(Basic::U32), AsF32(value)),
                              T(Basic::U32)));
    case Core::NumberConversion::UnormToUbnorm:
        return NoteType(
            module_.OpFMul(
                T(Basic::F32),
                module_.OpFAdd(T(Basic::F32), AsF32(value), ConstF32(1.0f)), ConstF32(0.5f)),
            T(Basic::F32));
    case Core::NumberConversion::Sint8ToSnormNz:
    case Core::NumberConversion::Sint16ToSnormNz: {
        const float max_value =
            conversion == Core::NumberConversion::Sint8ToSnormNz ? 255.0f : 65535.0f;
        const Sirit::Id clamped = module_.OpFClamp(T(Basic::F32), AsF32(value), ConstF32(-1.0f),
                                                   ConstF32(1.0f));
        const Sirit::Id scaled =
            module_.OpFMul(T(Basic::F32), clamped, ConstF32(max_value));
        const Sirit::Id shifted = module_.OpFSub(T(Basic::F32), scaled, ConstF32(1.0f));
        return AsF32(NoteType(
            module_.OpConvertFToS(T(Basic::U32),
                                  module_.OpFMul(T(Basic::F32), shifted, ConstF32(0.5f))),
            T(Basic::U32)));
    }
    case Core::NumberConversion::Uint32ToUnorm: {
        const Sirit::Id clamped = module_.OpFClamp(T(Basic::F32), AsF32(value), ConstF32(0.0f),
                                                   ConstF32(1.0f));
        const Sirit::Id scaled =
            module_.OpFMul(T(Basic::F32), clamped, ConstF32(4294967295.0f));
        return AsF32(NoteType(module_.OpConvertFToU(T(Basic::U32), scaled), T(Basic::U32)));
    }
    case Core::NumberConversion::SrgbToNorm:
        break;
    }
    Fail("buffer_form", "number conversion " + std::to_string(u32(conversion)));
    return ConstF32(0.0f);
}

Sirit::Id Builder::UfloatToF32(u32 mantissa_bits, Sirit::Id bits) {
    const Sirit::Id exponent = module_.OpBitFieldUExtract(
        T(Basic::U32), bits, ConstU32(mantissa_bits), ConstU32(5));
    const Sirit::Id mantissa =
        module_.OpBitFieldUExtract(T(Basic::U32), bits, ConstU32(0), ConstU32(mantissa_bits));
    const Sirit::Id mantissa_f = module_.OpConvertUToF(T(Basic::F32), mantissa);
    const Sirit::Id nonzero = module_.OpINotEqual(T(Basic::Bool), mantissa, ConstU32(0));
    const Sirit::Id a = NoteType(
        module_.OpSelect(T(Basic::F32), nonzero,
                         module_.OpFMul(T(Basic::F32),
                                        ConstF32(1.0f / float(1u << (14 + mantissa_bits))),
                                        mantissa_f),
                         ConstF32(0.0f)),
        T(Basic::F32));
    const Sirit::Id b = AsF32(NoteType(
        module_.OpBitwiseOr(T(Basic::U32), mantissa, ConstU32(0x7F800000u)), T(Basic::U32)));
    const Sirit::Id exponent_c = module_.OpISub(T(Basic::U32), exponent, ConstU32(15));
    const Sirit::Id scale_a = module_.OpFDiv(
        T(Basic::F32), ConstF32(1.0f),
        module_.OpConvertUToF(
            T(Basic::F32),
            module_.OpShiftLeftLogical(T(Basic::U32), ConstU32(1),
                                       module_.OpSNegate(T(Basic::U32), exponent_c))));
    const Sirit::Id scale_b = module_.OpConvertUToF(
        T(Basic::F32),
        module_.OpShiftLeftLogical(T(Basic::U32), ConstU32(1), exponent_c));
    const Sirit::Id negative = module_.OpSLessThan(T(Basic::Bool), exponent_c, ConstU32(0));
    const Sirit::Id scale = NoteType(
        module_.OpSelect(T(Basic::F32), negative, scale_a, scale_b), T(Basic::F32));
    const Sirit::Id c = NoteType(
        module_.OpFMul(
            T(Basic::F32), scale,
            module_.OpFAdd(T(Basic::F32), ConstF32(1.0f),
                           module_.OpFMul(T(Basic::F32), mantissa_f,
                                          ConstF32(1.0f / float(1u << mantissa_bits))))),
        T(Basic::F32));
    const Sirit::Id is_zero = module_.OpIEqual(T(Basic::Bool), exponent, ConstU32(0));
    const Sirit::Id is_special =
        module_.OpIEqual(T(Basic::Bool), exponent, ConstU32(31));
    return NoteType(module_.OpSelect(T(Basic::F32), is_zero, a,
                                     module_.OpSelect(T(Basic::F32), is_special, b, c)),
                    T(Basic::F32));
}

Sirit::Id Builder::F32ToUfloat(u32 mantissa_bits, Sirit::Id value) {
    const Sirit::Id raw = AsU32(value);
    const Sirit::Id exponent = AsI32(NoteType(
        module_.OpBitFieldSExtract(T(Basic::U32), raw, ConstU32(23), ConstU32(8)),
        T(Basic::U32)));
    const Sirit::Id sign = module_.OpBitFieldUExtract(T(Basic::U32), raw, ConstU32(31),
                                                      ConstU32(1));
    const Sirit::Id is_zero = module_.OpLogicalOr(
        T(Basic::Bool), module_.OpIEqual(T(Basic::Bool), raw, ConstU32(0)),
        module_.OpIEqual(T(Basic::Bool), sign, ConstU32(1)));
    const Sirit::Id is_nan = module_.OpIsNan(T(Basic::Bool), AsF32(value));
    const Sirit::Id is_inf = module_.OpIsInf(T(Basic::Bool), AsF32(value));
    const Sirit::Id is_denorm =
        module_.OpSLessThanEqual(T(Basic::Bool), exponent, ConstInt(T(Basic::I32), u32(-15)));

    const Sirit::Id denorm_mantissa = module_.OpConvertFToU(
        T(Basic::U32),
        module_.OpRoundEven(
            T(Basic::F32),
            module_.OpFMul(T(Basic::F32), AsF32(value),
                           ConstF32(float(1u << (mantissa_bits + 14))))));
    const Sirit::Id denorm_overflow = module_.OpINotEqual(
        T(Basic::Bool),
        module_.OpShiftRightLogical(T(Basic::U32), denorm_mantissa,
                                    ConstU32(mantissa_bits)),
        ConstU32(0));
    const Sirit::Id denorm = NoteType(
        module_.OpSelect(T(Basic::U32), denorm_overflow, ConstU32(1u << mantissa_bits),
                         denorm_mantissa),
        T(Basic::U32));

    const Sirit::Id norm_mantissa = module_.OpConvertFToU(
        T(Basic::U32),
        module_.OpRoundEven(
            T(Basic::F32),
            module_.OpLdexp(T(Basic::F32), AsF32(value),
                            module_.OpISub(T(Basic::I32),
                                           ConstInt(T(Basic::I32), mantissa_bits),
                                           exponent))));
    const Sirit::Id norm_overflow = module_.OpUGreaterThanEqual(
        T(Basic::Bool), norm_mantissa, ConstU32(2u << mantissa_bits));
    const Sirit::Id norm_final_mantissa = module_.OpBitwiseAnd(
        T(Basic::U32),
        module_.OpSelect(T(Basic::U32), norm_overflow,
                         module_.OpShiftRightLogical(T(Basic::U32), norm_mantissa, ConstU32(1)),
                         norm_mantissa),
        ConstU32((1u << mantissa_bits) - 1));
    const Sirit::Id norm_final_exponent = AsU32(NoteType(
        module_.OpBitcast(
            T(Basic::U32),
            module_.OpIAdd(
                T(Basic::I32),
                module_.OpSelect(T(Basic::I32), norm_overflow,
                                 module_.OpIAdd(T(Basic::I32), exponent,
                                                ConstInt(T(Basic::I32), 1)),
                                 exponent),
                ConstInt(T(Basic::I32), 15))),
        T(Basic::U32)));
    const Sirit::Id norm = module_.OpBitFieldInsert(T(Basic::U32), norm_final_mantissa,
                                                    norm_final_exponent,
                                                    ConstU32(mantissa_bits), ConstU32(5));
    return NoteType(
        module_.OpSelect(
            T(Basic::U32), is_zero, ConstU32(0),
            module_.OpSelect(
                T(Basic::U32), is_nan, ConstU32((31u << mantissa_bits) | 1u),
                module_.OpSelect(T(Basic::U32), is_inf, ConstU32(31u << mantissa_bits),
                                 module_.OpSelect(T(Basic::U32), is_denorm, denorm, norm)))),
        T(Basic::U32));
}

} // namespace GcnV2::Spirv
