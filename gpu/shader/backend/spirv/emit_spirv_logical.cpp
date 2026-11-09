// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Boolean logic and selects.
#include "shader/backend/spirv/emit_spirv_instructions.h"
#include "shader/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {

Id EmitLogicalOr(EmitContext& bine_ctx, Id bine_a, Id bine_b) {
    const Id bine_result = bine_ctx.OpLogicalOr(bine_ctx.U1[1], bine_a, bine_b);
    return bine_result;
}

Id EmitLogicalAnd(EmitContext& bine_ctx, Id bine_a, Id bine_b) {
    return bine_ctx.OpLogicalAnd(bine_ctx.U1[1U], bine_a, bine_b);
}

Id EmitLogicalXor(EmitContext& bine_ctx, Id bine_a, Id bine_b) {
    return bine_ctx.OpLogicalNotEqual(bine_ctx.U1[1], bine_a, bine_b);
}

Id EmitLogicalNot(EmitContext& bine_ctx, Id bine_value) {
    return bine_ctx.OpLogicalNot(bine_ctx.U1[1], bine_value);
}

Id EmitSelectU1(EmitContext& bine_ctx, Id bine_cond, Id bine_trueValue, Id bine_falseValue) {
    return bine_ctx.OpSelect(bine_ctx.U1[1U], bine_cond, bine_trueValue, bine_falseValue);
}

Id EmitSelectU32(EmitContext& bine_ctx, Id bine_cond, Id bine_trueValue, Id bine_falseValue) {
    const Id bine_result =
        bine_ctx.OpSelect(bine_ctx.U32[1], bine_cond, bine_trueValue, bine_falseValue);
    return bine_result;
}

Id EmitSelectF32(EmitContext& bine_ctx, Id bine_cond, Id bine_trueValue, Id bine_falseValue) {
    return bine_ctx.OpSelect(bine_ctx.F32[1], bine_cond, bine_trueValue, bine_falseValue);
}

Id EmitSelectU64(EmitContext& bine_ctx, Id bine_cond, Id bine_trueValue, Id bine_falseValue) {
    return bine_ctx.OpSelect(bine_ctx.U64, bine_cond, bine_trueValue, bine_falseValue);
}

// Undefined values (the 8/16/64-bit ones are never made).

Id EmitUndefU1(EmitContext& bine_ctx) {
    const Id bine_result = bine_ctx.OpUndef(bine_ctx.U1[1]);
    return bine_result;
}

Id EmitUndefU8(EmitContext&) {
    UNREACHABLE_MSG("undefined u8");
}

Id EmitUndefU16(EmitContext&) {
    UNREACHABLE_MSG("undefined u16");
}

Id EmitUndefU32(EmitContext& bine_ctx) {
    return bine_ctx.OpUndef(bine_ctx.U32[1]);
}

Id EmitUndefU32x2(EmitContext& bine_ctx) {
    return bine_ctx.OpUndef(bine_ctx.U32[2]);
}

Id EmitUndefU32x3(EmitContext& bine_ctx) {
    return bine_ctx.OpUndef(bine_ctx.U32[3]);
}

Id EmitUndefU32x4(EmitContext& bine_ctx) {
    return bine_ctx.OpUndef(bine_ctx.U32[4]);
}

Id EmitUndefF32(EmitContext& bine_ctx) {
    return bine_ctx.OpUndef(bine_ctx.F32[1]);
}

Id EmitUndefU64(EmitContext&) {
    UNREACHABLE_MSG("SPIR-V Instruction");
}

} // namespace Shader::Backend::SPIRV
