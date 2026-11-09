// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Bit casts and the packed formats: GLSL pack/unpack instructions where SPIR-V has them,
// otherwise bit field extracts and inserts (integer formats, 10:11:11 floats through helper
// functions of the context, 2:10:10:10).
#include <array>
#include <span>

#include "shader/backend/spirv/emit_spirv_instructions.h"
#include "shader/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {

namespace {

struct Field {
    u32 offset;
    u32 size;
};

constexpr std::array<Field, 2> Fields16x2{{{0, 16}, {16, 16}}};
constexpr std::array<Field, 4> Fields8x4{{{0, 8}, {8, 8}, {16, 8}, {24, 8}}};
constexpr std::array<Field, 3> Fields10_11_11{{{0, 11}, {11, 11}, {22, 10}}};
constexpr std::array<Field, 4> Fields2_10_10_10{{{0, 10}, {10, 10}, {20, 10}, {30, 2}}};

/// The fields of a 32-bit value (sign-extended if signed).
template <size_t N>
std::array<Id, N> ExtractFields(EmitContext& bine_ctx, Id bine_value, const std::array<Field, N>& bine_fields,
                                bool bine_isSigned) {
    const auto bine_op = bine_isSigned ? &EmitContext::OpBitFieldSExtract : &EmitContext::OpBitFieldUExtract;
    std::array<Id, N> bine_result{};
    for (size_t bine_i = 0; bine_i < N; bine_i++) {
        bine_result[bine_i] = (bine_ctx.*bine_op)(bine_ctx.U32[1], bine_value, bine_ctx.ConstU32(bine_fields[bine_i].offset),
                              bine_ctx.ConstU32(bine_fields[bine_i].size));
    }
    return bine_result;
}

/// The values packed into the fields of one 32-bit value (the first unmasked: it is placed
/// at offset 0 and the others are inserted over it).
template <size_t N>
Id InsertFields(EmitContext& bine_ctx, const std::array<Id, N>& bine_values,
                const std::array<Field, N>& bine_fields) {
    Id bine_result = bine_values[0];
    for (size_t bine_i = 1; bine_i < N; bine_i++) {
        bine_result = bine_ctx.OpBitFieldInsert(bine_ctx.U32[1], bine_result, bine_values[bine_i], bine_ctx.ConstU32(bine_fields[bine_i].offset),
                                      bine_ctx.ConstU32(bine_fields[bine_i].size));
    }
    return bine_result;
}

template <size_t N>
std::array<Id, N> Components(EmitContext& bine_ctx, const VectorIds& bine_type, Id bine_value) {
    std::array<Id, N> bine_result{};
    for (u32 bine_i = 0; bine_i < N; bine_i++) {
        bine_result[bine_i] = bine_ctx.OpCompositeExtract(bine_type[1], bine_value, bine_i);
    }
    return bine_result;
}

/// An integer vector (as float bits) packed into fields.
template <size_t N>
Id PackFields(EmitContext& bine_ctx, Id bine_value, const std::array<Field, N>& bine_fields) {
    const Id bine_integers{bine_ctx.OpBitcast(bine_ctx.U32[N], bine_value)};
    return InsertFields(bine_ctx, Components<N>(bine_ctx, bine_ctx.U32, bine_integers), bine_fields);
}

/// Fields unpacked into an integer vector (returned as float bits).
template <size_t N>
Id UnpackFields(EmitContext& bine_ctx, Id bine_value, const std::array<Field, N>& bine_fields, bool bine_isSigned) {
    const auto bine_values = ExtractFields(bine_ctx, bine_value, bine_fields, bine_isSigned);
    const Id bine_vector = [&] {
        if constexpr (N == 2) {
            return bine_ctx.OpCompositeConstruct(bine_ctx.U32[2], bine_values[0], bine_values[1]);
        } else {
            return bine_ctx.OpCompositeConstruct(bine_ctx.U32[4], bine_values[0], bine_values[1], bine_values[2], bine_values[3]);
        }
    }();
    return bine_ctx.OpBitcast(bine_ctx.F32[N], bine_vector);
}

/// A vec4 constant.
Id Vec4(EmitContext& bine_ctx, float bine_x, float bine_y, float bine_z, float bine_w) {
    return bine_ctx.ConstantComposite(bine_ctx.F32[4], bine_ctx.ConstF32(bine_x), bine_ctx.ConstF32(bine_y), bine_ctx.ConstF32(bine_z),
                                 bine_ctx.ConstF32(bine_w));
}

} // namespace

#define BITCAST(name, type)                                                                        \
    Id Emit##name(EmitContext& ctx, Id value) {                                                    \
        return ctx.OpBitcast(type, value);                                                         \
    }

BITCAST(BitCastU16F16, ctx.U16)
BITCAST(BitCastU32F32, ctx.U32[1])
BITCAST(BitCastF16U16, ctx.F16[1])
BITCAST(BitCastF32U32, ctx.F32[1])
BITCAST(PackUint2x32, ctx.U64)
BITCAST(UnpackUint2x32, ctx.U32[2])
BITCAST(PackDouble2x32, ctx.F64[1])
BITCAST(UnpackDouble2x32, ctx.U32[2])

#undef BITCAST

#define GLSL_PACK(name, op, type)                                                                  \
    Id Emit##name(EmitContext& ctx, Id value) {                                                    \
        return ctx.op(type, value);                                                                \
    }

GLSL_PACK(PackUnorm2x16, OpPackUnorm2x16, ctx.U32[1])
GLSL_PACK(UnpackUnorm2x16, OpUnpackUnorm2x16, ctx.F32[2])
GLSL_PACK(PackSnorm2x16, OpPackSnorm2x16, ctx.U32[1])
GLSL_PACK(UnpackSnorm2x16, OpUnpackSnorm2x16, ctx.F32[2])
GLSL_PACK(PackHalf2x16, OpPackHalf2x16, ctx.U32[1])
GLSL_PACK(UnpackHalf2x16, OpUnpackHalf2x16, ctx.F32[2])
GLSL_PACK(PackUnorm4x8, OpPackUnorm4x8, ctx.U32[1])
GLSL_PACK(UnpackUnorm4x8, OpUnpackUnorm4x8, ctx.F32[4])
GLSL_PACK(PackSnorm4x8, OpPackSnorm4x8, ctx.U32[1])
GLSL_PACK(UnpackSnorm4x8, OpUnpackSnorm4x8, ctx.F32[4])

#undef GLSL_PACK

// Integer formats (signed and unsigned pack alike).

Id EmitPackUint2x16(EmitContext& bine_ctx, Id bine_value) {
    return PackFields(bine_ctx, bine_value, Fields16x2);
}

Id EmitPackSint2x16(EmitContext& bine_ctx, Id bine_value) {
    return PackFields(bine_ctx, bine_value, Fields16x2);
}

Id EmitUnpackUint2x16(EmitContext& bine_ctx, Id bine_value) {
    return UnpackFields(bine_ctx, bine_value, Fields16x2, false);
}

Id EmitUnpackSint2x16(EmitContext& bine_ctx, Id bine_value) {
    return UnpackFields(bine_ctx, bine_value, Fields16x2, true);
}

Id EmitPackUint4x8(EmitContext& bine_ctx, Id bine_value) {
    return PackFields(bine_ctx, bine_value, Fields8x4);
}

Id EmitPackSint4x8(EmitContext& bine_ctx, Id bine_value) {
    return PackFields(bine_ctx, bine_value, Fields8x4);
}

Id EmitUnpackUint4x8(EmitContext& bine_ctx, Id bine_value) {
    return UnpackFields(bine_ctx, bine_value, Fields8x4, false);
}

Id EmitUnpackSint4x8(EmitContext& bine_ctx, Id bine_value) {
    return UnpackFields(bine_ctx, bine_value, Fields8x4, true);
}

Id EmitPackUint2_10_10_10(EmitContext& bine_ctx, Id bine_value) {
    return PackFields(bine_ctx, bine_value, Fields2_10_10_10);
}

Id EmitPackSint2_10_10_10(EmitContext& bine_ctx, Id bine_value) {
    return PackFields(bine_ctx, bine_value, Fields2_10_10_10);
}

Id EmitUnpackUint2_10_10_10(EmitContext& bine_ctx, Id bine_value) {
    return UnpackFields(bine_ctx, bine_value, Fields2_10_10_10, false);
}

Id EmitUnpackSint2_10_10_10(EmitContext& bine_ctx, Id bine_value) {
    return UnpackFields(bine_ctx, bine_value, Fields2_10_10_10, true);
}

// Unsigned 11/11/10-bit floats.

Id EmitPackUfloat10_11_11(EmitContext& bine_ctx, Id bine_value) {
    const auto [x, y, z] = Components<3>(bine_ctx, bine_ctx.F32, bine_value);
    const auto bine_cvtX{bine_ctx.OpFunctionCall(bine_ctx.U32[1], bine_ctx.f32_to_uf11, x)};
    const auto bine_cvtY{bine_ctx.OpFunctionCall(bine_ctx.U32[1], bine_ctx.f32_to_uf11, y)};
    const auto bine_cvtZ{bine_ctx.OpFunctionCall(bine_ctx.U32[1], bine_ctx.f32_to_uf10, z)};
    return InsertFields(bine_ctx, std::array{bine_cvtX, bine_cvtY, bine_cvtZ}, Fields10_11_11);
}

Id EmitUnpackUfloat10_11_11(EmitContext& bine_ctx, Id bine_value) {
    const auto [x, y, z] = ExtractFields(bine_ctx, bine_value, Fields10_11_11, false);
    const auto bine_cvtX{bine_ctx.OpFunctionCall(bine_ctx.F32[1], bine_ctx.uf11_to_f32, x)};
    const auto bine_cvtY{bine_ctx.OpFunctionCall(bine_ctx.F32[1], bine_ctx.uf11_to_f32, y)};
    const auto bine_cvtZ{bine_ctx.OpFunctionCall(bine_ctx.F32[1], bine_ctx.uf10_to_f32, z)};
    return bine_ctx.OpCompositeConstruct(bine_ctx.F32[3], bine_cvtX, bine_cvtY, bine_cvtZ);
}

// Normalized 2:10:10:10: clamp, scale, round, pack (and back).

Id EmitPackUnorm2_10_10_10(EmitContext& bine_ctx, Id bine_value) {
    const auto bine_min{Vec4(bine_ctx, 0.f, 0.f, 0.f, 0.f)};
    const auto bine_max{Vec4(bine_ctx, 1.f, 1.f, 1.f, 1.f)};
    const auto bine_clamped{bine_ctx.OpFClamp(bine_ctx.F32[4], bine_value, bine_min, bine_max)};
    const auto bine_scale{Vec4(bine_ctx, 1023.f, 1023.f, 1023.f, 3.f)};
    const auto bine_scaled{bine_ctx.OpFMul(bine_ctx.F32[4], bine_clamped, bine_scale)};
    const auto bine_asUint{bine_ctx.OpConvertFToU(bine_ctx.U32[4], bine_ctx.OpRoundEven(bine_ctx.F32[4], bine_scaled))};
    return EmitPackUint2_10_10_10(bine_ctx, bine_ctx.OpBitcast(bine_ctx.F32[4], bine_asUint));
}

Id EmitUnpackUnorm2_10_10_10(EmitContext& bine_ctx, Id bine_value) {
    const auto bine_unpacked{bine_ctx.OpBitcast(bine_ctx.U32[4], EmitUnpackUint2_10_10_10(bine_ctx, bine_value))};
    const auto bine_asFloat{bine_ctx.OpConvertUToF(bine_ctx.F32[4], bine_unpacked)};
    const auto bine_scale{Vec4(bine_ctx, 1023.f, 1023.f, 1023.f, 3.f)};
    return bine_ctx.OpFDiv(bine_ctx.F32[4], bine_asFloat, bine_scale);
}

Id EmitPackSnorm2_10_10_10(EmitContext& bine_ctx, Id bine_value) {
    const auto bine_min{Vec4(bine_ctx, -1.f, -1.f, -1.f, -1.f)};
    const auto bine_max{Vec4(bine_ctx, 1.f, 1.f, 1.f, 1.f)};
    const auto bine_clamped{bine_ctx.OpFClamp(bine_ctx.F32[4], bine_value, bine_min, bine_max)};
    const auto bine_scale{Vec4(bine_ctx, 511.f, 511.f, 511.f, 1.f)};
    const auto bine_scaled{bine_ctx.OpFMul(bine_ctx.F32[4], bine_clamped, bine_scale)};
    const auto bine_asSint{bine_ctx.OpConvertFToS(bine_ctx.U32[4], bine_ctx.OpRoundEven(bine_ctx.F32[4], bine_scaled))};
    return EmitPackSint2_10_10_10(bine_ctx, bine_ctx.OpBitcast(bine_ctx.F32[4], bine_asSint));
}

Id EmitUnpackSnorm2_10_10_10(EmitContext& bine_ctx, Id bine_value) {
    const auto bine_unpacked{bine_ctx.OpBitcast(bine_ctx.U32[4], EmitUnpackSint2_10_10_10(bine_ctx, bine_value))};
    const auto bine_asFloat{bine_ctx.OpConvertSToF(bine_ctx.F32[4], bine_unpacked)};
    const auto bine_scale{Vec4(bine_ctx, 511.f, 511.f, 511.f, 1.f)};
    return bine_ctx.OpFDiv(bine_ctx.F32[4], bine_asFloat, bine_scale);
}

} // namespace Shader::Backend::SPIRV
