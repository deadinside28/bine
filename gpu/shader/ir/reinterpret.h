// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator IR: component swizzles, sRGB decoding and the number conversions of
// buffer formats (applied when reading, inverted when writing).
#pragma once

#include <limits>

#include "gcn/formats.h"
#include "shader/ir/ir_emitter.h"

namespace Shader::IR {

/// A vec4 swizzled: selectors 0 and 1 are the constants, 4..7 the components.
inline Value ApplySwizzle(IREmitter& bine_ir, const Value& bine_vector, const ::Gcn::CompMapping& bine_swizzle) {
    const auto bine_zero = bine_ir.Imm32(0.f);
    const auto bine_one = bine_ir.Imm32(1.f);
    const auto bine_constants = bine_ir.CompositeConstruct(bine_zero, bine_one, bine_zero, bine_zero);
    return bine_ir.CompositeShuffle(bine_constants, bine_vector, size_t(bine_swizzle.r), size_t(bine_swizzle.g),
                               size_t(bine_swizzle.b), size_t(bine_swizzle.a));
}

/// An sRGB-encoded value decoded to linear.
inline F32 ApplyGammaToLinear(IREmitter& bine_ir, const F32& bine_c) {
    const F32 bine_curve =
        bine_ir.FPPow(bine_ir.FPMul(bine_ir.FPAdd(bine_c, bine_ir.Imm32(0.055f)), bine_ir.Imm32(1.0f / 1.055f)), bine_ir.Imm32(2.4f));
    const F32 bine_linear = bine_ir.FPMul(bine_c, bine_ir.Imm32(1.0f / 12.92f));
    return F32{bine_ir.Select(bine_ir.FPGreaterThan(bine_c, bine_ir.Imm32(0.04045f)), bine_curve, bine_linear)};
}

/// The color channels of a vec4 decoded from sRGB (alpha is linear).
inline Value ApplyForceDegamma(IREmitter& bine_ir, const Value& bine_value) {
    auto bine_x = F32{bine_ir.CompositeExtract(bine_value, 0)};
    auto bine_y = F32{bine_ir.CompositeExtract(bine_value, 1)};
    auto bine_z = F32{bine_ir.CompositeExtract(bine_value, 2)};
    auto bine_w = F32{bine_ir.CompositeExtract(bine_value, 3)};
    bine_x = ApplyGammaToLinear(bine_ir, bine_x);
    bine_y = ApplyGammaToLinear(bine_ir, bine_y);
    bine_z = ApplyGammaToLinear(bine_ir, bine_z);
    return bine_ir.CompositeConstruct(bine_x, bine_y, bine_z, bine_w);
}

/// A loaded value converted to what the format means.
inline F32 ApplyReadNumberConversion(IREmitter& bine_ir, const F32& bine_value,
                                     const ::Gcn::NumberConversion& bine_conversion) {
    using ::Gcn::NumberConversion;
    switch (bine_conversion) {
    case NumberConversion::None:
        return bine_value;
    case NumberConversion::UintToUscaled:
        return bine_ir.ConvertUToF(32, 32, bine_ir.BitCast<U32>(bine_value));
    case NumberConversion::SintToSscaled:
        return bine_ir.ConvertSToF(32, 32, bine_ir.BitCast<U32>(bine_value));
    case NumberConversion::UnormToUbnorm:
        return bine_ir.FPSub(bine_ir.FPMul(bine_value, bine_ir.Imm32(2.f)), bine_ir.Imm32(1.f)); // 0..1 to -1..1
    case NumberConversion::Sint8ToSnormNz: {
        // (2v + 1) / 255: no value maps to zero.
        const U32 bine_odd = bine_ir.IAdd(bine_ir.IMul(bine_ir.BitCast<U32>(bine_value), bine_ir.Imm32(2)), bine_ir.Imm32(1));
        const F32 bine_numerator = bine_ir.ConvertSToF(32, 32, bine_odd);
        const F32 bine_max = bine_ir.Imm32(float(std::numeric_limits<u8>::max()));
        return bine_ir.FPDiv(bine_numerator, bine_max);
    }
    case NumberConversion::Sint16ToSnormNz: {
        const U32 bine_odd = bine_ir.IAdd(bine_ir.IMul(bine_ir.BitCast<U32>(bine_value), bine_ir.Imm32(2)), bine_ir.Imm32(1));
        const F32 bine_numerator = bine_ir.ConvertSToF(32, 32, bine_odd);
        const F32 bine_max = bine_ir.Imm32(float(std::numeric_limits<u16>::max()));
        return bine_ir.FPDiv(bine_numerator, bine_max);
    }
    case NumberConversion::Uint32ToUnorm: {
        const auto bine_asFloat = bine_ir.ConvertUToF(32, 32, bine_ir.BitCast<U32>(bine_value));
        return bine_ir.FPDiv(bine_asFloat, bine_ir.Imm32(float(std::numeric_limits<u32>::max())));
    }
    case NumberConversion::SrgbToNorm:
        return ApplyGammaToLinear(bine_ir, bine_value);
    default:
        UNREACHABLE_MSG("number conversion {}", u32(bine_conversion));
    }
}

inline Value ApplyReadNumberConversionVec4(IREmitter& bine_ir, const Value& bine_value,
                                           const ::Gcn::NumberConversion& bine_conversion) {
    if (bine_conversion == ::Gcn::NumberConversion::None) {
        return bine_value;
    }
    const auto bine_x = ApplyReadNumberConversion(bine_ir, F32{bine_ir.CompositeExtract(bine_value, 0)}, bine_conversion);
    const auto bine_y = ApplyReadNumberConversion(bine_ir, F32{bine_ir.CompositeExtract(bine_value, 1)}, bine_conversion);
    const auto bine_z = ApplyReadNumberConversion(bine_ir, F32{bine_ir.CompositeExtract(bine_value, 2)}, bine_conversion);
    const auto bine_w = ApplyReadNumberConversion(bine_ir, F32{bine_ir.CompositeExtract(bine_value, 3)}, bine_conversion);
    return bine_ir.CompositeConstruct(bine_x, bine_y, bine_z, bine_w);
}

/// A value to store converted to the format's encoding (kept as F32 bits for the IR).
inline F32 ApplyWriteNumberConversion(IREmitter& bine_ir, const F32& bine_value,
                                      const ::Gcn::NumberConversion& bine_conversion) {
    using ::Gcn::NumberConversion;
    switch (bine_conversion) {
    case NumberConversion::None:
        return bine_value;
    case NumberConversion::UintToUscaled:
        return bine_ir.BitCast<F32>(U32{bine_ir.ConvertFToU(32, bine_value)});
    case NumberConversion::SintToSscaled:
        return bine_ir.BitCast<F32>(U32{bine_ir.ConvertFToS(32, bine_value)});
    case NumberConversion::UnormToUbnorm:
        return bine_ir.FPDiv(bine_ir.FPAdd(bine_value, bine_ir.Imm32(1.f)), bine_ir.Imm32(2.f)); // -1..1 to 0..1
    case NumberConversion::Sint8ToSnormNz: {
        const F32 bine_max = bine_ir.Imm32(float(std::numeric_limits<u8>::max()));
        const F32 bine_scaled = bine_ir.FPMul(bine_ir.FPClamp(bine_value, bine_ir.Imm32(-1.f), bine_ir.Imm32(1.f)), bine_max);
        const F32 bine_shifted = bine_ir.FPSub(bine_scaled, bine_ir.Imm32(1.f));
        const U32 bine_raw = bine_ir.ConvertFToS(32, bine_ir.FPDiv(bine_shifted, bine_ir.Imm32(2.f)));
        return bine_ir.BitCast<F32>(bine_raw);
    }
    case NumberConversion::Sint16ToSnormNz: {
        const F32 bine_max = bine_ir.Imm32(float(std::numeric_limits<u16>::max()));
        const F32 bine_scaled = bine_ir.FPMul(bine_ir.FPClamp(bine_value, bine_ir.Imm32(-1.f), bine_ir.Imm32(1.f)), bine_max);
        const F32 bine_shifted = bine_ir.FPSub(bine_scaled, bine_ir.Imm32(1.f));
        const U32 bine_raw = bine_ir.ConvertFToS(32, bine_ir.FPDiv(bine_shifted, bine_ir.Imm32(2.f)));
        return bine_ir.BitCast<F32>(bine_raw);
    }
    case NumberConversion::Uint32ToUnorm: {
        const auto bine_clamped = bine_ir.FPClamp(bine_value, bine_ir.Imm32(0.f), bine_ir.Imm32(1.f));
        const auto bine_scaled =
            bine_ir.FPMul(bine_clamped, bine_ir.Imm32(float(std::numeric_limits<u32>::max())));
        return bine_ir.BitCast<F32>(U32{bine_ir.ConvertFToU(32, bine_scaled)});
    }
    default:
        UNREACHABLE_MSG("number conversion {}", u32(bine_conversion));
    }
}

inline Value ApplyWriteNumberConversionVec4(IREmitter& bine_ir, const Value& bine_value,
                                            const ::Gcn::NumberConversion& bine_conversion) {
    if (bine_conversion == ::Gcn::NumberConversion::None) {
        return bine_value;
    }
    const auto bine_x = ApplyWriteNumberConversion(bine_ir, F32{bine_ir.CompositeExtract(bine_value, 0)}, bine_conversion);
    const auto bine_y = ApplyWriteNumberConversion(bine_ir, F32{bine_ir.CompositeExtract(bine_value, 1)}, bine_conversion);
    const auto bine_z = ApplyWriteNumberConversion(bine_ir, F32{bine_ir.CompositeExtract(bine_value, 2)}, bine_conversion);
    const auto bine_w = ApplyWriteNumberConversion(bine_ir, F32{bine_ir.CompositeExtract(bine_value, 3)}, bine_conversion);
    return bine_ir.CompositeConstruct(bine_x, bine_y, bine_z, bine_w);
}

} // namespace Shader::IR
