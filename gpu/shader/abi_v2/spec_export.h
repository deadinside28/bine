// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader ABI v2: the color-export path with its state passed as specialization constants.
// Each helper emits every candidate and selects by the constant; ACO folds the select when the
// pipeline is compiled.
#pragma once

#include <array>

#include "shader/ir/ir_emitter.h"

namespace Shader::AbiV2 {

/// `components` swizzled to `destination` by the constant at `spec_id`.
[[nodiscard]] IR::F32 SelectSwizzle(IR::IREmitter& ir, const std::array<IR::F32, 4>& components,
                                    u32 spec_id, u32 destination);

/// The source components this export actually writes: `exported` (a bit per source component)
/// masked by the destination format's channels, then selected by the swizzle constant.
[[nodiscard]] IR::U32 ExportMaskSpec(IR::IREmitter& ir, u32 format_spec_id, u32 exported,
                                     bool compressed);

/// Whether this export writes `destination`, selected by the swizzle constant.
[[nodiscard]] IR::U1 SelectPresent(IR::IREmitter& ir, u32 swizzle_spec_id, u32 destination,
                                   const IR::U32& exported);

/// The write number conversion selected by the constant at `spec_id`.
[[nodiscard]] IR::F32 SelectWriteConversion(IR::IREmitter& ir, const IR::F32& value,
                                            u32 spec_id);

/// GCN's factor-scaled min/max blend: the constant at `spec_id` selects value*value.
[[nodiscard]] IR::F32 SelectSelfScale(IR::IREmitter& ir, const IR::F32& value, u32 spec_id);

/// A compressed 16-bit pair unpacked with the format selected by the constant at `spec_id`.
[[nodiscard]] std::array<IR::F32, 2> Unpack2x16Spec(IR::IREmitter& ir, const IR::U32& value,
                                                    u32 spec_id);

} // namespace Shader::AbiV2
