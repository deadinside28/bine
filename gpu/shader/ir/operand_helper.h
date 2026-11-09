// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator IR: argument positions of buffer instructions, and the parts of their
// address (index, vector offset, scalar offset: a U32x3 until resources are resolved).
#pragma once

#include "common/assert.h"
#include "shader/ir/microinstruction.h"
#include "shader/ir/value.h"

namespace Shader::IR {

namespace LoadBufferArgs {
constexpr size_t Handle = 0;
constexpr size_t Address = 1;
} // namespace LoadBufferArgs

namespace StoreBufferArgs {
constexpr size_t Handle = 0;
constexpr size_t Address = 1;
constexpr size_t Data = 2;
} // namespace StoreBufferArgs

static_assert(LoadBufferArgs::Handle == StoreBufferArgs::Handle);
static_assert(LoadBufferArgs::Address == StoreBufferArgs::Address);

inline U32 GetBufferAddressComponent(const Inst* bine_bufferInst, u32 bine_component) {
    const Inst* bine_address = bine_bufferInst->Arg(LoadBufferArgs::Address).Inst();
    ASSERT(bine_address->GetOpcode() == Opcode::CompositeConstructU32x3);
    return U32{bine_address->Arg(bine_component)};
}
inline U32 GetBufferIndexArg(const Inst* bine_bufferInst) {
    return GetBufferAddressComponent(bine_bufferInst, 0);
}
inline U32 GetBufferVOffsetArg(const Inst* bine_bufferInst) {
    return GetBufferAddressComponent(bine_bufferInst, 1);
}
inline U32 GetBufferSOffsetArg(const Inst* bine_bufferInst) {
    return GetBufferAddressComponent(bine_bufferInst, 2);
}

} // namespace Shader::IR
