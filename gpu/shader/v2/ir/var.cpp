// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include <string>

#include "shader/v2/ir/program.h"

namespace GcnV2::Ir {

Type Program::VarType(u32 id) const noexcept {
    if (reg_model == nullptr || id > 0xFFFFu) {
        return Type::Undefined;
    }
    return reg_model->VarType(u16(id));
}

bool Program::VarUniform(u32 id) const noexcept {
    if (reg_model == nullptr || id > 0xFFFFu) {
        return true;
    }
    return reg_model->IsUniformVar(u16(id));
}

std::string Program::VarName(u32 id) const {
    if (reg_model == nullptr || id > 0xFFFFu) {
        return "r" + std::to_string(id);
    }
    return reg_model->VarNameString(u16(id));
}

} // namespace GcnV2::Ir
