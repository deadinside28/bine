// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator: local common subexpression elimination for the few operations phi
// simplification leaves duplicated (ballots and the casts and unpacks of their results).
#pragma once

#include <algorithm>

#include <boost/container/small_vector.hpp>

#include "shader/ir/basic_block.h"
#include "shader/ir/microinstruction.h"

namespace Shader::Optimization {

inline void RunLocalCSE(IR::Block* bine_block) {
    const auto bine_eligible = [](const IR::Inst& bine_inst) {
        switch (bine_inst.GetOpcode()) {
        case IR::Opcode::Ballot:
        case IR::Opcode::UnpackUint2x32:
        case IR::Opcode::BitCastU32F32:
        case IR::Opcode::BitCastF32U32:
            return true;
        default:
            return false;
        }
    };
    const auto bine_same = [](const IR::Inst& bine_a, const IR::Inst& bine_b) {
        if (bine_a.GetOpcode() != bine_b.GetOpcode()) {
            return false;
        }
        for (size_t bine_i = 0; bine_i < bine_a.NumArgs(); ++bine_i) {
            if (bine_a.Arg(bine_i) != bine_b.Arg(bine_i)) {
                return false;
            }
        }
        return true;
    };
    boost::container::small_vector<IR::Inst*, 8> bine_seen;
    for (auto bine_it = std::ranges::find_if_not(*bine_block, IR::IsPhi); bine_it != bine_block->end(); ++bine_it) {
        IR::Inst& bine_inst = *bine_it;
        if (!bine_eligible(bine_inst)) {
            continue;
        }
        const auto bine_earlier =
            std::ranges::find_if(bine_seen, [&](const IR::Inst* bine_other) { return bine_same(bine_inst, *bine_other); });
        if (bine_earlier != bine_seen.end()) {
            bine_inst.ReplaceUsesWithAndRemove(IR::Value{*bine_earlier});
        } else {
            bine_seen.push_back(&bine_inst);
        }
    }
}

} // namespace Shader::Optimization
