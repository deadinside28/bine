// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator IR: searching the instructions a value is computed from, nearest
// first (rightmost arguments first at each step), for the first one `pred` returns a result for.
#pragma once

#include <algorithm>
#include <optional>
#include <queue>
#include <type_traits>

#include <boost/container/small_vector.hpp>

#include "shader/ir/microinstruction.h"
#include "shader/ir/value.h"

namespace Shader::IR {

/// `Instruction` is Inst or const Inst. `pred` returns an optional.
template <typename Instruction, typename Pred>
auto BreadthFirstSearch(Instruction* bine_start, Pred&& bine_pred)
    -> std::invoke_result_t<Pred, Instruction*> {
    if (auto bine_result = bine_pred(bine_start)) {
        return bine_result; // the common case
    }
    boost::container::small_vector<Instruction*, 2> bine_visited;
    std::queue<Instruction*> bine_queue;
    bine_queue.push(bine_start);
    while (!bine_queue.empty()) {
        Instruction* const bine_inst = bine_queue.front();
        bine_queue.pop();
        if (auto bine_result = bine_pred(bine_inst)) {
            return bine_result;
        }
        for (size_t bine_arg = bine_inst->NumArgs(); bine_arg-- > 0;) {
            const Value bine_value = bine_inst->Arg(bine_arg);
            if (bine_value.IsImmediate()) {
                continue;
            }
            Instruction* const bine_source = bine_value.Inst();
            if (!std::ranges::contains(bine_visited, bine_source)) {
                bine_visited.push_back(bine_source);
                bine_queue.push(bine_source);
            }
        }
    }
    return std::nullopt;
}

template <typename Pred>
auto BreadthFirstSearch(const Value& bine_value, Pred&& bine_pred)
    -> std::invoke_result_t<Pred, const Inst*> {
    if (bine_value.IsImmediate()) {
        return std::nullopt;
    }
    return BreadthFirstSearch(bine_value.Inst(), bine_pred);
}

template <typename Pred>
auto BreadthFirstSearch(Value bine_value, Pred&& bine_pred) -> std::invoke_result_t<Pred, Inst*> {
    if (bine_value.IsImmediate()) {
        return std::nullopt;
    }
    return BreadthFirstSearch(bine_value.Inst(), bine_pred);
}

} // namespace Shader::IR
