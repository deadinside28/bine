// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator IR: the structured program as a list of nodes (blocks and the
// if/loop/break constructs around them), as the SPIR-V backend emits it.
#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include "shader/ir/value.h"

namespace Shader::IR {

class Block;

struct AbstractSyntaxNode {
    enum class Type {
        Unreachable = 7,
        Return = 6,
        Break = 5,
        Repeat = 4,
        Loop = 3,
        EndIf = 2,
        If = 1,
        Block = 0,
    };
    union Data {
        struct {
            U1 cond;
            Block* merge;
            Block* skip;
        } break_node;
        struct {
            U1 cond;
            Block* loop_header;
            Block* merge;
        } repeat;
        struct {
            Block* body;
            Block* continue_block;
            Block* merge;
        } loop;
        struct {
            Block* merge;
        } end_if;
        struct {
            U1 cond;
            Block* body;
            Block* merge;
        } if_node;
        Block* block;
    };
    Data data = {};
    Type type = {};
};
using AbstractSyntaxList = std::vector<AbstractSyntaxNode>;

/// A node's text for shader dumps.
std::string DumpASLNode(const AbstractSyntaxNode& bine_node,
                        const std::map<const Block*, size_t>& bine_blockToIndex,
                        const std::map<const Inst*, size_t>& bine_instToIndex);

} // namespace Shader::IR
