// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator IR: a basic block: its instructions, its edges, and what the passes
// keep per block (SSA values, dominators, post-order index).
#pragma once

#include <bit>
#include <initializer_list>
#include <map>
#include <span>
#include <string>
#include <vector>

#include <boost/intrusive/list.hpp>

#include "common/object_pool.h"
#include "common/types.h"
#include "gcn/xmacro.h"
#include "shader/ir/microinstruction.h"
#include "shader/ir/reg.h"
#include "shader/ir/ssa.h"
#include "shader/ir/value.h"

namespace Shader::Gcn {
class Block;
}

namespace Shader::IR {

class Block {
private:
public:
    using InstructionList = boost::intrusive::list<Inst>;
    using size_type = InstructionList::size_type;
    using const_iterator = InstructionList::const_iterator;
    using iterator = InstructionList::iterator;
    using const_reverse_iterator = InstructionList::const_reverse_iterator;
    using reverse_iterator = InstructionList::reverse_iterator;

    explicit Block(Common::ObjectPool<Inst>& bine_pool);
    ~Block();

    Block(Block&&) = default;
    Block& operator=(Block&&) = default;
    Block(const Block&) = delete;
    Block& operator=(const Block&) = delete;

    void AppendNewInst(Opcode bine_op, std::initializer_list<Value> bine_arguments);
    /// A new instruction before `insertion_point`.
    iterator PrependNewInst(iterator bine_point, const Inst& bine_base);
    iterator PrependNewInst(iterator bine_point, Opcode bine_op,
                            std::initializer_list<Value> bine_arguments = {}, u32 bine_extraFlags = 0);

    /// An edge to `target`.
    void AddBranch(Block* bine_target);

    /// The instruction list itself.
#define BB_BLOCK_LIST_REF(Type)                                                                   \
    [[nodiscard]] Type& Instructions() noexcept { return instructions; }                          \
    [[nodiscard]] const Type& Instructions() const noexcept { return instructions; }
    BB_BLOCK_LIST_REF(InstructionList)
#undef BB_BLOCK_LIST_REF

#define BB_BLOCK_SPAN(Name, member)                                                               \
    [[nodiscard]] std::span<Block* const> Name() const noexcept { return member; }
    BB_BLOCK_SPAN(ImmPredecessors, imm_predecessors)
    BB_BLOCK_SPAN(ImmSuccessors, imm_successors)
#undef BB_BLOCK_SPAN

    template <typename T>
    void SetDefinition(T bine_value) {
        definition = std::bit_cast<u32>(bine_value);
    }
    template <typename T>
    [[nodiscard]] T Definition() const noexcept {
        return std::bit_cast<T>(definition);
    }

    // The interface of the instruction list.
#define BB_BLOCK_QUERY(Name)                                                                      \
    [[nodiscard]] decltype(auto) Name() { return instructions.Name(); }                           \
    [[nodiscard]] decltype(auto) Name() const { return instructions.Name(); }
    BB_BLOCK_QUERY(empty)
    BB_BLOCK_QUERY(size)
    BB_BLOCK_QUERY(front)
    BB_BLOCK_QUERY(back)
    BB_BLOCK_QUERY(begin)
    BB_BLOCK_QUERY(end)
    BB_BLOCK_QUERY(rbegin)
    BB_BLOCK_QUERY(rend)
    BB_BLOCK_QUERY(cbegin)
    BB_BLOCK_QUERY(cend)
    BB_BLOCK_QUERY(crbegin)
    BB_BLOCK_QUERY(crend)
#undef BB_BLOCK_QUERY

    BB_X_PLAIN(SsaState, ssa_state)
    BB_X_MEMBER(const Shader::Gcn::Block*, cfg_block, {}) ///< the program's block it came from
    BB_X_MEMBER(U1, branch_cond, {})

    BB_X_PLAIN(Common::ObjectPool<Inst>*, inst_pool)
    BB_X_PLAIN(InstructionList, instructions)

    BB_X_MEMBER(Block*, immediate_dominator, {})
    BB_X_PLAIN(std::vector<Block*>, dominance_frontiers)
    BB_X_MEMBER(u32, po_index, {}) ///< position in the post order

    BB_X_PLAIN(std::vector<Block*>, imm_predecessors)
    BB_X_PLAIN(std::vector<Block*>, imm_successors)

    BB_X_MEMBER(u32, definition, {}) ///< the backend's label
};

using BlockList = std::vector<class Block*>;

/// Text forms of a block for shader dumps.
[[nodiscard]] std::string DumpBlock(const Block& bine_blk);
[[nodiscard]] std::string DumpBlock(const Block& bine_blk,
                                    const std::map<const Block*, size_t>& bine_blockIndices,
                                    std::map<const Inst*, size_t>& bine_instIndices, size_t& bine_index);

} // namespace Shader::IR
