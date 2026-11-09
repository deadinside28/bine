// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/ir/basic_block.h"

#include <algorithm>

#include <fmt/format.h>

namespace Shader::IR {

Block::Block(Common::ObjectPool<Inst>& bine_instPool) : inst_pool{&bine_instPool} {}

Block::~Block() = default;

void Block::AppendNewInst(Opcode bine_op, std::initializer_list<Value> bine_args) {
    PrependNewInst(end(), bine_op, bine_args);
}

Block::iterator Block::PrependNewInst(iterator bine_insertionPoint, const Inst& bine_baseInst) {
    Inst* const bine_inst = inst_pool->Create(bine_baseInst);
    bine_inst->SetParent(this);
    return instructions.insert(bine_insertionPoint, *bine_inst);
}

Block::iterator Block::PrependNewInst(iterator bine_insertionPoint, Opcode bine_op,
                                      std::initializer_list<Value> bine_args, u32 bine_flags) {
    Inst* const bine_inst = inst_pool->Create(bine_op, bine_flags);
    bine_inst->SetParent(this);
    const auto bine_it = instructions.insert(bine_insertionPoint, *bine_inst);
    ASSERT_MSG(bine_inst->NumArgs() == bine_args.size(), "{} arguments for {}", bine_args.size(), bine_op);
    size_t bine_index = 0;
    for (const Value& bine_arg : bine_args) {
        bine_inst->SetArg(bine_index++, bine_arg);
    }
    return bine_it;
}

void Block::AddBranch(Block* bine_block) {
    ASSERT_MSG(!std::ranges::contains(imm_successors, bine_block), "successor added twice");
    ASSERT_MSG(!std::ranges::contains(bine_block->imm_predecessors, this), "predecessor added twice");
    imm_successors.push_back(bine_block);
    bine_block->imm_predecessors.push_back(this);
}

namespace {

std::string BlockName(const std::map<const Block*, size_t>& bine_blockToIndex, const Block* bine_block) {
    const auto bine_it = bine_blockToIndex.find(bine_block);
    return bine_it != bine_blockToIndex.end() ? fmt::format("${}", bine_it->second)
                                      : fmt::format("$?{:x}", reinterpret_cast<uintptr_t>(bine_block));
}

size_t InstNumber(std::map<const Inst*, size_t>& bine_instToIndex, size_t& bine_instIndex,
                  const Inst* bine_inst) {
    const auto [it, inserted] = bine_instToIndex.emplace(bine_inst, bine_instIndex + 1);
    bine_instIndex += inserted;
    return it->second;
}

std::string ArgText(std::map<const Inst*, size_t>& bine_instToIndex, size_t& bine_instIndex,
                    const Value& bine_arg) {
    if (bine_arg.IsEmpty()) {
        return "<null>";
    }
    if (!bine_arg.IsImmediate()) {
        return fmt::format("%{}", InstNumber(bine_instToIndex, bine_instIndex, bine_arg.Inst()));
    }
    switch (bine_arg.Type()) {
    case Type::U1:
        return bine_arg.U1() ? "#true" : "#false";
    case Type::U8:
        return fmt::format("#{}", bine_arg.U8());
    case Type::U16:
        return fmt::format("#{}", bine_arg.U16());
    case Type::U32:
        return fmt::format("#{}", bine_arg.U32());
    case Type::U64:
        return fmt::format("#{}", bine_arg.U64());
    case Type::F32:
        return fmt::format("#{}", bine_arg.F32());
    case Type::ScalarReg:
        return fmt::format("{}", bine_arg.ScalarReg());
    case Type::VectorReg:
        return fmt::format("{}", bine_arg.VectorReg());
    case Type::VirtualReg:
        return fmt::format("{}", bine_arg.VirtualReg());
    case Type::Attribute:
        return fmt::format("{}", bine_arg.Attribute());
    case Type::Patch:
        return fmt::format("{}", bine_arg.Patch());
    default:
        return "<immediate>";
    }
}

} // namespace

std::string DumpBlock(const Block& bine_block) {
    size_t bine_instIndex = 0;
    std::map<const Inst*, size_t> bine_instToIndex;
    return DumpBlock(bine_block, {}, bine_instToIndex, bine_instIndex);
}

std::string DumpBlock(const Block& bine_block, const std::map<const Block*, size_t>& bine_blockToIndex,
                      std::map<const Inst*, size_t>& bine_instToIndex, size_t& bine_instIndex) {
    std::string bine_text = "Block " + BlockName(bine_blockToIndex, &bine_block) + " predecessors [";
    for (size_t bine_i = 0; bine_i < bine_block.ImmPredecessors().size(); ++bine_i) {
        bine_text += (bine_i ? ", " : "") + BlockName(bine_blockToIndex, bine_block.ImmPredecessors()[bine_i]);
    }
    bine_text += "]\n";
    for (const Inst& bine_inst : bine_block) {
        const Opcode bine_op = bine_inst.GetOpcode();
        if (TypeOf(bine_op) != Type::Void) {
            bine_text += fmt::format("%{:<5} = {}", InstNumber(bine_instToIndex, bine_instIndex, &bine_inst), bine_op);
        } else {
            bine_text += fmt::format("         {}", bine_op);
        }
        for (size_t bine_i = 0; bine_i < bine_inst.NumArgs(); ++bine_i) {
            const Value bine_arg = bine_inst.Arg(bine_i);
            bine_text += (bine_i ? ", " : " ") + ArgText(bine_instToIndex, bine_instIndex, bine_arg);
            if (bine_op == Opcode::Phi) {
                bine_text += " from " + BlockName(bine_blockToIndex, bine_inst.PhiBlock(bine_i));
            } else if (!AreTypesCompatible(bine_arg.Type(), ArgTypeOf(bine_op, bine_i))) {
                bine_text += fmt::format(" <type error: {} != {}>", bine_arg.Type(), ArgTypeOf(bine_op, bine_i));
            }
        }
        if (TypeOf(bine_op) != Type::Void) {
            bine_text += fmt::format(" (uses: {})", bine_inst.UseCount());
        }
        bine_text += '\n';
    }
    return bine_text;
}

} // namespace Shader::IR
