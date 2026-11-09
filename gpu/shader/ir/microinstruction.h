// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator IR: an instruction: its operation, arguments (phis: one per
// predecessor block), flags, and the instructions using its result.
#pragma once

#include <array>
#include <bit>
#include <cstring>
#include <type_traits>
#include <utility>

#include <boost/container/list.hpp>
#include <boost/container/small_vector.hpp>
#include <boost/intrusive/list.hpp>

#include "common/assert.h"
#include "shader/ir/opcodes.h"
#include "shader/ir/ssa.h"
#include "shader/ir/value.h"

namespace Shader::IR {

/// An argument slot that refers to an instruction.
struct Use {
    Inst* user;
    u32 operand;

    Use() = default;
    Use(Inst* bine_user, u32 bine_operand) : user(bine_user), operand(bine_operand) {}
    bool operator==(const Use& bine_o) const noexcept {
        return user == bine_o.user && operand == bine_o.operand;
    }
};

class Inst final : public boost::intrusive::list_base_hook<> {
public:
    explicit Inst(IR::Opcode bine_op, u32 bine_flags) noexcept;
    /// A copy of `base` (not of a phi) with the same arguments.
    explicit Inst(const Inst& bine_base);
    ~Inst();

    Inst(Inst&&) = delete;
    Inst& operator=(Inst&&) = delete;
    Inst& operator=(const Inst&) = delete;

    [[nodiscard]] IR::Block* GetParent() const {
        ASSERT(parent);
        return parent;
    }
    void SetParent(IR::Block* bine_block) {
        parent = bine_block;
    }

    int UseCount() const noexcept {
        return int(uses.size());
    }
    bool HasUses() const noexcept {
        return !uses.empty();
    }
    /// The instructions using the result, the newest use first.
    const auto& Uses() const {
        return uses;
    }

    IR::Opcode GetOpcode() const noexcept {
        return this->op;
    }
    size_t NumArgs() const {
        if (op == IR::Opcode::Phi) {
            return phi_args.size();
        }
        return NumArgsOf(op);
    }
    Value Arg(size_t bine_index) const noexcept {
        return op == IR::Opcode::Phi ? phi_args[bine_index].second : args[bine_index];
    }
    void SetArg(size_t bine_index, Value bine_value);

    /// Every use of the result takes `replacement`; this instruction becomes a Void.
    void ReplaceUsesWith(Value bine_replacement) {
        ReplaceUses(bine_replacement);
    }
    void ReplaceUsesWithAndRemove(Value bine_replacement) {
        this->ReplaceUses(bine_replacement);
    }

    template <typename T>
        requires(sizeof(T) <= sizeof(u64) && std::is_trivially_copyable_v<T>)
    [[nodiscard]] T Flags() const noexcept {
        T bine_value;
        std::memcpy(&bine_value, &flags, sizeof(bine_value));
        return bine_value;
    }
    template <typename T>
        requires(sizeof(T) <= sizeof(u64) && std::is_trivially_copyable_v<T>)
    void SetFlags(T bine_value) noexcept {
        std::memcpy(&flags, &bine_value, sizeof(bine_value));
    }

    /// A 32-bit value a backend attaches (the SPIR-V id of the result).
    template <typename DefinitionType>
    void SetDefinition(DefinitionType bine_def) {
        definition = std::bit_cast<u32>(bine_def);
    }
    template <typename T>
    [[nodiscard]] T Definition() const noexcept {
        return std::bit_cast<T>(definition);
    }

    void SetRegTag(RegTag bine_newTag) {
        reg_tag = bine_newTag;
    }
    RegTag GetRegTag() const {
        return RegTag{reg_tag};
    }

    /// Writes memory, outputs or control state: never removed as unused.
    [[nodiscard]] bool MayHaveSideEffects() const noexcept;
    [[nodiscard]] bool AreAllArgsImmediates() const;

    [[nodiscard]] IR::Type Type() const;
    /// Changes the operation (not into a phi), keeping the arguments.
    void ReplaceOpcode(IR::Opcode bine_newOpcode);

    Block* PhiBlock(size_t bine_index) const;
    void AddPhiOperand(Block* bine_predecessor, const Value& bine_value);

    /// Clears the arguments and becomes a Void.
    void Invalidate();
    void ClearArgs();

    u32 scc_index{}; ///< the phi's strongly connected component (phi simplification)

private:
    struct NonTriviallyDummy {
        NonTriviallyDummy() noexcept {}
    };

    void AddUse(Inst* bine_used, u32 bine_operand);
    void RemoveUse(Inst* bine_used, u32 bine_operand);
    void ReplaceUses(Value bine_replacement);

    IR::Opcode op{};
    u32 definition{0U};
    u64 flags{0ULL};
    IR::Block* parent{nullptr};
    RegTag reg_tag;
    union {
        std::array<Value, MaxArgs> args;
        boost::container::small_vector<std::pair<Block*, Value>, 2> phi_args;
        NonTriviallyDummy dummy{};
    };
    boost::container::list<Use> uses;
};
static_assert(sizeof(Inst) <= 184, "Inst grew");

[[nodiscard]] inline bool IsPhi(const Inst& bine_inst) {
    return bine_inst.GetOpcode() == Opcode::Phi;
}

} // namespace Shader::IR
