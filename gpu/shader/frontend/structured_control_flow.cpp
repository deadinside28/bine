// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Structurization: the CFG becomes a statement tree with gotos (each block a labelled statement,
// branches gotos to labels), the gotos are eliminated by the transformations of Erosa and
// Hendren, "Taming Control Flow: A Structured Approach to Eliminating Goto Statements" (ICCL
// 1994): outward and inward movement and lifting until goto and label are siblings, then a
// conditional (forward) or a loop (backward), with goto variables carrying the conditions. The
// tree is then emitted as the abstract syntax list (if/loop/break/return nodes over IR blocks)
// the SPIR-V backend writes as structured control flow.
#include <vector>
#include <utility>
#include <unordered_map>
#include <string>
#include <optional>
#include <memory>
#include <algorithm>

#include <fmt/format.h>
#include <boost/intrusive/list.hpp>

#include "shader/recompiler.h"
#include "shader/ir/ir_emitter.h"
#include "shader/frontend/structured_control_flow.h"

namespace Shader::Gcn {

namespace {

struct Statement;

namespace bi = boost::intrusive;

// normal_link: the tree is not destroyed in order.
using ListBaseHook = bi::list_base_hook<bi::link_mode<bi::normal_link>>;
using Tree = bi::list<Statement, bi::base_hook<ListBaseHook>, bi::constant_time_size<false>>;
using Node = Tree::iterator;

#define BB_STATEMENT_TYPES(X) \
    X(Code)                   \
    X(Goto)                   \
    X(Label)                  \
    X(If)                     \
    X(Loop)                   \
    X(Break)                  \
    X(Return)                 \
    X(Unreachable)            \
    X(Function)               \
    X(Identity)               \
    X(Not)                    \
    X(Or)                     \
    X(SetVariable)            \
    X(Variable)

#define BB_STATEMENT_TYPE_ITEM(name) name,

enum class StatementType {
    BB_STATEMENT_TYPES(BB_STATEMENT_TYPE_ITEM)
};

#undef BB_STATEMENT_TYPE_ITEM

bool HasChildren(StatementType lf_kind) {
    switch (lf_kind) {
    case StatementType::Function:
    case StatementType::Loop:
    case StatementType::If:
        return true;
    default:
        return false;
    }
}

// Constructor tags.
#define BB_STATEMENT_TAGS(X) \
    X(Goto)                  \
    X(Label)                 \
    X(If)                    \
    X(Loop)                  \
    X(Break)                 \
    X(Return)                \
    X(Unreachable)           \
    X(FunctionTag)           \
    X(Identity)              \
    X(Not)                   \
    X(Or)                    \
    X(SetVariable)           \
    X(Variable)

#define BB_STATEMENT_TAG(name) struct name {};
BB_STATEMENT_TAGS(BB_STATEMENT_TAG)
#undef BB_STATEMENT_TAG
#undef BB_STATEMENT_TAGS
#undef BB_STATEMENT_TYPES

struct Statement : ListBaseHook {
    Statement(const Block* lf_block_, Statement* lf_up_)
        : block{lf_block_}, up{lf_up_}, type{StatementType::Code} {}
    Statement(Goto, Statement* lf_cond_, Node lf_label_, Statement* lf_up_)
        : label{lf_label_}, cond{lf_cond_}, up{lf_up_}, type{StatementType::Goto} {}
    Statement(Label, u32 lf_id_, Statement* lf_up_) : id{lf_id_}, up{lf_up_}, type{StatementType::Label} {}
    Statement(If, Statement* lf_cond_, Tree&& lf_children_, Statement* lf_up_)
        : children{std::move(lf_children_)}, cond{lf_cond_}, up{lf_up_}, type{StatementType::If} {}
    Statement(Loop, Statement* lf_cond_, Tree&& lf_children_, Statement* lf_up_)
        : children{std::move(lf_children_)}, cond{lf_cond_}, up{lf_up_}, type{StatementType::Loop} {}
    Statement(Break, Statement* lf_cond_, Statement* lf_up_)
        : cond{lf_cond_}, up{lf_up_}, type{StatementType::Break} {}
    Statement(Return, Statement* lf_up_) : up{lf_up_}, type{StatementType::Return} {}
    Statement(FunctionTag) : children{}, type{StatementType::Function} {}
    Statement(Unreachable, Statement* lf_up_) : up{lf_up_}, type{StatementType::Unreachable} {}
    Statement(Identity, IR::Value lf_cond_ref_, IR::Condition lf_guest_cond_, Statement* lf_up_)
        : cond_ref{lf_cond_ref_}, guest_cond{lf_guest_cond_}, up{lf_up_}, type{StatementType::Identity} {}
    Statement(Not, Statement* lf_op_, Statement* lf_up_) : op{lf_op_}, up{lf_up_}, type{StatementType::Not} {}
    Statement(Or, Statement* lf_op_a_, Statement* lf_op_b_, Statement* lf_up_)
        : op_a{lf_op_a_}, op_b{lf_op_b_}, up{lf_up_}, type{StatementType::Or} {}
    Statement(SetVariable, u32 lf_id_, Statement* lf_op_, Statement* lf_up_)
        : op{lf_op_}, id{lf_id_}, up{lf_up_}, type{StatementType::SetVariable} {}
    Statement(Variable, u32 lf_id_, Statement* lf_up_)
        : id{lf_id_}, up{lf_up_}, type{StatementType::Variable} {}

    ~Statement() {
        if (!HasChildren(type)) {
            return;
        }
        std::destroy_at(&children);
    }

    union {
        const Block* block;
        Node label;
        Tree children;
        Statement* op;
        IR::U1 cond_ref;
        [[maybe_unused]] Statement* op_a;
    };
    union {
        [[maybe_unused]] IR::Condition guest_cond;
        u32 id;
        Statement* op_b;
        Statement* cond;
    };
    Statement* up{};
    StatementType type;
};

/// Debug printing of a condition and of a tree.
[[maybe_unused]] std::string DumpExpr(const Statement* lf_stmt) {
    switch (lf_stmt->type) {
    case StatementType::Identity:
        return fmt::format("{}", lf_stmt->guest_cond);
    case StatementType::Not:
        return fmt::format("!{}", DumpExpr(lf_stmt->op));
    case StatementType::Or:
        return fmt::format("{} || {}", DumpExpr(lf_stmt->op_a), DumpExpr(lf_stmt->op_b));
    case StatementType::Variable:
        return fmt::format("goto_L{}", lf_stmt->id);
    default:
        return "<invalid type>";
    }
}

[[maybe_unused]] std::string DumpTree(const Tree& lf_tree, u32 lf_indentation = 0) {
    std::string lf_out;
    const std::string lf_indent(lf_indentation, ' ');
    for (const auto& lf_stmt : lf_tree) {
        switch (lf_stmt.type) {
        case StatementType::Code:
            lf_out += fmt::format("{}    Block {:04x} -> {:04x};\n", lf_indent, lf_stmt.block->begin,
                               lf_stmt.block->end);
            break;
        case StatementType::Goto:
            lf_out += fmt::format("{}    if ({}) goto L{};\n", lf_indent, DumpExpr(lf_stmt.cond),
                               lf_stmt.label->id);
            break;
        case StatementType::Label:
            lf_out += fmt::format("{}L{}:\n", lf_indent, lf_stmt.id);
            break;
        case StatementType::If:
            lf_out += fmt::format("{}    if ({}) {{\n", lf_indent, DumpExpr(lf_stmt.cond));
            lf_out += DumpTree(lf_stmt.children, lf_indentation + 4);
            lf_out += fmt::format("{}    }}\n", lf_indent);
            break;
        case StatementType::Loop:
            lf_out += fmt::format("{}    do {{\n", lf_indent);
            lf_out += DumpTree(lf_stmt.children, lf_indentation + 4);
            lf_out += fmt::format("{}    }} while ({});\n", lf_indent, DumpExpr(lf_stmt.cond));
            break;
        case StatementType::Break:
            lf_out += fmt::format("{}    if ({}) break;\n", lf_indent, DumpExpr(lf_stmt.cond));
            break;
        case StatementType::Return:
            lf_out += fmt::format("{}    return;\n", lf_indent);
            break;
        case StatementType::Unreachable:
            lf_out += fmt::format("{}    unreachable;\n", lf_indent);
            break;
        case StatementType::SetVariable:
            lf_out += fmt::format("{}    goto_L{} = {};\n", lf_indent, lf_stmt.id, DumpExpr(lf_stmt.op));
            break;
        default:
            UNREACHABLE_MSG("Statement can't be printed");
        }
    }
    return lf_out;
}

size_t Level(Node lf_stmt) {
    size_t lf_level{0};
    for (const Statement* lf_node = lf_stmt->up; lf_node; lf_node = lf_node->up) {
        ++lf_level;
    }
    return lf_level;
}

/// One is in a statement that is a sibling of the other (their nesting paths meet one level
/// above the shallower).
bool IsDirectlyRelated(Node lf_goto_stmt, Node lf_label_stmt) {
    const size_t lf_goto_level = Level(lf_goto_stmt);
    const size_t lf_label_level = Level(lf_label_stmt);
    const bool lf_label_shallower = lf_label_level < lf_goto_level;
    const size_t lf_min_level = lf_label_shallower ? lf_label_level : lf_goto_level;
    size_t lf_max_level = lf_label_shallower ? lf_goto_level : lf_label_level;
    const Node lf_min = lf_label_shallower ? lf_label_stmt : lf_goto_stmt;
    Node lf_max = lf_label_shallower ? lf_goto_stmt : lf_label_stmt;
    while (lf_max_level > lf_min_level) {
        --lf_max_level;
        lf_max = lf_max->up;
    }
    return lf_min->up == lf_max->up;
}

bool IsIndirectlyRelated(Node lf_goto_stmt, Node lf_label_stmt) {
    return lf_goto_stmt->up != lf_label_stmt->up && !IsDirectlyRelated(lf_goto_stmt, lf_label_stmt);
}

/// The statement among `uncle`'s siblings that contains `nephew`.
Node SiblingFromNephew(Node lf_uncle, Node lf_nephew) noexcept {
    const Statement* const lf_parent = lf_uncle->up;
    Statement* lf_it = &*lf_nephew;
    while (lf_it->up != lf_parent) {
        lf_it = lf_it->up;
    }
    return Tree::s_iterator_to(*lf_it);
}

/// left_sibling comes before right_sibling.
bool AreOrdered(Node lf_left_sibling, Node lf_right_sibling) noexcept {
    const Node lf_end = lf_right_sibling->up->children.end();
    for (auto lf_it = lf_right_sibling; lf_it != lf_end; ++lf_it) {
        if (lf_it == lf_left_sibling) {
            return false;
        }
    }
    return true;
}

/// The statement holding the label comes before the goto (inward movement needs a lift first).
bool NeedsLift(Node lf_goto_stmt, Node lf_label_stmt) noexcept {
    return AreOrdered(SiblingFromNephew(lf_goto_stmt, lf_label_stmt), lf_goto_stmt);
}

void CheckNoBreaks(const Tree& lf_tree) {
    if (std::ranges::find(lf_tree, StatementType::Break, &Statement::type) != lf_tree.end()) {
        UNREACHABLE_MSG("Capturing statement with break nodes");
    }
}

/// Builds the goto tree of the CFG and eliminates its gotos (last first).
class GotoPass {
public:
    GotoPass(CFG& lf_cfg, Common::ObjectPool<Statement>& pool_) : pool{pool_} {
        const std::vector<Node> lf_gotos = BuildTree(lf_cfg);
        for (auto lf_it = lf_gotos.rbegin(); lf_it != lf_gotos.rend(); ++lf_it) {
            RemoveGoto(*lf_it);
        }
    }

    Statement& RootStatement() noexcept {
        return lf_root_stmt;
    }

private:
    void RemoveGoto(Node lf_goto_stmt) {
        const Node lf_label_stmt = lf_goto_stmt->label;
        // Directly related first (outward movement)...
        if (IsIndirectlyRelated(lf_goto_stmt, lf_label_stmt)) {
            while (!IsDirectlyRelated(lf_goto_stmt, lf_label_stmt)) {
                lf_goto_stmt = MoveOutward(lf_goto_stmt);
            }
        }
        // ...then siblings.
        if (IsDirectlyRelated(lf_goto_stmt, lf_label_stmt)) {
            const size_t lf_label_level = Level(lf_label_stmt);
            size_t lf_goto_level = Level(lf_goto_stmt);
            if (lf_goto_level > lf_label_level) {
                for (; lf_goto_level > lf_label_level; --lf_goto_level) {
                    lf_goto_stmt = MoveOutward(lf_goto_stmt);
                }
            } else {
                if (NeedsLift(lf_goto_stmt, lf_label_stmt)) {
                    lf_goto_stmt = Lift(lf_goto_stmt);
                }
                for (; lf_goto_level < lf_label_level; ++lf_goto_level) {
                    lf_goto_stmt = MoveInward(lf_goto_stmt);
                }
            }
        }
        if (std::next(lf_goto_stmt) == lf_label_stmt) {
            lf_goto_stmt->up->children.erase(lf_goto_stmt);
        } else if (AreOrdered(lf_goto_stmt, lf_label_stmt)) {
            EliminateAsConditional(lf_goto_stmt, lf_label_stmt);
        } else {
            EliminateAsLoop(lf_goto_stmt, lf_label_stmt);
        }
    }

    std::vector<Node> BuildTree(CFG& lf_cfg) {
        std::vector<Node> lf_gotos;
        Statement* const lf_false_stmt =
            pool.Create(Identity{}, IR::Value{false}, IR::Condition::False, &lf_root_stmt);
        Tree& root = lf_root_stmt.children;
        std::unordered_map<Block*, Node> lf_labels;
        lf_labels.reserve(lf_cfg.blocks.size());
        u32 lf_label_id{0};
        for (Block& block : lf_cfg.blocks) {
            Statement* const label = pool.Create(Label{}, lf_label_id++, &lf_root_stmt);
            lf_labels.emplace(&block, root.insert(root.end(), *label));
        }
        for (Block& block : lf_cfg.blocks) {
            const Node label = lf_labels.at(&block);
            const Node lf_ip = std::next(label);
            // The block's goto variable starts false (at the top, and again after its label).
            const auto lf_reset_variable = [&]() -> Statement& {
                return *pool.Create(SetVariable{}, label->id, lf_false_stmt, &lf_root_stmt);
            };
            root.push_front(lf_reset_variable());
            root.insert(lf_ip, lf_reset_variable());
            root.insert(lf_ip, *pool.Create(&block, &lf_root_stmt));

            switch (block.end_class) {
            case EndClass::Branch: {
                Statement* const lf_always =
                    pool.Create(Identity{}, IR::Value{true}, IR::Condition::True, &lf_root_stmt);
                const auto lf_add_goto = [&](Statement* cond, Block* lf_target) {
                    lf_gotos.push_back(
                        root.insert(lf_ip, *pool.Create(Goto{}, cond, lf_labels.at(lf_target), &lf_root_stmt)));
                };
                if (block.cond == IR::Condition::True) {
                    lf_add_goto(lf_always, block.branch_true);
                } else if (block.cond == IR::Condition::False) {
                    lf_add_goto(lf_always, block.branch_false);
                } else {
                    // The translator left the condition in a ConditionRef at the block's end.
                    const IR::Value lf_value = block.ir_block->branch_cond;
                    ASSERT(!lf_value.IsEmpty());
                    IR::Inst* const cond_ref = lf_value.Inst();
                    Statement* const lf_taken =
                        pool.Create(Identity{}, cond_ref->Arg(0), block.cond, &lf_root_stmt);
                    cond_ref->Invalidate();
                    lf_add_goto(lf_taken, block.branch_true);
                    lf_add_goto(lf_always, block.branch_false);
                }
                break;
            }
            case EndClass::Exit:
                root.insert(lf_ip, *pool.Create(Return{}, &lf_root_stmt));
                break;
            }
        }
        return lf_gotos;
    }

    void UpdateTreeUp(Statement* lf_tree) {
        for (Statement& lf_stmt : lf_tree->children) {
            lf_stmt.up = lf_tree;
        }
    }

    /// goto L; S...; L:  ->  if (!cond) { S... } L:
    void EliminateAsConditional(Node lf_goto_stmt, Node lf_label_stmt) {
        Tree& body = lf_goto_stmt->up->children;
        Tree lf_if_body;
        lf_if_body.splice(lf_if_body.begin(), body, std::next(lf_goto_stmt), lf_label_stmt);
        Statement* const cond = pool.Create(Not{}, lf_goto_stmt->cond, &lf_root_stmt);
        Statement* const lf_if_stmt = pool.Create(If{}, cond, std::move(lf_if_body), lf_goto_stmt->up);
        UpdateTreeUp(lf_if_stmt);
        body.insert(lf_goto_stmt, *lf_if_stmt);
        body.erase(lf_goto_stmt);
    }

    /// L: S...; goto L;  ->  do { L: S... } while (cond)
    void EliminateAsLoop(Node lf_goto_stmt, Node lf_label_stmt) {
        Tree& body = lf_goto_stmt->up->children;
        Tree lf_loop_body;
        lf_loop_body.splice(lf_loop_body.begin(), body, lf_label_stmt, lf_goto_stmt);
        Statement* const lf_loop = pool.Create(Loop{}, lf_goto_stmt->cond, std::move(lf_loop_body),
                                            lf_goto_stmt->up);
        UpdateTreeUp(lf_loop);
        body.insert(lf_goto_stmt, *lf_loop);
        body.erase(lf_goto_stmt);
    }

    [[nodiscard]] Node MoveOutward(Node lf_goto_stmt) {
        switch (lf_goto_stmt->up->type) {
        case StatementType::If:
            return MoveOutwardIf(lf_goto_stmt);
        case StatementType::Loop:
            return MoveOutwardLoop(lf_goto_stmt);
        default:
            UNREACHABLE_MSG("Invalid outward movement");
        }
    }

    /// Into the sibling statement holding the label: set the variable, skip the statements up
    /// to it if set, and goto on the variable at the start of its body (an if also enters on
    /// the variable).
    [[nodiscard]] Node MoveInward(Node lf_goto_stmt) {
        Statement* const lf_parent = lf_goto_stmt->up;
        Tree& body = lf_parent->children;
        const Node label = lf_goto_stmt->label;
        const Node lf_label_nested_stmt = SiblingFromNephew(lf_goto_stmt, label);
        const u32 lf_label_id = label->id;

        Statement* const lf_set_var = pool.Create(SetVariable{}, lf_label_id, lf_goto_stmt->cond, lf_parent);
        body.insert(lf_goto_stmt, *lf_set_var);

        Tree lf_if_body;
        lf_if_body.splice(lf_if_body.begin(), body, std::next(lf_goto_stmt), lf_label_nested_stmt);
        Statement* const lf_variable = pool.Create(Variable{}, lf_label_id, &lf_root_stmt);
        Statement* const lf_neg_var = pool.Create(Not{}, lf_variable, &lf_root_stmt);
        if (!lf_if_body.empty()) {
            Statement* const lf_if_stmt = pool.Create(If{}, lf_neg_var, std::move(lf_if_body), lf_parent);
            UpdateTreeUp(lf_if_stmt);
            body.insert(lf_goto_stmt, *lf_if_stmt);
        }
        body.erase(lf_goto_stmt);

        switch (lf_label_nested_stmt->type) {
        case StatementType::If:
            lf_label_nested_stmt->cond =
                pool.Create(Or{}, lf_variable, lf_label_nested_stmt->cond, &lf_root_stmt);
            break;
        case StatementType::Loop:
            break;
        default:
            UNREACHABLE_MSG("Invalid inward movement");
        }
        Tree& nested_tree = lf_label_nested_stmt->children;
        Statement* const lf_new_goto = pool.Create(Goto{}, lf_variable, label, &*lf_label_nested_stmt);
        return nested_tree.insert(nested_tree.begin(), *lf_new_goto);
    }

    /// A goto after the statement holding its label: a loop from that statement to the goto,
    /// entered again while the variable is set, with the goto at its start.
    [[nodiscard]] Node Lift(Node lf_goto_stmt) {
        Statement* const lf_parent = lf_goto_stmt->up;
        Tree& body = lf_parent->children;
        const Node label = lf_goto_stmt->label;
        const u32 lf_label_id = label->id;
        const Node lf_label_nested_stmt = SiblingFromNephew(lf_goto_stmt, label);

        Tree lf_loop_body;
        lf_loop_body.splice(lf_loop_body.begin(), body, lf_label_nested_stmt, lf_goto_stmt);
        CheckNoBreaks(lf_loop_body);
        Statement* const lf_variable = pool.Create(Variable{}, lf_label_id, &lf_root_stmt);
        Statement* const lf_loop_stmt = pool.Create(Loop{}, lf_variable, std::move(lf_loop_body), lf_parent);
        UpdateTreeUp(lf_loop_stmt);
        body.insert(lf_goto_stmt, *lf_loop_stmt);

        Statement* const lf_new_goto = pool.Create(Goto{}, lf_variable, label, lf_loop_stmt);
        lf_loop_stmt->children.push_front(*lf_new_goto);
        const Node lf_new_goto_node = lf_loop_stmt->children.begin();

        Statement* const lf_set_var = pool.Create(SetVariable{}, lf_label_id, lf_goto_stmt->cond, lf_loop_stmt);
        lf_loop_stmt->children.push_back(*lf_set_var);

        body.erase(lf_goto_stmt);
        return lf_new_goto_node;
    }

    /// Out of an if: set the variable, skip the rest of the if body if set, goto on the
    /// variable after the if.
    Node MoveOutwardIf(Node lf_goto_stmt) {
        const Node lf_parent = Tree::s_iterator_to(*lf_goto_stmt->up);
        Tree& body = lf_parent->children;
        const u32 lf_label_id = lf_goto_stmt->label->id;
        Statement* const lf_set_goto_var =
            pool.Create(SetVariable{}, lf_label_id, lf_goto_stmt->cond, &*lf_parent);
        body.insert(lf_goto_stmt, *lf_set_goto_var);

        Tree lf_if_body;
        lf_if_body.splice(lf_if_body.begin(), body, std::next(lf_goto_stmt), body.end());
        lf_if_body.pop_front();
        Statement* const cond = pool.Create(Variable{}, lf_label_id, &lf_root_stmt);
        Statement* const lf_neg_cond = pool.Create(Not{}, cond, &lf_root_stmt);
        Statement* const lf_if_stmt = pool.Create(If{}, lf_neg_cond, std::move(lf_if_body), &*lf_parent);
        UpdateTreeUp(lf_if_stmt);
        body.insert(lf_goto_stmt, *lf_if_stmt);
        body.erase(lf_goto_stmt);

        Statement* const lf_new_cond = pool.Create(Variable{}, lf_label_id, &lf_root_stmt);
        Statement* const lf_new_goto = pool.Create(Goto{}, lf_new_cond, lf_goto_stmt->label, lf_parent->up);
        Tree& parent_tree = lf_parent->up->children;
        return parent_tree.insert(std::next(lf_parent), *lf_new_goto);
    }

    /// Out of a loop: set the variable and break, goto on the variable after the loop.
    Node MoveOutwardLoop(Node lf_goto_stmt) {
        Statement* const lf_parent = lf_goto_stmt->up;
        Tree& body = lf_parent->children;
        const u32 lf_label_id = lf_goto_stmt->label->id;
        Statement* const lf_set_goto_var =
            pool.Create(SetVariable{}, lf_label_id, lf_goto_stmt->cond, lf_parent);
        Statement* const cond = pool.Create(Variable{}, lf_label_id, &lf_root_stmt);
        Statement* const lf_break_stmt = pool.Create(Break{}, cond, lf_parent);
        body.insert(lf_goto_stmt, *lf_set_goto_var);
        body.insert(lf_goto_stmt, *lf_break_stmt);
        body.erase(lf_goto_stmt);

        const Node lf_loop = Tree::s_iterator_to(*lf_goto_stmt->up);
        Statement* const lf_new_goto_cond = pool.Create(Variable{}, lf_label_id, &lf_root_stmt);
        Statement* const lf_new_goto =
            pool.Create(Goto{}, lf_new_goto_cond, lf_goto_stmt->label, lf_loop->up);
        Tree& parent_tree = lf_loop->up->children;
        return parent_tree.insert(std::next(lf_loop), *lf_new_goto);
    }

    Common::ObjectPool<Statement>& pool;
    Statement lf_root_stmt{FunctionTag{}};
};

/// The first code statement from `node` before any nested statement.
[[nodiscard]] Statement* TryFindForwardBlock(Node lf_node, Node lf_end) {
    for (; lf_node != lf_end && !HasChildren(lf_node->type); ++lf_node) {
        if (lf_node->type == StatementType::Code) {
            return &*lf_node;
        }
    }
    return nullptr;
}

[[nodiscard]] IR::U1 VisitExpr(IR::IREmitter& ir, const Statement& lf_stmt) {
    switch (lf_stmt.type) {
    case StatementType::Identity:
        return lf_stmt.cond_ref;
    case StatementType::Not:
        return ir.LogicalNot(VisitExpr(ir, *lf_stmt.op));
    case StatementType::Or:
        return ir.LogicalOr(VisitExpr(ir, *lf_stmt.op_a), VisitExpr(ir, *lf_stmt.op_b));
    case StatementType::Variable:
        return ir.GetGotoVariable(lf_stmt.id);
    default:
        UNREACHABLE_MSG("Statement type {}", u32(lf_stmt.type));
    }
}

/// Emits the structured tree as the abstract syntax list, making the blocks loops and ifs need
/// (headers, continue blocks, merges, returns) and the edges between blocks.
class TranslatePass {
public:
    TranslatePass(Pools& pools_, Common::ObjectPool<Statement>& stmt_pool_,
                  Common::ObjectPool<Block>& flow_blocks_, Statement& lf_root_stmt,
                  IR::AbstractSyntaxList& syntax_list_)
        : lf_pools{pools_}, lf_stmt_pool{stmt_pool_}, lf_flow_blocks{flow_blocks_},
          lf_syntax_list{syntax_list_} {
        Visit(lf_root_stmt, nullptr, nullptr);
    }

private:
    IR::Block* NewBlock() {
        return lf_pools.block_pool.Create(lf_pools.inst_pool);
    }

    void AddBlockNode(IR::Block* block) {
        auto& lf_node = lf_syntax_list.emplace_back();
        lf_node.type = IR::AbstractSyntaxNode::Type::Block;
        lf_node.data.block = block;
    }

    void Visit(Statement& lf_parent, IR::Block* lf_break_block, IR::Block* lf_fallthrough_block) {
        IR::Block* lf_current_block{};
        IR::Block::iterator lf_insert_point{};
        Tree& lf_tree = lf_parent.children;
        // Code before the first statement goes to the first code block, or a new one.
        if (Statement* const code_stmt = TryFindForwardBlock(lf_tree.begin(), lf_tree.end())) {
            lf_current_block = code_stmt->block->ir_block;
            lf_insert_point = lf_current_block->begin();
        } else {
            lf_current_block = NewBlock();
            lf_insert_point = lf_current_block->end();
            AddBlockNode(lf_current_block);
        }
        for (Statement& lf_stmt : lf_tree) {
            switch (lf_stmt.type) {
            case StatementType::Label:
                break;
            case StatementType::Code: {
                lf_current_block = lf_stmt.block->ir_block;
                lf_insert_point = lf_current_block->end();
                for (const auto& lf_node : lf_syntax_list) {
                    if (lf_node.type == IR::AbstractSyntaxNode::Type::Block) {
                        ASSERT(lf_node.data.block != lf_current_block);
                    }
                }
                AddBlockNode(lf_current_block);
                break;
            }
            case StatementType::SetVariable: {
                IR::IREmitter ir{*lf_current_block, lf_insert_point};
                ir.SetGotoVariable(lf_stmt.id, VisitExpr(ir, *lf_stmt.op));
                break;
            }
            case StatementType::If: {
                IR::Block* const lf_merge_block = MergeBlock(lf_parent, lf_stmt);
                IR::IREmitter ir{*lf_current_block, lf_insert_point};
                const IR::U1 cond{ir.ConditionRef(VisitExpr(ir, *lf_stmt.cond))};
                const size_t lf_if_node_index = lf_syntax_list.size();
                lf_syntax_list.emplace_back();

                const size_t lf_then_block_index = lf_syntax_list.size();
                Visit(lf_stmt, lf_break_block, lf_merge_block);

                IR::Block* const lf_then_block = lf_syntax_list.at(lf_then_block_index).data.block;
                lf_current_block->AddBranch(lf_then_block);
                lf_current_block->AddBranch(lf_merge_block);
                lf_current_block = lf_merge_block;
                lf_insert_point = lf_current_block->begin();

                auto& lf_if_node = lf_syntax_list[lf_if_node_index];
                lf_if_node.data.if_node.body = lf_then_block;
                lf_if_node.data.if_node.merge = lf_merge_block;
                lf_if_node.data.if_node.cond = cond;
                lf_if_node.type = IR::AbstractSyntaxNode::Type::If;

                auto& lf_endif_node = lf_syntax_list.emplace_back();
                lf_endif_node.type = IR::AbstractSyntaxNode::Type::EndIf;
                lf_endif_node.data.end_if.merge = lf_merge_block;
                break;
            }
            case StatementType::Loop: {
                IR::Block* const lf_header = NewBlock();
                if (lf_current_block) {
                    lf_current_block->AddBranch(lf_header);
                }
                AddBlockNode(lf_header);
                IR::Block* const lf_continue_block = NewBlock();
                IR::Block* const lf_merge_block = MergeBlock(lf_parent, lf_stmt);
                const size_t lf_loop_node_index = lf_syntax_list.size();
                lf_syntax_list.emplace_back();

                const size_t lf_body_block_index = lf_syntax_list.size();
                Visit(lf_stmt, lf_merge_block, lf_continue_block);

                // The condition is evaluated in the continue block, at the loop's end.
                IR::IREmitter ir{*lf_continue_block};
                const IR::U1 cond{ir.ConditionRef(VisitExpr(ir, *lf_stmt.cond))};
                IR::Block* const lf_body_block = lf_syntax_list.at(lf_body_block_index).data.block;
                lf_header->AddBranch(lf_body_block);
                lf_continue_block->AddBranch(lf_header);
                lf_continue_block->AddBranch(lf_merge_block);
                lf_current_block = lf_merge_block;
                lf_insert_point = lf_current_block->begin();

                auto& lf_loop = lf_syntax_list[lf_loop_node_index];
                lf_loop.type = IR::AbstractSyntaxNode::Type::Loop;
                lf_loop.data.loop.body = lf_body_block;
                lf_loop.data.loop.continue_block = lf_continue_block;
                lf_loop.data.loop.merge = lf_merge_block;

                AddBlockNode(lf_continue_block);
                auto& lf_repeat = lf_syntax_list.emplace_back();
                lf_repeat.type = IR::AbstractSyntaxNode::Type::Repeat;
                lf_repeat.data.repeat.cond = cond;
                lf_repeat.data.repeat.loop_header = lf_header;
                lf_repeat.data.repeat.merge = lf_merge_block;
                break;
            }
            case StatementType::Break: {
                IR::Block* const lf_skip_block = MergeBlock(lf_parent, lf_stmt);
                IR::IREmitter ir{*lf_current_block, lf_insert_point};
                const IR::U1 cond{ir.ConditionRef(VisitExpr(ir, *lf_stmt.cond))};
                lf_current_block->AddBranch(lf_break_block);
                lf_current_block->AddBranch(lf_skip_block);
                lf_current_block = lf_skip_block;
                lf_insert_point = lf_current_block->end();

                auto& lf_break_node = lf_syntax_list.emplace_back();
                lf_break_node.data.break_node.skip = lf_skip_block;
                lf_break_node.data.break_node.merge = lf_break_block;
                lf_break_node.data.break_node.cond = cond;
                lf_break_node.type = IR::AbstractSyntaxNode::Type::Break;
                break;
            }
            case StatementType::Return: {
                IR::Block* const lf_return_block = NewBlock();
                IR::IREmitter{*lf_return_block}.Epilogue();
                lf_current_block->AddBranch(lf_return_block);
                AddBlockNode(lf_return_block);
                lf_current_block = nullptr;
                lf_insert_point = {};
                lf_syntax_list.emplace_back().type = IR::AbstractSyntaxNode::Type::Return;
                break;
            }
            case StatementType::Unreachable:
                lf_current_block = nullptr;
                lf_insert_point = {};
                lf_syntax_list.emplace_back().type = IR::AbstractSyntaxNode::Type::Unreachable;
                break;
            default:
                UNREACHABLE_MSG("Statement type {}", u32(lf_stmt.type));
            }
        }
        if (lf_current_block) {
            if (lf_fallthrough_block) {
                lf_current_block->AddBranch(lf_fallthrough_block);
            } else {
                lf_syntax_list.emplace_back().type = IR::AbstractSyntaxNode::Type::Unreachable;
            }
        }
    }

    /// The block after `stmt`: the next code statement's, or a new empty block (a dummy flow
    /// block inserted as a code statement).
    IR::Block* MergeBlock(Statement& lf_parent, Statement& lf_stmt) {
        Tree& lf_tree = lf_stmt.up->children;
        Statement* lf_merge_stmt = TryFindForwardBlock(std::next(Tree::s_iterator_to(lf_stmt)), lf_tree.end());
        if (!lf_merge_stmt) {
            Block* const lf_flow_block = lf_flow_blocks.Create();
            lf_flow_block->is_dummy = true;
            IR::Block* const ir_block = NewBlock();
            lf_flow_block->ir_block = ir_block;
            ir_block->cfg_block = lf_flow_block;
            lf_merge_stmt = lf_stmt_pool.Create(lf_flow_block, &lf_parent);
            lf_parent.children.insert(std::next(Tree::s_iterator_to(lf_stmt)), *lf_merge_stmt);
        }
        return lf_merge_stmt->block->ir_block;
    }

    Pools& lf_pools;
    Common::ObjectPool<Statement>& lf_stmt_pool;
    Common::ObjectPool<Block>& lf_flow_blocks;
    IR::AbstractSyntaxList& lf_syntax_list;
};

} // namespace

IR::AbstractSyntaxList BuildASL(Pools& lf_pools, CFG& lf_cfg, Common::ObjectPool<Block>& lf_flow_blocks) {
    Common::ObjectPool<Statement> lf_stmt_pool{64};
    GotoPass lf_goto_pass{lf_cfg, lf_stmt_pool};
    IR::AbstractSyntaxList lf_syntax_list;
    TranslatePass{lf_pools, lf_stmt_pool, lf_flow_blocks, lf_goto_pass.RootStatement(), lf_syntax_list};
    return lf_syntax_list;
}

} // namespace Shader::Gcn
