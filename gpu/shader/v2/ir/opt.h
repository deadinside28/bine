// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bbport translator v2: platform-neutral SSA optimization pass (trivial/dead Phi pruning,
// algebraic & copy/pair simplifications, per-block pure ALU CSE, and root-based DCE).
#pragma once

#include "shader/v2/ir/program.h"

namespace GcnV2::Ir {

/// Simplifies trivial and dead Phis, folds copies and 64-bit pair roundtrips, performs
/// block-local CSE on pure ALU nodes, and eliminates dead pure ALU instructions.
/// Preserves memory instructions, region markers, and instruction slot indices (`Op::Nop`).
void OptimizeProgram(Program& program);

} // namespace GcnV2::Ir
