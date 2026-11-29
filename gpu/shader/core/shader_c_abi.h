// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Monorepo C++ unwrap/convert helpers over `BineShaderCoreApi` (`bine/shader_frontend_abi.h`).
// Strictly owned by `bine_shader_core`: NOT included by `gpu/platforms/ps4/`.
#pragma once

#include <memory>

#include "bine/shader_frontend_abi.h"
#include "shader/v2/cfg/cfg.h"
#include "shader/v2/cfg/dominators.h"
#include "shader/v2/cfg/exec_lift.h"
#include "shader/v2/cfg/flow_inst.h"
#include "shader/v2/cfg/loops.h"
#include "shader/v2/cfg/structure.h"
#include "shader/v2/ir/program.h"
#include "shader/v2/ir/register_model.h"
#include "shader/v2/plan/motion_plan.h"
#include "shader/v2/plan/upscale_hints.h"

namespace GcnV2::CoreAbi {

[[nodiscard]] const Ir::Program& UnwrapIr(const BineShaderIrOpaque* handle) noexcept;
[[nodiscard]] Ir::Program& UnwrapIr(BineShaderIrHandle handle) noexcept;

[[nodiscard]] const Cfg::Program& UnwrapCfg(const BineShaderCfgOpaque* handle) noexcept;
[[nodiscard]] const Cfg::Dominators& UnwrapDominators(const BineShaderCfgOpaque* handle) noexcept;
[[nodiscard]] const Cfg::Tree& UnwrapTree(const BineShaderCfgOpaque* handle) noexcept;
[[nodiscard]] const Cfg::ExecLiftInfo& UnwrapExecLift(const BineShaderCfgOpaque* handle) noexcept;

struct IrHandleDeleter {
    void operator()(BineShaderIrHandle h) const noexcept;
};
using ScopedExternalIr = std::unique_ptr<BineShaderIrOpaque, IrHandleDeleter>;

/// Non-owning handle adapter so existing monorepo C++ tests can drive C-ABI builders into a
/// caller-owned `GcnV2::Ir::Program`.
[[nodiscard]] ScopedExternalIr WrapExternalIr(Ir::Program& program);

/// Owned CFG handle copy for monorepo tests mixing legacy `Cfg::*` structs with PS4 C-ABI calls.
[[nodiscard]] BineShaderCfgHandle WrapCfgCopy(const Cfg::Program& cfg,
                                              const Cfg::Dominators& dominators,
                                              const Cfg::Tree& tree);

[[nodiscard]] Cfg::FlowInst ToCfgFlowInst(const BineCfgFlowInst& src) noexcept;
[[nodiscard]] std::vector<Cfg::FlowInst> ToCfgFlowInsts(std::span<const BineCfgFlowInst> src);

[[nodiscard]] Plan::MotionPlan ToMotionPlan(const BineShaderMotionPlan& src) noexcept;
[[nodiscard]] BineShaderMotionPlan FromMotionPlan(const Plan::MotionPlan& src) noexcept;

[[nodiscard]] Plan::UpscaleHints ToUpscaleHints(const BineShaderUpscaleHints& src) noexcept;
[[nodiscard]] BineShaderUpscaleHints FromUpscaleHints(const Plan::UpscaleHints& src) noexcept;

[[nodiscard]] Ir::RegisterModel ToRegisterModel(const BineShaderRegisterModel& src) noexcept;

} // namespace GcnV2::CoreAbi
