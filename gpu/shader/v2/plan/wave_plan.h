// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Platform-neutral Wave32 vs Wave64 subgroup width planner over SSA IR and RegisterModel.
// Works identically for GCN (native_wave_size=64 -> Wave32 RDNA/Metal simdgroup=32 lowering),
// DXIL [WaveSize(64)], and SPIR-V subgroup shaders without referencing any guest ISA headers.
#pragma once

#include "shader/core/stage_interface_desc.h"
#include "shader/v2/ir/program.h"

namespace GcnV2::Plan {

struct WavePlanOptions {
    /// Allow per-lane predicate masks in Vertex/Fragment shaders to run in 32-lane subgroups
    /// when every consumer only tests the current invocation's bit.
    bool allow_local_lane_masks = false;
    /// Optional selective Wave32 heuristic for Fragment shaders (require >= min_lane_regs
    /// distinct lane registers when there are no lifted branches and <4 exports).
    bool selective_fragment_floor = false;
    u32 min_lane_regs = 24;
    /// Optional pre-counted resource usage hints from frontend plan (0 = auto-scan IR).
    u32 swizzle_nodes = 0;
    u32 gds_uses = 0;
    u32 shared_uses = 0;
    u32 export_nodes = 0;
};

[[nodiscard]] bool RequiresWave64(const Ir::Program& program, Core::ShaderStage stage,
                                  const WavePlanOptions& opts = {}) noexcept;

} // namespace GcnV2::Plan
