// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_V2_READY_UNIFORM_READS: a GCN scalar load (S_LOAD/SRT) is wave uniform, but the Ready
// reader's page table and physical loads are ordinary SSBO/BDA accesses. The driver's
// divergence analysis cannot see that the SRT base came from a uniform per-draw table, so it
// emits a vector load, a divergent page-cache branch and a second vector load for every pixel.
// Broadcasting the address and the read word through the subgroup's first lane gives the
// driver a uniform value: the page check becomes a scalar branch and the loads can use its
// scalar path. Only reads known uniform at translation time take this route; a buffer read
// with a lane-varying address keeps the per-lane page walk.
#include "shader/v2/spirv/spirv_builder.h"

namespace GcnV2::Spirv {

Sirit::Id Builder::ReadyUniform(Sirit::Id value) {
    if (ready_ == nullptr || !ready_->uniform_reads || ready_->cost != 0 ||
        value.value == 0) {
        return value;
    }
    const Sirit::Id type = SpvTypeOf(value);
    if (type.value == 0) {
        return value;
    }
    module_.AddCapability(spv::Capability::GroupNonUniform);
    const Sirit::Id scope = ConstU32(u32(spv::Scope::Subgroup));
    return NoteType(module_.OpGroupNonUniformBroadcastFirst(type, scope, value), type);
}

} // namespace GcnV2::Spirv
