// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator: the IR passes, in the order the translator runs them (recompiler.cpp).
#pragma once

#include "shader/ir/basic_block.h"
#include "shader/ir/program.h"
#include "shader/ir/passes/resource_pass.h"

namespace Shader {
struct Profile;
/// NVIDIA's clip distance interpolation is broken: fragment shaders discard instead.
void InjectClipDistanceAttributes(IR::Program& bine_program, RuntimeInfo& bine_runtimeInfo);
} // namespace Shader

namespace Shader::Optimization {

void SsaRewritePass(IR::Program& bine_program);
void SsaRepairPass(IR::Program& bine_program);
void PhiSimplificationPass(IR::Program& bine_program);
void InverseBallotEliminationPass(IR::Program& bine_program);
void LowerWave64BallotPass(IR::Program& bine_program, const RuntimeInfo& bine_runtimeInfo,
                           const Profile& bine_profile);
void LowerHardwareIntrinsics(IR::Program& bine_program);
void LowerPhisToRegsPass(IR::Program& bine_program);
void DeadCodeEliminationPass(IR::Program& bine_program);
/// Exact integers from interpolated float varyings on GPUs without manual interpolation.
void InterpolatedIntegerPass(IR::Program& bine_program);
void ConstantPropagationPass(IR::BlockList& bine_program);
void FlattenExtendedUserdataPass(IR::Program& bine_program);
void ReadLaneEliminationPass(IR::Program& bine_program);
ResourceDiscoveryList ResourceDiscoverPass(IR::Program& bine_program, const Profile& bine_profile);
void ResourcePatchingPass(Shader::Info& bine_info, const ResourceDiscoveryList& bine_sharpUsages,
                          const Profile& bine_profile);
void CollectShaderInfoPass(IR::Program& bine_program, const Profile& bine_profile);
void LowerBufferFormatToRaw(IR::Program& bine_program);
void LowerUserClipPlanes(IR::Program& bine_program, const RuntimeInfo& bine_runtimeInfo);
void LowerFp64ToFp32(IR::Program& bine_program);
void RingAccessElimination(const IR::Program& bine_program, const RuntimeInfo& bine_runtimeInfo);
void TessellationPreprocess(IR::Program& bine_program, RuntimeInfo& bine_runtimeInfo);
void HullShaderTransform(IR::Program& bine_program, const RuntimeInfo& bine_runtimeInfo);
void DomainShaderTransform(const IR::Program& bine_program, const RuntimeInfo& bine_runtimeInfo);
void SharedMemoryBarrierPass(IR::Program& bine_program, const RuntimeInfo& bine_runtimeInfo,
                             const Profile& bine_profile);
void SharedMemorySimplifyPass(IR::Program& bine_program, const Profile& bine_profile);
void SharedMemoryToStoragePass(IR::Program& bine_program, const RuntimeInfo& bine_runtimeInfo,
                               const Profile& bine_profile);

} // namespace Shader::Optimization
