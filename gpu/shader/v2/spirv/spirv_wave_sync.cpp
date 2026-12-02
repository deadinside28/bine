// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "shader/v2/host.h"
#include "shader/v2/spirv/spirv_builder.h"

namespace GcnV2::Spirv {

void Builder::AnalyzeWaveSync() {
    wave_sync_needed_ = false;
    wave_ballot_needed_ = false;
    if (!SplitComputeWave()) {
        return;
    }
    bool needs_shuffle = stage_interface_.swizzle_nodes != 0;
    bool needs_ballot = false;
    for (const auto& block : program_.blocks) {
        for (const auto& inst : block.insts) {
            switch (inst.op) {
            case Ir::Op::ReadLane:
            case Ir::Op::ReadFirstLane:
                needs_shuffle = true;
                break;
            case Ir::Op::DataAppend:
            case Ir::Op::DataConsume:
                needs_shuffle = true;
                needs_ballot = true;
                break;
            case Ir::Op::Ballot: {
                const auto args = program_.Args(inst);
                bool is_const = false;
                if (!args.empty() && args[0] < program_.values.size()) {
                    const auto& val = program_.Value(args[0]);
                    if (val.kind == Ir::ValueKind::Inst && val.block < program_.blocks.size() &&
                        val.index < program_.blocks[val.block].insts.size() &&
                        program_.blocks[val.block].insts[val.index].op == Ir::Op::Const) {
                        is_const = true;
                    }
                }
                if (!is_const) {
                    needs_ballot = true;
                }
                break;
            }
            default:
                if (Ir::IsMemoryOp(inst.op) && inst.imm < program_.mem.size()) {
                    const auto kind = program_.mem[inst.imm].kind;
                    if (kind == Ir::MemKind::Swizzle) {
                        needs_shuffle = true;
                    } else if (kind == Ir::MemKind::DataAppend ||
                               kind == Ir::MemKind::DataConsume) {
                        needs_shuffle = true;
                        needs_ballot = true;
                    }
                }
                break;
            }
        }
    }
    wave_ballot_needed_ = needs_ballot && !V2EnvOff("BB_V2_FAST_SPLIT_BALLOT");
    if (V2EnvOff("BB_V2_COND_WAVE_SYNC")) {
        wave_sync_needed_ = true;
        return;
    }
    wave_sync_needed_ = needs_shuffle || needs_ballot;
}

void Builder::InitWaveSync() {
    if (!NeedsWaveSync()) {
        return;
    }
    const u32 threads = stage_interface_.local_size[0] * stage_interface_.local_size[1] *
                        stage_interface_.local_size[2];
    const u32 waves = (threads + 63u) / 64u;
    const bool need_phases = threads > 32;
    const bool need_ballots = NeedsWaveBallotSync() && waves != 0;
    if (!need_phases && !need_ballots) {
        return;
    }
    const auto u32_type = T(Basic::U32);
    const auto wg_u32_ptr = Ptr(spv::StorageClass::Workgroup, u32_type);
    if (need_phases) {
        const auto array = module_.TypeArray(u32_type, ConstU32(waves));
        wave_counters_ = module_.AddGlobalVariable(Ptr(spv::StorageClass::Workgroup, array),
                                                   spv::StorageClass::Workgroup);
        module_.Name(wave_counters_, "wave64_phases");
        wave_phase_ = module_.AddLocalVariable(Ptr(spv::StorageClass::Function, u32_type),
                                               spv::StorageClass::Function, ConstU32(0));
        module_.Name(wave_phase_, "wave64_phase");
    }
    if (need_ballots) {
        const auto ballot_array = module_.TypeArray(u32_type, ConstU32(waves * 6u));
        wave_ballots_ = module_.AddGlobalVariable(
            Ptr(spv::StorageClass::Workgroup, ballot_array), spv::StorageClass::Workgroup);
        module_.Name(wave_ballots_, "wave64_ballots");
        wave_ballot_slot_ = module_.AddLocalVariable(
            Ptr(spv::StorageClass::Function, u32_type), spv::StorageClass::Function,
            ConstU32(0));
        module_.Name(wave_ballot_slot_, "wave64_ballot_slot");
    }
    const auto linear = LocalLinearId();
    const auto wave = module_.OpShiftRightLogical(u32_type, linear, ConstU32(6));
    const auto lane = module_.OpBitwiseAnd(u32_type, linear, ConstU32(63));
    const auto init = module_.OpLabel();
    const auto done = module_.OpLabel();
    const auto leader = module_.OpIEqual(T(Basic::Bool), lane, ConstU32(0));
    module_.OpSelectionMerge(done, spv::SelectionControlMask::MaskNone);
    module_.OpBranchConditional(leader, init, done);
    AddLabel(init);
    if (need_phases) {
        const auto pointer = module_.OpAccessChain(wg_u32_ptr, wave_counters_, wave);
        module_.OpStore(pointer, ConstU32(0));
    }
    if (need_ballots) {
        const auto slot0_base = module_.OpIMul(u32_type, wave, ConstU32(6u));
        const auto slot0_hi = module_.OpIAdd(u32_type, slot0_base, ConstU32(1u));
        module_.OpStore(module_.OpAccessChain(wg_u32_ptr, wave_ballots_, slot0_base),
                        ConstU32(0));
        module_.OpStore(module_.OpAccessChain(wg_u32_ptr, wave_ballots_, slot0_hi),
                        ConstU32(0));
    }
    module_.OpBranch(done);
    AddLabel(done);
    entry_label_ = done;
    // This is before the guest CFG: all invocations initialise their wave's slots once.
    if (need_phases) {
        (void)EmitBarrier();
    } else {
        module_.AddCapability(spv::Capability::GroupNonUniform);
        const auto acq_rel = ConstU32(u32(spv::MemorySemanticsMask::AcquireRelease) |
                                      u32(spv::MemorySemanticsMask::WorkgroupMemory));
        module_.OpControlBarrier(ConstU32(u32(spv::Scope::Subgroup)),
                                 ConstU32(u32(spv::Scope::Workgroup)), acq_rel);
    }
}

void Builder::WaveRendezvous() {
    const u32 threads = stage_interface_.local_size[0] * stage_interface_.local_size[1] *
                        stage_interface_.local_size[2];
    const auto scope = ConstU32(u32(spv::Scope::Workgroup));
    const auto acq_rel = ConstU32(u32(spv::MemorySemanticsMask::AcquireRelease) |
                                   u32(spv::MemorySemanticsMask::WorkgroupMemory));
    const auto single = [&] {
        module_.AddCapability(spv::Capability::GroupNonUniform);
        module_.OpControlBarrier(ConstU32(u32(spv::Scope::Subgroup)), scope, acq_rel);
    };
    if (threads <= 32) {
        single();
        return;
    }
    const auto linear = LocalLinearId();
    const auto wave = module_.OpShiftRightLogical(T(Basic::U32), linear, ConstU32(6));
    const auto pointer = module_.OpAccessChain(Ptr(spv::StorageClass::Workgroup, T(Basic::U32)),
                                              wave_counters_, wave);
    auto participants = ConstU32(64);
    if (threads % 64 != 0) {
        const auto last = module_.OpIEqual(T(Basic::Bool), wave, ConstU32(threads / 64));
        participants = module_.OpSelect(T(Basic::U32), last, ConstU32(threads % 64), participants);
    }
    Sirit::Id join{};
    if (threads % 64 != 0 && threads % 64 <= 32) {
        const auto one = module_.OpLabel();
        const auto pair = module_.OpLabel();
        join = module_.OpLabel();
        const auto one_subgroup = module_.OpULessThanEqual(T(Basic::Bool), participants, ConstU32(32));
        module_.OpSelectionMerge(join, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(one_subgroup, one, pair);
        AddLabel(one);
        single();
        module_.OpBranch(join);
        AddLabel(pair);
    }
    // Count invocations rather than elected subgroup leaders: the logical wave is defined by
    // linear LocalInvocationId, independent of the driver's subgroup lane numbering. Only
    // this logical wave touches this counter; different waves may execute different CFG arms.
    const auto phase = module_.OpIAdd(T(Basic::U32), module_.OpLoad(T(Basic::U32), wave_phase_), participants);
    module_.OpStore(wave_phase_, phase);
    module_.OpAtomicIAdd(T(Basic::U32), pointer, scope, acq_rel, ConstU32(1));
    const auto header = module_.OpLabel();
    const auto poll = module_.OpLabel();
    const auto next = module_.OpLabel();
    const auto done = module_.OpLabel();
    module_.OpBranch(header);
    AddLabel(header);
    module_.OpLoopMerge(done, next, spv::LoopControlMask::MaskNone);
    module_.OpBranch(poll);
    AddLabel(poll);
    const auto count = module_.OpAtomicLoad(T(Basic::U32), pointer, scope,
        ConstU32(u32(spv::MemorySemanticsMask::Acquire) | u32(spv::MemorySemanticsMask::WorkgroupMemory)));
    // Faster lanes can enter the next phase, but cannot finish it without this invocation.
    // The lead is at most 63; a modular comparison also handles 32-bit counter wrap without ABA.
    const auto delta = module_.OpISub(T(Basic::U32), count, phase);
    const auto reached = module_.OpIEqual(T(Basic::Bool),
        module_.OpBitwiseAnd(T(Basic::U32), delta, ConstU32(0x80000000u)), ConstU32(0));
    module_.OpBranchConditional(reached, done, next);
    AddLabel(next);
    module_.OpBranch(header);
    AddLabel(done);
    if (join.value != 0) {
        module_.OpBranch(join);
        AddLabel(join);
    } else {
        join = done;
    }
    block_exit_labels_[current_block_] = join;
}

} // namespace GcnV2::Spirv
