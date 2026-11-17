// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_V2_READY_SRT_HOIST: a Ready module reads its SRT words through the guest page table at
// every use. A fragment program can run the same S_LOAD at several places (inlined helpers,
// repeated sharp reads), and every use costs a page check, a physical load and a branch. The
// address of a scalar load is wave uniform and, when its base is an entry value (user data,
// not a previous load), constant for the whole draw. Reading it once in the entry block and
// reusing the value therefore gives the same bits for every use, with one read instead of N.
#include "shader/v2/spirv/spirv_builder.h"

#include <compare>
#include <map>
#include <tuple>

namespace GcnV2::Spirv {
namespace {
struct HoistKey {
    u32 address = Ir::NoValue;
    u32 offset = 0;
    u32 words = 0;

    [[nodiscard]] auto operator<=>(const HoistKey&) const = default;
};
} // namespace

std::array<Sirit::Id, 8> Builder::ReadySrtHoisted(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    std::array<Sirit::Id, 8> out{};
    if (ready_srt_hoist_.empty() || ready_srt_hoist_emitting_ ||
        mem.kind != Ir::MemKind::ScalarLoad || mem.resource_arg != Ir::NoArg ||
        mem.address_arg == Ir::NoArg || mem.address_arg >= inst.args.size()) {
        return out;
    }
    const u32 address = inst.args[mem.address_arg];
    for (const ReadySrtHoistEntry& entry : ready_srt_hoist_) {
        if (entry.address == address && entry.offset == mem.offset && entry.words == mem.words) {
            return entry.values;
        }
    }
    return out;
}

void Builder::EmitReadySrtHoist() {
    if (ready_ == nullptr || !ready_->srt_hoist || ready_srt_hoist_emitting_) {
        return;
    }
    // The same word can be read from a different SSA value that only copies the entry base;
    // the copy is not hoisted, so each such base is its own key, as in the original program.
    std::map<HoistKey, u32> counts;
    std::vector<std::pair<HoistKey, const Ir::Inst*>> repeated;
    for (const Ir::Block& block : program_.blocks) {
        for (const Ir::Inst& inst : block.insts) {
            if (!Ir::IsMemoryOp(inst.op) || inst.imm >= program_.mem.size()) {
                continue;
            }
            const Ir::MemInfo& mem = program_.mem[inst.imm];
            if (mem.kind != Ir::MemKind::ScalarLoad || mem.resource_arg != Ir::NoArg ||
                mem.address_arg == Ir::NoArg || mem.address_arg >= inst.args.size() ||
                mem.offset_arg != Ir::NoArg || mem.word != 0 || mem.words == 0 ||
                mem.words > 8) {
                continue;
            }
            const u32 address = inst.args[mem.address_arg];
            if (address == Ir::NoValue || address >= program_.values.size() ||
                program_.Value(address).kind != Ir::ValueKind::Entry) {
                // A base produced by an earlier load is not available in the entry block, and
                // one produced by ALU in a guest block does not dominate its first block.
                continue;
            }
            const HoistKey key{address, mem.offset, mem.words};
            if (++counts[key] == 2) {
                repeated.emplace_back(key, &inst);
            }
        }
    }
    if (repeated.empty()) {
        return;
    }
    ready_srt_hoist_emitting_ = true;
    const auto u64_type = T(Basic::U64);
    for (const auto& [key, inst] : repeated) {
        const Ir::MemInfo& mem = program_.mem[inst->imm];
        std::array<Sirit::Id, 8> values{};
        // BB_V2_READY_SRT_DIRECT's wide reader also pays one walk per 16-byte chunk, but only
        // once here rather than at every use; the per-dword reader is the fallback for a run
        // the wide reader does not take (one word, unaligned, or a diagnostic cost variant).
        if (ready_->srt_direct && ready_->ReadsRealData() && mem.words >= 2) {
            values = ReadySrtWords(*inst, mem, ConstU32(mem.offset), mem.words, false);
        }
        if (values[0].value == 0) {
            const auto base = module_.OpBitwiseAnd(
                u64_type, AsU64(Value(inst->args[mem.address_arg])),
                ConstU64(0xFFFFFFFFFFFFull));
            for (u32 word = 0; word < mem.words; ++word) {
                const auto address = module_.OpIAdd(
                    u64_type, base, ConstU64(u64(mem.offset) + u64(word) * 4u));
                values[word] = ReadyRead(address, 4);
            }
        }
        ready_srt_hoist_.push_back({key.address, key.offset, key.words, values});
    }
    ready_srt_hoist_emitting_ = false;
}

} // namespace GcnV2::Spirv
