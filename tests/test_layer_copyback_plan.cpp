// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine BB_LAYER_MEMORY (findings 2, 3): the pure copy-back plan (gpu/layer/layer_copyback_plan.h):
// a range crossing guest chunk boundaries is cut where a buffer to copy through ends, a piece
// with no mapping stays marked, and only a block whole inside one writable mapping may be
// write-trapped. No GPU, no runtime.
#include <algorithm>
#include <cassert>
#include <cstdio>

#include "layer/layer_copyback_plan.h"

namespace {
constexpr u64 C = 64 * 1024;
constexpr u64 base = 0x2000'0000'0000;
} // namespace

int main() {
    using namespace BbLayer;
    // Nothing to copy: no piece at all (the caller subtracts nothing).
    assert(PlanCopyBack(base, 0, [](u64, u64) { return u64{0}; }).empty());

    // One mapping over the whole range: one copyable piece, not the whole block.
    {
        const auto plan = PlanCopyBack(base + 0x40, 3 * C, [](u64, u64 left) { return left; });
        assert(plan.size() == 1 && plan[0].copyable && plan[0].from == base + 0x40 &&
               plan[0].size == 3 * C);
    }
    // Two guest chunks touching: a piece each (a buffer serves one chunk).
    {
        const auto resolve = [](u64 at, u64 left) {
            return at == base ? std::min(left, C) : std::min(left, 2 * C);
        };
        const auto plan = PlanCopyBack(base, 3 * C, resolve);
        assert(plan.size() == 2);
        assert(plan[0].copyable && plan[0].from == base && plan[0].size == C);
        assert(plan[1].copyable && plan[1].from == base + C && plan[1].size == 2 * C);
    }
    // A hole after the first mapping: its piece is kept whole (marked), never copied half.
    {
        const auto resolve = [](u64 at, u64 left) {
            return at == base ? std::min(left, C) : u64{0};
        };
        const auto plan = PlanCopyBack(base, 2 * C, resolve);
        assert(plan.size() == 2);
        assert(plan[0].copyable && plan[0].size == C);
        assert(!plan[1].copyable && plan[1].from == base + C && plan[1].size == C);
    }
    // A hole that ends: the mapping after it is still found (the hole used to eat the rest).
    {
        const auto resolve = [](u64 at, u64 left) {
            if (at == base) {
                return std::min(left, C);
            }
            if (at < base + 2 * C) {
                return u64{0};
            }
            return std::min(left, C);
        };
        const auto plan = PlanCopyBack(base, 3 * C, resolve);
        assert(plan.size() == 3);
        assert(plan[0].copyable && plan[0].size == C);
        assert(!plan[1].copyable && plan[1].from == base + C && plan[1].size == C);
        assert(plan[2].copyable && plan[2].from == base + 2 * C && plan[2].size == C);
    }
    // Unmapped all through: one piece, kept.
    {
        const auto plan = PlanCopyBack(base, C, [](u64, u64) { return u64{0}; });
        assert(plan.size() == 1 && !plan[0].copyable && plan[0].from == base && plan[0].size == C);
    }
    // A resolver answering past the range is clamped to it (no piece past its end).
    {
        const auto plan = PlanCopyBack(base, 100, [](u64, u64 left) { return left + 4096; });
        assert(plan.size() == 1 && plan[0].copyable && plan[0].size == 100);
    }
    // The plan covers the range exactly, in order, with no gaps or overlaps.
    {
        const auto resolve = [](u64 at, u64 left) {
            const u64 odd = 4096 + (at - base) % (3 * C);
            return at < base + 4 * C ? std::min(left, odd) : u64{0};
        };
        const auto plan = PlanCopyBack(base, 6 * C, resolve);
        u64 at = base;
        for (const auto& piece : plan) {
            assert(piece.from == at && piece.size != 0);
            at += piece.size;
        }
        assert(at == base + 6 * C);
    }

    // Promotion (finding 3): only a block whole in one writable mapping is trappable.
    assert(BlockTrapArmable(0x2, base + C, base, C));
    assert(BlockTrapArmable(0x6, base + 4 * C, base, C)); // read+write, room above
    assert(!BlockTrapArmable(0x0, base + C, base, C));      // not writable by the CPU
    assert(!BlockTrapArmable(0x4, base + C, base, C));      // read-only
    assert(!BlockTrapArmable(0x2, base + C - 1, base, C));  // the block crosses the end
    assert(!BlockTrapArmable(0x2, base, base, C));          // mapping ends at the block's start

    // (finding 2) A demotion that cannot wait for its copy-back may be deferred only where the
    // caller does not need the block in place at once; a written binding/command write may not.
    assert(!DeferDemote(0) && !DeferDemote(1) && !DeferDemote(2));
    assert(DeferDemote(3) && DeferDemote(4));
    assert(!DeferDemote(5)); // unmap: no copy at all
    assert(DeferDemote(6) && DeferDemote(7));
    std::puts("layer copy-back plan: OK");
    return 0;
}
