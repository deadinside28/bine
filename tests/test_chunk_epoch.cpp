// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine BB_CHUNK_COHERENCE: the 64 KiB chunk epochs (gpu/memory/chunk_epoch.h): a bump moves the
// digest of exactly the ranges that touch its chunks, at chunk boundaries and for ranges
// straddling two or three chunks. No GPU, no runtime: the two runtime calls are stubbed.
#include <cassert>
#include <cstdio>
#include <cstdlib>

#include "memory/chunk_epoch.h"
#include "shim/bine_host_bridge.h"

namespace {
bool mock_trapped = true;

void RegisterMockGuestMemory() {
    BineGuestMemoryOps ops{};
    bine_guest_memory_ops_init(&ops);
    ops.set_chunk_bump_hook = +[](BineGuestRangeCallback) {};
    ops.trap_covered = +[](std::uint64_t, std::uint64_t) -> int {
        return mock_trapped ? 1 : 0;
    };
    BineHost::RegisterGuestMemory(&ops);
}
}

int main() {
    RegisterMockGuestMemory();
    unsetenv("BB_CHUNK_COHERENCE"); // default is Mode::On (=1)
    using namespace BbMem::ChunkEpoch;
    assert(GetMode() == Mode::On);
    Init();
    assert(table);
    constexpr VAddr C = u64{1} << Shift;
    constexpr VAddr base = 0x40'0000'0000 - 16 * C; // far from zero, below 2^40

    const auto digest = [&](VAddr a, u64 n) {
        assert(Covers(a, n));
        return Digest(a, n);
    };
    // One chunk: its last byte and the next chunk's first are different chunks.
    const u64 d0 = digest(base, C), d1 = digest(base + C, C);
    Bump(base + C - 1, 1);
    assert(digest(base, C) == d0 + 1 && digest(base + C, C) == d1);
    Bump(base + C, 1);
    assert(digest(base + C, C) == d1 + 1);
    // A bump of size 0 and out of the 2^40 space change nothing.
    Bump(base, 0);
    Bump(Limit, 64);
    Bump(Limit + 5 * C, C);
    assert(digest(base, C) == d0 + 1 && digest(base + C, C) == d1 + 1);

    // Straddle two chunks: a range ending at the byte before the boundary is one chunk.
    assert(Digest(base + 4096, C - 4096) == Digest(base, 1));
    const u64 two = digest(base + C - 8, 16);
    assert(two == digest(base, 1) + digest(base + C, 1));
    Bump(base + 3 * C, 1); // elsewhere
    assert(digest(base + C - 8, 16) == two);
    Bump(base + C - 8, 8); // the first of the two
    assert(digest(base + C - 8, 16) == two + 1);
    Bump(base + C, 8); // the second
    assert(digest(base + C - 8, 16) == two + 2);

    // Three chunks: a bump of the middle one only changes the digest; so does one on each end.
    const u64 three = digest(base + 5 * C - 1, C + 2);
    Bump(base + 6 * C, 1);
    assert(digest(base + 5 * C - 1, C + 2) == three + 1);
    Bump(base + 5 * C, 3 * C); // all three chunks at once: +3
    assert(digest(base + 5 * C - 1, C + 2) == three + 3); // chunks 5 and 6 of 5..7; chunk 7 is outside the range
    // A bump over a range touches each chunk of it once.
    const u64 before = digest(base + 10 * C, 4 * C);
    Bump(base + 10 * C + 100, 2 * C); // chunks 10, 11, 12
    assert(digest(base + 10 * C, 4 * C) == before + 3);
    assert(digest(base + 13 * C, C) == 0);

    // Coverage: not past 2^40, not over MaxDigestChunks, no u64 wraparound.
    assert(!Covers(Limit - 8, 16) && Covers(Limit - 8, 8));
    assert(!Covers(~VAddr{0} - 7, 16) && !Covers(base, ~u64{0}));
    assert(Covers(0, MaxDigestChunks * C) && !Covers(0, MaxDigestChunks * C + 1));
    const u64 tail_before = digest(Limit - C, C);
    Bump(Limit - C, ~u64{0});
    assert(digest(Limit - C, C) == tail_before + 1);

    // StampNow / CaptureStamp / StampHolds:
    // 1. Trapped == true -> stores Digest (no GlobalFlag), immune to unrelated chunks and global epoch.
    mock_trapped = true;
    BbMem::cpu_change_epoch.store(100, std::memory_order_release);
    const u64 s_trapped = StampNow(base, C);
    assert((s_trapped & GlobalFlag) == 0);
    assert(s_trapped == digest(base, C));
    assert(StampHolds(s_trapped, base, C));
    BbMem::cpu_change_epoch.fetch_add(50, std::memory_order_acq_rel); // unrelated global writes
    Bump(base + 2 * C, C);                                            // unrelated chunk write
    assert(StampHolds(s_trapped, base, C));

    // Invalidates immediately if the write trap lifts (even before any chunk bump) or if chunk bumps.
    mock_trapped = false;
    assert(!StampHolds(s_trapped, base, C));
    mock_trapped = true;
    assert(StampHolds(s_trapped, base, C));
    Bump(base + 128, 4);
    assert(!StampHolds(s_trapped, base, C));

    // 2. Trapped == false -> stores cpu_change_epoch | GlobalFlag, invalidated by global epoch.
    mock_trapped = false;
    const u64 s_global = StampNow(base, C);
    assert((s_global & GlobalFlag) != 0);
    assert(StampHolds(s_global, base, C));
    BbMem::cpu_change_epoch.fetch_add(1, std::memory_order_acq_rel);
    assert(!StampHolds(s_global, base, C));

    // 3. Uncovered (> MaxDigestChunks) falls back to GlobalFlag even when trapped.
    mock_trapped = true;
    const u64 s_huge = StampNow(0, MaxDigestChunks * C + C);
    assert((s_huge & GlobalFlag) != 0);
    assert(StampHolds(s_huge, 0, MaxDigestChunks * C + C));
    BbMem::cpu_change_epoch.fetch_add(1, std::memory_order_acq_rel);
    assert(!StampHolds(s_huge, 0, MaxDigestChunks * C + C));

    std::puts("chunk-epoch-test: ok");
    return 0;
}
