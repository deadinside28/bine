// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine: the set-1 slot rules (gpu/render/bindless_index_pool.h). A slot is reused only after the
// GPU passed the tick at which its key was released: a command buffer recorded earlier may still
// name it, and the descriptor is cleared before the index is handed out again.
#include "render/bindless_index_pool.h"

#include <cassert>
#include <cstdio>
#include <vector>

int main() {
    using Vulkan::Bindless::IndexPool;
    using Vulkan::Bindless::InvalidIndex;

    // Slot 0 is the null descriptor; the pool hands out the free slots above it.
    {
        IndexPool pool{8};
        assert(pool.Capacity() == 8);
        assert(pool.LiveCount() == 1);
        assert(pool.IsLive(0));
        assert(pool.Find(0) == 0);
        assert(pool.ReleaseKey(0, 1) == InvalidIndex);
    }

    // One live slot per key: the same key returns the same index, a new key another one.
    {
        IndexPool pool{8};
        bool created = false;
        const u32 a = pool.Acquire(100, &created);
        assert(a != InvalidIndex && a != 0 && created);
        const u32 again = pool.Acquire(100, &created);
        assert(again == a && !created);
        const u32 b = pool.Acquire(101, &created);
        assert(b != a && created);
        assert(pool.Find(100) == a && pool.Find(101) == b);
        assert(pool.LiveCount() == 3);
    }

    // A released slot is not reusable before the GPU passed its retirement tick, and Collect
    // reports it so the caller clears the descriptor before the index is reused.
    {
        IndexPool pool{4};
        bool created = false;
        const u32 a = pool.Acquire(7, &created);
        assert(a == 1); // the lowest free slot is handed out first
        assert(pool.ReleaseKey(7, 10) == a);
        assert(!pool.IsLive(a));
        assert(pool.RetireTick(a) == 10);
        std::vector<u32> freed;
        pool.Collect(9, &freed);
        assert(freed.empty());
        assert(pool.Acquire(9, &created) == 2);
        pool.Collect(10, &freed);
        assert(freed.size() == 1 && freed[0] == a);
        assert(!pool.IsLive(a));
        // The freed slot is handed out again only after the clear, by the caller.
        assert(pool.Acquire(11, &created) == a);
    }

    // One view in two layouts holds two elements (step 2: the descriptor of the element a draw
    // already named is never rewritten when the image changes layout); the same layout again is
    // the same element, and ReleaseKey names the element to clear at once.
    {
        IndexPool pool{8};
        bool created = false;
        const u64 view = 7;
        const u32 sampled = pool.Acquire((view << 32) | 2, &created);
        assert(created && sampled != InvalidIndex);
        const u32 general = pool.Acquire((view << 32) | 1, &created);
        assert(created && general != sampled);
        assert(pool.Acquire((view << 32) | 2, &created) == sampled && !created);
        assert(pool.LiveCount() == 3);
        std::vector<u32> freed;
        assert(pool.ReleaseKey((view << 32) | 2, 4) == sampled);
        assert(pool.ReleaseKey((view << 32) | 1, 4) == general);
        pool.Collect(3, &freed);
        assert(freed.empty());
        pool.Collect(4, &freed);
        assert(freed.size() == 2);
    }

    // A full pool refuses: the caller pushes the null index and the draw still names slot 0.
    {
        IndexPool pool{3};
        bool created = false;
        assert(pool.Acquire(1, &created) != InvalidIndex);
        assert(pool.Acquire(2, &created) != InvalidIndex);
        assert(pool.Acquire(3, &created) == InvalidIndex);
        assert(pool.ReleaseKey(1, 2) != InvalidIndex);
        assert(pool.Acquire(4, &created) == InvalidIndex); // not collected
        std::vector<u32> freed;
        pool.Collect(2, &freed);
        assert(freed.size() == 1);
        assert(pool.Acquire(4, &created) != InvalidIndex);
    }

    std::printf("bindless-index-pool-test: ok\n");
    return 0;
}
