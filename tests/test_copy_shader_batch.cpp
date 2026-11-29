// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include <cassert>
#include <vector>
#include "render/copy_shader_batch.h"

int main() {
    using Vulkan::CopyShaderBatch;
    using Range = CopyShaderBatch::Range;

    CopyShaderBatch batch;
    const std::vector<Range> w1{{0x1000, 0x100}};
    const std::vector<Range> r1{{0x2000, 0x100}};
    assert(!batch.CanBatch(w1, r1)); // inactive batch cannot batch

    batch.Append(w1, r1, {0x3000, 12});
    assert(batch.active);

    // Simulate ResetBindings calling Reset() while recording is true: batch must survive
    batch.recording = true;
    batch.Reset();
    assert(batch.active);
    const std::vector<Range> w2{{0x4000, 0x100}};
    const std::vector<Range> r2{{0x5000, 0x100}};
    assert(batch.CanBatch(w2, r2, {0x6000, 12}));
    batch.Append(w2, r2, {0x6000, 12});
    assert(!batch.recording);

    // 3rd dispatch overlapping 1st dispatch must still be caught after 2nd dispatch appended
    const std::vector<Range> w3{{0x7000, 0x100}};
    const std::vector<Range> r3_raw{{0x1080, 0x40}};
    assert(!batch.CanBatch(w3, r3_raw));

    // WAW hazard: next writes to w2
    const std::vector<Range> w3_waw{{0x40f0, 0x20}};
    const std::vector<Range> r3_ok{{0x8000, 0x40}};
    assert(!batch.CanBatch(w3_waw, r3_ok));

    // WAR hazard: next writes to r1
    const std::vector<Range> w3_war{{0x2000, 0x10}};
    assert(!batch.CanBatch(w3_war, r3_ok));

    // RAW hazard via control buffer range: ctl_range overlaps w1
    assert(!batch.CanBatch(w3, r3_ok, {0x1000, 12}));

    // Adjacent non-overlapping ranges: [0x1000, 0x1100) and [0x1100, 0x1200)
    const std::vector<Range> w_adj{{0x1100, 0x100}};
    const std::vector<Range> r_adj{{0x2100, 0x100}};
    assert(batch.CanBatch(w_adj, r_adj));

    // Overflow-safe check near UINT64_MAX
    assert(!CopyShaderBatch::RangesOverlap({~0ull - 10, 10}, {~0ull - 20, 10}));
    assert(CopyShaderBatch::RangesOverlap({~0ull - 10, 10}, {~0ull - 15, 10}));

    // Reset clears batch
    batch.Reset();
    assert(!batch.active);
    assert(!batch.CanBatch(w2, r2));
    return 0;
}
