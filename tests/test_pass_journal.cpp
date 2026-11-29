// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "render/pass_journal_state.h"

#include <cassert>
#include <cstdio>
#include <limits>

using namespace Vulkan::PassJournal;
constexpr std::uint64_t Address = 0x100000000;
constexpr std::uintptr_t Backing = 17;

static void Ordered() {
    History h;
    h.Open(1); h.Open(2);
    h.Note(1, Kind::ImageUpload, Address, 4096, Backing);
    h.Note(1, Kind::ImageRead, Address, 4096, Backing);
    h.Note(1, Kind::ImageWrite, Address, 4096, Backing);
    auto a = h.Stitch(1);
    h.Note(2, Kind::ImageRead, Address, 4096, Backing);
    auto b = h.Stitch(2);
    assert(a.uploads == 1 && a.reads == 1 && a.writes == 1);
    assert(a.stale_uploads + a.unpublished_uploads + a.future_writes == 0);
    assert(b.stale_uploads + b.unpublished_uploads + b.future_writes == 0);
    h.Clear();
}

static void StaleCopySurvivesEarlierStitches() {
    History h;
    h.Open(1); h.Open(2); h.Open(3);
    // Pass 3 starts first, but its upload is not recorded until after passes 1 and 2 stitch.
    // Pruning the write journal at either earlier stitch would lose this dependency.
    h.Note(3, Kind::ImageRead, Address, 4096, Backing);
    h.Note(1, Kind::ImageWrite, Address, 4096, Backing);
    h.Stitch(1);
    h.Note(2, Kind::ImageUpload, Address + 8192, 4096, Backing + 1);
    h.Stitch(2);
    h.Note(3, Kind::ImageUpload, Address, 4096, Backing);
    // This upload was actually observed after the write; it is not a stale-copy decision.
    auto a = h.Stitch(3);
    assert(a.stale_uploads == 0);
    h.Clear();

    h.Open(4); h.Open(5); h.Open(6);
    h.Note(6, Kind::ImageUpload, Address, 4096, Backing);
    h.Note(4, Kind::ImageWrite, Address, 4096, Backing);
    h.Stitch(4);
    h.Note(5, Kind::ImageUpload, Address + 8192, 4096, Backing + 1);
    h.Stitch(5);
    auto b = h.Stitch(6);
    assert(b.stale_uploads == 1 && b.aliases == 0);
    h.Clear();
}

static void UploadPublishedBeforeItsGpuCommands() {
    History h;
    h.Open(1); h.Open(2);
    // Later pass clears Dirty while recording its copy. Earlier pass sees clean metadata, but
    // on the GPU its read precedes the copy. Dropping later stale copies alone cannot fix this.
    h.Note(2, Kind::ImageUpload, Address, 4096, Backing);
    h.Note(1, Kind::ImageRead, Address, 4096, Backing);
    auto a = h.Stitch(1);
    assert(a.unpublished_uploads == 1);
    assert(a.examples.front().same_backing);
    h.Stitch(2);
    h.Clear();
}

static void FutureMetadataAndAliases() {
    History h;
    h.Open(1); h.Open(2);
    h.Note(2, Kind::ImageWrite, Address + 1024, 8192, Backing + 1);
    h.Note(1, Kind::ImageRead, Address, 4096, Backing);
    auto a = h.Stitch(1);
    assert(a.future_writes == 1 && a.aliases == 1);
    assert(!a.examples.front().same_backing);
    h.Stitch(2);
    h.Clear();

    h.Open(3); h.Open(4);
    h.Note(4, Kind::ImageUpload, Address, 4096, Backing);
    h.Note(3, Kind::BufferWrite, Address + 4000, 1024);
    h.Stitch(3);
    auto b = h.Stitch(4);
    assert(b.stale_uploads == 1 && b.aliases == 0);
    h.Clear();
}

static void RangesAndRepeatedReads() {
    History h;
    h.Open(1); h.Open(2);
    constexpr auto Page = std::uint64_t{1} << 21;
    h.Note(1, Kind::ImageRead, Page - 8, 16, Backing);
    h.Note(2, Kind::ImageUpload, Page - 8, 16, Backing);
    // Coalescing must retain the last read, and a range crossing two index pages is one event.
    h.Note(1, Kind::ImageRead, Page - 8, 16, Backing);
    h.Note(2, Kind::ImageUpload, Page + 8, 16, Backing + 1); // adjacent, no overlap
    h.Note(1, Kind::ImageRead, Page, 0, Backing); // no bytes
    auto a = h.Stitch(1);
    assert(a.reads == 1 && a.unpublished_uploads == 1 && a.aliases == 0);
    h.Stitch(2);
    h.Clear();
}

static void LargeAndOverflowingRanges() {
    History h;
    h.Open(1); h.Open(2);
    constexpr auto Max = std::numeric_limits<std::uint64_t>::max();
    h.Note(2, Kind::ImageUpload, Max - 15, 1024, Backing);
    h.Note(1, Kind::ImageRead, Max, 1, Backing);
    h.Note(2, Kind::ImageUpload, 0, Max, Backing + 1); // wide index entry, no page explosion
    h.Note(1, Kind::ImageRead, 64, 1, Backing + 1);
    auto a = h.Stitch(1);
    assert(a.unpublished_uploads == 2);
    h.Stitch(2);
    h.Clear();
    h.Open(3); h.Stitch(3); h.Clear(); // empty pass and no history carried across drains
    h.Open(4); h.Note(4, Kind::ImageRead, Address, 1, Backing);
    assert(h.Stitch(4).unpublished_uploads == 0);
    h.Clear();
}

static void RareUploadRemainsVisible() {
    History h;
    h.Open(1); h.Open(2);
    for (unsigned i = 0; i < 10; ++i) {
        h.Note(2, Kind::ImageWrite, Address + i * 4096, 4096, Backing + i);
        h.Note(1, Kind::ImageRead, Address + i * 4096, 4096, Backing + i);
    }
    h.Note(2, Kind::ImageUpload, Address + 65536, 4096, Backing + 20);
    h.Note(1, Kind::ImageRead, Address + 65536, 4096, Backing + 20);
    auto a = h.Stitch(1);
    assert(a.future_writes == 10 && a.unpublished_uploads == 1);
    bool found = false;
    for (const auto& e : a.examples) {
        found |= e.hazard == Hazard::UnpublishedUpload;
    }
    assert(found); // a rare upload cannot be hidden by the common future metadata messages
    h.Stitch(2);
    h.Clear();
}

int main() {
    Ordered();
    StaleCopySurvivesEarlierStitches();
    UploadPublishedBeforeItsGpuCommands();
    FutureMetadataAndAliases();
    RangesAndRepeatedReads();
    LargeAndOverflowingRanges();
    RareUploadRemainsVisible();
    std::puts("PASS: pass journal ordering, upload publication, aliases, retention and range bounds");
}
