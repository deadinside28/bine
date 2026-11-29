// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "textures/image_content.h"

#include <cassert>
#include <cstdio>
#include <thread>

using namespace VideoCore;
using namespace VideoCore::ImageContent;

static void PrivateUntilCommit() {
    Cell cell;
    Transaction pass;
    auto& draft = pass.Access(cell);
    draft.flags = ImageFlagBits::GpuModified;
    draft.resident_level = 3;
    draft.mip_hashes[15] = 91;
    draft.usage.storage = 1;
    assert(cell.Access().flags == ImageFlagBits::Dirty);
    assert(cell.Access().resident_level == 0 && cell.Access().mip_hashes[15] == 0);
    assert(pass.Commit());
    assert(cell.Access() == draft);
}

static void LaterUploadCannotHideDirtyFromEarlierPass() {
    Cell image;
    Transaction early, late;
    late.Access(image).flags = ImageFlagBits::Empty; // speculatively uploaded in the later pass
    assert(True(early.Access(image).flags & ImageFlagBits::Dirty));
    early.Access(image).flags = ImageFlagBits::GpuModified;
    early.Access(image).mip_hashes[0] = 17;
    assert(early.Commit());
    assert(!late.Validate() && !late.Commit()); // the old upload must never be published
    assert(image.Access().mip_hashes[0] == 17);
    // A replay restarts its content decision from the state committed by earlier passes.
    late.Clear();
    assert(late.Access(image).flags == ImageFlagBits::GpuModified);
    late.Access(image).gpu_write_tick = 77;
    assert(late.Commit());
    assert(image.Access().flags == ImageFlagBits::GpuModified);
    assert(image.Access().gpu_write_tick == 77);
}

static void FailedCommitPublishesNothing() {
    for (unsigned trial = 0; trial < 32; ++trial) {
        Cell a, b;
        Transaction draft, earlier;
        draft.Access(a).hash = 111;
        draft.Access(b).hash = 222;
        earlier.Access(trial & 1 ? a : b).hash = 333;
        assert(earlier.Commit());
        const auto before_a = a.Access(), before_b = b.Access();
        assert(!draft.Commit());
        assert(a.Access() == before_a && b.Access() == before_b);
    }
}

static void CpuWriteSurvivesPrivateUpload() {
    Cell image;
    Transaction pass;
    pass.Access(image).flags = ImageFlagBits::Empty;
    pass.Access(image).mip_hashes[0] = 42;
    std::thread writer([&] {
        auto lock = Lock();
        image.Access().flags |= ImageFlagBits::CpuDirty;
        image.Access().hash = 123;
        image.CpuChanged(ImageFlagBits::CpuDirty);
    });
    writer.join();
    assert(True(pass.Access(image).flags & ImageFlagBits::CpuDirty));
    assert(pass.Access(image).hash == 123);
    assert(pass.Commit());
    assert(True(image.Access().flags & ImageFlagBits::CpuDirty));
    assert(image.Access().mip_hashes[0] == 42);

    Transaction next;
    next.Access(image).flags = ImageFlagBits::Empty;
    { // A write after the final access, immediately before commit, is preserved too.
        auto lock = Lock();
        image.Access().flags |= ImageFlagBits::MaybeCpuDirty;
        image.CpuChanged(ImageFlagBits::MaybeCpuDirty);
    }
    assert(next.Commit());
    assert(True(image.Access().flags & ImageFlagBits::MaybeCpuDirty));
}

static void LifetimeAndMove() {
    Transaction stale;
    {
        Cell image;
        stale.Access(image).hash = 7;
    }
    assert(!stale.Validate() && !stale.Commit()); // no dereference of a freed cell
    stale.Clear();
    Cell original;
    stale.Access(original).hash = 9;
    Cell moved(std::move(original));
    assert(stale.Commit());
    assert(moved.Access().hash == 9);
    // Replacing a live cell invalidates transactions on its old identity.
    Transaction old;
    old.Access(moved).hash = 12;
    moved = Cell{};
    assert(!old.Commit());
}

static void AdjacentCpuWriteKeepsPrivateGpuData() {
    // Published state can still have its initial Dirty bits, while the pass uploaded the
    // image and first wrote it on the GPU. The callback cannot rely on published GpuModified.
    for (const auto flags : {ImageFlagBits::Empty, ImageFlagBits::Dirty}) {
        Cell image;
        image.Access().flags = flags;
        Transaction pass;
        pass.Access(image).flags = ImageFlagBits::GpuModified;
        image.CpuWatchRearmed();
        {
            auto lock = Lock();
            image.Access().maybe_dirty_hash = image.CaptureCpuBaseline([] { return 123ull; });
            image.Access().flags |= ImageFlagBits::MaybeCpuDirty;
            image.CpuChanged(ImageFlagBits::MaybeCpuDirty);
        }
        assert(pass.Commit());
        assert(image.Access().flags == (ImageFlagBits::GpuModified | ImageFlagBits::MaybeCpuDirty));
        assert(image.Access().maybe_dirty_hash == 123); // KeepsGpuData(compare=true) baseline
        bool sampled_again = false;
        assert(image.CaptureCpuBaseline([&] { sampled_again = true; return 456ull; }) == 123);
        assert(!sampled_again); // do not rebaseline bytes changed while pages were unwatched
        image.CpuWatchRearmed();
        assert(image.CaptureCpuBaseline([] { return 456ull; }) == 456);
    }
}

static void OutsideWriteSurvivesCommit() {
    // A sequencer task (DMA into a texture) marks it GpuDirty while a pass that uploaded it is
    // open; the presenter marks another field. Both are later than the pass and must stay.
    Cell image;
    Transaction pass;
    pass.Access(image).flags = ImageFlagBits::GpuModified; // uploaded, then rendered
    pass.Access(image).gpu_write_tick = 5;
    pass.Access(image).mip_hashes[1] = 8;
    { // InvalidateMemoryFromGPU: the bit is already set in the published state (initial Dirty).
        auto lock = Lock();
        image.Access().flags |= ImageFlagBits::GpuDirty;
        image.CpuChanged(ImageFlagBits::GpuDirty);
    }
    image.Access().usage.vo_surface = 1;
    image.Access().gpu_write_tick = 9;
    image.Access().mip_hashes[2] = 4;
    assert(pass.Commit());
    assert(image.Access().flags == (ImageFlagBits::GpuModified | ImageFlagBits::GpuDirty));
    assert(image.Access().usage.vo_surface == 1 && image.Access().gpu_write_tick == 9);
    assert(image.Access().mip_hashes[1] == 8 && image.Access().mip_hashes[2] == 4);

    // A read-only pass publishes nothing over an outside write.
    Transaction reader;
    (void)reader.Access(image);
    image.Access().flags = ImageFlagBits::CpuDirty;
    assert(reader.Commit());
    assert(image.Access().flags == ImageFlagBits::CpuDirty);

    // A CPU write merged into the pass and then uploaded again by it: the pass saw the new
    // bytes, its clear wins.
    Transaction again;
    again.Access(image).flags = ImageFlagBits::Empty;
    {
        auto lock = Lock();
        image.Access().flags |= ImageFlagBits::MaybeCpuDirty;
        image.CpuChanged(ImageFlagBits::MaybeCpuDirty);
    }
    assert(True(again.Access(image).flags & ImageFlagBits::MaybeCpuDirty));
    again.Access(image).flags = ImageFlagBits::Empty; // uploaded the new bytes
    assert(again.Commit());
    assert(image.Access().flags == ImageFlagBits::Empty);
}

static void ObserveClassifiesConflicts() {
    Cell rendered, sampled, reread;
    rendered.Access().gpu_write_tick = 1;
    Transaction early, late;
    // The later pass recorded first: uploaded `rendered` and `sampled`, read `reread`.
    late.Access(rendered).flags = ImageFlagBits::Empty;
    late.Access(sampled).flags = ImageFlagBits::Empty;
    late.Access(reread).flags = ImageFlagBits::Empty;
    // The earlier pass then rendered into `rendered`, uploaded `sampled`, marked `reread` GPU dirty.
    early.Access(rendered).flags = ImageFlagBits::GpuModified;
    early.Access(rendered).gpu_write_tick = 4;
    early.Access(sampled).flags = ImageFlagBits::Empty;
    early.Access(sampled).hash = 3;
    early.Access(reread).flags = ImageFlagBits::GpuDirty;
    early.Access(reread).hash = 5;
    assert(early.Commit());
    assert(!late.Commit());
    const Conflicts c = late.Classify();
    assert(c.cells == 3 && c.uploads == 3 && c.over_writes == 1 && c.dirty_skipped == 0);
    late.ForceCommit();
    assert(late.Validate() == false); // forced publication does not refresh its own snapshot
    Transaction after;
    (void)after.Access(rendered);
    assert(after.Classify().cells == 0);
}

static void ConcurrentCommitIsAtomic() {
    Cell a, b;
    Transaction x, y;
    x.Access(a).hash = x.Access(b).hash = 11;
    y.Access(a).hash = y.Access(b).hash = 22;
    bool one = false, two = false;
    std::thread t1([&] { one = x.Commit(); });
    std::thread t2([&] { two = y.Commit(); });
    t1.join(); t2.join();
    assert(one != two);
    assert(a.Access().hash == b.Access().hash);
}

int main() {
    PrivateUntilCommit();
    LaterUploadCannotHideDirtyFromEarlierPass();
    FailedCommitPublishesNothing();
    CpuWriteSurvivesPrivateUpload();
    AdjacentCpuWriteKeepsPrivateGpuData();
    LifetimeAndMove();
    OutsideWriteSurvivesCommit();
    ObserveClassifiesConflicts();
    ConcurrentCommitIsAtomic();
    std::puts("PASS: private image content, atomic publication, conflict retry model, CPU writes and lifetime");
}
