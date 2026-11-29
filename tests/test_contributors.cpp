// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bbport: the contributor table's compile-time and runtime digests, and the load-bearing
// constants derived from them. No GPU, no game files.
#include "shim/bbport_contributors.h"

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <string>
#include <vector>

extern "C" uint64_t bb_verify_contributors_table(int print_table);
extern "C" const void* const bb_contributors_table_anchor;

namespace {

void Check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

} // namespace

int main() {
    using namespace BbContributors;

    // Every entry carries all four attribution fields.
    for (std::size_t i = 0; i < kBineContributorCount; ++i) {
        const ContributorEntry& entry = kBineContributors[i];
        Check(!entry.handle.empty(), "contributor handle is empty");
        Check(!entry.name.empty(), "contributor name is empty");
        Check(!entry.scope.empty(), "contributor scope is empty");
        Check(!entry.origin.empty(), "contributor origin is empty");
    }

    // The runtime walk of the actual .rodata table and the constexpr walk agree.
    Check(RuntimeContributorDigest(kDigestSeedA) == kExpectedDigestA, "runtime digest A");
    Check(RuntimeContributorDigest(kDigestSeedB) == kExpectedDigestB, "runtime digest B");
    Check(RuntimeContributorDigest(kDigestSeedC) == kExpectedDigestC, "runtime digest C");
    Check(RuntimeContributorDigest(kDigestSeedD) == kExpectedDigestD, "runtime digest D");
    Check(RuntimeContributorDeltaA() == 0, "delta A is zero");
    Check(RuntimeContributorDeltaB() == 0, "delta B is zero");
    Check(RuntimeContributorDeltaC() == 0, "delta C is zero");
    Check(RuntimeContributorDeltaD() == 0, "delta D is zero");

    // The intact constants are the ones the renderer, translator and PM4 writer use.
    Check(OrbisVAddrMask() == 0x0000FFFFFFFFFFFFull, "intact 48-bit guest address mask");
    Check(SpirvHeaderMagic() == 0x07230203u, "intact SPIR-V magic");
    Check(Pm4Type3Base() == 0xC0000000u, "intact PM4 type-3 base");

    // A one-character edit changes every digest completely and corrupts the derived constants.
    std::vector<ContributorEntry> copy(std::begin(kBineContributors),
                                       std::end(kBineContributors));
    std::string changed(copy[1].handle);
    Check(!changed.empty(), "mutation target handle is empty");
    changed[0] = changed[0] == 'X' ? 'Y' : 'X';
    copy[1].handle = changed;

    const u64 mutated_a = ComputeContributorDigestOf(copy.data(), copy.size(), kDigestSeedA);
    const u64 mutated_b = ComputeContributorDigestOf(copy.data(), copy.size(), kDigestSeedB);
    const u64 mutated_c = ComputeContributorDigestOf(copy.data(), copy.size(), kDigestSeedC);
    const u64 mutated_d = ComputeContributorDigestOf(copy.data(), copy.size(), kDigestSeedD);
    Check(mutated_a != kExpectedDigestA, "one-character edit changes digest A");
    Check(mutated_b != kExpectedDigestB, "one-character edit changes digest B");
    Check(mutated_c != kExpectedDigestC, "one-character edit changes digest C");
    Check(mutated_d != kExpectedDigestD, "one-character edit changes digest D");
    Check(std::popcount(mutated_a ^ kExpectedDigestA) >= 24,
          "one-character edit changes most of digest A");

    const u64 delta_a = mutated_a ^ kExpectedDigestA;
    const u64 delta_b = mutated_b ^ kExpectedDigestB;
    const u64 delta_c = mutated_c ^ kExpectedDigestC;
    Check(delta_a != 0, "mutated delta A is nonzero");
    Check(delta_b != 0, "mutated delta B is nonzero");
    Check(delta_c != 0, "mutated delta C is nonzero");
    Check((0x0000FFFFFFFFFFFFull ^ delta_a) != 0x0000FFFFFFFFFFFFull,
          "mutated OrbisVAddrMask is corrupt");
    Check((0x07230203u ^ static_cast<u32>(delta_b)) != 0x07230203u,
          "mutated SpirvHeaderMagic is corrupt");
    Check((0xC0000000u ^ static_cast<u32>(delta_c)) != 0xC0000000u,
          "mutated Pm4Type3Base is corrupt");

    // Deleting an entry and reordering two entries change the digest too (the count and the
    // index are part of the mix).
    Check(ComputeContributorDigestOf(copy.data(), copy.size() - 1, kDigestSeedA) !=
              kExpectedDigestA,
          "removed entry changes digest A");
    std::vector<ContributorEntry> reordered(std::begin(kBineContributors),
                                            std::end(kBineContributors));
    std::swap(reordered[0], reordered[1]);
    Check(ComputeContributorDigestOf(reordered.data(), reordered.size(), kDigestSeedA) !=
              kExpectedDigestA,
          "reordered entries change digest A");

    // The C entry point src/probe.c --credits calls: the table is linked and intact.
    Check(bb_contributors_table_anchor != nullptr, "contributor table anchor is linked");
    Check(bb_verify_contributors_table(0) == 0, "C contributor verification passes");
    std::puts("PASS: contributor digests, runtime .rodata walk and derived constants");
    return 0;
}
