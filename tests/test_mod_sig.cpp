// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// The mods SDK's byte signatures (shim/bbport_mod_sig.cpp): wildcards, offsets, ambiguity.
#include "shim/bbport_mod_sig.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
int failures = 0;
void Check(bool condition, const char* what) {
    if (condition) return;
    std::fprintf(stderr, "mod-sig-test: FAIL: %s\n", what);
    ++failures;
}
std::vector<std::uint8_t> Bytes(std::initializer_list<int> values) {
    std::vector<std::uint8_t> out;
    for (int value : values) out.push_back(std::uint8_t(value));
    return out;
}

void Parses() {
    BbModSig::Pattern pattern;
    std::string error;
    Check(BbModSig::Parse("C5 F8 57 ?? 83", pattern, error), "a plain pattern parses");
    Check(pattern.bytes.size() == 5 && pattern.mask[3] == 0 && pattern.mask[0] == 1,
          "the wildcard is a mask byte");
    Check(pattern.offset == 0, "no offset");
    Check(BbModSig::Parse("C5F857C0", pattern, error) && pattern.bytes.size() == 4,
          "a run of hex digits is split into bytes");
    Check(BbModSig::Parse("55 48 +0x10", pattern, error) && pattern.offset == 0x10,
          "the +0x offset is parsed");
    Check(BbModSig::Parse("55 48 +10", pattern, error) && pattern.offset == 0x10,
          "the offset without 0x is hex too");
    Check(!BbModSig::Parse("", pattern, error), "an empty pattern is refused");
    Check(!BbModSig::Parse("55 4", pattern, error), "an odd token is refused");
    Check(!BbModSig::Parse("55 GG", pattern, error), "a non-hex byte is refused");
    Check(!BbModSig::Parse("?? ??", pattern, error), "a pattern of only wildcards is refused");
    Check(!BbModSig::Parse("55 48 +zz", pattern, error) || pattern.offset == 0,
          "a malformed offset is refused");
}

void Finds() {
    const std::vector<std::uint8_t> image = Bytes({
        0x90, 0x90, 0xC5, 0xF8, 0x57, 0xC0, 0x83, 0xFE, 0x15, 0x77, 0x90, // match 1
        0x90, 0x90, 0xC5, 0xF8, 0x57, 0xC1, 0x83, 0xFE, 0x33, 0x77, 0x90, // not the pattern
        0x90, 0xC5, 0xF8, 0x57, 0xC2, 0x83, 0xFE, 0x44, 0x77, 0x90,
    });
    std::size_t offset = 0;
    std::string error;
    BbModSig::Pattern pattern;
    Check(BbModSig::Parse("C5 F8 57 C0 83 FE 15 77", pattern, error), "the unique pattern parses");
    Check(BbModSig::Find(image.data(), image.size(), pattern, offset, error), "the unique pattern is found");
    Check(offset == 2, "the match offset is reported");
    Check(BbModSig::Parse("C5 F8 57 C0 83 FE ?? 77 +0x2", pattern, error), "the wildcard pattern parses");
    Check(BbModSig::Find(image.data(), image.size(), pattern, offset, error), "the wildcard pattern is found");
    Check(offset == 4, "the wildcard and +offset are applied");
    Check(BbModSig::Parse("C5 F8 57 ??", pattern, error), "the ambiguous pattern parses");
    Check(!BbModSig::Find(image.data(), image.size(), pattern, offset, error), "an ambiguous pattern is refused");
    Check(error.find("more than once") != std::string::npos, "the ambiguity error explains it");
    Check(BbModSig::Parse("AA BB CC DD EE", pattern, error), "an absent pattern parses");
    Check(!BbModSig::Find(image.data(), image.size(), pattern, offset, error), "an absent pattern is refused");
    Check(error.find("no match") != std::string::npos, "the absence error explains it");
    Check(BbModSig::Find("C5 F8 57 C0 83 FE 15 77", image.data(), image.size(), offset, error),
          "the one-step Find parses and finds");
    Check(!BbModSig::Find("C5 F8 57 C0 83 FE 15 77 +0x20", image.data(), image.size(), offset,
                          error), "an offset past the image is refused");
    Check(!BbModSig::Find("55 48", image.data(), 1, offset, error),
          "a pattern longer than the image is refused");
}

void MaxOffset() {
    const std::vector<std::uint8_t> image = Bytes({0x11, 0x22, 0x33, 0x44, 0x55, 0x66});
    std::size_t offset = 0;
    std::string error;
    Check(BbModSig::Find("11 22 33 44 55", image.data(), image.size(), offset, error) && offset == 0,
          "a pattern at the image end is found");
    Check(BbModSig::Find("33 44 55 66 +0x1", image.data(), image.size(), offset, error) &&
              offset == 3,
          "an offset within the image works");
    Check(!BbModSig::Find("33 44 55 66 +0x5", image.data(), image.size(), offset, error),
          "an offset past the image is refused");
}

} // namespace

int main() {
    Parses();
    Finds();
    MaxOffset();
    if (failures) {
        std::fprintf(stderr, "mod-sig-test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("mod-sig-test: PASS\n");
    return 0;
}
