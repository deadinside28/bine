// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// descriptor_bindings.h: the sorted descriptor-binding list used by the frame recorder. The tests
// pin the invariants the contract mapping depends on: order by (binding, array_element), one entry
// per element after repeated updates, and range removal that leaves other bindings untouched.

#include <cstdio>
#include <vector>

#include "descriptor_bindings.h"

using namespace BineShaderMods::Frames;

namespace {

int Fail(const char* what) {
    std::fprintf(stderr, "test_descriptor_bindings: FAIL: %s\n", what);
    return 1;
}

DescriptorBinding Make(uint32_t binding, uint32_t element, bool storage = false) {
    DescriptorBinding entry;
    entry.binding = binding;
    entry.array_element = element;
    entry.storage = storage;
    return entry;
}

bool Same(const std::vector<DescriptorBinding>& bindings, uint32_t binding, uint32_t element) {
    for (const DescriptorBinding& entry : bindings) {
        if (entry.binding == binding && entry.array_element == element) {
            return true;
        }
    }
    return false;
}

} // namespace

int main() {
    std::vector<DescriptorBinding> bindings;

    // Out-of-order inserts end up sorted by binding, then by array element.
    UpsertDescriptorBinding(&bindings, Make(3, 1, true));
    UpsertDescriptorBinding(&bindings, Make(1, 2));
    UpsertDescriptorBinding(&bindings, Make(2, 0));
    UpsertDescriptorBinding(&bindings, Make(1, 0));
    UpsertDescriptorBinding(&bindings, Make(3, 0));
    UpsertDescriptorBinding(&bindings, Make(0, 1));
    if (bindings.size() != 6) {
        return Fail("six upserts must leave six entries");
    }
    for (size_t i = 1; i < bindings.size(); ++i) {
        if (DescriptorBindingLess(bindings[i], bindings[i - 1])) {
            return Fail("upserted bindings are not sorted");
        }
    }

    // Replacing one element updates it in place, keeps the order and does not duplicate it.
    DescriptorBinding replacement = Make(1, 0, true);
    replacement.layout = VK_IMAGE_LAYOUT_GENERAL;
    UpsertDescriptorBinding(&bindings, replacement);
    if (bindings.size() != 6) {
        return Fail("an upsert of an existing element must replace, not append");
    }
    bool replaced = false;
    for (const DescriptorBinding& entry : bindings) {
        if (entry.binding == 1 && entry.array_element == 0) {
            replaced = entry.storage && entry.layout == VK_IMAGE_LAYOUT_GENERAL;
        }
    }
    if (!replaced) {
        return Fail("upsert did not replace the element content");
    }

    // A range removal clears only that binding's element range.
    UpsertDescriptorBinding(&bindings, Make(1, 3));
    RemoveDescriptorBindingRange(&bindings, 1, 0, 2);
    if (Same(bindings, 1, 0) || Same(bindings, 1, 1)) {
        return Fail("range removal left elements of the removed [0, 2) range");
    }
    if (!Same(bindings, 1, 2) || !Same(bindings, 1, 3) || !Same(bindings, 0, 1) ||
        !Same(bindings, 3, 1)) {
        return Fail("range removal touched entries outside the range or another binding");
    }

    // A range that runs past UINT32_MAX must not wrap around: [UINT32_MAX - 1, UINT32_MAX + 1)
    // removes the last two elements and keeps the one before the range.
    std::vector<DescriptorBinding> edge = {Make(9, UINT32_MAX - 2), Make(9, UINT32_MAX - 1),
                                           Make(9, UINT32_MAX)};
    RemoveDescriptorBindingRange(&edge, 9, UINT32_MAX - 1, 2);
    if (Same(edge, 9, UINT32_MAX - 1) || Same(edge, 9, UINT32_MAX)) {
        return Fail("range removal near UINT32_MAX overflowed and missed elements");
    }
    if (!Same(edge, 9, UINT32_MAX - 2)) {
        return Fail("range removal near UINT32_MAX removed an element before the range");
    }

    // Defensive sorting repairs a list filled without the sorted invariant.
    std::vector<DescriptorBinding> unsorted = {Make(4, 2), Make(2, 1), Make(4, 0), Make(0, 5)};
    SortDescriptorBindings(&unsorted);
    for (size_t i = 1; i < unsorted.size(); ++i) {
        if (DescriptorBindingLess(unsorted[i], unsorted[i - 1])) {
            return Fail("SortDescriptorBindings did not sort");
        }
    }

    // A null list or map is a no-op, not a crash.
    UpsertDescriptorBinding(static_cast<std::vector<DescriptorBinding>*>(nullptr), Make(0, 0));
    UpsertDescriptorBinding(static_cast<DescriptorBindingMap*>(nullptr), Make(0, 0));
    RemoveDescriptorBindingRange(static_cast<std::vector<DescriptorBinding>*>(nullptr), 0, 0, 1);
    RemoveDescriptorBindingRange(static_cast<DescriptorBindingMap*>(nullptr), 0, 0, 1);
    SortDescriptorBindings(nullptr);

    std::printf("test_descriptor_bindings: OK\n");
    return 0;
}
