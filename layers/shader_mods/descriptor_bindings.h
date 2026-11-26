// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: the small sorted binding list the frame recorder keeps per descriptor set
// (shader_frames.cpp). Keeping the list sorted by (binding, array_element) and replacing one range
// in place makes the contract's channel mapping independent of descriptor update order and keeps
// the order stable across repeated updates.
//
// D3D12 translation (vkd3d-proton) updates bindless arrays with thousands of elements; the list is
// therefore updated with binary searches, and a contract reader samples a bounded number of
// elements per binding instead of walking a 65k array for every draw/dispatch.

#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <vector>

#include <vulkan/vulkan.h>

namespace BineShaderMods::Frames {

struct DescriptorBinding {
    uint32_t binding = 0;
    uint32_t array_element = 0;
    VkImageView view = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool storage = false;
};

/// Two-level sparse map (binding -> (array_element -> DescriptorBinding)) for large descriptor
/// sets (vkd3d-proton bindless heaps with 100k+ descriptors). Updates, range clears, and range
/// copies stay O(log N + K_changed) instead of shifting/scanning giant flat vectors.
using DescriptorBindingMap = std::map<uint32_t, std::map<uint32_t, DescriptorBinding>>;

inline bool DescriptorBindingLess(const DescriptorBinding& left,
                                  const DescriptorBinding& right) {
    if (left.binding != right.binding) {
        return left.binding < right.binding;
    }
    return left.array_element < right.array_element;
}

/// Removes every element of `binding` in [first, first + count). The list is sorted, so the range
/// is one contiguous block found with two binary searches; there is no remove_if over the whole
/// vector and no re-sort.
inline void RemoveDescriptorBindingRange(std::vector<DescriptorBinding>* bindings, uint32_t binding,
                                         uint32_t first, uint32_t count) {
    if (bindings == nullptr || count == 0) {
        return;
    }
    const DescriptorBinding low{binding, first, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, false};
    auto begin = std::lower_bound(bindings->begin(), bindings->end(), low, DescriptorBindingLess);
    auto end = begin;
    while (end != bindings->end() && end->binding == binding &&
           end->array_element - first < count) {
        ++end;
    }
    bindings->erase(begin, end);
}

/// Inserts or replaces one element, keeping the list sorted by (binding, array_element).
inline void UpsertDescriptorBinding(std::vector<DescriptorBinding>* bindings,
                                    const DescriptorBinding& entry) {
    if (bindings == nullptr) {
        return;
    }
    const auto position =
        std::lower_bound(bindings->begin(), bindings->end(), entry, DescriptorBindingLess);
    if (position != bindings->end() && position->binding == entry.binding &&
        position->array_element == entry.array_element) {
        *position = entry;
        return;
    }
    bindings->insert(position, entry);
}

/// Sorts a list that was filled without the sorted invariant (defensive; writes use Upsert).
inline void SortDescriptorBindings(std::vector<DescriptorBinding>* bindings) {
    if (bindings != nullptr) {
        std::stable_sort(bindings->begin(), bindings->end(), DescriptorBindingLess);
    }
}

/// Visits at most `max_per_binding` entries of each binding range and at most `max_total` entries
/// overall. A range larger than the per-binding cap is sampled evenly (first and last included), so
/// one live image far inside a bindless array still reaches the frame contract without a 65k walk.
/// The list holds only non-null views (a null write removes its element), so a large array with a
/// few live elements is cheap either way.
template <typename Visitor>
void VisitDescriptorBindings(const std::vector<DescriptorBinding>& bindings,
                             size_t max_per_binding, size_t max_total, Visitor&& visit) {
    if (max_per_binding == 0 || max_total == 0) {
        return;
    }
    size_t visited = 0;
    size_t index = 0;
    while (index < bindings.size() && visited < max_total) {
        const uint32_t binding = bindings[index].binding;
        // Sorted by (binding, array_element): one binary search finds the first entry of the next
        // binding instead of walking a 65k-element bindless range per draw.
        const size_t end = static_cast<size_t>(
            std::upper_bound(bindings.begin() + static_cast<std::ptrdiff_t>(index), bindings.end(),
                             binding,
                             [](uint32_t value, const DescriptorBinding& entry) {
                                 return value < entry.binding;
                             }) -
            bindings.begin());
        const size_t count = end - index;
        const size_t limit = std::min(count, max_per_binding);
        for (size_t k = 0; k < limit && visited < max_total; ++k) {
            const size_t position =
                limit == count ? index + k
                               : index + (k * (count - 1)) / (limit > 1 ? limit - 1 : 1);
            visit(bindings[position]);
            ++visited;
        }
        index = end;
    }
}

/// Removes [first, first + count) of `binding` from a sparse map in O(log N + K_erased).
inline void RemoveDescriptorBindingRange(DescriptorBindingMap* bindings, uint32_t binding,
                                         uint32_t first, uint32_t count) {
    if (bindings == nullptr || count == 0) {
        return;
    }
    const auto outer = bindings->find(binding);
    if (outer == bindings->end()) {
        return;
    }
    auto& inner = outer->second;
    const auto lo = inner.lower_bound(first);
    const auto hi = count > UINT32_MAX - first ? inner.end() : inner.lower_bound(first + count);
    inner.erase(lo, hi);
    if (inner.empty()) {
        bindings->erase(outer);
    }
}

/// Inserts or updates a descriptor element in O(log N).
inline void UpsertDescriptorBinding(DescriptorBindingMap* bindings,
                                    const DescriptorBinding& entry) {
    if (bindings == nullptr) {
        return;
    }
    (*bindings)[entry.binding][entry.array_element] = entry;
}

/// Copies only live descriptors in [src_first, src_first + count) from `source` to `target`,
/// safe when `source == target` with arbitrary overlapping or disjoint ranges.
inline void CopyDescriptorBindingRange(const DescriptorBindingMap* source, uint32_t src_binding,
                                       uint32_t src_first, uint32_t count,
                                       DescriptorBindingMap* target, uint32_t dst_binding,
                                       uint32_t dst_first) {
    if (target == nullptr || count == 0) {
        return;
    }
    std::vector<DescriptorBinding> snapshot;
    if (source != nullptr) {
        const auto outer = source->find(src_binding);
        if (outer != source->end()) {
            const auto& inner = outer->second;
            const auto lo = inner.lower_bound(src_first);
            const auto hi = count > UINT32_MAX - src_first
                                ? inner.end()
                                : inner.lower_bound(src_first + count);
            for (auto it = lo; it != hi; ++it) {
                snapshot.push_back(it->second);
            }
        }
    }
    RemoveDescriptorBindingRange(target, dst_binding, dst_first, count);
    if (snapshot.empty()) {
        return;
    }
    auto& dst_inner = (*target)[dst_binding];
    for (const DescriptorBinding& entry : snapshot) {
        const uint32_t relative = entry.array_element - src_first;
        if (relative > UINT32_MAX - dst_first) {
            continue; // the destination element would wrap past UINT32_MAX
        }
        const uint32_t dst_element = dst_first + relative;
        dst_inner[dst_element] = DescriptorBinding{dst_binding, dst_element, entry.view,
                                                   entry.layout, entry.storage};
    }
}

/// Visits at most `max_per_binding` entries per binding (head + tail when larger, guaranteeing both
/// first and last elements in O(max_per_binding)) and at most `max_total` overall.
template <typename Visitor>
void VisitDescriptorBindings(const DescriptorBindingMap& bindings, size_t max_per_binding,
                             size_t max_total, Visitor&& visit) {
    if (max_per_binding == 0 || max_total == 0) {
        return;
    }
    size_t visited = 0;
    for (const auto& [binding, inner] : bindings) {
        if (visited >= max_total) {
            break;
        }
        if (inner.empty()) {
            continue;
        }
        if (inner.size() <= max_per_binding) {
            for (const auto& [element, entry] : inner) {
                if (visited >= max_total) {
                    return;
                }
                visit(entry);
                ++visited;
            }
            continue;
        }
        const size_t head = (max_per_binding + 1) / 2;
        const size_t tail = max_per_binding - head;
        auto it = inner.begin();
        for (size_t k = 0; k < head && visited < max_total; ++k, ++it) {
            visit(it->second);
            ++visited;
        }
        if (visited < max_total && tail > 0) {
            auto tail_it = inner.end();
            std::advance(tail_it, -static_cast<std::ptrdiff_t>(tail));
            for (; tail_it != inner.end() && visited < max_total; ++tail_it) {
                visit(tail_it->second);
                ++visited;
            }
        }
    }
}

} // namespace BineShaderMods::Frames
