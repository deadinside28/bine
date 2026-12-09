// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine buffers: sorted, coalescing half-open address range set.
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace BineCore::Buffers {

class RangeSet {
public:
    using Interval = std::pair<uint64_t, uint64_t>;

    void Clear() noexcept {
        ranges_.clear();
    }

    void Add(uint64_t address, uint64_t size) {
        if (size == 0ull) {
            return;
        }
        const uint64_t stop = (size > UINT64_MAX - address) ? UINT64_MAX : (address + size);
        ranges_.emplace_back(address, stop);
    }

    template <typename Fn>
    void ForEach(Fn&& fn) {
        if (ranges_.empty()) {
            return;
        }
        std::sort(ranges_.begin(), ranges_.end());
        uint64_t cur_start = ranges_[0].first;
        uint64_t cur_end = ranges_[0].second;
        for (std::size_t i = 1; i < ranges_.size(); ++i) {
            if (ranges_[i].first <= cur_end) {
                cur_end = std::max(cur_end, ranges_[i].second);
            } else {
                fn(cur_start, cur_end);
                cur_start = ranges_[i].first;
                cur_end = ranges_[i].second;
            }
        }
        fn(cur_start, cur_end);
    }

private:
    std::vector<Interval> ranges_;
};

} // namespace BineCore::Buffers
