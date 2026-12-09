// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine textures: 256 KiB hashed granule generation tracker for lock-free texture lookup memos.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>

namespace BineCore::Textures {

class RangeGenerations {
public:
    static constexpr uint32_t kGranuleShift = 18u;
    static constexpr uint64_t kMaxGranules = 64ull;

    explicit RangeGenerations(bool granular_enabled = true) noexcept
        : enabled_{granular_enabled} {}

    void SetEnabled(bool enabled) noexcept {
        enabled_ = enabled;
    }

    void Bump(uint64_t address, uint64_t size) noexcept {
        wide_.fetch_add(1ull, std::memory_order_relaxed);
        const uint64_t first = address >> kGranuleShift;
        const uint64_t last =
            (address + std::max<uint64_t>(size, 1ull) - 1ull) >> kGranuleShift;
        const uint64_t count = std::min<uint64_t>(last - first + 1ull, kCounters);
        for (uint64_t g = first; g < first + count; ++g) {
            counters_[Slot(g)].fetch_add(1u, std::memory_order_relaxed);
        }
    }

    [[nodiscard]] uint64_t Wide() const noexcept {
        return wide_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] uint64_t Of(uint64_t address, uint64_t size) const noexcept {
        if (!enabled_) {
            return wide_.load(std::memory_order_relaxed);
        }
        const uint64_t first = address >> kGranuleShift;
        const uint64_t last =
            (address + std::max<uint64_t>(size, 1ull) - 1ull) >> kGranuleShift;
        if ((last - first) >= kMaxGranules) {
            return wide_.load(std::memory_order_relaxed) | (uint64_t{1} << 63);
        }
        uint64_t sum = 0ull;
        for (uint64_t g = first; g <= last; ++g) {
            sum += counters_[Slot(g)].load(std::memory_order_relaxed);
        }
        return sum;
    }

    [[nodiscard]] bool Holds(uint64_t generation, uint64_t address,
                             uint64_t size) const noexcept {
        return generation == Of(address, size);
    }

private:
    static constexpr uint64_t kCounters = uint64_t{1} << 14;
    static constexpr uint64_t Slot(uint64_t granule) noexcept {
        return (granule * 0x9E3779B97F4A7C15ull) >> (64u - 14u);
    }

    bool enabled_{true};
    std::array<std::atomic<uint32_t>, kCounters> counters_{};
    std::atomic<uint64_t> wide_{0ull};
};

} // namespace BineCore::Textures
