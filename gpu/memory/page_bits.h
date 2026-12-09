// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine memory: 64-bit word bitset tracking 4 KiB pages within a 4 MiB region.
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace BineCore::Memory {

template <std::size_t N>
class PageBits {
    static_assert(N % 64 == 0, "PageBits size must be a multiple of 64");
    static constexpr std::size_t kWords = N / 64;

public:
    using Range = std::pair<std::size_t, std::size_t>;

    constexpr PageBits() = default;
    constexpr explicit PageBits(const uint64_t* raw_words) noexcept {
        if (raw_words != nullptr) {
            for (std::size_t i = 0; i < kWords; ++i) {
                words_[i] = raw_words[i];
            }
        }
    }
    constexpr PageBits(const PageBits& other, std::size_t first, std::size_t last) noexcept {
        if (first >= last || last > N) {
            return;
        }
        ForEachWordMask(first, last, [&](std::size_t idx, uint64_t mask) {
            words_[idx] = other.words_[idx] & mask;
        });
    }

    [[nodiscard]] constexpr const uint64_t* Data() const noexcept {
        return words_.data();
    }

    constexpr void Set(std::size_t bit) noexcept {
        words_[bit >> 6] |= (uint64_t{1} << (bit & 63u));
    }
    constexpr void Unset(std::size_t bit) noexcept {
        words_[bit >> 6] &= ~(uint64_t{1} << (bit & 63u));
    }
    [[nodiscard]] constexpr bool Get(std::size_t bit) const noexcept {
        return (words_[bit >> 6] & (uint64_t{1} << (bit & 63u))) != 0ull;
    }

    constexpr void SetRange(std::size_t first, std::size_t last) noexcept {
        ForEachWordMask(first, last, [&](std::size_t idx, uint64_t mask) { words_[idx] |= mask; });
    }
    constexpr void UnsetRange(std::size_t first, std::size_t last) noexcept {
        ForEachWordMask(first, last, [&](std::size_t idx, uint64_t mask) { words_[idx] &= ~mask; });
    }

    constexpr void Clear() noexcept {
        words_.fill(0ull);
    }
    constexpr void Fill() noexcept {
        words_.fill(~uint64_t{0});
    }

    [[nodiscard]] constexpr bool Any() const noexcept {
        uint64_t acc = 0ull;
        for (const uint64_t v : words_) {
            acc |= v;
        }
        return acc != 0ull;
    }
    [[nodiscard]] constexpr bool None() const noexcept {
        return !Any();
    }

    [[nodiscard]] constexpr bool AnyInRange(std::size_t first, std::size_t last) const noexcept {
        bool hit = false;
        ForEachWordMask(first, last, [&](std::size_t idx, uint64_t mask) {
            hit = hit || ((words_[idx] & mask) != 0ull);
        });
        return hit;
    }
    [[nodiscard]] constexpr bool AllInRange(std::size_t first, std::size_t last) const noexcept {
        bool all = true;
        ForEachWordMask(first, last, [&](std::size_t idx, uint64_t mask) {
            all = all && ((words_[idx] & mask) == mask);
        });
        return all;
    }

    [[nodiscard]] constexpr Range NextRange(std::size_t from) const noexcept {
        if (from >= N) {
            return {N, N};
        }
        std::size_t idx = from >> 6;
        uint64_t word = words_[idx] & (~uint64_t{0} << (from & 63u));
        while (word == 0ull) {
            if (++idx == kWords) {
                return {N, N};
            }
            word = words_[idx];
        }
        const std::size_t begin_bit = (idx << 6) + static_cast<std::size_t>(std::countr_zero(word));
        uint64_t inv = (~words_[idx]) & (~uint64_t{0} << (begin_bit & 63u));
        while (inv == 0ull) {
            if (++idx == kWords) {
                return {begin_bit, N};
            }
            inv = ~words_[idx];
        }
        return {begin_bit, (idx << 6) + static_cast<std::size_t>(std::countr_zero(inv))};
    }

    [[nodiscard]] constexpr Range FirstRange() const noexcept {
        return NextRange(0);
    }

    [[nodiscard]] constexpr Range LastRange() const noexcept {
        std::size_t idx = kWords;
        uint64_t word = 0ull;
        while (word == 0ull) {
            if (idx == 0) {
                return {0, 0};
            }
            word = words_[--idx];
        }
        const std::size_t end_bit =
            (idx << 6) + 64u - static_cast<std::size_t>(std::countl_zero(word));
        const uint64_t tail_mask =
            (end_bit & 63u) != 0u ? ((uint64_t{1} << (end_bit & 63u)) - 1ull) : ~uint64_t{0};
        uint64_t inv = (~words_[idx]) & tail_mask;
        while (inv == 0ull) {
            if (idx == 0) {
                return {0, end_bit};
            }
            inv = ~words_[--idx];
        }
        return {(idx << 6) + 64u - static_cast<std::size_t>(std::countl_zero(inv)), end_bit};
    }

    class Iterator {
    public:
        constexpr Iterator(const PageBits* owner, Range cur) noexcept : owner_{owner}, cur_{cur} {}
        constexpr const Range& operator*() const noexcept {
            return cur_;
        }
        constexpr Iterator& operator++() noexcept {
            cur_ = owner_->NextRange(cur_.second);
            return *this;
        }
        constexpr bool operator==(const Iterator& rhs) const noexcept {
            return cur_ == rhs.cur_;
        }

    private:
        const PageBits* owner_;
        Range cur_;
    };

    [[nodiscard]] constexpr Iterator begin() const noexcept {
        return Iterator{this, NextRange(0)};
    }
    [[nodiscard]] constexpr Iterator end() const noexcept {
        return Iterator{this, {N, N}};
    }

    constexpr PageBits& operator|=(const PageBits& rhs) noexcept {
        for (std::size_t i = 0; i < kWords; ++i) {
            words_[i] |= rhs.words_[i];
        }
        return *this;
    }
    constexpr PageBits& operator&=(const PageBits& rhs) noexcept {
        for (std::size_t i = 0; i < kWords; ++i) {
            words_[i] &= rhs.words_[i];
        }
        return *this;
    }
    constexpr PageBits& operator^=(const PageBits& rhs) noexcept {
        for (std::size_t i = 0; i < kWords; ++i) {
            words_[i] ^= rhs.words_[i];
        }
        return *this;
    }
    [[nodiscard]] constexpr PageBits operator|(const PageBits& rhs) const noexcept {
        PageBits copy = *this;
        return copy |= rhs;
    }
    [[nodiscard]] constexpr PageBits operator&(const PageBits& rhs) const noexcept {
        PageBits copy = *this;
        return copy &= rhs;
    }
    [[nodiscard]] constexpr PageBits operator^(const PageBits& rhs) const noexcept {
        PageBits copy = *this;
        return copy ^= rhs;
    }
    [[nodiscard]] constexpr PageBits operator~() const noexcept {
        PageBits inv;
        for (std::size_t i = 0; i < kWords; ++i) {
            inv.words_[i] = ~words_[i];
        }
        return inv;
    }
    constexpr bool operator==(const PageBits&) const noexcept = default;

private:
    template <typename Fn>
    static constexpr void ForEachWordMask(std::size_t first, std::size_t last, Fn&& fn) noexcept {
        if (first >= last) {
            return;
        }
        const std::size_t w0 = first >> 6;
        const std::size_t w1 = (last - 1u) >> 6;
        const uint64_t m0 = ~uint64_t{0} << (first & 63u);
        const uint64_t m1 = ~uint64_t{0} >> (63u - ((last - 1u) & 63u));
        if (w0 == w1) {
            fn(w0, m0 & m1);
            return;
        }
        fn(w0, m0);
        for (std::size_t idx = w0 + 1u; idx < w1; ++idx) {
            fn(idx, ~uint64_t{0});
        }
        fn(w1, m1);
    }

    std::array<uint64_t, kWords> words_{};
};

} // namespace BineCore::Memory
