// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine textures: two-level 1 MiB page -> image ID directory over a 40-bit virtual address space.
#pragma once

#include <array>
#include <cstdint>
#include <memory>

#include <boost/container/small_vector.hpp>

namespace BineCore::Textures {

template <typename IdType = uint32_t>
class ImageRegistry {
public:
    static constexpr uint32_t kPageBits = 20u;
    using Ids = boost::container::small_vector<IdType, 16>;

    [[nodiscard]] Ids* Find(uint64_t page) noexcept {
        Block* blk = blocks_[(page >> kBlockBits) & (kNumBlocks - 1ull)].get();
        return blk != nullptr ? &(*blk)[page & (kPagesPerBlock - 1ull)] : nullptr;
    }

    [[nodiscard]] Ids& At(uint64_t page) {
        auto& blk = blocks_[(page >> kBlockBits) & (kNumBlocks - 1ull)];
        if (!blk) {
            blk = std::make_unique<Block>();
        }
        return (*blk)[page & (kPagesPerBlock - 1ull)];
    }

    template <typename Fn>
    void ForEachPage(uint64_t address, uint64_t size, Fn&& fn) {
        if (size == 0ull) {
            return;
        }
        const uint64_t last = (address + size - 1ull) >> kPageBits;
        for (uint64_t page = address >> kPageBits; page <= last; ++page) {
            if (Ids* ids = Find(page); ids != nullptr && !ids->empty() && fn(*ids)) {
                return;
            }
        }
    }

private:
    static constexpr uint32_t kBlockBits = 10u;
    static constexpr uint64_t kPagesPerBlock = uint64_t{1} << kBlockBits;
    static constexpr uint64_t kNumBlocks = uint64_t{1} << (40u - kPageBits - kBlockBits);
    using Block = std::array<Ids, kPagesPerBlock>;

    std::array<std::unique_ptr<Block>, kNumBlocks> blocks_{};
};

} // namespace BineCore::Textures
