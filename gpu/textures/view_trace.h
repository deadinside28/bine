// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine textures: platform-neutral VkImageView hang-diagnostic tombstone tracker.
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "bine/gpu_resources_abi.h"

namespace BineCore::Textures {

class ViewTraceRegistry {
public:
    static ViewTraceRegistry& Instance() noexcept;

    void SetEnabled(bool enabled) noexcept {
        enabled_.store(enabled, std::memory_order_release);
    }
    [[nodiscard]] bool IsEnabled() const noexcept {
        return enabled_.load(std::memory_order_acquire);
    }
    [[nodiscard]] uint32_t CurrentPass() const noexcept {
        return pass_.load(std::memory_order_relaxed);
    }
    void NextPass() noexcept {
        pass_.fetch_add(1u, std::memory_order_relaxed);
    }

    void Register(const BineGpuViewTraceInfo& info) noexcept;
    void Unregister(uint64_t view_handle) noexcept;
    void Lookup(uint64_t view_handle, BineGpuViewTraceLookup& out_lookup) noexcept;

private:
    struct Entry {
        BineGpuViewTraceInfo info{};
        bool freed{false};
        bool reused{false};
        uint32_t freed_pass{0u};
        uint32_t previous_freed_age{0u};
    };

    std::atomic<bool> enabled_{false};
    std::atomic<uint32_t> pass_{1u};
    std::mutex mutex_;
    std::unordered_map<uint64_t, Entry> table_;
};

} // namespace BineCore::Textures
