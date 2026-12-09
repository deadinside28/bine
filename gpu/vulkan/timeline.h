// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine vulkan: timeline semaphore tracking GPU submission ticks with cacheline-aligned shared
// atomic state (`BineVkTimelineSharedState`) for zero-overhead inline hot-path queries.
#pragma once

#include <atomic>

#include "bine/gpu_vulkan_abi.h"
#include "common/types.h"
#include "vulkan/vk_common.h"

namespace BineCore::Vulkan {

class Instance;

class Semaphore {
public:
    explicit Semaphore(const Instance& vk_instance,
                       const BineVkTimelineConfig* config = nullptr);
    ~Semaphore();

    Semaphore(const Semaphore&) = delete;
    Semaphore& operator=(const Semaphore&) = delete;

    void Refresh();
    void Wait(u64 tick);

    [[nodiscard]] u64 KnownGpuTick() const noexcept {
        return std::atomic_ref<u64>(const_cast<u64&>(state_.gpu_tick))
            .load(std::memory_order_acquire);
    }

    [[nodiscard]] bool IsFree(u64 tick) const noexcept {
        return KnownGpuTick() >= tick;
    }

    [[nodiscard]] u64 NextTick() noexcept {
        return std::atomic_ref<u64>(state_.current_tick).fetch_add(1u, std::memory_order_release);
    }

    [[nodiscard]] u64 CurrentTick() const noexcept {
        return std::atomic_ref<u64>(const_cast<u64&>(state_.current_tick))
            .load(std::memory_order_acquire);
    }

    [[nodiscard]] vk::Semaphore Handle() const noexcept {
        return *semaphore_;
    }

    [[nodiscard]] BineVkTimelineSharedState* SharedState() noexcept {
        return &state_;
    }

    [[nodiscard]] const BineVkTimelineSharedState* SharedState() const noexcept {
        return &state_;
    }

private:
    BineVkTimelineSharedState state_{};
    const Instance& instance_;
    vk::UniqueSemaphore semaphore_{};
    BineVkDeviceLostFn on_device_lost_{nullptr};
    void* user_data_{nullptr};
    bool use_watchdog_{false};
};

} // namespace BineCore::Vulkan
