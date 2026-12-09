// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "vulkan/timeline.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <x86intrin.h>
#endif

#include "bine/base.h"
#include "shim/bine_host_bridge.h"
#include "vulkan/instance.h"
#include "vulkan/vk_assert.h"

namespace BineCore::Vulkan {

namespace {

[[nodiscard]] inline s64 ReadFastTimestamp() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    return static_cast<s64>(__rdtsc());
#else
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
#endif
}

void AdvanceAtomicMax(u64& target_word, u64 candidate) noexcept {
    std::atomic_ref<u64> target{target_word};
    u64 prev = target.load(std::memory_order_acquire);
    while (prev < candidate &&
           !target.compare_exchange_weak(prev, candidate, std::memory_order_release,
                                         std::memory_order_acquire)) {
    }
}

[[nodiscard]] s64 ComputePollTscInterval(const Instance& inst, const BineVkTimelineConfig* cfg) {
    s64 us = 50ll;
    if (cfg != nullptr && cfg->poll_interval_us >= 0) {
        us = cfg->poll_interval_us;
    } else {
        us = bine_env_int(inst.GetEnvOps(), "BB_TIMELINE_POLL_US", 50ll);
    }
    if (us <= 0) {
        return 0;
    }
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    const u64 hz = (cfg != nullptr && cfg->tsc_frequency_hz != 0u) ? cfg->tsc_frequency_hz
                                                                   : BineHost::TscFrequency();
    const double ns = static_cast<double>(us) * 1000.0;
    return static_cast<s64>(ns * static_cast<double>(hz) / 1e9);
#else
    return us * 1000ll;
#endif
}

void LogTimelineStall(u64 tick, std::chrono::steady_clock::time_point started, u64 rec, u64 done,
                      vk::Semaphore handle, vk::Result status) {
    const auto elapsed_s =
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - started)
            .count();
    const auto raw_handle = static_cast<unsigned long long>(
        reinterpret_cast<std::uintptr_t>(static_cast<VkSemaphore>(handle)));
    std::printf("GPU timeline wait: tick %llu not reached after %lld s (recording %llu, GPU "
                "finished %llu, semaphore 0x%llx, wait result %s)\n",
                static_cast<unsigned long long>(tick), static_cast<long long>(elapsed_s),
                static_cast<unsigned long long>(rec), static_cast<unsigned long long>(done),
                raw_handle, vk::to_string(status).c_str());
    std::fflush(stdout);
}

[[nodiscard]] u64 ReadCounterChecked(const Instance& vk_instance, vk::Semaphore handle,
                                     BineVkDeviceLostFn on_device_lost, void* user_data) {
    const auto [result, counter] = vk_instance.GetDevice().getSemaphoreCounterValue(handle);
    if (result == vk::Result::eErrorDeviceLost) {
        if (on_device_lost != nullptr) {
            on_device_lost(user_data, "reading the GPU progress");
        } else {
            vk_instance.NotifyDeviceLost("reading the GPU progress");
        }
    }
    BINE_VK_ASSERT_MSG(result == vk::Result::eSuccess, "timeline value: {}", vk::to_string(result));
    return counter;
}

} // namespace

Semaphore::Semaphore(const Instance& vk_instance, const BineVkTimelineConfig* config)
    : instance_{vk_instance},
      on_device_lost_{config ? config->on_device_lost : nullptr},
      user_data_{config ? config->user_data : nullptr} {
    bine_vk_timeline_shared_state_init(&state_);
    state_.poll_tsc_interval = ComputePollTscInterval(instance_, config);

    if (config != nullptr && config->watchdog_enabled != BINE_VK_TRISTATE_AUTO) {
        use_watchdog_ = (config->watchdog_enabled == BINE_VK_TRISTATE_ON);
    } else {
        use_watchdog_ = bine_env_on(instance_.GetEnvOps(), "BB_TICK_WAIT_WATCHDOG") != 0;
    }

    vk::StructureChain<vk::SemaphoreCreateInfo, vk::SemaphoreTypeCreateInfo> chain{
        vk::SemaphoreCreateInfo{},
        vk::SemaphoreTypeCreateInfo{.semaphoreType = vk::SemaphoreType::eTimeline,
                                    .initialValue = 0ull},
    };
    auto [status, handle] =
        instance_.GetDevice().createSemaphoreUnique(chain.get<vk::SemaphoreCreateInfo>());
    BINE_VK_ASSERT_MSG(status == vk::Result::eSuccess, "timeline semaphore: {}",
                       vk::to_string(status));
    semaphore_ = std::move(handle);
    state_.semaphore = static_cast<BineGpuVkSemaphore>(static_cast<VkSemaphore>(*semaphore_));

    if (config != nullptr && config->on_note_timeline != nullptr) {
        config->on_note_timeline(config->user_data, state_.semaphore);
    }
}

Semaphore::~Semaphore() = default;

void Semaphore::Refresh() {
    const s64 min_interval = state_.poll_tsc_interval;
    if (min_interval > 0) {
        const s64 current_tsc = ReadFastTimestamp();
        std::atomic_ref<s64> last_tsc{state_.last_read_tsc};
        s64 cached_tsc = last_tsc.load(std::memory_order_relaxed);
        if ((current_tsc - cached_tsc) < min_interval) {
            return;
        }
        if (!last_tsc.compare_exchange_strong(cached_tsc, current_tsc, std::memory_order_relaxed)) {
            return;
        }
    }
    AdvanceAtomicMax(state_.gpu_tick,
                     ReadCounterChecked(instance_, *semaphore_, on_device_lost_, user_data_));
}

void Semaphore::Wait(u64 tick) {
    if (IsFree(tick)) {
        return;
    }
    Refresh();
    if (IsFree(tick)) {
        return;
    }

    const u64 timeout_ns = use_watchdog_ ? 1'000'000'000ull : std::numeric_limits<u64>::max();
    const auto begin_tp = std::chrono::steady_clock::now();
    auto next_report = begin_tp + std::chrono::seconds{5};

    const vk::Semaphore raw_sem = *semaphore_;
    vk::SemaphoreWaitInfo wait_info{};
    wait_info.pValues = &tick;
    wait_info.pSemaphores = &raw_sem;
    wait_info.semaphoreCount = 1u;

    while (true) {
        const vk::Result st = instance_.GetDevice().waitSemaphores(&wait_info, timeout_ns);
        if (st == vk::Result::eSuccess) {
            break;
        }
        if (st == vk::Result::eErrorDeviceLost) {
            if (on_device_lost_ != nullptr) {
                on_device_lost_(user_data_, "waiting for a submission");
            } else {
                instance_.NotifyDeviceLost("waiting for a submission");
            }
            BINE_VK_ASSERT_MSG(false, "Device lost while waiting for a submission");
        }
        if (st != vk::Result::eTimeout) {
            BINE_VK_ASSERT_MSG(false, "timeline wait: {}", vk::to_string(st));
        }
        if (!use_watchdog_) {
            continue;
        }
        if (const auto now_tp = std::chrono::steady_clock::now(); now_tp >= next_report) {
            next_report = now_tp + std::chrono::seconds{5};
            LogTimelineStall(tick, begin_tp, CurrentTick(), KnownGpuTick(), raw_sem, st);
        }
    }

    AdvanceAtomicMax(state_.gpu_tick, tick);
    Refresh();
}

} // namespace BineCore::Vulkan
