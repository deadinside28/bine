// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine render: platform-neutral SchedulerCore mechanics (`vkQueueSubmit2` + Reflex + SubmitSync +
// Breadcrumbs, Vulkan 1.3 dynamic rendering emission, 64 KiB host-copy granule hazard table,
// submitted-tick watermark/waiters, and timeline-gated deferred / `bb:SchedOps` priority queues).
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include "bine/gpu_render_abi.h"
#include "common/types.h"
#include "vulkan/vk_common.h"

namespace BineCore::Vulkan {
class Instance;
class Semaphore;
} // namespace BineCore::Vulkan

namespace BineCore::Render {

class DirectSubmitPool;

class SchedulerCore {
public:
    explicit SchedulerCore(const BineGpuSchedulerCoreConfig& cfg);
    ~SchedulerCore();

    SchedulerCore(const SchedulerCore&) = delete;
    SchedulerCore& operator=(const SchedulerCore&) = delete;

    void SetRendersFrames(bool on) noexcept {
        renders_frames_.store(on, std::memory_order_release);
    }

    [[nodiscard]] vk::Result QueueSubmit(const BineGpuQueueSubmitDesc& desc);

    static void CmdBeginRendering(vk::CommandBuffer cmdbuf, const BineGpuRenderingDesc& desc);
    static void CmdEndRendering(vk::CommandBuffer cmdbuf, u32 crumb_stream, u32 crumb_id);

    void NoteHostCopySource(u64 address, u64 size, u64* out_seq = nullptr);
    [[nodiscard]] bool HasHostCopyOverlap(u64 address, u64 size);
    [[nodiscard]] u64 CurrentHostCopySeq();
    void MarkHostCopiesDone(u64 seen_seq);

    void DeferOperation(u64 gpu_tick, BineGpuRenderVoidTaskFn task_fn, void* user_data,
                        BineGpuRenderDestroyCtxFn destroy_fn);
    u32 PopPendingOperations(bool force_poll);
    [[nodiscard]] u32 PendingOperationCount() const noexcept {
        return num_pending_ops_.load(std::memory_order_acquire);
    }

    void DeferPriorityOperation(u64 gpu_tick, BineGpuRenderVoidTaskFn task_fn, void* user_data,
                                BineGpuRenderDestroyCtxFn destroy_fn);

    void DeferToSubmission(u64 batch_seq, BineGpuRenderTickTaskFn task_fn, void* user_data,
                           BineGpuRenderDestroyCtxFn destroy_fn);
    u32 RunSubmissionDeferred(std::span<const u64> batch_seqs,
                              std::span<const u64> timeline_ticks);

    bool NoteSubmitted(u64 submitted_tick) noexcept;
    [[nodiscard]] u64 SubmittedTick() const noexcept {
        return submitted_tick_.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool HasUrgentWaiters() const noexcept {
        return active_submit_waiters_.load(std::memory_order_acquire) != 0u ||
               submitted_cv_waiters_.load(std::memory_order_acquire) != 0u;
    }
    void WaitSubmitted(u64 target_tick, DirectSubmitPool* wake_pool = nullptr);

private:
    struct VoidCallback {
        u64 gpu_tick = 0;
        BineGpuRenderVoidTaskFn task_fn = nullptr;
        void* user_data = nullptr;
        BineGpuRenderDestroyCtxFn destroy_fn = nullptr;

        VoidCallback() noexcept = default;
        VoidCallback(u64 tick, BineGpuRenderVoidTaskFn fn, void* ud,
                     BineGpuRenderDestroyCtxFn dfn) noexcept
            : gpu_tick{tick}, task_fn{fn}, user_data{ud}, destroy_fn{dfn} {}
        VoidCallback(VoidCallback&& other) noexcept
            : gpu_tick{other.gpu_tick},
              task_fn{std::exchange(other.task_fn, nullptr)},
              user_data{std::exchange(other.user_data, nullptr)},
              destroy_fn{std::exchange(other.destroy_fn, nullptr)} {}
        VoidCallback& operator=(VoidCallback&& other) noexcept {
            if (this != &other) {
                Destroy();
                gpu_tick = other.gpu_tick;
                task_fn = std::exchange(other.task_fn, nullptr);
                user_data = std::exchange(other.user_data, nullptr);
                destroy_fn = std::exchange(other.destroy_fn, nullptr);
            }
            return *this;
        }
        VoidCallback(const VoidCallback&) = delete;
        VoidCallback& operator=(const VoidCallback&) = delete;
        ~VoidCallback() noexcept {
            Destroy();
        }
        void Run() noexcept {
            if (task_fn != nullptr) {
                try {
                    task_fn(user_data);
                } catch (...) {
                }
            }
        }
        void Destroy() noexcept {
            if (destroy_fn != nullptr) {
                auto fn = std::exchange(destroy_fn, nullptr);
                void* ud = std::exchange(user_data, nullptr);
                task_fn = nullptr;
                try {
                    fn(ud);
                } catch (...) {
                }
            }
        }
    };

    struct TickCallback {
        u64 batch_seq = 0;
        BineGpuRenderTickTaskFn task_fn = nullptr;
        void* user_data = nullptr;
        BineGpuRenderDestroyCtxFn destroy_fn = nullptr;

        TickCallback() noexcept = default;
        TickCallback(u64 seq, BineGpuRenderTickTaskFn fn, void* ud,
                     BineGpuRenderDestroyCtxFn dfn) noexcept
            : batch_seq{seq}, task_fn{fn}, user_data{ud}, destroy_fn{dfn} {}
        TickCallback(TickCallback&& other) noexcept
            : batch_seq{other.batch_seq},
              task_fn{std::exchange(other.task_fn, nullptr)},
              user_data{std::exchange(other.user_data, nullptr)},
              destroy_fn{std::exchange(other.destroy_fn, nullptr)} {}
        TickCallback& operator=(TickCallback&& other) noexcept {
            if (this != &other) {
                Destroy();
                batch_seq = other.batch_seq;
                task_fn = std::exchange(other.task_fn, nullptr);
                user_data = std::exchange(other.user_data, nullptr);
                destroy_fn = std::exchange(other.destroy_fn, nullptr);
            }
            return *this;
        }
        TickCallback(const TickCallback&) = delete;
        TickCallback& operator=(const TickCallback&) = delete;
        ~TickCallback() noexcept {
            Destroy();
        }
        void Run(u64 tick) noexcept {
            if (task_fn != nullptr) {
                try {
                    task_fn(user_data, tick);
                } catch (...) {
                }
            }
        }
        void Destroy() noexcept {
            if (destroy_fn != nullptr) {
                auto fn = std::exchange(destroy_fn, nullptr);
                void* ud = std::exchange(user_data, nullptr);
                task_fn = nullptr;
                try {
                    fn(ud);
                } catch (...) {
                }
            }
        }
    };

    struct HostCopySlot {
        u64 granule = 0;
        u64 seq = 0;
    };

    static constexpr u32 kHostCopySlots = 4096u;
    static constexpr u64 kHostCopyWildcard = ~u64(0);
    static constexpr u32 kHostCopyGranuleShift = 16u;
    static constexpr u64 kHostCopyMaxGranules = 64ull;

    void PriorityOpsLoop(std::stop_token stop);

    const BineCore::Vulkan::Instance* instance_ = nullptr;
    BineCore::Vulkan::Semaphore* work_timeline_ = nullptr;
    std::atomic<bool> renders_frames_{false};
    bool pending_poll_limit_enabled_ = true;
    bool tick_wait_watchdog_enabled_ = false;

    std::mutex host_copy_mutex_{};
    std::array<HostCopySlot, kHostCopySlots> host_copy_slots_{};
    u64 host_copy_source_seq_ = 0;
    u64 host_copy_sources_done_ = 0;
    u64 host_copy_big_seq_ = 0;

    std::recursive_mutex pending_ops_mutex_{};
    std::deque<VoidCallback> pending_ops_{};
    u32 pending_polls_ = 0;
    std::atomic<u32> num_pending_ops_{0};

    std::mutex priority_ops_mutex_{};
    std::condition_variable_any priority_ops_cv_{};
    std::deque<VoidCallback> priority_ops_{};
    std::jthread priority_ops_thread_{};

    std::mutex submit_defer_mutex_{};
    std::vector<TickCallback> submit_deferred_{};
    std::atomic<u32> num_submit_deferred_{0};

    alignas(64) std::atomic<u64> submitted_tick_{0};
    std::atomic<u32> active_submit_waiters_{0};
    std::atomic<u32> submitted_cv_waiters_{0};
    std::mutex submitted_cv_mutex_{};
    std::condition_variable submitted_cv_{};
};

} // namespace BineCore::Render
