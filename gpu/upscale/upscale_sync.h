// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Value-copied C99 scheduler / command-recording / deferred-cleanup callback bridge.
#pragma once

#include <bine/gpu_upscale_abi.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <utility>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace BineCore::Upscale {

class SyncBridge {
public:
    SyncBridge() noexcept {
        bine_upscale_sync_ops_init(&ops_);
    }

    explicit SyncBridge(const BineUpscaleSyncOps* src) noexcept {
        bine_upscale_sync_ops_init(&ops_);
        if (src != nullptr && src->struct_size >= 8u &&
            src->abi_version == BINE_GPU_UPSCALE_ABI_VERSION) {
            std::memcpy(&ops_, src, std::min<std::size_t>(sizeof(ops_), src->struct_size));
            ops_.struct_size = static_cast<u32>(sizeof(ops_));
        }
    }

    [[nodiscard]] u64 CurrentTick() const noexcept {
        return ops_.current_tick ? ops_.current_tick(ops_.user_data) : 0u;
    }

    [[nodiscard]] bool IsFree(u64 tick) const noexcept {
        return ops_.is_tick_free ? (ops_.is_tick_free(ops_.user_data, tick) != 0) : true;
    }

    void Wait(u64 tick) const noexcept {
        if (ops_.wait_tick) {
            ops_.wait_tick(ops_.user_data, tick);
        }
    }

    void WaitSubmittedWork() const noexcept {
        if (ops_.wait_submitted_work) {
            ops_.wait_submitted_work(ops_.user_data);
        } else if (ops_.finish) {
            ops_.finish(ops_.user_data);
        }
    }

    void Finish() const noexcept {
        if (ops_.finish) {
            ops_.finish(ops_.user_data);
        }
    }

    [[nodiscard]] u64 Flush() const noexcept {
        return ops_.flush ? ops_.flush(ops_.user_data) : CurrentTick();
    }

    void WaitSubmitted(u64 tick) const noexcept {
        if (ops_.wait_submitted) {
            ops_.wait_submitted(ops_.user_data, tick);
        }
    }

    void EndRendering() const noexcept {
        if (ops_.end_rendering) {
            ops_.end_rendering(ops_.user_data);
        }
    }

    [[nodiscard]] vk::CommandBuffer CommandBuffer() const noexcept {
        if (!ops_.get_command_buffer) {
            return vk::CommandBuffer{};
        }
        return vk::CommandBuffer{
            static_cast<VkCommandBuffer>(ops_.get_command_buffer(ops_.user_data))};
    }

    [[nodiscard]] vk::Semaphore WorkSemaphore() const noexcept {
        if (!ops_.get_work_semaphore) {
            return vk::Semaphore{};
        }
        return vk::Semaphore{static_cast<VkSemaphore>(ops_.get_work_semaphore(ops_.user_data))};
    }

    template <typename Fn>
    void Record(Fn&& fn, const char* crumb_name = nullptr) const {
        if (ops_.record_commands) {
            auto trampoline = [](void* ctx, BineGpuVkCommandBuffer raw_cmd) {
                auto* callable = static_cast<std::decay_t<Fn>*>(ctx);
                (*callable)(vk::CommandBuffer{static_cast<VkCommandBuffer>(raw_cmd)});
            };
            std::decay_t<Fn> local_fn(std::forward<Fn>(fn));
            ops_.record_commands(ops_.user_data, crumb_name, trampoline, &local_fn);
            return;
        }
        if (const vk::CommandBuffer cmd = CommandBuffer()) {
            fn(cmd);
        }
    }

    template <typename Fn>
    void RecordCrumb(const char* crumb_name, Fn&& fn) const {
        Record(std::forward<Fn>(fn), crumb_name);
    }

    template <typename Fn>
    void DeferOperation(Fn&& fn, bool high_priority = false) const {
        using TaskT = std::decay_t<Fn>;
        if (ops_.defer_operation) {
            auto* heap_task = new TaskT(std::forward<Fn>(fn));
            auto runner = [](void* ctx) {
                std::unique_ptr<TaskT> owned(static_cast<TaskT*>(ctx));
                (*owned)();
            };
            ops_.defer_operation(ops_.user_data, high_priority ? 1 : 0, runner, heap_task);
            return;
        }
        TaskT immediate(std::forward<Fn>(fn));
        immediate();
    }

    template <typename Fn>
    void DeferPriorityOperation(Fn&& fn) const {
        DeferOperation(std::forward<Fn>(fn), true);
    }

    void ReleaseExternalView(vk::ImageView view) const noexcept {
        if (ops_.on_release_external_view && view) {
            ops_.on_release_external_view(
                ops_.user_data,
                reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(view)));
        }
    }

    void ProfileMark(u64 zone_id, const char* label) const noexcept {
        if (ops_.on_gpu_profile_mark && label) {
            ops_.on_gpu_profile_mark(ops_.user_data, zone_id, label);
        }
    }

    void NoteTimeline(vk::Semaphore semaphore) const noexcept {
        if (ops_.on_note_timeline && semaphore) {
            ops_.on_note_timeline(
                ops_.user_data,
                reinterpret_cast<BineGpuVkSemaphore>(static_cast<VkSemaphore>(semaphore)));
        }
    }

    void LockSubmit() const noexcept {
        if (ops_.lock_submit) {
            ops_.lock_submit(ops_.user_data);
        }
    }

    void UnlockSubmit() const noexcept {
        if (ops_.unlock_submit) {
            ops_.unlock_submit(ops_.user_data);
        }
    }

    void RecordAsyncSubmit(vk::Semaphore wait0, u64 val0, vk::Semaphore wait1, u64 val1,
                           vk::Semaphore signal, u64 sig_val) const noexcept {
        if (ops_.on_record_async_submit) {
            ops_.on_record_async_submit(
                ops_.user_data,
                reinterpret_cast<BineGpuVkSemaphore>(static_cast<VkSemaphore>(wait0)), val0,
                reinterpret_cast<BineGpuVkSemaphore>(static_cast<VkSemaphore>(wait1)), val1,
                reinterpret_cast<BineGpuVkSemaphore>(static_cast<VkSemaphore>(signal)), sig_val);
        }
    }

private:
    BineUpscaleSyncOps ops_{};
};

} // namespace BineCore::Upscale
