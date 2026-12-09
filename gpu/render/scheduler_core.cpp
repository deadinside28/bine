// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "render/scheduler_core.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>

#include <boost/container/small_vector.hpp>

#include "common/thread.h"
#include "render/direct_submit_batch.h"
#include "render/submit_mutex.h"
#include "render/vk_breadcrumbs.h"
#include "render/vk_low_latency.h"
#include "render/vk_submit_sync.h"
#include "vulkan/instance.h"
#include "vulkan/timeline.h"

namespace BineCore::Render {

namespace {

u32 HostCopySlotOf(u64 granule, u32 slots) noexcept {
    return static_cast<u32>((granule * 0x9e3779b97f4a7c15ull) >> 40) % slots;
}

} // namespace

SchedulerCore::SchedulerCore(const BineGpuSchedulerCoreConfig& cfg)
    : instance_{reinterpret_cast<const BineCore::Vulkan::Instance*>(cfg.instance)},
      work_timeline_{reinterpret_cast<BineCore::Vulkan::Semaphore*>(cfg.work_timeline)},
      renders_frames_{cfg.renders_frames != 0u},
      pending_poll_limit_enabled_{cfg.pending_poll_limit_enabled != 0u},
      tick_wait_watchdog_enabled_{cfg.tick_wait_watchdog_enabled != 0u} {
    if (work_timeline_ != nullptr) {
        priority_ops_thread_ =
            std::jthread([this](std::stop_token stop) { PriorityOpsLoop(stop); });
    }
}

SchedulerCore::~SchedulerCore() {
    if (priority_ops_thread_.joinable()) {
        priority_ops_thread_.request_stop();
        priority_ops_cv_.notify_all();
        priority_ops_thread_.join();
    }
    {
        std::scoped_lock lk{priority_ops_mutex_};
        priority_ops_.clear();
    }
    {
        std::scoped_lock lk{pending_ops_mutex_};
        pending_ops_.clear();
        num_pending_ops_.store(0u, std::memory_order_release);
    }
    {
        std::scoped_lock lk{submit_defer_mutex_};
        submit_deferred_.clear();
        num_submit_deferred_.store(0u, std::memory_order_release);
    }
}

vk::Result SchedulerCore::QueueSubmit(const BineGpuQueueSubmitDesc& desc) {
    if (instance_ == nullptr) {
        return vk::Result::eErrorInitializationFailed;
    }
    const u32 wait_count = std::min<u32>(desc.num_waits, BINE_GPU_MAX_SUBMIT_SEMAPHORES);
    const u32 sig_count = std::min<u32>(desc.num_signals, BINE_GPU_MAX_SUBMIT_SEMAPHORES);

    std::array<vk::SemaphoreSubmitInfo, BINE_GPU_MAX_SUBMIT_SEMAPHORES> waits{};
    for (u32 i = 0; i < wait_count; ++i) {
        const auto& w = desc.waits[i];
        waits[i] = vk::SemaphoreSubmitInfo{
            .semaphore = vk::Semaphore{static_cast<VkSemaphore>(w.semaphore)},
            .value = w.value,
            .stageMask = w.stage_mask != 0ull
                             ? vk::PipelineStageFlags2{w.stage_mask}
                             : vk::PipelineStageFlags2{vk::PipelineStageFlagBits2::eAllCommands},
        };
    }

    std::array<vk::SemaphoreSubmitInfo, BINE_GPU_MAX_SUBMIT_SEMAPHORES> signals{};
    for (u32 i = 0; i < sig_count; ++i) {
        const auto& s = desc.signals[i];
        signals[i] = vk::SemaphoreSubmitInfo{
            .semaphore = vk::Semaphore{static_cast<VkSemaphore>(s.semaphore)},
            .value = s.value,
            .stageMask = s.stage_mask != 0ull
                             ? vk::PipelineStageFlags2{s.stage_mask}
                             : vk::PipelineStageFlags2{vk::PipelineStageFlagBits2::eAllCommands},
        };
    }

    boost::container::small_vector<vk::CommandBufferSubmitInfo, 32> buffers;
    if (desc.cmdbufs != nullptr && desc.num_cmdbufs != 0u) {
        buffers.reserve(desc.num_cmdbufs);
        for (u32 i = 0; i < desc.num_cmdbufs; ++i) {
            buffers.push_back(vk::CommandBufferSubmitInfo{
                .commandBuffer = vk::CommandBuffer{desc.cmdbufs[i]},
            });
        }
    }

    u64 present_id = desc.present_id;
    auto& low_latency = LowLatency::Get();
    if (renders_frames_.load(std::memory_order_acquire) && present_id == 0ull &&
        low_latency.Available()) {
        present_id = low_latency.RenderPresentId();
        low_latency.RenderSubmitStart();
    }

    const vk::LatencySubmissionPresentIdNV latency_id{.presentID = present_id};
    const vk::SubmitInfo2 submit{
        .pNext = (present_id != 0ull &&
                  low_latency.GetBackend() == BINE_GPU_LOW_LATENCY_REFLEX)
                     ? &latency_id
                     : nullptr,
        .waitSemaphoreInfoCount = wait_count,
        .pWaitSemaphoreInfos = waits.data(),
        .commandBufferInfoCount = static_cast<u32>(buffers.size()),
        .pCommandBufferInfos = buffers.data(),
        .signalSemaphoreInfoCount = sig_count,
        .pSignalSemaphoreInfos = signals.data(),
    };

    const vk::Fence fence{static_cast<VkFence>(desc.fence)};
    vk::Result result = vk::Result::eSuccess;
    {
        SubmitLock queue_lock{QueueMutex(), "scheduler.queue-submit"};
        if (desc.before_submit_fn != nullptr) {
            desc.before_submit_fn(desc.before_submit_user_data);
        }
        if (SubmitSync::Enabled()) {
            SubmitSync::Record(
                instance_->GetDevice(), instance_->GetGraphicsQueue(),
                static_cast<BineGpuSubmitKind>(desc.submit_kind),
                std::span<const vk::SemaphoreSubmitInfo>{waits.data(), wait_count},
                std::span<const vk::SemaphoreSubmitInfo>{signals.data(), sig_count});
        }
        result = instance_->GetGraphicsQueue().submit2(submit, fence);
    }
    if (result == vk::Result::eErrorDeviceLost) {
        Breadcrumbs::ReportDeviceLost("submit");
    }
    return result;
}

void SchedulerCore::CmdBeginRendering(vk::CommandBuffer cmdbuf, const BineGpuRenderingDesc& desc) {
    if (!cmdbuf) {
        return;
    }
    if ((desc.flags & BINE_GPU_RENDERING_EMIT_PRE_HOST_BARRIER) != 0u) {
        const vk::MemoryBarrier2 host_barrier{
            .srcStageMask = vk::PipelineStageFlags2{desc.pre_barrier_src_stage},
            .srcAccessMask = vk::AccessFlags2{desc.pre_barrier_src_access},
            .dstStageMask = vk::PipelineStageFlags2{desc.pre_barrier_dst_stage},
            .dstAccessMask = vk::AccessFlags2{desc.pre_barrier_dst_access},
        };
        cmdbuf.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &host_barrier});
    }
    if (desc.crumb_id != 0u) {
        Breadcrumbs::Mark(cmdbuf, desc.crumb_stream, desc.crumb_id, false);
    }

    const u32 num_colors =
        std::min<u32>(desc.num_color_attachments, BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS);
    std::array<vk::RenderingAttachmentInfo, BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS> colors{};
    for (u32 i = 0; i < num_colors; ++i) {
        const auto& c = desc.colors[i];
        vk::ClearValue clear{};
        std::memcpy(clear.color.uint32.data(), c.clear_value, sizeof(c.clear_value));
        colors[i] = vk::RenderingAttachmentInfo{
            .imageView = vk::ImageView{static_cast<VkImageView>(c.image_view)},
            .imageLayout = static_cast<vk::ImageLayout>(c.image_layout),
            .loadOp = static_cast<vk::AttachmentLoadOp>(c.load_op),
            .storeOp = static_cast<vk::AttachmentStoreOp>(c.store_op),
            .clearValue = clear,
        };
    }

    vk::RenderingAttachmentInfo depth_att{};
    if (desc.has_depth != 0u) {
        vk::ClearValue clear{};
        clear.depthStencil.depth = std::bit_cast<float>(desc.depth.clear_value[0]);
        clear.depthStencil.stencil = desc.depth.clear_value[1];
        depth_att = vk::RenderingAttachmentInfo{
            .imageView = vk::ImageView{static_cast<VkImageView>(desc.depth.image_view)},
            .imageLayout = static_cast<vk::ImageLayout>(desc.depth.image_layout),
            .loadOp = static_cast<vk::AttachmentLoadOp>(desc.depth.load_op),
            .storeOp = static_cast<vk::AttachmentStoreOp>(desc.depth.store_op),
            .clearValue = clear,
        };
    }

    vk::RenderingAttachmentInfo stencil_att{};
    if (desc.has_stencil != 0u) {
        vk::ClearValue clear{};
        clear.depthStencil.depth = std::bit_cast<float>(desc.stencil.clear_value[0]);
        clear.depthStencil.stencil = desc.stencil.clear_value[1];
        stencil_att = vk::RenderingAttachmentInfo{
            .imageView = vk::ImageView{static_cast<VkImageView>(desc.stencil.image_view)},
            .imageLayout = static_cast<vk::ImageLayout>(desc.stencil.image_layout),
            .loadOp = static_cast<vk::AttachmentLoadOp>(desc.stencil.load_op),
            .storeOp = static_cast<vk::AttachmentStoreOp>(desc.stencil.store_op),
            .clearValue = clear,
        };
    }

    vk::RenderingFlags vk_flags{};
    if ((desc.flags & BINE_GPU_RENDERING_CONTENTS_SECONDARY) != 0u) {
        vk_flags |= vk::RenderingFlagBits::eContentsSecondaryCommandBuffers;
    }
    if ((desc.flags & BINE_GPU_RENDERING_CONTENTS_INLINE) != 0u) {
        vk_flags |= vk::RenderingFlagBits::eContentsInlineKHR;
    }

    const vk::RenderingInfo info{
        .flags = vk_flags,
        .renderArea = {{0, 0}, {desc.width, desc.height}},
        .layerCount = desc.layer_count != 0u ? desc.layer_count : 1u,
        .colorAttachmentCount = num_colors,
        .pColorAttachments = num_colors != 0u ? colors.data() : nullptr,
        .pDepthAttachment = desc.has_depth != 0u ? &depth_att : nullptr,
        .pStencilAttachment = desc.has_stencil != 0u ? &stencil_att : nullptr,
    };
    cmdbuf.beginRendering(info);
}

void SchedulerCore::CmdEndRendering(vk::CommandBuffer cmdbuf, u32 crumb_stream, u32 crumb_id) {
    if (!cmdbuf) {
        return;
    }
    cmdbuf.endRendering();
    if (crumb_id != 0u) {
        Breadcrumbs::Mark(cmdbuf, crumb_stream, crumb_id, true);
    }
}

void SchedulerCore::NoteHostCopySource(u64 address, u64 size, u64* out_seq) {
    if (size == 0) {
        if (out_seq != nullptr) {
            std::scoped_lock lk{host_copy_mutex_};
            *out_seq = host_copy_source_seq_;
        }
        return;
    }
    const u64 first = address >> kHostCopyGranuleShift;
    const u64 last = (address + size - 1) >> kHostCopyGranuleShift;
    std::scoped_lock lk{host_copy_mutex_};
    const u64 seq = ++host_copy_source_seq_;
    if (out_seq != nullptr) {
        *out_seq = seq;
    }
    if (last - first >= kHostCopyMaxGranules) {
        host_copy_big_seq_ = seq;
        return;
    }
    for (u64 g = first; g <= last; ++g) {
        auto& slot = host_copy_slots_[HostCopySlotOf(g, kHostCopySlots)];
        if (slot.seq > host_copy_sources_done_ && slot.granule != g) {
            slot.granule = kHostCopyWildcard;
        } else if (slot.granule != kHostCopyWildcard || slot.seq <= host_copy_sources_done_) {
            slot.granule = g;
        }
        slot.seq = seq;
    }
}

bool SchedulerCore::HasHostCopyOverlap(u64 address, u64 size) {
    std::scoped_lock lk{host_copy_mutex_};
    bool overlap = host_copy_big_seq_ > host_copy_sources_done_;
    const u64 first = address >> kHostCopyGranuleShift;
    const u64 last = (address + std::max<u64>(size, 1ull) - 1ull) >> kHostCopyGranuleShift;
    if (last - first >= kHostCopyMaxGranules) {
        overlap = true;
    }
    for (u64 g = first; !overlap && g <= last; ++g) {
        const auto& slot = host_copy_slots_[HostCopySlotOf(g, kHostCopySlots)];
        overlap = slot.seq > host_copy_sources_done_ &&
                  (slot.granule == g || slot.granule == kHostCopyWildcard);
    }
    return overlap;
}

u64 SchedulerCore::CurrentHostCopySeq() {
    std::scoped_lock lk{host_copy_mutex_};
    return host_copy_source_seq_;
}

void SchedulerCore::MarkHostCopiesDone(u64 seen_seq) {
    std::scoped_lock lk{host_copy_mutex_};
    host_copy_sources_done_ = std::max(host_copy_sources_done_, seen_seq);
}

void SchedulerCore::DeferOperation(u64 gpu_tick, BineGpuRenderVoidTaskFn task_fn, void* user_data,
                                   BineGpuRenderDestroyCtxFn destroy_fn) {
    VoidCallback cb{gpu_tick, task_fn, user_data, destroy_fn};
    if (cb.task_fn == nullptr) {
        return;
    }
    std::scoped_lock lk{pending_ops_mutex_};
    pending_ops_.push_back(std::move(cb));
    num_pending_ops_.fetch_add(1u, std::memory_order_release);
}

u32 SchedulerCore::PopPendingOperations(bool force_poll) {
    if (num_pending_ops_.load(std::memory_order_acquire) == 0u || work_timeline_ == nullptr) {
        return 0u;
    }
    std::scoped_lock lk{pending_ops_mutex_};
    if (pending_ops_.empty()) {
        return 0u;
    }
    if (!work_timeline_->IsFree(pending_ops_.front().gpu_tick)) {
        if (!force_poll && pending_poll_limit_enabled_ && ((++pending_polls_ & 31u) != 0u)) {
            return 0u;
        }
        work_timeline_->Refresh();
    }
    u32 executed = 0u;
    while (!pending_ops_.empty() && work_timeline_->IsFree(pending_ops_.front().gpu_tick)) {
        VoidCallback op = std::move(pending_ops_.front());
        pending_ops_.pop_front();
        num_pending_ops_.fetch_sub(1u, std::memory_order_release);
        op.Run();
        ++executed;
    }
    return executed;
}

void SchedulerCore::DeferPriorityOperation(u64 gpu_tick, BineGpuRenderVoidTaskFn task_fn,
                                           void* user_data,
                                           BineGpuRenderDestroyCtxFn destroy_fn) {
    VoidCallback cb{gpu_tick, task_fn, user_data, destroy_fn};
    if (cb.task_fn == nullptr) {
        return;
    }
    if (work_timeline_ == nullptr) {
        cb.Run();
        return;
    }
    {
        std::scoped_lock lk{priority_ops_mutex_};
        priority_ops_.push_back(std::move(cb));
    }
    priority_ops_cv_.notify_one();
}

void SchedulerCore::PriorityOpsLoop(std::stop_token stop) {
    Common::SetCurrentThreadName("bine:SchedOps");
    while (true) {
        VoidCallback op;
        {
            std::unique_lock lk{priority_ops_mutex_};
            if (!priority_ops_cv_.wait(lk, stop, [this] { return !priority_ops_.empty(); })) {
                return;
            }
            op = std::move(priority_ops_.front());
            priority_ops_.pop_front();
        }
        if (work_timeline_ != nullptr) {
            work_timeline_->Wait(op.gpu_tick);
        }
        if (stop.stop_requested()) {
            return;
        }
        op.Run();
    }
}

void SchedulerCore::DeferToSubmission(u64 batch_seq, BineGpuRenderTickTaskFn task_fn,
                                      void* user_data, BineGpuRenderDestroyCtxFn destroy_fn) {
    TickCallback cb{batch_seq, task_fn, user_data, destroy_fn};
    if (cb.task_fn == nullptr) {
        return;
    }
    std::scoped_lock lk{submit_defer_mutex_};
    submit_deferred_.push_back(std::move(cb));
    num_submit_deferred_.fetch_add(1u, std::memory_order_release);
}

u32 SchedulerCore::RunSubmissionDeferred(std::span<const u64> batch_seqs,
                                         std::span<const u64> timeline_ticks) {
    const std::size_t count = std::min(batch_seqs.size(), timeline_ticks.size());
    if (count == 0u || num_submit_deferred_.load(std::memory_order_acquire) == 0u) {
        return 0u;
    }
    const u64 max_batch_seq = batch_seqs[count - 1u];
    struct ReadyItem {
        TickCallback cb;
        u64 tick = 0;
    };
    std::vector<ReadyItem> ready;
    {
        std::scoped_lock lk{submit_defer_mutex_};
        std::size_t keep = 0;
        for (std::size_t i = 0; i < submit_deferred_.size(); ++i) {
            TickCallback& entry = submit_deferred_[i];
            if (entry.batch_seq > max_batch_seq) {
                if (keep != i) {
                    submit_deferred_[keep] = std::move(entry);
                }
                ++keep;
            } else {
                u64 assigned_tick = timeline_ticks[count - 1u];
                for (std::size_t b = 0; b < count; ++b) {
                    if (entry.batch_seq <= batch_seqs[b]) {
                        assigned_tick = timeline_ticks[b];
                        break;
                    }
                }
                ready.push_back(ReadyItem{std::move(entry), assigned_tick});
            }
        }
        const u32 removed = static_cast<u32>(submit_deferred_.size() - keep);
        submit_deferred_.resize(keep);
        if (removed != 0u) {
            num_submit_deferred_.fetch_sub(removed, std::memory_order_release);
        }
    }
    for (ReadyItem& item : ready) {
        item.cb.Run(item.tick);
    }
    return static_cast<u32>(ready.size());
}

bool SchedulerCore::NoteSubmitted(u64 submitted_tick) noexcept {
    if (!AdvanceSubmittedWatermark(submitted_tick_, submitted_tick, std::memory_order_seq_cst)) {
        return false;
    }
    submitted_tick_.notify_all();
    if (submitted_cv_waiters_.load(std::memory_order_seq_cst) != 0u) [[unlikely]] {
        std::scoped_lock lk{submitted_cv_mutex_};
        submitted_cv_.notify_all();
    }
    return true;
}

void SchedulerCore::WaitSubmitted(u64 target_tick, DirectSubmitPool* wake_pool) {
    u64 submitted = submitted_tick_.load(std::memory_order_acquire);
    if (submitted >= target_tick) {
        return;
    }
    struct ActiveScope {
        std::atomic<u32>& counter;
        explicit ActiveScope(std::atomic<u32>& c) noexcept : counter{c} {
            counter.fetch_add(1u, std::memory_order_acq_rel);
        }
        ~ActiveScope() noexcept {
            counter.fetch_sub(1u, std::memory_order_acq_rel);
        }
    } active_scope{active_submit_waiters_};

    if (wake_pool != nullptr) {
        wake_pool->WakeConsumer();
    }
    if (!tick_wait_watchdog_enabled_) {
        while (submitted < target_tick) {
            submitted_tick_.wait(submitted, std::memory_order_acquire);
            submitted = submitted_tick_.load(std::memory_order_acquire);
        }
        return;
    }

    std::unique_lock lk{submitted_cv_mutex_};
    struct CvScope {
        std::atomic<u32>& counter;
        explicit CvScope(std::atomic<u32>& c) noexcept : counter{c} {
            counter.fetch_add(1u, std::memory_order_seq_cst);
        }
        ~CvScope() noexcept {
            counter.fetch_sub(1u, std::memory_order_acq_rel);
        }
    } cv_scope{submitted_cv_waiters_};

    const auto start = std::chrono::steady_clock::now();
    auto next_report = start + std::chrono::seconds(5);
    while ((submitted = submitted_tick_.load(std::memory_order_seq_cst)) < target_tick) {
        submitted_cv_.wait_for(lk, std::chrono::seconds(1));
        const auto now = std::chrono::steady_clock::now();
        if (now < next_report) {
            continue;
        }
        next_report = now + std::chrono::seconds(5);
        u64 recording_tick = 0ull;
        u64 gpu_done = 0ull;
        if (work_timeline_ != nullptr) {
            work_timeline_->Refresh();
            recording_tick = work_timeline_->CurrentTick();
            gpu_done = work_timeline_->KnownGpuTick();
        }
        std::printf("GPU tick wait: submission %llu not handed to the queue after %lld s "
                    "(recording %llu, handed to the queue %llu, GPU finished %llu)\n",
                    (unsigned long long)target_tick,
                    (long long)std::chrono::duration_cast<std::chrono::seconds>(now - start).count(),
                    (unsigned long long)recording_tick, (unsigned long long)submitted,
                    (unsigned long long)gpu_done);
        std::fflush(stdout);
    }
}

} // namespace BineCore::Render
