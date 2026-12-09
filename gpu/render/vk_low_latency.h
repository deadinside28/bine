// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine render: NVIDIA Reflex (`VK_NV_low_latency2`) and AMD Anti-Lag 2 (`VK_AMD_anti_lag`) pacing.
#pragma once

#include <atomic>
#include <chrono>
#include <mutex>

#include "bine/gpu_render_abi.h"
#include "common/types.h"
#include "vulkan/vk_common.h"

namespace BineCore::Vulkan {
class Instance;
}

namespace BineCore::Render {

class LowLatency {
public:
    static LowLatency& Get() noexcept;

    void Initialize(const BineCore::Vulkan::Instance& instance, int initial_effective_mode);

    [[nodiscard]] bool Available() const noexcept {
        return available_;
    }
    [[nodiscard]] BineGpuLowLatencyBackend GetBackend() const noexcept {
        return backend_;
    }

    void FillStatus(BineGpuLowLatencyStatus& out_status) const noexcept;

    void SwapchainCreated(vk::SwapchainKHR swapchain);
    void SwapchainDestroying(vk::SwapchainKHR swapchain);
    void ApplyMode(int effective_mode);
    void SetGeneratedPresents(bool on) noexcept {
        generated_presents_.store(on, std::memory_order_relaxed);
    }

    void GameFrameStart();
    void GameFrameEnd();

    [[nodiscard]] u64 RenderPresentId() const noexcept {
        return render_id_.load(std::memory_order_relaxed);
    }
    void RenderSubmitStart();
    u64 RenderSubmitEnd();

    void PresentStart(u64 id, bool generated);
    void PresentEnd(u64 id, bool generated);

private:
    void Marker(vk::LatencyMarkerNV marker, u64 id);
    void Sleep();
    void AntiLagStage(vk::AntiLagStageAMD stage, u64 id);

    vk::Device device_{};
    bool available_ = false;
    BineGpuLowLatencyBackend backend_ = BINE_GPU_LOW_LATENCY_NONE;
    std::atomic<int> anti_lag_mode_{-1};
    std::atomic<bool> generated_presents_{false};
    u64 slept_ns_ = 0;
    u64 slept_frames_ = 0;
    std::chrono::steady_clock::time_point slept_report_{};
    mutable std::mutex mutex_{};
    vk::SwapchainKHR swapchain_{};
    vk::UniqueSemaphore sleep_semaphore_{};
    u64 sleep_value_ = 0;
    int applied_mode_ = -1;

    std::atomic<u64> sim_id_{0};
    std::atomic<u64> render_id_{1};
    std::atomic<bool> render_marked_{false};
    std::atomic<bool> frame_start_hooked_{false};
    std::atomic<bool> told_{false};
};

} // namespace BineCore::Render
