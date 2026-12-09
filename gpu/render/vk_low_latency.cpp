// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "render/vk_low_latency.h"

#include <algorithm>
#include <cstdio>

#include "vulkan/instance.h"
#include "vulkan/vk_assert.h"

namespace BineCore::Render {

namespace {

const char* ModeName(int mode) noexcept {
    switch (std::clamp(mode, 0, 2)) {
    case 0:
        return "off";
    case 1:
        return "on";
    case 2:
        return "boost";
    }
    return "off";
}

} // namespace

LowLatency& LowLatency::Get() noexcept {
    static LowLatency instance;
    return instance;
}

void LowLatency::Initialize(const BineCore::Vulkan::Instance& instance,
                            int initial_effective_mode) {
    const int mode = std::clamp(initial_effective_mode, 0, 2);
    device_ = instance.GetDevice();
    backend_ = instance.HasLowLatency() ? BINE_GPU_LOW_LATENCY_REFLEX
               : instance.HasAntiLag()  ? BINE_GPU_LOW_LATENCY_ANTI_LAG
                                        : BINE_GPU_LOW_LATENCY_NONE;
    available_ = backend_ != BINE_GPU_LOW_LATENCY_NONE;
    if (!available_) {
        std::printf("Low latency: neither VK_NV_low_latency2 (NVIDIA Reflex: NVIDIA's driver 550 "
                    "or newer) nor VK_AMD_anti_lag (AMD Anti-Lag 2: AMD's driver, Mesa's anti-lag "
                    "layer)\n");
        return;
    }
    if (backend_ == BINE_GPU_LOW_LATENCY_ANTI_LAG) {
        std::printf("Low latency: AMD Anti-Lag 2 (VK_AMD_anti_lag) available, %s\n",
                    mode != 0 ? "on" : "off");
        return;
    }
    const vk::SemaphoreTypeCreateInfo timeline{
        .semaphoreType = vk::SemaphoreType::eTimeline,
        .initialValue = 0,
    };
    auto [res, sem] = device_.createSemaphoreUnique({.pNext = &timeline});
    BINE_VK_ASSERT_MSG(res == vk::Result::eSuccess, "create the low latency semaphore: {}",
                       vk::to_string(res));
    sleep_semaphore_ = std::move(sem);
    std::printf("Low latency: NVIDIA Reflex (VK_NV_low_latency2) available, %s\n", ModeName(mode));
}

void LowLatency::FillStatus(BineGpuLowLatencyStatus& out_status) const noexcept {
    bine_gpu_low_latency_status_init(&out_status);
    out_status.available = available_ ? 1u : 0u;
    out_status.backend = static_cast<uint32_t>(backend_);
    out_status.render_present_id = RenderPresentId();
}

void LowLatency::SwapchainCreated(vk::SwapchainKHR created) {
    if (backend_ != BINE_GPU_LOW_LATENCY_REFLEX) {
        return;
    }
    std::scoped_lock lock{mutex_};
    swapchain_ = created;
    applied_mode_ = -1;
}

void LowLatency::SwapchainDestroying(vk::SwapchainKHR destroying) {
    if (backend_ != BINE_GPU_LOW_LATENCY_REFLEX) {
        return;
    }
    std::scoped_lock lock{mutex_};
    if (swapchain_ != destroying) {
        return;
    }
    if (sleep_value_ != 0 && sleep_semaphore_) {
        const vk::SemaphoreWaitInfo wait{
            .semaphoreCount = 1,
            .pSemaphores = &*sleep_semaphore_,
            .pValues = &sleep_value_,
        };
        (void)device_.waitSemaphores(wait, 100'000'000ull);
    }
    swapchain_ = nullptr;
    applied_mode_ = -1;
}

void LowLatency::ApplyMode(int effective_mode) {
    if (!available_) {
        return;
    }
    const int mode = std::clamp(effective_mode, 0, 2);
    if (backend_ == BINE_GPU_LOW_LATENCY_ANTI_LAG) {
        const int on = (mode != 0 && !generated_presents_.load(std::memory_order_relaxed)) ? 1 : 0;
        if (anti_lag_mode_.exchange(on, std::memory_order_relaxed) == on) {
            return;
        }
        if (!on) {
            const vk::AntiLagDataAMD data{.mode = vk::AntiLagModeAMD::eOff};
            device_.antiLagUpdateAMD(data);
        }
        std::printf("Low latency: AMD Anti-Lag 2 %s\n", on ? "on" : "off");
        return;
    }
    std::scoped_lock lock{mutex_};
    if (!swapchain_ || mode == applied_mode_) {
        return;
    }
    const vk::LatencySleepModeInfoNV info{
        .lowLatencyMode = mode != 0,
        .lowLatencyBoost = mode == 2,
        .minimumIntervalUs = 0,
    };
    const vk::Result result = device_.setLatencySleepModeNV(swapchain_, &info);
    if (result != vk::Result::eSuccess) {
        if (!told_.exchange(true, std::memory_order_relaxed)) {
            std::printf("Low latency: the driver refused the sleep mode (%s)\n",
                        vk::to_string(result).c_str());
        }
        return;
    }
    applied_mode_ = mode;
    std::printf("Low latency: %s\n", ModeName(mode));
}

void LowLatency::AntiLagStage(vk::AntiLagStageAMD stage, u64 id) {
    if (anti_lag_mode_.load(std::memory_order_relaxed) != 1) {
        return;
    }
    const vk::AntiLagPresentationInfoAMD presentation{.stage = stage, .frameIndex = id};
    const vk::AntiLagDataAMD data{
        .mode = vk::AntiLagModeAMD::eOn,
        .maxFPS = 0,
        .pPresentationInfo = &presentation,
    };
    if (stage != vk::AntiLagStageAMD::eInput) {
        device_.antiLagUpdateAMD(data);
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    device_.antiLagUpdateAMD(data);
    const auto now = std::chrono::steady_clock::now();
    slept_ns_ += static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now - start).count());
    ++slept_frames_;
    if (now - slept_report_ >= std::chrono::seconds(10)) {
        if (slept_report_ != std::chrono::steady_clock::time_point{}) {
            std::printf("Low latency: Anti-Lag 2 held the game's thread %.2f ms a frame (%llu "
                        "frames)\n",
                        static_cast<double>(slept_ns_) / 1e6 / static_cast<double>(slept_frames_),
                        static_cast<unsigned long long>(slept_frames_));
        }
        slept_report_ = now;
        slept_ns_ = 0;
        slept_frames_ = 0;
    }
}

void LowLatency::Marker(vk::LatencyMarkerNV marker, u64 id) {
    if (backend_ != BINE_GPU_LOW_LATENCY_REFLEX) {
        return;
    }
    std::scoped_lock lock{mutex_};
    if (!swapchain_ || applied_mode_ <= 0) {
        return;
    }
    const vk::SetLatencyMarkerInfoNV info{.presentID = id, .marker = marker};
    device_.setLatencyMarkerNV(swapchain_, &info);
}

void LowLatency::Sleep() {
    if (backend_ == BINE_GPU_LOW_LATENCY_ANTI_LAG) {
        AntiLagStage(vk::AntiLagStageAMD::eInput, sim_id_.load(std::memory_order_relaxed) + 1);
        return;
    }
    u64 value = 0;
    {
        std::scoped_lock lock{mutex_};
        if (!swapchain_ || applied_mode_ <= 0 || !sleep_semaphore_) {
            return;
        }
        value = ++sleep_value_;
        const vk::LatencySleepInfoNV info{.signalSemaphore = *sleep_semaphore_, .value = value};
        if (device_.latencySleepNV(swapchain_, &info) != vk::Result::eSuccess) {
            --sleep_value_;
            return;
        }
    }
    const vk::SemaphoreWaitInfo wait{
        .semaphoreCount = 1,
        .pSemaphores = &*sleep_semaphore_,
        .pValues = &value,
    };
    (void)device_.waitSemaphores(wait, 50'000'000ull);
}

void LowLatency::GameFrameStart() {
    if (!available_) {
        return;
    }
    frame_start_hooked_.store(true, std::memory_order_relaxed);
    Sleep();
    const u64 id = sim_id_.fetch_add(1, std::memory_order_relaxed) + 1;
    Marker(vk::LatencyMarkerNV::eSimulationStart, id);
}

void LowLatency::GameFrameEnd() {
    if (!available_) {
        return;
    }
    Marker(vk::LatencyMarkerNV::eSimulationEnd, sim_id_.load(std::memory_order_relaxed));
    if (!frame_start_hooked_.load(std::memory_order_relaxed)) {
        Sleep();
        const u64 id = sim_id_.fetch_add(1, std::memory_order_relaxed) + 1;
        Marker(vk::LatencyMarkerNV::eSimulationStart, id);
    }
}

void LowLatency::RenderSubmitStart() {
    if (!available_ || render_marked_.exchange(true, std::memory_order_relaxed)) {
        return;
    }
    Marker(vk::LatencyMarkerNV::eRendersubmitStart, render_id_.load(std::memory_order_relaxed));
}

u64 LowLatency::RenderSubmitEnd() {
    if (!available_) {
        return 0;
    }
    const u64 id = render_id_.load(std::memory_order_relaxed);
    if (!render_marked_.exchange(false, std::memory_order_relaxed)) {
        Marker(vk::LatencyMarkerNV::eRendersubmitStart, id);
    }
    Marker(vk::LatencyMarkerNV::eRendersubmitEnd, id);
    render_id_.store(id + 1, std::memory_order_relaxed);
    return id;
}

void LowLatency::PresentStart(u64 id, bool generated) {
    if (!available_ || id == 0) {
        return;
    }
    if (backend_ == BINE_GPU_LOW_LATENCY_ANTI_LAG) {
        if (!generated) {
            AntiLagStage(vk::AntiLagStageAMD::ePresent, id);
        }
        return;
    }
    Marker(generated ? vk::LatencyMarkerNV::eOutOfBandPresentStart
                     : vk::LatencyMarkerNV::ePresentStart,
           id);
}

void LowLatency::PresentEnd(u64 id, bool generated) {
    if (!available_ || id == 0) {
        return;
    }
    Marker(generated ? vk::LatencyMarkerNV::eOutOfBandPresentEnd : vk::LatencyMarkerNV::ePresentEnd,
           id);
}

} // namespace BineCore::Render
