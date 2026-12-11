// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine vulkan: platform-neutral window swapchain management, HDR10 PQ switching, and
// acquire/present synchronization with cached POD state (`BineVkSwapchainState`).
#pragma once

#include <string>
#include <vector>

#include "bine/gpu_vulkan_abi.h"
#include "common/types.h"
#include "vulkan/vk_common.h"

namespace BineCore::Vulkan {

class Instance;

class Swapchain {
public:
    Swapchain(const Instance& vk_instance, const BineVkSwapchainConfig& config);
    ~Swapchain();

    Swapchain(const Swapchain&) = delete;
    Swapchain& operator=(const Swapchain&) = delete;
    Swapchain(Swapchain&&) = delete;
    Swapchain& operator=(Swapchain&&) = delete;

    [[nodiscard]] bool AcquireNextImage();
    [[nodiscard]] bool Present(u64 present_id = 0);
    void Recreate(u32 new_width, u32 new_height);
    void SetHDR(bool enable_hdr);

    [[nodiscard]] const BineVkSwapchainState* GetState() const noexcept {
        return &state_;
    }

    [[nodiscard]] u32 GetWidth() const noexcept {
        return width;
    }
    [[nodiscard]] u32 GetHeight() const noexcept {
        return height;
    }
    [[nodiscard]] u32 GetImageCount() const noexcept {
        return image_count;
    }
    [[nodiscard]] vk::Extent2D GetExtent() const noexcept {
        return extent;
    }
    [[nodiscard]] vk::SurfaceFormatKHR GetSurfaceFormat() const noexcept {
        return sdr_format;
    }
    [[nodiscard]] vk::Image Image() const noexcept {
        return images[image_index];
    }
    [[nodiscard]] vk::ImageView ImageView() const noexcept {
        return views[image_index];
    }
    [[nodiscard]] vk::Semaphore GetImageAcquiredSemaphore() const noexcept {
        return acquired[frame_index];
    }
    [[nodiscard]] vk::Semaphore GetPresentReadySemaphore() const noexcept {
        return present_ready[image_index];
    }
    [[nodiscard]] bool IsPresentable() const noexcept {
        return swapchain && !zero_extent;
    }
    [[nodiscard]] bool HasHDR() const noexcept {
        return supports_hdr;
    }
    [[nodiscard]] bool GetHDR() const noexcept {
        return use_hdr;
    }

private:
    void DestroyResources();
    void Create(u32 new_width, u32 new_height);
    void QuerySurface();
    void ChoosePresentMode();
    void ChooseFormat();
    void SyncState() noexcept;

    const Instance& instance;
    BineVkSwapchainConfig config_{};
    std::string present_mode_name_storage_;
    BineVkSwapchainState state_{};
    vk::SurfaceKHR surface{};
    vk::SwapchainKHR swapchain{};
    std::vector<vk::Image> images;
    std::vector<vk::ImageView> views;
    std::vector<vk::Semaphore> acquired;
    std::vector<vk::Fence> acquire_fences;
    std::vector<u8> acquire_fence_pending;
    std::vector<vk::Semaphore> present_ready;

    vk::SurfaceFormatKHR sdr_format{};
    vk::PresentModeKHR present_mode{vk::PresentModeKHR::eFifo};
    vk::Extent2D extent{};
    vk::SurfaceTransformFlagBitsKHR transform{vk::SurfaceTransformFlagBitsKHR::eIdentity};
    vk::CompositeAlphaFlagBitsKHR composite_alpha{vk::CompositeAlphaFlagBitsKHR::eOpaque};

    u32 width = 0;
    u32 height = 0;
    u32 image_count = 0;
    u32 image_index = 0;
    u32 frame_index = 0;

    bool zero_extent = false;
    bool use_hdr = false;
    bool needs_recreation = true;
    bool supports_hdr = false;
};

} // namespace BineCore::Vulkan
