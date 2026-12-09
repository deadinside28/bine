// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Platform-neutral RAII wrappers around `VmaAllocator` (`BineCore::Vulkan::Instance::GetAllocator()`).
#pragma once

#include <utility>
#include <vk_mem_alloc.h>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace BineCore::Upscale {

class OwnedVmaImage {
public:
    OwnedVmaImage() = default;
    OwnedVmaImage(vk::Device device, VmaAllocator allocator) noexcept
        : device_{device}, allocator_{allocator} {}

    ~OwnedVmaImage() {
        Destroy();
    }

    OwnedVmaImage(const OwnedVmaImage&) = delete;
    OwnedVmaImage& operator=(const OwnedVmaImage&) = delete;

    OwnedVmaImage(OwnedVmaImage&& other) noexcept
        : image_ci{other.image_ci},
          device_{std::exchange(other.device_, vk::Device{})},
          allocator_{std::exchange(other.allocator_, nullptr)},
          image_{std::exchange(other.image_, VK_NULL_HANDLE)},
          allocation_{std::exchange(other.allocation_, nullptr)} {}

    OwnedVmaImage& operator=(OwnedVmaImage&& other) noexcept {
        if (this != &other) {
            Destroy();
            image_ci = other.image_ci;
            device_ = std::exchange(other.device_, vk::Device{});
            allocator_ = std::exchange(other.allocator_, nullptr);
            image_ = std::exchange(other.image_, VK_NULL_HANDLE);
            allocation_ = std::exchange(other.allocation_, nullptr);
        }
        return *this;
    }

    bool Create(const vk::ImageCreateInfo& ci,
                VmaMemoryUsage mem_usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
                VmaAllocationCreateFlags flags = {}) noexcept {
        Destroy();
        if (!allocator_ || ci.extent.width == 0 || ci.extent.height == 0) {
            return false;
        }
        image_ci = ci;
        const VkImageCreateInfo raw_ci = static_cast<VkImageCreateInfo>(ci);
        VmaAllocationCreateInfo alloc_ci{};
        alloc_ci.usage = mem_usage;
        alloc_ci.flags = flags;
        VkImage created = VK_NULL_HANDLE;
        VmaAllocation alloc = nullptr;
        if (vmaCreateImage(allocator_, &raw_ci, &alloc_ci, &created, &alloc, nullptr) !=
            VK_SUCCESS) {
            image_ci = vk::ImageCreateInfo{};
            return false;
        }
        image_ = created;
        allocation_ = alloc;
        return true;
    }

    void Destroy() noexcept {
        if (image_ != VK_NULL_HANDLE && allocator_ != nullptr) {
            vmaDestroyImage(allocator_, image_, allocation_);
        }
        image_ = VK_NULL_HANDLE;
        allocation_ = nullptr;
        image_ci = vk::ImageCreateInfo{};
    }

    [[nodiscard]] vk::Image Handle() const noexcept {
        return vk::Image{image_};
    }
    operator vk::Image() const noexcept {
        return vk::Image{image_};
    }
    explicit operator bool() const noexcept {
        return image_ != VK_NULL_HANDLE;
    }

    vk::ImageCreateInfo image_ci{};

private:
    vk::Device device_{};
    VmaAllocator allocator_{};
    VkImage image_ = VK_NULL_HANDLE;
    VmaAllocation allocation_ = nullptr;
};

struct OwnedVmaBuffer {
    vk::Buffer handle{};
    VmaAllocator allocator = nullptr;
    VmaAllocation allocation = nullptr;
    VmaAllocationInfo info{};

    OwnedVmaBuffer() = default;
    ~OwnedVmaBuffer() {
        Destroy();
    }

    OwnedVmaBuffer(const OwnedVmaBuffer&) = delete;
    OwnedVmaBuffer& operator=(const OwnedVmaBuffer&) = delete;

    OwnedVmaBuffer(OwnedVmaBuffer&& other) noexcept
        : handle{std::exchange(other.handle, vk::Buffer{})},
          allocator{std::exchange(other.allocator, nullptr)},
          allocation{std::exchange(other.allocation, nullptr)},
          info{std::exchange(other.info, VmaAllocationInfo{})} {}

    OwnedVmaBuffer& operator=(OwnedVmaBuffer&& other) noexcept {
        if (this != &other) {
            Destroy();
            handle = std::exchange(other.handle, vk::Buffer{});
            allocator = std::exchange(other.allocator, nullptr);
            allocation = std::exchange(other.allocation, nullptr);
            info = std::exchange(other.info, VmaAllocationInfo{});
        }
        return *this;
    }

    explicit operator bool() const noexcept {
        return static_cast<bool>(handle);
    }

    void Destroy() noexcept {
        if (handle && allocator) {
            vmaDestroyBuffer(allocator, static_cast<VkBuffer>(handle), allocation);
        }
        handle = vk::Buffer{};
        allocator = nullptr;
        allocation = nullptr;
        info = {};
    }

    [[nodiscard]] vk::DeviceSize SizeBytes() const noexcept {
        return info.size;
    }
};

} // namespace BineCore::Upscale
