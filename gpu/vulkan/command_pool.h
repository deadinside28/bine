// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine vulkan: transient primary and secondary command buffer pools gated by timeline semaphore
// ticks (grown four buffers at a time).
#pragma once

#include <vector>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace BineCore::Vulkan {

class Instance;
class Semaphore;

class CommandPool {
public:
    CommandPool(const Instance& instance, Semaphore* timeline);
    ~CommandPool();

    CommandPool(const CommandPool&) = delete;
    CommandPool& operator=(const CommandPool&) = delete;

    [[nodiscard]] vk::CommandBuffer Commit();

private:
    struct Entry {
        vk::CommandBuffer buffer;
        u64 tick;
    };
    void Grow();

    const Instance& instance;
    Semaphore* timeline;
    vk::UniqueCommandPool pool;
    std::vector<Entry> entries;
    size_t next = 0;
};

class SecondaryCommandPool {
public:
    SecondaryCommandPool(const Instance& instance, Semaphore* timeline);
    ~SecondaryCommandPool();

    SecondaryCommandPool(const SecondaryCommandPool&) = delete;
    SecondaryCommandPool& operator=(const SecondaryCommandPool&) = delete;

    [[nodiscard]] vk::CommandBuffer Commit();
    void Release(vk::CommandBuffer buffer);

private:
    struct Entry {
        vk::CommandBuffer buffer;
        u64 tick;
        bool free = true;
    };
    void Grow();

    const Instance& instance;
    Semaphore* timeline;
    vk::UniqueCommandPool pool;
    std::vector<Entry> entries;
    size_t next = 0;
};

} // namespace BineCore::Vulkan
