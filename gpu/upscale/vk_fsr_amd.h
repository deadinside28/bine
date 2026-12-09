// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <memory>
#include <string>

#include "common/types.h"
#include "upscale/upscale_sync.h"
#include "upscale/vk_fsr4.h"
#include "vulkan/instance.h"
#include "vulkan/vk_common.h"

namespace BineCore::Upscale {

class FsrAmd {
public:
    FsrAmd(const Vulkan::Instance& instance, const SyncBridge& sync);
    ~FsrAmd();

    [[nodiscard]] bool Available() const noexcept;
    [[nodiscard]] u32 AvailableModelsMask() const noexcept;
    [[nodiscard]] const char* ProviderName() const noexcept;

    [[nodiscard]] bool Prepare(u32 output_width, u32 output_height, bool auto_exposure,
                               int requested_model = 0);
    [[nodiscard]] bool Record(const Fsr4Upscaler::Frame& frame, std::string& problem, bool& fatal);
    void Reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

class FgAmd {
public:
    FgAmd(const Vulkan::Instance& instance, const SyncBridge& sync);
    ~FgAmd();

    [[nodiscard]] bool Available() const noexcept;
    [[nodiscard]] bool Ready() const noexcept;
    [[nodiscard]] const char* ProviderName() const noexcept;

    [[nodiscard]] bool Ensure(u32 render_width, u32 render_height, u32 width, u32 height,
                              vk::Format format, bool& created, std::string& problem);
    void Destroy();

    struct Frame {
        vk::CommandBuffer cmdbuf{};
        Fsr4Upscaler::Image color;
        Fsr4Upscaler::Image hudless;
        Fsr4Upscaler::Image depth, motion;
        Fsr4Upscaler::Image output;
        float jitter[2]{};
        float frame_ms = 16.6f;
        float near_plane = 0.1f, far_plane = 3000.0f, vertical_fov = 1.0f;
        float camera_position[3]{}, camera_up[3]{}, camera_right[3]{}, camera_forward[3]{};
        bool reset = false;
        u64 frame_id = 0;
    };

    [[nodiscard]] bool Record(const Frame& frame, std::string& problem);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace BineCore::Upscale
