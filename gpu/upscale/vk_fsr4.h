// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <bine/gpu_upscale_abi.h>

#include <array>
#include <memory>
#include <string>

#include "common/types.h"
#include "upscale/upscale_sync.h"
#include "vulkan/instance.h"
#include "vulkan/vk_common.h"

namespace BineCore::Upscale {

class FsrAmd;

class Fsr4Upscaler {
public:
    Fsr4Upscaler(const Vulkan::Instance& instance, const SyncBridge& sync,
                 const char* fsr411_assets_dir = nullptr);
    ~Fsr4Upscaler();

    struct Image {
        vk::Image image{};
        vk::ImageView view{};
        u32 width = 0, height = 0;
        vk::Format format = vk::Format::eUndefined;
    };

    struct Frame {
        vk::CommandBuffer cmdbuf{};
        Image color, depth, motion, output;
        u32 render_width = 0, render_height = 0;
        int preset = 0;
        int provider_kind = BINE_UPSCALER_KIND_FSR4;
        int fsr4_model = 0;
        std::array<float, 2> jitter{};
        float frame_ms = 16.6f;
        float near_plane = 0.1f;
        float far_plane = 3000.0f;
        float vertical_fov = 1.0f;
        float sharpness = 0.0f;
        bool sharpen = false;
        bool reset = false;
        bool auto_exposure = true;
        bool skip_rcas = false;
        bool lean = false;
        bool motion_y_flip = false;
    };

    [[nodiscard]] bool Record(const Frame& frame);
    [[nodiscard]] bool Prepare(int provider_kind, int fsr4_model, bool auto_exposure, int preset,
                               u32 output_width, u32 output_height);
    void Reset();

    [[nodiscard]] const char* Problem() const noexcept;
    [[nodiscard]] bool Fatal() const noexcept;
    [[nodiscard]] bool AmdAvailable() const noexcept;
    [[nodiscard]] vk::ImageView MlsrOutputView() const noexcept;
    void GetStatus(BineFsr4StatusOut& out) const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace BineCore::Upscale
