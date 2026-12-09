// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <bine/gpu_upscale_abi.h>

#include <array>

#include "common/types.h"

namespace BineCore::Upscale::V2Camera {

struct Camera {
    std::array<float, 12> view{};
    std::array<float, 12> inv_view{};
    std::array<float, 4> proj{};
    bool valid = false;
    bool translation_known = false;
};

[[nodiscard]] int GetMode() noexcept;
[[nodiscard]] u32 CameraBytes(u8 camera_layout) noexcept;
[[nodiscard]] bool FromViewAndProjection(const float* view_12, const float* proj_16,
                                         Camera& out) noexcept;
[[nodiscard]] bool FromViewProjection(const float* view_proj_16, Camera& out) noexcept;
[[nodiscard]] float MaxReprojectionError(const Camera& a_current, const Camera& a_previous,
                                         const Camera& b_current, const Camera& b_previous,
                                         float width, float height) noexcept;

void SetWorldCamera(const float position[3], const float forward[3]) noexcept;
void ClearWorldCamera() noexcept;
[[nodiscard]] bool WorldCamera(float position[3], float forward[3]) noexcept;

} // namespace BineCore::Upscale::V2Camera
