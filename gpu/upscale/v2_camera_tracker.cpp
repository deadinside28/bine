// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "upscale/v2_camera_tracker.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "shader/v2/plan/motion_plan.h"
#include "shim/bb_env.h"
#include "upscale/camera_matrices.h"

namespace BineCore::Upscale::V2Camera {

namespace {

using CameraMatrices::Affine;

struct PublishedWorldCamera {
    std::atomic<bool> valid{false};
    std::array<std::atomic<u32>, 3> forward{};
    std::array<std::atomic<u32>, 3> position{};
};

PublishedWorldCamera g_published_camera;

bool Finite(const float* data, u32 count) {
    return data != nullptr &&
           std::all_of(data, data + count, [](float v) noexcept { return std::isfinite(v); });
}

float RowDot(const float* a, const float* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

float RowNorm(const float* v) {
    return std::sqrt(RowDot(v, v));
}

bool RigidRows(const Affine& view) {
    const std::array<const float*, 3> r{&view[0], &view[4], &view[8]};
    for (int i = 0; i < 3; ++i) {
        const float norm = std::sqrt(RowDot(r[i], r[i]));
        if (std::abs(norm - 1.0f) > 0.05f) {
            return false;
        }
        for (int j = i + 1; j < 3; ++j) {
            if (std::abs(RowDot(r[i], r[j])) > 0.05f) {
                return false;
            }
        }
    }
    return true;
}

bool Finish(Camera& out) {
    if (!RigidRows(out.view) || !CameraMatrices::Usable(out.proj)) {
        out = {};
        return false;
    }
    out.inv_view = CameraMatrices::InverseAffine(out.view);
    out.valid = true;
    out.translation_known =
        std::abs(out.view[3]) + std::abs(out.view[7]) + std::abs(out.view[11]) > 1e-3f;
    return true;
}

bool Perspective(const float* p, std::array<float, 4>& scales, bool& flip_z) {
    const auto near_zero = [](float v) { return std::abs(v) < 1e-4f; };
    const auto unit = [](float v) { return std::abs(std::abs(v) - 1.0f) < 1e-3f; };
    if (near_zero(p[12]) && near_zero(p[13]) && near_zero(p[15]) && unit(p[14])) {
        flip_z = p[14] < 0.0f;
        scales = {p[0], p[5], flip_z ? -p[10] : p[10], p[11]};
        return true;
    }
    if (near_zero(p[3]) && near_zero(p[7]) && near_zero(p[15]) && unit(p[11])) {
        flip_z = p[11] < 0.0f;
        scales = {p[0], p[5], flip_z ? -p[10] : p[10], p[14]};
        return true;
    }
    return false;
}

struct Projected {
    float x, y;
    bool ok;
};

Projected Project(const Camera& camera, const float* world) {
    float view[3];
    for (int r = 0; r < 3; ++r) {
        view[r] = camera.view[r * 4] * world[0] + camera.view[r * 4 + 1] * world[1] +
                  camera.view[r * 4 + 2] * world[2] + camera.view[r * 4 + 3];
    }
    if (std::abs(view[2]) < 1e-6f) {
        return {0, 0, false};
    }
    return {camera.proj[0] * view[0] / view[2], camera.proj[1] * view[1] / view[2], true};
}

} // namespace

int GetMode() noexcept {
    static const int mode = [] {
        const char* value = bb_env("BB_V2_UNIVERSAL_CAMERA");
        if (value == nullptr || std::strcmp(value, "1") == 0) {
            return int(BINE_V2_CAMERA_ON);
        }
        return std::strcmp(value, "verify") == 0 ? int(BINE_V2_CAMERA_VERIFY)
                                                 : int(BINE_V2_CAMERA_OFF);
    }();
    return mode;
}

u32 CameraBytes(u8 camera_layout) noexcept {
    switch (static_cast<GcnV2::Plan::CameraLayout>(camera_layout)) {
    case GcnV2::Plan::CameraLayout::View3x4Projection4x4:
        return 48u;
    case GcnV2::Plan::CameraLayout::ViewProjection4x4:
        return 64u;
    case GcnV2::Plan::CameraLayout::None:
        break;
    }
    return 0u;
}

bool FromViewAndProjection(const float* view, const float* projection, Camera& out) noexcept {
    out = {};
    if (!Finite(view, 12) || !Finite(projection, 16)) {
        return false;
    }
    bool flip_z = false;
    if (!Perspective(projection, out.proj, flip_z)) {
        return false;
    }
    std::memcpy(out.view.data(), view, sizeof(out.view));
    if (flip_z) {
        for (int c = 0; c < 4; ++c) {
            out.view[8 + c] = -out.view[8 + c];
        }
    }
    return Finish(out);
}

bool FromViewProjection(const float* view_projection, Camera& out) noexcept {
    out = {};
    if (!Finite(view_projection, 16)) {
        return false;
    }
    std::array<float, 16> m;
    std::memcpy(m.data(), view_projection, sizeof(m));
    if (std::abs(RowNorm(&m[12]) - 1.0f) > 0.05f) {
        const std::array<float, 16> t = m;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                m[r * 4 + c] = t[c * 4 + r];
            }
        }
        if (std::abs(RowNorm(&m[12]) - 1.0f) > 0.05f) {
            return false;
        }
    }
    const float* r0 = &m[0];
    const float* r1 = &m[4];
    const float* r2 = &m[8];
    const float* r3 = &m[12];
    const float xs = RowNorm(r0);
    const float ys = RowNorm(r1);
    if (xs < 1e-6f || ys < 1e-6f) {
        return false;
    }
    for (int c = 0; c < 4; ++c) {
        out.view[c] = r0[c] / xs;
        out.view[4 + c] = r1[c] / ys;
        out.view[8 + c] = r3[c];
    }
    const float zs = RowDot(r2, r3);
    for (int c = 0; c < 3; ++c) {
        if (std::abs(r2[c] - zs * r3[c]) > 1e-3f * std::max(1.0f, std::abs(zs))) {
            out = {};
            return false;
        }
    }
    out.proj = {xs, ys, zs, r2[3] - zs * r3[3]};
    const auto minor2x2 = [&](int c0, int c1) noexcept {
        return out.view[4 + c0] * out.view[8 + c1] - out.view[4 + c1] * out.view[8 + c0];
    };
    const float det = out.view[0] * minor2x2(1, 2) - out.view[1] * minor2x2(0, 2) +
                      out.view[2] * minor2x2(0, 1);
    if (det < 0.0f) {
        for (int c = 0; c < 4; ++c) {
            out.view[c] = -out.view[c];
        }
        out.proj[0] = -out.proj[0];
    }
    return Finish(out);
}

float MaxReprojectionError(const Camera& a_current, const Camera& a_previous,
                           const Camera& b_current, const Camera& b_previous, float width,
                           float height) noexcept {
    if (!a_current.valid || !a_previous.valid || !b_current.valid || !b_previous.valid) {
        return 0.0f;
    }
    if (!a_current.translation_known || !a_previous.translation_known ||
        !b_current.translation_known || !b_previous.translation_known) {
        const auto rotation_only = [](Camera camera) {
            camera.view[3] = camera.view[7] = camera.view[11] = 0.0f;
            camera.inv_view = CameraMatrices::InverseAffine(camera.view);
            camera.translation_known = true;
            return camera;
        };
        return MaxReprojectionError(rotation_only(a_current), rotation_only(a_previous),
                                    rotation_only(b_current), rotation_only(b_previous), width,
                                    height);
    }
    float worst = 0.0f;
    for (const float depth : {2.0f, 20.0f, 200.0f}) {
        for (const float nx : {-0.9f, 0.0f, 0.9f}) {
            for (const float ny : {-0.9f, 0.9f}) {
                const float view[3] = {nx * depth / a_current.proj[0],
                                       ny * depth / a_current.proj[1], depth};
                float world[3];
                for (int r = 0; r < 3; ++r) {
                    world[r] = a_current.inv_view[r * 4] * view[0] +
                               a_current.inv_view[r * 4 + 1] * view[1] +
                               a_current.inv_view[r * 4 + 2] * view[2] +
                               a_current.inv_view[r * 4 + 3];
                }
                const auto motion = [&](const Camera& current, const Camera& previous,
                                        float out[2]) {
                    const Projected now = Project(current, world);
                    const Projected before = Project(previous, world);
                    if (!now.ok || !before.ok) {
                        return false;
                    }
                    out[0] = (before.x - now.x) * 0.5f * width;
                    out[1] = (before.y - now.y) * 0.5f * height;
                    return true;
                };
                float a[2], b[2];
                if (!motion(a_current, a_previous, a) || !motion(b_current, b_previous, b)) {
                    continue;
                }
                worst = std::max(worst, std::hypot(a[0] - b[0], a[1] - b[1]));
                const Projected at_a = Project(a_current, world);
                const Projected at_b = Project(b_current, world);
                if (at_a.ok && at_b.ok) {
                    worst = std::max(worst, std::hypot((at_a.x - at_b.x) * 0.5f * width,
                                                       (at_a.y - at_b.y) * 0.5f * height));
                }
            }
        }
    }
    return worst;
}

void SetWorldCamera(const float position[3], const float forward[3]) noexcept {
    if (!position || !forward) {
        return;
    }
    for (u32 i = 0; i < 3; ++i) {
        g_published_camera.position[i].store(std::bit_cast<u32>(position[i]),
                                             std::memory_order_relaxed);
        g_published_camera.forward[i].store(std::bit_cast<u32>(forward[i]),
                                            std::memory_order_relaxed);
    }
    g_published_camera.valid.store(true, std::memory_order_release);
}

void ClearWorldCamera() noexcept {
    g_published_camera.valid.store(false, std::memory_order_release);
}

bool WorldCamera(float position[3], float forward[3]) noexcept {
    if (!position || !forward || !g_published_camera.valid.load(std::memory_order_acquire)) {
        return false;
    }
    for (u32 i = 0; i < 3; ++i) {
        position[i] =
            std::bit_cast<float>(g_published_camera.position[i].load(std::memory_order_relaxed));
        forward[i] =
            std::bit_cast<float>(g_published_camera.forward[i].load(std::memory_order_relaxed));
    }
    return true;
}

} // namespace BineCore::Upscale::V2Camera
