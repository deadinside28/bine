// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Platform-neutral 3x4 affine / 4x4 clip-space camera transform utilities.
#pragma once

#include <array>
#include <cmath>

namespace BineCore::Upscale::CameraMatrices {

using Matrix4 = std::array<float, 16>;
using Affine = std::array<float, 12>;
using Projection = std::array<float, 4>;

inline Affine MultiplyAffine(const Affine& a, const Affine& b) {
    Affine out{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            float v = c == 3 ? a[r * 4 + 3] : 0.0f;
            for (int k = 0; k < 3; ++k) {
                v += a[r * 4 + k] * b[k * 4 + c];
            }
            out[r * 4 + c] = v;
        }
    }
    return out;
}

inline Affine InverseAffine(const Affine& m) {
    const float a = m[0], b = m[1], c = m[2], d = m[4], e = m[5], f = m[6], g = m[8], h = m[9],
                i = m[10];
    const float det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (std::abs(det) < 1e-12f) {
        return m;
    }
    const float s = 1.0f / det;
    const std::array<float, 9> r = {(e * i - f * h) * s, (c * h - b * i) * s, (b * f - c * e) * s,
                                    (f * g - d * i) * s, (a * i - c * g) * s, (c * d - a * f) * s,
                                    (d * h - e * g) * s, (b * g - a * h) * s, (a * e - b * d) * s};
    Affine out{};
    for (int row = 0; row < 3; ++row) {
        out[row * 4 + 0] = r[row * 3 + 0];
        out[row * 4 + 1] = r[row * 3 + 1];
        out[row * 4 + 2] = r[row * 3 + 2];
        out[row * 4 + 3] = -(r[row * 3 + 0] * m[3] + r[row * 3 + 1] * m[7] + r[row * 3 + 2] * m[11]);
    }
    return out;
}

inline Matrix4 Multiply(const Matrix4& a, const Matrix4& b) {
    Matrix4 out{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            float v = 0.0f;
            for (int k = 0; k < 4; ++k) {
                v += a[r * 4 + k] * b[k * 4 + c];
            }
            out[r * 4 + c] = v;
        }
    }
    return out;
}

inline Matrix4 ProjectionMatrix(const Projection& p) {
    return {p[0], 0, 0, 0, 0, -p[1], 0, 0, 0, 0, p[2], 1, 0, 0, p[3], 0};
}

inline Matrix4 InverseProjectionMatrix(const Projection& p) {
    return {1 / p[0], 0, 0, 0, 0, -1 / p[1], 0, 0, 0, 0, 0, 1 / p[3], 0, 0, 1, -p[2] / p[3]};
}

inline Matrix4 RowVectors(const Affine& a) {
    return {a[0], a[4], a[8], 0, a[1], a[5], a[9], 0, a[2], a[6], a[10], 0, a[3], a[7], a[11], 1};
}

inline bool Usable(const Projection& p) {
    return p[0] != 0.0f && p[1] != 0.0f && p[3] != 0.0f && std::isfinite(p[0]) &&
           std::isfinite(p[1]) && std::isfinite(p[2]) && std::isfinite(p[3]);
}

inline bool ClipTransforms(const Affine& view, const Affine& inv_view, const Projection& proj,
                           const Affine& prev_view, const Affine& prev_inv_view,
                           const Projection& prev_proj, Matrix4& view_to_clip,
                           Matrix4& clip_to_prev_clip, Matrix4& prev_clip_to_clip) {
    if (!Usable(proj) || !Usable(prev_proj)) {
        return false;
    }
    view_to_clip = ProjectionMatrix(proj);
    clip_to_prev_clip = Multiply(Multiply(InverseProjectionMatrix(proj),
                                          RowVectors(MultiplyAffine(prev_view, inv_view))),
                                 ProjectionMatrix(prev_proj));
    prev_clip_to_clip = Multiply(Multiply(InverseProjectionMatrix(prev_proj),
                                          RowVectors(MultiplyAffine(view, prev_inv_view))),
                                 ProjectionMatrix(proj));
    return true;
}

} // namespace BineCore::Upscale::CameraMatrices
