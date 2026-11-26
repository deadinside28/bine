#version 450
// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
// MRT G-buffer pass: four color attachments (HDR albedo, SDR normal-ish, HDR extra, R32 depth
// probe) plus a depth attachment. A pre-UI in-place upscale of attachment 0 would desync the
// other attachments, so the DRS boundary must stay closed until a single-target tonemap pass.
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color0;
layout(location = 1) out vec4 out_color1;
layout(location = 2) out vec4 out_color2;
layout(location = 3) out vec4 out_color3;

void main() {
    const vec3 gradient = mix(vec3(0.15, 0.20, 0.35), vec3(0.85, 0.75, 0.55), v_uv.y);
    out_color0 = vec4(gradient, 1.0);
    out_color1 = vec4(v_uv.x, v_uv.y, 0.25, 1.0);
    out_color2 = vec4(gradient.bgr, 1.0);
    out_color3 = vec4(v_uv.x, v_uv.y, 0.0, 1.0);
}
