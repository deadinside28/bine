#version 450
// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
// Native 1:1 ui_2d pass: samples the upscaled scene and overlays crisp 1-pixel UI lines (x == 48
// and y == 48) plus a HUD rectangle at native display resolution.
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D in_scene;

layout(push_constant) uniform Params {
    vec4 hud;
} pc;

void main() {
    vec3 color = texture(in_scene, v_uv).rgb;
    const ivec2 pix = ivec2(gl_FragCoord.xy);
    const bool line_1px = (pix.x == 48 && pix.y >= 16 && pix.y < 320) ||
                          (pix.y == 48 && pix.x >= 16 && pix.x < 600);
    const bool inside_hud = v_uv.x >= pc.hud.x && v_uv.x <= pc.hud.x + pc.hud.z &&
                            v_uv.y >= pc.hud.y && v_uv.y <= pc.hud.y + pc.hud.w;
    if (line_1px || inside_hud) {
        color = vec3(1.0, 0.0, 0.0);
    }
    out_color = vec4(color, 1.0);
}
