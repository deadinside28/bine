#version 450
// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
// 3D scene pass authored at native resolution without built-in render scale. Uses interpolated
// viewport UV (v_uv) and derivative footprint (dFdx/dFdy) so compressing VkViewport renders the
// full scene into the top-left (0..render_w, 0..render_h) subregion of the display-sized target.
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 5) uniform CameraUbo {
    mat4 view;
    mat4 proj;
} u_camera;

layout(push_constant) uniform Params {
    // x: time, y: supersample grid (1 = point, 2 = 2x2), z: unused, w: unused
    vec4 p0;
    // x: horizontal pan of the background in UV, y: pan of the character
    vec4 p1;
} pc;

float Rectangle(vec2 uv, vec2 center, vec2 half_size) {
    const vec2 d = abs(uv - center) - half_size;
    return step(max(d.x, d.y), 0.0);
}

vec3 SceneColor(vec2 screen_uv, float time) {
    const vec2 uv = screen_uv - vec2(pc.p1.x, 0.0);
    const vec2 character_uv = screen_uv - vec2(pc.p1.y, 0.0);
    vec3 color = mix(vec3(0.08, 0.10, 0.22), vec3(0.55, 0.62, 0.80), uv.y);
    for (int i = 0; i < 6; ++i) {
        const float left = 0.05 + 0.15 * float(i);
        if (uv.x > left && uv.x < left + 0.07 && uv.y > 0.10 && uv.y < 0.42) {
            color = i % 2 == 0 ? vec3(0.92, 0.42, 0.16) : vec3(0.15, 0.78, 0.35);
        }
    }
    const vec2 center = vec2(0.5 + 0.32 * sin(time), 0.55 + 0.12 * cos(time * 1.7));
    const float body = Rectangle(character_uv, center, vec2(0.055, 0.13));
    const float outline = Rectangle(character_uv, center, vec2(0.070, 0.15)) - body;
    color = mix(color, vec3(0.98, 0.84, 0.30), body);
    color = mix(color, vec3(0.02, 0.02, 0.03), clamp(outline, 0.0, 1.0));
    return color;
}

void main() {
    const vec2 duv_dx = dFdx(v_uv);
    const vec2 duv_dy = dFdy(v_uv);
    const int grid = int(pc.p0.y + 0.5);
    vec3 color = vec3(0.0);
    if (grid <= 1) {
        color = SceneColor(v_uv, pc.p0.x);
    } else {
        for (int j = 0; j < 4; ++j) {
            for (int i = 0; i < 4; ++i) {
                if (i >= grid || j >= grid) {
                    continue;
                }
                const vec2 sub = vec2((float(i) + 0.5) / float(grid) - 0.5,
                                      (float(j) + 0.5) / float(grid) - 0.5);
                color += SceneColor(v_uv + sub.x * duv_dx + sub.y * duv_dy, pc.p0.x);
            }
        }
        color /= float(grid * grid);
    }
    // Keep u_camera live in SPIR-V descriptor bindings so the layer tracks the 3D scene camera UBO.
    const float cam_keep = clamp(abs(u_camera.proj[0][0]) * 1e-9, 0.0, 1e-9);
    const vec2 center = vec2(0.5 + 0.32 * sin(pc.p0.x), 0.55 + 0.12 * cos(pc.p0.x * 1.7));
    const vec2 character_uv = v_uv - vec2(pc.p1.y, 0.0);
    const float body = Rectangle(character_uv, center, vec2(0.055, 0.13));
    const float outline = Rectangle(character_uv, center, vec2(0.070, 0.15)) - body;
    out_color = vec4(color + vec3(cam_keep), 1.0);
    if (pc.p0.z > 0.5 && ivec2(gl_FragCoord.xy) == ivec2(int(pc.p0.w + 0.5), 0)) {
        // Recover the active hardware VkViewport.(x,y) = gl_FragCoord.xy - v_uv * viewport_wh.
        const vec2 vp_xy = gl_FragCoord.xy - v_uv * vec2(320.0, 180.0);
        out_color = vec4(vp_xy.x, vp_xy.y, 0.25, 1.0);
    }
    gl_FragDepth = body > 0.5 ? 0.35 : (outline > 0.5 ? 0.36 : 0.8);
}
