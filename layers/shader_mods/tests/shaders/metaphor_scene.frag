#version 450
// SPDX-License-Identifier: MIT
// Procedural Metaphor-like low-res scene: a gradient, hard-edged blocks, a moving character and a
// dark cel-shading outline. The same shader rendered at display size is the ground truth the
// upscaler is compared against; the low-res render is supersampled (pc.p0.y = samples per axis),
// which models a game's band-limited low-res 3D render (MSAA/TAA) instead of an aliased point
// sample that no reconstruction filter could recover.
layout(location = 0) out vec4 out_color;

layout(push_constant) uniform Params {
    // x: time, y: supersample grid (0/1 = point sample), z: width, w: height
    vec4 p0;
    // x: horizontal pan of the background in UV, y: pan of the character (nearer: parallax).
    // The pan moves content to +x like a camera translation does: current(uv) = base(uv - pan).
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
    // Hard vertical blocks: a bilinear upscale smears their edges, a reconstruction does not.
    for (int i = 0; i < 6; ++i) {
        const float left = 0.05 + 0.15 * float(i);
        if (uv.x > left && uv.x < left + 0.07 && uv.y > 0.10 && uv.y < 0.42) {
            color = i % 2 == 0 ? vec3(0.92, 0.42, 0.16) : vec3(0.15, 0.78, 0.35);
        }
    }
    // A moving character with a dark outline: the reactive mask must protect it from trails.
    const vec2 center = vec2(0.5 + 0.32 * sin(time), 0.55 + 0.12 * cos(time * 1.7));
    const float body = Rectangle(character_uv, center, vec2(0.055, 0.13));
    const float outline = Rectangle(character_uv, center, vec2(0.070, 0.15)) - body;
    color = mix(color, vec3(0.98, 0.84, 0.30), body);
    color = mix(color, vec3(0.02, 0.02, 0.03), clamp(outline, 0.0, 1.0));
    return color;
}

void main() {
    const vec2 size = vec2(pc.p0.z, pc.p0.w);
    const vec2 uv = gl_FragCoord.xy / size;
    const int grid = int(pc.p0.y + 0.5);
    vec3 color = vec3(0.0);
    if (grid <= 1) {
        color = SceneColor(uv, pc.p0.x);
    } else {
        for (int j = 0; j < 4; ++j) {
            for (int i = 0; i < 4; ++i) {
                if (i >= grid || j >= grid) {
                    continue;
                }
                const vec2 offset = vec2(float(i) + 0.5, float(j) + 0.5) / float(grid);
                color += SceneColor((gl_FragCoord.xy - 0.5 + offset) / size, pc.p0.x);
            }
        }
        color /= float(grid * grid);
    }
    // Depth stays a single sample: the upscaler only needs it for reprojection/edge hints.
    const vec2 center = vec2(0.5 + 0.32 * sin(pc.p0.x), 0.55 + 0.12 * cos(pc.p0.x * 1.7));
    const vec2 character_uv = uv - vec2(pc.p1.y, 0.0);
    const float body = Rectangle(character_uv, center, vec2(0.055, 0.13));
    const float outline = Rectangle(character_uv, center, vec2(0.070, 0.15)) - body;
    out_color = vec4(color, 1.0);
    gl_FragDepth = body > 0.5 ? 0.35 : (outline > 0.5 ? 0.36 : 0.8);
}
