#version 450
// SPDX-License-Identifier: MIT
// UI/present pass: copies the upscaled scene with a bilinear tap and writes native-resolution HUD
// elements with exact colours. The upscaler must never intercept this pass.
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D in_scene;

layout(push_constant) uniform Params {
    // x, y, width, height of the HUD rectangle in normalized coordinates
    vec4 hud;
} pc;

void main() {
    vec3 color = texture(in_scene, uv).rgb;
    const bool inside = uv.x >= pc.hud.x && uv.x <= pc.hud.x + pc.hud.z &&
                        uv.y >= pc.hud.y && uv.y <= pc.hud.y + pc.hud.w;
    if (inside) {
        color = vec3(1.0, 0.0, 0.0); // exact HUD red, no blending, no filtering
    }
    out_color = vec4(color, 1.0);
}
