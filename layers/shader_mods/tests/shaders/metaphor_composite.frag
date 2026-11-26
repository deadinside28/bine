#version 450
// Game composite (tonemap-shaped) fragment for the pillarbox E2E: one sampled scene colour, one
// colour output. Unlike metaphor_ui.frag it has no vertex colour, so the role table does not
// classify it as ui_2d and the layer may offer it as a synthesized insertion point.
layout(location = 0) in vec2 uv;

layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D scene_color;

void main() {
    out_color = texture(scene_color, uv);
}
