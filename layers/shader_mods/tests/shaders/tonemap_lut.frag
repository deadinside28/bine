#version 450
// Tone mapping pass with 3D LUT and rational filmic curve (no pow/exp/log).
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D hdr_color;
layout(set = 0, binding = 1) uniform sampler3D color_lut;

void main() {
    vec3 hdr = max(texture(hdr_color, uv).rgb, vec3(0.0));
    vec3 mapped = (hdr * (2.51 * hdr + 0.03)) / (hdr * (2.43 * hdr + 0.59) + 0.14);
    mapped = clamp(mapped, 0.0, 1.0);
    vec3 graded = texture(color_lut, mapped * (15.0 / 16.0) + (0.5 / 16.0)).rgb;
    out_color = vec4(graded, 1.0);
}
