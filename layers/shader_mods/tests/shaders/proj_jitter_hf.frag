#version 460
layout(location = 0) in vec4 in_unjittered_ndc;
layout(location = 0) out vec4 out_color;

void main() {
    float x = in_unjittered_ndc.x * 320.0;
    float y = in_unjittered_ndc.y * 180.0;
    float r = length(vec2(x, y));
    float rings = 0.5 + 0.5 * sin(r * 1.15);
    float grid = 0.5 + 0.5 * sin(x * 1.35) * cos(y * 1.35);
    float v = 0.1 + 0.8 * (0.6 * rings + 0.4 * grid);
    out_color = vec4(v, v * 0.9, v * 0.8, 1.0);
}
