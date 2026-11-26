#version 450
// Tone mapping: full-screen (FragCoord only), one HDR colour output, a Pow curve.
layout(location = 0) out vec4 out_color;

void main() {
    vec2 uv = gl_FragCoord.xy / vec2(1920.0, 1080.0);
    vec3 color = vec3(uv.x, uv.y, 0.5);
    out_color = vec4(pow(color, vec3(1.0 / 2.2)), 1.0);
}
