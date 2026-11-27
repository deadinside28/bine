#version 460
layout(location = 0) out vec4 out_color;
void main() {
    int px = int(gl_FragCoord.x);
    out_color = (px & 1) == 0 ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(0.0, 0.0, 1.0, 1.0);
}
