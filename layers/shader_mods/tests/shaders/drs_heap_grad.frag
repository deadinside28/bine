#version 460
layout(location = 0) out vec4 out_color;
void main() {
    out_color = vec4(gl_FragCoord.x / 640.0, gl_FragCoord.y / 360.0, gl_FragCoord.x / 640.0, 1.0);
}
