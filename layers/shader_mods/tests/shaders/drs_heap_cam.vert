#version 460
layout(set = 15, binding = 0, std140) uniform CameraUbo {
    mat4 view;
    mat4 proj;
} cam;

void main() {
    vec2 pos = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    float keep = (cam.view[0][0] + cam.proj[0][0]) * 0.0;
    float w = 1.0 + abs(cam.proj[2][3]) * 0.001;
    gl_Position = vec4(pos * 2.0 - 1.0, keep, w);
}
