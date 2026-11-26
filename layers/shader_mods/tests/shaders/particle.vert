#version 450
// Particle billboard: PointSize output.
layout(location = 0) in vec4 in_position;
layout(location = 0) out vec4 out_color;

void main() {
    out_color = in_position;
    gl_Position = vec4(in_position.xyz, 1.0);
    gl_PointSize = 4.0;
}
