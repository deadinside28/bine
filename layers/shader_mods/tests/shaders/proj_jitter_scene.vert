#version 460
layout(set = 2, binding = 0, std140) uniform ObjUbo {
    mat4 v;
    mat4 curr_vp;
    mat4 prev_vp;
    mat4 pad;
} obj;

layout(location = 0) out vec4 out_unjittered_ndc;

void main() {
    // Full-screen triangle in view space at z=0 -> clip.w = 2.0, unjittered NDC = (-1,-1)..(3,-1)..(-1,3).
    vec2 pos = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2) * 2.0 - 1.0;
    // Scale by 2.0/1.5 and 2.0/2.0 so unjittered clip.xy / clip.w == pos.
    vec4 view_pos = vec4(pos.x * (2.0 / 1.5), pos.y, 0.0, 1.0);
    // Row-major in C++ -> already transposed in GLSL std140 mat4, so obj.curr_vp * view_pos == view_pos * M_row.
    vec4 clip = obj.curr_vp * view_pos;
    gl_Position = clip;
    out_unjittered_ndc = vec4(pos, 0.0, 1.0);
}
