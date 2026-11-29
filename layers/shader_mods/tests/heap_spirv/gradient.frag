#version 460
#extension GL_EXT_samplerless_texture_functions : require

layout(set = 0, binding = 0) uniform sampler u_sampler;
layout(set = 1, binding = 0) uniform texture2D u_tex;

layout(push_constant, std430) uniform Push {
    uint set_heap_offset; // offset 0 (matches pushOffset = 0)
    float inv_w;          // offset 4
    float inv_h;          // offset 8
} pc;

layout(location = 0) out vec4 o_color;

void main() {
    vec2 uv = gl_FragCoord.xy * vec2(pc.inv_w, pc.inv_h);
    o_color = texture(sampler2D(u_tex, u_sampler), uv);
}
