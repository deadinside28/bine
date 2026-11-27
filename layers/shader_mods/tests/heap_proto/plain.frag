#version 460
#extension GL_EXT_samplerless_texture_functions : require

layout(set = 0, binding = 0) uniform sampler u_sampler;
layout(set = 1, binding = 0) uniform texture2D u_tex;

layout(location = 0) out vec4 o_color;

void main() {
    vec2 uv = gl_FragCoord.xy / vec2(1920.0, 1080.0);
    o_color = texture(sampler2D(u_tex, u_sampler), uv);
}
