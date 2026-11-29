#version 460
#extension GL_EXT_samplerless_texture_functions : require

layout(set = 0, binding = 0) uniform sampler samp;
layout(set = 1, binding = 0) uniform texture2D tex_mip;

layout(location = 0) out vec4 out_color;
void main() {
    vec2 uv = gl_FragCoord.xy / vec2(8.0, 8.0);
    out_color = texture(sampler2D(tex_mip, samp), uv);
}
