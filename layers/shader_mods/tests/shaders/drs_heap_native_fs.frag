#version 460
#extension GL_EXT_samplerless_texture_functions : require

layout(set = 0, binding = 0) uniform sampler samp;
layout(set = 1, binding = 0) uniform texture2D scene;
layout(location = 0) out vec2 ao;

void main() {
    vec2 uv = gl_FragCoord.xy / vec2(1280.0, 720.0);
    ao = vec2(texture(sampler2D(scene, samp), uv).r, uv.x);
}
