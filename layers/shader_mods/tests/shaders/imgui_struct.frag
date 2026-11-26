#version 450
// ImGui-style fragment shader: vertex attributes packed in an input struct
// whose Location decoration sits on the struct variable rather than members.
layout(location = 0) in struct {
    vec4 Color;
    vec2 UV;
} In;

layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D font;

void main() {
    out_color = In.Color * texture(font, In.UV);
}
