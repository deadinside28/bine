#version 450
// G-buffer: four colour attachments.
layout(location = 0) in vec2 uv;

layout(location = 0) out vec4 g_albedo;
layout(location = 1) out vec4 g_normal;
layout(location = 2) out vec4 g_material;
layout(location = 3) out vec4 g_motion;

layout(set = 0, binding = 0) uniform sampler2D albedo;

void main() {
    g_albedo = texture(albedo, uv);
    g_normal = vec4(0.5, 0.5, 1.0, 1.0);
    g_material = vec4(0.0);
    g_motion = vec4(0.0);
}
