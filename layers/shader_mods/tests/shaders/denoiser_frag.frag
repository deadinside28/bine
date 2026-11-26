#version 450
// Realistic fragment denoiser for the frame pipeline tests: depth + normals/roughness + hit
// distance + noisy diffuse/specular + temporal history in, one resolved colour target out, plus a
// shadow sampler for penumbra weighting. The four-tap bilateral filter with edge-stopping weights
// must classify as "denoiser", not TAA or a spatial upscaler.
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D in_depth;
layout(set = 0, binding = 1) uniform sampler2D in_normals_roughness;
layout(set = 0, binding = 2) uniform sampler2D in_hit_distance;
layout(set = 0, binding = 3) uniform sampler2D in_noisy_diffuse;
layout(set = 0, binding = 4) uniform sampler2D in_noisy_specular;
layout(set = 0, binding = 5) uniform sampler2D in_history;
layout(set = 0, binding = 6) uniform sampler2DShadow in_shadow;

layout(push_constant) uniform Params {
    vec4 temporal; // x: history blend, y: depth tolerance, z: normal power, w: shadow scale
} pc;

float EdgeWeight(float depth0, float depth1, vec3 normal0, vec3 normal1, float hit0, float hit1,
                 float shadow, float roughness) {
    const float depth_delta = abs(depth0 - depth1);
    if (depth_delta > pc.temporal.y) {
        return 0.0;
    }
    const float depth_weight = exp(-depth_delta / max(pc.temporal.y, 1e-4));
    const float normal_weight = pow(max(dot(normal0, normal1), 0.0), max(pc.temporal.z, 1.0));
    const float hit_weight = exp(-abs(hit0 - hit1) * pc.temporal.z);
    const float shadow_weight = mix(1.0, clamp(shadow, 0.0, 1.0), pc.temporal.w);
    if (roughness > 0.7) {
        return clamp(depth_weight * shadow_weight, 0.0, 1.0);
    }
    if (hit_weight < 1e-3) {
        return 0.0;
    }
    return clamp(depth_weight * normal_weight * hit_weight * shadow_weight, 0.0, 1.0);
}

void main() {
    const ivec2 size = textureSize(in_depth, 0);
    const vec2 uv = gl_FragCoord.xy / vec2(size);
    const vec2 texel = 1.0 / vec2(size);

    // Centre tap: the reference surface for every edge-stopping weight below.
    const float d0 = texture(in_depth, uv).r;
    const vec4 n0 = texture(in_normals_roughness, uv);
    const float h0 = texture(in_hit_distance, uv).r;
    const vec3 c0 = texture(in_noisy_diffuse, uv).rgb;
    const vec3 s0 = texture(in_noisy_specular, uv).rgb;
    const vec3 history = texture(in_history, uv).rgb;
    const float sh0 = texture(in_shadow, vec3(uv, d0));
    const vec3 normal0 = normalize(n0.xyz * 2.0 - 1.0);

    vec3 sum_diffuse = c0;
    vec3 sum_specular = s0;
    float sum_shadow = sh0;
    float weight_sum = 1.0;

    // Tap 1: right neighbour.
    const vec2 uv1 = uv + vec2(texel.x, 0.0);
    const float d1 = texture(in_depth, uv1).r;
    const vec4 n1 = texture(in_normals_roughness, uv1);
    const float h1 = texture(in_hit_distance, uv1).r;
    const vec3 c1 = texture(in_noisy_diffuse, uv1).rgb;
    const vec3 s1 = texture(in_noisy_specular, uv1).rgb;
    const float sh1 = texture(in_shadow, vec3(uv1, d1));
    const float w1 = EdgeWeight(d0, d1, normal0, normalize(n1.xyz * 2.0 - 1.0), h0, h1, sh1,
                                n0.a) * clamp(1.0 - n0.a * 0.5, 0.0, 1.0);
    sum_diffuse += c1 * w1;
    sum_specular += s1 * w1;
    sum_shadow += sh1 * w1;
    weight_sum += w1;

    // Tap 2: lower neighbour.
    const vec2 uv2 = uv + vec2(0.0, texel.y);
    const float d2 = texture(in_depth, uv2).r;
    const vec4 n2 = texture(in_normals_roughness, uv2);
    const float h2 = texture(in_hit_distance, uv2).r;
    const vec3 c2 = texture(in_noisy_diffuse, uv2).rgb;
    const vec3 s2 = texture(in_noisy_specular, uv2).rgb;
    const float sh2 = texture(in_shadow, vec3(uv2, d2));
    const float w2 = EdgeWeight(d0, d2, normal0, normalize(n2.xyz * 2.0 - 1.0), h0, h2, sh2,
                                n0.a) * clamp(1.0 - n0.a * 0.5, 0.0, 1.0);
    sum_diffuse += c2 * w2;
    sum_specular += s2 * w2;
    sum_shadow += sh2 * w2;
    weight_sum += w2;

    // Tap 3: diagonal neighbour.
    const vec2 uv3 = uv + texel;
    const float d3 = texture(in_depth, uv3).r;
    const vec4 n3 = texture(in_normals_roughness, uv3);
    const float h3 = texture(in_hit_distance, uv3).r;
    const vec3 c3 = texture(in_noisy_diffuse, uv3).rgb;
    const vec3 s3 = texture(in_noisy_specular, uv3).rgb;
    const float sh3 = texture(in_shadow, vec3(uv3, d3));
    const float w3 = EdgeWeight(d0, d3, normal0, normalize(n3.xyz * 2.0 - 1.0), h0, h3, sh3,
                                n0.a) * clamp(1.0 - n0.a * 0.5, 0.0, 1.0);
    sum_diffuse += c3 * w3;
    sum_specular += s3 * w3;
    sum_shadow += sh3 * w3;
    weight_sum += w3;

    const float normaliser = max(weight_sum, 1e-4);
    const float temporal_weight = clamp(pc.temporal.x * normaliser * 0.25, 0.0, 1.0);
    vec3 filtered_diffuse = sum_diffuse / normaliser;
    const vec3 filtered_specular = sum_specular / normaliser;
    // Two history-refinement iterations, so the shader really is a temporal-spatial filter and not
    // a single blur tap set.
    for (int iteration = 0; iteration < 2; ++iteration) {
        filtered_diffuse = mix(filtered_diffuse, history, temporal_weight * 0.1);
    }
    out_color = vec4(filtered_diffuse + filtered_specular * (1.0 - temporal_weight),
                     1.0 - sum_shadow / normaliser * 0.5);
}
