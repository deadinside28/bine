#!/usr/bin/env bash
# test_upscaler_fsr4.sh [LAYER_DIR]: runs the focused FSR 4 backend + layer CreateDevice
# test suite with Vulkan validation layers enabled (0 VUID).
set -euo pipefail
tmp_base=${TMPDIR:-/tmp/opencode}
mkdir -p "$tmp_base"
here=$(cd "$(dirname "$0")" && pwd)
layer_dir=${1:-$here/../../out/layers}
layer_dir=$(cd "$layer_dir" 2>/dev/null && pwd) || layer_dir=${1:-$here/../../out/layers}
if [[ ! -f $layer_dir/libbine_upscaler.so || ! -f $layer_dir/libbine_upscaler_fsr4.so || ! -f $layer_dir/libbine_shader_mods.so ]]; then
    echo "no layer/upscaler/fsr4 build in $layer_dir; run: bash layers/shader_mods/build.sh" >&2
    exit 2
fi

use_nix=0
if [[ ${BINE_USE_NIX:-auto} != 0 ]] && command -v nix-shell >/dev/null 2>&1; then
    use_nix=1
fi
run_env() {
    if (( use_nix )); then
        nix-shell -p gcc glslang python3 vulkan-headers vulkan-loader vulkan-validation-layers --run "set -euo pipefail; $1"
    else
        bash -c "set -euo pipefail; $1"
    fi
}

work=$(mktemp -d "$tmp_base/bine-fsr4.XXXXXX")
trap 'rm -rf "$work"' EXIT
bin="$work/test_upscaler_fsr4"

# Generate ephemeral synthetic SPIR-V assets & derivative capability shim in $work ONLY for CI/VM
# environments where ~/.local/share/bine/fsr4_shaders or native VK_KHR_compute_shader_derivatives
# is absent (zero .spv files in git or production binaries).
cat > "$work/gen_mock_assets.py" << 'PYEOF'
import os, struct, subprocess, sys

out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)

SHADERS = {
    "pre": """#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_image_load_formatted : require
#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 0) uniform texture2D t_hist;
layout(set = 0, binding = 1) uniform texture2D t_mv;
layout(set = 0, binding = 2) uniform texture2D t_depth;
layout(set = 0, binding = 3) uniform texture2D t_color;
layout(set = 0, binding = 4) uniform texture2D t_rec;
layout(set = 0, binding = 6) uniform texture2D t_exp;
layout(set = 0, binding = 24, rgba16f) uniform writeonly image2D u_reproj;
layout(std430, set = 0, binding = 32) buffer Scratch { uint data[]; } u_scratch;
layout(std140, set = 0, binding = 34) uniform Weights { vec4 w[64]; } cb_w;
layout(set = 0, binding = 35) uniform sampler s_lin;
layout(std140, set = 0, binding = 43) uniform OptCB {
    vec2 inv_size; vec2 scale; vec2 inv_scale; vec2 jitter;
    vec2 mv_scale; vec2 tex_size; vec2 max_render_size; vec2 mv_cancel;
    uint width; uint height; uint reset; uint width_lr;
    uint height_lr; float pre_exp; float prev_pre_exp; uint rcas_en;
    float rcas_sharp; float pad1;
} cb;
void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (uint(px.x) >= cb.width || uint(px.y) >= cb.height) return;
    vec2 uv = (vec2(px) + vec2(0.5)) * cb.inv_size;
    vec4 col = textureLod(sampler2D(t_color, s_lin), uv, 0.0);
    ivec2 dcoord = clamp(ivec2(uv * vec2(float(cb.width_lr), float(cb.height_lr))), ivec2(0), ivec2(int(cb.width_lr) - 1, int(cb.height_lr) - 1));
    float d = texelFetch(t_depth, dcoord, 0).x;
    float16_t ds = float16_t(0.9 + 0.1 * d);
    imageStore(u_reproj, px, vec4(col.rgb * float(ds), 1.0));
    if (px.x == 0 && px.y == 0) u_scratch.data[0] = uint(cb_w.w[0].x >= -1e9 ? 1u : 0u);
}
""",
    "model": """#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { uint d[]; } b0;
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint d[]; } b1;
layout(std430, set = 0, binding = 2) buffer B2 { uint d[]; } b2;
layout(std430, set = 0, binding = 3) buffer B3 { uint d[]; } b3;
void main() {
    if (gl_GlobalInvocationID.x == 0u && gl_GlobalInvocationID.y == 0u) {
        int8_t x = int8_t(1);
        int16_t y = int16_t(x);
        b2.d[0] = (b0.d[0] ^ b1.d[0]) + uint(int(y));
        b3.d[1] = 1u;
    }
}
""",
    "post": """#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_image_load_formatted : require
#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 3) uniform texture2D t_color;
layout(set = 0, binding = 6) uniform texture2D t_exp;
layout(set = 0, binding = 9) uniform texture2D t_reproj;
layout(set = 0, binding = 22, rgba16f) uniform writeonly image2D u_hist;
layout(set = 0, binding = 23) uniform writeonly image2D u_out;
layout(set = 0, binding = 27, rgba8) uniform writeonly image2D u_rec;
layout(std430, set = 0, binding = 32) buffer Scratch { uint data[]; } u_scratch;
layout(set = 0, binding = 35) uniform sampler s_lin;
layout(std140, set = 0, binding = 43) uniform OptCB {
    vec2 inv_size; vec2 scale; vec2 inv_scale; vec2 jitter;
    vec2 mv_scale; vec2 tex_size; vec2 max_render_size; vec2 mv_cancel;
    uint width; uint height; uint reset; uint width_lr;
    uint height_lr; float pre_exp; float prev_pre_exp; uint rcas_en;
    float rcas_sharp; float pad1;
} cb;
void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (uint(px.x) >= cb.width || uint(px.y) >= cb.height) return;
    vec2 uv = (vec2(px) + vec2(0.5)) * cb.inv_size;
    vec4 rep = texelFetch(t_reproj, px, 0);
    vec4 col = mix(textureLod(sampler2D(t_color, s_lin), uv, 0.0), rep, 0.5);
    float16_t ex = float16_t(max(texelFetch(t_exp, ivec2(0, 0), 0).x, 0.5));
    vec4 res = vec4(col.rgb * float(ex), 1.0);
    imageStore(u_out, px, res);
    imageStore(u_hist, px, res);
    imageStore(u_rec, px, vec4(0.5, 0.5, 0.5, 1.0));
}
""",
    "rcas": """#version 450
#extension GL_EXT_shader_image_load_formatted : require
#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(set = 0, binding = 6) uniform texture2D t_exp;
layout(set = 0, binding = 18) uniform texture2D t_in;
layout(set = 0, binding = 32) uniform writeonly image2D u_out;
layout(set = 0, binding = 35) uniform sampler s_lin;
layout(std140, set = 0, binding = 43) uniform RcasCB { vec4 c[2]; } cb;
void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    ivec2 sz = textureSize(t_in, 0);
    if (px.x >= sz.x || px.y >= sz.y) return;
    vec4 v = texelFetch(t_in, px, 0);
    imageStore(u_out, px, vec4(v.rgb, 1.0));
}
""",
    "spd": """#version 450
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) uniform texture2D t_color;
layout(set = 0, binding = 21, r32ui) uniform uimage2D u_atomic;
layout(set = 0, binding = 22, r32f) uniform image2D u_mip5;
layout(set = 0, binding = 23, r32f) uniform writeonly image2D u_exp;
layout(set = 0, binding = 35) uniform sampler s_lin;
layout(std140, set = 0, binding = 43) uniform SpdCB { vec4 c[2]; } cb;
void main() {
    if (gl_GlobalInvocationID.x == 0u && gl_GlobalInvocationID.y == 0u) {
        vec4 s = textureLod(sampler2D(t_color, s_lin), vec2(0.5, 0.5), 0.0);
        imageStore(u_mip5, ivec2(0, 0), vec4(s.x, 0.0, 0.0, 0.0));
        imageStore(u_atomic, ivec2(0, 0), uvec4(0u));
        imageStore(u_exp, ivec2(0, 0), vec4(1.0, 0.0, 0.0, 0.0));
    }
}
""",
}

def inject_dot_product_cap(spv_bytes: bytes) -> bytes:
    words = list(struct.unpack(f"<{len(spv_bytes)//4}I", spv_bytes))
    # Insert OpCapability DotProduct (6019) right after first OpCapability so VVL enforces
    # shaderIntegerDotProduct == VK_TRUE on VkDevice!
    out = words[:5]
    inserted = False
    i = 5
    while i < len(words):
        op = words[i] & 0xFFFF
        wc = words[i] >> 16
        out.extend(words[i : i + wc])
        if op == 17 and not inserted:
            out.extend([(2 << 16) | 17, 6019])  # OpCapability DotProduct
            inserted = True
        i += wc
    return struct.pack(f"<{len(out)}I", *out)

compiled = {}
for key, src in SHADERS.items():
    comp_path = os.path.join(out_dir, f"_{key}.comp")
    spv_path = os.path.join(out_dir, f"_{key}.spv")
    with open(comp_path, "w") as f:
        f.write(src)
    subprocess.run(
        ["glslangValidator", "--target-env", "vulkan1.3", "-V", "-s", comp_path, "-o", spv_path],
        check=True
    )
    data = open(spv_path, "rb").read()
    if key == "model":
        data = inject_dot_product_cap(data)
    compiled[key] = data
    os.remove(comp_path)
    os.remove(spv_path)

open(os.path.join(out_dir, "rcas.spv"), "wb").write(compiled["rcas"])
open(os.path.join(out_dir, "spd_auto_exposure.spv"), "wb").write(compiled["spd"])

presets = ["native", "quality", "balanced", "performance", "ultraperf", "drs"]
tiers = ["1080", "2160"]
for preset in presets:
    open(os.path.join(out_dir, f"fsr4_model_v07_i8_{preset}_initializers.bin"), "wb").write(b"\x01" * 4096)
    open(os.path.join(out_dir, f"fsr4_model_v07_i8_{preset}_pre_weights.bin"), "wb").write(b"\x00" * 1024)
    for tier in tiers:
        open(os.path.join(out_dir, f"fsr4_model_v07_i8_{preset}_{tier}_pre.spv"), "wb").write(compiled["pre"])
        open(os.path.join(out_dir, f"fsr4_model_v07_i8_{preset}_{tier}_post.spv"), "wb").write(compiled["post"])
        for p in range(1, 13):
            open(os.path.join(out_dir, f"fsr4_model_v07_i8_{preset}_{tier}_pass{p}.spv"), "wb").write(compiled["model"])
PYEOF

cat > "$work/test_deriv_shim.cpp" << 'CPPEOF'
// Minimal test-only Vulkan layer inserted BELOW VK_LAYER_KHRONOS_validation on software ICDs
// (such as Lavapipe) that lack native VK_KHR_compute_shader_derivatives. Advertises the extension
// and feature bit so VK_LAYER_BINE_shader_mods + VVL validate the full injection chain, asserts
// that VK_LAYER_BINE_shader_mods enabled them when BINE_TEST_REQUIRE_DERIVATIVES_ENABLED=1, and
// strips them before calling the software ICD's vkCreateDevice.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#ifndef VK_KHR_compute_shader_derivatives
#define VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME "VK_KHR_compute_shader_derivatives"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR \
    static_cast<VkStructureType>(1000201000)
typedef struct VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR {
    VkStructureType sType;
    void* pNext;
    VkBool32 computeDerivativeGroupQuads;
    VkBool32 computeDerivativeGroupLinear;
} VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR;
#endif

namespace {
struct Inst {
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkDestroyInstance destroy = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties enum_exts = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 feats2 = nullptr;
};
struct Dev {
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
    PFN_vkDestroyDevice destroy = nullptr;
};
std::mutex g_mtx;
std::unordered_map<void*, Inst> g_inst;
std::unordered_map<void*, Dev> g_dev;
void* Key(const void* h) { return *static_cast<void* const*>(h); }

VKAPI_ATTR VkResult VKAPI_CALL ShimEnumExts(VkPhysicalDevice phys, const char* layer,
                                            uint32_t* count, VkExtensionProperties* props) {
    if (layer != nullptr) {
        if (std::strcmp(layer, "VK_LAYER_BINE_test_deriv_shim") == 0) {
            *count = 0;
            return VK_SUCCESS;
        }
    }
    PFN_vkEnumerateDeviceExtensionProperties next = nullptr;
    {
        std::scoped_lock lk{g_mtx};
        auto it = g_inst.find(Key(phys));
        if (it != g_inst.end()) next = it->second.enum_exts;
    }
    if (!next) return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t n = 0;
    VkResult r = next(phys, layer, &n, nullptr);
    if (r != VK_SUCCESS) return r;
    std::vector<VkExtensionProperties> all(n);
    r = next(phys, layer, &n, all.data());
    if (r < 0) return r;
    all.resize(n);
    bool has = false;
    for (const auto& e : all) {
        if (std::strcmp(e.extensionName, VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME) == 0) {
            has = true;
            break;
        }
    }
    if (!has && layer == nullptr) {
        VkExtensionProperties ep{};
        std::snprintf(ep.extensionName, sizeof(ep.extensionName), "%s",
                      VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
        ep.specVersion = 1;
        all.push_back(ep);
    }
    if (props == nullptr) {
        *count = static_cast<uint32_t>(all.size());
        return VK_SUCCESS;
    }
    const uint32_t w = *count < all.size() ? *count : static_cast<uint32_t>(all.size());
    std::memcpy(props, all.data(), w * sizeof(VkExtensionProperties));
    *count = w;
    return w < all.size() ? VK_INCOMPLETE : VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL ShimFeats2(VkPhysicalDevice phys, VkPhysicalDeviceFeatures2* f2) {
    PFN_vkGetPhysicalDeviceFeatures2 next = nullptr;
    {
        std::scoped_lock lk{g_mtx};
        auto it = g_inst.find(Key(phys));
        if (it != g_inst.end()) next = it->second.feats2;
    }
    if (next) next(phys, f2);
    if (!f2) return;
    for (auto* p = static_cast<VkBaseOutStructure*>(f2->pNext); p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR) {
            auto* d = reinterpret_cast<VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR*>(p);
            d->computeDerivativeGroupQuads = VK_TRUE;
            d->computeDerivativeGroupLinear = VK_TRUE;
        }
    }
}

VKAPI_ATTR VkResult VKAPI_CALL ShimCreateInstance(const VkInstanceCreateInfo* ci,
                                                  const VkAllocationCallbacks* alloc,
                                                  VkInstance* out) {
    auto* link = reinterpret_cast<VkLayerInstanceCreateInfo*>(const_cast<void*>(ci->pNext));
    while (link && !(link->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
                     link->function == VK_LAYER_LINK_INFO)) {
        link = reinterpret_cast<VkLayerInstanceCreateInfo*>(const_cast<void*>(link->pNext));
    }
    if (!link || !link->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    auto create = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
    VkResult r = create(ci, alloc, out);
    if (r != VK_SUCCESS) return r;
    Inst st;
    st.gipa = gipa;
    st.destroy = reinterpret_cast<PFN_vkDestroyInstance>(gipa(*out, "vkDestroyInstance"));
    st.enum_exts = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
        gipa(*out, "vkEnumerateDeviceExtensionProperties"));
    st.feats2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        gipa(*out, "vkGetPhysicalDeviceFeatures2"));
    std::scoped_lock lk{g_mtx};
    g_inst[Key(*out)] = st;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL ShimDestroyInstance(VkInstance inst,
                                               const VkAllocationCallbacks* alloc) {
    if (!inst) return;
    PFN_vkDestroyInstance destroy = nullptr;
    {
        std::scoped_lock lk{g_mtx};
        auto it = g_inst.find(Key(inst));
        if (it != g_inst.end()) {
            destroy = it->second.destroy;
            g_inst.erase(it);
        }
    }
    if (destroy) destroy(inst, alloc);
}

VKAPI_ATTR VkResult VKAPI_CALL ShimCreateDevice(VkPhysicalDevice phys,
                                                const VkDeviceCreateInfo* ci,
                                                const VkAllocationCallbacks* alloc,
                                                VkDevice* out) {
    auto* link = reinterpret_cast<VkLayerDeviceCreateInfo*>(const_cast<void*>(ci->pNext));
    while (link && !(link->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
                     link->function == VK_LAYER_LINK_INFO)) {
        link = reinterpret_cast<VkLayerDeviceCreateInfo*>(const_cast<void*>(link->pNext));
    }
    if (!link || !link->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr gdpa = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    auto create = reinterpret_cast<PFN_vkCreateDevice>(gipa(nullptr, "vkCreateDevice"));

    bool saw_deriv_ext = false;
    std::vector<const char*> filtered_exts;
    for (uint32_t i = 0; i < ci->enabledExtensionCount; ++i) {
        const char* e = ci->ppEnabledExtensionNames[i];
        if (e && std::strcmp(e, VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME) == 0) {
            saw_deriv_ext = true;
            continue;
        }
        filtered_exts.push_back(e);
    }
    bool saw_deriv_feat = false;
    for (const auto* p = static_cast<const VkBaseInStructure*>(ci->pNext); p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR) {
            const auto* d =
                reinterpret_cast<const VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR*>(p);
            if (d->computeDerivativeGroupLinear == VK_TRUE) {
                saw_deriv_feat = true;
            }
        }
    }
    if (const char* req = std::getenv("BINE_TEST_REQUIRE_DERIVATIVES_ENABLED");
        req != nullptr && std::strcmp(req, "1") == 0 && (!saw_deriv_ext || !saw_deriv_feat)) {
        std::fprintf(stderr,
                     "FAIL [shim]: VK_LAYER_BINE_shader_mods did not inject derivatives "
                     "(ext=%d, feat=%d)\n",
                     saw_deriv_ext ? 1 : 0, saw_deriv_feat ? 1 : 0);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    // Strip only VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR from a temporary copy of
    // prefix pointers so the underlying software ICD never sees an unknown extension struct.
    std::vector<const VkBaseInStructure*> nodes;
    int deriv_idx = -1;
    for (const auto* p = static_cast<const VkBaseInStructure*>(ci->pNext); p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR) {
            deriv_idx = static_cast<int>(nodes.size());
        }
        nodes.push_back(p);
    }
    VkDeviceCreateInfo mod = *ci;
    mod.enabledExtensionCount = static_cast<uint32_t>(filtered_exts.size());
    mod.ppEnabledExtensionNames = filtered_exts.empty() ? nullptr : filtered_exts.data();
    // Safe temporary unlink/restore around ICD create (at bottom of layer stack, below VVL).
    VkBaseOutStructure* patched_prev = nullptr;
    VkBaseOutStructure* saved_next = nullptr;
    if (deriv_idx == 0) {
        mod.pNext = nodes[0]->pNext;
    } else if (deriv_idx > 0) {
        patched_prev = reinterpret_cast<VkBaseOutStructure*>(
            const_cast<VkBaseInStructure*>(nodes[deriv_idx - 1]));
        saved_next = patched_prev->pNext;
        patched_prev->pNext = reinterpret_cast<VkBaseOutStructure*>(
            const_cast<VkBaseInStructure*>(nodes[deriv_idx]->pNext));
    }
    VkResult r = create(phys, &mod, alloc, out);
    if (patched_prev) patched_prev->pNext = saved_next;
    if (r != VK_SUCCESS) return r;
    Dev d;
    d.gdpa = gdpa;
    d.destroy = reinterpret_cast<PFN_vkDestroyDevice>(gdpa(*out, "vkDestroyDevice"));
    std::scoped_lock lk{g_mtx};
    g_dev[Key(*out)] = d;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL ShimDestroyDevice(VkDevice dev, const VkAllocationCallbacks* alloc) {
    if (!dev) return;
    PFN_vkDestroyDevice destroy = nullptr;
    {
        std::scoped_lock lk{g_mtx};
        auto it = g_dev.find(Key(dev));
        if (it != g_dev.end()) {
            destroy = it->second.destroy;
            g_dev.erase(it);
        }
    }
    if (destroy) destroy(dev, alloc);
}
} // namespace

extern "C" __attribute__((visibility("default"))) VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
shim_GetDeviceProcAddr(VkDevice dev, const char* name) {
    if (std::strcmp(name, "vkGetDeviceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&shim_GetDeviceProcAddr);
    if (std::strcmp(name, "vkDestroyDevice") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&ShimDestroyDevice);
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
    {
        std::scoped_lock lk{g_mtx};
        auto it = g_dev.find(Key(dev));
        if (it != g_dev.end()) gdpa = it->second.gdpa;
    }
    return gdpa ? gdpa(dev, name) : nullptr;
}

extern "C" __attribute__((visibility("default"))) VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
shim_GetInstanceProcAddr(VkInstance inst, const char* name) {
    if (std::strcmp(name, "vkGetInstanceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&shim_GetInstanceProcAddr);
    if (std::strcmp(name, "vkCreateInstance") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&ShimCreateInstance);
    if (std::strcmp(name, "vkDestroyInstance") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&ShimDestroyInstance);
    if (std::strcmp(name, "vkCreateDevice") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&ShimCreateDevice);
    if (std::strcmp(name, "vkEnumerateDeviceExtensionProperties") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&ShimEnumExts);
    if (std::strcmp(name, "vkGetPhysicalDeviceFeatures2") == 0 ||
        std::strcmp(name, "vkGetPhysicalDeviceFeatures2KHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&ShimFeats2);
    if (std::strcmp(name, "vkGetDeviceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&shim_GetDeviceProcAddr);
    if (!inst) return nullptr;
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    {
        std::scoped_lock lk{g_mtx};
        auto it = g_inst.find(Key(inst));
        if (it != g_inst.end()) gipa = it->second.gipa;
    }
    return gipa ? gipa(inst, name) : nullptr;
}
CPPEOF

mkdir -p "$work/shim_layer"
cat > "$work/shim_layer/VkLayer_bine_test_deriv_shim.json" << EOF
{
  "file_format_version": "1.2.0",
  "layer": {
    "name": "VK_LAYER_BINE_test_deriv_shim",
    "type": "GLOBAL",
    "library_path": "$work/shim_layer/libvk_layer_test_deriv_shim.so",
    "api_version": "1.3.0",
    "implementation_version": "1",
    "description": "Test-only VK_KHR_compute_shader_derivatives shim for software ICDs",
    "functions": {
      "vkGetInstanceProcAddr": "shim_GetInstanceProcAddr",
      "vkGetDeviceProcAddr": "shim_GetDeviceProcAddr"
    }
  }
}
EOF

# Detect whether the host GPU natively supports VK_KHR_compute_shader_derivatives.
cat > "$work/probe_deriv.cpp" << 'PROBEOF'
#include <cstring>
#include <vector>
#include <vulkan/vulkan.h>
int main() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "probe", 1, "probe", 1, VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app, 0, nullptr, 0, nullptr};
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return 1;
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> gpus(n);
    vkEnumeratePhysicalDevices(inst, &n, gpus.data());
    bool native_ok = false;
    for (VkPhysicalDevice g : gpus) {
        uint32_t ec = 0;
        vkEnumerateDeviceExtensionProperties(g, nullptr, &ec, nullptr);
        std::vector<VkExtensionProperties> exts(ec);
        vkEnumerateDeviceExtensionProperties(g, nullptr, &ec, exts.data());
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, "VK_KHR_compute_shader_derivatives") == 0) {
                native_ok = true;
                break;
            }
        }
    }
    vkDestroyInstance(inst, nullptr);
    return native_ok ? 0 : 2;
}
PROBEOF

run_env "
    g++ -std=c++20 -O2 -Wall -Wextra -I'$here/../../../include' \
        '$here/test_upscaler_fsr4.cpp' -lvulkan -ldl -o '$bin' &&
    g++ -std=c++20 -O2 -fPIC -shared -fvisibility=hidden -Wall -Wextra \
        '$work/test_deriv_shim.cpp' -o '$work/shim_layer/libvk_layer_test_deriv_shim.so' &&
    g++ -std=c++20 -O2 '$work/probe_deriv.cpp' -lvulkan -o '$work/probe_deriv' &&
    python3 '$work/gen_mock_assets.py' '$work/mock_assets'
"

add_layer_paths="$layer_dir:$work/shim_layer${VK_ADD_LAYER_PATH:+:$VK_ADD_LAYER_PATH}"
if "$work/probe_deriv" >/dev/null 2>&1; then
    direct_layers="VK_LAYER_KHRONOS_validation"
    wrapped_layers="VK_LAYER_BINE_shader_mods:VK_LAYER_KHRONOS_validation"
    require_shim=0
else
    direct_layers="VK_LAYER_KHRONOS_validation:VK_LAYER_BINE_test_deriv_shim"
    wrapped_layers="VK_LAYER_BINE_shader_mods:VK_LAYER_KHRONOS_validation:VK_LAYER_BINE_test_deriv_shim"
    require_shim=1
fi

run_env "
    VK_ADD_LAYER_PATH='$add_layer_paths' \
    VK_INSTANCE_LAYERS='$direct_layers' \
    BINE_TEST_MOCK_FSR4_ASSETS='$work/mock_assets' \
    '$bin' '$layer_dir/libbine_upscaler.so' '$layer_dir/libbine_upscaler_fsr4.so' \
    2>&1 | tee '$work/run_direct.log' &&
    VK_ADD_LAYER_PATH='$add_layer_paths' \
    VK_INSTANCE_LAYERS='$wrapped_layers' \
    BINE_SHADER_MODS_LAYER=1 \
    BINE_TEST_MOCK_FSR4_ASSETS='$work/mock_assets' \
    BINE_TEST_REQUIRE_DERIVATIVES_ENABLED='$require_shim' \
    '$bin' --layer-mode '$layer_dir/libbine_upscaler.so' \
    2>&1 | tee '$work/run_layer.log'
"

cat "$work/run_direct.log" "$work/run_layer.log" > "$work/run.log"
if grep -qE 'Validation Error:|VUID-' "$work/run.log"; then
    echo "FAIL: Vulkan validation errors detected" >&2
    exit 1
fi
echo "test_upscaler_fsr4: 0 VUID OK"
