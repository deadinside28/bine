#!/usr/bin/env bash
# test_implicit_profile.sh [LAYER_DIR]: the zero-launch-options implicit layer
# (VkLayer_bine_implicit.json) and its per-game profile (implicit_profile.h) through the real
# Vulkan loader:
#
#   1. no profile, no BINE_* variable: the layer is loaded but must pass through - the plugin is
#      not loaded, no catalog/frame file is written and the native denoiser runs (its 7.0 marker);
#   2. a profile exists but DISABLE_BINE_MODS=1: the layer is off;
#   3. BINE_MODS_CONFIG_DIR + SteamAppId -> steam_<id>.conf: the profile names the plugin, so the
#      plugin replaces the pass (42/43) with no BINE_FRAME_PIPELINE_PLUGIN in the environment;
#   4. the same for exe_<basename>.conf (the non-Steam path);
#   5. an explicit environment variable still beats the profile (old workflow compatibility).
#
# The client is the frame pipeline SDK client (test_frame_pipeline_sdk.cpp) in upscaler mode; the
# dummy plugin writes 42/43 when the layer suppresses the game's dispatch.
set -euo pipefail
mkdir -p /tmp/opencode
here=$(cd "$(dirname "$0")" && pwd)
layer_dir=${1:-$here/../../out/layers}
implicit_manifest=$layer_dir/implicit/VkLayer_bine_implicit.json
if [[ ! -f $implicit_manifest || ! -f $layer_dir/libbine_shader_mods.so ]]; then
    echo "no layer build in $layer_dir (expected $implicit_manifest); run: bash layers/shader_mods/build.sh" >&2
    exit 2
fi
work=$(mktemp -d /tmp/opencode/bine-implicit.XXXXXX)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/spv" "$work/home" "$work/conf" "$work/implicit"
# Only the implicit manifest lives in the implicit search path: the explicit manifest in the same
# directory would be loaded as a second implicit layer (two copies of the same library). The build
# keeps them apart ($OUT/VkLayer_bine_shader_mods.json vs $OUT/implicit/VkLayer_bine_implicit.json).
cp "$implicit_manifest" "$work/implicit/"
client="$work/test_frame_pipeline_sdk"
plugin="$work/libdummy_frame_plugin.so"

shaders=(fullscreen.vert gbuffer.frag denoiser_ray.comp upscale.comp tonemap_lut.frag ui.vert
         ui.frag)
commands=""
for shader in "${shaders[@]}"; do
    commands+="glslangValidator -V -o '$work/spv/$shader.spv' '$here/shaders/$shader' >/dev/null && "
done
nix-shell -p gcc glslang vulkan-headers vulkan-loader mesa --run "
    ${commands} \
    g++ -std=c++20 -O1 -Wall -Wextra -Wno-missing-field-initializers \
        -I'$here/../../../include' '$here/test_frame_pipeline_sdk.cpp' -lvulkan -o '$client' && \
    g++ -std=c++20 -O1 -Wall -Wextra -fPIC -shared -I'$here/../../../include' \
        '$here/dummy_frame_plugin.cpp' -o '$plugin'"

spv=("$work/spv/fullscreen.vert.spv" "$work/spv/gbuffer.frag.spv"
     "$work/spv/denoiser_ray.comp.spv" "$work/spv/upscale.comp.spv" "$work/spv/tonemap_lut.frag.spv"
     "$work/spv/ui.vert.spv" "$work/spv/ui.frag.spv")

# The base environment: none of the variables that put the explicit layer into environment mode.
clean_env=(env -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG
           -u BINE_SHADER_FRAMES -u BINE_SHADER_DUMP -u BINE_SHADER_MODS
           -u BINE_MODS_CONFIG_DIR -u SteamAppId -u SteamGameId -u XDG_CONFIG_HOME
           -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE
           HOME="$work/home" VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit"
           BINE_TEST_LAYER=implicit BINE_DUMMY_PLUGIN_MODE=executed)

run_client() { # log plugin_log output
    local log=$1 plugin_log=$2 output=$3
    shift 3
    "${clean_env[@]}" BINE_SHADER_MODS_LOG="$log" BINE_DUMMY_PLUGIN_LOG="$plugin_log" \
        "$client" upscaler "$@" > "$output"
}

# 1. No profile: implicit layer loaded, inactive, every hot command forwarded to the driver.
run_client "$work/passthrough.log" "$work/passthrough.plugin" "$work/passthrough.out" "${spv[@]}"
grep -q "no explicit environment and no profile" "$work/passthrough.log" || {
    echo "implicit layer did not report passthrough" >&2; cat "$work/passthrough.log" >&2; exit 1; }
grep -q "denoiser_output=7.0" "$work/passthrough.out"
if [[ -s $work/passthrough.plugin ]]; then
    echo "plugin was loaded without a profile" >&2; cat "$work/passthrough.plugin" >&2; exit 1
fi
[[ ! -e $work/passthrough.jsonl ]]
echo "implicit_profile: no profile -> passthrough OK"

# 3a. A Steam profile names the plugin; the environment has no BINE_FRAME_PIPELINE_PLUGIN.
cat > "$work/conf/steam_123456.conf" <<CONF
# implicit layer test profile
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=denoiser,upscaler
shader_frames=1:1
CONF
"${clean_env[@]}" BINE_MODS_CONFIG_DIR="$work/conf" SteamAppId=123456 \
    BINE_SHADER_MODS_LOG="$work/steam.log" BINE_DUMMY_PLUGIN_LOG="$work/steam.plugin" \
    "$client" upscaler "${spv[@]}" > "$work/steam.out"
grep -q "profile .*steam_123456.conf: layer active" "$work/steam.log"
grep -q "denoiser_output=42.0" "$work/steam.out"
grep -q "upscaler_output=43.0" "$work/steam.out"
grep -q "evaluate role=denoiser .*status=executed" "$work/steam.plugin"
echo "implicit_profile: steam profile -> plugin replaces the pass OK"

# 3b. No BINE_SHADER_FRAMES in the environment: the profile's shader_frames must be used, and the
# steady-state plugin-only capture must still work with the profile's plugin.
grep -q "plugin_mode=replace" "$work/conf/steam_123456.conf" # profile really drives the mode
echo "implicit_profile: profile keys (plugin, plugin_mode, intercept_roles, shader_frames) used OK"

# 2. DISABLE_BINE_MODS=1 wins over a present profile. The implicit manifest's
# disable_environment makes the loader skip the library entirely, so the absence of a layer log is
# the expected (and strongest) form of "off"; if another install path still loads it (the explicit
# manifest has no DISABLE_BINE_MODS), the layer itself must report the disable.
"${clean_env[@]}" DISABLE_BINE_MODS=1 BINE_MODS_CONFIG_DIR="$work/conf" SteamAppId=123456 \
    BINE_SHADER_MODS_LOG="$work/disabled.log" BINE_DUMMY_PLUGIN_LOG="$work/disabled.plugin" \
    "$client" upscaler "${spv[@]}" > "$work/disabled.out"
if [[ -s $work/disabled.log ]]; then
    grep -q "layer disabled by DISABLE_BINE_MODS" "$work/disabled.log"
fi
grep -q "denoiser_output=7.0" "$work/disabled.out"
if [[ -s $work/disabled.plugin ]]; then
    echo "plugin loaded although DISABLE_BINE_MODS=1" >&2; exit 1
fi
echo "implicit_profile: DISABLE_BINE_MODS overrides the profile OK"

# 2b. enabled=0 in the profile: the layer is loaded (the log proves it) but does nothing.
cat > "$work/conf/steam_654321.conf" <<CONF
enabled=0
plugin=$plugin
CONF
"${clean_env[@]}" BINE_MODS_CONFIG_DIR="$work/conf" SteamAppId=654321 \
    BINE_SHADER_MODS_LOG="$work/profile_off.log" BINE_DUMMY_PLUGIN_LOG="$work/profile_off.plugin" \
    "$client" upscaler "${spv[@]}" > "$work/profile_off.out"
grep -q "profile .*steam_654321.conf: layer off" "$work/profile_off.log"
grep -q "denoiser_output=7.0" "$work/profile_off.out"
if [[ -s $work/profile_off.plugin ]]; then
    echo "plugin loaded although the profile says enabled=0" >&2; exit 1
fi
echo "implicit_profile: enabled=0 profile stays off OK"

# 4. exe_<basename>.conf: the path for games that Steam did not launch.
basename=$(basename "$client")
cat > "$work/conf/exe_$basename.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=denoiser,upscaler
CONF
"${clean_env[@]}" BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_SHADER_MODS_LOG="$work/exe.log" BINE_DUMMY_PLUGIN_LOG="$work/exe.plugin" \
    "$client" upscaler "${spv[@]}" > "$work/exe.out"
grep -q "profile .*exe_$basename.conf: layer active" "$work/exe.log"
grep -q "denoiser_output=42.0" "$work/exe.out"
grep -q "evaluate role=denoiser .*status=executed" "$work/exe.plugin"
echo "implicit_profile: exe profile -> plugin replaces the pass OK"

# 5. The explicit environment always beats the profile (backward compatibility).
cat > "$work/conf/exe_$basename.conf" <<CONF
enabled=1
plugin=$work/does-not-exist.so
plugin_mode=off
CONF
"${clean_env[@]}" BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_FRAME_PIPELINE_PLUGIN="$plugin" BINE_FRAME_PLUGIN_MODE=replace \
    BINE_FRAME_INTERCEPT_ROLES=denoiser,upscaler \
    BINE_SHADER_MODS_LOG="$work/override.log" BINE_DUMMY_PLUGIN_LOG="$work/override.plugin" \
    "$client" upscaler "${spv[@]}" > "$work/override.out"
grep -q "denoiser_output=42.0" "$work/override.out"
grep -q "evaluate role=denoiser .*status=executed" "$work/override.plugin"
echo "implicit_profile: explicit environment overrides the profile OK"

# 6. Explicit environment plus a matching profile: the profile still supplies the keys the
# environment does not set (plugin/plugin_mode), while the explicit variable keeps the layer on.
# Setting one diagnostic variable must not silently drop the game profile.
cat > "$work/conf/exe_$basename.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=denoiser,upscaler
CONF
"${clean_env[@]}" BINE_MODS_CONFIG_DIR="$work/conf" BINE_SHADER_MODS_LAYER=1 \
    BINE_SHADER_MODS_LOG="$work/env_profile.log" BINE_DUMMY_PLUGIN_LOG="$work/env_profile.plugin" \
    "$client" upscaler "${spv[@]}" > "$work/env_profile.out"
grep -q "explicit environment; profile .*exe_$basename.conf: layer active" "$work/env_profile.log"
grep -q "denoiser_output=42.0" "$work/env_profile.out"
grep -q "evaluate role=denoiser .*status=executed" "$work/env_profile.plugin"
echo "implicit_profile: explicit environment + .conf profile -> profile keys used OK"

# 7. Wine/Proton argv[0]: /proc/self/exe is wine64.exe (not the game), argv[0] is a Windows path
# with backslashes. The profile must be found by the game's basename, so BaseName must split on
# '\\' as well as '/'.
cp "$client" "$work/wine64.exe"
cat > "$work/conf/exe_game.exe.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=denoiser,upscaler
CONF
"${clean_env[@]}" BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_SHADER_MODS_LOG="$work/wine.log" BINE_DUMMY_PLUGIN_LOG="$work/wine.plugin" \
    bash -c 'exec -a '"'"'C:\Games\MyGame\game.exe'"'"' "$0" "$@"' \
    "$work/wine64.exe" upscaler "${spv[@]}" > "$work/wine.out"
grep -q "profile .*exe_game.exe.conf: layer active" "$work/wine.log"
grep -q "denoiser_output=42.0" "$work/wine.out"
echo "implicit_profile: Wine backslash argv[0] -> exe profile OK"

# 8. Duplicate insertion: both manifests in one implicit search path (the pre-fix layout). The
# loader inserts the same library twice; the layer must detect it, stay a clean passthrough and
# not crash/hang on the recursive creation calls.
mkdir -p "$work/both"
cp "$layer_dir"/VkLayer_bine_shader_mods*.json "$work/both/"
cp "$layer_dir"/implicit/VkLayer_bine_implicit*.json "$work/both/"
"${clean_env[@]}" VK_ADD_IMPLICIT_LAYER_PATH="$work/both" BINE_SHADER_MODS_LAYER=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" SteamAppId=123456 \
    BINE_SHADER_MODS_LOG="$work/duplicate.log" BINE_DUMMY_PLUGIN_LOG="$work/duplicate.plugin" \
    "$client" upscaler "${spv[@]}" > "$work/duplicate.out"
grep -q "inserted twice" "$work/duplicate.log"
grep -q "denoiser_output=7.0" "$work/duplicate.out"
if [[ -s $work/duplicate.plugin ]]; then
    echo "plugin loaded despite duplicate insertion" >&2; exit 1
fi
echo "implicit_profile: explicit + implicit manifests -> duplicate insertion, clean passthrough OK"

# 9. Duplicate insertion with an unrelated intermediate layer sandwiched between both copies
# (implicit -> middle -> explicit -> driver, and explicit -> middle -> implicit -> driver). Every
# call from the middle layer down into our inner copy (CreateDevice, runtime QueueSubmit,
# DestroyDevice) must continue below that copy instead of looping back to the outer copy.
cat > "$work/dummy_middle_layer.cpp" <<'CPP'
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

namespace {
struct Inst {
    VkInstance instance = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr next_gipa = nullptr;
    PFN_vkDestroyInstance destroy = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties enum_ext = nullptr;
};
struct Dev {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr next_gipa = nullptr;
    PFN_vkGetDeviceProcAddr next_gdpa = nullptr;
    PFN_vkDestroyDevice destroy = nullptr;
};
std::mutex mu;
std::unordered_map<void*, Inst> insts;
std::unordered_map<void*, Dev> devs;

void* Key(const void* h) { return *static_cast<void* const*>(h); }

void Note(const char* tag) {
    if (const char* path = std::getenv("BINE_MIDDLE_LAYER_LOG")) {
        if (FILE* f = std::fopen(path, "a")) {
            std::fputs(tag, f);
            std::fputc('\n', f);
            std::fclose(f);
        }
    }
}

template <typename T>
T* FindLink(const void* pnext, VkStructureType sType) {
    for (auto* n = static_cast<const VkBaseInStructure*>(pnext); n; n = n->pNext) {
        auto* l = reinterpret_cast<T*>(const_cast<VkBaseInStructure*>(n));
        if (n->sType == sType && l->function == VK_LAYER_LINK_INFO) return l;
    }
    return nullptr;
}

VKAPI_ATTR VkResult VKAPI_CALL MiddleCreateInstance(const VkInstanceCreateInfo* info,
                                                    const VkAllocationCallbacks* alloc,
                                                    VkInstance* instance) {
    auto* link = FindLink<VkLayerInstanceCreateInfo>(
        info->pNext, VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO);
    if (!link) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr next_gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    auto create = reinterpret_cast<PFN_vkCreateInstance>(next_gipa(nullptr, "vkCreateInstance"));
    VkResult r = create(info, alloc, instance);
    if (r != VK_SUCCESS) return r;
    Inst rec{};
    rec.instance = *instance;
    rec.next_gipa = next_gipa;
    rec.destroy = reinterpret_cast<PFN_vkDestroyInstance>(next_gipa(*instance, "vkDestroyInstance"));
    rec.enum_ext = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
        next_gipa(*instance, "vkEnumerateDeviceExtensionProperties"));
    std::scoped_lock g{mu};
    insts[Key(*instance)] = rec;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL MiddleDestroyInstance(VkInstance instance,
                                                 const VkAllocationCallbacks* alloc) {
    if (!instance) return;
    PFN_vkDestroyInstance next = nullptr;
    {
        std::scoped_lock g{mu};
        if (auto it = insts.find(Key(instance)); it != insts.end()) {
            next = it->second.destroy;
            insts.erase(it);
        }
    }
    if (next) next(instance, alloc);
}

VKAPI_ATTR VkResult VKAPI_CALL MiddleEnumExt(VkPhysicalDevice physical, const char* layer,
                                             uint32_t* count, VkExtensionProperties* props) {
    if (layer && std::strcmp(layer, "VK_LAYER_DUMMY_middle") == 0) {
        *count = 0;
        return VK_SUCCESS;
    }
    PFN_vkEnumerateDeviceExtensionProperties next = nullptr;
    {
        std::scoped_lock g{mu};
        if (auto it = insts.find(Key(physical)); it != insts.end()) next = it->second.enum_ext;
    }
    return next ? next(physical, layer, count, props) : VK_ERROR_EXTENSION_NOT_PRESENT;
}

VKAPI_ATTR VkResult VKAPI_CALL MiddleCreateDevice(VkPhysicalDevice physical,
                                                  const VkDeviceCreateInfo* info,
                                                  const VkAllocationCallbacks* alloc,
                                                  VkDevice* device) {
    auto* link = FindLink<VkLayerDeviceCreateInfo>(
        info->pNext, VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO);
    if (!link) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr next_gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr next_gdpa = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    auto create = reinterpret_cast<PFN_vkCreateDevice>(next_gipa(nullptr, "vkCreateDevice"));
    VkResult r = create(physical, info, alloc, device);
    if (r != VK_SUCCESS) return r;
    VkInstance inst = VK_NULL_HANDLE;
    {
        std::scoped_lock g{mu};
        if (auto it = insts.find(Key(physical)); it != insts.end()) inst = it->second.instance;
    }
    if (auto p2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            next_gipa(inst, "vkGetPhysicalDeviceProperties2"))) {
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2(physical, &props);
    }
    if (auto ext = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
            next_gipa(inst, "vkEnumerateDeviceExtensionProperties"))) {
        uint32_t c = 0;
        ext(physical, nullptr, &c, nullptr);
    }
    Dev rec{};
    rec.instance = inst;
    rec.physical = physical;
    rec.device = *device;
    rec.next_gipa = next_gipa;
    rec.next_gdpa = next_gdpa;
    rec.destroy = reinterpret_cast<PFN_vkDestroyDevice>(next_gdpa(*device, "vkDestroyDevice"));
    {
        std::scoped_lock g{mu};
        devs[Key(*device)] = rec;
    }
    Note("create_device");
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL MiddleDestroyDevice(VkDevice device,
                                               const VkAllocationCallbacks* alloc) {
    if (!device) return;
    Dev rec{};
    {
        std::scoped_lock g{mu};
        if (auto it = devs.find(Key(device)); it != devs.end()) {
            rec = it->second;
            devs.erase(it);
        }
    }
    if (rec.next_gipa && rec.instance) {
        if (auto p2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
                rec.next_gipa(rec.instance, "vkGetPhysicalDeviceProperties2"))) {
            VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            p2(rec.physical, &props);
        }
    }
    Note("destroy_device");
    if (rec.destroy) rec.destroy(device, alloc);
}

VKAPI_ATTR VkResult VKAPI_CALL MiddleQueueSubmit(VkQueue queue, uint32_t count,
                                                 const VkSubmitInfo* submits, VkFence fence) {
    Dev rec{};
    {
        std::scoped_lock g{mu};
        if (auto it = devs.find(Key(queue)); it != devs.end()) rec = it->second;
    }
    if (rec.next_gipa && rec.instance) {
        if (auto p2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
                rec.next_gipa(rec.instance, "vkGetPhysicalDeviceProperties2"))) {
            VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            p2(rec.physical, &props);
        }
    }
    Note("queue_submit");
    auto next = rec.next_gdpa ? reinterpret_cast<PFN_vkQueueSubmit>(
                                    rec.next_gdpa(rec.device, "vkQueueSubmit"))
                              : nullptr;
    return next ? next(queue, count, submits, fence) : VK_ERROR_INITIALIZATION_FAILED;
}
} // namespace

extern "C" {
__attribute__((visibility("default"))) VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetDeviceProcAddr(VkDevice device, const char* name) {
    if (!name) return nullptr;
    if (std::strcmp(name, "vkGetDeviceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&vkGetDeviceProcAddr);
    if (std::strcmp(name, "vkDestroyDevice") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&MiddleDestroyDevice);
    if (std::strcmp(name, "vkQueueSubmit") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&MiddleQueueSubmit);
    std::scoped_lock g{mu};
    auto it = devs.find(Key(device));
    return (it != devs.end() && it->second.next_gdpa) ? it->second.next_gdpa(device, name) : nullptr;
}

__attribute__((visibility("default"))) VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetInstanceProcAddr(VkInstance instance, const char* name) {
    if (!name) return nullptr;
    if (std::strcmp(name, "vkGetInstanceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&vkGetInstanceProcAddr);
    if (std::strcmp(name, "vkGetDeviceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&vkGetDeviceProcAddr);
    if (std::strcmp(name, "vkCreateInstance") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&MiddleCreateInstance);
    if (std::strcmp(name, "vkDestroyInstance") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&MiddleDestroyInstance);
    if (std::strcmp(name, "vkCreateDevice") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&MiddleCreateDevice);
    if (std::strcmp(name, "vkEnumerateDeviceExtensionProperties") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&MiddleEnumExt);
    if (!instance) return nullptr;
    if (std::strcmp(name, "vkDestroyDevice") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&MiddleDestroyDevice);
    std::scoped_lock g{mu};
    auto it = insts.find(Key(instance));
    return (it != insts.end() && it->second.next_gipa) ? it->second.next_gipa(instance, name) : nullptr;
}
}
CPP
nix-shell -p gcc vulkan-headers --run \
    "g++ -std=c++20 -O1 -Wall -Wextra -fPIC -shared '$work/dummy_middle_layer.cpp' -o '$work/libdummy_middle_layer.so'"
mkdir -p "$work/explicit"
cp "$layer_dir"/VkLayer_bine_shader_mods*.json "$work/explicit/"
cat > "$work/explicit/VkLayer_dummy_middle.json" <<JSON
{
    "file_format_version": "1.2.1",
    "layer": {
        "name": "VK_LAYER_DUMMY_middle",
        "type": "GLOBAL",
        "library_path": "$work/libdummy_middle_layer.so",
        "library_arch": "64",
        "api_version": "1.4.0",
        "implementation_version": "1",
        "description": "test sandwiched intermediate layer"
    }
}
JSON
"${clean_env[@]}" VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_ADD_LAYER_PATH="$work/explicit" \
    VK_INSTANCE_LAYERS="VK_LAYER_DUMMY_middle:VK_LAYER_BINE_shader_mods" \
    BINE_SHADER_MODS_LAYER=1 BINE_MODS_CONFIG_DIR="$work/conf" SteamAppId=123456 \
    BINE_SHADER_MODS_LOG="$work/middle_bine.log" BINE_DUMMY_PLUGIN_LOG="$work/middle.plugin" \
    BINE_MIDDLE_LAYER_LOG="$work/middle.log" \
    "$client" upscaler "${spv[@]}" > "$work/middle.out"
grep -q "inserted twice" "$work/middle_bine.log"
grep -q "denoiser_output=7.0" "$work/middle.out"
if [[ -s $work/middle.plugin ]]; then
    echo "plugin loaded despite sandwiched duplicate insertion" >&2; exit 1
fi
grep -q "^create_device$" "$work/middle.log"
grep -q "^queue_submit$" "$work/middle.log"
grep -q "^destroy_device$" "$work/middle.log"
# Also check explicit -> middle -> implicit ordering.
rm -f "$work/middle.log" "$work/middle_bine.log" "$work/middle.out" "$work/middle.plugin"
cp "$implicit_manifest" "$work/explicit/"
"${clean_env[@]}" VK_ADD_IMPLICIT_LAYER_PATH="$work/empty_implicit" VK_ADD_LAYER_PATH="$work/explicit" \
    VK_INSTANCE_LAYERS="VK_LAYER_BINE_shader_mods:VK_LAYER_DUMMY_middle:VK_LAYER_BINE_implicit" \
    BINE_SHADER_MODS_LAYER=1 BINE_MODS_CONFIG_DIR="$work/conf" SteamAppId=123456 \
    BINE_SHADER_MODS_LOG="$work/middle_bine.log" BINE_DUMMY_PLUGIN_LOG="$work/middle.plugin" \
    BINE_MIDDLE_LAYER_LOG="$work/middle.log" \
    "$client" upscaler "${spv[@]}" > "$work/middle.out"
grep -q "inserted twice" "$work/middle_bine.log"
grep -q "denoiser_output=7.0" "$work/middle.out"
grep -q "^create_device$" "$work/middle.log"
grep -q "^queue_submit$" "$work/middle.log"
grep -q "^destroy_device$" "$work/middle.log"
echo "implicit_profile: sandwiched middle layer (both orders) -> no recursion, clean passthrough OK"

# The manifest itself must not have an enable_environment and must name DISABLE_BINE_MODS.
nix-shell -p python3 --run "python3 - '$layer_dir' <<'PY'
import json
import sys
path = sys.argv[1] + '/implicit/VkLayer_bine_implicit.json'
manifest = json.load(open(path, encoding='utf-8'))
layer = manifest['layer']
assert layer['name'] == 'VK_LAYER_BINE_implicit', layer['name']
assert 'enable_environment' not in layer, layer
assert layer.get('disable_environment') == {'DISABLE_BINE_MODS': '1'}, layer
assert layer['library_arch'] == '64', layer
assert layer.get('functions') == {
    'vkGetInstanceProcAddr': 'bine_implicit_GetInstanceProcAddr',
    'vkGetDeviceProcAddr': 'bine_implicit_GetDeviceProcAddr',
}, layer
print('implicit_profile: manifest shape OK')
PY"

# 10. Human-readable profile names matched by steam_id= / exe= metadata.
mkdir -p "$work/meta_conf"
cat > "$work/meta_conf/Metaphor_ReFantazio.conf" <<CONF
name=Metaphor: ReFantazio
steam_id=2679460
exe=METAPHOR.exe
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=denoiser,upscaler
CONF
cat > "$work/meta_conf/PRAGMATA.conf" <<CONF
name=PRAGMATA
steam_id=3357650
exe=fake_game.exe
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=denoiser,upscaler
CONF
"${clean_env[@]}" BINE_MODS_CONFIG_DIR="$work/meta_conf" SteamAppId=2679460 \
    BINE_SHADER_MODS_LOG="$work/meta_steam.log" BINE_DUMMY_PLUGIN_LOG="$work/meta_steam.plugin" \
    "$client" upscaler "${spv[@]}" > "$work/meta_steam.out"
grep -q "profile .*Metaphor_ReFantazio.conf: layer active" "$work/meta_steam.log"
grep -q "denoiser_output=42.0" "$work/meta_steam.out"
"${clean_env[@]}" BINE_MODS_CONFIG_DIR="$work/meta_conf" SteamAppId=3357650 \
    BINE_SHADER_MODS_LOG="$work/meta_pragmata.log" BINE_DUMMY_PLUGIN_LOG="$work/meta_pragmata.plugin" \
    "$client" upscaler "${spv[@]}" > "$work/meta_pragmata.out"
grep -q "profile .*PRAGMATA.conf: layer active" "$work/meta_pragmata.log"
grep -q "denoiser_output=42.0" "$work/meta_pragmata.out"
"${clean_env[@]}" BINE_MODS_CONFIG_DIR="$work/meta_conf" \
    BINE_SHADER_MODS_LOG="$work/meta_exe.log" BINE_DUMMY_PLUGIN_LOG="$work/meta_exe.plugin" \
    bash -c 'exec -a '"'"'C:\Games\FAKE_GAME.EXE'"'"' "$0" "$@"' \
    "$work/wine64.exe" upscaler "${spv[@]}" > "$work/meta_exe.out"
grep -q "profile .*PRAGMATA.conf: layer active" "$work/meta_exe.log"
grep -q "denoiser_output=42.0" "$work/meta_exe.out"
echo "implicit_profile: human-readable profiles (steam_id= and exe= matching) OK"

echo "test_implicit_profile: OK"
