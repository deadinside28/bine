#!/usr/bin/env bash
# test_upscaler_metaphor.sh [LAYER_DIR]: Scenario 4 (SYNTHESIZED_LAYER, 320x180 -> 640x360) and the
# open upscaler ABI through the real Vulkan loader.
#
#   1. e2e: the implicit manifest plus exe_test_upscaler_metaphor.conf names libbine_upscaler.so.
#      Four frames (backend mode: three), the last a small non-cut camera pan whose scene motion
#      matches camera_mv.comp so a motion-sign inversion fails: a low-res scene, the game's bilinear upscale dispatch (replaced by the plugin),
#      a native UI pass and a display-resolution ground truth. The plugin output must beat the CPU
#      bilinear baseline in PSNR, the HUD pixel in the present image must stay exact, and the
#      catalog must show SYNTHESIZED_LAYER render [320,180] display [640,360] with an exact camera
#      and a CAMERA_CUT on the second (jumped) frame.
#   2. backend: libdummy_fsr4_backend.so is loaded through include/bine/upscaler_backend_abi.h; it
#      encodes the synthesized motion/reactive masks into the output (readback proves nonzero data)
#      and logs assets_dir/jitter/formats. `jitter_mode=viewport` reports the Halton sequence
#      (jitter_quality is ESTIMATED: the layer does not modify the game's projection/viewport).
#   3. fallback: the same upscaler role with no depth channel. The plugin's required CHANNEL_DEPTH
#      makes the host skip it (plugin_status=skipped_channels) and the native 7.0 marker survives.
set -euo pipefail
mkdir -p /tmp/opencode
here=$(cd "$(dirname "$0")" && pwd)
layer_dir=${1:-$here/../../out/layers}
layer_dir=$(cd "$layer_dir" 2>/dev/null && pwd) || layer_dir=${1:-$here/../../out/layers}
if [[ ! -f $layer_dir/libbine_upscaler.so ||
      ! -f $layer_dir/implicit/VkLayer_bine_implicit.json ]]; then
    echo "no upscaler build in $layer_dir; run: bash layers/shader_mods/build.sh" >&2
    exit 2
fi
work=$(mktemp -d /tmp/opencode/bine-upscaler.XXXXXX)
trap 'if [[ ${KEEP_WORK:-0} = 1 ]]; then echo WORKDIR=$work; else rm -rf "$work"; fi' EXIT
mkdir -p "$work/spv" "$work/home" "$work/conf" "$work/implicit" "$work/assets"
# The loader resolves a relative library_path against its own cwd, not the test's. Pin the copy to
# the absolute build directory so the test runs from any directory.
sed "s|\"library_path\": \".*\"|\"library_path\": \"$layer_dir/libbine_shader_mods.so\"|" \
    "$layer_dir/implicit/VkLayer_bine_implicit.json" > "$work/implicit/VkLayer_bine_implicit.json"
plugin="$layer_dir/libbine_upscaler.so"
client="$work/test_upscaler_metaphor"
backend="$work/libdummy_fsr4_backend.so"

nix-shell -p gcc glslang python3 vulkan-headers vulkan-loader mesa --run "
    glslangValidator -V '$here/shaders/metaphor_scene.vert' -o '$work/spv/scene.vert.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/metaphor_scene.frag' -o '$work/spv/scene.frag.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/metaphor_upscale.comp' -o '$work/spv/upscale.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/metaphor_marker.comp' -o '$work/spv/marker.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/metaphor_ui.vert' -o '$work/spv/ui.vert.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/metaphor_ui.frag' -o '$work/spv/ui.frag.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/metaphor_composite.frag' -o '$work/spv/composite.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/metaphor_dummy_backend.comp' \
        -o '$work/spv/dummy_backend.spv' >/dev/null &&
    g++ -std=c++20 -O1 -Wall -Wextra -I'$here/../../../include' \
        '$here/test_upscaler_metaphor.cpp' -lvulkan -o '$client' &&
    g++ -std=c++20 -O1 -Wall -Wextra -fPIC -shared -fvisibility=hidden \
        -I'$here/../../../include' '$here/dummy_upscaler_backend.cpp' \
        -o '$backend'"

run_client() {
    local catalog=$1
    shift
    cat > "$work/conf/exe_test_upscaler_metaphor.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=upscaler
scenario=synthesized
upscaler_role=synthesized
camera_ubo=0:5:0
hints=skinning,cel_shading
shader_frames=1:40
shader_catalog=$catalog
CONF
    env -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
        -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
        -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
        -u VK_LAYER_PATH -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
        -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
        -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT \
        HOME="$work/home" VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" \
        BINE_MODS_CONFIG_DIR="$work/conf" BINE_TEST_LAYER=implicit \
        BINE_SHADER_FRAMES_SWAPCHAIN=last BINE_SHADER_MODS_LOG="$work/layer.log" \
        "$client" "$@" "$work/spv/scene.vert.spv" "$work/spv/scene.frag.spv" \
        "$work/spv/upscale.spv" "$work/spv/ui.vert.spv" "$work/spv/ui.frag.spv" "$work/spv/composite.spv"
}

# 1. e2e: plugin replaces the bilinear dispatch.
: > "$work/e2e.jsonl"
run_client "$work/e2e.jsonl" e2e > "$work/e2e.out"
python3 - "$work/e2e.out" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
frame1 = re.search(r'e2e frame1: plugin_psnr=([0-9.]+) bilinear_psnr=([0-9.]+) hud=(\w+)', text)
frame2 = re.search(r'e2e frame2 camera-cut: plugin_psnr=([0-9.]+) bilinear_psnr=([0-9.]+)', text)
frame3 = re.search(r'e2e frame3 stable: plugin_psnr=([0-9.]+) bilinear_psnr=([0-9.]+)', text)
frame4 = re.search(r'e2e frame4 pan: plugin_psnr=([0-9.]+) bilinear_psnr=([0-9.]+)', text)
assert frame1 and frame2 and frame3 and frame4, text
plugin1, bilinear1, hud = float(frame1.group(1)), float(frame1.group(2)), frame1.group(3)
plugin2, bilinear2 = float(frame2.group(1)), float(frame2.group(2))
plugin3, bilinear3 = float(frame3.group(1)), float(frame3.group(2))
plugin4, bilinear4 = float(frame4.group(1)), float(frame4.group(2))
assert hud == 'ok', 'HUD was altered by the upscaler'
assert plugin1 > bilinear1 + 0.4, (plugin1, bilinear1)
assert plugin2 > bilinear2 + 0.4, (plugin2, bilinear2)
assert plugin3 > bilinear3 + 0.4, (plugin3, bilinear3)
assert plugin1 > 24.0, plugin1
# Frame 4: a small continuous pan (no cut, nonzero synthesized motion). The scene moves exactly as
# camera_mv predicts, so reprojection must keep the reconstruction above bilinear and close to the
# static frame. PSNR separates a flipped sign by only ~0.1 dB (the YCoCg clamp hides most of it);
# the exact, loud sign check is the backend-mode median of the synthesized motion below.
assert plugin4 > bilinear4 + 0.4, (plugin4, bilinear4)
assert plugin4 - bilinear4 > plugin3 - bilinear3 - 0.5, (plugin4, bilinear4, plugin3, bilinear3)
print(f'upscaler: frame1 plugin {plugin1:.3f} dB vs bilinear {bilinear1:.3f} dB')
print(f'upscaler: frame2 camera cut plugin {plugin2:.3f} dB vs bilinear {bilinear2:.3f} dB')
print(f'upscaler: frame3 history plugin {plugin3:.3f} dB vs bilinear {bilinear3:.3f} dB')
print(f'upscaler: frame4 camera pan plugin {plugin4:.3f} dB vs bilinear {bilinear4:.3f} dB')
PY
python3 - "$work/e2e.jsonl" <<'PY'
import json, sys
contracts = []
with open(sys.argv[1]) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        if record.get('type') == 'frame_contract':
            contracts.append(record)
split = [c for c in contracts
         if c.get('scenario') == 'synthesized_layer'
         and c.get('render_extent') == [320, 180]
         and c.get('display_extent') == [640, 360]]
assert split, contracts[:5]
assert any(c.get('active_role') == 1 for c in split), split  # BINE_FRAME_ROLE_UPSCALER
assert all(c.get('camera_quality') == 'exact' for c in split), split
# All three animated frames must be observed by the plugin: the first starts the sequence (cut),
# the second is the camera jump (cut), the third keeps the camera and must blend history (no cut).
# The layer numbers frames per submit (readbacks advance the counter), so match flags, not ids.
assert len(split) >= 4, split
cuts = [c for c in split if int(c.get('flags', 0)) & 32]
assert cuts, split
# Frames 3 (static) and 4 (pan) must both blend history: reset == false.
assert len([c for c in split if not (int(c.get('flags', 0)) & 32)]) >= 2, split
# The insertion point must precede the display-sized UI/present passes, and none of those native
# passes may be claimed by the plugin (the HUD pixel check above proves the result).
upscaler_pos = min(i for i, c in enumerate(contracts) if c.get('active_role') == 1)
native_pos = min(i for i, c in enumerate(contracts)
                 if c.get('kind') == 'graphics'
                 and c.get('display_extent') == [640, 360])
assert upscaler_pos < native_pos, contracts
assert not any(c.get('active_role') == 1 and c.get('render_extent') != [320, 180]
               for c in contracts), contracts
assert all(c.get('scenario') == 'synthesized_layer' for c in contracts), contracts
print('upscaler: contract scenario/render/display/camera/cut and native UI order OK')
PY
grep -q "built-in upscaler" "$work/layer.log" 2>/dev/null || true
echo "upscaler: e2e OK"

# 1b. pillarbox: the game renders the 320x180 scene, a render-resolution HUD pass runs first, and
# the composite draws it through a 480x270 viewport at x=80 inside the 640x360 target. The layer
# offers that (graphics) composite to the plugin through a deferred command buffer and must pass
# the viewport as output_region, so the bars stay black instead of being stretched by the upscaler.
: > "$work/pillarbox.jsonl"
run_client "$work/pillarbox.jsonl" pillarbox > "$work/pillarbox.out"
python3 - "$work/pillarbox.out" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
match = re.search(r'pillarbox frame1: plugin_psnr=([0-9.]+) bilinear_psnr=([0-9.]+) '
                  r'bars=(\w+) region=(\d+),(\d+),(\d+)x(\d+)', text)
assert match, text
plugin, bilinear, bars = float(match.group(1)), float(match.group(2)), match.group(3)
region = [int(match.group(i)) for i in range(4, 8)]
assert bars == 'ok', 'the upscaler wrote into the pillarbox bars'
assert region == [80, 0, 480, 270], region
assert plugin > bilinear + 0.4, (plugin, bilinear)
assert plugin > 24.0, plugin
print(f'upscaler: pillarbox plugin {plugin:.3f} dB vs bilinear {bilinear:.3f} dB, bars {bars}, '
      f'region {region}')
PY
python3 - "$work/pillarbox.jsonl" <<'PY'
import json, sys
contracts = []
with open(sys.argv[1]) as f:
    for line in f:
        line = line.strip()
        if line:
            record = json.loads(line)
            if record.get('type') == 'frame_contract':
                contracts.append(record)
assert contracts, 'no frame_contract lines'
# The deferred graphics composite is the insertion point: upscaler role, executed replace, and
# the viewport region of the composite pass (not the whole 640x360 target).
deferred = [c for c in contracts
            if c.get('kind') == 'graphics' and c.get('active_role') == 1]
assert deferred, contracts
composite = deferred[0]
assert composite.get('plugin_status') == 'executed', composite
assert composite.get('replace') is True, composite
assert composite.get('output_region') == [80, 0, 480, 270], composite
assert composite.get('render_extent') == [320, 180], composite
assert composite.get('display_extent') == [640, 360], composite
flags = int(composite.get('flags', 0))
assert flags & (1 << 10), composite  # BINE_FRAME_FLAG_OUTPUT_REGION
assert not flags & (1 << 0), composite  # a deferred contract is not IN_RENDER_PASS
# The HUD pass at render resolution runs immediately before the composite and must not be
# claimed. The synthetic UI shader classifies as a plain full-screen vertex/fragment pass, so
# identify it by position and render extent rather than by a ui_2d label.
composite_index = contracts.index(composite)
hud = [i for i, c in enumerate(contracts[:composite_index])
       if c.get('kind') == 'graphics' and c.get('render_extent') == [320, 180]]
assert hud, contracts
assert hud[-1] == composite_index - 1, (hud, composite_index)
assert all(c.get('active_role') != 1 for c in contracts[:composite_index]), contracts
print('upscaler: pillarbox contract region/flags/deferred/hud order OK')
PY
echo "upscaler: pillarbox OK"

# 2. backend through the open ABI: motion/reactive encoded into the output by the dummy backend.
: > "$work/backend.jsonl"
: > "$work/dummy.log"
cat > "$work/conf/exe_test_upscaler_metaphor.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=upscaler
scenario=synthesized
upscaler_role=synthesized
camera_ubo=0:5:0
jitter_mode=viewport
hints=skinning,cel_shading
shader_frames=1:40
shader_catalog=$work/backend.jsonl
upscaler_backend=$backend
fsr4_assets_dir=$work/assets
CONF
env -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_LAYER_PATH -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT \
    HOME="$work/home" VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" \
    BINE_MODS_CONFIG_DIR="$work/conf" BINE_TEST_LAYER=implicit \
    BINE_SHADER_FRAMES_SWAPCHAIN=last BINE_SHADER_MODS_LOG="$work/layer-backend.log" \
    BINE_UPSCALER_REACTIVE=1 \
    BINE_DUMMY_SPV="$work/spv/dummy_backend.spv" BINE_DUMMY_LOG="$work/dummy.log" \
    "$client" backend "$work/spv/scene.vert.spv" "$work/spv/scene.frag.spv" \
    "$work/spv/upscale.spv" "$work/spv/ui.vert.spv" "$work/spv/ui.frag.spv" "$work/spv/composite.spv" \
    > "$work/backend.out"
python3 - "$work/backend.out" "$work/dummy.log" "$work/assets" "$work/backend.jsonl" <<'PY'
import json, re, sys
out, log, assets, catalog = sys.argv[1:]
text = open(out).read()
match = re.search(r'backend motion_max=([0-9.]+) reactive_max=([0-9.]+) hud=(\w+)', text)
assert match, text
motion, reactive, hud = float(match.group(1)), float(match.group(2)), match.group(3)
pan = re.search(r'backend pan: motion_x_median=(-?[0-9.]+) expected=(-?[0-9.]+)', text)
assert pan, text
pan_motion, pan_expected = float(pan.group(1)), float(pan.group(2))
# ABI sign: motion = current - previous. A +x camera pan moves content to +x, so the background's
# motion is positive and close to the analytic value (an inverted camera_mv gives about -3 px).
assert pan_motion > 0.0, f'motion sign inverted: median {pan_motion}'
assert abs(pan_motion - pan_expected) < 0.35 * pan_expected, (pan_motion, pan_expected)
assert hud == 'ok', 'HUD altered in backend mode'
assert motion > 0.2, f'motion vectors did not reach the backend: {motion}'
assert reactive > 0.1, f'reactive mask did not reach the backend: {reactive}'
raw = open(log).read()
assert f'assets={assets}' in raw, raw
line = raw.strip().splitlines()[-1]
jitter = re.search(r'jitter=([-0-9.]+),([-0-9.]+)', line)
assert jitter and (float(jitter.group(1)) != 0.0 or float(jitter.group(2)) != 0.0), line
assert 'motion=' in line and 'motion=0' not in line, line
assert 'reactive=0' not in line, line
contracts = []
for entry in open(catalog):
    entry = entry.strip()
    if not entry:
        continue
    record = json.loads(entry)
    if record.get('type') == 'frame_contract':
        contracts.append(record)
split = [c for c in contracts if c.get('render_extent') == [320, 180]
         and c.get('display_extent') == [640, 360] and c.get('active_role') == 1]
assert split and all(c.get('jitter_quality') == 'estimated' for c in split), split
print(f'backend: motion {motion:.3f}, reactive {reactive:.3f}, pan motion {pan_motion:.3f} px '
      f'(expected {pan_expected:.3f}), assets and jitter OK')
PY
echo "upscaler: external backend ABI OK"

# 3. fallback: no depth channel -> the host skips the plugin, the native marker survives.
cat > "$work/conf/exe_test_upscaler_metaphor.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=upscaler
scenario=synthesized
upscaler_role=synthesized
camera_ubo=0:5:0
shader_frames=1:40
shader_catalog=$work/fallback.jsonl
CONF
env -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_LAYER_PATH -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT \
    HOME="$work/home" VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" \
    BINE_MODS_CONFIG_DIR="$work/conf" BINE_TEST_LAYER=implicit \
    BINE_SHADER_FRAMES_SWAPCHAIN=last BINE_SHADER_MODS_LOG="$work/layer-fallback.log" \
    "$client" fallback "$work/spv/scene.vert.spv" "$work/spv/scene.frag.spv" \
    "$work/spv/marker.spv" "$work/spv/ui.vert.spv" "$work/spv/ui.frag.spv" \
    "$work/spv/composite.spv" > "$work/fallback.out"
grep -q "fallback marker=7.000" "$work/fallback.out"
python3 - "$work/fallback.jsonl" <<'PY'
import json, sys
contracts = []
for entry in open(sys.argv[1]):
    entry = entry.strip()
    if not entry:
        continue
    record = json.loads(entry)
    if record.get('type') == 'frame_contract':
        contracts.append(record)
skipped = [c for c in contracts if c.get('plugin_status') == 'skipped_channels']
assert skipped, contracts
assert all('depth' not in c.get('channel_quality', {}) for c in skipped), skipped
print('fallback: missing depth -> skipped_channels, native marker 7.0 OK')
PY
echo "upscaler: fallback OK"

# 4. truncated v1 host ABI: older v1 host stopping at user_data (or upscaler_backend) must not OOB-read.
cat > "$work/test_truncated_host.cpp" <<'CPP'
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "bine/frame_plugin.h"

namespace {
PFN_vkVoidFunction VKAPI_CALL DummyGetInstanceProc(VkInstance, const char*) { return nullptr; }
PFN_vkVoidFunction VKAPI_CALL DummyGetDeviceProc(VkDevice, const char*) { return nullptr; }

void CheckBoundedInit(const BineFramePluginVtable* plugin, size_t size, const char* backend) {
    const long page_raw = ::sysconf(_SC_PAGESIZE);
    assert(page_raw > 0);
    const size_t page = static_cast<size_t>(page_raw);
    assert(size <= page);
    // Hardware guard page right after the truncated host struct catches any OOB read even inside
    // a non-ASan shared object, while ASan+UBSan checks the heap allocation too.
    void* region = ::mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(region != MAP_FAILED);
    auto* bytes = static_cast<unsigned char*>(region);
    assert(::mprotect(bytes + page, page, PROT_NONE) == 0);
    auto* guard_host = reinterpret_cast<BineFrameHostInfo*>(bytes + page - size);
    std::memset(guard_host, 0, size);
    guard_host->struct_size = static_cast<uint32_t>(size);
    guard_host->abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
    guard_host->device = reinterpret_cast<VkDevice>(0x1);
    guard_host->get_instance_proc_addr = DummyGetInstanceProc;
    guard_host->get_device_proc_addr = DummyGetDeviceProc;
    if (backend != nullptr) {
        std::memcpy(reinterpret_cast<unsigned char*>(guard_host) +
                        offsetof(BineFrameHostInfo, upscaler_backend),
                    &backend, sizeof(backend));
    }

    auto* heap_bytes = new unsigned char[size]();
    std::memcpy(heap_bytes, guard_host, size);
    void* ctx = nullptr;
    assert(plugin->init(guard_host, &ctx) == static_cast<int32_t>(VK_SUCCESS));
    plugin->shutdown(ctx);
    ctx = nullptr;
    assert(plugin->init(reinterpret_cast<const BineFrameHostInfo*>(heap_bytes), &ctx) ==
           static_cast<int32_t>(VK_SUCCESS));
    plugin->shutdown(ctx);
    delete[] heap_bytes;
    ::munmap(region, 2 * page);
}
} // namespace

int main(int argc, char** argv) {
    assert(argc == 2);
    void* lib = ::dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    assert(lib != nullptr);
    auto get = reinterpret_cast<BineFramePluginGetVtableFn>(
        reinterpret_cast<void (*)()>(::dlsym(lib, BINE_FRAME_PLUGIN_ENTRY_POINT)));
    assert(get != nullptr);
    const BineFramePluginVtable* plugin = get();
    assert(plugin != nullptr && plugin->init != nullptr && plugin->shutdown != nullptr);

    const size_t min_size = offsetof(BineFrameHostInfo, upscaler_backend);
    const size_t mid_size = offsetof(BineFrameHostInfo, upscaler_assets_dir);
    CheckBoundedInit(plugin, min_size, nullptr);
    CheckBoundedInit(plugin, mid_size, "/nonexistent/backend.so");
    ::dlclose(lib);
    std::printf("upscaler: truncated v1 host ABI ASan+UBSan OK\n");
    return 0;
}
CPP
nix-shell -p gcc vulkan-headers --run "
    g++ -std=c++20 -O1 -g -fsanitize=address,undefined -Wall -Wextra \
        -I'$here/../../../include' '$work/test_truncated_host.cpp' \
        -ldl -o '$work/test_truncated_host'"
ASAN_OPTIONS=detect_leaks=0 "$work/test_truncated_host" "$plugin"

# 5. native_aa: Metaphor 1920x1080 -> 1920x1080 explicit Native AA before HUD inside 2560x1080,
#    preserving viewport/scissor and HUD pixels bitwise while running 1:1 temporal backend.
mkdir -p "$work/ui_cat_dir"
cp "$work/spv/ui.frag.spv" "$work/ui_cat_dir/"
"$layer_dir/bine-shader-catalog" "$work/ui_cat.jsonl" "$work/ui_cat_dir" >/dev/null
ui_fs_hash=$(python3 -c "import json; print(next(json.loads(l)['hash'] for l in open('$work/ui_cat.jsonl') if l.strip() and 'hash' in l))")
: > "$work/native_aa.jsonl"
: > "$work/dummy_native_aa.log"
cat > "$work/conf/exe_test_upscaler_metaphor.conf" <<CONF
enabled=1
plugin=$plugin
plugin_mode=replace
intercept_roles=upscaler
scenario=synthesized
upscaler_role=synthesized
scale_mode=drs_viewport
render_scale=1.0
display_resolution=2560x1080
ui_fragment_shaders=$ui_fs_hash
camera_ubo=0:5:0
jitter_mode=projection_cpu
hints=skinning,cel_shading
shader_frames=1:40
shader_catalog=$work/native_aa.jsonl
upscaler_backend=$backend
fsr4_assets_dir=$work/assets
CONF
env -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamAppId -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_LAYER_PATH -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_FSR4_ASSETS_DIR -u BINE_CAMERA_UBO -u BINE_UPSCALER_ROLE -u BINE_UPSCALER_JITTER_MODE \
    -u BINE_UPSCALER_HINTS -u BINE_FRAME_SCENARIO_HINT \
    HOME="$work/home" VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" \
    BINE_MODS_CONFIG_DIR="$work/conf" BINE_TEST_LAYER=implicit \
    BINE_SHADER_FRAMES_SWAPCHAIN=last BINE_SHADER_MODS_LOG="$work/layer-native-aa.log" \
    BINE_UPSCALER_REACTIVE=1 \
    BINE_DUMMY_SPV="$work/spv/dummy_backend.spv" BINE_DUMMY_LOG="$work/dummy_native_aa.log" \
    "$client" native_aa "$work/spv/scene.vert.spv" "$work/spv/scene.frag.spv" \
    "$work/spv/upscale.spv" "$work/spv/ui.vert.spv" "$work/spv/ui.frag.spv" "$work/spv/composite.spv" \
    > "$work/native_aa.out"
cat "$work/native_aa.out"
python3 - "$work/native_aa.out" "$work/dummy_native_aa.log" "$work/native_aa.jsonl" <<'PY'
import json, re, sys
out, log, catalog = sys.argv[1:]
txt = open(out).read()
m = re.search(r'native_aa 1920x1080->1920x1080 in 2560x1080: motion_center=([0-9.]+) hud_scene=(\w+) hud_final=(\w+) bars=(\w+)', txt)
assert m, txt
assert float(m.group(1)) > 0.2, txt
assert m.group(2) == 'ok' and m.group(3) == 'ok' and m.group(4) == 'ok', txt

lines = [l.strip() for l in open(log) if l.strip()]
assert len(lines) == 3, f'expected exactly 1 PreUI dispatch per frame (3 total), got {len(lines)}: {lines}'
assert all('render=1920x1080 display=1920x1080' in l for l in lines), lines

contracts = [json.loads(l) for l in open(catalog) if l.strip() and '"frame_contract"' in l]
pre_ui = [c for c in contracts if c.get('drs_insertion') == 'before_ui_2d']
assert len(pre_ui) == 3, pre_ui
assert all(c.get('render_extent') == [1920, 1080] and c.get('display_extent') == [1920, 1080]
           and c.get('plugin_status') == 'executed' for c in pre_ui), pre_ui
print('upscaler: native_aa 1920x1080->1920x1080 before HUD in 2560x1080 OK')
PY

echo "test_upscaler_metaphor: OK"
