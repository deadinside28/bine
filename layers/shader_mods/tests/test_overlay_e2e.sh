#!/usr/bin/env bash
# test_overlay_e2e.sh [LAYER_DIR]: headless E2E for the Insert menu through the real Vulkan loader
# and VK_LAYER_KHRONOS_validation (Mesa llvmpipe, no game).
#
#   1. menu closed, sharpness 0 -> presented image is byte-identical to the client's pattern;
#   2. control file `open` -> the menu panel is drawn, pixels outside its margin stay identical;
#   3. `preset=quality|performance` -> overlay.status changes render_scale to 0.67 / 0.50 live;
#   4. `close`, `sharpness=1.00` -> the RCAS-like pass changes checkerboard-edge pixels.
# Any VUID in stdout/stderr/layer log fails the test.
set -euo pipefail
mkdir -p /tmp/opencode
here=$(cd "$(dirname "$0")" && pwd)
layer_dir=${1:-$here/../../out/layers}
if [[ ! -f $layer_dir/libbine_shader_mods.so ||
      ! -f $layer_dir/implicit/VkLayer_bine_implicit.json ]]; then
    echo "no layer build in $layer_dir; run: bash layers/shader_mods/build.sh" >&2
    exit 2
fi
work=$(mktemp -d /tmp/opencode/bine-overlay-e2e.XXXXXX)
trap 'if [[ ${KEEP_WORK:-0} = 1 ]]; then echo WORKDIR=$work; else rm -rf "$work"; fi' EXIT
mkdir -p "$work/home" "$work/run" "$work/conf" "$work/implicit"
cp "$layer_dir/implicit/VkLayer_bine_implicit.json" "$work/implicit/"
client="$work/test_overlay_e2e"

cat > "$work/conf/steam_777001.conf" <<CONF
enabled=1
overlay=1
overlay_key=Insert
sharpness=0.0
CONF
printf 'close\n' > "$work/overlay.ctl"

nix-shell -p gcc vulkan-headers vulkan-loader --run "
    g++ -std=c++20 -O1 -g -Wall -Wextra -Werror '$here/test_overlay_e2e.cpp' \
        -lvulkan -o '$client'"

vvl_dir=$(nix-shell -p python3 vulkan-validation-layers --run 'python3 -c "
import os, pathlib
for p in os.environ.get(\"XDG_DATA_DIRS\", \"\").split(\":\") + os.environ.get(\"buildInputs\", \"\").split():
    for rel in (\"share/vulkan/explicit_layer.d\", \"vulkan/explicit_layer.d\"):
        cand = pathlib.Path(p) / rel
        if (cand / \"VkLayer_khronos_validation.json\").is_file():
            print(cand)
            raise SystemExit
"')
if [[ -z $vvl_dir || ! -f $vvl_dir/VkLayer_khronos_validation.json ]]; then
    echo "VK_LAYER_KHRONOS_validation manifest not found" >&2
    exit 2
fi

set +e
env -u DISPLAY -u WAYLAND_DISPLAY -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
    -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
    -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u SteamGameId \
    -u XDG_CONFIG_HOME -u DISABLE_BINE_MODS -u BINE_SHADER_MODS_LAYER_DISABLE \
    -u VK_INSTANCE_LAYERS -u VK_LOADER_DEBUG -u BINE_UPSCALER_BACKEND \
    -u BINE_SCALE_MODE -u BINE_RENDER_SCALE -u BINE_SHARPNESS -u BINE_OVERLAY \
    -u BINE_OVERLAY_KEY -u BINE_OVERLAY_UPSCALER -u BINE_OVERLAY_FALLBACK_KEYS \
    HOME="$work/home" XDG_RUNTIME_DIR="$work/run" SteamAppId=777001 \
    DISABLE_MANGOHUD=1 MANGOHUD=0 \
    VK_ADD_IMPLICIT_LAYER_PATH="$work/implicit" VK_LAYER_PATH="$vvl_dir" \
    BINE_ENABLE_VALIDATION=1 \
    BINE_MODS_CONFIG_DIR="$work/conf" \
    BINE_OVERLAY_CTL="$work/overlay.ctl" BINE_OVERLAY_STATUS="$work/overlay.status" \
    BINE_SHADER_MODS_LOG="$work/layer.log" \
    "$client" > "$work/client.out" 2> "$work/client.err"
rc=$?
set -e
cat "$work/client.out"
cat "$work/client.err" >&2

check_no_vuid() {
    local log_file=$1
    local label=$2
    if [[ -f $log_file ]] && grep -E "VUID-|Validation Error:|UNASSIGNED-CoreValidation" \
        "$log_file" >&2; then
        echo "test_overlay_e2e: validation layer reported VUID error(s) in $label" >&2
        exit 1
    fi
}
check_no_vuid "$work/client.out" "stdout"
check_no_vuid "$work/client.err" "stderr"
check_no_vuid "$work/layer.log" "layer log"

if [[ $rc -ne 0 ]]; then
    echo "test_overlay_e2e: client failed (rc=$rc); see $work (KEEP_WORK=1 to keep)" >&2
    exit 1
fi
if [[ ! -s $work/overlay.status ]]; then
    echo "test_overlay_e2e: overlay.status was not written" >&2
    exit 1
fi
grep -q "open=0" "$work/overlay.status"
grep -q "sharpness=1.00" "$work/overlay.status"
grep -q "render_scale=0.50" "$work/overlay.status"
if grep -q "menu unavailable\|overlay: device functions unavailable\|overlay: resource creation failed" \
    "$work/layer.log" 2>/dev/null; then
    echo "test_overlay_e2e: the layer reported an unavailable overlay" >&2
    grep "menu unavailable\|overlay:" "$work/layer.log" >&2
    exit 1
fi
echo "test_overlay_e2e: OK (0 VUID, no-op frame, menu, presets, sharpness)"
