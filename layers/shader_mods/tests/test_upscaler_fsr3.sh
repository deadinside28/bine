#!/usr/bin/env bash
# test_upscaler_fsr3.sh [LAYER_DIR]: runs the focused FSR 3.1.4 backend test
# with Vulkan validation layers enabled (0 VUID).
set -euo pipefail
mkdir -p /tmp/opencode
here=$(cd "$(dirname "$0")" && pwd)
layer_dir=${1:-$here/../../out/layers}
layer_dir=$(cd "$layer_dir" 2>/dev/null && pwd) || layer_dir=${1:-$here/../../out/layers}
if [[ ! -f $layer_dir/libbine_upscaler.so || ! -f $layer_dir/libbine_upscaler_fsr3.so ]]; then
    echo "no upscaler/fsr3 build in $layer_dir; run: bash layers/shader_mods/build.sh" >&2
    exit 2
fi
work=$(mktemp -d /tmp/opencode/bine-fsr3.XXXXXX)
trap 'rm -rf "$work"' EXIT
bin="$work/test_upscaler_fsr3"

nix-shell -p gcc vulkan-headers vulkan-loader vulkan-validation-layers --run "
    g++ -std=c++20 -O2 -Wall -Wextra -I'$here/../../../include' \
        '$here/test_upscaler_fsr3.cpp' -lvulkan -ldl -o '$bin' &&
    VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation '$bin' '$layer_dir/libbine_upscaler.so' 2>&1 | tee '$work/run.log'
"
if grep -qE 'Validation Error:|VUID-' "$work/run.log"; then
    echo "FAIL: Vulkan validation errors detected" >&2
    exit 1
fi
echo "test_upscaler_fsr3: 0 VUID OK"
