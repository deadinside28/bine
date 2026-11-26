#!/usr/bin/env bash
# test_layer_catalog.sh [LAYER_DIR]: runs a headless Vulkan client through the real layer and
# checks the pipeline/module lines BINE_SHADER_CATALOG writes. LAYER_DIR defaults to out/layers
# (bash layers/shader_mods/build.sh). Uses Mesa's lavapipe/whatever ICD nix-shell provides; no game.
set -euo pipefail
mkdir -p /tmp/opencode
here=$(cd "$(dirname "$0")" && pwd)
layer_dir=${1:-$here/../../out/layers}
if [[ ! -f $layer_dir/VkLayer_bine_shader_mods.json || ! -f $layer_dir/libbine_shader_mods.so ]]; then
    echo "no layer build in $layer_dir; run: bash layers/shader_mods/build.sh" >&2
    exit 2
fi
work=$(mktemp -d /tmp/opencode/bine-shader-layer-test.XXXXXX)
trap 'rm -rf "$work"' EXIT

commands=""
for shader in fullscreen.vert depth.frag gbuffer.frag blur.comp flat.frag; do
    commands+="glslangValidator -V -o '$work/$shader.spv' '$here/shaders/$shader' >/dev/null && "
done
nix-shell -p gcc glslang vulkan-headers vulkan-loader mesa --run "
    ${commands} \
    g++ -std=c++20 -O1 -Wall -Wextra -Wno-missing-field-initializers \
        '$here/test_layer_catalog.cpp' -lvulkan -o '$work/test_layer_catalog' && \
    VK_LAYER_PATH='$layer_dir' BINE_SHADER_CATALOG='$work/catalog.jsonl' \
        BINE_SHADER_FRAMES='1:1' BINE_SHADER_FRAMES_SWAPCHAIN='last' \
        '$work/test_layer_catalog' '$work/fullscreen.vert.spv' '$work/depth.frag.spv' \
        '$work/gbuffer.frag.spv' '$work/blur.comp.spv' '$work/flat.frag.spv' >/dev/null && \
    VK_LAYER_PATH='$layer_dir' BINE_SHADER_CATALOG='$work/catalog-off.jsonl' \
        '$work/test_layer_catalog' '$work/fullscreen.vert.spv' '$work/depth.frag.spv' \
        '$work/gbuffer.frag.spv' '$work/blur.comp.spv' '$work/flat.frag.spv' >/dev/null"
cat "$work/catalog.jsonl"
if grep -q '"type":"frame' "$work/catalog-off.jsonl"; then
    echo "FAIL: frame lines written with BINE_SHADER_FRAMES unset" >&2
    exit 1
fi
"$layer_dir/bine-shader-catalog" --summary "$work/catalog.jsonl" > "$work/summary.txt"
if ! grep -qF 'frame 1 pass 1/4' "$work/summary.txt" ||
    ! grep -qF 'frame 1 pass 3/4' "$work/summary.txt" ||
    ! grep -qF 'shadow 0.92' "$work/summary.txt" || ! grep -qF 'postfx 0.70' "$work/summary.txt"; then
    echo "FAIL: --summary did not merge frame lines with modules" >&2
    cat "$work/summary.txt" >&2
    exit 1
fi
if ! nix-shell -p python3 --run "python3 '$here/check_layer_catalog.py' '$work/catalog.jsonl'"; then
    echo "catalog kept for inspection: $work/catalog.jsonl" >&2
    trap - EXIT
    exit 1
fi
echo "test_layer_catalog: OK"
