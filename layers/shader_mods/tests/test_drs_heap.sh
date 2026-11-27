#!/usr/bin/env bash
# End-to-end test for VK_EXT_descriptor_heap hooks + DRS descriptor table in libbine_shader_mods.so.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../../../out/layers}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cp -r "$out/implicit" "$work/implicit"
mkdir -p "$work/conf"
DXVK_VK_INC=/home/deadinside/Games/dxvk-upstream/include/vulkan/include

nix-shell -p gcc glslang vulkan-loader vulkan-validation-layers --run "
    glslangValidator -V --target-env vulkan1.3 -o '$work/tri.vert.spv' '$here/heap_proto/tri.vert' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/plain.frag.spv' '$here/heap_proto/plain.frag' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/grad.frag.spv' '$here/shaders/drs_heap_grad.frag' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/consumer.frag.spv' '$here/shaders/drs_heap_consumer.frag' &&
    g++ -std=c++20 -O2 -Wall -Wextra -Wno-missing-field-initializers \
        -I'$DXVK_VK_INC' '$here/test_drs_heap.cpp' -lvulkan -o '$work/test_drs_heap' &&
    vvl_dir=\$(echo \"\$buildInputs\" | tr ' ' '\n' | grep 'vulkan-validation-layers' | head -1) &&
    vvl_layer_dir=\"\${vvl_dir}/share/vulkan/explicit_layer.d\" &&
    env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
        -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
        -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u BINE_DRS_HIDE_DESCRIPTOR_HEAP \
        HOME='$work/home' XDG_DATA_HOME='$work/data' \
        DISABLE_MANGOHUD=1 MANGOHUD=0 \
        VK_ADD_IMPLICIT_LAYER_PATH='$work/implicit' \
        VK_LAYER_PATH=\"\$vvl_layer_dir\" \
        VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
        BINE_FRAME_PIPELINE_PLUGIN='$out/libbine_upscaler.so' \
        BINE_SCALE_MODE=drs_viewport \
        BINE_RENDER_SCALE=0.5 \
        BINE_DRS_HEAP_LOG=1 \
        BINE_SHADER_MODS_LOG='$work/layer.log' \
        BINE_MODS_CONFIG_DIR='$work/conf' \
        '$work/test_drs_heap' '$work/tri.vert.spv' '$work/plain.frag.spv' '$work/grad.frag.spv' '$work/consumer.frag.spv' > '$work/app.out' 2> '$work/vvl.err' || {
            cat '$work/app.out' '$work/vvl.err'
            cat '$work/layer.log' || true
            exit 1
        }
"

cat "$work/app.out"
expected_hash=$(sed -n 's/^expected_hash=\(0x[0-9a-fA-F]*\)$/\1/p' "$work/app.out")
if [[ -z "$expected_hash" ]]; then
    echo "ERROR: expected_hash missing from app output"
    exit 1
fi

if grep -qiE "VUID-|Validation Error" "$work/app.out" "$work/vvl.err"; then
    echo "ERROR: Validation errors detected:"
    cat "$work/app.out" "$work/vvl.err"
    exit 1
fi

for pat in \
    "drs-heap: device=.* enabled" \
    "drs-heap write hash=${expected_hash}" \
    "drs-heap pre table update .*count=2" \
    "drs-heap post table update .*count=1" \
    "drs-heap pre table\[0\] hash=${expected_hash}" \
    "drs-heap pre table update .*count=0" \
    "reason=heap_unsupported"; do
    if ! grep -q "$pat" "$work/layer.log"; then
        echo "ERROR: pattern not found in layer.log: $pat"
        cat "$work/layer.log"
        exit 1
    fi
done
echo "test_drs_heap: PASS (0 VUID, hash=${expected_hash} recorded & synced)"
