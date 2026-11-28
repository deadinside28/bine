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
    glslangValidator -V --target-env vulkan1.3 -o '$work/ui_pattern.frag.spv' '$here/shaders/drs_heap_ui_pattern.frag' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/cam.vert.spv' '$here/shaders/drs_heap_cam.vert' &&
    g++ -std=c++20 -O2 -Wall -Wextra -Wno-missing-field-initializers \
        -I'$DXVK_VK_INC' '$here/test_drs_heap.cpp' -lvulkan -o '$work/test_drs_heap' &&
    vvl_dir=\$(echo \"\$buildInputs\" | tr ' ' '\n' | grep 'vulkan-validation-layers' | head -1) &&
    vvl_layer_dir=\"\${vvl_dir}/share/vulkan/explicit_layer.d\" &&
    mkdir -p '$work/runtime/bine' &&
    env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
        -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
        -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u BINE_DRS_HIDE_DESCRIPTOR_HEAP \
        -u BINE_DRS_UI_FRAGMENT_SHADERS \
        HOME='$work/home' XDG_DATA_HOME='$work/data' XDG_RUNTIME_DIR='$work/runtime' \
        DISABLE_MANGOHUD=1 MANGOHUD=0 \
        VK_ADD_IMPLICIT_LAYER_PATH='$work/implicit' \
        VK_LAYER_PATH=\"\$vvl_layer_dir\" \
        VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
        BINE_FRAME_PIPELINE_PLUGIN='$out/libbine_upscaler.so' \
        BINE_SCALE_MODE=drs_viewport \
        BINE_RENDER_SCALE=0.5 \
        BINE_DRS_HEAP_LOG=1 \
        BINE_UPSCALER_DIAGNOSTICS=1 \
        BINE_TEST_TRACE_DUMP_PATH='$work/runtime/bine/trace_dump' \
        BINE_SHADER_MODS_LOG='$work/layer.log' \
        BINE_MODS_CONFIG_DIR='$work/conf' \
        '$work/test_drs_heap' '$work/tri.vert.spv' '$work/plain.frag.spv' '$work/grad.frag.spv' '$work/consumer.frag.spv' '$work/ui_pattern.frag.spv' '$work/cam.vert.spv' > '$work/app.out' 2> '$work/vvl.err' || {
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
    "diag .*cam=(estimated|exact) spatial=0" \
    "reason=heap_unsupported"; do
    if ! grep -qE "$pat" "$work/layer.log"; then
        echo "ERROR: pattern not found in layer.log: $pat"
        cat "$work/layer.log"
        exit 1
    fi
done

# Also verify HEAP_WITH_PUSH_INDEX CBV camera UBO discovery (the DXVK path) + cbv_census.
touch "$work/runtime/bine/cbv_census"
nix-shell -p vulkan-loader vulkan-validation-layers --run "
    vvl_dir=\$(echo \"\$buildInputs\" | tr ' ' '\n' | grep 'vulkan-validation-layers' | head -1) &&
    vvl_layer_dir=\"\${vvl_dir}/share/vulkan/explicit_layer.d\" &&
    env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
        -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
        -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u BINE_DRS_HIDE_DESCRIPTOR_HEAP \
        -u BINE_DRS_UI_FRAGMENT_SHADERS \
        HOME='$work/home' XDG_DATA_HOME='$work/data' XDG_RUNTIME_DIR='$work/runtime' \
        DISABLE_MANGOHUD=1 MANGOHUD=0 \
        VK_ADD_IMPLICIT_LAYER_PATH='$work/implicit' \
        VK_LAYER_PATH=\"\$vvl_layer_dir\" \
        VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
        BINE_FRAME_PIPELINE_PLUGIN='$out/libbine_upscaler.so' \
        BINE_SCALE_MODE=drs_viewport \
        BINE_RENDER_SCALE=0.5 \
        BINE_DRS_HEAP_LOG=1 \
        BINE_UPSCALER_DIAGNOSTICS=1 \
        BINE_SHADER_MODS_LOG='$work/layer_heap_cbv.log' \
        BINE_MODS_CONFIG_DIR='$work/conf' \
        '$work/test_drs_heap' '$work/tri.vert.spv' '$work/plain.frag.spv' '$work/grad.frag.spv' '$work/consumer.frag.spv' '$work/ui_pattern.frag.spv' '$work/cam.vert.spv' --heap-cbv > '$work/app_heap_cbv.out' 2> '$work/vvl_heap_cbv.err' || {
            cat '$work/app_heap_cbv.out' '$work/vvl_heap_cbv.err'
            cat '$work/layer_heap_cbv.log' || true
            exit 1
        }
"
if grep -qiE "VUID-|Validation Error" "$work/app_heap_cbv.out" "$work/vvl_heap_cbv.err"; then
    echo "ERROR: Validation errors detected in --heap-cbv run:"
    cat "$work/app_heap_cbv.out" "$work/vvl_heap_cbv.err"
    exit 1
fi
if ! grep -qE "diag .*cam=(estimated|exact) spatial=0" "$work/layer_heap_cbv.log"; then
    echo "ERROR: HEAP_WITH_PUSH_INDEX camera UBO not discovered (expected cam=estimated|exact spatial=0):"
    cat "$work/layer_heap_cbv.log"
    exit 1
fi
if [[ -e "$work/runtime/bine/cbv_census" ]]; then
    echo "ERROR: cbv_census trigger file was not deleted after use"
    exit 1
fi
census_file=$(ls "$work"/cbv_census_*.txt 2>/dev/null | head -1 || true)
if [[ -z "$census_file" || ! -f "$census_file" ]]; then
    echo "ERROR: cbv_census output file not created next to layer_heap_cbv.log"
    cat "$work/layer_heap_cbv.log"
    exit 1
fi
for cpat in \
    "summary: P_slices=1 VP_slices=1 .*invVP_slices=1" \
    "\+0x0040 col P" \
    "\+0x0080 col VP" \
    "\+0x00c0 col invVP"; do
    if ! grep -qE "$cpat" "$census_file"; then
        echo "ERROR: cbv_census pattern not found ($cpat) in $census_file:"
        cat "$census_file"
        exit 1
    fi
done

# Verify PASS_END fs=<hex>:<n> histogram and extract the UI pattern fs hash.
pass_end_line=$(grep "PASS_END .*draws=3 .*pipes=2" "$work/layer.log" | tail -1 || true)
if [[ -z "$pass_end_line" ]]; then
    echo "ERROR: PASS_END for Frame 2b (draws=3 pipes=2) not found in layer.log"
    cat "$work/layer.log"
    exit 1
fi
ui_fs_hash=$(echo "$pass_end_line" | grep -oE 'fs=[0-9a-fA-F]+:1' | tail -1 | sed 's/^fs=//;s/:1$//' || true)
if [[ -z "$ui_fs_hash" ]]; then
    echo "ERROR: fs=<hex>:1 not found in PASS_END line: $pass_end_line"
    exit 1
fi
# Both shaders in Frame 5 have 1 draw; ui_pattern_pipe is the 2nd distinct fs in PASS_END.
# Also verify with BINE_DRS_UI_FRAGMENT_SHADERS=<ui_fs_hash> and with skip_fs.
nix-shell -p vulkan-loader vulkan-validation-layers --run "
    vvl_dir=\$(echo \"\$buildInputs\" | tr ' ' '\n' | grep 'vulkan-validation-layers' | head -1) &&
    vvl_layer_dir=\"\${vvl_dir}/share/vulkan/explicit_layer.d\" &&
    env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
        -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
        -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u BINE_DRS_HIDE_DESCRIPTOR_HEAP \
        HOME='$work/home' XDG_DATA_HOME='$work/data' XDG_RUNTIME_DIR='$work/runtime' \
        DISABLE_MANGOHUD=1 MANGOHUD=0 \
        VK_ADD_IMPLICIT_LAYER_PATH='$work/implicit' \
        VK_LAYER_PATH=\"\$vvl_layer_dir\" \
        VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
        BINE_FRAME_PIPELINE_PLUGIN='$out/libbine_upscaler.so' \
        BINE_SCALE_MODE=drs_viewport \
        BINE_RENDER_SCALE=0.5 \
        BINE_DRS_UI_FRAGMENT_SHADERS='$ui_fs_hash' \
        BINE_SHADER_MODS_LOG='$work/layer_split.log' \
        BINE_MODS_CONFIG_DIR='$work/conf' \
        '$work/test_drs_heap' '$work/tri.vert.spv' '$work/plain.frag.spv' '$work/grad.frag.spv' '$work/consumer.frag.spv' '$work/ui_pattern.frag.spv' > '$work/app_split.out' 2> '$work/vvl_split.err' &&
    echo '$ui_fs_hash' > '$work/runtime/bine/skip_fs' &&
    env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
        -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
        -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u BINE_DRS_HIDE_DESCRIPTOR_HEAP \
        -u BINE_DRS_UI_FRAGMENT_SHADERS \
        HOME='$work/home' XDG_DATA_HOME='$work/data' XDG_RUNTIME_DIR='$work/runtime' \
        DISABLE_MANGOHUD=1 MANGOHUD=0 \
        VK_ADD_IMPLICIT_LAYER_PATH='$work/implicit' \
        VK_LAYER_PATH=\"\$vvl_layer_dir\" \
        VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
        BINE_FRAME_PIPELINE_PLUGIN='$out/libbine_upscaler.so' \
        BINE_SCALE_MODE=drs_viewport \
        BINE_RENDER_SCALE=0.5 \
        BINE_TEST_EXPECT_SKIP_FS=1 \
        BINE_SHADER_MODS_LOG='$work/layer_skip.log' \
        BINE_MODS_CONFIG_DIR='$work/conf' \
        '$work/test_drs_heap' '$work/tri.vert.spv' '$work/plain.frag.spv' '$work/grad.frag.spv' '$work/consumer.frag.spv' '$work/ui_pattern.frag.spv' > '$work/app_skip.out' 2> '$work/vvl_skip.err' || {
            echo '--- app_split.out ---'; cat '$work/app_split.out' || true
            echo '--- vvl_split.err ---'; cat '$work/vvl_split.err' || true
            echo '--- app_skip.out ---'; cat '$work/app_skip.out' || true
            echo '--- vvl_skip.err ---'; cat '$work/vvl_skip.err' || true
            exit 1
        }
"
if grep -qiE "VUID-|Validation Error" "$work/app_split.out" "$work/vvl_split.err" "$work/app_skip.out" "$work/vvl_skip.err"; then
    echo "ERROR: Validation errors detected in split/skip_fs runs:"
    cat "$work/vvl_split.err" "$work/vvl_skip.err"
    exit 1
fi
if ! grep -q "UI split skipped (offscreen target" "$work/layer_split.log"; then
    echo "ERROR: expected 'UI split skipped (offscreen target' in layer_split.log"
    cat "$work/layer_split.log"
    exit 1
fi
echo "test_drs_heap: PASS (0 VUID, hash=${expected_hash} recorded & synced, ui_split fs=${ui_fs_hash} & skip_fs OK)"
