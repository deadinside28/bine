#!/usr/bin/env bash
# End-to-end test for VK_EXT_descriptor_heap hooks + DRS descriptor table in libbine_shader_mods.so.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../../../out/layers}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cp -r "$out/implicit" "$work/implicit"
mkdir -p "$work/conf"
DXVK_VK_INC=${DXVK_UPSTREAM:-$HOME/Games/dxvk-upstream}/include/vulkan/include

nix-shell -p gcc glslang vulkan-loader vulkan-validation-layers --run "
    glslangValidator -V --target-env vulkan1.3 -o '$work/tri.vert.spv' '$here/heap_proto/tri.vert' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/plain.frag.spv' '$here/heap_proto/plain.frag' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/grad.frag.spv' '$here/shaders/drs_heap_grad.frag' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/consumer.frag.spv' '$here/shaders/drs_heap_consumer.frag' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/native_fs.frag.spv' '$here/shaders/drs_heap_native_fs.frag' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/ui_pattern.frag.spv' '$here/shaders/drs_heap_ui_pattern.frag' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/cam.vert.spv' '$here/shaders/drs_heap_cam.vert' &&
    glslangValidator -V --target-env vulkan1.3 -o '$work/mip.frag.spv' '$here/shaders/drs_heap_mip.frag' &&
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
    "drs-heap pre table update .*scale=\(0.5000,0.4986\)" \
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

mkdir "$work/native_catalog"
cp "$work/native_fs.frag.spv" "$work/native_catalog"
native_fs_hash=$("$out/bine-shader-catalog" "$work/native_catalog.jsonl" "$work/native_catalog" >/dev/null &&
    sed -n 's/.*"hash":"\([[:xdigit:]]\{16\}\)".*/\1/p' "$work/native_catalog.jsonl")
test -n "$native_fs_hash"
nix-shell -p vulkan-loader vulkan-validation-layers --run "
    vvl_dir=\$(echo \"\$buildInputs\" | tr ' ' '\n' | grep 'vulkan-validation-layers' | head -1) &&
    env -u BINE_SHADER_MODS -u BINE_DRS_UI_FRAGMENT_SHADERS \
        HOME='$work/home' XDG_DATA_HOME='$work/data' XDG_RUNTIME_DIR='$work/runtime' \
        DISABLE_MANGOHUD=1 MANGOHUD=0 VK_ADD_IMPLICIT_LAYER_PATH='$work/implicit' \
        VK_LAYER_PATH=\"\$vvl_dir/share/vulkan/explicit_layer.d\" \
        VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
        BINE_FRAME_PIPELINE_PLUGIN='$out/libbine_upscaler.so' \
        BINE_SCALE_MODE=drs_viewport BINE_RENDER_SCALE=0.5 \
        BINE_DRS_NATIVE_FS='$native_fs_hash' BINE_UPSCALER_DIAGNOSTICS=1 \
        BINE_SHADER_MODS_LOG='$work/native.log' BINE_MODS_CONFIG_DIR='$work/conf' \
        '$work/test_drs_heap' '$work/tri.vert.spv' '$work/plain.frag.spv' '$work/grad.frag.spv' \
        '$work/consumer.frag.spv' '$work/ui_pattern.frag.spv' '$work/cam.vert.spv' \
        --native-fs '$work/native_fs.frag.spv' > '$work/native.out' 2> '$work/native.err'
" || {
    cat "$work/native.out" "$work/native.err" "$work/native.log"
    exit 1
}
if grep -qiE 'VUID-|Validation Error' "$work/native.out" "$work/native.err"; then
    cat "$work/native.out" "$work/native.err"
    exit 1
fi
grep -F "drs_native_fs active fs=$native_fs_hash extent=1280x720" "$work/native.log"
grep -F "native_fs composite inside=" "$work/native.out"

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

# Verify stage 9c: (a) depth selection prefers geometry pass depth with most writes over later
# cleared depth, and (b) duplicate frames (0 depth writes) do not advance jitter and keep output stable.
mkdir -p "$work/cap_depth" "$work/cap_dup" "$work/cap_yflip" "$work/cap_trans"
nix-shell -p vulkan-loader vulkan-validation-layers python3 --run "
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
        BINE_UPSCALER_JITTER_MODE=projection \
        BINE_UPSCALER_DIAGNOSTICS=1 \
        BINE_FSR_CAPTURE_DIR='$work/cap_depth' \
        BINE_FSR_CAPTURE=1 \
        BINE_SHADER_MODS_LOG='$work/layer_depth.log' \
        BINE_MODS_CONFIG_DIR='$work/conf' \
        '$work/test_drs_heap' '$work/tri.vert.spv' '$work/plain.frag.spv' '$work/grad.frag.spv' '$work/consumer.frag.spv' '$work/ui_pattern.frag.spv' '$work/cam.vert.spv' --depth-select > '$work/app_depth.out' 2> '$work/vvl_depth.err' &&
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
        BINE_UPSCALER_JITTER_MODE=projection \
        BINE_UPSCALER_DIAGNOSTICS=1 \
        BINE_FSR_CAPTURE_DIR='$work/cap_dup' \
        BINE_FSR_CAPTURE=4 \
        BINE_SHADER_MODS_LOG='$work/layer_dup.log' \
        BINE_MODS_CONFIG_DIR='$work/conf' \
        '$work/test_drs_heap' '$work/tri.vert.spv' '$work/plain.frag.spv' '$work/grad.frag.spv' '$work/consumer.frag.spv' '$work/ui_pattern.frag.spv' '$work/cam.vert.spv' --dup-frames > '$work/app_dup.out' 2> '$work/vvl_dup.err' &&
    env -u VK_LAYER_PATH -u VK_ADD_LAYER_PATH -u VK_INSTANCE_LAYERS \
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
        BINE_UPSCALER_JITTER_MODE=projection \
        BINE_UPSCALER_DIAGNOSTICS=1 \
        BINE_FSR_CAPTURE_DIR='$work/cap_multi_cb' \
        BINE_FSR_CAPTURE=4 \
        BINE_SHADER_MODS_LOG='$work/layer_multi_cb.log' \
        BINE_MODS_CONFIG_DIR='$work/conf' \
        '$work/test_drs_heap' '$work/tri.vert.spv' '$work/plain.frag.spv' '$work/grad.frag.spv' '$work/consumer.frag.spv' '$work/ui_pattern.frag.spv' '$work/cam.vert.spv' --multi-cb-dup > '$work/app_multi_cb.out' 2> '$work/vvl_multi_cb.err' &&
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
        BINE_UPSCALER_JITTER_MODE=projection \
        BINE_FSR_CAPTURE_DIR='$work/cap_yflip' \
        BINE_FSR_CAPTURE=2 \
        BINE_SHADER_MODS_LOG='$work/layer_yflip.log' \
        BINE_MODS_CONFIG_DIR='$work/conf' \
        '$work/test_drs_heap' '$work/tri.vert.spv' '$work/plain.frag.spv' '$work/grad.frag.spv' '$work/consumer.frag.spv' '$work/ui_pattern.frag.spv' '$work/cam.vert.spv' --yflip-shadow > '$work/app_yflip.out' 2> '$work/vvl_yflip.err' &&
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
        BINE_UPSCALER_JITTER_MODE=projection \
        BINE_DRS_DIAG_INTERVAL=0 \
        BINE_FSR_CAPTURE_DIR='$work/cap_trans' \
        BINE_FSR_CAPTURE=2 \
        BINE_SHADER_MODS_LOG='$work/layer_trans.log' \
        BINE_MODS_CONFIG_DIR='$work/conf' \
        '$work/test_drs_heap' '$work/tri.vert.spv' '$work/plain.frag.spv' '$work/grad.frag.spv' '$work/consumer.frag.spv' '$work/ui_pattern.frag.spv' '$work/cam.vert.spv' --trans-nodiag > '$work/app_trans.out' 2> '$work/vvl_trans.err' &&
    python3 - '$work/cap_depth' '$work/cap_dup' '$work/cap_multi_cb' '$work/layer_depth.log' '$work/layer_dup.log' '$work/layer_multi_cb.log' <<'PY'
import glob, json, math, os, re, struct, sys

cap_depth, cap_dup, cap_mcb, log_depth, log_dup, log_mcb = sys.argv[1:7]

ld = open(log_depth).read()
assert 'fsr_depth_census' in ld and 'reason=most_depth_writes' in ld and '(w=4)' in ld, f'missing depth census in {ld}'
# Verify captured depth from --depth-select frame (last fsr_* dir) has real geometry depth (< 1.0), not all 1.0.
depth_dirs = sorted(glob.glob(f'{cap_depth}/fsr_*'))
assert depth_dirs, 'no depth capture dirs'
d_bytes = open(f'{depth_dirs[-1]}/depth.raw', 'rb').read()
d_floats = struct.unpack(f'<{len(d_bytes)//4}f', d_bytes)
non_one = sum(1 for v in d_floats if v < 0.999)
print(f'depth_select: non_one_pixels={non_one}/{len(d_floats)}')
assert non_one > 0, 'depth.raw is 1.0 everywhere; cleared dummy depth was selected!'

ldup = open(log_dup).read()
assert 'reason=duplicate_no_depth_writes' in ldup, f'missing duplicate_no_depth_writes in {ldup}'
dup_dirs = sorted(glob.glob(f'{cap_dup}/fsr_*'))
assert len(dup_dirs) == 4, f'expected 4 dup-sequence captures, got {len(dup_dirs)}: {dup_dirs}'
metas = [json.load(open(f'{d}/meta.json')) for d in dup_dirs]
jits = [m['vs_jitter_px'] for m in metas]
cjits = [m['contract_jitter_px'] for m in metas]
print(f'dup_frames: vs_jitters={jits}')
assert jits[1] != jits[0], f'expected f1 jitter != f0 jitter: {jits}'
assert jits[2] == jits[1], f'expected duplicate f2 jitter == f1 (no advance): {jits}'
assert cjits[2] == cjits[1], f'expected duplicate f2 contract_jitter == f1: {cjits}'
assert jits[3] != jits[1] and jits[3] != jits[0], f'expected f3 jitter to advance: {jits}'
dups = [m.get('duplicate') for m in metas]
assert dups == [False, False, True, False], f'expected duplicate flags [False, False, True, False], got {dups}'
vp_diff = max(abs(a - b) for a, b in zip(metas[2]['prev_view_proj'], metas[2]['current_vp']))
assert vp_diff < 1e-3, f'expected zero camera motion on duplicate frame, vp_diff={vp_diff}'

# Replay-like output stability metric between frame 1 and duplicate frame 2.
b1 = open(f'{dup_dirs[1]}/output.raw', 'rb').read()
b2 = open(f'{dup_dirs[2]}/output.raw', 'rb').read()
if metas[1]['output_plane']['format'] == 'R16G16B16A16_SFLOAT':
    n_half = len(b1) // 2
    o1 = struct.unpack(f'<{n_half}e', b1)
    o2 = struct.unpack(f'<{n_half}e', b2)
    sq = sum((a - b) * (a - b) for a, b in zip(o1[::16], o2[::16]))
    n_cnt = len(o1[::16])
else:
    sq = sum(((a - b) / 255.0) ** 2 for a, b in zip(b1[::16], b2[::16]))
    n_cnt = len(b1[::16])
rmse = math.sqrt(sq / max(1, n_cnt))
print(f'dup_frames: output_stability_rmse={rmse:.6f}')
assert rmse < 0.01, f'duplicate frame output drifted: rmse={rmse}'

mcb_dirs = sorted(glob.glob(f'{cap_mcb}/fsr_*'))
assert len(mcb_dirs) == 4, f'expected 4 multi-cb captures, got {len(mcb_dirs)}: {mcb_dirs}'
mcb_metas = [json.load(open(f'{d}/meta.json')) for d in mcb_dirs]
mcb_dups = [m.get('duplicate') for m in mcb_metas]
mcb_jits = [m['vs_jitter_px'] for m in mcb_metas]
print(f'multi_cb_dup: dups={mcb_dups} vs_jitters={mcb_jits}')
assert mcb_dups == [False, False, True, False], f'multi-cb duplicate flags mismatch: {mcb_dups}'
assert mcb_jits[1] != mcb_jits[0], f'multi-cb f1 jitter did not advance: {mcb_jits}'
assert mcb_jits[2] == mcb_jits[1], f'multi-cb f2 duplicate jitter did not freeze: {mcb_jits}'
assert mcb_jits[3] != mcb_jits[1] and mcb_jits[3] != mcb_jits[0], f'multi-cb f3 jitter did not advance: {mcb_jits}'
lmcb = open(log_mcb).read()
assert 'reason=duplicate_no_depth_writes' in lmcb, f'missing duplicate_no_depth_writes in {lmcb}'
dup_counts = [int(x) for x in re.findall(r'dup=(\d+)', lmcb)]
print(f'multi_cb_dup: diag dup={dup_counts}')
assert dup_counts and dup_counts[0] == 0, f'expected initial multi-CB presented-frame dup=0, got {dup_counts}'

yflip_dirs = sorted(glob.glob(f'{os.path.dirname(cap_depth)}/cap_yflip/fsr_*'))
assert yflip_dirs, 'P0.2 FAIL: no cap_yflip capture dirs'
ym = json.load(open(f'{yflip_dirs[-1]}/meta.json'))
assert ym.get('y_flipped') is True, f'P0.2 FAIL: y_flipped not True: {ym}'
print(f'P0.2 yflip_shadow OK: y_flipped={ym[\"y_flipped\"]} vs_jitter_ndc={ym[\"vs_jitter_ndc\"]}')

trans_dirs = sorted(glob.glob(f'{os.path.dirname(cap_depth)}/cap_trans/fsr_*'))
assert trans_dirs, 'P1.2 FAIL: no cap_trans capture dirs'
tm = json.load(open(f'{trans_dirs[-1]}/meta.json'))
assert os.path.exists(f'{trans_dirs[-1]}/transparency.raw'), f'P1.2 FAIL: transparency.raw missing with BINE_DRS_DIAG_INTERVAL=0: {tm}'
print(f'P1.2 trans_nodiag OK: transparency.raw present with BINE_DRS_DIAG_INTERVAL=0')
PY
"
if grep -qiE "VUID-|Validation Error" "$work/app_depth.out" "$work/vvl_depth.err" "$work/app_dup.out" "$work/vvl_dup.err" "$work/app_multi_cb.out" "$work/vvl_multi_cb.err"; then
    echo "ERROR: Validation errors detected in depth-select/dup-frames runs:"
    head -30 "$work/app_depth.out" "$work/vvl_depth.err" "$work/app_dup.out" "$work/vvl_dup.err" "$work/app_multi_cb.out" "$work/vvl_multi_cb.err"
    exit 1
fi

# Verify DRS scene mip-LOD bias (on + live preset switch 0.5->0.33, off, extra=-1.0) with 0 VUID.
touch "$work/mip.ctl"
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
        BINE_OVERLAY=1 \
        BINE_OVERLAY_CTL='$work/mip.ctl' \
        BINE_DRS_HEAP_LOG=1 \
        BINE_UPSCALER_DIAGNOSTICS=1 \
        BINE_SHADER_MODS_LOG='$work/layer_mip_on.log' \
        BINE_MODS_CONFIG_DIR='$work/conf' \
        '$work/test_drs_heap' '$work/tri.vert.spv' '$work/plain.frag.spv' '$work/grad.frag.spv' '$work/consumer.frag.spv' '$work/ui_pattern.frag.spv' '$work/cam.vert.spv' --mip-bias '$work/mip.frag.spv' > '$work/app_mip_on.out' 2> '$work/vvl_mip_on.err' || { cat '$work/app_mip_on.out' '$work/vvl_mip_on.err'; tail -n 40 '$work/layer_mip_on.log'; exit 1; } &&
    env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
        -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
        -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u BINE_DRS_HIDE_DESCRIPTOR_HEAP \
        -u BINE_OVERLAY_CTL \
        HOME='$work/home' XDG_DATA_HOME='$work/data' XDG_RUNTIME_DIR='$work/runtime' \
        DISABLE_MANGOHUD=1 MANGOHUD=0 \
        VK_ADD_IMPLICIT_LAYER_PATH='$work/implicit' \
        VK_LAYER_PATH=\"\$vvl_layer_dir\" \
        VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
        BINE_FRAME_PIPELINE_PLUGIN='$out/libbine_upscaler.so' \
        BINE_SCALE_MODE=drs_viewport \
        BINE_RENDER_SCALE=0.5 \
        BINE_DRS_MIP_BIAS=off \
        BINE_SHADER_MODS_LOG='$work/layer_mip_off.log' \
        BINE_MODS_CONFIG_DIR='$work/conf' \
        '$work/test_drs_heap' '$work/tri.vert.spv' '$work/plain.frag.spv' '$work/grad.frag.spv' '$work/consumer.frag.spv' '$work/ui_pattern.frag.spv' '$work/cam.vert.spv' --mip-bias '$work/mip.frag.spv' > '$work/app_mip_off.out' 2> '$work/vvl_mip_off.err' || { cat '$work/app_mip_off.out' '$work/vvl_mip_off.err'; exit 1; } &&
    env -u ENABLE_VK_LAYER_VALVE_steam_fossilize_1 \
        -u BINE_SHADER_MODS_LAYER -u BINE_FRAME_PIPELINE_PLUGIN -u BINE_SHADER_CATALOG \
        -u BINE_SHADER_FRAMES -u BINE_SHADER_MODS -u BINE_DRS_HIDE_DESCRIPTOR_HEAP \
        -u BINE_OVERLAY_CTL \
        HOME='$work/home' XDG_DATA_HOME='$work/data' XDG_RUNTIME_DIR='$work/runtime' \
        DISABLE_MANGOHUD=1 MANGOHUD=0 \
        VK_ADD_IMPLICIT_LAYER_PATH='$work/implicit' \
        VK_LAYER_PATH=\"\$vvl_layer_dir\" \
        VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
        BINE_FRAME_PIPELINE_PLUGIN='$out/libbine_upscaler.so' \
        BINE_SCALE_MODE=drs_viewport \
        BINE_RENDER_SCALE=0.5 \
        BINE_DRS_MIP_BIAS=on \
        BINE_DRS_MIP_BIAS_EXTRA=-1.0 \
        BINE_SHADER_MODS_LOG='$work/layer_mip_extra.log' \
        BINE_MODS_CONFIG_DIR='$work/conf' \
        '$work/test_drs_heap' '$work/tri.vert.spv' '$work/plain.frag.spv' '$work/grad.frag.spv' '$work/consumer.frag.spv' '$work/ui_pattern.frag.spv' '$work/cam.vert.spv' --mip-bias '$work/mip.frag.spv' > '$work/app_mip_extra.out' 2> '$work/vvl_mip_extra.err' || { cat '$work/app_mip_extra.out' '$work/vvl_mip_extra.err'; exit 1; }
"
cat "$work/app_mip_on.out" "$work/app_mip_off.out" "$work/app_mip_extra.out"
grep -qE "mip_bias frame1: scene=\(0,255,0\)" "$work/app_mip_on.out"
grep -qE "mip_bias preset_0\.33: scene=\(2(20|55),0,0\)" "$work/app_mip_on.out"
grep -qE "mip_bias frame1: scene=\(0,0,255\)" "$work/app_mip_off.out"
grep -qE "mip_bias frame1: scene=\(2(20|55),0,0\)" "$work/app_mip_extra.out"
if grep -qiE "VUID-|Validation Error" "$work/vvl_mip_on.err" "$work/vvl_mip_off.err" "$work/vvl_mip_extra.err"; then
    echo "ERROR: Validation errors detected in mip-bias runs:"
    cat "$work/vvl_mip_on.err" "$work/vvl_mip_off.err" "$work/vvl_mip_extra.err"
    exit 1
fi
# Verify preset transitions 0.50 -> 0.33 -> 1.00 (Native AA) -> Insert toggle -> 0.50 on
# Metaphor 1920x1080 inside 2560x1080 with history reset & 8-phase Halton (0 VUID).
rm -f "$work/runtime/bine/skip_fs"
mkdir -p "$work/cap_preset_naa"
echo "render_scale=0.5" > "$work/preset_naa.ctl"
nix-shell -p vulkan-loader vulkan-validation-layers python3 --run "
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
        BINE_UPSCALER_BACKEND=fsr3 \
        BINE_SCALE_MODE=drs_viewport \
        BINE_RENDER_SCALE=0.5 \
        BINE_UPSCALER_JITTER_MODE=projection \
        BINE_DRS_UI_FRAGMENT_SHADERS='$ui_fs_hash' \
        BINE_OVERLAY=1 \
        BINE_OVERLAY_CTL='$work/preset_naa.ctl' \
        BINE_SHADER_CATALOG='$work/preset_naa.jsonl' \
        BINE_SHADER_FRAMES=1:64 \
        BINE_FSR_CAPTURE_DIR='$work/cap_preset_naa' \
        BINE_FSR_CAPTURE=32 \
        BINE_SHADER_MODS_LOG='$work/layer_preset_naa.log' \
        BINE_MODS_CONFIG_DIR='$work/conf' \
        '$work/test_drs_heap' '$work/tri.vert.spv' '$work/plain.frag.spv' '$work/grad.frag.spv' \
        '$work/consumer.frag.spv' '$work/ui_pattern.frag.spv' '$work/cam.vert.spv' \
        --preset-switch-native-aa > '$work/app_preset_naa.out' 2> '$work/vvl_preset_naa.err' || {
            cat '$work/app_preset_naa.out' '$work/vvl_preset_naa.err'
            tail -n 60 '$work/layer_preset_naa.log' || true
            exit 1
        }
"
if grep -qiE "VUID-|Validation Error" "$work/app_preset_naa.out" "$work/vvl_preset_naa.err"; then
    echo "ERROR: Validation errors in --preset-switch-native-aa:"
    cat "$work/app_preset_naa.out" "$work/vvl_preset_naa.err"
    exit 1
fi
grep -q "preset_switch_native_aa OK" "$work/app_preset_naa.out"
python3 - "$work/cap_preset_naa" "$work/preset_naa.jsonl" <<'PY'
import glob, json, os, sys

dirs = sorted(glob.glob(os.path.join(sys.argv[1], 'fsr_*')))
metas = [json.load(open(os.path.join(d, 'meta.json'))) for d in dirs]
m_1080 = [m for m in metas if m['display_width'] == 1920 and m['display_height'] == 1080]
assert len(m_1080) >= 15, f'expected >=15 Metaphor 1920x1080 captures, got {len(m_1080)}'
ext_seq = [(m['render_width'], m['render_height']) for m in m_1080]
# Frame 0 & 1 must BOTH stay 960x540 (mid-pass ctl write on frame 1 applies on frame 2!).
assert ext_seq[0] == (960, 540) and ext_seq[1] == (960, 540), f'SceneSnapshot mutated mid-pass: {ext_seq[:4]}'
assert (634, 356) in ext_seq, f'missing 0.33 preset (634x356): {ext_seq}'
assert (1920, 1080) in ext_seq, f'missing 1.00 Native AA (1920x1080): {ext_seq}'
assert ext_seq[-1] == (960, 540), f'missing return to 0.50 (960x540): {ext_seq}'

# Check history reset on every preset change and NO reset on mere Insert open/close at 1.00.
for i in range(1, len(m_1080)):
    prev_e = (m_1080[i - 1]['render_width'], m_1080[i - 1]['render_height'])
    cur_e = (m_1080[i]['render_width'], m_1080[i]['render_height'])
    if cur_e != prev_e:
        assert m_1080[i].get('reset') in (True, 1), f'missing history reset on transition {prev_e}->{cur_e}: {m_1080[i]}'

naa = [m for m in m_1080 if m['render_width'] == 1920 and m['render_height'] == 1080]
assert len(naa) >= 11, f'expected >=11 Native AA frames (9 + 2 overlay toggle), got {len(naa)}'
# Halton phase length at 1.00 is 8 -> frame 0 and frame 8 of Native AA share identical Halton jitter.
j0, j8 = naa[0]['fsr_jitter_offset'], naa[8]['fsr_jitter_offset']
assert abs(j0[0] - j8[0]) < 1e-4 and abs(j0[1] - j8[1]) < 1e-4, f'Native AA Halton period != 8: {j0} vs {j8}'
# Overlay open/close frames (indices 9 and 10) must NOT trigger reset.
assert not naa[9].get('reset') and not naa[10].get('reset'), f'Insert toggle caused spurious reset: {naa[9:11]}'
print(f'preset_switch_native_aa verify OK: seq_len={len(m_1080)} naa_len={len(naa)} j0={j0}')
PY

echo "test_drs_heap: PASS (0 VUID, hash=${expected_hash} recorded & synced, ui_split fs=${ui_fs_hash} & skip_fs OK, depth_select & dup_frames & mip_bias & preset_switch_native_aa OK)"
