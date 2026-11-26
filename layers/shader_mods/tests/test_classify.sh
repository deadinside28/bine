#!/usr/bin/env bash
# test_classify.sh [BINE_SHADER_CATALOG]: compiles the small shaders in shaders/ (glslangValidator
# from nix-shell), runs the offline tool and checks that stages, features and roles come out as
# expected. Build the tool first: bash layers/shader_mods/build.sh.
set -euo pipefail
mkdir -p /tmp/opencode
here=$(cd "$(dirname "$0")" && pwd)
catalog=${1:-$here/../../out/layers/bine-shader-catalog}
if [[ -d $catalog ]]; then
    catalog=$catalog/bine-shader-catalog
fi
if [[ ! -x $catalog ]]; then
    echo "no $catalog; build it with: bash layers/shader_mods/build.sh" >&2
    exit 2
fi
work=$(mktemp -d /tmp/opencode/bine-shader-classify-test.XXXXXX)
trap 'rm -rf "$work"' EXIT

commands=""
for shader in "$here"/shaders/*.vert "$here"/shaders/*.frag "$here"/shaders/*.comp "$here"/shaders/*.rgen; do
    name=$(basename "$shader")
    target_env=""
    if grep -qE "GL_EXT_ray_(tracing|query)|GL_EXT_nonuniform_qualifier" "$shader"; then
        target_env="--target-env vulkan1.2"
    fi
    commands+="glslangValidator -V $target_env -o '$work/$name.spv' '$shader' >/dev/null && "
done
# Debug info adds OpNoLine/OpLine; they must not be counted as image reads/writes.
commands+="glslangValidator -g -V -o '$work/blur_debug.comp.spv' '$here/shaders/blur.comp' >/dev/null && "
nix-shell -p glslang --run "${commands}true"

"$catalog" "$work/catalog.jsonl" "$work" > "$work/summary.txt"
cat "$work/summary.txt"
nix-shell -p python3 --run "python3 '$here/check_json.py' '$work/catalog.jsonl'"

fail=0
check() {
    local name=$1 stage=$2 pattern=$3
    if ! grep -F "\"name\":\"$name\"" "$work/catalog.jsonl" | grep -F "\"stage\":\"$stage\"" |
        grep -qF "$pattern"; then
        echo "FAIL $name ($stage): expected $pattern" >&2
        fail=1
    fi
}

check fullscreen.vert vertex '"role":"fullscreen_vertex"'
check fullscreen.vert vertex '"inputs_with_location":0'
check fullscreen.vert vertex '"vertex_index":true'
check gbuffer.frag fragment '"role":"gbuffer"'
check gbuffer.frag fragment '"colors":4'
check gbuffer.frag fragment 'MRT: 4 colour outputs'
check depth.frag fragment '"role":"depth_only"'
check depth.frag fragment '"colors":0'
check depth.frag fragment '"frag_depth":true'
check ui.vert vertex '"role":"ui_2d"'
check ui.frag fragment '"role":"ui_2d"'
check tonemap.frag fragment '"role":"tonemap"'
check blur.comp compute '"role":"compute_resample"'
check blur.comp compute '"local_size":[8,8,1]'
check upscale.comp compute '"role":"compute_upscaler"'
check upscale.comp compute '"push_bytes":32'
check skinning.comp compute '"role":"compute_buffer"'
check particle.vert vertex '"point_size_output":true'
# With -g there are OpLine/OpNoLine instructions; only OpImageRead/Write may be counted.
check blur_debug.comp compute '"image_writes":1'
check blur_debug.comp compute '"image_reads":0'
check blur_debug.comp compute '"role":"compute_resample"'
check taa.comp compute '"role":"taa"'
check taa.comp compute '"fetches":7'
check taa.comp compute '"clamps":10'
check denoiser_ray.comp compute '"role":"denoiser"'
check denoiser_ray.comp compute '"image_writes":2'
check denoiser_frag.frag fragment '"role":"denoiser"'
check denoiser_frag.frag fragment '"name":"in_shadow"'
check denoiser_frag.frag fragment '"depth":true'
check tonemap_lut.frag fragment '"role":"tonemap"'
check imgui_struct.frag fragment '"inputs_with_location":2'
check imgui_struct.frag fragment '"role":"ui_2d"'
check spd_mips.comp compute '"workgroup_bytes":1024'
check rt_trace.rgen raygen '"ray_tracing":true'
check rt_trace.rgen raygen '"acceleration_structure":true'
check rt_trace.rgen raygen '"trace_rays":1'
check rt_trace.rgen raygen '"role":"rt_raygen"'
check rt_trace.rgen raygen '"role":"rt_trace"'
check ray_query.comp compute '"ray_query":true'
check ray_query.comp compute '"acceleration_structure":true'
check ray_query.comp compute '"role":"rt_trace"'
check denoiser_bindless.comp compute '"runtime_array":true'
check denoiser_bindless.comp compute '"role":"denoiser"'

ray_query_line=$(grep -F '"name":"ray_query.comp"' "$work/catalog.jsonl" || true)
for forbidden in '"role":"denoiser"' '"role":"compute_upscaler"' '"role":"taa"'; do
    if grep -qF "$forbidden" <<< "$ray_query_line"; then
        echo "FAIL ray_query.comp: unexpected $forbidden" >&2
        fail=1
    fi
done

spd_line=$(grep -F '"name":"spd_mips.comp"' "$work/catalog.jsonl" || true)
for forbidden in '"input_attachment"' '"role":"compute_upscaler"' '"role":"taa"'; do
    if grep -qF "$forbidden" <<< "$spd_line"; then
        echo "FAIL spd_mips.comp: unexpected $forbidden" >&2
        fail=1
    fi
done
frag_denoiser_line=$(grep -F '"name":"denoiser_frag.frag"' "$work/catalog.jsonl" || true)
for forbidden in '"role":"taa"' '"role":"compute_upscaler"'; do
    if grep -qF "$forbidden" <<< "$frag_denoiser_line"; then
        echo "FAIL denoiser_frag.frag: unexpected $forbidden" >&2
        fail=1
    fi
done

expected_modules=$(ls "$here"/shaders/*.vert "$here"/shaders/*.frag "$here"/shaders/*.comp "$here"/shaders/*.rgen | wc -l)
expected_modules=$((expected_modules + 1)) # plus the -g blur variant
modules=$(grep -c '"kind":"module"' "$work/catalog.jsonl")
if [[ $modules -ne $expected_modules ]]; then
    echo "FAIL: expected $expected_modules module lines, got $modules" >&2
    fail=1
fi
if [[ $fail -ne 0 ]]; then
    echo "catalog kept for inspection: $work/catalog.jsonl" >&2
    trap - EXIT
    exit 1
fi
nix-shell -p gcc vulkan-headers --run \
    "g++ -std=c++20 -Wall -Wextra -I'$here/..' '$here/test_pipeline_roles.cpp' \
     '$here/../shader_roles.cpp' -o '$work/test_pipeline_roles' && \
     g++ -std=c++20 -Wall -Wextra -I'$here/..' '$here/test_descriptor_bindings.cpp' \
     -o '$work/test_descriptor_bindings'" >/dev/null
"$work/test_pipeline_roles"
"$work/test_descriptor_bindings"
echo "test_classify: OK"
