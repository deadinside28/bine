#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
out=${1:-/tmp/opencode/heap_proto}
mkdir -p "$out"

DXVK_VK_INC=${DXVK_UPSTREAM:-$HOME/Games/dxvk-upstream}/include/vulkan/include

nix-shell -p gcc glslang spirv-tools vulkan-loader vulkan-validation-layers --run "
    glslangValidator -V --target-env vulkan1.3 -o '$out/tri.vert.spv' '$here/tri.vert' &&
    glslangValidator -V --target-env vulkan1.3 -o '$out/lookup.frag.spv' '$here/lookup.frag' &&
    glslangValidator -V --target-env vulkan1.3 -o '$out/plain.frag.spv' '$here/plain.frag' &&
    glslangValidator -V --target-env vulkan1.3 -o '$out/bench_lookup.frag.spv' '$here/bench_lookup.frag' &&
    spirv-val --target-env vulkan1.3 '$out/tri.vert.spv' &&
    spirv-val --target-env vulkan1.3 '$out/lookup.frag.spv' &&
    spirv-val --target-env vulkan1.3 '$out/plain.frag.spv' &&
    spirv-val --target-env vulkan1.3 '$out/bench_lookup.frag.spv' &&
    g++ -std=c++20 -O2 -Wall -Wextra -Wno-missing-field-initializers \
        -I'$DXVK_VK_INC' '$here/heap_proto.cpp' -lvulkan -o '$out/heap_proto' &&
    echo '=== Running aligned (offset=64), MangoHud disabled ===' &&
    MANGOHUD=0 '$out/heap_proto' '$out/tri.vert.spv' '$out/lookup.frag.spv' '$out/plain.frag.spv' '$out/bench_lookup.frag.spv' &&
    echo '=== Running 4-byte aligned (offset=36), MangoHud disabled ===' &&
    MANGOHUD=0 '$out/heap_proto' '$out/tri.vert.spv' '$out/lookup.frag.spv' '$out/plain.frag.spv' '$out/bench_lookup.frag.spv' --unaligned &&
    echo '=== Running with VVL ===' &&
    vvl_dir=\$(echo \"\$buildInputs\" | tr ' ' '\n' | grep 'vulkan-validation-layers' | head -1) &&
    vvl_layer_dir=\"\${vvl_dir}/share/vulkan/explicit_layer.d\" &&
    echo \"VVL layer dir: \$vvl_layer_dir\" &&
    MANGOHUD=0 VK_LAYER_PATH=\"\$vvl_layer_dir\" VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
        '$out/heap_proto' '$out/tri.vert.spv' '$out/lookup.frag.spv' '$out/plain.frag.spv' '$out/bench_lookup.frag.spv'
"
