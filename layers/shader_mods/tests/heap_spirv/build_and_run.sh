#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
out=${1:-/tmp/opencode/heap_spirv}
mkdir -p "$out"

nix-shell -p gcc glslang spirv-tools vulkan-headers vulkan-loader vulkan-validation-layers --run "
    glslangValidator -V --target-env vulkan1.3 -o '$out/tri.vert.spv' '$here/tri.vert' &&
    glslangValidator -V --target-env vulkan1.3 -o '$out/gradient.frag.spv' '$here/gradient.frag' &&
    spirv-val --target-env vulkan1.3 '$out/tri.vert.spv' &&
    spirv-val --target-env vulkan1.3 '$out/gradient.frag.spv' &&
    g++ -std=c++20 -O2 -Wall -Wextra -Wno-missing-field-initializers \
        -I'$here/../..' '$here/heap_spirv_test.cpp' '$here/../../drs_spirv.cpp' \
        -lvulkan -o '$out/heap_spirv_test' &&
    echo '=== Running heap_spirv_test (no VVL) ===' &&
    MANGOHUD=0 '$out/heap_spirv_test' '$out/tri.vert.spv' '$out/gradient.frag.spv' '$out/gradient.patched.spv' '$out/gradient.scalar.spv' &&
    echo '=== Validating patched SPIR-V with spirv-val (vulkan1.3) ===' &&
    spirv-val --target-env vulkan1.3 '$out/gradient.patched.spv' &&
    spirv-val --target-env vulkan1.3 '$out/gradient.scalar.spv' &&
    echo 'spirv-val: PASS' &&
    echo '=== Running heap_spirv_test with VVL ===' &&
    vvl_dir=\$(echo \"\$buildInputs\" | tr ' ' '\n' | grep 'vulkan-validation-layers' | head -1) &&
    vvl_layer_dir=\"\${vvl_dir}/share/vulkan/explicit_layer.d\" &&
    MANGOHUD=0 VK_LAYER_PATH=\"\$vvl_layer_dir\" VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
        '$out/heap_spirv_test' '$out/tri.vert.spv' '$out/gradient.frag.spv' '$out/gradient.patched.spv' '$out/gradient.scalar.spv'
"
