#!/usr/bin/env bash
# build.sh [OUT]: builds libbine_shader_mods.so, its implicit layer manifest and the offline
# bine-shader-catalog tool into OUT (default out/layers), for x86_64 and, as
# libbine_shader_mods.x86.so with its own manifest, for 32-bit x86 (Source 1 games on Linux are
# 32-bit; the loader skips the library of the other width). The tool is the layer's own parser and
# role table, so a dump reads the same offline as in the catalog.
#
# The frame pipeline SDK header (include/bine/frame_pipeline_sdk.h) is checked as pure C11 and as
# C++20 on every build (BINE_FRAME_SDK_CHECK=0 skips it).
# Nix is optional: with no nix-shell in PATH, or BINE_USE_NIX=0, the system
# gcc/g++/glslangValidator/python3 are used.
# Use: VK_ADD_IMPLICIT_LAYER_PATH=OUT/implicit <game> (zero launch options), or
# VK_ADD_LAYER_PATH=OUT VK_INSTANCE_LAYERS=VK_LAYER_BINE_shader_mods <game> (classic env mode).
# The explicit manifests stay in OUT and the implicit ones in OUT/implicit: one loader search path
# never sees both manifests, so the layer is not inserted twice.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../../out/layers}
mkdir -p "$out" "$out/implicit"
# Pre-fix builds dropped the implicit manifests into OUT; a stale copy there would be picked up by
# VK_ADD_IMPLICIT_LAYER_PATH=OUT and inserted twice. Remove them when upgrading in place.
rm -f "$out/VkLayer_bine_implicit.json" "$out/VkLayer_bine_implicit.x86.json"

# Nix is optional. Use it when nix-shell is available and BINE_USE_NIX is not 0; otherwise call
# the system gcc/g++/glslangValidator/python3. An explicit BINE_USE_NIX=1 without nix-shell is an
# error, so a machine set up for Nix never silently degrades to a partial system toolchain.
use_nix=0
if [[ ${BINE_USE_NIX:-auto} != 0 ]]; then
    if command -v nix-shell >/dev/null 2>&1; then
        use_nix=1
    elif [[ ${BINE_USE_NIX:-auto} = 1 ]]; then
        echo "build.sh: BINE_USE_NIX=1, but nix-shell is not in PATH" >&2
        exit 1
    fi
fi
if (( ! use_nix )); then
    missing=()
    for tool in gcc g++ glslangValidator python3; do
        command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
    done
    if (( ${#missing[@]} )); then
        echo "build.sh: missing system tools: ${missing[*]}" >&2
        echo "build.sh: install gcc, g++, glslang (glslangValidator) and python3, or run under nix-shell (BINE_USE_NIX=1)" >&2
        exit 1
    fi
fi
run_tools() { # packages command
    local -a packages
    read -ra packages <<< "$1"
    if (( use_nix )); then
        nix-shell -p "${packages[@]}" --run "$2"
    else
        bash -c "$2"
    fi
}
run_tools_32() { # command
    if (( use_nix )); then
        nix-shell -E 'with import <nixpkgs> {}; pkgsi686Linux.mkShell { buildInputs = with pkgsi686Linux;
            [ xxhash vulkan-headers vulkan-utility-libraries ]; }' --run "$1"
    else
        if ! {
            printf "int main(void) { return 0; }\n" |
                gcc -m32 -x c - -lxxhash -lVulkanSafeStruct -ldl -o "$out/.m32-check-c" &&
            printf "int main() { return 0; }\n" |
                g++ -m32 -x c++ - -lxxhash -lVulkanSafeStruct -ldl -o "$out/.m32-check-cxx"
        } 2>/dev/null; then
            rm -f "$out/.m32-check-c" "$out/.m32-check-cxx"
            echo "build.sh: BINE_LAYER_32=1, but the system has no 32-bit toolchain (gcc/g++)," >&2
            echo "build.sh: libstdc++, libxxhash or libVulkanSafeStruct; install multilib packages" >&2
            echo "build.sh: or set BINE_LAYER_32=0" >&2
            exit 1
        fi
        rm -f "$out/.m32-check-c" "$out/.m32-check-cxx"
        bash -c "$1"
    fi
}
include="-I'$here/../../include'"
core_inc="-I'$here/../../gpu' -I'$here/../../gpu/third_party/sirit/include' -I'$here/../../gpu/third_party/sirit/externals/SPIRV-Headers/include' -DBINE_LAYER_WITH_SHADER_CORE=1"
shader_core_analyzer="'$here/../../gpu/shader/frontends/spirv/spirv_frontend.cpp'"
shader_core_analyzer+=" '$here/../../gpu/shader/v2/plan/motion_plan.cpp'"
shader_core_analyzer+=" '$here/../../gpu/shader/v2/plan/upscale_hints.cpp'"
shader_core_analyzer+=" '$here/../../gpu/shader/v2/plan/wave_plan.cpp'"
shader_core_analyzer+=" '$here/../../gpu/shader/v2/cfg/build.cpp'"
shader_core_analyzer+=" '$here/../../gpu/shader/v2/cfg/dominators.cpp'"
shader_core_analyzer+=" '$here/../../gpu/shader/v2/cfg/loops.cpp'"
shader_core_analyzer+=" '$here/../../gpu/shader/v2/cfg/natural_loops.cpp'"
shader_core_analyzer+=" '$here/../../gpu/shader/v2/cfg/scc.cpp'"
shader_core_analyzer+=" '$here/../../gpu/shader/v2/cfg/state_machine.cpp'"
shader_core_analyzer+=" '$here/../../gpu/shader/v2/cfg/structure.cpp'"
shader_core_analyzer+=" '$here/../../gpu/shader/v2/cfg/structure_tree.cpp'"
shader_core_analyzer+=" '$here/../../gpu/shader/v2/ir/op.cpp'"
shader_core_analyzer+=" '$here/../../gpu/shader/v2/ir/order.cpp'"
shader_core_analyzer+=" '$here/../../gpu/shader/v2/ir/program.cpp'"
shader_core_analyzer+=" '$here/../../gpu/shader/v2/ir/type.cpp'"
shader_core_analyzer+=" '$here/../../gpu/shader/v2/ir/uses.cpp'"
shader_core_analyzer+=" '$here/../../gpu/shader/v2/ir/var.cpp'"
common="'$here/spirv_info.cpp' '$here/shader_roles.cpp' '$here/shader_json.cpp' '$here/translator_semantics.cpp' $shader_core_analyzer"
pipeline="'$here/frame_contract.cpp' '$here/frame_plugin_host.cpp' '$here/frame_intercept.cpp'"
sources="$common $pipeline '$here/bine_shader_mods.cpp' '$here/shader_catalog.cpp' '$here/shader_frames.cpp' '$here/descriptor_buffer_tracker.cpp' '$here/synthesized_upscale.cpp' '$here/drs_spirv.cpp' '$here/drs_frame_verdict.cpp' '$here/drs_mixed_trace.cpp' '$here/drs_profile.cpp' '$here/drs_cbv_census.cpp' '$here/drs_proj_jitter.cpp' '$here/drs_heap.cpp' '$here/drs_target_pool.cpp' '$here/drs_pipeline_cache.cpp' '$here/drs_pass_common.cpp' '$here/drs_viewport.cpp' '$here/swapchain_upscale.cpp' '$here/hot_reload.cpp' '$here/shader_names.cpp' '$here/hidden_extensions.cpp' '$here/implicit_profile.cpp' '$here/overlay_model.cpp' '$here/overlay_input.cpp' '$here/overlay_ui.cpp' '$here/overlay_render.cpp' '$here/log.cpp'"
tool_sources="$common '$here/catalog_main.cpp'"
overlay_spv="$out/overlay"
flags="-std=c++20 -O2 -fPIC -shared -fvisibility=hidden -mtls-dialect=gnu2 -Wall -Wextra $include $core_inc -I'$overlay_spv'"
if [[ ${BINE_LAYER_PORTABLE:-0} = 1 ]]; then
    # SteamOS/pressure-vessel: link the C++ runtime into the layer so the host's container does not
    # have to provide the exact libstdc++ of the build machine. Explicitly not the default.
    flags+=" -static-libstdc++ -static-libgcc"
fi
if [[ ${BINE_FRAME_SDK_CHECK:-1} = 1 ]]; then
    run_tools "gcc vulkan-headers" \
        "gcc -std=c99 -pedantic -Wall -Wextra -Werror $include -fsyntax-only -x c \
             '$here/../../include/bine/frame_plugin.h' && \
         g++ -std=c++20 -Wall -Wextra -Werror $include -fsyntax-only -x c++ \
             '$here/../../include/bine/frame_plugin.h' && \
         gcc -std=c11 -Wall -Wextra -Werror $include -fsyntax-only -x c \
             '$here/../../include/bine/frame_pipeline_sdk.h' && \
         g++ -std=c++20 -Wall -Wextra -Werror $include -fsyntax-only -x c++ \
             '$here/../../include/bine/frame_pipeline_sdk.h' && \
         gcc -std=c11 -Wall -Wextra -Werror $include -fsyntax-only -x c \
             '$here/../../include/bine/upscaler_backend_abi.h' && \
         g++ -std=c++20 -Wall -Wextra -Werror $include -fsyntax-only -x c++ \
             '$here/../../include/bine/upscaler_backend_abi.h'"
    echo "checked include/bine/{frame_plugin,frame_pipeline_sdk,upscaler_backend_abi}.h as C99/C11 and C++20"
fi
run_tools "gcc glslang python3 vulkan-headers" "
    mkdir -p '$overlay_spv' &&
    glslangValidator -V '$here/overlay_shaders/overlay.vert' \
        -o '$overlay_spv/overlay_vert.spv' >/dev/null &&
    glslangValidator -V '$here/overlay_shaders/overlay.frag' \
        -o '$overlay_spv/overlay_frag.spv' >/dev/null &&
    glslangValidator -V '$here/overlay_shaders/sharpness.comp' \
        -o '$overlay_spv/sharpness_comp.spv' >/dev/null &&
    glslangValidator -V '$here/overlay_shaders/transparent_unpack.comp' \
        -o '$overlay_spv/transparent_unpack_comp.spv' >/dev/null &&
    glslangValidator -V '$here/overlay_shaders/reactive_unpack.comp' \
        -o '$overlay_spv/reactive_unpack_comp.spv' >/dev/null &&
    python3 '$here/overlay_embed.py' '$overlay_spv/overlay_spirv.h' \
        OverlayVert '$overlay_spv/overlay_vert.spv' \
        OverlayFrag '$overlay_spv/overlay_frag.spv' \
        SharpnessComp '$overlay_spv/sharpness_comp.spv' \
        TransparentUnpackComp '$overlay_spv/transparent_unpack_comp.spv' \
        ReactiveUnpackComp '$overlay_spv/reactive_unpack_comp.spv'"
run_tools "gcc xxhash vulkan-headers vulkan-utility-libraries vulkan-loader" \
    "g++ $flags $sources -lxxhash -lVulkanSafeStruct -ldl -o '$out/libbine_shader_mods.so' && \
     g++ -std=c++20 -O2 -Wall -Wextra $include $core_inc $tool_sources -lxxhash -o '$out/bine-shader-catalog' && \
     g++ -std=c++20 -O2 -Wall -Wextra $include '$here/tools/fsr_replay.cpp' -lvulkan -ldl -o '$out/bine-fsr-replay'"
sed "s|@LIBRARY@|$out/libbine_shader_mods.so|; s|@ARCH@|64|" "$here/VkLayer_bine_shader_mods.json.in" \
    > "$out/VkLayer_bine_shader_mods.json"
sed "s|@LIBRARY@|$out/libbine_shader_mods.so|; s|@ARCH@|64|" "$here/VkLayer_bine_implicit.json.in" \
    > "$out/implicit/VkLayer_bine_implicit.json"
echo "built $out/libbine_shader_mods.so and $out/bine-shader-catalog"
# The RT denoiser is an independent frame plugin: its SPIR-V is embedded into the .so so the
# layer only ever loads one file, and its only exported symbol is bine_frame_plugin_get_v1.
plugin_dir="$here/plugins/rt_denoiser"
spv_dir="$out/rt_denoiser"
run_tools "gcc glslang python3 vulkan-headers" "
    mkdir -p '$spv_dir' &&
    glslangValidator -V '$plugin_dir/shaders/rt_denoise_temporal.comp' \
        -o '$spv_dir/rt_denoise_temporal.spv' >/dev/null &&
    glslangValidator -V -DOUT_FORMAT=rgba16f '$plugin_dir/shaders/rt_denoise_atrous.comp' \
        -o '$spv_dir/rt_denoise_atrous16.spv' >/dev/null &&
    glslangValidator -V -DOUT_FORMAT=rgba32f '$plugin_dir/shaders/rt_denoise_atrous.comp' \
        -o '$spv_dir/rt_denoise_atrous32.spv' >/dev/null &&
    glslangValidator -V -DOUT_FORMAT=rgba8 '$plugin_dir/shaders/rt_denoise_atrous.comp' \
        -o '$spv_dir/rt_denoise_atrous8.spv' >/dev/null &&
    python3 '$plugin_dir/embed_spirv.py' '$spv_dir/rt_denoiser_spirv.h' \
        '$spv_dir/rt_denoise_temporal.spv' '$spv_dir/rt_denoise_atrous16.spv' \
        '$spv_dir/rt_denoise_atrous32.spv' '$spv_dir/rt_denoise_atrous8.spv' &&
    g++ $flags $include -I'$spv_dir' '$plugin_dir/rt_denoiser_plugin.cpp' \
        -o '$out/libbine_rt_denoiser.so'"
echo "built $out/libbine_rt_denoiser.so"
# The Scenario 4 upscaler is also an independent MIT frame plugin. It carries a spatial
# Catmull-Rom + RCAS fallback plus the bridge to an external temporal backend (FSR 3.1 / FSR4
# via include/bine/upscaler_backend_abi.h); all SPIR-V is embedded so the layer only loads one file.
scaler_dir="$here/plugins/upscaler"
scaler_spv="$out/upscaler"
run_tools "gcc glslang python3 vulkan-headers" "
    mkdir -p '$scaler_spv' &&
    glslangValidator -V '$scaler_dir/shaders/camera_mv.comp' \
        -o '$scaler_spv/camera_mv.spv' >/dev/null &&
    glslangValidator -V '$scaler_dir/shaders/reactive_mask.comp' \
        -o '$scaler_spv/reactive_mask.spv' >/dev/null &&
    glslangValidator -V -DOUT_FORMAT=rgba16f '$scaler_dir/shaders/spatial_upscale.comp' \
        -o '$scaler_spv/spatial_upscale16.spv' >/dev/null &&
    glslangValidator -V -DOUT_FORMAT=rgba8 '$scaler_dir/shaders/spatial_upscale.comp' \
        -o '$scaler_spv/spatial_upscale8.spv' >/dev/null &&
    python3 '$scaler_dir/embed_spirv.py' '$scaler_spv/upscaler_spirv.h' \
        CameraMv '$scaler_spv/camera_mv.spv' \
        ReactiveMask '$scaler_spv/reactive_mask.spv' \
        Spatial16 '$scaler_spv/spatial_upscale16.spv' \
        Spatial8 '$scaler_spv/spatial_upscale8.spv' &&
    g++ $flags $include -I'$scaler_spv' '$scaler_dir/upscaler_plugin.cpp' '$scaler_dir/fsr_capture.cpp' \
        -o '$out/libbine_upscaler.so' -ldl"
echo "built $out/libbine_upscaler.so"
# FidelityFX FSR 3.1.4 external upscaler backend (MIT, 64-bit). Default when camera is available;
# 32-bit x86 builds fall back to spatial.
fsr_root="$here/../../gpu/third_party/fsr-vulkan"
ffx_sdk="$fsr_root/upstream/ffx-1.1.4/sdk"
fsr_obj="$out/fsr3_obj"
fsr_cflags="-O2 -fPIC -fvisibility=hidden -ffunction-sections -fdata-sections -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-parameter -DFFX_FSR3UPSCALER=1 -DFFX_VK_PORTABLE_HAS_FSR3_UPSCALER=1"
fsr_inc="-I'$fsr_root/include' -I'$ffx_sdk/include' -I'$ffx_sdk/src/shared' -I'$ffx_sdk/src/components' -I'$ffx_sdk/src/backends/shared' -I'$ffx_sdk/src/backends/shared/blob_accessors' -I'$fsr_root/generated/ffx-1.1.4/vk/fsr3upscaler' -I'$fsr_root/generated/ffx-1.1.4/vk/fsr3framegeneration'"
fsr_cxxflags="-std=c++17 $fsr_cflags -include '$fsr_root/src/ffx_1_1_4_portability.hpp'"
run_tools "gcc vulkan-headers" "
    mkdir -p '$fsr_obj' &&
    gcc -std=c11 $fsr_cflags -I'$fsr_root/include' -I'$fsr_root/generated/ffx-2.3.0/vk/fsr3upscaler' -c '$fsr_root/src/ffx_vk_portable.c' -o '$fsr_obj/ffx_vk_portable.o' &&
    g++ $fsr_cxxflags $fsr_inc -c '$ffx_sdk/src/shared/ffx_assert.cpp' -o '$fsr_obj/ffx_assert.o' &&
    g++ $fsr_cxxflags $fsr_inc -c '$ffx_sdk/src/shared/ffx_message.cpp' -o '$fsr_obj/ffx_message.o' &&
    g++ $fsr_cxxflags $fsr_inc -c '$ffx_sdk/src/shared/ffx_object_management.cpp' -o '$fsr_obj/ffx_object_management.o' &&
    g++ $fsr_cxxflags $fsr_inc -c '$ffx_sdk/src/shared/ffx_breadcrumbs_list.cpp' -o '$fsr_obj/ffx_breadcrumbs_list.o' &&
    g++ $fsr_cxxflags $fsr_inc -c '$ffx_sdk/src/components/fsr3upscaler/ffx_fsr3upscaler.cpp' -o '$fsr_obj/ffx_fsr3upscaler.o' &&
    g++ $fsr_cxxflags $fsr_inc -c '$ffx_sdk/src/backends/vk/ffx_vk.cpp' -o '$fsr_obj/ffx_vk.o' &&
    g++ $fsr_cxxflags $fsr_inc -c '$ffx_sdk/src/backends/shared/ffx_shader_blobs.cpp' -o '$fsr_obj/ffx_shader_blobs.o' &&
    g++ $fsr_cxxflags $fsr_inc -c '$ffx_sdk/src/backends/shared/blob_accessors/ffx_fsr3upscaler_shaderblobs.cpp' -o '$fsr_obj/ffx_fsr3upscaler_shaderblobs.o' &&
    g++ $fsr_cxxflags $fsr_inc -c '$fsr_root/src/ffx_vk_fsr3_portable.cpp' -o '$fsr_obj/ffx_vk_fsr3_portable.o' &&
    g++ $flags $include -I'$fsr_root/include' -ffunction-sections -fdata-sections '$scaler_dir/fsr3_backend.cpp' '$fsr_obj'/*.o -Wl,--gc-sections -Wl,--no-undefined -o '$out/libbine_upscaler_fsr3.so'"
echo "built $out/libbine_upscaler_fsr3.so"
# FSR 4 (v07 INT8/DOT4) external upscaler backend (MIT, 64-bit). No shaders/weights embedded;
# models are loaded at runtime from BINE_FSR4_ASSETS_DIR or ~/.local/share/bine/fsr4_shaders.
fsr4_obj="$out/fsr4_obj"
fsr4_cflags="-O2 -fPIC -fvisibility=hidden -ffunction-sections -fdata-sections -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-parameter -I'$fsr_root/include'"
run_tools "gcc vulkan-headers" "
    mkdir -p '$fsr4_obj' &&
    gcc -std=c11 $fsr4_cflags -c '$fsr_root/src/ffx_vk_fsr4_v07_schedule.c' -o '$fsr4_obj/ffx_vk_fsr4_v07_schedule.o' &&
    gcc -std=c11 $fsr4_cflags -c '$fsr_root/src/ffx_vk_fsr4_v07_assets.c' -o '$fsr4_obj/ffx_vk_fsr4_v07_assets.o' &&
    gcc -std=c11 $fsr4_cflags -c '$fsr_root/src/ffx_vk_fsr4_v07.c' -o '$fsr4_obj/ffx_vk_fsr4_v07.o' &&
    gcc -std=c11 $fsr4_cflags -c '$fsr_root/src/ffx_vk_fsr4_v07_provider.c' -o '$fsr4_obj/ffx_vk_fsr4_v07_provider.o' &&
    g++ $flags $include -I'$fsr_root/include' -ffunction-sections -fdata-sections '$scaler_dir/fsr4_backend.cpp' '$fsr4_obj'/*.o -lm -ldl -Wl,--gc-sections -Wl,--no-undefined -o '$out/libbine_upscaler_fsr4.so'"
echo "built $out/libbine_upscaler_fsr4.so"
if [[ ${BINE_LAYER_32:-1} = 1 ]]; then
    run_tools_32 \
        "if [[ ${BINE_FRAME_SDK_CHECK:-1} = 1 ]]; then
             gcc -m32 -std=c99 -pedantic -Wall -Wextra -Werror $include -fsyntax-only -x c \
                 '$here/../../include/bine/frame_plugin.h' &&
             g++ -m32 -std=c++20 -Wall -Wextra -Werror $include -fsyntax-only -x c++ \
                 '$here/../../include/bine/frame_plugin.h' &&
             gcc -m32 -std=c11 -Wall -Wextra -Werror $include -fsyntax-only -x c \
                 '$here/../../include/bine/frame_pipeline_sdk.h' &&
             g++ -m32 -std=c++20 -Wall -Wextra -Werror $include -fsyntax-only -x c++ \
                 '$here/../../include/bine/frame_pipeline_sdk.h' &&
             gcc -m32 -std=c11 -Wall -Wextra -Werror $include -fsyntax-only -x c \
                 '$here/../../include/bine/upscaler_backend_abi.h' &&
             g++ -m32 -std=c++20 -Wall -Wextra -Werror $include -fsyntax-only -x c++ \
                 '$here/../../include/bine/upscaler_backend_abi.h' &&
             echo 'checked the SDK headers as 32-bit C99/C11 and C++20';
         fi &&
         g++ $flags $sources -lxxhash -lVulkanSafeStruct -ldl -o '$out/libbine_shader_mods.x86.so'"
    sed "s|@LIBRARY@|$out/libbine_shader_mods.x86.so|; s|@ARCH@|32|" "$here/VkLayer_bine_shader_mods.json.in" \
        > "$out/VkLayer_bine_shader_mods.x86.json"
    sed "s|@LIBRARY@|$out/libbine_shader_mods.x86.so|; s|@ARCH@|32|" "$here/VkLayer_bine_implicit.json.in" \
        > "$out/implicit/VkLayer_bine_implicit.x86.json"
    echo "built $out/libbine_shader_mods.x86.so"
fi
