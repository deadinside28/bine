# SPDX-FileCopyrightText: Copyright 2026 bine contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
# Standalone root build for `bine` (Core) without `bine-ps4`.
cmake_minimum_required(VERSION 3.22)
project(bine VERSION 0.1.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(BINE_INSTALL "Install bine_core, bine_shader_core, and public shader core headers" ON)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Vulkan REQUIRED)
find_package(fmt REQUIRED)
find_package(Boost REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(XXHASH REQUIRED IMPORTED_TARGET libxxhash)
pkg_check_modules(SDL3 REQUIRED IMPORTED_TARGET sdl3)
find_package(miniz QUIET)
if (NOT miniz_FOUND)
    include(FetchContent)
    FetchContent_Declare(miniz GIT_REPOSITORY https://github.com/richgel999/miniz.git GIT_TAG 3.1.2)
    FetchContent_MakeAvailable(miniz)
    set_target_properties(miniz PROPERTIES POSITION_INDEPENDENT_CODE ON SYSTEM ON C_VISIBILITY_PRESET hidden)
    if (NOT TARGET miniz::miniz)
        add_library(miniz::miniz ALIAS miniz)
    endif()
endif()
# tsl::robin_map (header-only): system package when present, otherwise headers only from upstream
# (its CMakeLists still asks for CMake < 3.5, which CMake 4 rejects). Same fallback as bine-ps4.
find_package(tsl-robin-map QUIET)
if (NOT tsl-robin-map_FOUND)
    include(FetchContent)
    FetchContent_Declare(tsl-robin-map
        GIT_REPOSITORY https://github.com/Tessil/robin-map.git
        GIT_TAG v1.3.0
        SOURCE_SUBDIR include)
    FetchContent_MakeAvailable(tsl-robin-map)
    add_library(tsl_robin_map INTERFACE)
    target_include_directories(tsl_robin_map INTERFACE "${tsl-robin-map_SOURCE_DIR}/include")
    add_library(tsl::robin_map ALIAS tsl_robin_map)
endif()
find_package(Threads REQUIRED)
find_package(VulkanMemoryAllocator CONFIG QUIET)
if (NOT TARGET GPUOpen::VulkanMemoryAllocator)
    find_path(VMA_INCLUDE_DIR vk_mem_alloc.h PATH_SUFFIXES vma QUIET)
    if (VMA_INCLUDE_DIR)
        add_library(GPUOpen::VulkanMemoryAllocator INTERFACE IMPORTED)
        target_include_directories(GPUOpen::VulkanMemoryAllocator INTERFACE "${VMA_INCLUDE_DIR}")
    else()
        include(FetchContent)
        FetchContent_Declare(VulkanMemoryAllocator
            GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
            GIT_TAG v3.2.1
            SOURCE_SUBDIR include)
        FetchContent_MakeAvailable(VulkanMemoryAllocator)
        add_library(bine_vma_headers INTERFACE)
        target_include_directories(bine_vma_headers INTERFACE "${vulkanmemoryallocator_SOURCE_DIR}/include")
        add_library(GPUOpen::VulkanMemoryAllocator ALIAS bine_vma_headers)
    endif()
endif()
pkg_check_modules(SPIRV_TOOLS IMPORTED_TARGET SPIRV-Tools)

find_package(SPIRV-Headers CONFIG QUIET)
if (TARGET SPIRV-Headers::SPIRV-Headers)
    set(SIRIT_USE_SYSTEM_SPIRV_HEADERS ON CACHE BOOL "" FORCE)
else()
    set(SIRIT_USE_SYSTEM_SPIRV_HEADERS OFF CACHE BOOL "" FORCE)
endif()
add_subdirectory(gpu/third_party/sirit EXCLUDE_FROM_ALL)
set_target_properties(sirit PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/sirit/include>;$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/bine-core>"
)
if (TARGET SPIRV-Headers AND NOT SIRIT_USE_SYSTEM_SPIRV_HEADERS)
    set_target_properties(SPIRV-Headers PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/sirit/externals/SPIRV-Headers/include>;$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/bine-core>"
    )
endif()


find_program(GLSLANG_COMPILER NAMES glslangValidator glslang REQUIRED)

set(FFX_VK_PORTABLE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(FFX_VK_PORTABLE_BUILD_PROBE OFF CACHE BOOL "" FORCE)
set(FFX_VK_PORTABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(_bine_saved_pic "${CMAKE_POSITION_INDEPENDENT_CODE}")
set(_bine_saved_c_vis "${CMAKE_C_VISIBILITY_PRESET}")
set(_bine_saved_cxx_vis "${CMAKE_CXX_VISIBILITY_PRESET}")
set(_bine_saved_inl_vis "${CMAKE_VISIBILITY_INLINES_HIDDEN}")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
add_subdirectory(gpu/third_party/fsr-vulkan EXCLUDE_FROM_ALL)
set(CMAKE_POSITION_INDEPENDENT_CODE "${_bine_saved_pic}")
if(_bine_saved_c_vis)
    set(CMAKE_C_VISIBILITY_PRESET "${_bine_saved_c_vis}")
else()
    unset(CMAKE_C_VISIBILITY_PRESET)
endif()
if(_bine_saved_cxx_vis)
    set(CMAKE_CXX_VISIBILITY_PRESET "${_bine_saved_cxx_vis}")
else()
    unset(CMAKE_CXX_VISIBILITY_PRESET)
endif()
if(_bine_saved_inl_vis)
    set(CMAKE_VISIBILITY_INLINES_HIDDEN "${_bine_saved_inl_vis}")
else()
    unset(CMAKE_VISIBILITY_INLINES_HIDDEN)
endif()

set(BINE_SHADER_INCLUDE "${CMAKE_CURRENT_BINARY_DIR}/bbgpu_generated/include")
set(BINE_OWN_SHADER_DIR "${BINE_SHADER_INCLUDE}/bbgpu/shaders")
set(BINE_UPSCALE_SHADER_HEADERS "")
function(add_bine_upscale_shader FILENAME SHADER_NAME)
    set(OUT "${BINE_OWN_SHADER_DIR}/${SHADER_NAME}.h")
    string(TOUPPER "${SHADER_NAME}" SYMBOL)
    set(DEFINES ${ARGN})
    list(TRANSFORM DEFINES PREPEND "-D")
    add_custom_command(OUTPUT "${OUT}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${BINE_OWN_SHADER_DIR}"
        COMMAND ${GLSLANG_COMPILER} --target-env vulkan1.3 -o "${OUT}" --vn "${SYMBOL}" ${DEFINES}
                "-I${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/amd-fsr1"
                "${CMAKE_CURRENT_SOURCE_DIR}/gpu/${FILENAME}"
        COMMAND ${CMAKE_COMMAND} "-DHEADER_FILE=${OUT}" -P "${CMAKE_CURRENT_SOURCE_DIR}/gpu/upscale/shaders/header.cmake"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/gpu/${FILENAME}" VERBATIM)
    list(APPEND BINE_UPSCALE_SHADER_HEADERS "${OUT}")
    set(BINE_UPSCALE_SHADER_HEADERS "${BINE_UPSCALE_SHADER_HEADERS}" PARENT_SCOPE)
endfunction()

add_bine_upscale_shader(upscale/shaders/fullscreen.vert fullscreen_vert)
add_bine_upscale_shader(upscale/shaders/camera_motion.comp camera_motion_comp)
add_bine_upscale_shader(upscale/shaders/camera_motion.comp camera_motion_debug_comp DEBUG_OVERLAY=1)
add_bine_upscale_shader(upscale/shaders/vbao.comp vbao_comp)
add_bine_upscale_shader(upscale/shaders/vbao_blur.comp vbao_blur_comp)
add_bine_upscale_shader(upscale/shaders/vbao_blur.comp vbao_blur_rgba_comp OUTPUT_RGBA=1)
add_bine_upscale_shader(upscale/shaders/vbao_view.comp vbao_view_comp)
add_bine_upscale_shader(upscale/shaders/upscale_merge.comp upscale_merge_comp)
add_bine_upscale_shader(upscale/shaders/upscale_reactive.comp upscale_reactive_comp)
add_bine_upscale_shader(upscale/shaders/taa.comp taa_comp)
add_bine_upscale_shader(upscale/shaders/taa_sharpen.comp taa_sharpen_comp)
add_bine_upscale_shader(upscale/shaders/taa_sharpen.comp taa_sharpen_ldr_comp LDR_OUTPUT=1)
add_bine_upscale_shader(upscale/shaders/fsr1_easu.comp fsr1_easu_comp)
add_bine_upscale_shader(upscale/shaders/fsr4_color.comp fsr4_decode_comp)
add_bine_upscale_shader(upscale/shaders/fsr4_color.comp fsr4_encode_comp ENCODE=1)
add_bine_upscale_shader(upscale/shaders/fsr4_color.comp fsr4_encode_to_ui_comp ENCODE_TO_UI=1)
add_bine_upscale_shader(upscale/shaders/fsr4_reactive.comp fsr4_reactive_comp)
add_bine_upscale_shader(upscale/shaders/fg_display_lut.comp fg_display_lut_comp)
add_bine_upscale_shader(upscale/shaders/smaa.comp smaa_edges_comp PASS=0)
add_bine_upscale_shader(upscale/shaders/smaa.comp smaa_weights_comp PASS=1)
add_bine_upscale_shader(upscale/shaders/smaa.comp smaa_blend_comp PASS=2)
add_bine_upscale_shader(upscale/shaders/depth_resample.frag depth_resample_frag)
add_bine_upscale_shader(upscale/shaders/depth_resample.frag depth_stencil_resample_frag HAS_STENCIL=1)
add_bine_upscale_shader(upscale/shaders/depth_resample.frag depth_stencil_bits_frag STENCIL_BITS=1)

set(BINE_FFX_GPU_DIR "${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/fsr-vulkan/upstream/ffx-1.1.4/sdk/include/FidelityFX/gpu")
file(GLOB_RECURSE BINE_FFX_OWN_HEADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/gpu/upscale/shaders/ffx/*.h")
function(add_bine_ffx_shader FILENAME SHADER_NAME)
    set(OUT "${BINE_OWN_SHADER_DIR}/${SHADER_NAME}.h")
    string(TOUPPER "${SHADER_NAME}" SYMBOL)
    set(DEFINES ${ARGN})
    list(TRANSFORM DEFINES PREPEND "-D")
    add_custom_command(OUTPUT "${OUT}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${BINE_OWN_SHADER_DIR}"
        COMMAND ${GLSLANG_COMPILER} --target-env vulkan1.2 -S comp -Os -o "${OUT}" --vn "${SYMBOL}"
                -DFFX_GPU=1 -DFFX_GLSL=1 ${DEFINES}
                "-I${CMAKE_CURRENT_SOURCE_DIR}/gpu/upscale/shaders/ffx" "-I${BINE_FFX_GPU_DIR}"
                "${CMAKE_CURRENT_SOURCE_DIR}/gpu/${FILENAME}"
        COMMAND ${CMAKE_COMMAND} "-DHEADER_FILE=${OUT}" -P "${CMAKE_CURRENT_SOURCE_DIR}/gpu/upscale/shaders/header.cmake"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/gpu/${FILENAME}" ${BINE_FFX_OWN_HEADERS} VERBATIM)
    list(APPEND BINE_UPSCALE_SHADER_HEADERS "${OUT}")
    set(BINE_UPSCALE_SHADER_HEADERS "${BINE_UPSCALE_SHADER_HEADERS}" PARENT_SCOPE)
endfunction()

add_bine_ffx_shader(upscale/shaders/ffx/of_v5.comp ffx_of_v5 FFX_HALF=0 FFX_OPTICALFLOW_OPTION_HDR_COLOR_INPUT=0)
add_bine_ffx_shader(upscale/shaders/ffx/of_v5.comp ffx_of_v5_hdr FFX_HALF=0 FFX_OPTICALFLOW_OPTION_HDR_COLOR_INPUT=1)
add_bine_ffx_shader(upscale/shaders/ffx/of_v5.comp ffx_of_v5_16 FFX_HALF=1 FFX_OPTICALFLOW_OPTION_HDR_COLOR_INPUT=0)
add_bine_ffx_shader(upscale/shaders/ffx/of_v5.comp ffx_of_v5_16_hdr FFX_HALF=1 FFX_OPTICALFLOW_OPTION_HDR_COLOR_INPUT=1)
add_bine_ffx_shader(upscale/shaders/ffx/of_v5.comp ffx_of_v5_fast FFX_HALF=0 FFX_OPTICALFLOW_OPTION_HDR_COLOR_INPUT=0 BB_OF_LEVEL0_PREDICT=1)
add_bine_ffx_shader(upscale/shaders/ffx/of_v5.comp ffx_of_v5_hdr_fast FFX_HALF=0 FFX_OPTICALFLOW_OPTION_HDR_COLOR_INPUT=1 BB_OF_LEVEL0_PREDICT=1)
add_bine_ffx_shader(upscale/shaders/ffx/of_v5.comp ffx_of_v5_16_fast FFX_HALF=1 FFX_OPTICALFLOW_OPTION_HDR_COLOR_INPUT=0 BB_OF_LEVEL0_PREDICT=1)
add_bine_ffx_shader(upscale/shaders/ffx/of_v5.comp ffx_of_v5_16_hdr_fast FFX_HALF=1 FFX_OPTICALFLOW_OPTION_HDR_COLOR_INPUT=1 BB_OF_LEVEL0_PREDICT=1)
add_bine_ffx_shader(upscale/shaders/ffx/fi_interpolation.comp ffx_fi_interpolation FFX_HALF=0)
add_bine_ffx_shader(upscale/shaders/ffx/fi_interpolation.comp ffx_fi_interpolation_check FFX_HALF=0 BB_FI_HARDWARE_BILINEAR=2)

add_custom_target(bine_upscale_shaders DEPENDS ${BINE_UPSCALE_SHADER_HEADERS})

# Platform-neutral translator core + SPIR-V backend (`bine_shader_core`).
set(SHADER_CORE_SOURCES
    gpu/shader/core/resource_binding_desc.h
    gpu/shader/core/shader_c_abi.cpp
    gpu/shader/core/shader_c_abi.h
    gpu/shader/core/shader_interfaces.h
    gpu/shader/core/stage_interface_desc.h
    gpu/shader/v2/host.cpp
    gpu/shader/v2/host.h
    gpu/shader/v2/inject.cpp
    gpu/shader/v2/inject.h
    gpu/shader/v2/inject_eval.cpp
    gpu/shader/v2/validate.cpp
    gpu/shader/v2/validate.h
    gpu/shader/v2/plan/wave_plan.cpp
    gpu/shader/v2/plan/wave_plan.h
    gpu/shader/v2/plan/motion_plan.cpp
    gpu/shader/v2/plan/motion_plan.h
    gpu/shader/v2/plan/upscale_hints.cpp
    gpu/shader/v2/plan/upscale_hints.h
    gpu/shader/v2/cfg/build.cpp
    gpu/shader/v2/cfg/cfg.h
    gpu/shader/v2/cfg/dominators.cpp
    gpu/shader/v2/cfg/dominators.h
    gpu/shader/v2/cfg/exec.cpp
    gpu/shader/v2/cfg/exec.h
    gpu/shader/v2/cfg/exec_lift.cpp
    gpu/shader/v2/cfg/exec_lift.h
    gpu/shader/v2/cfg/flow_inst.h
    gpu/shader/v2/cfg/loops.cpp
    gpu/shader/v2/cfg/loops.h
    gpu/shader/v2/cfg/natural_loops.cpp
    gpu/shader/v2/cfg/natural_loops.h
    gpu/shader/v2/cfg/scc.cpp
    gpu/shader/v2/cfg/scc.h
    gpu/shader/v2/cfg/state_machine.cpp
    gpu/shader/v2/cfg/structure.cpp
    gpu/shader/v2/cfg/structure.h
    gpu/shader/v2/cfg/structure_internal.h
    gpu/shader/v2/cfg/structure_tree.cpp
    gpu/shader/v2/ir/convert.cpp
    gpu/shader/v2/ir/dominance.cpp
    gpu/shader/v2/ir/dominance.h
    gpu/shader/v2/ir/dump.cpp
    gpu/shader/v2/ir/dump.h
    gpu/shader/v2/ir/integer_interpolation.cpp
    gpu/shader/v2/ir/integer_interpolation.h
    gpu/shader/v2/ir/local_predicate.cpp
    gpu/shader/v2/ir/opt.cpp
    gpu/shader/v2/ir/local_predicate.h
    gpu/shader/v2/ir/mem.h
    gpu/shader/v2/ir/op.cpp
    gpu/shader/v2/ir/op.h
    gpu/shader/v2/ir/order.cpp
    gpu/shader/v2/ir/phi.cpp
    gpu/shader/v2/ir/phi.h
    gpu/shader/v2/ir/program.cpp
    gpu/shader/v2/ir/program.h
    gpu/shader/v2/ir/register_model.h
    gpu/shader/v2/ir/rename.cpp
    gpu/shader/v2/ir/rename.h
    gpu/shader/v2/ir/type.cpp
    gpu/shader/v2/ir/type.h
    gpu/shader/v2/ir/uses.cpp
    gpu/shader/v2/ir/uses.h
    gpu/shader/v2/ir/var.cpp
    gpu/shader/v2/spirv/spirv_alu.cpp
    gpu/shader/v2/spirv/spirv_atomic.cpp
    gpu/shader/v2/spirv/spirv_aux.cpp
    gpu/shader/v2/spirv/spirv_aux.h
    gpu/shader/v2/spirv/spirv_backend.h
    gpu/shader/v2/spirv/spirv_builder.h
    gpu/shader/v2/spirv/spirv_control.cpp
    gpu/shader/v2/spirv/spirv_conv.cpp
    gpu/shader/v2/spirv/spirv_generate.cpp
    gpu/shader/v2/spirv/spirv_inject.cpp
    gpu/shader/v2/spirv/spirv_interface.cpp
    gpu/shader/v2/spirv/spirv_lane_region.cpp
    gpu/shader/v2/spirv/spirv_memory.cpp
    gpu/shader/v2/spirv/spirv_motion.cpp
    gpu/shader/v2/spirv/spirv_resource.cpp
    gpu/shader/v2/spirv/spirv_state_machine.cpp
    gpu/shader/v2/spirv/spirv_value.cpp
    gpu/shader/v2/spirv/spirv_wave.cpp
    gpu/shader/v2/spirv/spirv_wave_sync.cpp)
add_library(bine_shader_core STATIC ${SHADER_CORE_SOURCES})
add_library(bine::shader_core ALIAS bine_shader_core)
set_target_properties(bine_shader_core PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    EXPORT_NAME shader_core)
target_include_directories(bine_shader_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/gpu>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/bine-core>)
target_compile_definitions(bine_shader_core PRIVATE NDEBUG)
target_link_libraries(bine_shader_core PUBLIC Vulkan::Headers fmt::fmt sirit)
if (SPIRV_TOOLS_FOUND)
    target_link_libraries(bine_shader_core PUBLIC PkgConfig::SPIRV_TOOLS)
    target_compile_definitions(bine_shader_core PUBLIC BB_HAVE_SPIRV_TOOLS=1)
endif()

# Platform-neutral core runtime shared library (`libbine_core.so`).
file(GLOB BINE_COMMON_SOURCES CONFIGURE_DEPENDS gpu/common/*.cpp gpu/common/logging/*.cpp)
list(FILTER BINE_COMMON_SOURCES EXCLUDE REGEX "/gpu/common/(assert|decoder)\\.cpp$")
set(BINE_CAPTURE_SOURCES
    gpu/capture/binecap.cpp
    gpu/capture/binecap_file.cpp
    gpu/capture/binecap_header.cpp
    gpu/capture/binecap_serialize.cpp
    gpu/capture/btrace.cpp
    gpu/capture/image_diff.cpp)
set(BINE_VULKAN_SOURCES
    gpu/vulkan/vk_common.cpp
    gpu/vulkan/platform.cpp
    gpu/vulkan/nv_emulation.cpp
    gpu/vulkan/shader_module.cpp
    gpu/vulkan/timeline.cpp
    gpu/vulkan/command_pool.cpp
    gpu/vulkan/descriptor_heap.cpp
    gpu/vulkan/staging_pool.cpp
    gpu/vulkan/swapchain.cpp
    gpu/vulkan/instance.cpp
    gpu/vulkan/gpu_vulkan_c_abi.cpp)
set_source_files_properties(${BINE_VULKAN_SOURCES} PROPERTIES
    COMPILE_OPTIONS "$<$<NOT:$<BOOL:${WIN32}>>:-fvisibility=hidden;-fvisibility-inlines-hidden>")
set(BINE_UPSCALE_SOURCES
    gpu/capture/frame_dumper.cpp
    gpu/capture/renderdoc_capture.cpp
    gpu/upscale/ffx_shaders.cpp
    gpu/upscale/fg_profile.cpp
    gpu/upscale/fsr411/fsr411.cpp
    gpu/upscale/gpu_upscale_c_abi.cpp
    gpu/upscale/upscaler_hints.cpp
    gpu/upscale/v2_camera_tracker.cpp
    gpu/upscale/vk_camera_motion.cpp
    gpu/upscale/vk_dlss.cpp
    gpu/upscale/vk_frame_generation.cpp
    gpu/upscale/vk_fsr4.cpp
    gpu/upscale/vk_fsr_amd.cpp
    gpu/upscale/vk_object_motion.cpp
    gpu/upscale/vk_scene_resolution.cpp
    gpu/upscale/vk_smaa.cpp
    gpu/upscale/vk_temporal_upscaler.cpp
    gpu/upscale/vk_vbao.cpp)
set_source_files_properties(${BINE_UPSCALE_SOURCES} PROPERTIES
    COMPILE_OPTIONS "$<$<NOT:$<BOOL:${WIN32}>>:-fvisibility=hidden;-fvisibility-inlines-hidden>")
set(BINE_GPU_RESOURCES_SOURCES
    gpu/memory/coherence.cpp
    gpu/buffers/buffer.cpp
    gpu/buffers/fault_buffer.cpp
    gpu/textures/format_class.cpp
    gpu/textures/host_image.cpp
    gpu/textures/image_view_sampler.cpp
    gpu/textures/blitter_tiler.cpp
    gpu/textures/view_trace.cpp
    gpu/textures/texture_replace.cpp
    gpu/resources/gpu_resources_c_abi.cpp)
set_source_files_properties(${BINE_GPU_RESOURCES_SOURCES} PROPERTIES
    COMPILE_OPTIONS "$<$<NOT:$<BOOL:${WIN32}>>:-fvisibility=hidden;-fvisibility-inlines-hidden>")
set(BINE_GPU_RENDER_SOURCES
    gpu/render/bindless.cpp
    gpu/render/direct_submit_batch.cpp
    gpu/render/disk_blob_store.cpp
    gpu/render/gpl_pipeline_cache.cpp
    gpu/render/gpl_spirv_cache.cpp
    gpu/render/gpu_render_c_abi.cpp
    gpu/render/pipeline_gpl.cpp
    gpu/render/scheduler_core.cpp
    gpu/render/submit_coalescer.cpp
    gpu/render/submit_mutex.cpp
    gpu/render/vk_breadcrumbs.cpp
    gpu/render/vk_game_secondaries.cpp
    gpu/render/vk_low_latency.cpp
    gpu/render/vk_submit_sync.cpp)
set_source_files_properties(${BINE_GPU_RENDER_SOURCES} PROPERTIES
    COMPILE_OPTIONS "$<$<NOT:$<BOOL:${WIN32}>>:-fvisibility=hidden;-fvisibility-inlines-hidden>")
set(BINE_CORE_SUPPORT_SOURCES
    ${BINE_COMMON_SOURCES}
    ${BINE_CAPTURE_SOURCES}
    gpu/memory/chunk_epoch.cpp
    gpu/render/bindless_index_pool.cpp
    gpu/render/pass_journal_state.cpp
    gpu/textures/image_content.cpp
    gpu/shim/bine_host_bridge.cpp
    gpu/shim/bine_frontend_loader.cpp
    gpu/shim/bbport_settings.cpp
    gpu/shim/bbport_contributors.cpp
    gpu/shim/bbport_mod_sig.cpp
    gpu/shim/bbport_wait_trace.cpp)

add_library(bine_core_internal STATIC EXCLUDE_FROM_ALL ${BINE_CORE_SUPPORT_SOURCES})
set_target_properties(bine_core_internal PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
target_include_directories(bine_core_internal PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
# The root for quoted includes only (-iquote), as for bine_core: its VERSION file would answer
# #include <version> on case-insensitive disks (macOS).
target_compile_options(bine_core_internal PUBLIC -iquote ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(bine_core_internal PRIVATE NDEBUG VK_ENABLE_BETA_EXTENSIONS)
target_compile_options(bine_core_internal PRIVATE -Wno-deprecated-declarations -Wno-missing-field-initializers)
target_link_libraries(bine_core_internal PUBLIC
    Vulkan::Headers fmt::fmt Threads::Threads
    PRIVATE Boost::headers PkgConfig::XXHASH miniz::miniz tsl::robin_map ${CMAKE_DL_LIBS})

add_library(bine_core SHARED
    ${BINE_CORE_SUPPORT_SOURCES}
    ${BINE_VULKAN_SOURCES}
    ${BINE_UPSCALE_SOURCES}
    ${BINE_GPU_RESOURCES_SOURCES}
    ${BINE_GPU_RENDER_SOURCES})
add_library(bine::core ALIAS bine_core)
add_dependencies(bine_core bine_upscale_shaders)
target_include_directories(bine_core PRIVATE "${BINE_SHADER_INCLUDE}")
set_target_properties(bine_core PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    OUTPUT_NAME "bine_core"
    EXPORT_NAME core)
target_include_directories(bine_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/gpu>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/bine-core>)
# The repository root for quoted includes only (-iquote): it holds VERSION, which on
# case-insensitive disks (macOS) would otherwise answer #include <version>.
target_compile_options(bine_core PUBLIC $<BUILD_INTERFACE:-iquote${CMAKE_CURRENT_SOURCE_DIR}>)
target_compile_definitions(bine_core PRIVATE NDEBUG VK_ENABLE_BETA_EXTENSIONS)
target_compile_options(bine_core PRIVATE -Wno-deprecated-declarations -Wno-missing-field-initializers)
if (APPLE)
    # Apple's linker has no version scripts: the same exports from cmake/bine_core.map as an
    # exported-symbols list (C names with a leading underscore). It reports undefined symbols
    # by default (no --no-undefined) and binds a dylib's own calls directly.
    file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/bine_core.map" bine_core_map_lines)
    set(bine_core_exports "")
    foreach(line IN LISTS bine_core_map_lines)
        if (line MATCHES "^[ \t]*([A-Za-z_][A-Za-z0-9_]*);")
            string(APPEND bine_core_exports "_${CMAKE_MATCH_1}\n")
        endif()
    endforeach()
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/bine_core.exports" "${bine_core_exports}")
    set_property(TARGET bine_core APPEND PROPERTY
        LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/bine_core.map")
    target_link_options(bine_core PRIVATE
        -Wl,-u,_bine_shader_core_get_api
        "-Wl,-exported_symbols_list,${CMAKE_CURRENT_BINARY_DIR}/bine_core.exports")
elseif (NOT WIN32)
    set_property(TARGET bine_core APPEND PROPERTY
        LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/bine_core.map")
    target_link_options(bine_core PRIVATE
        -Wl,--no-undefined
        -Wl,-Bsymbolic-functions
        -Wl,-u,bine_shader_core_get_api
        "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/bine_core.map")
endif()
target_link_libraries(bine_core
    PUBLIC bine_shader_core Vulkan::Headers fmt::fmt Threads::Threads
    PRIVATE Boost::headers GPUOpen::VulkanMemoryAllocator PkgConfig::XXHASH miniz::miniz tsl::robin_map ${CMAKE_DL_LIBS}
            $<BUILD_INTERFACE:ffx-vulkan::portable> $<BUILD_INTERFACE:ffx-vulkan::fsr4-v07-vulkan>)

# Neutral tools.
add_executable(bine-host tools/bine_host.cpp gpu/shim/bine_frontend_loader.cpp)
target_compile_options(bine-host PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(bine-host PRIVATE gpu gpu/shim include)
target_link_libraries(bine-host PRIVATE bine_core ${CMAKE_DL_LIBS})

add_executable(bine-replay tools/bine_replay.cpp)
target_compile_options(bine-replay PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(bine-replay PRIVATE gpu gpu/shim include)
target_link_libraries(bine-replay PRIVATE bine_core_internal bine_core PkgConfig::XXHASH)
if (SPIRV_TOOLS_FOUND)
    target_link_libraries(bine-replay PRIVATE PkgConfig::SPIRV_TOOLS)
    target_compile_definitions(bine-replay PRIVATE BB_HAVE_SPIRV_TOOLS=1)
endif()

add_executable(bb-gpu-capabilities tools/gpu_capabilities.c)
set_target_properties(bb-gpu-capabilities PROPERTIES C_STANDARD 11 C_EXTENSIONS ON)
target_compile_options(bb-gpu-capabilities PRIVATE -Wall -Wextra -Werror)
target_link_libraries(bb-gpu-capabilities PRIVATE Vulkan::Vulkan PkgConfig::SDL3)

# Neutral tests (no PS4 frontend or Vulkan device required).
add_executable(shader-core-neutral-test tests/test_shader_core_neutral.cpp
    gpu/shader/v2/cfg/verify.cpp gpu/shader/v2/ir/interp.cpp)
target_compile_options(shader-core-neutral-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(shader-core-neutral-test PRIVATE gpu)
target_link_libraries(shader-core-neutral-test PRIVATE bine_shader_core sirit)

add_executable(frontend-dlopen-test tests/test_frontend_dlopen.cpp gpu/shim/bine_frontend_loader.cpp)
target_compile_options(frontend-dlopen-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_compile_definitions(frontend-dlopen-test PRIVATE BINE_PS4_MODULE_PATH="libbine_ps4.so")
target_include_directories(frontend-dlopen-test PRIVATE gpu gpu/shim include)
target_link_libraries(frontend-dlopen-test PRIVATE bine_core ${CMAKE_DL_LIBS})

add_executable(chunk-epoch-test tests/test_chunk_epoch.cpp)
target_compile_options(chunk-epoch-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(chunk-epoch-test PRIVATE gpu gpu/shim include)
target_link_libraries(chunk-epoch-test PRIVATE bine_core_internal bine_core)

add_executable(test_gpu_resources_abi
    tests/test_gpu_resources_abi.cpp
    tests/test_gpu_resources_abi_c99.c)
set_source_files_properties(tests/test_gpu_resources_abi_c99.c PROPERTIES
    COMPILE_OPTIONS "-std=c99;-pedantic;-Wall;-Wextra;-Werror")
target_compile_options(test_gpu_resources_abi PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-UNDEBUG -Wall -Wextra -Werror>)
target_include_directories(test_gpu_resources_abi PRIVATE gpu gpu/shim include)
target_link_libraries(test_gpu_resources_abi PRIVATE bine_core Vulkan::Headers miniz::miniz)

add_executable(settings-test tests/test_settings.cpp)
target_compile_options(settings-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_compile_options(settings-test PRIVATE -iquote ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(settings-test PRIVATE gpu gpu/shim)
target_link_libraries(settings-test PRIVATE bine_core_internal bine_core)

add_executable(contributors-test tests/test_contributors.cpp)
target_compile_options(contributors-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_compile_options(contributors-test PRIVATE -iquote ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(contributors-test PRIVATE gpu gpu/shim)
target_link_libraries(contributors-test PRIVATE bine_core_internal bine_core)

add_executable(mod-sig-test tests/test_mod_sig.cpp)
target_compile_options(mod-sig-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_compile_options(mod-sig-test PRIVATE -iquote ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(mod-sig-test PRIVATE gpu gpu/shim)
target_link_libraries(mod-sig-test PRIVATE bine_core_internal bine_core)

add_executable(ui-composition-test tests/test_ui_composition.cpp)
target_compile_options(ui-composition-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_compile_options(ui-composition-test PRIVATE -iquote ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(copy-shader-batch-test tests/test_copy_shader_batch.cpp)
target_compile_options(copy-shader-batch-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(copy-shader-batch-test PRIVATE gpu)

add_executable(layer-copyback-plan-test tests/test_layer_copyback_plan.cpp)
target_compile_options(layer-copyback-plan-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(layer-copyback-plan-test PRIVATE gpu gpu/shim)

add_executable(bindless-index-pool-test tests/test_bindless_index_pool.cpp)
target_compile_options(bindless-index-pool-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(bindless-index-pool-test PRIVATE gpu gpu/shim)
target_link_libraries(bindless-index-pool-test PRIVATE bine_core_internal bine_core tsl::robin_map)

add_executable(pass-journal-test tests/test_pass_journal.cpp)
target_compile_options(pass-journal-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(pass-journal-test PRIVATE gpu)
target_link_libraries(pass-journal-test PRIVATE bine_core_internal bine_core)

add_executable(image-content-test tests/test_image_content.cpp)
target_compile_options(image-content-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(image-content-test PRIVATE gpu gpu/shim)
target_link_libraries(image-content-test PRIVATE bine_core_internal bine_core)

add_executable(upscaler-support-test tests/test_upscaler_support.cpp)
target_compile_options(upscaler-support-test PRIVATE -UNDEBUG)
target_include_directories(upscaler-support-test PRIVATE gpu gpu/shim)
target_link_libraries(upscaler-support-test PRIVATE bine_core_internal bine_core)

add_executable(btrace-test tests/test_btrace.cpp)
target_compile_options(btrace-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(btrace-test PRIVATE gpu gpu/shim include)
target_link_libraries(btrace-test PRIVATE bine_core_internal bine_core PkgConfig::XXHASH)

add_executable(test_gpu_vulkan_abi
    tests/test_gpu_vulkan_abi.cpp
    tests/test_gpu_vulkan_abi_c99.c)
set_source_files_properties(tests/test_gpu_vulkan_abi_c99.c PROPERTIES
    COMPILE_OPTIONS "-std=c99;-pedantic;-Wall;-Wextra;-Werror")
target_compile_options(test_gpu_vulkan_abi PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-UNDEBUG -Wall -Wextra -Werror>)
target_include_directories(test_gpu_vulkan_abi PRIVATE gpu gpu/shim include)
target_link_libraries(test_gpu_vulkan_abi PRIVATE bine_core Vulkan::Headers)


add_executable(test_gpu_upscale_abi
    tests/test_gpu_upscale_abi.cpp
    tests/test_gpu_upscale_abi_c99.c)
set_source_files_properties(tests/test_gpu_upscale_abi_c99.c PROPERTIES
    COMPILE_OPTIONS "-std=c99;-pedantic;-Wall;-Wextra;-Werror")
target_compile_options(test_gpu_upscale_abi PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-UNDEBUG -Wall -Wextra -Werror>)
target_include_directories(test_gpu_upscale_abi PRIVATE gpu gpu/shim include)
target_link_libraries(test_gpu_upscale_abi PRIVATE bine_core Vulkan::Headers)
add_executable(test_pipeline_gpl tests/test_pipeline_gpl.cpp
    gpu/render/pipeline_gpl.cpp gpu/render/gpl_pipeline_cache.cpp
    gpu/render/gpl_spirv_cache.cpp gpu/render/disk_blob_store.cpp)
target_compile_options(test_pipeline_gpl PRIVATE -UNDEBUG -ffunction-sections -fdata-sections)
target_link_options(test_pipeline_gpl PRIVATE $<IF:$<PLATFORM_ID:Darwin>,-Wl$<COMMA>-dead_strip,-Wl$<COMMA>--gc-sections>)
target_include_directories(test_pipeline_gpl PRIVATE gpu gpu/shim include)
target_link_libraries(test_pipeline_gpl PRIVATE bine_core_internal Vulkan::Headers tsl::robin_map)
add_test(NAME test_pipeline_gpl COMMAND test_pipeline_gpl)



add_executable(test_gpu_render_abi
    tests/test_gpu_render_abi.cpp
    tests/test_gpu_render_abi_c99.c)
set_source_files_properties(tests/test_gpu_render_abi_c99.c PROPERTIES
    COMPILE_OPTIONS "-std=c99;-pedantic;-Wall;-Wextra;-Werror")
target_compile_options(test_gpu_render_abi PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-UNDEBUG -Wall -Wextra -Werror>)
target_include_directories(test_gpu_render_abi PRIVATE gpu gpu/shim include)
target_link_libraries(test_gpu_render_abi PRIVATE bine_core Vulkan::Headers)

enable_testing()
foreach(_t IN ITEMS
    shader-core-neutral-test
    chunk-epoch-test
    test_gpu_resources_abi
    settings-test
    contributors-test
    mod-sig-test
    ui-composition-test
    copy-shader-batch-test
    layer-copyback-plan-test
    bindless-index-pool-test
    pass-journal-test
    image-content-test
    upscaler-support-test
    btrace-test
    test_gpu_vulkan_abi
    test_gpu_upscale_abi
    test_gpu_render_abi)
    add_test(NAME ${_t} COMMAND ${_t})
endforeach()

if (BINE_INSTALL)
    set(_bine_core_export_targets bine_shader_core sirit bine_core)
    if (TARGET SPIRV-Headers AND NOT SIRIT_USE_SYSTEM_SPIRV_HEADERS)
        list(APPEND _bine_core_export_targets SPIRV-Headers)
    endif()
    install(TARGETS ${_bine_core_export_targets}
        EXPORT BineCoreTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    install(EXPORT BineCoreTargets
        FILE BineCoreTargets.cmake
        NAMESPACE bine::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/BineCore")

    # Licence texts: packaging/collect-licenses.sh in bine-ps4 looks for
    # share/licenses/bine first, so an installed prefix is self-contained.
    install(FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
        "${CMAKE_CURRENT_SOURCE_DIR}/NOTICE"
        "${CMAKE_CURRENT_SOURCE_DIR}/ADDITIONAL_TERMS.md"
        "${CMAKE_CURRENT_SOURCE_DIR}/AUTHORS.md"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/bine")
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/LICENSES/GPL-3.0-or-later.txt"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/bine/LICENSES")

    set(_bine_core_config_in "${CMAKE_CURRENT_SOURCE_DIR}/BineCoreConfig.cmake.in")
    if (NOT EXISTS "${_bine_core_config_in}")
        set(_bine_core_config_in "${CMAKE_CURRENT_BINARY_DIR}/BineCoreConfig.cmake.in")
        file(WRITE "${_bine_core_config_in}"
            "# SPDX-FileCopyrightText: Copyright 2026 bine contributors\n"
            "# SPDX-License-Identifier: LGPL-3.0-or-later\n"
            "@PACKAGE_INIT@\n\n"
            "include(CMakeFindDependencyMacro)\n"
            "find_dependency(Vulkan)\n"
            "find_dependency(fmt)\n"
            "find_dependency(Threads)\n"
            "if(@SIRIT_USE_SYSTEM_SPIRV_HEADERS@)\n"
            "    find_dependency(SPIRV-Headers)\n"
            "endif()\n"
            "if(@SPIRV_TOOLS_FOUND@)\n"
            "    find_dependency(PkgConfig)\n"
            "    pkg_check_modules(SPIRV_TOOLS IMPORTED_TARGET SPIRV-Tools)\n"
            "endif()\n\n"
            "include(\"\${CMAKE_CURRENT_LIST_DIR}/BineCoreTargets.cmake\")\n"
            "check_required_components(BineCore)\n")
    endif()

    configure_package_config_file(
        "${_bine_core_config_in}"
        "${CMAKE_CURRENT_BINARY_DIR}/BineCoreConfig.cmake"
        INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/BineCore")
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/BineCoreConfigVersion.cmake"
        VERSION "${PROJECT_VERSION}"
        COMPATIBILITY SameMinorVersion)
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/BineCoreConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/BineCoreConfigVersion.cmake"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/BineCore")

    install(FILES gpu/common/types.h
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/bine-core/common")
    install(DIRECTORY gpu/shader/core/
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/bine-core/shader/core"
        FILES_MATCHING PATTERN "*.h")
    install(FILES
        gpu/shader/v2/host.h
        gpu/shader/v2/inject.h
        gpu/shader/v2/validate.h
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/bine-core/shader/v2")
    install(FILES
        gpu/shader/v2/plan/motion_plan.h
        gpu/shader/v2/plan/upscale_hints.h
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/bine-core/shader/v2/plan")
    install(FILES
        gpu/shader/v2/ir/dump.h
        gpu/shader/v2/ir/program.h
        gpu/shader/v2/ir/op.h
        gpu/shader/v2/ir/type.h
        gpu/shader/v2/ir/mem.h
        gpu/shader/v2/ir/register_model.h
        gpu/shader/v2/ir/uses.h
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/bine-core/shader/v2/ir")
    install(DIRECTORY gpu/shader/v2/cfg/
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/bine-core/shader/v2/cfg"
        FILES_MATCHING PATTERN "*.h")
    install(FILES
        gpu/shader/v2/spirv/spirv_aux.h
        gpu/shader/v2/spirv/spirv_backend.h
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/bine-core/shader/v2/spirv")
    install(DIRECTORY gpu/third_party/sirit/include/sirit
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/bine-core")
    if (TARGET SPIRV-Headers AND NOT SIRIT_USE_SYSTEM_SPIRV_HEADERS)
        install(DIRECTORY gpu/third_party/sirit/externals/SPIRV-Headers/include/spirv
            DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/bine-core")
    endif()
endif()

add_executable(wave8-branchless-bda-readonly-ssbo-test
    tests/test_wave8_branchless_bda_readonly_ssbo.cpp)
target_compile_options(wave8-branchless-bda-readonly-ssbo-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(wave8-branchless-bda-readonly-ssbo-test PRIVATE gpu)
target_link_libraries(wave8-branchless-bda-readonly-ssbo-test PRIVATE bine_shader_core sirit)
add_test(NAME wave8-branchless-bda-readonly-ssbo-test
    COMMAND wave8-branchless-bda-readonly-ssbo-test)

add_executable(wave8-vgpr-sink-scoped-ballot-conv-test
    tests/test_wave8_vgpr_sink_scoped_ballot_conv.cpp
    gpu/shader/v2/cfg/verify.cpp gpu/shader/v2/ir/interp.cpp)
target_compile_options(wave8-vgpr-sink-scoped-ballot-conv-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(wave8-vgpr-sink-scoped-ballot-conv-test PRIVATE gpu)
target_link_libraries(wave8-vgpr-sink-scoped-ballot-conv-test PRIVATE bine_shader_core sirit)
add_test(NAME wave8-vgpr-sink-scoped-ballot-conv-test COMMAND wave8-vgpr-sink-scoped-ballot-conv-test)
