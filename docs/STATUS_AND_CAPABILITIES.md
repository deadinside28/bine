# Status and Capabilities (December 2026)

> **Russian version:** [STATUS_AND_CAPABILITIES.ru.md](STATUS_AND_CAPABILITIES.ru.md)

This document is an engineering snapshot of the `bine` graphics meta-engine and translation-layer ecosystem as of **December 2026**: completed C99 ABI isolation across all three repositories, verified Desktop PC and Steam Deck benchmarks, active execution/precompilation subsystems, and current limitations for contributors.

---

## 1. What Works Today

### 1.1. Completed 3-Repository C99 ABI & Symbol Isolation (December 2026)
- **`bine-sdk` (`ccb63cf`, `0BSD`):** 14 pure C99 ABI headers in `include/bine/` (`base.h`, `sdk.h`, `mod_api.h`, `dev_inspector.h`, `dev_module.h`, `frontend.h`, `frame_plugin.h`, `frame_pipeline_sdk.h`, `upscaler_backend_abi.h`, `shader_frontend_abi.h`, `gpu_vulkan_abi.h`, `gpu_resources_abi.h`, `gpu_upscale_abi.h`, `gpu_render_abi.h`).
- **`bine` (`0ded8b0`, `LGPL-3.0-or-later`; `layers/shader_mods/` `MIT`):** Standalone GPU core, shader translator core (`bine_shader_core`), and universal PC Vulkan layer. Enforced by `cmake/bine_core.map`, `libbine_core.so` exports **only 15 C symbols** (`bine_gpu_{vulkan,resources,upscale,render}_get_api`, `bine_shader_core_get_api`, `bine_core_host_register_{guest_memory,mod_host,game_hints,runtime_services}`, `bine_core_host_ensure_standalone_core_api`, and 5 VMA C functions `vmaCreateBuffer`, `vmaCreateImage`, `vmaDestroyBuffer`, `vmaDestroyImage`, `vmaInvalidateAllocation`) with **zero mangled `_Z*` C++ symbols**.
- **`bine-ps4` (`2b544cb`, `GPL-3.0-or-later`):** PS4 translation-layer frontend executing guest x86-64 code directly. Enforced by `cmake/bine_ps4.map`, `libbine_ps4.so` exports **only 4 C symbols** (`BineFrontendGetModule`, `bine_dev_register_module`, `bine_dev_register_export`, `bine_dev_log_stub`) and compiles with **zero `#include` of `bine` C++ headers**.

### 1.2. Verified December 2026 Benchmarks (Post-Split C99 ABI Build)

#### Desktop PC (`Ryzen 7 5700X3D + Radeon RX 7800 XT`, Native `2560×1080`, LTO)
- ***Bloodborne*:** **`86.4–87.9 FPS`** (`1% low` **`65.9 FPS`**, **`93.1%` D1** direct coverage, **`0`** steady-state shader/pipeline compiles; cold → warm startup **`+86 s → +50 s`**).
- ***inFAMOUS: Second Son* (Bridge scene, `12.3k` draws/frame):** Boots and renders cleanly with full HUD and `0` validation VUIDs (cold → warm startup **`+73 s → +26 s`**; steady-state throughput is currently gated by the `PA_CL_UCP_0` `stage_state_hash` compile storm).

#### Steam Deck (`1280×800`, FSR 3)
- ***Bloodborne*:** **`40.7 FPS`** (LTO) → **`42.8 FPS`** (peak **`43.0 FPS`**, LTO + PGO, **`91.7 µs/draw`**, **`−37.4%` CPU/draw**).
- ***inFAMOUS: Second Son* (Bridge scene, `12.3k` draws/frame):** **`5.2 FPS`**, clean scene rendering and full HUD, **`0`** GPU faults or resets.

### 1.3. D1 / R2 / Zero-CP Direct Execution & `V2Ready`
- **Zero-CP / D1 Fast Path (`BB_GAME_VK_DIRECT=1`):** Pre-dispatches descriptor and flat-argument preparation (`PREDISPATCH` lookahead & compact modes in `gpu/render/game_vk_prep_arena.cpp`), keeps compatible render passes open across pre-recorded secondary command buffers (`keep_open` via `Scheduler::CanAppendPreRecordedSecondaries`), executes Set 2 BDA page-table and GPU `T#`/`S#` table updates in `V2Ready::PreparePass`, and falls back automatically to the PM4 Stage A/B pipeline whenever a draw or compute packet falls outside D1 admission criteria.
- **`V2Ready` Shader Compression & Validation:** **20,221** offline corpus shaders (*Bloodborne* + *inFAMOUS*) compile to **100% valid SPIR-V** (`0` `spirv-val` errors) at both `subgroup_size=64` (AMD) and `subgroup_size=32` (NVIDIA); across 309 *Bloodborne* pixel shaders, instruction counts drop by **`−68%`** (`801k → 255k`).

### 1.4. 4-Cache GPL Shader Precompilation (`BB_SHADER_PRECOMPILE_GPL=1`)
- **Persistent 4-Cache Architecture:** `ShaderScanner` (`gpu/platforms/ps4/render/shader_scanner.cpp`) and `GplManager` (`gpu/render/pipeline_gpl.cpp`) persist four specialized disk caches per title without needing pre-baked `shader_recipes.bin`:
  1. `gpl_spirv_cache.bin` — background-scanned SPIR-V modules (`gpu/render/gpl_spirv_cache.cpp`);
  2. `gpl_spirv_runtime.bin` — runtime-specialized SPIR-V stage variants;
  3. `gpl_states.bin` — observed vertex/fragment/attachment GPL state tuples (`gpu/platforms/ps4/render/gpl_state_cache.cpp`);
  4. `gpl_pipelines.bin` — serialized driver pipeline cache blobs (`gpu/render/gpl_pipeline_cache.cpp`).
- **Two-Tier Linking:** Draws link in microseconds via `GplManager::LinkFast` (`0` in-level frame hitches) while background workers asynchronously upgrade hot combinations via full LTO `GplManager::LinkOptimized`.

### 1.5. Universal PC Vulkan Layer (`VkLayer_bine_shader_mods` / `VK_LAYER_BINE_implicit`)
- **RADV `VK_EXT_descriptor_heap` DRS (`DrsHeap` + `DrsSpirv::RewriteHeapTable`):** Full dynamic resolution scaling on modern DXVK/VKD3D-Proton + RADV `VK_EXT_descriptor_heap` without hiding the heap extension—using FNV-1a descriptor-word hashing into dual 64-entry **PRE/POST** BDA `TableBuffer`s (`layers/shader_mods/drs_heap.cpp`), synthetic `std140` UBO descriptor aliasing (`layers/shader_mods/drs_spirv.cpp`), negative fragment mip bias (`DrsHeap::MipBiasAddress`), mapped-UBO projection jitter (`DrsProjJitter::SubmitAndPatch`), and `DrsHeap::RestoreAppHeapState`.
- **End-to-End PC Game Support:** Verified on DX11 → DXVK → RADV `VK_EXT_descriptor_heap` workloads (*Metaphor: ReFantazio*, `layers/shader_mods/tests/test_upscaler_metaphor.cpp`) with `libbine_upscaler.so` + `libbine_upscaler_fsr3.so` (FSR 3.1.4), crisp 1:1 offscreen/onscreen UI (`drs_ui_layers_native`), and `0` VUIDs under `VK_LAYER_KHRONOS_validation`. See [PC_VULKAN_LAYER.md](PC_VULKAN_LAYER.md) and [UPSCALER_INTEGRATION_PATHS.md](UPSCALER_INTEGRATION_PATHS.md).

### 1.6. Mod SDK, Tooling & Windows Cross-Compilation
- **Mod System & Overlay:** TOML manifests, texture replacement (`gpu/textures/texture_replace.cpp`), V2 shader DSL injections (`gpu/shader/v2/inject.cpp`), Lua scripting, Ed25519 package signing (`gpu/shim/bbport_mod_sig.cpp`), and live Frame Debugger (`F8` / `Insert`).
- **Windows Cross-Compilation:** Clean `x86_64-w64-mingw32` builds across core and frontend targets (`0` Linux-only dependencies).

---

## 2. Current Limitations & High-Impact Contributor Targets

| Area | Current Status / Limitation |
|---|---|
| **`PA_CL_UCP_0..5` & `stage_state_hash` Compile Storm** | `VertexStageHash` (`gpu/platforms/ps4/render/stage_state_hash.h`) currently hashes user clip-plane equations (`PA_CL_UCP_0..5`) into `stage_state_hash`. In *inFAMOUS: Second Son*, per-frame clip-plane updates continuously spawn new VS SPIR-V variants. Moving clip planes to a dynamic UBO/push slot + `VK_EXT_extended_dynamic_state3` clip-enable mask is the #1 FPS unlock for *inFAMOUS*. |
| **`plan_dynamic` Descriptor Shapes** | Read-only dynamic constant/buffer descriptors run on Ready via `BB_V2_READY_DYNAMIC_BDA` (`default 1`), but writable or non-linear dynamic resource uses (`plan_dynamic` in `gpu/render/shader_v2.cpp`) still refuse `V2Ready` and fall back to slower binding paths. |
| **Vertex-Stage `sampler:vgpr`** | Vertex shaders indexing `S#` sampler descriptors dynamically from a VGPR (`sampler:vgpr` in `gpu/platforms/ps4/shader/v2/plan/build.cpp`) refuse `V2Ready`; lowering via subgroup-uniform `readfirstlane` waterfall loops or bindless sampler indexing remains open. |
| **Compute & `DrawIndexIndirect` in D1** | Direct compute dispatches (~920/frame on the *inFAMOUS* bridge) and `DrawIndexIndirect` (`rec_indirect`) are not yet recorded on the D1 secondary fast path and fall back to PM4 Stage B. |
| **Selective `Wave32` on RDNA2 (Steam Deck)** | Generates 100% valid SPIR-V across 20,221 shaders and powers NVIDIA (`subgroup_size=32`), but measures `−1.36%` slower on RDNA2 Steam Deck; kept `default 0` on RDNA2. |
| **Optical Flow in Frame Generation** | `gpu/upscale/shaders/ffx/of_v5.comp` takes a disproportionate share of the FG frame budget on handhelds and is disabled by default (`BB_FG_OPTICAL_FLOW=0`) without visual loss; external optical-flow plugins connect via `BINE_FRAME_CHANNEL_OPTICAL_FLOW_HINT`. |

---

## 3. Supported Hardware & Environments

- **Linux (Desktop PC & Steam Deck / SteamOS):** Primary target (Mesa `RADV` Vulkan 1.3+, `VK_EXT_graphics_pipeline_library`, `VK_EXT_descriptor_heap`, SDL3, AppImage packaging).
- **NVIDIA GPUs:** Validated against the NVIDIA Turing limit profile (`BB_EMULATE_NV_LIMITS=turing` in `gpu/vulkan/nv_emulation.cpp`: `subgroup_size=32`, `VK_KHR_fragment_shader_barycentric`, no `VK_AMD_*` extensions) with DLSS Super Resolution & Frame Generation bridge (`gpu/dlss_bridge/`).
- **Windows:** Supported build target (`gpu/vulkan/platform.cpp`, `gpu/platform/win32/`, desktop launcher and packaging).
