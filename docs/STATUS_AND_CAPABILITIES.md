# Status and Capabilities (November 2026)

> **Russian version:** [STATUS_AND_CAPABILITIES.ru.md](STATUS_AND_CAPABILITIES.ru.md)

This document provides an honest engineering snapshot of `bine` as of November 2026: what works today, what did not pan out or remains gated behind experimental flags, and what the runtime supports out of the box.

---

## 1. What Works Today

### Bloodborne on Steam Deck (15 W TDP, AC Power, 2026-11-26)
- **Performance (`640×400 → 1280×800`, 11 optimizations in `default 1`):**
  - `LTO` without PGO: **`44.7 FPS`** (`FPS_MEDIAN6`, `.sum` **`42.60 FPS`**).
  - With fresh **`LTO + BB-Deck PGO`** (A/B 3 pairs `A B B A A B`):
    - **Base `FPS_MEDIAN6`:** **`47.2 FPS`** (`.sum` **`46.85 FPS`**, peak **`47.9 FPS`**; **`+5.6%`** / **`+10.0%`** over no-PGO).
    - **FSR 3.1:** **`46.95 FPS`**.
    - **FSR 4.1.2 `lite_lossy`:** **`41.30 FPS`** median (peak **`42.9 FPS`**).
    - **FSR 4.1.2 `lite_lossy` + Frame Generation (`BB_FG_OPTICAL_FLOW=0`):** **`38.30 base / ~76.6 presented FPS`**.
- **D1 Direct Executor (`BB_GAME_VK_DIRECT=1`):** Covers **95.7%–96.9%** of draws in Bloodborne without Stage A/B fallback, with `0` pipeline/register mismatches under `DIRECT=verify` and `0` `GPU_RESET`.
- **`v2 Ready` Shader Compression:** `ps bb10e440` reduced from **`6,633 → 1,154` instructions** (`29.0 → 6.3 KiB`, branches **`319 → 2`**); across 309 PS: **`801k → 255k` instructions (`−68%`)**, shaders `>32 KiB`: **`54 → 3`**.
- **HostPrep v2 (`BB_GAME_VK_DIRECT_HOST_PREP_V2=1`) & DrawCacheOpt:** Cuts `ready_flat_prep` compute dispatch time (`cs fefebf9f`) by **52%–83%** (`1.12–3.56 ms → 0.55–0.60 ms/frame`), reduces `DrawCache` misses by **64.2%** (`75.3% → 91.2%`), and cuts `record_draw` CPU time by **`2.1 µs/draw`**.

### inFAMOUS Second Son (Steam Deck & PC)
- **Shader Translator v2:** **10,374** inFAMOUS programs scanned; **100%** valid SPIR-V at both `subgroup_size=64` (AMD) and `subgroup_size=32` (NVIDIA) with **`0` `spirv-val` errors**.
- **Steam Deck (Bridge, 13k draws/frame):** **`6.3 FPS`** (heavily CPU-bound).
- **Vulkan Validation, NVIDIA Turing & DCC (`PC`):** Runs on PC with **`0` VUIDs** under `VK_LAYER_KHRONOS_validation` and **`0` errors** under `BB_EMULATE_NV_LIMITS=turing`. `BB_IMAGE_DCC_RT=1` achieves **100% DCC (`48/48`)** at `960×540` and **`35/43`** at `1280×720`.
- **CPU Relief on PC:** Enabling the 9-flag D1 stack without `HOOK_DIRECT` (`NOHOOK_9`) cuts `bb:GpuComm` thread load by **−11.3 to −12.2 percentage points** (`73.8%–80.2% → 62.5%–68.0%`).
- *(For the detailed inFAMOUS tunnel and bridge bottleneck audit, see [GAMES_INFAMOUS.md](https://github.com/deadinside28/bine-ps4/blob/main/docs/GAMES_INFAMOUS.md).)*

### Mod SDK (`v1..v2`) & Developer Tooling
- **C99 SDK (`bine-sdk`):** `include/bine/{sdk,mod_api,dev_inspector,dev_module,frame_plugin,upscaler_backend_abi,frontend}.h` (plus legacy `frame_pipeline_sdk.h`, `0BSD`) for external HLE dev modules (`BB_DEV_MODULES`), draw semantic queries, live shader injection parameters, unified frame plugins, and dynamic `dlopen`/`LoadLibrary` loading of standalone `libbine_ps4.so` via `BineFrontendGetModule`.
- **Mod System:** TOML manifests (`mod.toml` / `enabled.toml`), texture replacement, custom post-processing passes (`mod_passes`), `v2` shader DSL injections (`*.inject.glsl` with `vertex_pos` and `mod_params[0..3]`), Lua scripting, and Ed25519 package signing.
- **In-Game Overlay & Frame Debugger (`F8`):** Inspects draw calls, semantic badges (`[Scene3D]`, `[Skinned]`, `[Instanced]`, `[Translucent]`, `[SurfaceUV]`), and exports mod templates.

### Universal PC Vulkan Layer (`VkLayer_bine_shader_mods`, non-PS4 games — *WIP*)
- **Upscaler replacement & injection (`libbine_upscaler.so`, *in active development*):** Works independently of PS4 frontends on regular Vulkan / DXVK / VKD3D-Proton PC games. Supports shader mods, Dynamic Resolution Scaling (DRS) viewport/UV rewriting, negative DXVK viewport heights `(0, H, W, -H)`, `VK_EXT_graphics_pipeline_library` (nested and mixed stage/library pipelines), `VK_KHR_maintenance5` inline `VkShaderModuleCreateInfo`, `vkCmdPushDescriptorSetWithTemplate*`, fail-safe frame verdict veto (`BINE_DRS_UNRESOLVED_VETO=1`), and hiding `VK_EXT_descriptor_heap` during DRS.
- **RT Denoiser replacement (`libbine_rt_denoiser.so`, *in active development*):** Built on the same frame-plugin and shader-catalog (`bine-shader-catalog` / `intercept_roles`) pipeline to intercept ray-tracing denoising passes in non-PS4 PC games and swap them with custom/lighter denoisers.
- **Verification:** All layer regression suites (`test_drs_viewport` including `verdict` mode, `test_classify`, `test_layer_catalog`, `test_descriptor_advanced`, `test_upscaler_metaphor`, `test_frame_pipeline_sdk`) pass under `VK_LAYER_KHRONOS_validation` with **`0` VUIDs**; live stabilization across real DXVK/VKD3D titles is in active progress.

### GPL Shader Precompilation (`VK_EXT_graphics_pipeline_library`, `BB_SHADER_PRECOMPILE_GPL=1` by default)
- **Recipe-free pipeline:** 4-part `GplManager` libraries (`LinkFast ~5.5–9.3 µs`), `V2FrontEndCache`, game-agnostic `v2_stage_synth`, and `ShaderScanner` backed by `gpl_spirv_cache.bin` + `gpl_states.bin` (non-blocking 5 s periodic flush) without `shader_recipes.bin`.
- **Bloodborne on Steam Deck (clean cache, no recipes):** Non-blocking background cold scan (`BB_SHADER_PRECOMPILE_SYNC=0`, ~53–56 s across 9,847 programs); **warm startup in `1.28 s`** (2,642 entries, ~40× faster than cold scan), **`0` in-level shader/pipeline compiles**, and `0` `GPU_RESET`.
- **inFAMOUS Second Son (PC):** `0` new VUIDs under `VK_LAYER_KHRONOS_validation`, async recipe-free startup, and valid `gpl_states.bin` persistence.

### Windows Cross-Compilation (`x86_64-w64-mingw32`)
- **Clean Build:** `bb-probe.exe` cross-compiles cleanly with `x86_64-w64-mingw32` (**`0` Linux dependencies**).

---

## 2. What Did NOT Pan Out & Current Limitations

| Area | Honest Status / Limitation |
|---|---|
| **Selective `Wave32` on RDNA2 (Steam Deck)** | `BB_V2_STRUCTURED_EXEC` + `BB_V2_STRUCTURED_EXEC_LOOP` + `BB_V2_AUTO_WAVE32_SELECTIVE` produce 100% valid SPIR-V across 20,221 shaders, but on RDNA2 Deck (Bloodborne, `1600 MHz`) `Wave32` is still **−1.36%** slower (`36.80 → 36.30 FPS`). Kept `default 0` on RDNA2; remains valuable for NVIDIA (`subgroup_size=32`). |
| **Optical Flow in Frame Generation** | FSR 3.1 Optical Flow consumed a major share of the FG budget (up to **~44%** of FG time in earlier profiling; `~0.39 ms/frame` on PC 720p→1080p). Disabled via `BB_FG_OPTICAL_FLOW=0` without visual degradation; FG needs particle/translucent motion vectors and HUD-less output instead. |
| **Compute & `DrawIndexIndirect` in D1** | Not yet on the D1 direct path. Compute dispatches (~920/frame in inFAMOUS bridge) and `DrawIndexIndirect` (`rec_indirect = 31k` per 120 frames in inFAMOUS bridge) still fall back to Stage B. |
| **`HOOK_DIRECT` (`BB_GAME_VK_DIRECT_HOOK_DIRECT`)** | Works cleanly on Bloodborne (`100%` direct, `−51.4 pp` total CPU, `−0.45 W`), and `no_ab` on inFAMOUS was recovered to `94.0%`, kept **`default 0`** until broader multi-title validation is complete. |
| **Universal PC Vulkan Layer (Upscalers & RT Denoisers — *WIP*)** | In active stabilization on real DXVK/VKD3D PC titles. When descriptor bindings cannot be attributed (`sampled.empty()`), 2D sampling is left unscaled and `BINE_DRS_UNRESOLVED_VETO=1` falls back cleanly to native; full MRT/R11G11B10 DRS chains and RT denoiser swap profiles are under active development. |
| **Shader Precompilation (GPL)** | Enabled by default (`BB_SHADER_PRECOMPILE_GPL=1`) on drivers supporting `VK_EXT_graphics_pipeline_library` (`1.28 s` warm startup, `0` in-level compiles). First cold launch runs a background scan (~53–56 s on Steam Deck); a `VK_EXT_shader_object` path for non-GPL drivers remains on the roadmap. |

---

## 3. Supported Hardware & Environments

- **Linux (Desktop & Steam Deck / SteamOS):** Primary target (`RADV` / Mesa Vulkan 1.3, SDL3, AppImage packaging).
- **NVIDIA GPUs:** Validated via `BB_EMULATE_NV_LIMITS=turing` (`subgroup_size=32`, `VK_KHR_fragment_shader_barycentric`, no `VK_AMD_*` extensions); DLSS bridge supported.
- **Windows:** Supported build target (`gpu/vulkan/win32/`, launcher and packaging).
