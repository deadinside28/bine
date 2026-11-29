# Universal PC Vulkan Layer, Frame Pipeline & Unified C99 Plugin ABI (`include/bine/frame_plugin.h`)

> **Russian version:** [FRAME_PIPELINE_AND_PLUGIN_API.ru.md](FRAME_PIPELINE_AND_PLUGIN_API.ru.md)

This document describes the architecture of `bine`'s universal Vulkan layer (`VkLayer_bine_shader_mods`) for regular PC games (Vulkan / DXVK / VKD3D-Proton), the four input-data tiers for upscaling and denoising, the unified `0BSD` C99 Plugin ABI in [`include/bine/frame_plugin.h`](../include/bine/frame_plugin.h), and the current engineering status as of November 2026.

---

## 1. Architecture of the Universal PC Vulkan Layer (`VkLayer_bine_shader_mods`)

`VkLayer_bine_shader_mods` is an independent implicit/explicit Vulkan layer (`layers/shader_mods/`) that works without modifying game binaries or requiring a PS4 frontend. When no profile matches (`$XDG_CONFIG_HOME/bine/games/steam_*.conf` or `exe_*.conf`) and no `BINE_*` environment variables are set (or when `DISABLE_BINE_MODS=1`), hot-path Vulkan commands pass straight through to the next layer or driver.

```mermaid
flowchart LR
    GAME["PC Game\n(Vulkan / DXVK / VKD3D-Proton)"] --> LAYER["VkLayer_bine_shader_mods\n(Implicit / Explicit Layer)"]

    subgraph LAYER_CORE["Layer Inspection & Rewriting"]
        direction TB
        CAT["Shader Catalog & Roles\n(shader_roles, shader_catalog)"]
        DESC["Descriptor & Image Tracker\n(descriptor_buffer, update_template,\nbindless, GPL, maintenance5)"]
        DRS["DRS Viewport & SPIR-V Rewriter\n(drs_viewport, drs_spirv,\ndrs_frame_verdict)"]
    end

    LAYER --> LAYER_CORE
    LAYER_CORE -->|"Build Frame Contract\n& Detect Input Tier (1..4)"| HOST["Frame Plugin Host\n(frame_contract, frame_plugin_host)"]

    subgraph PLUGINS["C99 Frame Plugins (include/bine/frame_plugin.h)"]
        UP["Upscaler Plugin\n(libbine_upscaler.so\n+ upscaler_backend_abi.h)"]
        RT["RT Denoiser Plugin\n(libbine_rt_denoiser.so)"]
        FG["Frame Gen Plugin\n(BINE_FRAME_ROLE_FRAME_GEN)"]
    end

    HOST -->|"dispatch_upscaler"| UP
    HOST -->|"dispatch_denoiser"| RT
    HOST -->|"dispatch_frame_gen"| FG

    UP & RT & FG -->|"EXECUTED / FALLBACK_NATIVE"| DRV["Vulkan ICD / GPU Driver"]
```

### Key Layer Capabilities
- **API Coverage:** Supports native Vulkan, D3D8–11 via DXVK (including negative viewport heights `(0, H, W, -H)`), and D3D12 via VKD3D-Proton (`vkUpdateDescriptorSetWithTemplate*`, `VK_EXT_descriptor_buffer`, `VK_EXT_descriptor_indexing` binary-search tracking, `VK_EXT_mutable_descriptor_type`).
- **Modern Pipeline Support:** Handles `VK_EXT_graphics_pipeline_library` (nested and mixed stage/library pipelines) and `VK_KHR_maintenance5` inline `VkShaderModuleCreateInfo`.
- **Role Classification:** Identifies `upscaler`, `compute_upscaler`, `taa`, `denoiser`, and `ui_2d` passes via SPIR-V inspection and `shader_catalog` / `bine-shader-catalog`.

---

## 2. Matrix of the 4 Input-Data Scenarios (`BineFrameInputTier`)

Games expose very different amounts of temporal and geometric metadata to a Vulkan layer. `VkLayer_bine_shader_mods` classifies each frame into one of four tiers (`BineFrameInputTier` in `include/bine/frame_plugin.h`):

| Tier | Enum (`BineFrameInputTier`) | What the Game Provides | Layer Action & Synthesis | Fail-Safe / Fallback |
|---|---|---|---|---|
| **1. Native Upscaler** | `BINE_INPUT_TIER_NATIVE_UPSCALER` | Colour + Depth + Motion Vectors + Jitter + Reactive Mask (e.g., native FSR/DLSS/XeSS pass) | Intercepts the native upscaler pass, extracts exact descriptor/attachment handles (`EXACT` quality), and dispatches the plugin in `replace` mode (`BINE_FRAME_PLUGIN_MODE=replace`). | Returns `BINE_FRAME_EVAL_FALLBACK_NATIVE` on format/extent mismatch; game's native pass runs untouched. |
| **2. TAA Replace** | `BINE_INPUT_TIER_TAA_REPLACE` | Colour + Depth + Motion Vectors + Jitter (native TAA pass, no dedicated upscaler) | Intercepts the TAA pass, binds the exact colour/depth/MV/jitter channels, and runs the upscaler/TAA replacement plugin. | Falls back to the game's native TAA pass if required channels are missing or `IN_RENDER_PASS` forbids compute dispatch. |
| **3. Partial Synthesis** | `BINE_INPUT_TIER_PARTIAL_SYNTH` | Colour + Depth, but missing Motion Vectors or Jitter | Synthesizes pixel-space motion vectors (`camera_mv.comp`) from depth + `inv_view_proj`/`prev_view_proj` (from `BINE_CAMERA_UBO` or UBO heuristics) and optionally injects Halton(2,3) `BINE_UPSCALER_JITTER_MODE=viewport` jitter (`ESTIMATED` quality). | If camera matrices cannot be recovered or `MV_IS_3D` cannot be resolved, falls back to native pass (`FALLBACK_NATIVE`). |
| **4. Synthesized DRS** | `BINE_INPUT_TIER_SYNTHESIZED_DRS` | Pure 3D render with no native upscaler, TAA, MV, or jitter | **`BINE_SCALE_MODE=drs_viewport`:** keeps full-size `VkImage` allocations, compresses `renderArea`, `VkViewport`, and `VkRect2D` scissor to `(render_w, render_h)`, rewrites downstream pre-UI SPIR-V UVs & `OpImageQuerySize*` via `drs_spirv`, inserts the upscaler strictly before `ui_2d`, and restores 1:1 native resolution for UI.<br>**`BINE_SCALE_MODE=swapchain_upscale`:** virtual `render_w × render_h` swapchain upscaled at `vkQueuePresentKHR`. | **Fail-safe frame verdict (`BINE_DRS_UNRESOLVED_VETO=1`):** `DrsViewport::Verdict` tracks `MrtBoundary`, `IneligibleChainBreak`, `BlindConsumer`, and `BoundaryFailed`. On an unresolved condition, DRS compression is vetoed for the device so at most one frame can be affected instead of persistent 3D corruption. |

---

## 3. Unified C99 Plugin ABI (`include/bine/frame_plugin.h`)

[`include/bine/frame_plugin.h`](../include/bine/frame_plugin.h) is a **`0BSD`**, pure C99 header (`<stdint.h>`, `<stddef.h>`, optional `<vulkan/vulkan.h>` or standalone forward declarations) with zero C++ or internal `bine` dependencies. Every struct starts with `struct_size` and `abi_version` (`BINE_FRAME_PLUGIN_ABI_VERSION = 1`) and uses fixed-width `uint32_t` fields for enums and bitmasks.

### Roles & Entry Point
- **Entry Point Symbol:** `const BineFramePluginVtable *BineFramePluginGetVtable(void);` (`BINE_FRAME_PLUGIN_ENTRY_POINT`)
- **Role Bitmask (`BineFrameRoleBits`):**
  - `BINE_FRAME_ROLE_UPSCALER` (`1u << 0`)
  - `BINE_FRAME_ROLE_FRAME_GEN` (`1u << 1`)
  - `BINE_FRAME_ROLE_RT_DENOISER` (`1u << 2`, alias `BINE_FRAME_ROLE_DENOISER`)
  - `BINE_FRAME_ROLE_TAA` (`1u << 3`)

### Plugin Lifecycle (`BineFramePluginVtable`)

| Function | Signature / Purpose |
|---|---|
| `init` | `int32_t (*init)(const BineFrameHostInfo *host, void **out_user_ctx)` — receives `VkInstance`, `VkPhysicalDevice`, `VkDevice`, `VkQueue`, `get_instance_proc_addr`, `get_device_proc_addr` (resolved below the layer), logging callback, and optional `upscaler_backend` / `upscaler_assets_dir`. |
| `query_caps` | `int32_t (*query_caps)(BineFramePluginCaps *out_caps)` — declares supported `roles`, `supported_tiers_mask`, and `accept_estimated`. |
| `dispatch_upscaler` | `BineFrameEvalStatus (*dispatch_upscaler)(void *user_ctx, const BineUpscalerDispatchDesc *desc)` |
| `dispatch_denoiser` | `BineFrameEvalStatus (*dispatch_denoiser)(void *user_ctx, const BineRtDenoiserDispatchDesc *desc)` |
| `dispatch_frame_gen` | `BineFrameEvalStatus (*dispatch_frame_gen)(void *user_ctx, const BineFrameGenDispatchDesc *desc)` |
| `shutdown` | `void (*shutdown)(void *user_ctx)` — called before `VkDevice` destruction. |
| `query_required_vk_extensions` *(optional v1)* | `int32_t (*query_required_vk_extensions)(BineFramePluginVkExtensions *out_extensions)` — optional append-only v1 hook called before `vkCreateInstance` (`instance_extensions`) and before `vkCreateDevice` (`device_extensions`). |

#### Optional Vulkan Extension Negotiation (`BineFramePluginVkExtensions`)
- **Two-pass capacity query:** The host sets `struct_size = sizeof(BineFramePluginVkExtensions)` and `abi_version = BINE_FRAME_PLUGIN_ABI_VERSION`, passes `instance_extension_count` / `device_extension_count` as input capacities (`0` with `NULL` arrays on the first call to query required counts), and then passes allocated `const char **` buffers on the second call.
- **Instance & Device hooks:** Plugins that require Vulkan instance extensions (returned via `instance_extensions` / `instance_extension_count`) are queried prior to `vkCreateInstance`, and plugins that require Vulkan device extensions (returned via `device_extensions` / `device_extension_count`) are queried prior to `vkCreateDevice`.
- **Backward compatibility:** Older v1 plugins compiled without `query_required_vk_extensions` remain valid with `BINE_FRAME_PLUGIN_VTABLE_MIN_V1_SIZE` (`72` bytes). Hosts must check both `vtable->struct_size >= offsetof(BineFramePluginVtable, query_required_vk_extensions) + sizeof(vtable->query_required_vk_extensions)` (i.e. `80` bytes) and `vtable->query_required_vk_extensions != NULL` before invoking the hook.

### Role-Specific Input & Dispatch Structures

| Role | Structures | Key Fields |
|---|---|---|
| **Upscaler** | `BineUpscalerInputs`<br>`BineUpscalerDispatchDesc` | `colour`, `depth`, `motion_vectors`, `reactive_mask`, `exposure` (`BineFrameImage`), `jitter_x`/`y`, `prev_jitter_x`/`y`, `mv_scale_x`/`y`, `render_width`/`height`, `display_width`/`height`, `sharpness`, `reset`, `flags`, `output_colour`, and `output_region_{x,y,width,height}`. |
| **RT Denoiser** | `BineRtDenoiserInputs`<br>`BineRtDenoiserDispatchDesc` | `noisy_signal`, `guide_albedo`, `guide_specular_albedo`, `guide_normal_roughness`, `depth`, `motion_vectors`, `hit_distance`, `signal_kind` (`BineRtSignalKind`: `DIFFUSE`, `SPECULAR`, `SHADOW`, `AO`, `GI`), `width`/`height`, `jitter_x`/`y`, `reset`, `flags`, `denoised_out`. |
| **Frame Generation** | `BineFrameGenInputs`<br>`BineFrameGenDispatchDesc` | `curr_colour`, `prev_colour`, `depth`, `motion_vectors`, `hudless_colour`, `ui_overlay`, `optical_flow_hint`, `width`/`height`, `optical_flow_enabled`, `frame_index`, `dt_seconds`, `reset`, `flags`, `output_colour`, `interpolated_t`. |

*(Note: `layers/shader_mods/frame_plugin_host.cpp`, `libbine_upscaler.so`, and `libbine_rt_denoiser.so` dispatch over the unified `0BSD` `include/bine/frame_plugin.h` ABI (`BineFramePluginGetVtable`) and `include/bine/upscaler_backend_abi.h`, while preserving a deprecated compatibility fallback for legacy `bine_frame_plugin_get_v1` plugins from `frame_pipeline_sdk.h`.)*

---

## 4. Current Status (November 2026)

| Component / Feature | Status | Details |
|---|---|---|
| **Validation & Core Regression Suites** | **Implemented & Green** | `0` VUIDs under `VK_LAYER_KHRONOS_validation`; `test_drs_viewport` (12 modes including `verdict`, `jitter`, `swapchain`), `test_rt_denoiser`, `test_frame_pipeline_sdk`, `test_classify`, `test_layer_catalog`, `test_descriptor_advanced`, and `test_upscaler_metaphor` pass. |
| **Vulkan Features in Layer** | **Implemented & Green** | `VK_EXT_graphics_pipeline_library` (GPL), `VK_KHR_maintenance5` inline shader modules, `VK_EXT_mutable_descriptor_type`, `VK_EXT_descriptor_buffer`, `VK_KHR_descriptor_update_template`, and `drs_frame_verdict` fail-safe veto. |
| **Unified `0BSD` C99 ABI (`frame_plugin.h`)** | **Implemented** | Compiles cleanly with `gcc -std=c99 -Wall -Wextra -Werror -fsyntax-only` both with and without `<vulkan/vulkan.h>`. |
| **DRS + Upscaling on Real DXVK Titles** | **In Active Stabilization** | Live end-to-end tuning on DXVK games (e.g., *Metaphor: ReFantazio*): handling full MRT/R11G11B10 chains and blind descriptor consumers without triggering `drs_frame_verdict` fallback. |
| **Live RT Denoiser Swap on Modern RT Titles** | **In Active Stabilization** | Live pass-role profiling and replacement on modern ray-traced PC titles (e.g., *Pragmata*, *Crimson Desert*, *Requiem*) via `libbine_rt_denoiser.so` and `shader_catalog`. |
| **Frame Generation Plugin via Unified ABI** | **In Progress** | `BineFrameGenInputs` / `BineFrameGenDispatchDesc` contract is defined in `include/bine/frame_plugin.h`; standalone layer-hosted FG plugin implementation is pending. |
