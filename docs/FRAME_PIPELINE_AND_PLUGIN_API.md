# Universal PC Vulkan Layer, Frame Pipeline & Unified C99 Plugin ABI (`include/bine/frame_plugin.h`)

> **Russian version:** [FRAME_PIPELINE_AND_PLUGIN_API.ru.md](FRAME_PIPELINE_AND_PLUGIN_API.ru.md)
> **Deep-dive companion guides:** [PC_VULKAN_LAYER.md](PC_VULKAN_LAYER.md) · [UPSCALER_INTEGRATION_PATHS.md](UPSCALER_INTEGRATION_PATHS.md)

This document specifies the C99 plugin contract in [`include/bine/frame_plugin.h`](../include/bine/frame_plugin.h), how `bine`'s universal PC Vulkan layer (`VkLayer_bine_shader_mods` / `VK_LAYER_BINE_implicit`) constructs frame contracts across the four input-data tiers, and the current implementation status as of **December 2026**.

---

## 1. Architecture of the Universal PC Vulkan Layer (`VkLayer_bine_shader_mods`)

`VkLayer_bine_shader_mods` (`layers/shader_mods/`, MIT) is an independent implicit/explicit Vulkan layer that works on regular PC games (Vulkan / DXVK / VKD3D-Proton) without modifying game binaries or requiring a console frontend. When no profile matches (`$BINE_MODS_CONFIG_DIR`, `$XDG_CONFIG_HOME/bine/games`, or `~/.config/bine/games`) and no `BINE_*` environment variables are set (or when `DISABLE_BINE_MODS=1`), hot-path Vulkan commands return the downstream driver's function pointers directly (`!ImplicitProfile::Active()`).

> **Full Layer Internals & Profile Guide:** For dual-slot explicit/implicit dispatch isolation (`kLayerSlotExplicit` / `kLayerSlotImplicit`), RADV `VK_EXT_descriptor_heap` DRS (`DrsHeap` PRE/POST BDA `TableBuffer`s and `DrsSpirv::RewriteHeapTable`), the *Metaphor: ReFantazio* DX11/DXVK case study, and the `.conf` profile workflow, see **[PC_VULKAN_LAYER.md](PC_VULKAN_LAYER.md)**.

```mermaid
flowchart LR
    GAME["PC Game\n(Vulkan / DXVK / VKD3D-Proton)"] --> LAYER["VkLayer_bine_shader_mods\n(Implicit / Explicit Layer)"]

    subgraph LAYER_CORE["Layer Inspection & Rewriting"]
        direction TB
        CAT["Shader Catalog & Roles\n(shader_roles, shader_catalog)"]
        DESC["Descriptor & Heap Tracker\n(DrsHeap VK_EXT_descriptor_heap,\ndescriptor_buffer, update_template,\nbindless, GPL, maintenance5)"]
        DRS["DRS Viewport, Heap BDA & SPIR-V Rewriter\n(drs_viewport, drs_heap, drs_spirv,\ndrs_proj_jitter, drs_frame_verdict)"]
    end

    LAYER --> LAYER_CORE
    LAYER_CORE -->|"Build Frame Contract\n& Detect Input Tier (1..4)"| HOST["Frame Plugin Host\n(frame_contract, frame_plugin_host)"]

    subgraph PLUGINS["C99 Frame Plugins (include/bine/frame_plugin.h)"]
        UP["Upscaler Plugin\n(libbine_upscaler.so +\nlibbine_upscaler_fsr3.so / upscaler_backend_abi.h)"]
        RT["RT Denoiser Plugin\n(libbine_rt_denoiser.so)"]
        FG["Frame Gen Plugin\n(BINE_FRAME_ROLE_FRAME_GEN)"]
    end

    HOST -->|"dispatch_upscaler"| UP
    HOST -->|"dispatch_denoiser"| RT
    HOST -->|"dispatch_frame_gen"| FG

    UP & RT & FG -->|"EXECUTED / FALLBACK_NATIVE"| DRV["Vulkan ICD / GPU Driver"]
```

### Layer Capabilities
- **API & Descriptor Coverage:** Native Vulkan, D3D8–11 via DXVK (including negative viewport heights `(0, H, W, -H)`), D3D12 via VKD3D-Proton (`vkUpdateDescriptorSetWithTemplate*`, `VK_EXT_descriptor_buffer` via `DescriptorBufferTracker`, sorted `VK_EXT_descriptor_indexing`, `VK_EXT_mutable_descriptor_type`), and **RADV `VK_EXT_descriptor_heap`** (`DrsHeap` FNV-1a descriptor-word hashing into dual 64-entry **PRE/POST** BDA `TableBuffer`s paired with `DrsSpirv::RewriteHeapTable` and `DrsHeap::RestoreAppHeapState`).
- **Modern Pipeline Support:** Handles `VK_EXT_graphics_pipeline_library` (nested and mixed stage/library pipelines), `VK_KHR_maintenance5` inline `VkShaderModuleCreateInfo`, and strips `VK_EXT_shader_module_identifier` (`layers/shader_mods/hidden_extensions.cpp`) so SPIR-V bytecode is always available for inspection and DRS rewriting.
- **Role Classification:** Identifies `upscaler`, `compute_upscaler`, `taa`, `denoiser`, and `ui_2d` passes via structural SPIR-V analysis (`layers/shader_mods/shader_roles.cpp`, `bine-shader-catalog`).

---

## 2. Matrix of the 4 Input-Data Scenarios (`BineFrameInputTier`)

Games expose different amounts of temporal and geometric metadata to a Vulkan layer. `VkLayer_bine_shader_mods` classifies each frame into one of four tiers (`BineFrameInputTier` in `include/bine/frame_plugin.h`).

> **Architectural Walkthroughs & Case Studies:** For full engineering walkthroughs of all 4 integration paths across both `bine` core (*Bloodborne*, *inFAMOUS: Second Son*) and `VkLayer_bine_shader_mods` (*Metaphor: ReFantazio*), see **[UPSCALER_INTEGRATION_PATHS.md](UPSCALER_INTEGRATION_PATHS.md)**.

| Tier | Enum (`BineFrameInputTier`) | What the Game Provides | Layer Action & Synthesis | Fail-Safe / Fallback |
|---|---|---|---|---|
| **1. Native Upscaler** | `BINE_INPUT_TIER_NATIVE_UPSCALER` | Colour + Depth + Motion Vectors + Jitter + Reactive Mask (native FSR/DLSS/XeSS pass) | Intercepts the native upscaler pass, extracts exact descriptor/attachment handles (`EXACT` quality), and dispatches the plugin in `replace` mode (`BINE_FRAME_PLUGIN_MODE=replace`). | Returns `BINE_FRAME_EVAL_FALLBACK_NATIVE` on format/extent mismatch; game's native pass runs untouched. |
| **2. TAA Replace** | `BINE_INPUT_TIER_TAA_REPLACE` | Colour + Depth + Motion Vectors + Jitter (native TAA pass, no dedicated upscaler) | Intercepts the TAA pass, binds the exact colour/depth/MV/jitter channels, and runs the upscaler/TAA replacement plugin (optionally combined with `scale_mode=drs_viewport`). | Falls back to the game's native TAA pass if required channels are missing or `IN_RENDER_PASS` forbids compute dispatch. |
| **3. Partial Synthesis** | `BINE_INPUT_TIER_PARTIAL_SYNTH` | Colour + Depth + Camera UBO, missing Motion Vectors and/or Jitter | Synthesizes pixel-space camera MVs (`camera_mv.comp`), optional object MVs (`DrsSpirv::RewritePreRastObjectMv`), reactive masks (`reactive_mask.comp`), and Halton(2,3) viewport/projection jitter (`DrsProjJitter::SubmitAndPatch`). | If camera matrices cannot be recovered and `MV_IS_3D` cannot be resolved, falls back to spatial or native pass (`FALLBACK_NATIVE`). |
| **4. Synthesized DRS** | `BINE_INPUT_TIER_SYNTHESIZED_DRS` | Pure 3D render with no native upscaler, TAA, MV, or jitter | **`BINE_SCALE_MODE=drs_viewport`:** keeps full-size `VkImage` allocations, compresses pre-UI `renderArea` / `VkViewport` / `VkRect2D` scissor to `(render_w, render_h)`, rewrites SPIR-V UVs & `OpImageQuerySize*` (including RADV `VK_EXT_descriptor_heap` PRE/POST BDA tables via `DrsSpirv::RewriteHeapTable` and negative LOD bias via `DrsHeap::MipBiasAddress`), runs `libbine_upscaler.so` (`libbine_upscaler_fsr3.so` or `spatial_upscale.comp`) before `ui_2d`, and renders UI at 1:1.<br>**`BINE_SCALE_MODE=swapchain_upscale`:** virtual `render_w × render_h` swapchain upscaled at `vkQueuePresentKHR`. | **Fail-safe frame verdict (`BINE_DRS_UNRESOLVED_VETO=1`):** `DrsViewport::Verdict` tracks `MrtBoundary`, `IneligibleChainBreak`, `BlindConsumer`, `BoundaryFailed`, `MixedResolution`, and `HeapUnsupported`. On an unresolved condition, DRS compression is vetoed on the device so at most one transition frame is affected. |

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

*(Note: `layers/shader_mods/frame_plugin_host.cpp`, `libbine_upscaler.so`, `libbine_upscaler_fsr3.so`, and `libbine_rt_denoiser.so` dispatch over the unified `0BSD` `include/bine/frame_plugin.h` ABI (`BineFramePluginGetVtable`) and `include/bine/upscaler_backend_abi.h` (`bine_upscaler_backend_get_v1`), while preserving a deprecated compatibility fallback for legacy `bine_frame_plugin_get_v1` plugins from `include/bine/frame_pipeline_sdk.h`.)*

---

## 4. Current Status (December 2026)

| Component / Feature | Status | Details |
|---|---|---|
| **Validation & Core Regression Suites** | **Implemented; tests pass** | `0` VUIDs under `VK_LAYER_KHRONOS_validation`; `test_drs_viewport`, `test_drs_heap`, `test_drs_proj_jitter`, `test_upscaler_fsr3`, `test_upscaler_metaphor`, `test_rt_denoiser`, `test_frame_pipeline_sdk`, `test_classify`, `test_layer_catalog`, and `test_descriptor_advanced` pass. |
| **RADV `VK_EXT_descriptor_heap` DRS** | **Implemented; tests pass** | Dual 64-entry **PRE/POST** BDA `TableBuffer`s (`DrsHeap::TableAddress`), FNV-1a synthetic-UBO SPIR-V lookup (`DrsSpirv::RewriteHeapTable`), negative fragment LOD bias (`DrsHeap::MipBiasAddress` / `DrsSpirv::RewriteFragMipBias`), mapped-UBO projection jitter (`DrsProjJitter::SubmitAndPatch`), and `DrsHeap::RestoreAppHeapState`. |
| **Vulkan Extensions & Fail-Safe Veto** | **Implemented; tests pass** | `VK_EXT_graphics_pipeline_library` (GPL), `VK_KHR_maintenance5` inline shader modules, `VK_EXT_mutable_descriptor_type`, `VK_EXT_descriptor_buffer`, `VK_KHR_descriptor_update_template`, `VK_EXT_shader_module_identifier` stripping, and `DrsViewport::Verdict` fail-safe veto. |
| **Unified `0BSD` C99 ABI (`frame_plugin.h` & `upscaler_backend_abi.h`)** | **Implemented** | Compiles cleanly with `gcc -std=c99 -Wall -Wextra -Werror -fsyntax-only` with or without `<vulkan/vulkan.h>`; ships portable FSR 3.1.4 backend (`libbine_upscaler_fsr3.so`) and external FSR 4 / XeSS / custom backend loading. |
| **DRS + Upscaling on Real DXVK Titles** | **Active (*Metaphor: ReFantazio* verified; expanding title coverage)** | End-to-end DX11 → DXVK → RADV `VK_EXT_descriptor_heap` DRS + FSR 3.1.4 upscaling with 1:1 native offscreen/onscreen UI (`drs_ui_layers_native`) verified; broader multi-engine DXVK/VKD3D stabilization continues. |
| **Live RT Denoiser & Frame Generation Plugins** | **In development** | `libbine_rt_denoiser.so` temporal + 3-pass à-trous denoiser passes E2E regression tests while live RT title profiles continue; `BineFrameGenInputs` (`optical_flow_hint`) contract is stable in `include/bine/frame_plugin.h`. |
