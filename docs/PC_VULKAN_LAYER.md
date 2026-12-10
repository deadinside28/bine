# Universal PC Vulkan Layer (`VkLayer_bine_shader_mods`)

> **Russian version:** [PC_VULKAN_LAYER.ru.md](PC_VULKAN_LAYER.ru.md)
> **Related docs:** [UPSCALER_INTEGRATION_PATHS.md](UPSCALER_INTEGRATION_PATHS.md) · [FRAME_PIPELINE_AND_PLUGIN_API.md](FRAME_PIPELINE_AND_PLUGIN_API.md)

`VkLayer_bine_shader_mods` (`layers/shader_mods/`, MIT-licensed) is `bine`'s standalone Vulkan interception, dynamic resolution scaling (DRS), shader modding, and C99 frame-plugin layer for regular PC games running natively on Vulkan or through translation layers such as DXVK (D3D8–D3D11) and VKD3D-Proton (D3D12). It operates completely independently of any console frontend and requires zero modifications to game executables.

---

## 1. Interception Architecture (`layers/shader_mods/bine_shader_mods.cpp`)

The layer sits in the standard Khronos Vulkan loader chain between the application (or D3D-to-Vulkan translation layer) and the GPU ICD. It inspects SPIR-V modules, pipeline state, render passes, dynamic rendering scopes, and descriptor bindings in flight to classify frame passes and inject C99 frame plugins (`libbine_upscaler.so`, `libbine_rt_denoiser.so`) or SPIR-V replacements.

```mermaid
flowchart TB
    APP["PC Game / Translation Layer\n(Native Vulkan, DXVK D3D8-11, VKD3D-Proton D3D12)"]
    LOADER["Vulkan Loader\n(Explicit Slot 0 vs Implicit Slot 1)"]

    subgraph LAYER["VkLayer_bine_shader_mods (layers/shader_mods/)"]
        direction TB
        PROF["ImplicitProfile & Dual-Slot Dispatch\n(kLayerSlotExplicit / kLayerSlotImplicit,\nResolveGipa<Slot>, ResolveGdpa<Slot>)"]
        EXT["Extension Filter (hidden_extensions.cpp)\nStrips VK_EXT_shader_module_identifier"]
        TRACK["Pipeline & Descriptor Trackers\n(DescriptorBufferTracker, UpdateTemplates,\nBindless Ranges, GPL, maintenance5, DrsHeap)"]
        ROLES["SPIR-V & Pass Classifier\n(spirv_info.cpp, shader_roles.cpp, shader_frames.cpp)"]
        DRS["DRS Viewport & SPIR-V Rewriter\n(drs_viewport.cpp, drs_heap.cpp, drs_spirv.cpp,\ndrs_proj_jitter.cpp, drs_frame_verdict.cpp)"]
        HOST["FramePipeline Host\n(frame_contract.cpp, frame_intercept.cpp,\nframe_plugin_host.cpp)"]
    end

    PLUG["C99 Frame Plugins (include/bine/frame_plugin.h)\nlibbine_upscaler.so -> libbine_upscaler_fsr3.so / FSR 4 / Custom\nlibbine_rt_denoiser.so"]
    ICD["Downstream Layer / Vulkan ICD (RADV, NVIDIA, ANV)"]

    APP --> LOADER --> PROF
    PROF -->|"!ImplicitProfile::Active()\nDirect Next-Layer Fn Ptr"| ICD
    PROF -->|"Active()"| EXT --> TRACK --> ROLES
    ROLES --> DRS --> HOST
    HOST -->|"BineFramePluginGetVtable"| PLUG
    HOST --> ICD
    PLUG -->|"Resolved Next-Layer GIPA/GDPA"| ICD
```

### 1.1. Explicit vs. Zero-Launch-Option Implicit Manifests

The same shared library (`libVkLayer_bine_shader_mods.so`) is exposed through two distinct loader manifests generated at build time (`layers/shader_mods/build.sh`):

| Property | Explicit Manifest | Implicit Zero-Launch-Option Manifest |
|---|---|---|
| **Template** | `layers/shader_mods/VkLayer_bine_shader_mods.json.in` | `layers/shader_mods/VkLayer_bine_implicit.json.in` |
| **Layer Name** | `VK_LAYER_BINE_shader_mods` | `VK_LAYER_BINE_implicit` |
| **Activation** | `VK_INSTANCE_LAYERS=VK_LAYER_BINE_shader_mods` or `BINE_SHADER_MODS_LAYER=1` | Loaded automatically by the Vulkan loader; activates per process via `ImplicitProfile` (`layers/shader_mods/implicit_profile.cpp`) |
| **Disable Variable** | `BINE_SHADER_MODS_LAYER_DISABLE=1` | `DISABLE_BINE_MODS=1` (or `BINE_SHADER_MODS_LAYER_DISABLE=1`) |
| **Entry Symbols** | `vkGetInstanceProcAddr` / `vkGetDeviceProcAddr` | `bine_implicit_GetInstanceProcAddr` / `bine_implicit_GetDeviceProcAddr` |
| **Install Location** | Build output (`out/layers/`) | `${XDG_DATA_HOME:-~/.local/share}/vulkan/implicit_layer.d/` via `layers/shader_mods/tools/bine-mod-ctl` `install-layer` |

`layers/shader_mods/tools/bine-mod-ctl` (`install-layer`) installs **only** the implicit 64-bit and 32-bit manifests (from `layers/shader_mods/VkLayer_bine_implicit.json.in`) with absolute `library_path` entries into `~/.local/share/vulkan/implicit_layer.d/`, ensuring a single loader search directory never exposes both manifests simultaneously.

### 1.2. Dual-Slot Dispatch Isolation & Zero-Overhead Passthrough

If a user has the implicit layer installed globally and also exports `BINE_SHADER_MODS_LAYER=1` or `VK_INSTANCE_LAYERS=VK_LAYER_BINE_shader_mods`, the Vulkan loader inserts the same `.so` twice into the same process. Sharing a single `next_gipa` / `next_gdpa` table across two insertions would overwrite the downstream chain pointer and cause infinite recursion.

`layers/shader_mods/bine_shader_mods.cpp` prevents this with compile-time dual-slot isolation:

1. **Slot-indexed dispatch tables (`kLayerSlotExplicit = 0`, `kLayerSlotImplicit = 1`):** `GetInstanceProcAddrImpl<Slot>` and `GetDeviceProcAddrImpl<Slot>` route explicit entry points to slot `0` and `bine_implicit_*` entry points to slot `1`. Downstream pointers are stored per `(handle, Slot)` and resolved via `ResolveGipa<Slot>(instance, name)` and `ResolveGdpa<Slot>(device, name)`.
2. **Duplicate insertion guard:** During `vkCreateInstance` and `vkCreateDevice`, if both slots observe active chains in the same process, the layer invokes `ImplicitProfile::DisableDuplicateInsertion()`, collapsing the redundant slot to pure passthrough so every Vulkan command is intercepted at most once.
3. **Zero-overhead hot-path bypass (`!ImplicitProfile::Active()`):** `ImplicitProfile::Initialize()` checks `DISABLE_BINE_MODS=1`, explicit `BINE_*` variables, and per-game `.conf` profiles once per process. When `ImplicitProfile::Active()` is `false`, `GetDeviceProcAddrImpl<Slot>` returns the downstream driver's raw function pointers for all hot commands (`vkCmdDraw*`, `vkCmdDispatch*`, `vkCmdBind*`, `vkUpdateDescriptorSets`, `vkQueueSubmit*`). Unconfigured Vulkan applications pay zero per-draw or per-dispatch overhead.

### 1.3. Native Vulkan, DXVK, and VKD3D-Proton Coverage

Modern PC engines and D3D translation layers rely on diverse Vulkan submission and binding paths. The layer normalizes all of them into a unified pass and descriptor model:

- **Native Vulkan & DXVK (D3D8–D3D11):**
  - Tracks both legacy render passes (`vkCreateRenderPass`, `vkCreateRenderPass2`, `vkCmdBeginRenderPass*`) and `VK_KHR_dynamic_rendering` (`vkCmdBeginRendering*`).
  - Preserves DXVK's negative-height `VK_KHR_maintenance1` viewport convention `(x = 0, y = H, width = W, height = -H)` during DRS viewport compression and records `y_flipped` so synthesized motion vectors, projection jitter, and reactive masks match D3D clip-space orientation.
- **VKD3D-Proton (D3D12) Descriptor & Pipeline Extensions:**
  - **Descriptor Update Templates:** Hooks `vkCreateDescriptorUpdateTemplate` / `vkCreateDescriptorUpdateTemplateKHR`, `vkUpdateDescriptorSetWithTemplate` / `vkUpdateDescriptorSetWithTemplateKHR`, and `vkCmdPushDescriptorSetWithTemplate*`, striding `pData + entry.offset + k * entry.stride` to track bound `VkImageView` and `VkBuffer` handles without `vkUpdateDescriptorSets`.
  - **`VK_EXT_descriptor_buffer` (`DescriptorBufferTracker`):** Implemented in `layers/shader_mods/descriptor_buffer_tracker.h` and `layers/shader_mods/descriptor_buffer_tracker.cpp`. Hooks `vkGetDescriptorEXT` (hashing opaque driver descriptor bytes with XXH3-64 to remember the source `VkImageView` / `VkDescriptorAddressInfoEXT`), `vkGetBufferDeviceAddress*`, `vkMapMemory`, `vkCmdBindDescriptorBuffersEXT`, and `vkCmdSetDescriptorBufferOffsetsEXT`, resolving live bindings at `base + set_offset + binding_offset`.
  - **`VK_EXT_descriptor_indexing` & `VK_EXT_mutable_descriptor_type`:** Maintains large bindless descriptor arrays in sorted intervals (`layers/shader_mods/descriptor_bindings.h`) queried via binary search (`UpsertDescriptorBinding` / `RemoveDescriptorBindingRange`), and tracks mutable `VALVE`/`EXT` descriptor union transitions.
  - **`VK_EXT_graphics_pipeline_library` (GPL) & `VK_KHR_maintenance5`:** Merges stage facts across `VERTEX_INPUT_INTERFACE`, `PRE_RASTERIZATION_SHADERS`, `FRAGMENT_SHADER`, and `FRAGMENT_OUTPUT_INTERFACE` sub-libraries (including nested library links) and extracts inline `VkShaderModuleCreateInfo` structs chained directly to `VkPipelineShaderStageCreateInfo::pNext` without a `VkShaderModule` handle.
  - **Stripping `VK_EXT_shader_module_identifier` (`layers/shader_mods/hidden_extensions.cpp`):** If `VK_EXT_shader_module_identifier` is exposed, DXVK and VKD3D-Proton omit SPIR-V bytecode on cached runs and submit opaque 32-byte driver identifiers instead. `Hidden::Is` filters `VK_EXT_shader_module_identifier` out of `vkEnumerateDeviceExtensionProperties`, and `Hidden::ClearFeatures` zeroes `VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT::shaderModuleIdentifier` in `vkGetPhysicalDeviceFeatures2*` / `vkCreateDevice`, guaranteeing that every pipeline stage's SPIR-V remains inspectable and rewritable.

---

## 2. DRS on RADV `VK_EXT_descriptor_heap` (`layers/shader_mods/drs_heap.h`, `layers/shader_mods/drs_spirv.h`)

On Mesa RADV with `VK_EXT_descriptor_heap`, DXVK and VKD3D-Proton bypass `VkDescriptorSet` and `VkDescriptorBuffer` completely: the application formats raw hardware image/buffer descriptors directly into host-mapped heap memory via `vkWriteResourceDescriptorsEXT` and binds a single GPU-wide resource heap via `vkCmdBindResourceHeapEXT` + `vkCmdPushDataEXT`. At `vkCreateGraphicsPipelines` time, the layer cannot statically know which `set:binding` will point to a DRS-compressed render target vs. a full-resolution material texture or LUT.

`BineShaderMods::DrsHeap` (`layers/shader_mods/drs_heap.h`, `layers/shader_mods/drs_heap.cpp`) and `BineShaderMods::DrsSpirv` (`layers/shader_mods/drs_spirv.h`, `layers/shader_mods/drs_spirv.cpp`) solve this with a zero-CPU-stall GPU descriptor-hash lookup table backed by `PhysicalStorageBuffer` (BDA).

```mermaid
flowchart LR
    subgraph CPU["CPU / Layer Hooks (drs_heap.cpp)"]
        IMG["vkCreateImage\nNoteImage(can_be_drs_target)"]
        WR["vkWriteResourceDescriptorsEXT\nNoteWrittenResourceDescriptors()\nFNV-1a HashDescriptorWords64"]
        RT["Pass Start / Upscale\nNoteDrsRenderTargets()\nNoteUpscaledSource()"]
        BUF["HOST_VISIBLE | HOST_COHERENT\nBDA Allocation\nPRE TableBuffer | POST TableBuffer | MipBias"]
    end

    subgraph GPU["Patched Fragment / Compute SPIR-V (DrsSpirv::RewriteHeapTable)"]
        UBO["Synthetic std140 UBO\n(synth_set, synth_binding_base + i)\nAliases Heap Descriptor Words"]
        FNV["Entry-Block FNV-1a Hash\nScan PRE or POST TableBuffer via BDA\nDefault scale = (1.0, 1.0)"]
        OP["Scale 2D OpImageSample* / OpImageGather UVs\nScale OpImageQuerySize*\nApply MipBiasAddress when scale == 1.0"]
    end

    IMG --> WR --> RT --> BUF
    BUF -.->|"TableAddress(dev, false/true)\nMipBiasAddress(dev)"| FNV
    UBO --> FNV --> OP
```

### 2.1. Descriptor Heap & BDA Interception Hooks

1. **Prefiltering at `vkCreateImage` (`DrsHeap::NoteImage`):** Classifies each `VkImage` with `can_be_drs_target`. Static assets lacking color/depth/storage/input-attachment usage, multisampled images, transient attachments, or images without `TRANSFER_SRC` get `can_be_drs_target = false`, so `vkWriteResourceDescriptorsEXT` skips hashing millions of material textures during level loads.
2. **Capturing Raw Heap Descriptors (`DrsHeap::NoteWrittenResourceDescriptors`):** Hooks `vkWriteResourceDescriptorsEXT`, extracts the `VkImageView` → `VkImage` mapping for eligible resources, and computes the FNV-1a hash over the raw 32-bit little-endian words written into `VkHostAddressRangeEXT` (`DrsHeap::HashDescriptorWords64` when `shaderInt64` is supported, falling back to 32-bit `DrsHeap::HashDescriptorWords`).
3. **Fast Heap, Sampler & Push Shadowing:** Hooks `vkCmdBindResourceHeapEXT` (`DrsHeap::NoteBindResourceHeapFast`), `vkCmdBindSamplerHeapEXT` (`DrsHeap::NoteBindSamplerHeapFast`), and `vkCmdPushDataEXT` (`DrsHeap::NotePushDataFast`) to shadow the active heap base addresses, ranges, and root push payload per command buffer.
4. **BDA Interval Map & Heap UBO Resolution:** Tracks `NoteBuffer`, `NoteBufferAddress`, `NoteBufferMemory`, and `NoteMemoryMap` so the layer can map any GPU virtual address or heap UBO push index back to host-readable/writable memory (`ResolveBufferAddresses`, `ReadHeapPushOffsets`, `ResolveHeapUboDescriptors`, `ResolveAndMapHeapUboDescriptors`) for camera discovery and projection-jitter patching.

### 2.2. Dual 64-Entry PRE / POST `TableBuffer` Layout

Per `VkDevice`, `DrsHeap` allocates a `HOST_VISIBLE | HOST_COHERENT` BDA buffer holding two 64-entry (`kMaxTableEntries = 64`) tables plus auxiliary scalar slots (`MipBiasAddress`, `TransparentMaskAddress`, `ObjectMvAddress`, `ReactiveMaskAddress`). The CPU rebuilds the tables **only on state transitions** (`NoteDrsRenderTargets`, `NoteNonDrsImageWrites`, `NoteUpscaledSource`); steady-state frames perform zero table writes.

```text
HOST_VISIBLE | HOST_COHERENT Per-Device BDA Buffer (drs_heap.h)
+-------------------------------------------------------------------------+
| PRE TableBuffer  -> DrsHeap::TableAddress(device, /*post_upscale=*/false)|
|   TableHeader (16 B): { uint32 count, uint32 generation, pad0, pad1 }   |
|   TableEntry[0..63] (64 x 16 B = 1024 B):                               |
|     { uint64 fnv1a_hash, float scale_x, float scale_y }                 |
|     (or TableEntry32: { uint32 hash, float scale_x, float scale_y, 0 }) |
+-------------------------------------------------------------------------+
| POST TableBuffer -> DrsHeap::TableAddress(device, /*post_upscale=*/true) |
|   Same layout: PRE entries MINUS images passed to NoteUpscaledSource()  |
+-------------------------------------------------------------------------+
| Mip LOD Bias Slot -> DrsHeap::MipBiasAddress(device) (float32, 4 B)     |
+-------------------------------------------------------------------------+
```

- **PRE Table (`TableAddress(device, false)`):** Bound by all pre-upscale 3D and post-FX shaders. Contains every render target currently holding DRS-compressed `(0, 0, render_w, render_h)` content.
- **POST Table (`TableAddress(device, true)`):** Once the pre-UI upscaler reconstructs the main color target to full `display_w × display_h` in place and calls `DrsHeap::NoteUpscaledSource(device, image)`, that image is removed from the POST table while remaining in PRE for earlier passes recorded in flight. Any UI or composite pass running after the upscaler samples the upscaled color target at `(1.0, 1.0)` without stale UV compression, while still scaling any un-upscaled auxiliary DRS buffers.

### 2.3. `DrsSpirv::RewriteHeapTable` & `RestoreAppHeapState`

Because SPIR-V `OpTypeImage` handles cannot be bit-cast to raw integers, `DrsSpirv::RewriteHeapTable` aliases the heap descriptor memory directly:

1. **Synthetic `std140` UBO Aliasing:** For each eligible sampled 2D image variable at `(orig_set, orig_binding)`, the rewriter declares a synthetic `Uniform` block variable at `(synth_set, synth_binding_base + i)` containing `descriptor_words` 32-bit integers (`DrsHeap::DescriptorWords`), mapped by the layer's pipeline layout to the exact same byte offset in the bound RADV resource heap.
2. **Entry-Point FNV-1a & BDA Scan:** In the shader's entry block, the patched SPIR-V hashes those `descriptor_words` with FNV-1a and linearly scans `header.count` entries at `table_bda` via `PhysicalStorageBuffer`. On match it loads `(scale_x, scale_y)`; on miss it defaults to `(1.0, 1.0)`.
3. **Selective UV, QuerySize & Mip-Bias Rewriting:**
   - Multiplies normalized 2D coordinates in `OpImageSampleImplicitLod`, `OpImageSampleExplicitLod`, `OpImageGather`, and `OpImageSampleProj*` by `(scale_x, scale_y)` (accounting for `frag_coord_is_render_space` so `gl_FragCoord`-derived UVs inside an already-compressed pass are not double-scaled).
   - Scales `OpImageQuerySize` / `OpImageQuerySizeLod` by `(scale_x, scale_y)` so texel-step math sees `(render_w, render_h)`.
   - Leaves `OpImageFetch`, `OpImageRead`, `OpImageWrite`, `gl_FragCoord`, non-2D images (3D LUTs, cubemaps, arrays), and depth-comparison shadow samplers (`Depth=1` / `*Dref*`) untouched.
   - When `mip_bias_bda != 0` (`DrsHeap::MipBiasAddress(device)`), fragment shaders apply negative LOD `Bias` (`log2(render_scale)`) **only** when `scale == 1.0` (material textures, never DRS render targets). 3D scene shaders with only `2DArray`/`Cube` bindings use the standalone `DrsSpirv::RewriteFragMipBias` pass.
4. **State Restoration (`DrsHeap::RestoreAppHeapState`):** After `libbine_upscaler.so` executes its own compute pipelines (which bind classic descriptor sets and push constants), `DrsHeap::RestoreAppHeapState(cmd)` replays the shadowed `vkCmdBindResourceHeapEXT`, `vkCmdBindSamplerHeapEXT`, `vkCmdPushDataEXT`, graphics/compute pipeline bindings, and dynamic viewport/scissor so RADV resumes the application's heap stream seamlessly.

---

## 3. Render Target, Viewport & Scissor Redirection + *Metaphor: ReFantazio* Case Study

### 3.1. `scale_mode=drs_viewport` vs. `scale_mode=swapchain_upscale`

For PC games without a native internal resolution slider or temporal upscaler, the layer provides two complementary resolution-scaling modes:

- **`scale_mode=drs_viewport`** (`layers/shader_mods/drs_viewport.cpp`, `layers/shader_mods/drs_pass_common.cpp`, `layers/shader_mods/drs_target_pool.cpp`, `layers/shader_mods/drs_scene_target.h`):
  - **Full-size physical `VkImage` allocations:** `DrsViewport::AdjustImageCreateInfo` preserves `display_w × display_h` extents (adding `TRANSFER_SRC` / `STORAGE` usage flags where safe) so engine framebuffer attachments, mip pyramids, and `vkCmdCopyImage` extents never break.
  - **Subregion compression:** For every pre-`ui_2d` pass accepted by `DrsViewport::IsFullSceneTargetExtent`, the layer compresses `renderArea`, static pipeline `pViewports`/`pScissors`, dynamic `vkCmdSetViewport*`/`vkCmdSetScissor*`, attachment clears, and screen-sized compute dispatches `(groupCountX, groupCountY)` into `(0, 0, render_w, render_h)`.
  - **Three sub-pixel Halton(2,3) jitter modes:**
    1. `jitter_mode=viewport`: offsets `VkViewport` `(x, y)` by `±0.5` render pixels on 3D depth passes.
    2. Pre-rasterization push jitter (`kLayerJitterPushOffset = 248`): `DrsSpirv::RewritePreRastPositionJitter` adds `jitter_ndc.xy * Position.w` before every `OpReturn` / `OpEmitVertex` (`DrsHeap::SetLayerJitterPush`).
    3. `jitter_mode=projection`: `DrsProjJitter::SubmitAndPatch` (`layers/shader_mods/drs_proj_jitter.cpp`) patches perspective matrices (`P`, `VP`, `world*VP` — both current and previous-frame copies so jitter cancels out in engine MVs) directly inside mapped UBO slices at `vkQueueSubmit`.
  - **Pooled pre-UI extraction & native 1:1 UI:** Immediately before the first `ui_2d` / final composite boundary, `layers/shader_mods/drs_target_pool.cpp` copies or unpacks the `(0, 0, render_w, render_h)` color and depth subregions into pooled `render_w × render_h` `InternalImage` slots (4 frames in flight), dispatches `FramePipeline::Intercept` into the full `display_w × display_h` target, disables compression for the remainder of the frame, and renders all HUD/UI layers (`drs_ui_layers_native` / `BINE_DRS_UI_LAYERS_NATIVE`) at crisp 1:1 native resolution.
  - **Fail-safe frame verdict (`DrsViewport::Verdict`, `BINE_DRS_UNRESOLVED_VETO=1`):** `layers/shader_mods/drs_frame_verdict.cpp` monitors `Reason::{MrtBoundary, IneligibleChainBreak, BlindConsumer, BoundaryFailed, MixedResolution, HeapUnsupported}`. If an incompatible render graph condition occurs, DRS compression is immediately vetoed on the `VkDevice` so at most a single transition frame is affected rather than producing persistent 3D corruption.
- **`scale_mode=swapchain_upscale`** (`layers/shader_mods/swapchain_upscale.cpp`):
  - Allocates the real presentation swapchain at `display_w × display_h`, hands virtual memory-backed `render_w × render_h` `VkImage`s to the game via `vkGetSwapchainImagesKHR`, and upscales the virtual image into the real swapchain image inside `vkQueuePresentKHR` (useful for zero-3D-intrusion spatial upscaling of fixed-resolution titles, including UI).

### 3.2. Case Study: *Metaphor: ReFantazio* (DX11 → DXVK → RADV `VK_EXT_descriptor_heap`)

*Metaphor: ReFantazio* runs on a custom Direct3D 11 deferred/forward hybrid engine without DLSS, FSR, XeSS, or TAA, translated by DXVK onto RADV `VK_EXT_descriptor_heap`. Supporting full temporal upscaling (e.g. FSR 3.1.4) required solving five architectural challenges through **100% game-agnostic C++ heuristics** (zero hardcoded game titles or shader hashes):

1. **Internal / Letterboxed Scene Extents (`DrsViewport::IsFullSceneTargetExtent`):** Depending on window/fullscreen settings, the engine renders 3D passes into either full display targets, `16:9` pillarboxed/letterboxed targets sharing one dimension with a `21:9`/`16:10` swapchain, or internal scene-sized targets (`>= 640×360`, `>= 0.5×` display, non-square, matching display aspect within `1/16` tolerance and carrying depth/HDR). `IsFullSceneTargetExtent` (`layers/shader_mods/drs_scene_target.h`) locks onto the 3D scene extent while excluding square shadow atlases and low-res probes.
2. **Pass-Through Vertex Shaders & Shared Camera UBO Discovery:** Post-FX passes use pass-through vertex shaders while 3D geometry binds a shared camera CBV via RADV heap push offsets. `DrsProjJitter::SubmitAndPatch` probes at most `kMaxCameraProbeRefs = 8` draw UBOs per frame until it learns the `SharedCameraKey (pipeline, set, binding)` containing valid view/projection matrices (or reads an explicit `camera_ubo=set:binding:offset`), caching that key across frames so steady-state camera extraction resolves only 1–2 heap descriptors per frame.
3. **Sub-Pixel Jitter Synchronization:** Supports both `jitter_mode=viewport` (shifting 3D depth-pass viewports while keeping clip-space UBOs untouched) and `jitter_mode=projection` (`DrsProjJitter::SubmitAndPatch`), paired with negative texture mip bias via `DrsHeap::MipBiasAddress` so cel-shaded outlines and surface textures recover full native sharpness.
4. **Offscreen Native HUD & Menu Layers (`drs_ui_layers_native`):** The engine composites multiple stylized offscreen 2D/UI layers onto the scene. Marking pre-UI upscaled targets via `DrsHeap::NoteUpscaledSource` switches downstream shaders to the **POST** `TableBuffer` while `drs_ui_layers_native=1` keeps offscreen UI render targets unscaled at 1:1 `display_w × display_h`.
5. **Synthesized Camera/Object Motion & Cel-Shading Reactive Masks:** `camera_mv.comp` reconstructs pixel-space camera velocity from reversed-Z depth + `inv_view_proj`/`prev_view_proj`; optional `DrsSpirv::RewritePreRastObjectMv` + `DrsSpirv::RewriteFragObjectMv` capture per-object `RG16F` motion into `DrsHeap::ObjectMvAddress`; and `reactive_mask.comp` (augmented by `DrsSpirv::RewriteFragReactiveMask` and `hints=skinning,cel_shading`) protects animated character outlines and alpha-blended VFX from ghosting.
6. **Automated E2E Regression Suite:** `layers/shader_mods/tests/test_upscaler_metaphor.cpp` and `layers/shader_mods/tests/test_upscaler_metaphor.sh` (alongside `layers/shader_mods/tests/test_drs_heap.cpp` and `layers/shader_mods/tests/test_drs_proj_jitter.cpp`) execute this exact pipeline through the real Vulkan loader under `VK_LAYER_KHRONOS_validation` (`0` VUIDs), verifying PSNR improvement over bilinear, untouched 1:1 HUD pixels, `CAMERA_CUT` history reset, external backend ABI dispatch, and depth-less `FALLBACK_NATIVE` safety.

---

## 4. Upscaler Injection & Backend Plugins (`include/bine/frame_plugin.h`, `include/bine/upscaler_backend_abi.h`)

The layer decouples pass interception from upscaling/denoising algorithms across two clean `0BSD` C99 ABI boundaries so plugins and third-party backends remain license-isolated and hot-swappable:

```text
FramePipeline::Intercept / InterceptDeferred (layers/shader_mods/frame_intercept.cpp)
  └─> FramePipeline::Evaluate (layers/shader_mods/frame_plugin_host.cpp)
        ├─> BineFramePluginGetVtable() [include/bine/frame_plugin.h]
        │     ├─> libbine_upscaler.so (layers/shader_mods/plugins/upscaler/upscaler_plugin.cpp)
        │     │     ├─> camera_mv.comp & reactive_mask.comp (when channels are synthesized)
        │     │     ├─> bine_upscaler_backend_get_v1() [include/bine/upscaler_backend_abi.h]
        │     │     │     ├─> libbine_upscaler_fsr3.so (fsr3_backend.cpp, FidelityFX FSR 3.1.4)
        │     │     │     └─> Custom / FSR 4 / XeSS .so (upscaler_backend + fsr4_assets_dir)
        │     │     └─> Built-in fallback: temporal_upscale.comp (YCoCg) or spatial_upscale.comp
        │     └─> libbine_rt_denoiser.so (layers/shader_mods/plugins/rt_denoiser/rt_denoiser_plugin.cpp)
        │           └─> rt_denoise_temporal.comp + 3x 5x5 rt_denoise_atrous.comp
        └─> Returns EXECUTED (suppresses game pass in replace mode) or FALLBACK_NATIVE
```

- **Host-Resolved Vulkan Dispatch:** Both `BineFrameHostInfo` (`include/bine/frame_plugin.h`) and `bine_upscaler_host_v1_t` (`include/bine/upscaler_backend_abi.h`) pass `get_instance_proc_addr` and `get_device_proc_addr` already resolved *below* `VkLayer_bine_shader_mods`. Plugins (`libbine_upscaler.so`, `libbine_upscaler_fsr3.so`, `libbine_rt_denoiser.so`) never link against `libvulkan.so` directly and never re-enter the layer's hooks.
- **FSR 3.1.4 Default Backend (`libbine_upscaler_fsr3.so`):** Implemented in `layers/shader_mods/plugins/upscaler/fsr3_backend.cpp` wrapping `gpu/third_party/fsr-vulkan` (`FfxVkPortableUpscaleContext`) with 4-frame deferred context retirement (`kFramesInFlight = 4`).
- **External FSR 4 / Custom `.so` Backends:** Configured via `upscaler_backend=/path/to/backend.so` (`BINE_UPSCALER_BACKEND`) and `fsr4_assets_dir=/path/to/assets` (`BINE_FSR4_ASSETS_DIR`). Before recording a single barrier, `upscaler_plugin.cpp` validates `struct_size`, `abi_version`, image formats, extents, and render-pass state; on `BINE_UPSCALER_RESULT_FALLBACK` it transparently falls back to its built-in shaders, and on invalid input channels it returns `BINE_FRAME_EVAL_FALLBACK_NATIVE` so the game's original pass executes untouched.

---

## 5. Template & Workflow for Adding New PC Game Profiles

### 5.1. Profile Discovery Rules

`ImplicitProfile` (`layers/shader_mods/implicit_profile.cpp`) searches the first existing configuration directory in priority order:

1. `$BINE_MODS_CONFIG_DIR`
2. `$XDG_CONFIG_HOME/bine/games`
3. `~/.config/bine/games`

Within that directory, it looks up:
1. `steam_<AppId>.conf` (from `SteamAppId` or `SteamGameId` exported by Steam / Proton),
2. `exe_<basename>.conf` (matching `/proc/self/exe`, or for `wine*` / `proton*` / `preloader*` processes, the target Windows `.exe` basename parsed from `/proc/self/cmdline`).

Explicit `BINE_*` environment variables always override individual keys in the loaded `.conf` file via `ImplicitProfile::Lookup(env_name, profile_key)`.

### 5.2. Step-by-Step Discovery & Tuning Workflow

1. **Build and install the implicit layer once:**
   ```bash
   bash layers/shader_mods/build.sh out/layers
   layers/shader_mods/tools/bine-mod-ctl install-layer --out-dir "$PWD/out/layers"
   layers/shader_mods/tools/bine-mod-ctl discover-steam
   ```
2. **Capture a 3-frame pass & shader catalog on the target game:**
   ```bash
   layers/shader_mods/tools/bine-mod-ctl profile set steam:2679460 \
     enabled=1 shader_catalog=/tmp/game_catalog.jsonl shader_frames=120:3
   ```
   Launch the game normally from Steam (zero Steam launch options needed), enter a 3D scene, and inspect `/tmp/game_catalog.jsonl` (or analyze dumped `.spv` modules offline with `bine-shader-catalog` built from `layers/shader_mods/catalog_main.cpp`).
3. **Choose the integration tier from `frame_pass` / `frame_dispatch` roles** (see [UPSCALER_INTEGRATION_PATHS.md](UPSCALER_INTEGRATION_PATHS.md)):
   - Existing `compute_upscaler` / `upscaler` pass → Tier 1 (`intercept_roles=upscaler`).
   - Existing `taa` pass at 1:1 scene extent → Tier 2 (`intercept_roles=taa,upscaler`, optionally paired with `scale_mode=drs_viewport`).
   - Pure 3D render without upscaler/TAA → Tier 3/4 (`upscaler_role=synthesized`, `scale_mode=drs_viewport`, `render_scale=0.67`, `jitter_mode=viewport` or `projection`).
4. **Diagnose insertion rejections if needed:** Add `diagnostics=60` (`BINE_UPSCALER_DIAGNOSTICS=60`) and `log=/tmp/bine_layer.log` (`BINE_SHADER_MODS_LOG`) to inspect structural `not_target` reasons and `DrsViewport::Verdict` summaries, or press `Insert` in-game to adjust `render_scale` and `sharpness` live via the overlay (`layers/shader_mods/overlay_ui.cpp`).

### 5.3. Complete Annotated `.conf` Template

```ini
# ~/.config/bine/games/steam_<AppId>.conf  (or exe_<GameExecutable.exe>.conf)
# Managed via `bine-mod-ctl profile set steam:<AppId> key=value` or edited manually.

# Master switch for implicit zero-launch-options activation (0 or 1)
enabled=1

# Primary C99 frame plugin (`libbine_upscaler.so` or `libbine_rt_denoiser.so`)
plugin=/usr/local/lib/bine/layers/libbine_upscaler.so

# Execution mode: replace (suppress native pass on EXECUTED) | observe | off
plugin_mode=replace

# Comma-separated roles to intercept: upscaler, taa, denoiser, frame_gen
intercept_roles=upscaler

# Enable synthesized pre-UI upscaling for games without a native upscaler pass
upscaler_role=synthesized

# Resolution scaling strategy:
#   native_split      - game already renders 3D below display resolution
#   drs_viewport      - compress pre-UI 3D/post-FX viewports + SPIR-V UV/heap table rewrite
#   swapchain_upscale - virtual low-res swapchain upscaled at vkQueuePresentKHR
scale_mode=drs_viewport

# Internal 3D render scale (0.25..1.0) or explicit WxH overrides
render_scale=0.67
# render_resolution=1280x720
# display_resolution=1920x1080

# Keep HUD/UI passes at crisp 1:1 native display resolution
ui_bypass=1
drs_ui_layers_native=1

# Sub-pixel Halton(2,3) jitter injection: viewport | projection | off
jitter_mode=viewport

# Optional explicit camera UBO binding (`set:binding:offset`); auto-probed when omitted
# camera_ubo=0:3:0

# Engine shading hints forwarded to reactive_mask.comp: skinning, cel_shading
hints=skinning,cel_shading

# External upscaler backend (`upscaler_backend_abi.h`): defaults to libbine_upscaler_fsr3.so
# upscaler_backend=/usr/local/lib/bine/layers/libbine_upscaler_fsr3.so
# fsr4_assets_dir=/usr/local/share/bine/fsr4

# Post-upscale / present RCAS-style contrast-adaptive sharpness (0.0..1.0)
sharpness=0.25

# Optional SPIR-V shader mod replacement directory & hot-reload
# shader_mods=~/bine/mods/game_spv
# Diagnostics (comment out for normal play)
# diagnostics=60
# shader_catalog=/tmp/bine_catalog.jsonl
# shader_frames=300:2
```
