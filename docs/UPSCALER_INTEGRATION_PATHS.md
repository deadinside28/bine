# Upscaler Integration Paths Across `bine` & `VkLayer_bine_shader_mods`

> **Russian version:** [UPSCALER_INTEGRATION_PATHS.ru.md](UPSCALER_INTEGRATION_PATHS.ru.md)
> **Related docs:** [PC_VULKAN_LAYER.md](PC_VULKAN_LAYER.md) · [FRAME_PIPELINE_AND_PLUGIN_API.md](FRAME_PIPELINE_AND_PLUGIN_API.md)

The `bine` frontends and PC Vulkan layer (`VkLayer_bine_shader_mods` for Vulkan, DXVK, and VKD3D-Proton) can use both engine-provided temporal inputs and ordinary 3D render passes. The four integration paths correspond to the scenarios in `BineFrameInputTier` in `include/bine/frame_plugin.h`.

---

## 1. Architectural Matrix of the 4 Upscaler Integration Paths

```mermaid
flowchart TD
    START["Inspect Frame Render Graph\n(Pass Extents, Attachments, SPIR-V Roles & UBOs)"]
    Q1{"Has Native Temporal Upscaler?\n(DLSS / FSR / XeSS / TAAU\nextent >= 1.12 * scene)"}
    Q2{"Has Native TAA Pass?\n(Colour + Depth + MV + Jitter\nat 1:1 scene extent)"}
    Q3{"Does the game expose some reprojection inputs?\n(e.g. partial motion vectors)"}
    Q4{"3D scene depth and recoverable projection available?\nDRS safe to apply?"}

    P1["Path 1: Replace Native Upscaler (planned)"]
    P2["Path 2: Intercept TAA Inputs"]
    P3["Path 3: Reuse Inputs and Synthesize Missing Data"]
    P4["Path 4: Full Synthesis from 3D Rendering"]
    TEMP["Temporal Upscaling\nFSR 3.1 / FSR 4 / DLSS"]
    SAFE["Safety Fallback\nSpatial Upscaling or Native Rendering"]

    START --> Q1
    Q1 -->|"Yes"| P1
    Q1 -->|"No"| Q2
    Q2 -->|"Yes"| P2 --> TEMP
    Q2 -->|"No"| Q3
    Q3 -->|"Yes"| P3 --> TEMP
    Q3 -->|"No"| Q4
    Q4 -->|"Yes"| P4 --> TEMP
    Q4 -->|"No"| SAFE
```

### 1.1. Comparison Matrix Across the 4 Paths

| Path | Game Provides | What `bine` Does | Result |
|---|---|---|---|
| **1. Native Upscaler** (`BINE_INPUT_TIER_NATIVE_UPSCALER`) | Built-in temporal FSR, DLSS, or XeSS | Swap out the built-in upscaler | Planned on the [roadmap](../README.md#roadmap) |
| **2. TAA** (`BINE_INPUT_TIER_TAA_REPLACE`) | TAA with depth, motion vectors (MVs), and jitter | Intercept and adapt the TAA inputs | FSR 3.1 / FSR 4 / DLSS |
| **3. Partial Data** (`BINE_INPUT_TIER_PARTIAL_SYNTH`) | For example, depth and exposed camera matrices or partial MVs, without full TAA | Reuse available inputs and synthesize the missing ones | FSR 3.1 / FSR 4 / DLSS |
| **4. Full Synthesis** (`BINE_INPUT_TIER_SYNTHESIZED_DRS`) | Ordinary 3D rendering with FXAA, SMAA, or no AA. No built-in upscaler, TAA, MVs, or jitter. | Analyze and instrument shaders, recover camera and geometry data, capture depth, inject jitter, and build camera/object MVs and a reactive mask | FSR 3.1 / FSR 4 / DLSS. Without usable 3D depth or projection, FSR 1 or Catmull-Rom + RCAS is the last resort. A DRS veto restores native rendering. |

### 1.2. Built-In Backends vs. External `0BSD` C99 Plugins

`bine` separates built-in core upscalers (`gpu/upscale/`, `LGPL-3.0-or-later`) from external C99 plugin modules (`0BSD` headers in `include/bine/`):

```text
Built-in Core Backends (gpu/upscale/, exposed via include/bine/gpu_upscale_abi.h)
  ├─ TemporalUpscaler          (gpu/upscale/vk_temporal_upscaler.h) — Portable Vulkan FSR 3.1 + Native AA / TAA / FSR 1 EASU
  ├─ BineCore::Upscale::Fsr4Upscaler (gpu/upscale/vk_fsr4.h)        — INT8/DOT4 model graph (async background build)
  ├─ Fsr411::Upscaler          (gpu/upscale/fsr411/fsr411.h)        — 29-dispatch FSR 4.1.1 Vulkan replay (FP8, INT8, INT8-Lite)
  ├─ BineCore::Upscale::FsrAmd (gpu/upscale/vk_fsr_amd.h)           — Native AMD FSR 4 DLL bridge on RDNA4
  └─ BineCore::Upscale::Dlss   (gpu/upscale/vk_dlss.h)              — Runtime-loaded DLSS Super Resolution & FG bridge (gpu/dlss_bridge/)

External C99 Plugins (PC Layer & External Hosts, zero LGPL core modifications)
  ├─ include/bine/frame_plugin.h         -> BineFramePluginGetVtable()   (libbine_upscaler.so, custom plugins)
  └─ include/bine/upscaler_backend_abi.h -> bine_upscaler_backend_get_v1() (libbine_upscaler_fsr3.so, FSR 4, XeSS, custom .so/.dll)
```

> **Third-Party & Vendor Backends (XeSS, Proprietary SDKs):** Third-party temporal upscalers such as Intel XeSS connect cleanly as external shared-library plugins implementing `bine_upscaler_backend_get_v1` (`include/bine/upscaler_backend_abi.h`) or `BineFramePluginGetVtable` (`include/bine/frame_plugin.h`). Because both headers are pure C99 under `0BSD`, vendor SDKs and external plugins never require modifying or relinking core `LGPL-3.0-or-later` binaries.

---

## 2. Path 1: Native Temporal Upscaler Already Present (`BINE_INPUT_TIER_NATIVE_UPSCALER`)

Native upscaler replacement is on the [roadmap](../README.md#roadmap).

---

## 3. Path 2: TAA-Only Games (`BINE_INPUT_TIER_TAA_REPLACE`)

Many console-generation and PC titles render at a single internal resolution (`render_w == display_w`, or a fixed internal buffer scaled by a final blit) and run Temporal Anti-Aliasing (TAA) without any dedicated spatial-temporal upscaler. Because TAA already requires scene color, depth, velocity buffers, and camera jitter, intercepting the TAA resolve pass unlocks full modern temporal upscaling.

### 3.1. PS4 Reference Implementation: *inFAMOUS: Second Son* (`Vulkan::InfTaaFsr`)

`Vulkan::InfTaaFsr` (`gpu/upscale/inf_taa_fsr.h`, `gpu/upscale/inf_taa_fsr.cpp` in `bine-ps4`) replaces *inFAMOUS: Second Son*'s native fragment TAA resolve with either portable **FSR 3.1** (`BB_INF_TAA_FSR=1`) or the 29-dispatch **FSR 4.1.1** neural upscaler `Fsr411::Upscaler` (`BB_INF_TAA_FSR=4` / `BB_INF_TAA_FSR_KIND=fsr4lite`), scaling 720p/540p scene rendering cleanly to `1920×1080`:

1. **Reversed-Z Scene Depth Capture (`InfTaaFsr::OnGBuffer`):** At the 5+ color-attachment G-buffer pass, `OnGBuffer` captures the `D32S8` reversed-Z (`0.0` far, `1.0` near) depth `ImageId` that generated the frame's velocity buffer and closes the previous frame's UI redirect before guest memory addresses are recycled.
2. **TAA Draw Interception & MV / Color Space Conversion (`IsTaaResolve`, `OnTaaDraw`):**
   - When the rasterizer encounters the game's TAA resolve pixel shader (`InfTaaFsr::IsTaaResolve(ps_hash)`), `InfTaaFsr::OnTaaDraw` suppresses the native fragment draw and records the compute upscaler instead.
   - Converts the game's `RG16F` UV-space velocity `(current - previous)` into render-pixel offsets `(previous - current)` expected by FSR.
   - For `Fsr411::Upscaler` (which operates in `RGBA16F`), decodes the game's tonemapped `RGBA8` LDR color into linear light prior to `RecordFsr4` and encodes the reconstructed output back via `gpu/upscale/shaders/inf_taa_fsr_store.comp` in `bine-ps4`.
3. **Camera-UBO 2-Phase Jitter vs. Halton(2,3) (`ObserveCameraMatrix`, `BB_INF_TAA_JITTER`):**
   - Under `BB_INF_TAA_JITTER=game` (mode `5`), `InfTaaFsr::ObserveCameraMatrix` inspects the 240-byte camera constant buffer (whose first 16 floats hold the combined view-projection matrix), learns the screen-space delta between the engine's alternating two-phase projection matrices, and advances phases deterministically via `AdvanceGameJitter` without shifting scene draws.
   - Under `BB_INF_TAA_JITTER=1`, Stage A applies a multi-phase Halton(2,3) sub-pixel viewport shift across all rasterized scene draws (including instanced MVP draws that bypass the shared camera buffer) and passes the exact packet `jitter_phase` to `OnTaaDraw`.
4. **Post-TAA UI Target Redirection (`RedirectColor`, `RedirectDepth`, `RedirectSampled`):**
   - Because *inFAMOUS* renders its HUD directly into the TAA output target at render resolution before a final display pass, `InfTaaFsr` allocates an output-sized host `ui_image` (`1920×1080`) and redirects subsequent UI color attachments (`RedirectColor`), depth attachments (`RedirectDepth`), and sampled reads (`RedirectSampled`) to the upscaled target with scaled viewports until `OnDisplayPassDrawn()`.

### 3.2. PC Vulkan Layer & Core `RecordTaa`

- **PC Layer (`BINE_INPUT_TIER_TAA_REPLACE` & `BINE_FRAME_ROLE_TAA`):** `layers/shader_mods/shader_roles.cpp` detects `"taa"` passes (`extent ≈ scene`, 3–6 2D sampled inputs, neighborhood clamps/history reads, `<= 8` loops). A plugin advertising `BINE_FRAME_ROLE_TAA` can replace native TAA at 1:1 (`DLAA` / `FSR Native AA`), or the profile can enable `scale_mode=drs_viewport` alongside `libbine_upscaler.so` so the 3D scene and TAA inputs compress to `(render_w, render_h)` while the intercepted TAA pass upscales to `(display_w, display_h)` prior to `ui_2d`.
- **Core Native-Resolution Temporal AA (`TemporalUpscaler::RecordTaa`):** Implemented in `gpu/upscale/vk_temporal_upscaler.cpp` (`gpu/upscale/shaders/taa.comp`) for 1:1 temporal accumulation when super-resolution scaling is disabled.

---

## 4. Path 3: Partial Data / Hybrid Reconstruction (`BINE_INPUT_TIER_PARTIAL_SYNTH` & `gpu/upscale/`)

An engine can expose some reprojection inputs, such as depth and camera matrices or an incomplete velocity buffer, without a full TAA pass. `bine` reuses those inputs and synthesizes the rest. The walkthrough below illustrates the shared synthesis components using the Path 4 examples *Bloodborne* and *Metaphor: ReFantazio*.

```mermaid
flowchart LR
    subgraph SCENE["1. Reduced Scene Rasterization"]
        PROXY["SceneTargets (vk_scene_resolution.cpp)\nProxy render_w x render_h <-> 1920x1080 Guest\ndepth_resample.frag on Runtime::Transit"]
        OBJ["ObjectMotion (vk_object_motion.cpp)\nPrepareDraw / PrepareInstancedDraw\nUnjittered RG16F via spirv_motion.cpp"]
        JIT["V2JitterShader (v2_jitter_shader.cpp)\n64-bit BDA BufferAddress()\ngl_Position.xy += ndc * w AFTER ObjectMotion"]
        MIP["Smart MipBias (upscaler_hints.cpp)\nSceneMipBias() = log2(render/out) - 1.0\nResourceAppliesSceneMipBias (3D only)"]
    end

    subgraph SYNTH["2. Velocity & Reactive Synthesis"]
        CAM["CameraMotion (vk_camera_motion.cpp)\n864 B OnConstants / V2 OnUniversalCamera\nCameraCut() + PrepareObjectMotion()"]
        COMP["camera_motion.comp\nDepth Reprojection + ObjectMotion::PrepareRead\nComposite Pixel-Space Velocity"]
    end

    subgraph UP["3. Temporal Reconstruction & Native UI"]
        BACK["TemporalUpscaler / Fsr4Upscaler /\nFsr411::Upscaler / Dlss"]
        UI["1:1 Output-Size UI Composition\n+ Optional FrameGeneration"]
    end

    PROXY --> OBJ --> JIT
    MIP --> PROXY
    PROXY --> CAM
    OBJ -->|"PrepareRead()"| CAM --> COMP --> BACK --> UI
```

### 4.1. Deep Technical Walkthrough: *Bloodborne* Case Study (`gpu/upscale/`)

1. **`SceneTargets` Proxy Coherence (`gpu/upscale/vk_scene_resolution.h`, `gpu/upscale/vk_scene_resolution.cpp`):**
   - Guest render targets remain logically `1920×1080` so guest descriptors and fixed pixel math never break, while 3D rasterization binds reduced-resolution host proxy attachments (`render_w × render_h`, e.g. `640×400` on Steam Deck or scaled presets on desktop).
   - Whenever unmodified guest compute dispatches, integer texel loads, `vkCmdCopyImage`, or CPU readbacks touch a target, `Runtime::Transit` synchronizes proxy and native views (resampling depth/stencil accurately via `gpu/upscale/shaders/depth_resample.frag`).
2. **`CameraMotion` & Depth Reprojection (`gpu/upscale/vk_camera_motion.h`, `gpu/upscale/vk_camera_motion.cpp`, `gpu/upscale/v2_camera_tracker.h`):**
   - Extracts per-frame view/projection matrices either from *Bloodborne*'s 864-byte scene camera constant buffer (`CameraMotion::OnConstants`, size overrideable via `BB_CAMERA_UBO_SIZE`) or game-agnostically through V2 translator matrix tracking (`MotionPlan` → `CameraMotion::OnUniversalCamera` in `gpu/upscale/v2_camera_tracker.cpp`).
   - Detects instantaneous camera cuts/teleports via `CameraCut()` to reset temporal accumulation history cleanly, and dispatches `gpu/upscale/shaders/camera_motion.comp` to reproject reversed-Z depth pixels from `inv_view_proj` into `prev_view_proj`.
3. **Dynamic Object Motion (`ObjectMotion::PrepareRead` / `CameraMotion::PrepareObjectMotion`) (`gpu/upscale/vk_object_motion.h`, `gpu/upscale/vk_object_motion.cpp`, `gpu/upscale/motion_history.h`):**
   - Camera depth reprojection alone leaves ghosting trails behind moving characters, bosses, weapon swings, and wind-animated foliage.
   - `ObjectMotion::PrepareDraw` matches dynamic draws across consecutive frames by vertex/index stream identity and base offsets; `ObjectMotion::PrepareInstancedDraw` (`BB_V2_INSTANCE_MOTION`, default on) hashes per-instance transform matrices so frustum-culled or repacked instance buffers still pair each instance with its previous-frame transform.
   - `gpu/shader/v2/spirv/spirv_motion.cpp` emits unjittered `cur_clip` and `prev_clip` positions into an `RG16F` object-velocity attachment. Before running `camera_motion.comp`, `CameraMotion::PrepareObjectMotion` invokes `ObjectMotion::PrepareRead` to transition and bind the object-velocity view, compositing dynamic rigid/skinned/instanced velocity over background camera motion.
4. **Sub-Pixel Jitter Injection (`Vulkan::V2JitterShader`) (`gpu/render/v2_jitter_shader.h`, `gpu/render/v2_jitter_shader.cpp` in `bine-ps4`):**
   - Allocates a replayable 64-bit BDA uniform buffer (`V2JitterShader::BufferAddress()`) updated at pass boundaries via `V2JitterShader::UpdatePassJitter` using `V2JitterShader::ComputeNdcJitter`.
   - V2 `Scene3D` and `Skybox` vertex shaders (`!clip_disabled`) load `vec2 ndc` from `BufferAddress()` and apply `gl_Position.xy += ndc * gl_Position.w` **strictly after** `spirv_motion.cpp` records the unjittered clip position for `ObjectMotion`, preventing jitter contamination in dynamic velocity vectors while keeping `stage_state_hash` invariant across frames.
5. **Smart `mip_bias` Management (`TemporalUpscaler::SceneMipBias`, `UpscalerHints::SmartMipBias`):**
   - Rendering at `render_w < out_w` normally causes hardware derivatives (`dFdx`/`dFdy`) to pick blurrier mip levels suited for `render_w` rather than `out_w`.
   - `TemporalUpscaler::SceneMipBias()` (`Motion::UpscalerMipBias` in `gpu/upscale/motion_history.h`) computes $\text{bias} = \log_2(\text{render\_w} / \text{out\_w}) + \text{mip\_bias\_offset}$ (with default `mip_bias_offset = -1.0f`, configurable via `BB_SCENE_MIP_BIAS_OFFSET`).
   - Crucially, applying negative LOD bias globally would alias shadow maps, bloom/post-FX pyramids, 3D LUTs, and UI atlases. `UpscalerHints::SmartMipBias()` (`gpu/upscale/upscaler_hints.cpp`, `BB_V2_SMART_MIP_BIAS`) gates sampler specialization via `ResourceAppliesSceneMipBias` (`gpu/platforms/ps4/shader/v2/spirv/spirv.h` in `bine-ps4`) so **only** 3D scene surface samplers receive `SceneMipBias()`, keeping post-FX, shadows, and UI completely artifact-free.
6. **PC Vulkan Layer Counterpart (`layers/shader_mods/synthesized_upscale.cpp`):**
   - Mirrors the exact same hybrid architecture on DXVK/VKD3D/Vulkan titles: `DrsViewport` sub-region compression + `DrsProjJitter::SubmitAndPatch` shared-camera UBO probing & projection/viewport jitter + `camera_mv.comp` depth reprojection + `DrsSpirv::RewritePreRastObjectMv` / `RewriteFragObjectMv` per-object `RG16F` velocity + `DrsSpirv::RewriteFragReactiveMask` / `reactive_mask.comp` + selective negative mip bias via `DrsHeap::MipBiasAddress` in `DrsSpirv::RewriteHeapTable` and `DrsSpirv::RewriteFragMipBias`.

---

## 5. Path 4. Full Temporal Synthesis from 3D Rendering

*Bloodborne* and *Metaphor: ReFantazio* illustrate how `bine` adds temporal upscaling to 3D games with no built-in upscaler, TAA, motion vectors, or jitter. The engine still draws geometry and writes depth. The `v2` translator and the PC layer's SPIR-V instrumentation derive the required inputs from those passes.

1. Vertex shader and constant-buffer binding analysis (CBVs/UBOs) recovers view and projection matrices and object transforms. `bine` captures scene color and 3D depth before UI rendering.
2. The frontend's `V2JitterShader` and the PC layer's `DrsProjJitter` (`layers/shader_mods/drs_proj_jitter.cpp`) inject sub-pixel projection jitter while preserving unjittered transforms for motion estimation.
3. `CameraMotion` or `camera_mv.comp` reprojects depth using current and previous camera transforms. `ObjectMotion` or the PC layer's SPIR-V instrumentation adds per-object motion vectors.
4. The upscaler builds a reactive mask from scene color, and the PC layer can also use alpha blending from transparent draws before the UI split. Color, depth, jitter, motion vectors, and the reactive mask feed FSR 3.1 or FSR 4. DLSS is available through the core bridge on supported configurations and receives the inputs its interface consumes. The PC layer ships an FSR 3.1 plugin and can load compatible external backends.

### 5.1. Last-Resort Spatial Upscaling and DRS Safety Veto

Spatial reconstruction is a last resort for scenes without usable 3D depth or recoverable projection, such as pure 2D and sprite-based isometric games. If `DrsViewport::Verdict` vetoes DRS, the layer disables viewport compression and resumes native rendering. A separately configured `SwapchainUpscale` can spatially scale the completed frame. A 3D game's lack of engine-supplied TAA, motion vectors, and jitter alone does not trigger spatial fallback.

- **Core FSR 1 (`BINE_UPSCALER_KIND_FSR1` in `include/bine/gpu_upscale_abi.h`):**
  - Identified via `TemporalUpscaler::IsSpatialKind` (`gpu/upscale/vk_temporal_upscaler.h`). Executes single-frame Edge-Adaptive Spatial Upsampling (`TemporalUpscaler::RecordEasu` using `gpu/upscale/shaders/fsr1_easu.comp`) followed by Robust Contrast-Adaptive Sharpening (`TemporalUpscaler::ExtraSharpen` using `gpu/upscale/shaders/taa_sharpen.comp`).
  - Also used in `Vulkan::InfDisplayFsr1` (`gpu/platforms/ps4/render/inf_display_fsr1.h`, `gpu/platforms/ps4/render/inf_display_fsr1.cpp` in `bine-ps4`) for 2-pass EASU + RCAS display upscaling without temporal history.
- **PC Layer 16-Tap Catmull-Rom + RCAS (`spatial_upscale.comp`):**
  - Inside `libbine_upscaler.so` (`layers/shader_mods/plugins/upscaler/upscaler_plugin.cpp`), when neither engine motion vectors nor camera matrices are available (`spatial_only = (!use_game_motion && !has_camera)`), the plugin automatically bypasses temporal history and dispatches `layers/shader_mods/plugins/upscaler/shaders/spatial_upscale.comp` (16-tap bicubic Catmull-Rom reconstruction with anti-ringing clamping and integrated RCAS sharpening).
- **Virtual Swapchain Upscaling (`SwapchainUpscale`):**
  - `scale_mode=swapchain_upscale` (`layers/shader_mods/swapchain_upscale.h`, `layers/shader_mods/swapchain_upscale.cpp`) exposes virtual `render_w × render_h` swapchain images to the application and performs clean spatial upscaling into the physical `display_w × display_h` swapchain at `vkQueuePresentKHR`.
- **`DrsViewport::Verdict` Fail-Safe Veto (`BINE_DRS_UNRESOLVED_VETO=1`):**
  - If `scale_mode=drs_viewport` encounters an unresolved mid-frame format/MRT break (`layers/shader_mods/drs_frame_verdict.cpp`), it vetoes DRS compression and falls back cleanly to native rendering rather than corrupting the frame.

### 5.2. Contrast-Adaptive Sharpening & Post-Processing

- **Present-Stage 5-Tap CAS (`layers/shader_mods/overlay_shaders/sharpness.comp`):** Configurable via `BINE_SHARPNESS` (`sharpness=` in `.conf` or live via the `Insert` overlay); coordinates with `FramePipeline::ConsumeUpscalerSharpnessApplied` so frames already sharpened by an upscaler pass are never double-sharpened.
- **3-Pass Morphological Anti-Aliasing (`BineCore::Upscale::Smaa`):** Implemented in `gpu/upscale/vk_smaa.h` and `gpu/upscale/vk_smaa.cpp` (`gpu/upscale/shaders/smaa.comp`, edge detection → blending weights → neighborhood blending) to eliminate geometric staircase aliasing on non-temporal paths.
- **View-Space Ambient Occlusion (`BineCore::Upscale::Vbao`):** Implemented in `gpu/upscale/vk_vbao.h` and `gpu/upscale/vk_vbao.cpp` (`gpu/upscale/shaders/vbao.comp`, `gpu/upscale/shaders/vbao_blur.comp`, `gpu/upscale/shaders/vbao_view.comp`) to upgrade low-precision ambient occlusion independently of temporal upscaling.

### 5.3. Optical Flow & Motion Estimation (Exact Codebase Behavior)

`bine` draws a strict engineering boundary around optical flow:

1. **Core Frame Generation Optical Flow (`of_v5.comp`):** `gpu/upscale/shaders/ffx/of_v5.comp` (wired via `FfxShaders::Install` for `EffectOpticalflow = 19` in `gpu/upscale/ffx_shaders.cpp`) computes coarse block motion strictly inside `BineCore::Upscale::FrameGeneration` (`gpu/upscale/vk_frame_generation.cpp`) to guide `gpu/upscale/shaders/ffx/fi_interpolation.comp`. It is controlled by `BB_FG_OPTICAL_FLOW` and disabled via `FFX_VK_PORTABLE_CONTEXT_NO_OPTICAL_FLOW` when `BB_FG_OPTICAL_FLOW=0`; it is **not** used to fabricate per-pixel super-resolution motion vectors, where block-level optical flow introduces sub-pixel shimmer.
2. **External Optical-Flow Plugin Channel (`BINE_FRAME_CHANNEL_OPTICAL_FLOW_HINT`):** For external C99 plugins targeting frame interpolation or hardware/optical motion estimation when engine MVs are absent, `include/bine/frame_plugin.h` (and `include/bine/frame_pipeline_sdk.h`) exposes `BINE_FRAME_CHANNEL_OPTICAL_FLOW_HINT` and `BineFrameGenInputs::optical_flow_hint` (paired with `optical_flow_enabled` in `layers/shader_mods/frame_plugin_host.cpp`).
