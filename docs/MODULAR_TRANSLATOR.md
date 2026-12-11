# Modular Shader Translator (`v2`, December 2026)

> **Russian version:** [MODULAR_TRANSLATOR.ru.md](MODULAR_TRANSLATOR.ru.md)
> **Related docs:** [STATUS_AND_CAPABILITIES.md](STATUS_AND_CAPABILITIES.md) · [UPSCALER_INTEGRATION_PATHS.md](UPSCALER_INTEGRATION_PATHS.md)

## 1. Completed Physical Split & C99 ABI Boundary (`include/bine/shader_frontend_abi.h`)

As of **December 2026**, the physical separation between the platform-neutral shader compiler core in `bine` (`LGPL-3.0-or-later`) and the PlayStation 4 / GCN frontend in `bine-ps4` (`GPL-3.0-or-later`) is **100% complete**:

- **`gpu/shader/` in `bine` (`bine_shader_core`):** Platform-neutral CFG structurizer, `Uniform`/`Varying` SSA IR, optimization passes, mod injection DSL, and Vulkan SPIR-V 1.3 backend (86 C/C++ files on disk / 81 target files in `SHADER_CORE_SOURCES`, **zero `#include` of GCN or PS4 headers**).
- **`gpu/gcn/` (20 files) + `gpu/platforms/ps4/shader/v2/` (88 C/C++ files) in `bine-ps4`:** Table-driven GCN ISA decoder (`gpu/platforms/ps4/shader/v2/decode/`), GCN→IR lowering (`gpu/platforms/ps4/shader/v2/ir/`, `gpu/platforms/ps4/shader/v2/mem/`), SRT / `V#` / `T#` / `S#` resource tracer (`gpu/platforms/ps4/shader/v2/plan/`), and PS4-specific SPIR-V custom memory emitter (`gpu/platforms/ps4/shader/v2/spirv/ps4_spirv_emitter.cpp`, `gpu/platforms/ps4/shader/v2/spirv/spirv_ready.cpp`).
- **Strict `0BSD` C99 Bridge (`include/bine/shader_frontend_abi.h`):** All compilation traffic crosses flat versioned function-pointer tables—`BineShaderFrontendGetVtable` (`BineShaderFrontendVtable`) on the frontend side, `bine_shader_core_get_api` (`BineShaderCoreApi`, `gpu/shader/core/shader_c_abi.cpp`) on the core side, and `BineSpirvCustomEmitterVtable` for platform-specific descriptor/Ready memory ops.

```mermaid
flowchart LR
    subgraph PS4["bine-ps4 Frontend (GPL-3.0-or-later)"]
        GCN["gpu/gcn/ (20 files)\nISA Tables, Formats, Sharps & Regs"]
        DEC["gpu/platforms/ps4/shader/v2/decode/\nTable-Driven GCN Decoder &\nGcnRegisterModel"]
        LOW["v2/ir/ & v2/mem/\nScalar/Vector/Export Lowering,\nAtomicOp & ImageQueryOp"]
        PLN["v2/plan/\nSRT / V# / T# / S# Tracer,\nReadyRootSpans & Wave32"]
        EM["v2/spirv/ps4_spirv_emitter.cpp\nspirv_ready*.cpp · spirv_paged.cpp\nspirv_vertex_pull.cpp · spirv_tess.cpp"]
    end

    subgraph ABI["bine-sdk C99 ABI (0BSD)\ninclude/bine/shader_frontend_abi.h"]
        VT1["BineShaderFrontendGetVtable()\nget_register_model · describe_stage\ntranslate_to_ir"]
        VT2["bine_shader_core_get_api()\nCFG / IR Builder · MotionPlan\nSPIR-V 1.3 Compile"]
        VT3["BineSpirvCustomEmitterVtable\nPlatform Ready / BDA / Bindless\nMemory & Image Hooks"]
    end

    subgraph CORE["bine_shader_core (gpu/shader/, LGPL-3.0-or-later)"]
        CFG["v2/cfg/\nDominators, Natural Loops, SCC,\nStructurizer, state_machine & exec_lift"]
        IR["v2/ir/\nBineShaderRegisterModel\nUniform / Varying SSA IR & Passes"]
        INJ["v2/inject.cpp & v2/plan/\nMod DSL, MotionPlan & UpscaleHints"]
        SPV["v2/spirv/\nVulkan SPIR-V 1.3 Generator\n+ spirv-val (validate.cpp)"]
    end

    GCN --> DEC --> LOW --> PLN
    DEC & LOW --> VT1 --> VT2
    VT2 --> CFG --> IR --> INJ --> SPV
    PLN --> EM <--> VT3 <--> SPV
```

### 1.1. `GCN → V2 IR → SPIR-V` Compilation Flow

```text
Guest GCN Binary (VS / PS / CS / GS / HS / LS / ES)
  1. Frontend `describe_stage` + `get_register_model` -> populates `BineShaderRegisterModel`
     (register banks, bit widths, wave64/wave32 size; zero hardcoded GCN VarKind in core)
  2. Frontend `decode/` + `GcnCfgAdapter` -> feeds `BineShaderCoreApi` CFG builder (`v2/cfg/build.cpp`)
  3. Core `v2/cfg/` -> computes dominators, SCCs, natural loops, reducible structure tree
     (`structure_tree.cpp`, fallback `state_machine.cpp`) and lifts divergent EXEC masks (`exec_lift.cpp`)
  4. Frontend `translate_to_ir` (`v2/ir/`, `v2/mem/`) -> emits `Uniform`/`Varying` SSA operations via
     `BineShaderFrontendBuildContext` (converting `V_SIN_F32`/`V_COS_F32` revolutions to radians and
     tagging explicit `AtomicOp` / `ImageQueryOp` enums on `MemInfo`)
  5. Core SSA & Optimization Passes (`v2/ir/phi.cpp`, `rename.cpp`, `opt.cpp`, `local_predicate.cpp`,
     `integer_interpolation.cpp`) + `MotionPlan` (`v2/plan/motion_plan.cpp`) + Mod DSL (`v2/inject.cpp`)
  6. Core SPIR-V 1.3 Backend (`v2/spirv/spirv_generate.cpp`) <-> `BineSpirvCustomEmitterVtable`
     (`ps4_spirv_emitter.cpp` / `spirv_ready*.cpp`) -> validated SPIR-V words
```

---

The `V2Ready` implementation and guest shader scanner paths below are relative to `bine-ps4`. The shared GPL caches and pipeline linker live in `bine`.

## 2. `V2Ready` Bindless & BDA Execution Architecture

Traditional per-draw `VkDescriptorSet` allocation and SRT pointer chasing on the CPU bottleneck high-draw-count console titles. `V2Ready` (`gpu/render/v2_ready.h`, `gpu/render/v2_ready.cpp`, `gpu/platforms/ps4/shader/abi_v2/ready.h`) compiles guest shaders against a **single shared `VkPipelineLayout`** so pipelines remain reusable across draws without descriptor-set churn:

| Layout Slot | Resource | Role in `V2Ready` |
|---|---|---|
| **Set 1** | Global Bindless Arrays (`gpu/render/bindless.cpp`) | Persistent `VK_EXT_descriptor_indexing` arrays of sampled `VkImageView`s and `VkSampler`s retired safely by timeline semaphore tick (`gpu/render/bindless_index_pool.cpp`). |
| **Set 2** | Guest Page Table + GPU `T#`/`S#` Hash Tables (`V2Ready::PreparePass`) | BDA guest-memory page table for arbitrary guest virtual addresses plus GPU-resident `T#` image and `S#` sampler lookup hash tables updated per pass (`gpu/render/v2_ready_gpu_prep.cpp`, `gpu/render/shaders/ready_flat_prep.comp`). |
| **Push Constants (`240 B`)** | `ReadyPushData` (`gpu/platforms/ps4/shader/abi_v2/ready.h`) | Members `0..11` (`168 B` `ReadyBasePushBytes`): raw `vs_ud[16]`, `ps_ud[16]`, viewport transform, `motion_param`, `scene_size`, `zero_bda`, `table_epoch`, `table_masks`.<br>Members `12..27` (`232 B` `ReadyIndexPushBytes`): 16 packed `u16` fast-path bindless `image_index` and `sampler_index` slots (`0xFFFF` falls back to Set 2 hash lookup).<br>Members `28..29` (`240 B` `ReadyFlatPushBytes`): 64-bit BDA (`flat_bda_lo`/`hi`) of this draw's `ReadyFlatArgs` row. |
| **BDA Ring Row** | `ReadyFlatArgs` (`gpu/render/v2_flat_ring.cpp`) | Per-draw resolved host BDA pointers and byte-span clamps (`ReadyFlatBufferSlot` `d1_tag`, up to `64 MiB - 4` per `V#` plus nested SRT roots), eliminating page-table walks on hot buffer loads while falling back to the Set 2 page-table reader on tag miss. |

**Memoization & Compression:** Root SRT spans (`gpu/platforms/ps4/shader/v2/plan/ready_root_spans.cpp`), material descriptor tuples (`gpu/render/v2_material_memo.cpp`), and draw keys are memoized across draws. Across 309 *Bloodborne* pixel shaders, `V2Ready` cuts SPIR-V instruction volume by **`−68%`** (`801k → 255k`; `ps bb10e440` drops from `6,633 → 1,154` instructions and `319 → 2` branches), and across **20,221** offline shaders (*Bloodborne* + *inFAMOUS: Second Son*) achieves **100% `spirv-val` validity** (`0` errors) at both `subgroup_size=64` and `subgroup_size=32`.

---

## 3. 4-Cache GPL Precompilation (`BB_SHADER_PRECOMPILE_GPL=1`)

Enabled by default on drivers supporting `VK_EXT_graphics_pipeline_library`, the recipe-free precompilation subsystem eliminates mid-gameplay compilation hitches without shipping title-specific `shader_recipes.bin` blobs:

1. **Background Guest Memory & ELF Scanner (`gpu/platforms/ps4/render/shader_scanner.cpp`):** Asynchronously scans mapped guest code segments for GCN shader headers (`BB_SHADER_PRECOMPILE_SYNC=0`), translates discovered stages through `bine_shader_core`, and synthesizes standalone GPL stage libraries.
2. **Four Specialized Persistent Disk Caches:**
   - `gpl_spirv_cache.bin` (`gpu/render/gpl_spirv_cache.cpp`) — compiled SPIR-V binaries produced by `ShaderScanner` using default synthesized stage interfaces.
   - `gpl_spirv_runtime.bin` (`gpu/render/gpl_spirv_cache.cpp`, `gpu/platforms/ps4/render/shader_scanner.cpp`) — runtime-specialized SPIR-V stage variants keyed by `(stage, pgm_hash, stage_state_hash, subgroup_size)`.
   - `gpl_states.bin` (`gpu/platforms/ps4/render/gpl_state_cache.cpp`) — observed vertex-input, pre-rasterization, fragment-shader, and color/depth attachment format tuples flushed non-blockingly every 5 seconds.
   - `gpl_pipelines.bin` (`gpu/render/gpl_pipeline_cache.cpp`) — serialized Vulkan driver pipeline cache (`VkPipelineCache`) blobs for instant warm startup.
3. **Two-Tier `GplManager` Linking (`gpu/render/pipeline_gpl.h`, `gpu/render/pipeline_gpl.cpp`):**
   - **`GplManager::LinkFast`:** Links the 4 pre-built GPL sub-libraries (`vi`, `pre_raster`, `fs`, `fo`) in **~5.5–9.3 µs** on the draw path without `VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION_BIT_EXT`, guaranteeing zero draw-thread stalls.
   - **`GplManager::LinkOptimized`:** Background worker threads re-link active pipeline combinations with full cross-stage driver LTO (`VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION_BIT_EXT`) and atomically swap the optimized `VkPipeline` handle in place.

---

## 4. Contributor Entry Points & Open Compiler Tasks

Contributors looking to make high-impact improvements in `bine_shader_core` (`gpu/shader/`) or the PS4 shader frontend (`gpu/platforms/ps4/shader/v2/`) should start at these three bottlenecks:

1. **Decouple `PA_CL_UCP_0..5` from `stage_state_hash` (Top *inFAMOUS: Second Son* Bottleneck):**
   - **Where:** `VertexStageHash` in `gpu/platforms/ps4/render/stage_state_hash.h` and clip-plane emission in `gpu/platforms/ps4/shader/v2/spirv/ps4_spirv_emitter.cpp`.
   - **Problem:** `VertexStageHash` hashes all 6 user clip-plane equations (`info.user_clip_planes[0..5]`, populated from `PA_CL_UCP_0_X..PA_CL_UCP_5_W`) directly into `stage_state_hash`. When a game animates a reflection/culling clip plane every frame, every affected vertex shader recompiles continuously.
   - **Fix:** Load the 6 `vec4` user clip-plane equations dynamically from a BDA uniform slot or push block, and gate active `gl_ClipDistance[i]` planes via a specialization bitmask so `stage_state_hash` only depends on whether user clip planes are enabled, not their floating-point coefficients.
2. **Expand `plan_dynamic` Admission in `V2Ready`:**
   - **Where:** `gpu/platforms/ps4/shader/v2/plan/trace.cpp`, `gpu/platforms/ps4/shader/v2/plan/build.cpp`, and `gpu/render/shader_v2.cpp`.
   - **Problem:** Read-only dynamic buffer/constant descriptors already run on `V2Ready` under `BB_V2_READY_DYNAMIC_BDA` (`default 1`), but shaders with writable dynamic `V#` descriptors, non-linear SRT address arithmetic (`DynamicReason::NonLinear`), or multi-hop pointer chains (`DynamicReason::Chain`) still fall back to `"plan_dynamic"`.
   - **Fix:** Route writable dynamic `V#` descriptors through coherence-tracked BDA range notifications and generalize `TraceDwords` affine-chain folding in `trace.cpp`.
3. **Lower Divergent Vertex-Stage `sampler:vgpr` Indexing:**
   - **Where:** `gpu/platforms/ps4/shader/v2/plan/build.cpp` (`ResourceKind::Sampler` + `DynamicReason::Vgpr`, reported as `sampler:vgpr` in `gpu/platforms/ps4/shader/v2/plan/stats.cpp`) and `gpu/platforms/ps4/shader/v2/spirv/spirv_ready_index.cpp`.
   - **Problem:** Vertex shaders that compute or load an `S#` sampler descriptor index in a VGPR currently refuse `V2Ready`.
   - **Fix:** Emit a subgroup waterfall loop (`OpGroupNonUniformBroadcastFirst` / `readfirstlane`) over the Set 2 `S#` hash table → Set 1 bindless sampler array (`VK_EXT_descriptor_indexing` `shaderSampledImageArrayNonUniformIndexing`).
