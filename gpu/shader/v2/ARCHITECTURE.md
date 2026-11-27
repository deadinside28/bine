# Shader translator core (`gpu/shader/`) — module map

`gpu/shader/` is the platform-neutral shader translator core (`bine_shader_core`). It has zero
dependencies on PS4/GCN headers (`gpu/gcn/`, `gpu/platforms/ps4/`) and communicates with external
shader frontends strictly through the versioned C99 ABI in `include/bine/shader_frontend_abi.h`.

## Architecture & ABI boundary

```text
External Frontend (e.g. gpu/platforms/ps4/shader/v2/, or custom ISA frontend)
  ├─ exports BineShaderFrontendVtable via BINE_SHADER_FRONTEND_ENTRY_SYMBOL
  │    ("BineShaderFrontendGetVtable")
  │    - get_register_model(wave_size, BineShaderRegisterModel*)
  │    - describe_stage(code, size, stage_hint, BineShaderStageDesc*)
  │    - translate_to_ir(code, size, stage_hint, BineShaderFrontendBuildContext*, ...)
  │
  └─ calls into BineShaderCoreApi (`bine_shader_core_get_api()`)
       or is driven by `bine_shader_core_compile_with_frontend(core_api, frontend, ...)`
```

## Core modules (`gpu/shader/`)

- `core/shader_c_abi.cpp` / `shader_c_abi.h` — C99 ABI implementation (`bine_shader_core_get_api`,
  `bine_shader_core_compile_with_frontend`), ABI struct conversions, and handle wrappers.
- `core/resource_binding_desc.h`, `core/stage_interface_desc.h`, `core/shader_interfaces.h` —
  platform-neutral resource, stage interface, and custom emitter interfaces.
- `v2/cfg/` — CFG construction (`build.cpp`), dominators, natural loops, SCC, control-flow
  structuring (`structure*.cpp`), irreducible fallback (`state_machine.cpp`), EXEC analysis and
  lifting (`exec.cpp`, `exec_lift.cpp`), and CFG verification (`verify.cpp`).
- `v2/ir/` — SSA IR (`program.h`, `op.h`, `mem.h`, `type.h`, `register_model.h`), dominance/phi
  placement/renaming (`dominance.cpp`, `phi.cpp`, `rename.cpp`, `order.cpp`), local predicate
  elimination (`local_predicate.cpp`), integer interpolation fix (`integer_interpolation.cpp`),
  CPU IR interpreter (`interp.cpp`, with `FSin`/`FCos` in radians), and IR dumper (`dump.cpp`).
- `v2/plan/` — neutral resource/motion/upscale analyzers (`motion_plan.*`, `upscale_hints.*`).
- `v2/spirv/` — Vulkan SPIR-V 1.3 emitter (`spirv_generate.cpp`, `spirv_alu.cpp`,
  `spirv_atomic.cpp`, `spirv_control.cpp`, `spirv_conv.cpp`, `spirv_interface.cpp`,
  `spirv_memory.cpp`, `spirv_motion.cpp`, `spirv_resource.cpp`, `spirv_state_machine.cpp`,
  `spirv_tess.cpp`, `spirv_value.cpp`, `spirv_aux.cpp`, `spirv_inject.cpp`) and SPIRV-Tools
  validator (`validate.cpp`). Atomic and image-query emission use explicit `Ir::AtomicOp` and
  `Ir::ImageQueryOp` enums on `Ir::MemInfo` rather than parsing platform mnemonic strings.
- `v2/inject.cpp` / `v2/inject_eval.cpp` — shader mod expression DSL and evaluator.

## PS4/GCN frontend (`gpu/platforms/ps4/shader/v2/`)

The PS4/GCN decoder, IR builder, memory lowering, format/SRT planner, and PS4-specific SPIR-V
custom emitter live in `gpu/platforms/ps4/shader/v2/` and connect to `bine_shader_core` via
`BineShaderCoreApi` (`ps4_core_proxy.h`) and `BineShaderFrontendGetVtable` (`pipeline.cpp`).
- `V_SIN_F32` / `V_COS_F32` multiply their revolution input by `2π` before emitting radian
  `Op::FSin` / `Op::FCos`.
- `mem/buffer.cpp`, `mem/image.cpp`, `mem/shared.cpp` decode GCN mnemonics into explicit
  `AtomicOp`, `ImageQueryOp`, and `return_old` fields on `MemInfo`.
