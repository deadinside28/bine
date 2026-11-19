// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/v2/pipeline.h"

#include <atomic>
#include <chrono>
#include <cstdio>

#include "shader/v2/cfg/cfg.h"
#include "shader/v2/decode/decode.h"
#include "shader/v2/ir/build.h"
#include "shader/v2/ir/integer_interpolation.h"

namespace GcnV2 {

namespace {
std::string Trim(std::string message, size_t limit = 120) {
    if (message.size() > limit) {
        message.resize(limit);
    }
    return message;
}

/// Decode, CFG, IR and the plan: everything Translate needs before the draw's stage info can
/// name the module's image types. Both Translate and BuildProgramPlan run this one sequence, so
/// the plan the stage adapter resolved its T#s from is the plan the module is generated from.
bool BuildFrontEnd(std::span<const u32> code, Translation& out) {
    const auto bytes =
        std::span<const u8>{reinterpret_cast<const u8*>(code.data()), code.size() * sizeof(u32)};
    std::vector<Inst> insts;
    DecodeError decode_error;
    if (!DecodeProgram(bytes, insts, &decode_error)) {
        out.reason = "decode";
        out.detail = Trim(decode_error.message);
        return false;
    }
    Cfg::BuildError cfg_error;
    if (!Cfg::Build(insts, out.cfg, &cfg_error)) {
        out.reason = "cfg";
        out.detail = Trim(cfg_error.message);
        return false;
    }
    Cfg::AnalyzeExec(insts, out.cfg);
    Cfg::DomError dom_error;
    if (!Cfg::ComputeDominators(out.cfg, out.dominators, &dom_error)) {
        out.reason = "dominators";
        out.detail = Trim(dom_error.message);
        return false;
    }
    Cfg::LoopInfo loops;
    Cfg::LoopError loop_error;
    if (!Cfg::FindLoops(out.cfg, out.dominators, loops, &loop_error)) {
        out.reason = "loops";
        out.detail = Trim(loop_error.message);
        return false;
    }
    Cfg::StructureError structure_error;
    if (!Cfg::Structure(out.cfg, out.dominators, loops, out.tree, &structure_error)) {
        out.reason = "structure";
        out.detail = Trim(structure_error.message);
        return false;
    }
    Ir::BuildError ir_error;
    if (!Ir::BuildIr(insts, out.cfg, out.dominators, out.tree, out.ir, &ir_error)) {
        out.reason = "ir";
        out.detail = Trim(ir_error.message);
        return false;
    }
    out.plan = Plan::BuildPlan(out.ir);
    out.requires_wave64 = Plan::RequiresWave64(out.ir, out.plan);
    return true;
}
} // namespace

bool BuildProgramPlan(std::span<const u32> code, Plan::Plan& plan, std::string& reason,
                      std::string& detail, Spirv::Stage stage, bool* requires_wave64) {
    Translation out;
    if (!BuildFrontEnd(code, out)) {
        if (requires_wave64 != nullptr) {
            *requires_wave64 = true;
        }
        reason = std::move(out.reason);
        detail = std::move(out.detail);
        return false;
    }
    if (requires_wave64 != nullptr) {
        *requires_wave64 = Plan::RequiresWave64(out.ir, out.plan, stage);
    }
    plan = std::move(out.plan);
    return true;
}

Translation Translate(std::span<const u32> code, Spirv::Stage stage,
                      const Spirv::VertexExportMap* exports, u32 subgroup_size,
                      const Spirv::ComputeInfo* compute, u32 user_data_binding,
                      const Plan::BufferFormatFetcher* formats,
                      const Spirv::GeometryInfo* geometry,
                      const Spirv::VertexStageInfo* vertex,
                      const Spirv::FragmentStageInfo* fragment, u32 user_data_mask,
                      bool user_data_vertex, bool buffer_offsets,
                      const Spirv::FloatModes* float_modes, const Inject::Program* injection,
                      bool bindless, bool table, bool table_draw_id,
                      const Spirv::TessellationInfo* tess, u64 program_hash,
                      bool table_writable, bool table_fmt_null,
                      const Spirv::ReadyInfo* ready) {
    Translation out;
    if (!BuildFrontEnd(code, out)) {
        return out;
    }
    out.requires_wave64 = Plan::RequiresWave64(out.ir, out.plan, stage);
    // The Pascal integer-interpolation fix: before the plan analyses see the program, a truncation
    // of an interpolated fragment input gets the 1 + 2^-16 scale the old backend applies on hosts
    // without barycentrics. A stage that does not need it keeps its IR unchanged (and its hash).
    if (stage == Spirv::Stage::Fragment && fragment != nullptr &&
        fragment->integer_interpolation_fix) {
        const u32 patched = Ir::ApplyIntegerInterpolationFix(out.ir);
        // The old backend's pass printed the same line for its first programs; it names the
        // program a scaled module belongs to when a run is read afterwards.
        if (patched != 0) {
            static std::atomic<u32> logged{0};
            if (logged.fetch_add(1) < 32) {
                std::printf("Shader: v2 integer interpolation fix, %u truncations in %016llx\n",
                            patched, static_cast<unsigned long long>(program_hash));
            }
        }
    }
    out.motion = Plan::AnalyzeMotionPlan(out.ir, out.plan);
    out.upscale = Plan::AnalyzeUpscale(out.ir, out.plan, stage, vertex, fragment);
    if (formats != nullptr) {
        std::string format_error;
        if (!Plan::ResolveBufferFormats(out.plan, *formats, &format_error)) {
            out.reason = "buffer_form";
            out.detail = Trim(format_error);
            return out;
        }
    }
    // BB_V2_BINDLESS: the set-1 arrays replace the per-slot descriptors of a fragment program
    // whose images are all plain 2D samples. The plan decides; the caller only asks for the mode.
    // The stage's specializations say which images keep their set-0 descriptor.
    out.bindless =
        bindless && Spirv::BindlessCompatible(out.plan, stage,
                                              fragment != nullptr ? &fragment->images : nullptr,
                                              fragment != nullptr && fragment->bindless_all);
    // BB_V2_TABLE: the row replaces the push block and the V# descriptors. A mod injection owns
    // push offset 128 and is refused earlier; a compute module keeps its descriptors.
    out.table = table && injection == nullptr && (stage == Spirv::Stage::Vertex ||
                                                  stage == Spirv::Stage::Fragment) &&
                Spirv::TableCompatible(out.plan, table_writable, table_fmt_null);
    out.table_draw_id = out.table && table_draw_id;
    Spirv::BindlessInfo bindless_info = Spirv::BindlessInfoFor(out.plan);
    Spirv::Error error;
    if (!Spirv::Generate(out.ir, out.cfg, out.dominators, out.tree, out.plan, stage, out.spirv,
                         &error, exports, subgroup_size, compute, geometry, tess,
                         user_data_binding, vertex, fragment, user_data_mask, user_data_vertex,
                         buffer_offsets, float_modes, injection,
                         out.bindless ? &bindless_info : nullptr, out.table, out.table_draw_id,
                         program_hash, ready, out.upscale.vs_role, &out.upscale)) {
        // If a writable V2Table module fails table guard/bounds lowering (for instance, a store
        // or atomic inside a loop header or past table row bounds), fall back to set-0
        // StorageBuffer descriptors for this program rather than refusing v2 translation.
        if (out.table && (table_writable || error.reason == "table_loop_store")) {
            out.table = false;
            out.table_draw_id = false;
            out.spirv.clear();
            error = {};
            if (Spirv::Generate(out.ir, out.cfg, out.dominators, out.tree, out.plan, stage,
                                out.spirv, &error, exports, subgroup_size, compute, geometry, tess,
                                user_data_binding, vertex, fragment, user_data_mask,
                                user_data_vertex, buffer_offsets, float_modes, injection,
                                out.bindless ? &bindless_info : nullptr, false, false,
                                program_hash, ready, out.upscale.vs_role, &out.upscale)) {
                out.uses_flat_ud = error.uses_flat_ud;
                out.ok = true;
                return out;
            }
        }
        out.reason = error.reason.empty() ? "unknown" : error.reason;
        out.detail = Trim(error.detail);
        return out;
    }
    out.uses_flat_ud = error.uses_flat_ud;
    out.ok = true;
    return out;
}

} // namespace GcnV2
