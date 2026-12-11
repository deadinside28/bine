// SPDX-FileCopyrightText: Copyright 2026 bbport contributors

// SPDX-License-Identifier: LGPL-3.0-or-later
// bbport translator v2, step 5: module assembly and the supported-subset gate. A program is
// refused before any code is emitted when it needs an instruction, resource form or control-flow
// shape the first slice does not lower; the corpus report counts those reasons.
#include <algorithm>
#include <array>
#include <cstdio>

#include "shader/v2/host.h"
#include "shader/v2/spirv/spirv_builder.h"

namespace GcnV2::Spirv {

namespace {

[[nodiscard]] const char* StageNameNeutral(Core::ShaderStage stage) noexcept {
    return Core::ShaderStageName(stage);
}

[[nodiscard]] const char* StageTag(const Core::StageInterfaceDesc& desc) noexcept {
    if (!desc.stage_tag.empty()) {
        return desc.stage_tag.c_str();
    }
    switch (desc.stage) {
    case Core::ShaderStage::Vertex:
        return "VS";
    case Core::ShaderStage::Fragment:
        return "PS";
    case Core::ShaderStage::Compute:
        return "CS";
    case Core::ShaderStage::Geometry:
        return "GS";
    case Core::ShaderStage::TessControl:
        return "HS";
    case Core::ShaderStage::TessEval:
        return "DS";
    }
    return "??";
}

[[nodiscard]] bool IsStorageImageUsage(const Core::ResourceBindingDesc& resource) noexcept {
    return (resource.usage_mask & (Core::UsageStore | Core::UsageAtomic)) != 0;
}

[[nodiscard]] u32 ImageSpatialDimensions(const Core::ResourceBindingDesc* res) noexcept {
    if (res == nullptr) {
        return 2;
    }
    switch (res->dim) {
    case Core::ImageDim::Dim1D:
        return 1;
    case Core::ImageDim::Dim2D:
        return 2;
    case Core::ImageDim::Dim3D:
        return 3;
    }
    return 2;
}

[[nodiscard]] u32 ImageCoordinateCount(const Core::ResourceBindingDesc* res) noexcept {
    if (res == nullptr) {
        return 2;
    }
    switch (res->dim) {
    case Core::ImageDim::Dim1D:
        return res->arrayed ? 2u : 1u;
    case Core::ImageDim::Dim2D:
        return res->arrayed ? 3u : 2u;
    case Core::ImageDim::Dim3D:
        return 3u;
    }
    return 2;
}

[[nodiscard]] u32 ImageModifierWords(u32 mods, const Core::ResourceBindingDesc* res) noexcept {
    u32 words = 0;
    words += (mods & Ir::ImageModBit(Ir::ImageModOffset)) != 0 ? 1u : 0u;
    words += (mods & Ir::ImageModBit(Ir::ImageModLodBias)) != 0 ? 1u : 0u;
    words += (mods & Ir::ImageModBit(Ir::ImageModPcf)) != 0 ? 1u : 0u;
    if ((mods & (Ir::ImageModBit(Ir::ImageModDerivative) |
                 Ir::ImageModBit(Ir::ImageModCoarseDerivative))) != 0) {
        words += 2u * ImageSpatialDimensions(res);
    }
    return words;
}

std::string ModifierNames(u32 mods) {
    std::string names;
    const auto add = [&names, mods](Ir::ImageMod modifier, const char* name) {
        if ((mods & Ir::ImageModBit(modifier)) == 0) {
            return;
        }
        if (!names.empty()) {
            names += '+';
        }
        names += name;
    };
    add(Ir::ImageModLod, "lod");
    add(Ir::ImageModLodBias, "bias");
    add(Ir::ImageModLodClamp, "clamp");
    add(Ir::ImageModDerivative, "deriv");
    add(Ir::ImageModCoarseDerivative, "coarse");
    add(Ir::ImageModLevel0, "lz");
    add(Ir::ImageModPcf, "pcf");
    add(Ir::ImageModOffset, "offset");
    return names;
}

const std::string& MemName(const Ir::Program& program, const Ir::MemInfo& mem) {
    static const std::string unknown = "?";
    return mem.name < program.mem_names.size() ? program.mem_names[mem.name] : unknown;
}

[[maybe_unused]] [[nodiscard]] u32 GeomInputVertices(Core::GeomInputPrim prim) noexcept {
    switch (prim) {
    case Core::GeomInputPrim::Points:
        return 1;
    case Core::GeomInputPrim::Lines:
        return 2;
    case Core::GeomInputPrim::LinesAdjacency:
        return 4;
    case Core::GeomInputPrim::Triangles:
        return 3;
    case Core::GeomInputPrim::TrianglesAdjacency:
        return 6;
    }
    return 3;
}

constexpr u64 kPinnedLaneLoadEpochBit = 1ull << 62;

[[nodiscard]] bool IsTrivialFullOrZeroMask(const Ir::Program& program, u32 id,
                                           Core::ShaderStage stage) noexcept {
    if (id >= program.values.size()) {
        return false;
    }
    const Ir::ValueInfo& info = program.values[id];
    if (info.kind == Ir::ValueKind::Entry) {
        return stage == Core::ShaderStage::Fragment && info.var != Ir::NoVar &&
               program.IsExecVar(info.var) &&
               (info.entry_bits == 0ull || info.entry_bits == ~u64{0});
    }
    if (info.kind != Ir::ValueKind::Inst || info.block >= program.blocks.size()) {
        return false;
    }
    const Ir::Block& blk = program.blocks[info.block];
    if (info.index >= blk.insts.size()) {
        return false;
    }
    const Ir::Inst& def = blk.insts[info.index];
    if (def.type != Ir::Type::B64) {
        return false;
    }
    if (def.op == Ir::Op::Const && def.imm == 0u) {
        return true;
    }
    if (def.op == Ir::Op::Make64) {
        const auto args = program.Args(def);
        if (args.size() == 2 && args[0] < program.values.size() &&
            args[1] < program.values.size()) {
            const Ir::ValueInfo& lo_i = program.values[args[0]];
            const Ir::ValueInfo& hi_i = program.values[args[1]];
            if (lo_i.kind == Ir::ValueKind::Inst && hi_i.kind == Ir::ValueKind::Inst &&
                lo_i.block < program.blocks.size() && hi_i.block < program.blocks.size()) {
                const Ir::Inst& lo = program.blocks[lo_i.block].insts[lo_i.index];
                const Ir::Inst& hi = program.blocks[hi_i.block].insts[hi_i.index];
                if (lo.op == Ir::Op::Const && hi.op == Ir::Op::Const) {
                    return (lo.imm == 0u && hi.imm == 0u) ||
                           (lo.imm == ~u32{0} && hi.imm == ~u32{0});
                }
            }
        }
    }
    return false;
}

[[nodiscard]] bool NeedsSubgroupLaneLoad(const Ir::Program& program, Core::ShaderStage stage,
                                         u32 subgroup_size, bool lane_regions_emitted,
                                         bool has_custom_emitter) noexcept {
    if (stage == Core::ShaderStage::Compute && subgroup_size == 32) {
        return false;
    }
    if (has_custom_emitter &&
        (stage == Core::ShaderStage::TessControl || stage == Core::ShaderStage::TessEval)) {
        return true;
    }
    for (const Ir::Block& block : program.blocks) {
        for (const Ir::Inst& inst : block.insts) {
            if (inst.op == Ir::Op::Nop) {
                continue;
            }
            const auto args = program.Args(inst);
            switch (inst.op) {
            case Ir::Op::Mbcnt:
            case Ir::Op::WriteLane:
                return true;
            case Ir::Op::LaneMask:
            case Ir::Op::LaneRegionBegin:
                if (args.empty() || !IsTrivialFullOrZeroMask(program, args[0], stage)) {
                    return true;
                }
                break;
            case Ir::Op::LaneSelect:
                if (((inst.flags & Ir::FlagRegionMerge) == 0 || !lane_regions_emitted) &&
                    (args.empty() || !IsTrivialFullOrZeroMask(program, args[0], stage))) {
                    return true;
                }
                break;
            default:
                if (Ir::IsMemoryOp(inst.op) && inst.imm < program.mem.size()) {
                    const Ir::MemInfo& mem = program.mem[inst.imm];
                    if (mem.kind == Ir::MemKind::Swizzle ||
                        mem.kind == Ir::MemKind::DataAppend ||
                        mem.kind == Ir::MemKind::DataConsume ||
                        mem.space == Ir::MemSpace::Gds) {
                        return true;
                    }
                    if (mem.exec_arg != Ir::NoArg &&
                        (mem.exec_arg >= args.size() ||
                         !IsTrivialFullOrZeroMask(program, args[mem.exec_arg], stage))) {
                        return true;
                    }
                }
                break;
            }
        }
    }
    return false;
}

} // namespace

Builder::Builder(const Ir::Program& program, const Cfg::Program& cfg,
                 const Cfg::Dominators& dominators, const Cfg::Tree& tree,
                 std::span<const Core::ResourceBindingDesc> resources,
                 std::span<const u32> node_slots, std::span<const u32> node_sampler_slots,
                 const Core::StageInterfaceDesc& stage_interface,
                 const Core::BackendOptions& options)
    : program_{program}, cfg_{cfg}, dominators_{dominators}, tree_{tree},
      resources_{resources.begin(), resources.end()},
      node_slots_{node_slots.begin(), node_slots.end()},
      node_sampler_slots_{node_sampler_slots.begin(), node_sampler_slots.end()},
      stage_interface_{stage_interface}, options_{options},
      stage_{stage_interface.stage}, program_hash_{stage_interface.program_hash},
      subgroup_size_{options.subgroup_size != 0 ? options.subgroup_size
                                                : stage_interface.subgroup_size},
      injection_{options.injection}, custom_emitter_{options.custom_memory_emitter},
      bindless_{stage_interface.bindless.enabled},
      bindless_all_{stage_interface.bindless.all_kinds},
      scene_jitter_enabled_{stage_interface.stage == Core::ShaderStage::Vertex &&
                            stage_interface.scene_jitter &&
                            (stage_interface.dynamic_scene_jitter ||
                             stage_interface.scene_jitter_address != 0) &&
                            !stage_interface.clip_disabled && options.upscale != nullptr &&
                            (options.upscale->vs_role == Core::VsRoleHint::Scene3D ||
                             options.upscale->vs_role == Core::VsRoleHint::Skybox)},
      table_{stage_interface.table.enabled},
      table_draw_id_{stage_interface.table.draw_id && stage_interface.table.enabled},
      user_data_binding_{stage_interface.user_data_binding},
      binding_slot_{stage_interface.stage_binding_slot},
      user_data_mask_{stage_interface.user_data_mask},
      user_data_vertex_{stage_interface.user_data_vertex},
      buffer_offsets_{options.buffer_offsets && stage_interface.buffer_offsets},
      table_opt_{!V2EnvOff("BB_V2_TABLE_OPT")},
      mem_live_wide_{V2EnvOff("BB_V2_MEM_LIVE_WIDE")},
      gather_opt_{!V2EnvOff("BB_V2_GATHER_OPT")},
      smart_interp_{!V2EnvOff("BB_V2_SMART_INTERP")},
      uniform_bindless_push_{!V2EnvOff("BB_V2_UNIFORM_BINDLESS_PUSH")},
      ssa_opt_{!V2EnvOff("BB_V2_SSA_OPT")},
      cfg_struct_opt_{!V2EnvOff("BB_V2_CFG_STRUCT_OPT")},
      fast_split_ballot_{!V2EnvOff("BB_V2_FAST_SPLIT_BALLOT")},
      cond_wave_sync_{!V2EnvOff("BB_V2_COND_WAVE_SYNC")},
      module_{0x00010300u}, ir_of_cfg_(cfg.blocks.size(), Ir::NoBlock),
      cfg_of_ir_(program.blocks.size(), Cfg::NoBlock), loops_(cfg.blocks.size()),
      controls_(cfg.blocks.size()), merge_owner_(cfg.blocks.size() + 1, Cfg::NoBlock),
      split_merges_(cfg.blocks.size()), split_emitted_(cfg.blocks.size(), 0) {
    for (u32 i = 0; i < program.blocks.size(); ++i) {
        const u32 cfg_block = program.blocks[i].cfg_block;
        cfg_of_ir_[i] = cfg_block;
        if (cfg_block < ir_of_cfg_.size()) {
            ir_of_cfg_[cfg_block] = i;
        }
    }
    values_.assign(program.values.size(), {});
    value_types_.assign(program.values.size(), {});
    value_ready_.assign(program.values.size(), 0);
    block_labels_.resize(program.blocks.size());
    cfg_labels_.assign(cfg.blocks.size(), {});
}

bool Builder::Fail(std::string reason, std::string detail) {
    if (!failed_) {
        reason_ = std::move(reason);
        detail_ = std::move(detail);
        failed_ = true;
    }
    return false;
}

bool Builder::MemorySupported(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    if (custom_emitter_ != nullptr) {
        bool handled = false;
        const bool ok = custom_emitter_->CheckMemorySupported(*this, inst, mem, handled);
        if (handled) {
            return ok;
        }
    }
    const u32 slot = MemSlot(inst);
    switch (mem.kind) {
    case Ir::MemKind::CacheOp:
        return true;
    case Ir::MemKind::ScalarLoad:
        if (mem.words == 0) {
            return Fail("memory_kind", "scalar load without a result");
        }
        return true;
    case Ir::MemKind::BufferLoad:
    case Ir::MemKind::BufferStore: {
        if ((mem.flags & (Ir::MemLds | Ir::MemTfe)) != 0) {
            std::string detail;
            if ((mem.flags & Ir::MemLds) != 0) detail = "lds";
            if ((mem.flags & Ir::MemTfe) != 0) detail += " tfe";
            detail += " dfmt=" + std::to_string(mem.dfmt) + " nfmt=" + std::to_string(mem.nfmt);
            return Fail("buffer_form", detail);
        }
        if ((mem.flags & (Ir::MemTyped | Ir::MemFormatted)) != 0) {
            return Fail("buffer_form", "formatted buffer requires platform emitter");
        }
        if (mem.size != 0 && mem.size != 4) {
            if ((mem.kind == Ir::MemKind::BufferLoad || mem.kind == Ir::MemKind::BufferStore) &&
                (mem.size == 1 || mem.size == 2)) {
                return true;
            }
            if (mem.size == 8 || mem.size == 12 || mem.size == 16) {
                return true;
            }
            return Fail("buffer_element", std::to_string(mem.size));
        }
        return true;
    }
    case Ir::MemKind::ImageSample:
    case Ir::MemKind::ImageGather:
    case Ir::MemKind::ImageLoad:
    case Ir::MemKind::ImageStore: {
        const bool fallback = slot == Core::NoResourceSlot || slot >= resources_.size();
        if (fallback && mem.kind == Ir::MemKind::ImageStore) {
            return Fail("dynamic_resource", "storage image");
        }
        const Core::ResourceBindingDesc* resource = fallback ? nullptr : &resources_[slot];
        if (resource != nullptr) {
            constexpr u32 read_usage =
                Core::UsageSample | Core::UsageGather | Core::UsageLoad;
            if ((resource->usage_mask & Core::UsageStore) != 0 &&
                (resource->usage_mask & read_usage) != 0) {
                return Fail("image_usage", "mixed sample/store");
            }
            if (mem.kind == Ir::MemKind::ImageStore) {
                if ((resource->usage_mask & Core::UsageStore) == 0) {
                    return Fail("image_usage", "store on a sampled image");
                }
            } else if ((resource->usage_mask & Core::UsageStore) != 0) {
                return Fail("image_usage", "sample/load on a storage image");
            }
        }
        if ((mem.kind == Ir::MemKind::ImageSample || mem.kind == Ir::MemKind::ImageGather) &&
            (inst.imm >= node_sampler_slots_.size() ||
             node_sampler_slots_[inst.imm] == Core::NoResourceSlot) &&
            (custom_emitter_ == nullptr || V2EnvOff("BB_V2_DYNAMIC_SAMPLER"))) {
            return Fail("dynamic_resource", "sampler:missing");
        }
        const u32 forbidden =
            options_.allow_image_mods ? 0u
                                      : (Ir::ImageModBit(Ir::ImageModCoarseDerivative) |
                                         Ir::ImageModBit(Ir::ImageModLodClamp));
        if ((mem.image_mods & forbidden) != 0) {
            return Fail("image_modifier", std::to_string(mem.image_mods) + " " +
                                             ModifierNames(mem.image_mods & forbidden));
        }
        if (mem.kind == Ir::MemKind::ImageGather &&
            (mem.image_mods & (Ir::ImageModBit(Ir::ImageModLodBias) |
                               Ir::ImageModBit(Ir::ImageModDerivative) |
                               Ir::ImageModBit(Ir::ImageModLod))) != 0) {
            return Fail("image_modifier", "gather with bias/derivatives/LOD " +
                                             ModifierNames(mem.image_mods));
        }
        if (mem.dmask == 0 && mem.kind != Ir::MemKind::ImageStore) {
            return Fail("image_dmask", "empty dmask");
        }
        if (mem.kind == Ir::MemKind::ImageGather && std::popcount(mem.dmask) != 1) {
            return Fail("image_dmask", "gather needs exactly one channel");
        }
        const bool arrayed =
            resource != nullptr
                ? (resource->arrayed || (resource->usage_mask & Core::UsageArray) != 0)
                : (mem.flags & Ir::MemDa) != 0;
        if (fallback && arrayed) {
            return Fail("dynamic_resource", "arrayed image without a descriptor");
        }
        if (mem.kind == Ir::MemKind::ImageGather && resource != nullptr &&
            resource->dim != Core::ImageDim::Dim2D) {
            return Fail("image_dim", "gather on a non-2D image");
        }
        const bool has_compare =
            (mem.image_mods & Ir::ImageModBit(Ir::ImageModPcf)) != 0 &&
            (mem.kind == Ir::MemKind::ImageSample || mem.kind == Ir::MemKind::ImageGather);
        if (has_compare && resource != nullptr) {
            if (resource->sample_class != Core::SampleClass::Float) {
                return Fail("image_format", "compare on an integer image");
            }
            if (resource->dim != Core::ImageDim::Dim2D) {
                return Fail("image_dim", "compare on a non-2D image");
            }
        }
        const u32 coordinates =
            resource != nullptr ? ImageCoordinateCount(resource) : (arrayed ? 3u : 2u);
        const u32 modifier_words = ImageModifierWords(mem.image_mods, resource);
        if (mem.address_words < modifier_words + coordinates) {
            return Fail("image_coordinate", "not enough address words");
        }
        const bool lod_operand = (mem.image_mods & Ir::ImageModBit(Ir::ImageModLod)) != 0;
        if (lod_operand && mem.address_words < modifier_words + coordinates + 1) {
            return Fail("image_lod", "explicit LOD without an operand");
        }
        if (mem.kind == Ir::MemKind::ImageStore &&
            mem.data_words < u32(std::popcount(mem.dmask))) {
            return Fail("image_store_data", "not enough data words");
        }
        return true;
    }
    case Ir::MemKind::SharedLoad:
    case Ir::MemKind::SharedStore: {
        if (mem.space != Ir::MemSpace::Shared || (mem.flags & Ir::MemGds) != 0) {
            return Fail("shared_or_atomic", MemName(program_, mem));
        }
        if (stage_ == Core::ShaderStage::TessControl || stage_ == Core::ShaderStage::TessEval) {
            if (mem.size != 4 && mem.size != 8) {
                return Fail("tess_size", MemName(program_, mem));
            }
            return true;
        }
        if (stage_ != Core::ShaderStage::Compute) {
            return Fail("shared_or_atomic", MemName(program_, mem) + " LDS needs compute");
        }
        if (stage_interface_.shared_memory_bytes == 0) {
            return Fail("lds_size", MemName(program_, mem));
        }
        return true;
    }
    case Ir::MemKind::Swizzle:
        if (program_.Args(inst).empty()) {
            return Fail("swizzle", "missing source operand");
        }
        return true;
    case Ir::MemKind::BufferAtomic: {
        if ((mem.flags & (Ir::MemTyped | Ir::MemFormatted | Ir::MemLds | Ir::MemTfe)) != 0) {
            return Fail("buffer_atomic", MemName(program_, mem) + " form");
        }
        if (mem.size == 8) {
            return Fail("buffer_atomic", MemName(program_, mem) + " needs int64 atomics");
        }
        if (mem.size != 4) {
            return Fail("buffer_atomic", MemName(program_, mem) + " form");
        }
        return true;
    }
    case Ir::MemKind::SharedAtomic: {
        if (mem.space != Ir::MemSpace::Shared ||
            (mem.flags & (Ir::MemGds | Ir::MemDual)) != 0) {
            return Fail("shared_atomic", MemName(program_, mem));
        }
        if (stage_ != Core::ShaderStage::Compute) {
            return Fail("shared_atomic", MemName(program_, mem) + " LDS needs compute");
        }
        if (stage_interface_.shared_memory_bytes == 0) {
            return Fail("lds_size", MemName(program_, mem));
        }
        if (mem.size == 8) {
            return Fail("shared_atomic", MemName(program_, mem) + " needs int64 atomics");
        }
        if (mem.size != 4) {
            return Fail("shared_atomic", MemName(program_, mem) + " form");
        }
        return true;
    }
    case Ir::MemKind::ImageAtomic: {
        if (stage_ != Core::ShaderStage::Compute) {
            return Fail("shared_or_atomic", MemName(program_, mem));
        }
        return true;
    }
    case Ir::MemKind::DataAppend:
    case Ir::MemKind::DataConsume: {
        const std::string_view name = MemName(program_, mem);
        if (subgroup_size_ == 32 && stage_ == Core::ShaderStage::Fragment) {
            return Fail("wave32_fragment_gds", "helper invocation cannot carry the counter update");
        }
        if (mem.image_query_op == Ir::ImageQueryOp::OrderedCount) {
            return Fail("gds_counter", std::string(name));
        }
        if (mem.address_arg == Ir::NoArg || mem.exec_arg == Ir::NoArg) {
            return Fail("gds_counter", std::string(name) + " missing address or EXEC");
        }
        const bool fallback = slot == Core::NoResourceSlot || slot >= resources_.size();
        if (fallback || resources_[slot].kind != Core::ResourceKind::Gds) {
            return Fail("gds_counter", std::string(name) + " without a GDS slot");
        }
        if (subgroup_size_ != 32 && subgroup_size_ != 64) {
            return Fail("wave_size", std::string(name));
        }
        return true;
    }
    case Ir::MemKind::ImageQuery: {
        const std::string_view name =
            mem.name < program_.mem_names.size()
                ? std::string_view(program_.mem_names[mem.name])
                : std::string_view("?");
        const bool resinfo = mem.image_query_op == Ir::ImageQueryOp::ResInfo;
        const bool get_lod = mem.image_query_op == Ir::ImageQueryOp::Lod;
        if (!resinfo && !get_lod) {
            return Fail("image_query", std::string(name));
        }
        const bool fallback = slot == Core::NoResourceSlot || slot >= resources_.size();
        const Core::ResourceBindingDesc* resource = fallback ? nullptr : &resources_[slot];
        const bool arrayed =
            resource != nullptr
                ? (resource->arrayed || (resource->usage_mask & Core::UsageArray) != 0)
                : (mem.flags & Ir::MemDa) != 0;
        if (fallback && arrayed) {
            return Fail("dynamic_resource", "arrayed image without a descriptor");
        }
        if (!fallback && (resource->usage_mask & Core::UsageStore) != 0 &&
            (resource->usage_mask & (Core::UsageSample | Core::UsageGather | Core::UsageLoad)) ==
                0) {
            return Fail("image_query", "query on a storage image");
        }
        if (get_lod) {
            if (stage_ != Core::ShaderStage::Fragment) {
                return Fail("image_stage", "GET_LOD outside a fragment program");
            }
            if ((inst.imm >= node_sampler_slots_.size() ||
                 node_sampler_slots_[inst.imm] == Core::NoResourceSlot) &&
                (custom_emitter_ == nullptr || V2EnvOff("BB_V2_DYNAMIC_SAMPLER"))) {
                return Fail("dynamic_resource", "sampler:missing");
            }
            const u32 coordinates =
                resource != nullptr ? ImageCoordinateCount(resource)
                                    : ((mem.flags & Ir::MemDa) != 0 ? 3u : 2u);
            if (mem.address_words < coordinates) {
                return Fail("image_coordinate", "not enough address words");
            }
        } else if (mem.address_words < 1) {
            return Fail("image_coordinate", "RESINFO without a LOD word");
        }
        return true;
    }
    case Ir::MemKind::Clock:
        return Fail("clock", "S_MEMTIME is outside the first slice");
    case Ir::MemKind::Export:
        return true;
    case Ir::MemKind::Interp:
        if (stage_ != Core::ShaderStage::Fragment) {
            return Fail("interp_stage", "VINTRP outside a fragment program");
        }
        if (mem.attr >= 32 || mem.chan >= 4) {
            return Fail("interp_attr", std::to_string(mem.attr));
        }
        return true;
    }
    return Fail("memory_kind", Ir::OpName(inst.op));
}

bool Builder::CheckSupported() {
    if (custom_emitter_ != nullptr && !custom_emitter_->CheckProgramSupported(*this)) {
        return false;
    }
    if (stage_ == Core::ShaderStage::TessControl || stage_ == Core::ShaderStage::TessEval) {
        if (stage_interface_.tess_input_control_points == 0 ||
            stage_interface_.tess_input_control_points > 32 ||
            stage_interface_.tess_output_control_points == 0 ||
            stage_interface_.tess_output_control_points > 32) {
            return Fail("tess_state", "control point count");
        }
    }
    if (stage_ == Core::ShaderStage::Geometry) {
        if (stage_interface_.geom_output_vertices == 0 ||
            stage_interface_.geom_output_vertices > 256) {
            return Fail("geometry_state", std::to_string(stage_interface_.geom_output_vertices));
        }
        if (stage_interface_.geom_invocations == 0 || stage_interface_.geom_invocations > 32) {
            return Fail("geometry_state", "invocations");
        }
    }
    if (stage_ == Core::ShaderStage::Compute) {
        if (subgroup_size_ != 32 && subgroup_size_ != 64) {
            return Fail("wave_size", "compute needs subgroup size 32 or 64");
        }
        u64 threads = 1;
        for (const u32 count : stage_interface_.local_size) {
            if (count == 0 || count > 1024) {
                return Fail("compute_size", std::to_string(count));
            }
            threads *= count;
        }
        if (threads > 1024) {
            return Fail("compute_size", std::to_string(threads));
        }
        if (stage_interface_.shared_memory_bytes > 65536 ||
            stage_interface_.shared_memory_bytes % 4 != 0) {
            return Fail("compute_lds", std::to_string(stage_interface_.shared_memory_bytes));
        }
    }
    if (SplitComputeWave()) {
        bool collective = stage_interface_.swizzle_nodes != 0;
        bool varying_control = false;
        const auto check_control = [&](u32 id) {
            if (id >= program_.values.size()) return;
            const auto& value = program_.Value(id);
            if (value.var == Ir::NoVar) return;
            varying_control |= !value.uniform && program_.reg_model != nullptr &&
                               program_.reg_model->IsControlVar(u16(value.var));
        };
        for (const auto& block : program_.blocks) {
            for (const auto& phi : block.phis) check_control(phi.result);
            for (const auto& inst : block.insts) {
                check_control(inst.result);
                collective |= inst.op == Ir::Op::Ballot || inst.op == Ir::Op::ReadLane ||
                              inst.op == Ir::Op::ReadFirstLane || inst.op == Ir::Op::Barrier;
                if (Ir::IsMemoryOp(inst.op) && inst.imm < program_.mem.size()) {
                    const auto kind = program_.mem[inst.imm].kind;
                    collective |= kind == Ir::MemKind::DataAppend || kind == Ir::MemKind::DataConsume;
                }
            }
        }
        if (collective && varying_control) {
            return Fail("wave32_workgroup_control", "wave collective with varying scalar control");
        }
    }
    if (stage_interface_.swizzle_nodes != 0 && subgroup_size_ != 32 && subgroup_size_ != 64) {
        return Fail("wave_size", std::to_string(subgroup_size_));
    }
    if (program_.order_fallback && !state_machine_) {
        return Fail("order_fallback", "structured tree did not cover the program");
    }
    if (program_.memory_unsupported != 0) {
        return Fail("memory_unsupported", std::to_string(program_.memory_unsupported));
    }
    if (program_.blocks.empty()) {
        return Fail("empty_program", {});
    }
    for (u32 b = 0; b < cfg_.blocks.size(); ++b) {
        if (dominators_.reachable[b] == 0) {
            continue;
        }
        const Cfg::Block& block = cfg_.blocks[b];
        if (block.succ.size() > 2) {
            return Fail("successors", std::to_string(b));
        }
        for (const Cfg::Edge& edge : block.succ) {
            if (edge.kind == Cfg::EdgeKind::Indirect) {
                return Fail("indirect_branch", std::to_string(b));
            }
        }
        if (block.succ.size() == 2 && !state_machine_ && !IsLoopHeader(b) &&
            controls_[b].selection_merge == Cfg::NoBlock) {
            return Fail("branch_without_merge", std::to_string(b));
        }
    }
    for (const Ir::Block& block : program_.blocks) {
        for (const Ir::Inst& inst : block.insts) {
            if (inst.op == Ir::Op::Opaque) {
                const std::string name =
                    inst.imm < program_.opaque_names.size() ? program_.opaque_names[inst.imm]
                                                            : "opaque";
                return Fail("opaque_alu", name);
            }
            if (stage_ != Core::ShaderStage::Compute && subgroup_size_ == 32 &&
                inst.op == Ir::Op::ReadLane) {
                bool local = false;
                const auto args = program_.Args(inst);
                if (args.size() >= 2 && args[1] < program_.values.size()) {
                    const auto& value = program_.Value(args[1]);
                    if (value.kind == Ir::ValueKind::Inst && value.block < program_.blocks.size()) {
                        const auto& def = program_.blocks[value.block].insts[value.index];
                        local = def.op == Ir::Op::Const && (def.imm & 63u) < 32;
                    }
                }
                if (!local) return Fail("wave32_readlane", "graphics source may name absent lane 32..63");
            }
            if (inst.op == Ir::Op::Nop) {
                continue;
            }
            if (inst.op == Ir::Op::LaneRegionBegin || inst.op == Ir::Op::LaneRegionEnd ||
                inst.op == Ir::Op::Demote) {
                continue;
            }
            if (inst.op == Ir::Op::EmitVertex || inst.op == Ir::Op::EndPrimitive) {
                if (stage_ != Core::ShaderStage::Geometry) {
                    return Fail("emit_stage", StageNameNeutral(stage_));
                }
                continue;
            }
            if (inst.op == Ir::Op::Barrier) {
                if (stage_ != Core::ShaderStage::Compute &&
                    stage_ != Core::ShaderStage::TessControl) {
                    return Fail("barrier_stage", StageNameNeutral(stage_));
                }
                continue;
            }
            if (Ir::IsMemoryOp(inst.op)) {
                if (inst.imm >= program_.mem.size()) {
                    return Fail("memory_payload", std::to_string(inst.imm));
                }
                if (!MemorySupported(inst, program_.mem[inst.imm])) {
                    return false;
                }
                continue;
            }
            if (!AluSupported(inst.op)) {
                return Fail("alu_op", Ir::OpName(inst.op));
            }
        }
    }
    return true;
}

bool Builder::EmitInst(const Ir::Block& block, const Ir::Inst& inst) {
    if (inst.op == Ir::Op::Nop) {
        return true;
    }
    if (inst.op == Ir::Op::Barrier) {
        return EmitBarrier();
    }
    if (inst.op == Ir::Op::EmitVertex) {
        module_.OpEmitVertex();
        return true;
    }
    if (inst.op == Ir::Op::EndPrimitive) {
        module_.OpEndPrimitive();
        return true;
    }
    if (inst.op == Ir::Op::Demote) {
        if (stage_ != Core::ShaderStage::Fragment) {
            return true;
        }
        const auto args = program_.Args(inst);
        if (args.empty()) {
            return Fail("demote", "missing condition");
        }
        module_.AddExtension("SPV_EXT_demote_to_helper_invocation");
        module_.AddCapability(spv::Capability::DemoteToHelperInvocation);
        const Sirit::Id keep = As(Value(args[0]), T(Basic::Bool));
        const Sirit::Id inactive_label{module_.OpLabel()};
        const Sirit::Id merge_label{module_.OpLabel()};
        module_.OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(keep, merge_label, inactive_label);
        AddLabel(inactive_label);
        module_.OpDemoteToHelperInvocationEXT();
        module_.OpBranch(merge_label);
        AddLabel(merge_label);
        block_exit_labels_[current_block_] = merge_label;
        return true;
    }
    if (inst.op == Ir::Op::LaneRegionBegin || inst.op == Ir::Op::LaneRegionEnd) {
        return EmitLaneRegion(inst);
    }
    if (inst.op == Ir::Op::Opaque) {
        return Fail("opaque_alu", "unreachable after the supported check");
    }
    if (Ir::IsMemoryOp(inst.op)) {
        if (inst.imm >= program_.mem.size()) {
            return Fail("memory_payload", std::to_string(inst.imm));
        }
        const Ir::MemInfo& mem = program_.mem[inst.imm];
        return EmitMemory(block, inst, mem);
    }
    return EmitAlu(block, inst);
}

void Builder::AddLabel(Sirit::Id label) {
    module_.AddLabel(label);
    ++label_epoch_;
    if ((label_epoch_ & kPinnedLaneLoadEpochBit) != 0 && lane_load_.value != 0) {
        lane_load_epoch_ = label_epoch_;
    }
}

bool Builder::EmitBlock(const Ir::Block& block) {
    current_block_ = block.order;
    // Per-block memo: lane tests of one mask. SubgroupLocalInvocationId is function-invariant
    // and remains cached across blocks and internal labels when preloaded in entry_label_.
    lane_bits_.clear();
    if ((label_epoch_ & kPinnedLaneLoadEpochBit) == 0) {
        lane_load_ = {};
        lane_load_epoch_ = ~u64{0};
    }
    table_words_.clear();
    table_row_base_ = {};
    table_row_base_epoch_ = ~u64{0};
    AddLabel(block_labels_[block.order]);
    if (state_machine_) {
        EmitStateMachinePhis(block);
    } else {
        EmitPhis(block);
    }
    if (!state_machine_ && block.cfg_block < controls_.size() &&
        controls_[block.cfg_block].loop_body_label.value != 0) {
        // Keep the guest loop header separate from a nested selection or wave rendezvous.
        // Every edge that named this block now leaves from its body label.
        module_.OpLoopMerge(MergeLabel(block.cfg_block), ContinueLabel(block.cfg_block),
                            spv::LoopControlMask::MaskNone);
        module_.OpBranch(controls_[block.cfg_block].loop_body_label);
        AddLabel(controls_[block.cfg_block].loop_body_label);
        block_exit_labels_[block.order] = controls_[block.cfg_block].loop_body_label;
    }
    for (const Ir::Inst& inst : block.insts) {
        if (!EmitInst(block, inst)) {
            current_block_ = Ir::NoBlock;
            return false;
        }
    }
    if (state_machine_) {
        EmitStateMachineTerminator(block);
    } else {
        EmitTerminator(block);
    }
    current_block_ = Ir::NoBlock;
    return !failed_;
}

bool Builder::Run(std::vector<u32>& out, Error* error) {
    module_.AddCapability(spv::Capability::Shader);
    for (const auto& resource : resources_) {
        if (resource.kind != Core::ResourceKind::Image || !IsStorageImageUsage(resource)) {
            continue;
        }
        const bool formatless = resource.storage_format == Core::ImageFormatClass::Unknown;
        if (formatless) {
            module_.AddCapability(spv::Capability::StorageImageWriteWithoutFormat);
            if ((resource.usage_mask & Core::UsageLoad) != 0) {
                module_.AddCapability(spv::Capability::StorageImageReadWithoutFormat);
            }
        }
    }
    const bool vertex_motion =
        stage_ == Core::ShaderStage::Vertex && stage_interface_.motion_vectors;
    bool paged_resource = false;
    for (const auto& resource : resources_) {
        if (resource.is_paged) {
            paged_resource = true;
            break;
        }
    }
    if (custom_emitter_ != nullptr && !custom_emitter_->CheckPreconditions(*this)) {
        if (error != nullptr) {
            error->reason = reason_;
            error->detail = detail_;
        }
        return false;
    }
    const bool physical =
        vertex_motion || scene_jitter_enabled_ || table_ || paged_resource ||
        (custom_emitter_ != nullptr && custom_emitter_->RequiresPhysicalStorageBuffer());
    module_.SetMemoryModel(physical ? spv::AddressingModel::PhysicalStorageBuffer64
                                    : spv::AddressingModel::Logical,
                           spv::MemoryModel::GLSL450);
    if (physical) {
        module_.AddCapability(spv::Capability::PhysicalStorageBufferAddresses);
        module_.AddExtension("SPV_KHR_physical_storage_buffer");
    }
    if (stage_ == Core::ShaderStage::Fragment) {
        for (u32 id = 0; id < stage_interface_.color_export_spec_count; ++id) {
            SpecConstantU32(id);
        }
    }
    for (const Basic basic : {Basic::Bool, Basic::U16, Basic::I16, Basic::U32, Basic::I32,
                              Basic::U64, Basic::I64, Basic::F16, Basic::F32, Basic::F64}) {
        Undef(T(basic));
    }
    uses_ = Ir::BuildUses(program_);
    has_observable_outputs_ = stage_interface_.motion_vectors || options_.injection != nullptr;
    if (!has_observable_outputs_) {
        for (const Ir::Block& blk : program_.blocks) {
            for (const Ir::Inst& ins : blk.insts) {
                switch (ins.op) {
                case Ir::Op::Export:
                case Ir::Op::BufferStore:
                case Ir::Op::BufferAtomic:
                case Ir::Op::ImageStore:
                case Ir::Op::ImageAtomic:
                case Ir::Op::SharedStore:
                case Ir::Op::SharedAtomic:
                case Ir::Op::DataAppend:
                case Ir::Op::DataConsume:
                case Ir::Op::EmitVertex:
                case Ir::Op::EndPrimitive:
                case Ir::Op::Demote:
                    has_observable_outputs_ = true;
                    break;
                default:
                    break;
                }
                if (has_observable_outputs_) {
                    break;
                }
            }
            if (has_observable_outputs_) {
                break;
            }
        }
    }
    AnalyzeWaveSync();
    if (!CollectControl(tree_.root)) {
        if (error != nullptr) {
            error->reason = reason_;
            error->detail = detail_;
        }
        return false;
    }
    if (!CheckSupported()) {
        if (error != nullptr) {
            error->reason = reason_;
            error->detail = detail_;
        }
        return false;
    }
    if (!DeclareResources()) {
        if (error != nullptr) {
            error->reason = reason_;
            error->detail = detail_;
        }
        return false;
    }

    block_exit_labels_.assign(program_.blocks.size(), Sirit::Id{});
    if (custom_emitter_ != nullptr) {
        custom_emitter_->PrepareModule(*this);
    }
    for (u32 i = 0; i < program_.blocks.size(); ++i) {
        block_labels_[i] = module_.OpLabel();
        module_.Name(block_labels_[i], "block_" + std::to_string(i));
        const u32 cfg_block = program_.blocks[i].cfg_block;
        if (cfg_block < cfg_labels_.size()) {
            cfg_labels_[cfg_block] = block_labels_[i];
        }
    }
    exit_label_ = module_.OpLabel();
    module_.Name(exit_label_, "exit");
    entry_label_ = module_.OpLabel();
    module_.Name(entry_label_, "entry");

    if (state_machine_) {
        sm_state_of_cfg_.assign(cfg_.blocks.size(), 0);
        for (u32 i = 0; i < program_.blocks.size(); ++i) {
            const u32 cfg_block = program_.blocks[i].cfg_block;
            if (cfg_block < sm_state_of_cfg_.size()) {
                sm_state_of_cfg_[cfg_block] = i + 1;
            }
        }
        sm_header_ = module_.OpLabel();
        module_.Name(sm_header_, "sm_header");
        sm_dispatch_ = module_.OpLabel();
        module_.Name(sm_dispatch_, "sm_dispatch");
        sm_join_ = module_.OpLabel();
        module_.Name(sm_join_, "sm_join");
        sm_done_ = module_.OpLabel();
        module_.Name(sm_done_, "sm_done");
        sm_continue_ = module_.OpLabel();
        module_.Name(sm_continue_, "sm_continue");
    }

    const Sirit::Id void_type = module_.TypeVoid();
    fn_type_ = module_.TypeFunction(void_type);
    if (custom_emitter_ != nullptr) {
        custom_emitter_->DeclareFunctions(*this);
    }
    if (failed_) {
        if (error != nullptr) {
            error->reason = reason_;
            error->detail = detail_;
        }
        return false;
    }
    main_fn_ = module_.OpFunction(void_type, spv::FunctionControlMask::MaskNone, fn_type_);
    module_.Name(main_fn_, "main");
    AddLabel(entry_label_);
    if (state_machine_) {
        DeclareStateMachine();
    }
    if (custom_emitter_ != nullptr) {
        custom_emitter_->DeclareEntryLocals(*this);
        custom_emitter_->EmitEntryPrologue(*this);
    }
    if (NeedsSubgroupLaneLoad(program_, stage_, subgroup_size_, LaneRegionsEmitted(),
                              custom_emitter_ != nullptr)) {
        label_epoch_ |= kPinnedLaneLoadEpochBit;
        (void)SubgroupLane();
    }
    if (SplitComputeWave() && NeedsWaveSync()) {
        InitWaveSync();
    }
    if (stage_ != Core::ShaderStage::Compute && subgroup_size_ == 32) {
        CollectWaveMasks();
        live_mask_ = BallotMask(ConstBool(true));
    }
    for (u32 id = 0; id < program_.values.size(); ++id) {
        if (program_.Value(id).kind == Ir::ValueKind::Entry) {
            MaterializeEntry(id);
        }
    }
    if (!EmitFragmentClipDistances()) {
        if (error != nullptr) {
            error->reason = reason_;
            error->detail = detail_;
        }
        return false;
    }
    if (stage_ == Core::ShaderStage::Vertex && table_draw_id_) {
        module_.OpStore(TableRowOutput(), TableRowIndex());
    }
    if (custom_emitter_ != nullptr && !custom_emitter_->EmitStagePrologue(*this)) {
        if (error != nullptr) {
            error->reason = reason_;
            error->detail = detail_;
        }
        return false;
    }
    if (program_.blocks.empty()) {
        module_.OpBranch(ExitLabel());
    } else if (state_machine_) {
        const u32 entry_ir = cfg_.entry < program_.block_of_cfg.size()
                                 ? program_.block_of_cfg[cfg_.entry]
                                 : Ir::NoBlock;
        if (entry_ir != Ir::NoBlock) {
            for (const Ir::Phi& phi : program_.blocks[entry_ir].phis) {
                module_.OpStore(sm_phi_vars_[phi.result],
                                As(EntryValueOfVar(phi.var, phi.type), TypeOf(phi.type)));
            }
        }
        module_.OpStore(sm_state_var_, ConstU32(StateOf(cfg_.entry)));
        module_.OpBranch(sm_header_);
        AddLabel(sm_header_);
        module_.OpLoopMerge(exit_label_, sm_continue_, spv::LoopControlMask::MaskNone);
        module_.OpBranch(sm_dispatch_);
        AddLabel(sm_dispatch_);
        const Sirit::Id state = module_.OpLoad(T(Basic::U32), sm_state_var_);
        module_.OpSelectionMerge(sm_join_, spv::SelectionControlMask::MaskNone);
        std::vector<Sirit::Literal> literals;
        std::vector<Sirit::Id> labels;
        literals.reserve(program_.blocks.size());
        labels.reserve(program_.blocks.size());
        for (u32 i = 0; i < program_.blocks.size(); ++i) {
            literals.emplace_back(u32(i + 1));
            labels.push_back(block_labels_[i]);
        }
        module_.OpSwitch(state, sm_done_, literals, labels);
    } else {
        module_.OpBranch(block_labels_[0]);
    }
    if (state_machine_) {
        for (const Ir::Block& block : program_.blocks) {
            if (!EmitBlock(block)) {
                if (error != nullptr) {
                    error->reason = reason_;
                    error->detail = detail_;
                }
                return false;
            }
        }
        AddLabel(sm_done_);
        module_.OpBranch(exit_label_);
        AddLabel(sm_join_);
        module_.OpBranch(sm_continue_);
        AddLabel(sm_continue_);
        module_.OpBranch(sm_header_);
    } else {
        for (const Ir::Block& block : program_.blocks) {
            EmitContinueBlocks(block.cfg_block);
            EmitSplitMerges(block.cfg_block);
            if (!EmitBlock(block)) {
                if (error != nullptr) {
                    error->reason = reason_;
                    error->detail = detail_;
                }
                return false;
            }
        }
        EmitContinueBlocks(cfg_.exit);
        EmitSplitMerges(cfg_.exit);
        EmitContinueBlocks(Cfg::NoBlock);
        EmitDeferredSplitMerges();
    }
    AddLabel(exit_label_);
    // Every path that leaves the program reaches the exit block, so the old frontend's vertex
    // epilogue belongs here: it rewrites the position the program stored (depth range, then the
    // window-to-clip conversion), never the control flow. A mod's injection runs after it, on
    // the final clip-space position.
    if (!EmitVertexEpilogue() || !EmitFragmentMotion()) {
        if (error != nullptr) {
            error->reason = reason_;
            error->detail = detail_;
        }
        return false;
    }
    module_.OpReturn();
    module_.OpFunctionEnd();
    label_epoch_ &= ~kPinnedLaneLoadEpochBit;

    PatchPhis();
    if (forward_missing_ != 0) {
        Fail("forward_reference", missing_what_);
    }
    if (failed_) {
        if (error != nullptr) {
            error->reason = reason_;
            error->detail = detail_;
        }
        return false;
    }
    const spv::ExecutionModel model =
        stage_ == Core::ShaderStage::Geometry      ? spv::ExecutionModel::Geometry
        : stage_ == Core::ShaderStage::TessControl ? spv::ExecutionModel::TessellationControl
        : stage_ == Core::ShaderStage::TessEval    ? spv::ExecutionModel::TessellationEvaluation
        : stage_ == Core::ShaderStage::Fragment    ? spv::ExecutionModel::Fragment
        : stage_ == Core::ShaderStage::Compute     ? spv::ExecutionModel::GLCompute
                                                   : spv::ExecutionModel::Vertex;
    module_.AddEntryPoint(model, main_fn_, "main", std::span<const Sirit::Id>(interfaces_));
    if (stage_ == Core::ShaderStage::TessControl) {
        module_.AddCapability(spv::Capability::Tessellation);
        module_.AddExecutionMode(main_fn_, spv::ExecutionMode::OutputVertices,
                                 stage_interface_.tess_output_control_points);
    }
    if (stage_ == Core::ShaderStage::TessEval) {
        module_.AddCapability(spv::Capability::Tessellation);
        switch (stage_interface_.tess_primitive) {
        case Core::TessPrimitive::Isoline:
            module_.AddExecutionMode(main_fn_, spv::ExecutionMode::Isolines);
            break;
        case Core::TessPrimitive::Triangle:
            module_.AddExecutionMode(main_fn_, spv::ExecutionMode::Triangles);
            break;
        case Core::TessPrimitive::Quad:
            module_.AddExecutionMode(main_fn_, spv::ExecutionMode::Quads);
            break;
        }
        switch (stage_interface_.tess_spacing) {
        case Core::TessSpacing::Equal:
            module_.AddExecutionMode(main_fn_, spv::ExecutionMode::SpacingEqual);
            break;
        case Core::TessSpacing::FractionalOdd:
            module_.AddExecutionMode(main_fn_, spv::ExecutionMode::SpacingFractionalOdd);
            break;
        case Core::TessSpacing::FractionalEven:
            module_.AddExecutionMode(main_fn_, spv::ExecutionMode::SpacingFractionalEven);
            break;
        }
        module_.AddExecutionMode(main_fn_,
                                 stage_interface_.tess_winding == Core::TessWinding::Ccw
                                     ? spv::ExecutionMode::VertexOrderCcw
                                     : spv::ExecutionMode::VertexOrderCw);
    }
    if (stage_ == Core::ShaderStage::Geometry) {
        module_.AddCapability(spv::Capability::Geometry);
        switch (stage_interface_.geom_in_primitive) {
        case Core::GeomInputPrim::Points:
            module_.AddExecutionMode(main_fn_, spv::ExecutionMode::InputPoints);
            break;
        case Core::GeomInputPrim::Lines:
            module_.AddExecutionMode(main_fn_, spv::ExecutionMode::InputLines);
            break;
        case Core::GeomInputPrim::LinesAdjacency:
            module_.AddExecutionMode(main_fn_, spv::ExecutionMode::InputLinesAdjacency);
            break;
        case Core::GeomInputPrim::Triangles:
            module_.AddExecutionMode(main_fn_, spv::ExecutionMode::Triangles);
            break;
        case Core::GeomInputPrim::TrianglesAdjacency:
            module_.AddExecutionMode(main_fn_, spv::ExecutionMode::InputTrianglesAdjacency);
            break;
        }
        switch (stage_interface_.geom_out_primitive) {
        case Core::GeomOutputPrim::Points:
            module_.AddExecutionMode(main_fn_, spv::ExecutionMode::OutputPoints);
            break;
        case Core::GeomOutputPrim::LineStrip:
            module_.AddExecutionMode(main_fn_, spv::ExecutionMode::OutputLineStrip);
            break;
        case Core::GeomOutputPrim::TriangleStrip:
            module_.AddExecutionMode(main_fn_, spv::ExecutionMode::OutputTriangleStrip);
            break;
        }
        module_.AddExecutionMode(main_fn_, spv::ExecutionMode::OutputVertices,
                                 stage_interface_.geom_output_vertices);
        if (stage_interface_.geom_invocations > 1) {
            module_.AddExecutionMode(main_fn_, spv::ExecutionMode::Invocations,
                                     stage_interface_.geom_invocations);
        }
    }
    if (stage_ == Core::ShaderStage::Fragment) {
        module_.AddExecutionMode(main_fn_, spv::ExecutionMode::OriginUpperLeft);
        if (writes_depth_) {
            module_.AddExecutionMode(main_fn_, spv::ExecutionMode::DepthReplacing);
        }
    }
    if (stage_ == Core::ShaderStage::Compute) {
        module_.AddExecutionMode(main_fn_, spv::ExecutionMode::LocalSize,
                                 stage_interface_.local_size[0],
                                 stage_interface_.local_size[1],
                                 stage_interface_.local_size[2]);
    }
    if (custom_emitter_ != nullptr) {
        custom_emitter_->EmitExecutionModes(*this);
    }
    const Core::FloatControlsDesc& fc = stage_interface_.float_controls;
    if (fc.denorm_flush32 || fc.denorm_flush16 || fc.denorm_flush64 || fc.denorm_preserve16 ||
        fc.denorm_preserve64 || fc.round_to_zero32 || fc.round_to_zero16 || fc.round_to_zero64 ||
        fc.signed_zero_inf_nan16 || fc.signed_zero_inf_nan32 || fc.signed_zero_inf_nan64) {
        module_.AddExtension("SPV_KHR_float_controls");
        const auto add = [&](bool enabled, spv::Capability capability, spv::ExecutionMode mode,
                             u32 width) {
            if (enabled) {
                module_.AddCapability(capability);
                module_.AddExecutionMode(main_fn_, mode, width);
            }
        };
        add(fc.denorm_flush32, spv::Capability::DenormFlushToZero,
            spv::ExecutionMode::DenormFlushToZero, 32);
        add(fc.denorm_flush16, spv::Capability::DenormFlushToZero,
            spv::ExecutionMode::DenormFlushToZero, 16);
        add(fc.denorm_flush64, spv::Capability::DenormFlushToZero,
            spv::ExecutionMode::DenormFlushToZero, 64);
        add(fc.denorm_preserve16, spv::Capability::DenormPreserve,
            spv::ExecutionMode::DenormPreserve, 16);
        add(fc.denorm_preserve64, spv::Capability::DenormPreserve,
            spv::ExecutionMode::DenormPreserve, 64);
        add(fc.round_to_zero32, spv::Capability::RoundingModeRTZ,
            spv::ExecutionMode::RoundingModeRTZ, 32);
        add(fc.round_to_zero16, spv::Capability::RoundingModeRTZ,
            spv::ExecutionMode::RoundingModeRTZ, 16);
        add(fc.round_to_zero64, spv::Capability::RoundingModeRTZ,
            spv::ExecutionMode::RoundingModeRTZ, 64);
        add(fc.signed_zero_inf_nan16, spv::Capability::SignedZeroInfNanPreserve,
            spv::ExecutionMode::SignedZeroInfNanPreserve, 16);
        add(fc.signed_zero_inf_nan32, spv::Capability::SignedZeroInfNanPreserve,
            spv::ExecutionMode::SignedZeroInfNanPreserve, 32);
        add(fc.signed_zero_inf_nan64, spv::Capability::SignedZeroInfNanPreserve,
            spv::ExecutionMode::SignedZeroInfNanPreserve, 64);
    }
    if (program_hash_ != 0) {
        std::array<char, 48> name{};
        const char* prefix = stage_interface_.program_label_prefix.empty()
                                 ? "SHADER"
                                 : stage_interface_.program_label_prefix.c_str();
        std::snprintf(name.data(), name.size(), "%s_%s_%016llx", prefix,
                      StageTag(stage_interface_),
                      static_cast<unsigned long long>(program_hash_));
        const Sirit::Id file = module_.String(name.data());
        module_.Source(spv::SourceLanguage::Unknown, 0u, file);
    }
    out = module_.Assemble();
    if (!out.empty() && options_.spirv_magic != 0) {
        out[0] = options_.spirv_magic;
    }
    if (error != nullptr) {
        error->uses_flat_ud = uses_flat_ud_;
    }
    return true;
}

bool GenerateNeutral(const Ir::Program& program, const Cfg::Program& cfg,
                     const Cfg::Dominators& dominators, const Cfg::Tree& tree,
                     std::span<const Core::ResourceBindingDesc> resources,
                     std::span<const u32> node_slots, std::span<const u32> node_sampler_slots,
                     const Core::StageInterfaceDesc& stage_interface,
                     const Core::BackendOptions& options, std::vector<u32>& out, Error* error) {
    Builder builder{program,          cfg,        dominators, tree, resources,
                    node_slots,       node_sampler_slots, stage_interface, options};
    return builder.Run(out, error);
}

Core::BackendResult SpirvBackend::Emit(
    const Ir::Program& ir, const Cfg::Program& cfg, const Cfg::Dominators& dominators,
    const Cfg::Tree& tree, std::span<const Core::ResourceBindingDesc> resources,
    std::span<const u32> node_slots, std::span<const u32> node_sampler_slots,
    const Core::StageInterfaceDesc& stage_interface, const Core::BackendOptions& options) const {
    Core::BackendResult res;
    Error err;
    res.ok = GenerateNeutral(ir, cfg, dominators, tree, resources, node_slots, node_sampler_slots,
                             stage_interface, options, res.binary, &err);
    res.reason = std::move(err.reason);
    res.detail = std::move(err.detail);
    res.uses_flat_ud = err.uses_flat_ud;
    return res;
}

} // namespace GcnV2::Spirv
