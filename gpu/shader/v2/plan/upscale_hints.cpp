// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "shader/v2/plan/upscale_hints.h"

#include <bit>
#include <cmath>
#include <vector>

#include "shader/v2/ir/program.h"

namespace GcnV2::Plan {

namespace {

// Where a value comes from, propagated forward through the whole program.
constexpr u8 FromVarying = 1u << 0;     // an interpolated input result
constexpr u8 FromFragCoord = 1u << 1;   // the FragCoord XY entry variable(s)
constexpr u8 FromAttribute = 1u << 2;   // a vertex attribute entry variable
constexpr u8 FromDepthOrPos = 1u << 3;  // FragCoord Z/W or clip/linear depth input
constexpr u8 FromTexSample = 1u << 4;   // sampled colour/albedo texture value
constexpr u8 FromNormalize = 1u << 5;   // unit-length vector math (FRsqrt * component)

constexpr u32 AlphaOne = 0x3f800000u;

struct Analysis {
    const Ir::Program& program;
    std::vector<const Ir::Inst*> defs; ///< by result value, null for entry values and phis
    std::vector<u8> origin;            ///< FromXxx bits per value

    explicit Analysis(const Ir::Program& p) : program(p) {
        defs.assign(p.values.size(), nullptr);
        origin.assign(p.values.size(), 0);
        for (const auto& block : p.blocks) {
            for (const auto& inst : block.insts) {
                if (inst.result != Ir::NoValue) {
                    defs[inst.result] = &inst;
                }
            }
        }
    }

    void Propagate(const std::vector<u8>& entry_bits) {
        for (u32 id = 0; id < program.values.size(); ++id) {
            const auto& info = program.values[id];
            if (info.kind == Ir::ValueKind::Entry && info.var != Ir::NoVar &&
                info.var < entry_bits.size()) {
                origin[id] = entry_bits[info.var];
            }
        }
        for (bool changed = true; changed;) {
            changed = false;
            const auto merge = [&](u32 result, u8 bits) {
                if (result != Ir::NoValue && (origin[result] | bits) != origin[result]) {
                    origin[result] |= bits;
                    changed = true;
                }
            };
            for (const auto& block : program.blocks) {
                for (const auto& phi : block.phis) {
                    u8 bits = 0;
                    for (const u32 in : program.Incoming(phi)) {
                        bits |= in != Ir::NoValue ? origin[in] : u8(0);
                    }
                    merge(phi.result, bits);
                }
                for (const auto& inst : block.insts) {
                    if (inst.result == Ir::NoValue) {
                        continue;
                    }
                    if (inst.op == Ir::Op::Interp) {
                        merge(inst.result, FromVarying);
                        continue;
                    }
                    u8 bits = 0;
                    if (inst.op == Ir::Op::ImageSample || inst.op == Ir::Op::ImageGather ||
                        inst.op == Ir::Op::ImageLoad) {
                        bits |= FromTexSample;
                    } else if (inst.op == Ir::Op::FRsqrt) {
                        bits |= FromNormalize;
                    }
                    for (const u32 arg : program.Args(inst)) {
                        bits |= arg != Ir::NoValue ? origin[arg] : u8(0);
                    }
                    merge(inst.result, bits);
                }
            }
        }
    }

    [[nodiscard]] u32 Canonical(u32 value) const {
        while (value != Ir::NoValue && defs[value] != nullptr &&
               (defs[value]->op == Ir::Op::Copy || defs[value]->op == Ir::Op::Bitcast) &&
               !program.Args(*defs[value]).empty()) {
            value = program.Args(*defs[value])[0];
        }
        return value;
    }

    [[nodiscard]] u32 CanonicalMask(u32 value, u32 depth = 0) const {
        value = Canonical(value);
        if (value == Ir::NoValue || depth > 24) {
            return value;
        }
        const auto& info = program.values[value];
        if (info.kind == Ir::ValueKind::Phi) {
            const Ir::Phi* phi = FindPhi(value);
            u32 common = Ir::NoValue;
            for (const u32 in : phi != nullptr ? program.Incoming(*phi) : std::span<const u32>{}) {
                if (in == Ir::NoValue || in == value) {
                    continue;
                }
                const u32 c = CanonicalMask(in, depth + 1);
                if (common != Ir::NoValue && c != common) {
                    return value;
                }
                common = c;
            }
            return common != Ir::NoValue ? common : value;
        }
        const Ir::Inst* def = defs[value];
        if (def == nullptr) {
            return value;
        }
        const auto def_args = program.Args(*def);
        if (def->op == Ir::Op::QuadMask && def_args.size() == 1) {
            return CanonicalMask(def_args[0], depth + 1);
        }
        if (def->op == Ir::Op::Make64 && def_args.size() == 2) {
            const u32 lo_id = Canonical(def_args[0]);
            const u32 hi_id = Canonical(def_args[1]);
            const Ir::Inst* lo = lo_id != Ir::NoValue ? defs[lo_id] : nullptr;
            const Ir::Inst* hi = hi_id != Ir::NoValue ? defs[hi_id] : nullptr;
            if (lo != nullptr && hi != nullptr && lo->op == Ir::Op::Lo32 &&
                hi->op == Ir::Op::Hi32 && program.Args(*lo).size() == 1 &&
                program.Args(*hi).size() == 1) {
                const u32 whole = CanonicalMask(program.Args(*lo)[0], depth + 1);
                if (whole == CanonicalMask(program.Args(*hi)[0], depth + 1)) {
                    return whole;
                }
            }
        }
        if (def->op == Ir::Op::And && def_args.size() == 2) {
            const u32 a = CanonicalMask(def_args[0], depth + 1);
            if (a == CanonicalMask(def_args[1], depth + 1)) {
                return a;
            }
        }
        if (def->op == Ir::Op::Or && def_args.size() == 2) {
            const u32 a = CanonicalMask(def_args[0], depth + 1);
            const u32 b = CanonicalMask(def_args[1], depth + 1);
            const auto narrowed_from = [&](u32 narrow, u32 whole) {
                const Ir::Inst* n = narrow != Ir::NoValue ? defs[narrow] : nullptr;
                return n != nullptr && n->op == Ir::Op::And && program.Args(*n).size() == 2 &&
                       (CanonicalMask(program.Args(*n)[0], depth + 1) == whole ||
                        CanonicalMask(program.Args(*n)[1], depth + 1) == whole);
            };
            if (a == b || narrowed_from(a, b)) {
                return b;
            }
            if (narrowed_from(b, a)) {
                return a;
            }
        }
        return value;
    }

    [[nodiscard]] const Ir::Phi* FindPhi(u32 value) const {
        for (const auto& block : program.blocks) {
            for (const auto& phi : block.phis) {
                if (phi.result == value) {
                    return &phi;
                }
            }
        }
        return nullptr;
    }

    [[nodiscard]] bool ConstBits(u32 value, u32& bits) const {
        value = Canonical(value);
        if (value == Ir::NoValue || defs[value] == nullptr || defs[value]->op != Ir::Op::Const) {
            return false;
        }
        bits = defs[value]->imm;
        return true;
    }

    /// True if `value` is encoded with a `x * 0.5 + 0.5` normal-packing bias/scale around a
    /// normalized vector (`FromNormalize`).
    [[nodiscard]] bool IsPackedNormalComponent(u32 value) const {
        value = Canonical(value);
        if (value == Ir::NoValue || (origin[value] & FromNormalize) == 0) {
            return false;
        }
        const Ir::Inst* def = defs[value];
        if (def == nullptr) {
            return false;
        }
        constexpr u32 HalfBits = 0x3f000000u; // 0.5f
        const auto is_half = [&](u32 v) {
            u32 b = 0;
            return ConstBits(v, b) && b == HalfBits;
        };
        const auto is_rsqrt = [&](u32 v) {
            v = Canonical(v);
            return v != Ir::NoValue && defs[v] != nullptr && defs[v]->op == Ir::Op::FRsqrt;
        };
        const auto args = program.Args(*def);
        if (def->op == Ir::Op::FFma && args.size() == 3) {
            return (is_half(args[0]) || is_half(args[1])) && is_half(args[2]);
        }
        if (def->op == Ir::Op::FAdd && args.size() == 2) {
            const auto is_half_scaled = [&](u32 v) {
                v = Canonical(v);
                if (v == Ir::NoValue || defs[v] == nullptr || defs[v]->op != Ir::Op::FMul) {
                    return false;
                }
                const auto margs = program.Args(*defs[v]);
                return margs.size() == 2 && (is_half(margs[0]) || is_half(margs[1]));
            };
            return (is_half(args[0]) && is_half_scaled(args[1])) ||
                   (is_half(args[1]) && is_half_scaled(args[0]));
        }
        if (def->op == Ir::Op::FMul && args.size() == 2) {
            return is_rsqrt(args[0]) || is_rsqrt(args[1]);
        }
        return false;
    }
};

u32 ExportComponent(const Ir::Program& program, const Ir::Inst& inst, const Ir::MemInfo& info,
                    u32 comp) {
    if ((info.flags & Ir::MemCompr) != 0 || ((info.exp_en >> comp) & 1) == 0) {
        return Ir::NoValue;
    }
    const auto args = program.Args(inst);
    const u32 index = u32(std::popcount(u32(info.exp_en) & ((1u << comp) - 1)));
    return index < args.size() ? args[index] : Ir::NoValue;
}

void SetBit(std::array<u64, 2>& mask, u32 slot) {
    mask[slot >> 6] |= u64(1) << (slot & 63);
}

void MarkStageInputBits(const Core::StageInputAttr& attr, u8 bit, std::vector<u8>& entry_bits) {
    const size_t var_count = entry_bits.size();
    bool had_explicit_comp = false;
    for (u32 c = 0; c < 4; ++c) {
        const u32 cv = attr.component_entry_vars[c];
        if (cv != 0xFFFFFFFFu && cv < var_count) {
            entry_bits[cv] |= bit;
            had_explicit_comp = true;
        }
    }
    if (!had_explicit_comp && attr.entry_var != 0xFFFFFFFFu) {
        const u32 comp_count =
            attr.component_mask != 0
                ? u32(32 - std::countl_zero(attr.component_mask & 0xFu))
                : 4u;
        for (u32 c = 0; c < comp_count && attr.entry_var + c < var_count; ++c) {
            entry_bits[attr.entry_var + c] |= bit;
        }
    }
}

void AnalyzeVertex(const Ir::Program& program, const Analysis& a,
                   const Core::StageInterfaceDesc& iface, UpscaleHints& hints) {
    u8 reach = 0;
    u32 x = Ir::NoValue;
    u32 y = Ir::NoValue;
    u32 z = Ir::NoValue;
    u32 w = Ir::NoValue;
    const u32 pos0_target = iface.export_pos0_target;
    const u32 first_param_target = iface.export_first_param_target;
    for (const auto& block : program.blocks) {
        for (const auto& inst : block.insts) {
            if (inst.op != Ir::Op::Export || inst.imm >= program.mem.size()) {
                continue;
            }
            const auto& info = program.mem[inst.imm];
            if (info.exp_target != pos0_target && info.exp_target < first_param_target) {
                continue;
            }
            for (const u32 arg : program.Args(inst)) {
                reach |= arg != Ir::NoValue ? a.origin[arg] : u8(0);
            }
            if (info.exp_target == pos0_target) {
                const u32 ex = ExportComponent(program, inst, info, 0);
                const u32 ey = ExportComponent(program, inst, info, 1);
                const u32 ez = ExportComponent(program, inst, info, 2);
                const u32 ew = ExportComponent(program, inst, info, 3);
                if (x == Ir::NoValue && ex != Ir::NoValue) x = ex;
                if (y == Ir::NoValue && ey != Ir::NoValue) y = ey;
                if (z == Ir::NoValue && ez != Ir::NoValue) z = ez;
                if (w == Ir::NoValue && ew != Ir::NoValue) w = ew;
            }
        }
    }
    if (w == Ir::NoValue) {
        return;
    }
    const auto is_direct_entry = [&](u32 v) {
        v = a.Canonical(v);
        return v != Ir::NoValue && program.values[v].kind == Ir::ValueKind::Entry;
    };
    const auto is_const_or_entry = [&](u32 v) {
        u32 dummy = 0;
        return v == Ir::NoValue || is_direct_entry(v) || a.ConstBits(v, dummy);
    };
    u32 w_bits = 0;
    if (a.ConstBits(w, w_bits) && w_bits == AlphaOne) {
        // Direct clip-space VB pass-through quad (e.g. Metaphor: ReFantazio post-FX fullscreen VS:
        // gl_Position = vec4(in_pos.xy, 0.0, 1.0) with at most pos + uv inputs and no ortho math)
        // is a FullscreenPass rather than transformed 2D UI.
        const bool clip_vb_fullscreen =
            is_direct_entry(x) && is_direct_entry(y) && is_const_or_entry(z) &&
            iface.inputs.size() <= 2;
        hints.vs_role = ((reach & FromAttribute) == 0 || clip_vb_fullscreen)
                            ? VsRole::FullscreenPass
                            : VsRole::Ui2D;
    } else if (z != Ir::NoValue && a.Canonical(z) == a.Canonical(w)) {
        hints.vs_role = VsRole::Skybox;
    } else {
        hints.vs_role = VsRole::Scene3D;
    }
}

void AnalyzeFragment(const Ir::Program& program, std::span<const u32> node_slots,
                     std::span<const u32> node_sampler_slots, const Analysis& a,
                     const Core::StageInterfaceDesc& iface, UpscaleHints& hints) {
    constexpr u8 Used = 1;
    constexpr u8 NotSurface = 2;
    std::array<u8, UpscaleHintSlots> image_state{};
    std::array<u8, UpscaleHintSlots> sampler_state{};
    bool killed = false;
    bool screen_sample = false;
    u32 color_targets = 0;
    bool alpha_variable = false;
    const u32 null_target = iface.export_null_target;
    const u32 num_color_exports = std::min<u32>(iface.num_color_exports, 8u);

    for (const auto& block : program.blocks) {
        for (const auto& inst : block.insts) {
            if (inst.op == Ir::Op::Demote) {
                killed = true;
                continue;
            }
            if (inst.imm >= program.mem.size()) {
                continue;
            }
            const auto& info = program.mem[inst.imm];
            const auto args = program.Args(inst);
            switch (inst.op) {
            case Ir::Op::Export: {
                if (info.exp_target == null_target) {
                    killed = true;
                } else if ((info.flags & Ir::MemVm) != 0 && info.exec_arg != Ir::NoArg &&
                           info.exec_arg < args.size()) {
                    const u32 mask = a.CanonicalMask(args[info.exec_arg]);
                    killed |= mask != Ir::NoValue &&
                              program.values[mask].kind != Ir::ValueKind::Entry;
                }
                if (info.exp_target < num_color_exports) {
                    const u32 tgt = info.exp_target;
                    const u8 tgt_bit = u8(1u << tgt);
                    color_targets |= tgt_bit;

                    // Semantic MRT target classification (Lit/Albedo vs Normal vs Depth/Velocity).
                    u32 active_rgb = 0;
                    u32 non_const_rgb = 0;
                    u32 normal_rgb = 0;
                    u8 rgb_origin = 0;
                    for (u32 c = 0; c < 3; ++c) {
                        const u32 cv = ExportComponent(program, inst, info, c);
                        if (cv == Ir::NoValue) {
                            continue;
                        }
                        ++active_rgb;
                        u32 cbits = 0;
                        if (!a.ConstBits(cv, cbits)) {
                            ++non_const_rgb;
                        }
                        rgb_origin |= a.origin[cv];
                        if (a.IsPackedNormalComponent(cv)) {
                            ++normal_rgb;
                        }
                    }
                    if (active_rgb >= 2 && normal_rgb >= 2) {
                        hints.mrt_normal_mask |= tgt_bit;
                    } else if (non_const_rgb >= 1 && non_const_rgb <= 2 &&
                               (rgb_origin & FromDepthOrPos) != 0 &&
                               (rgb_origin & FromTexSample) == 0) {
                        hints.mrt_depth_vel_mask |= tgt_bit;
                    } else {
                        hints.mrt_color_mask |= tgt_bit;
                    }

                    if (tgt == 0) {
                        u32 bits = 0;
                        const u32 alpha = ExportComponent(program, inst, info, 3);
                        if ((info.flags & Ir::MemCompr) != 0 ? (info.exp_en & 0xC) != 0
                                                             : (alpha != Ir::NoValue &&
                                                                !(a.ConstBits(alpha, bits) &&
                                                                  bits == AlphaOne))) {
                            alpha_variable = true;
                        }
                    }
                }
                break;
            }
            case Ir::Op::ImageSample:
            case Ir::Op::ImageGather:
            case Ir::Op::ImageLoad: {
                const u32 image = inst.imm < node_slots.size() ? node_slots[inst.imm]
                                                               : Core::NoResourceSlot;
                const u32 sampler = inst.imm < node_sampler_slots.size()
                                        ? node_sampler_slots[inst.imm]
                                        : Core::NoResourceSlot;
                u8 reach = 0;
                if (info.address_arg != Ir::NoArg) {
                    for (u32 i = 0; i < info.address_words &&
                                    u32(info.address_arg) + i < args.size();
                         ++i) {
                        const u32 arg = args[info.address_arg + i];
                        reach |= arg != Ir::NoValue ? a.origin[arg] : u8(0);
                    }
                }
                const bool surface = inst.op == Ir::Op::ImageSample &&
                                     (info.flags & Ir::MemCompare) == 0 &&
                                     (reach & FromVarying) != 0 && (reach & FromFragCoord) == 0;
                if (inst.op != Ir::Op::ImageLoad && (reach & FromFragCoord) != 0 &&
                    (info.flags & Ir::MemCompare) == 0) {
                    screen_sample = true;
                }
                if (image < UpscaleHintSlots) {
                    image_state[image] |= Used | (surface ? 0 : NotSurface);
                }
                if (sampler < UpscaleHintSlots) {
                    sampler_state[sampler] |= Used | (surface ? 0 : NotSurface);
                }
                break;
            }
            default:
                break;
            }
        }
    }
    for (u32 slot = 0; slot < UpscaleHintSlots; ++slot) {
        if (image_state[slot] == Used) {
            SetBit(hints.surface_uv_mask, slot);
        }
        if (sampler_state[slot] == Used) {
            SetBit(hints.sampler_surface_mask, slot);
        }
    }
    hints.screen_sampling = screen_sample ? 1 : 0;
    if (killed) {
        hints.ps_class = PsMaterialClass::AlphaTest;
    } else if (screen_sample || (color_targets == 1 && alpha_variable)) {
        hints.ps_class = PsMaterialClass::TranslucentOrRefractive;
    }
}

} // namespace

const char* VsRoleName(VsRole role) noexcept {
    switch (role) {
    case VsRole::Scene3D:
        return "Scene3D";
    case VsRole::Skybox:
        return "Skybox";
    case VsRole::FullscreenPass:
        return "FullscreenPass";
    case VsRole::Ui2D:
        return "Ui2D";
    default:
        return "Unknown";
    }
}

const char* PsMaterialClassName(PsMaterialClass cls) noexcept {
    switch (cls) {
    case PsMaterialClass::AlphaTest:
        return "AlphaTest";
    case PsMaterialClass::TranslucentOrRefractive:
        return "TranslucentOrRefractive";
    default:
        return "Opaque";
    }
}

UpscaleHints AnalyzeUpscale(const Ir::Program& program,
                            std::span<const Core::ResourceBindingDesc> resources,
                            std::span<const u32> node_slots,
                            std::span<const u32> node_sampler_slots,
                            const Core::StageInterfaceDesc& stage_interface) {
    (void)resources;
    UpscaleHints hints;
    if (stage_interface.stage != Core::ShaderStage::Vertex &&
        stage_interface.stage != Core::ShaderStage::Fragment) {
        return hints;
    }
    u32 max_var = program.VarCount() > 0 ? program.VarCount() : 512u;
    for (const auto& val : program.values) {
        if (val.var != Ir::NoVar && val.var + 1u > max_var) {
            max_var = val.var + 1u;
        }
    }
    for (const auto& attr : stage_interface.inputs) {
        if (attr.entry_var != 0xFFFFFFFFu && attr.entry_var + 4u > max_var) {
            max_var = attr.entry_var + 4u;
        }
        for (const u32 cv : attr.component_entry_vars) {
            if (cv != 0xFFFFFFFFu && cv + 1u > max_var) {
                max_var = cv + 1u;
            }
        }
    }
    for (const auto& sys : stage_interface.system_inputs) {
        if (sys.entry_var != 0xFFFFFFFFu && sys.entry_var + 1u > max_var) {
            max_var = sys.entry_var + 1u;
        }
    }

    Analysis analysis{program};
    std::vector<u8> entry_bits(max_var, 0);
    if (stage_interface.stage == Core::ShaderStage::Vertex) {
        if (!stage_interface.inputs.empty()) {
            for (const auto& attr : stage_interface.inputs) {
                MarkStageInputBits(attr, FromAttribute, entry_bits);
            }
        } else if (program.reg_model != nullptr) {
            for (u8 b = 0; b < program.reg_model->bank_count && b < Ir::kMaxRegBanks; ++b) {
                const Ir::RegBankDesc& bank = program.reg_model->banks[b];
                if (bank.is_uniform) {
                    continue;
                }
                for (u16 v = 4; v < bank.count; ++v) {
                    const u32 var = u32(bank.base_var) + v;
                    if (var < max_var) {
                        entry_bits[var] = FromAttribute;
                    }
                }
                break;
            }
        }
        analysis.Propagate(entry_bits);
        AnalyzeVertex(program, analysis, stage_interface, hints);
        return hints;
    }

    // Platform-neutral Fragment inputs: mark non-flat StageInputAttrs as FromVarying so frontends
    // without explicit GCN V_INTERP instructions (SPIR-V, DXBC, DXIL) propagate surface UVs.
    for (const auto& attr : stage_interface.inputs) {
        if (attr.interp_mode != Core::InterpMode::Flat && !attr.is_flat) {
            MarkStageInputBits(attr, FromVarying, entry_bits);
        }
    }
    for (const auto& sys : stage_interface.system_inputs) {
        if (!sys.enabled || sys.entry_var >= max_var) {
            continue;
        }
        if (sys.kind == Core::SystemValueKind::FragCoord) {
            if (sys.component == 0 || sys.component == 1) {
                entry_bits[sys.entry_var] |= FromFragCoord;
            } else {
                entry_bits[sys.entry_var] |= FromDepthOrPos;
            }
        } else if (sys.kind == Core::SystemValueKind::Position) {
            entry_bits[sys.entry_var] |= FromDepthOrPos;
        }
    }
    analysis.Propagate(entry_bits);
    AnalyzeFragment(program, node_slots, node_sampler_slots, analysis, stage_interface, hints);
    return hints;
}

} // namespace GcnV2::Plan
