// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "shader/v2/plan/upscale_hints.h"

#include <bit>
#include <vector>

#include "shader/v2/ir/program.h"

namespace GcnV2::Plan {

namespace {

// Where a value comes from, propagated forward through the whole program.
constexpr u8 FromVarying = 1;  // an interpolated input result
constexpr u8 FromFragCoord = 2; // the FragCoord entry variable(s)
constexpr u8 FromAttribute = 4; // a vertex attribute entry variable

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

void AnalyzeVertex(const Ir::Program& program, const Analysis& a,
                   const Core::StageInterfaceDesc& iface, UpscaleHints& hints) {
    u8 reach = 0;
    u32 w = Ir::NoValue;
    u32 z = Ir::NoValue;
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
                z = ExportComponent(program, inst, info, 2);
                w = ExportComponent(program, inst, info, 3);
            }
        }
    }
    if (w == Ir::NoValue) {
        return;
    }
    u32 w_bits = 0;
    if (a.ConstBits(w, w_bits) && w_bits == AlphaOne) {
        hints.vs_role =
            (reach & FromAttribute) != 0 ? VsRole::Ui2D : VsRole::FullscreenPass;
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
    const u32 num_color_exports = iface.num_color_exports;

    for (const auto& block : program.blocks) {
        for (const auto& inst : block.insts) {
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
                    color_targets |= 1u << info.exp_target;
                    if (info.exp_target == 0) {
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
    const u32 var_count = program.VarCount() > 0 ? program.VarCount() : 512u;
    Analysis analysis{program};
    std::vector<u8> entry_bits(var_count, 0);
    if (stage_interface.stage == Core::ShaderStage::Vertex) {
        if (!stage_interface.inputs.empty()) {
            for (const auto& attr : stage_interface.inputs) {
                if (attr.entry_var == 0xFFFFFFFFu) {
                    continue;
                }
                const u32 comp_count =
                    attr.component_mask != 0
                        ? u32(32 - std::countl_zero(attr.component_mask & 0xFu))
                        : 4u;
                for (u32 c = 0; c < comp_count && attr.entry_var + c < var_count; ++c) {
                    entry_bits[attr.entry_var + c] = FromAttribute;
                }
            }
        } else if (program.reg_model != nullptr) {
            // Default vector-bank attributes start after the 4 system input slots.
            for (u8 b = 0; b < program.reg_model->bank_count && b < Ir::kMaxRegBanks; ++b) {
                const Ir::RegBankDesc& bank = program.reg_model->banks[b];
                if (bank.is_uniform) {
                    continue;
                }
                for (u16 v = 4; v < bank.count; ++v) {
                    const u32 var = u32(bank.base_var) + v;
                    if (var < var_count) {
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

    for (const auto& sys : stage_interface.system_inputs) {
        if (sys.enabled && sys.kind == Core::SystemValueKind::FragCoord &&
            (sys.component == 0 || sys.component == 1) && sys.entry_var < var_count) {
            entry_bits[sys.entry_var] = FromFragCoord;
        }
    }
    analysis.Propagate(entry_bits);
    AnalyzeFragment(program, node_slots, node_sampler_slots, analysis, stage_interface, hints);
    return hints;
}

} // namespace GcnV2::Plan
