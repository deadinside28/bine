// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Tessellation on GCN passes control points through LDS: the local stage writes the hull
// shader's input patch there, the hull shader writes its output control points and per-patch
// constants after it, and the domain shader reads both. Tessellation factors go to a buffer the
// driver binds. Here these become stage attributes:
//
// LDS layout (all patches of the VGT group):
//   input CPs of patch 0, 1, ...  | output CPs of patch 0, 1, ...  | per-patch data of 0, 1, ...
// (a passthrough hull shader writes no control points: input and output overlap).
//
// Addresses come from the driver's tessellation constants V# (TessellationDataConstantBuffer),
// typically:
//   input CP:   PatchIdInVgt * ls_stride * input_cps + index * ls_stride + attr * 16 + comp * 4
//   output CP:  NumPatch * ls_stride * input_cps + PatchIdInVgt * output_patch_stride
//               + InvocationId * hs_cp_stride + attr * 16 + comp * 4
//   per patch:  NumPatch * ls_stride * input_cps + NumPatch * output_patch_stride
//               + PatchIdInVgt * patch_const_stride + attr * 16 + comp * 4
// Which region an access touches is told by which region-base constants (HsNumPatch,
// HsOutputBase, PatchConstBase) reach its address: each such read counts on the LDS
// instructions its value reaches (1 for the first two, 2 for PatchConstBase). The constants are
// then replaced with 0, which leaves addresses within the current patch, as Vulkan's per-patch
// arrays address them; the control point index is addr / stride, the attribute and component
// come from addr % stride. Terms of the address that are multiples of the stride are dropped
// from the modulo.
//
// The hull shader's packed V1 (InvocationId << 8 | PatchIdInVgt) is read with BFEs: the patch id
// becomes 0, the invocation id the InvocationId attribute (0 in passthrough shaders).
// Tessellation factor stores (to TessFactorsBufferBase) become the tess level patch outputs.
#include <optional>
#include <unordered_map>
#include <vector>

#include <boost/container/static_vector.hpp>

#include "common/alignment.h"
#include "common/assert.h"
#include "shader/ir/breadth_first_search.h"
#include "shader/ir/ir_emitter.h"
#include "shader/ir/operand_helper.h"
#include "shader/ir/passes/ir_passes.h"
#include "shader/ir/program.h"
#include "shader/info.h"
#include "shader/runtime_info.h"

namespace Shader::Optimization {

namespace {

using IR::Opcode;

/// The instruction producing `value` when it is an `op`.
const IR::Inst* InstOf(const IR::Value& bine_value, Opcode bine_op) {
    const IR::Inst* const bine_inst = bine_value.TryInst();
    return bine_inst && bine_inst->GetOpcode() == bine_op ? bine_inst : nullptr;
}

bool IsU32(const IR::Value& bine_value, u32 bine_imm) {
    return bine_value.IsImmediate() && bine_value.Type() == IR::Type::U32 && bine_value.U32() == bine_imm;
}

/// GetAttributeU32 of `attribute`.
bool IsAttributeRead(const IR::Value& bine_value, IR::Attribute bine_attribute) {
    const IR::Inst* const bine_inst = InstOf(bine_value, Opcode::GetAttributeU32);
    return bine_inst && bine_inst->Arg(0).Type() == IR::Type::Attribute &&
           bine_inst->Arg(0).Attribute() == bine_attribute;
}

/// A BFE (unsigned, or either when `either_sign`) of `offset` and `count`: its base.
const IR::Inst* BitfieldExtract(const IR::Value& bine_value, u32 bine_offset, u32 bine_count, bool bine_eitherSign) {
    const IR::Inst* bine_inst = InstOf(bine_value, Opcode::BitFieldUExtract);
    if (!bine_inst && bine_eitherSign) {
        bine_inst = InstOf(bine_value, Opcode::BitFieldSExtract);
    }
    return bine_inst && IsU32(bine_inst->Arg(1), bine_offset) && IsU32(bine_inst->Arg(2), bine_count) ? bine_inst : nullptr;
}

struct TessSharpLocation {
    IR::ScalarReg ptr_base;
    u32 dword_off;
};

/// Where the V# of a ReadConstBuffer comes from: user data directly (ptr_base Max), or a
/// constant read through a user data pointer.
std::optional<TessSharpLocation> FindTessConstantSharp(const IR::Inst* bine_readConstBuffer) {
    const IR::Inst* const bine_sharp = InstOf(bine_readConstBuffer->Arg(0), Opcode::CompositeConstructU32x4);
    if (!bine_sharp) {
        return std::nullopt;
    }
    const IR::Value bine_dw0 = bine_sharp->Arg(0);
    if (const IR::Inst* const bine_userData = InstOf(bine_dw0, Opcode::GetUserData)) {
        if (bine_userData->Arg(0).IsImmediate()) {
            return TessSharpLocation{IR::ScalarReg::Max,
                                     static_cast<u32>(bine_userData->Arg(0).ScalarReg())};
        }
        return std::nullopt;
    }
    const IR::Inst* const bine_read = InstOf(bine_dw0, Opcode::ReadConst);
    if (!bine_read || !bine_read->Arg(1).IsImmediate()) {
        return std::nullopt;
    }
    const IR::Inst* const bine_pointer = InstOf(bine_read->Arg(0), Opcode::CompositeConstructU32x2);
    if (!bine_pointer) {
        return std::nullopt;
    }
    const IR::Inst* const bine_base = InstOf(bine_pointer->Arg(0), Opcode::GetUserData);
    if (!bine_base || !bine_base->Arg(0).IsImmediate()) {
        return std::nullopt;
    }
    return TessSharpLocation{bine_base->Arg(0).ScalarReg(), bine_read->Arg(1).U32()};
}

/// Counts, on the LDS accesses a region-base constant reaches through its address, which bases
/// it went through (see the top). A phi reached through another edge than on earlier walks
/// would make the region ambiguous (asserted).
class RegionBaseWalker {
public:
    void Walk(IR::Inst* bine_readConstBuffer, TessConstantAttribute bine_attr) {
        u32 bine_weight;
        switch (bine_attr) {
        case TessConstantAttribute::HsNumPatch:
        case TessConstantAttribute::HsOutputBase:
            bine_weight = 1;
            break;
        case TessConstantAttribute::PatchConstBase:
            bine_weight = 2;
            break;
        default:
            UNREACHABLE();
        }
        for (const IR::Use bine_use : bine_readConstBuffer->Uses()) {
            Visit(bine_use, bine_weight, false);
        }
        ++walk;
    }

private:
    struct PhiVisit {
        u32 walk;
        u32 edge;
    };

    void Visit(IR::Use bine_use, u32 bine_weight, bool bine_ambiguous) {
        IR::Inst* const bine_inst = bine_use.user;
        switch (bine_inst->GetOpcode()) {
        case Opcode::LoadSharedU32:
        case Opcode::LoadSharedU64:
        case Opcode::WriteSharedU32:
        case Opcode::WriteSharedU64:
            if (bine_use.operand == 0) {
                bine_inst->SetFlags<u32>(bine_inst->Flags<u32>() + bine_weight);
                ASSERT_MSG(!bine_ambiguous, "LDS instruction {} accesses ambiguous attribute type",
                           fmt::ptr(bine_inst));
                return;
            }
            break;
        case Opcode::Phi: {
            const auto bine_it = phis.find(bine_inst);
            if (bine_it == phis.end()) {
                phis[bine_inst] = {.walk = walk, .edge = static_cast<u16>(bine_use.operand)};
            } else if (bine_it->second.walk < walk) {
                bine_it->second.walk = walk;
                bine_ambiguous |= bine_it->second.edge != bine_use.operand;
            } else {
                // A cycle within this walk.
                ASSERT(bine_it->second.walk == walk);
                return;
            }
            break;
        }
        default:
            break;
        }
        for (const IR::Use bine_next : bine_inst->Uses()) {
            Visit(bine_next, bine_weight, bine_ambiguous);
        }
    }

    std::unordered_map<const IR::Inst*, PhiVisit> phis;
    u32 walk{1u};
};

enum class AttributeRegion : u32 { InputCP, OutputCP, PatchConst };

AttributeRegion RegionOf(const IR::Inst* bine_ldsAccess, const Info& bine_info,
                         const RuntimeInfo& bine_runtimeInfo) {
    const u32 bine_count = bine_ldsAccess->Flags<u32>();
    if (bine_count == 0) {
        return AttributeRegion::InputCP;
    }
    if (bine_info.sw_stage == SwStage::TessellationControl && bine_runtimeInfo.sw.tcs.IsPassthrough()) {
        // No output control points in LDS.
        ASSERT(bine_count <= 1);
        return AttributeRegion::PatchConst;
    }
    ASSERT(bine_count <= 2);
    return AttributeRegion(bine_count);
}

bool IsMultipleOf(const IR::Value& bine_term, u32 bine_stride) {
    if (IsU32(bine_term, bine_stride)) {
        return true;
    }
    if (const IR::Inst* const bine_bfe = BitfieldExtract(bine_term, 0, 24, true)) {
        return IsMultipleOf(bine_bfe->Arg(0), bine_stride);
    }
    if (const IR::Inst* const bine_mul = InstOf(bine_term, Opcode::IMul32)) {
        return IsMultipleOf(bine_mul->Arg(0), bine_stride) || IsMultipleOf(bine_mul->Arg(1), bine_stride);
    }
    return false;
}

/// Splits a sum into the terms that are not multiples of `stride`; true when some were.
bool CollectNonMultiples(const IR::Value& bine_sum, u32 bine_stride, std::vector<IR::U32>& bine_terms) {
    if (const IR::Inst* const bine_add = InstOf(bine_sum, Opcode::IAdd32)) {
        const bool bine_dropped = CollectNonMultiples(bine_add->Arg(0), bine_stride, bine_terms);
        return CollectNonMultiples(bine_add->Arg(1), bine_stride, bine_terms) || bine_dropped;
    }
    if (IsMultipleOf(bine_sum, bine_stride)) {
        return true;
    }
    bine_terms.push_back(IR::U32{bine_sum});
    return false;
}

/// The address with the terms that vanish modulo `stride` dropped:
/// (a + b) mod N = (a mod N + b mod N) mod N.
IR::U32 DropMultiples(IR::IREmitter& bine_ir, IR::U32 bine_addr, u32 bine_stride) {
    std::vector<IR::U32> bine_terms;
    if (CollectNonMultiples(bine_addr, bine_stride, bine_terms)) {
        bine_addr = bine_ir.Imm32(0);
        for (const IR::U32& bine_term : bine_terms) {
            bine_addr = bine_ir.IAdd(bine_addr, bine_term);
        }
    }
    return bine_addr;
}

/// The attribute and component an address points at within a control point of `stride`.
std::pair<IR::U32, IR::U32> AttributeAndComponent(IR::IREmitter& bine_ir, const IR::U32& bine_addr,
                                                  u32 bine_stride) {
    const IR::U32 bine_offset = bine_ir.IMod(DropMultiples(bine_ir, bine_addr, bine_stride), bine_ir.Imm32(bine_stride));
    const IR::U32 bine_attrIndex = bine_ir.ShiftRightLogical(bine_offset, bine_ir.Imm32(4u));
    const IR::U32 bine_compIndex =
        bine_ir.ShiftRightLogical(bine_ir.BitwiseAnd(bine_offset, bine_ir.Imm32(0xFU)), bine_ir.Imm32(2u));
    return {bine_attrIndex, bine_compIndex};
}

/// A control point read: a hull shader input (InputCP) or output, or a domain shader input.
IR::F32 ReadControlPoint(IR::IREmitter& bine_ir, IR::U32 bine_addr, u32 bine_stride, u32 bine_offDw,
                         bool bine_tcsOutput) {
    if (bine_offDw > 0) {
        bine_addr = bine_ir.IAdd(bine_addr, bine_ir.Imm32(bine_offDw));
    }
    const IR::U32 bine_controlPoint = bine_ir.IDiv(bine_addr, bine_ir.Imm32(bine_stride));
    const auto [attr_index, comp_index] = AttributeAndComponent(bine_ir, bine_addr, bine_stride);
    if (bine_tcsOutput) {
        return bine_ir.ReadTcsGenericOuputAttribute(bine_controlPoint, attr_index, comp_index);
    }
    return bine_ir.GetTessGenericAttribute(bine_controlPoint, attr_index, comp_index);
}

/// An LDS load of one or two dwords built from per-dword reads.
template <typename ReadDword>
IR::Value LoadDwords(IR::IREmitter& bine_ir, u32 bine_numDwords, ReadDword&& bine_read) {
    if (bine_numDwords == 1) {
        return bine_ir.BitCast<IR::U32>(bine_read(0));
    }
    boost::container::static_vector<IR::Value, 4> bine_dwords;
    for (u32 bine_i = 0; bine_i < bine_numDwords; bine_i++) {
        const IR::F32 bine_dword = bine_read(bine_i);
        bine_dwords.push_back(bine_ir.BitCast<IR::U32>(bine_dword));
    }
    return bine_ir.PackUint2x32(bine_ir.CompositeConstruct(bine_dwords));
}

/// The tess level a factor index of the factor buffer is: triangles store 3 edge factors and
/// the interior one, quads 4 edges and 2 interior, isolines 2 (the layout follows the domain).
IR::Patch TessFactor(const RuntimeInfo& bine_runtimeInfo, u32 bine_index) {
    switch (bine_runtimeInfo.sw.tcs.tess_type) {
    case ::Gcn::TessellationType::Isoline:
        ASSERT(bine_index < 2);
        return IR::PatchFactor(bine_index);
    case ::Gcn::TessellationType::Triangle:
        ASSERT(bine_index < 4);
        return bine_index == 3 ? IR::Patch::TessellationLodInteriorU : IR::PatchFactor(bine_index);
    case ::Gcn::TessellationType::Quad:
        ASSERT(bine_index < 6);
        return IR::PatchFactor(bine_index);
    default:
        UNREACHABLE();
    }
}

void LowerTessFactorStore(IR::Block& bine_block, IR::Inst& bine_inst, const RuntimeInfo& bine_runtimeInfo) {
    if (!IsAttributeRead(IR::GetBufferSOffsetArg(&bine_inst), IR::Attribute::TessFactorsBufferBase)) {
        return;
    }
    const auto bine_flags = bine_inst.Flags<IR::BufferInstInfo>();
    IR::IREmitter bine_ir{bine_block, IR::Block::InstructionList::s_iterator_to(bine_inst)};
    const IR::Inst* const bine_address =
        InstOf(bine_inst.Arg(IR::StoreBufferArgs::Address), Opcode::CompositeConstructU32x3);
    ASSERT_MSG(bine_address && IsU32(bine_address->Arg(0), 0) && bine_address->Arg(1).IsImmediate(),
               "unhandled pattern in tess factor store");
    const u32 bine_first = (bine_flags.inst_offset.Value() + bine_address->Arg(1).U32()) >> 2;
    const IR::Value bine_data = bine_inst.Arg(IR::StoreBufferArgs::Data);
    const u32 bine_numDwords = u32(bine_inst.GetOpcode()) - u32(Opcode::StoreBufferU32) + 1;

    const auto bine_asFloat = [&](const IR::Value& bine_value) -> IR::F32 {
        if (const IR::Inst* const bine_cast = InstOf(bine_value, Opcode::BitCastU32F32)) {
            return IR::F32{bine_cast->Arg(0)};
        }
        return bine_ir.BitCast<IR::F32, IR::U32>(IR::U32{bine_value});
    };
    bine_inst.Invalidate();
    if (bine_numDwords == 1) {
        bine_ir.SetPatch(TessFactor(bine_runtimeInfo, bine_first), bine_asFloat(bine_data));
        return;
    }
    const IR::Inst* const bine_vector = bine_data.TryInst();
    ASSERT(bine_vector && (bine_vector->GetOpcode() == Opcode::CompositeConstructU32x2 ||
                      bine_vector->GetOpcode() == Opcode::CompositeConstructU32x3 ||
                      bine_vector->GetOpcode() == Opcode::CompositeConstructU32x4));
    for (u32 bine_i = 0; bine_i < bine_numDwords; bine_i++) {
        bine_ir.SetPatch(TessFactor(bine_runtimeInfo, bine_first + bine_i), bine_asFloat(bine_vector->Arg(bine_i)));
    }
}

void LowerHullLdsWrite(IR::Block& bine_block, IR::Inst& bine_inst, const Info& bine_info,
                       const RuntimeInfo& bine_runtimeInfo) {
    IR::IREmitter bine_ir{bine_block, IR::Block::InstructionList::s_iterator_to(bine_inst)};
    const u32 bine_numDwords = bine_inst.GetOpcode() == Opcode::WriteSharedU32 ? 1 : 2;
    const IR::U32 bine_addr{bine_inst.Arg(0)};
    const IR::Value bine_data =
        bine_numDwords == 2 ? bine_ir.UnpackUint2x32(IR::U64{bine_inst.Arg(1)}) : bine_inst.Arg(1);
    const AttributeRegion bine_region = RegionOf(&bine_inst, bine_info, bine_runtimeInfo);

    const auto bine_writeDword = [&](IR::U32 bine_dwordAddr, IR::U32 bine_value, u32 bine_offDw) {
        const IR::F32 bine_component = bine_ir.BitCast<IR::F32, IR::U32>(bine_value);
        if (bine_region == AttributeRegion::OutputCP) {
            if (bine_offDw > 0) {
                bine_dwordAddr = bine_ir.IAdd(bine_dwordAddr, bine_ir.Imm32(bine_offDw));
            }
            // The control point is the invocation's (implicit in the backend).
            const auto [attr_index, comp_index] =
                AttributeAndComponent(bine_ir, bine_dwordAddr, bine_runtimeInfo.sw.tcs.hs_output_cp_stride);
            bine_ir.SetTcsGenericAttribute(bine_component, attr_index, comp_index);
            return;
        }
        ASSERT(bine_region == AttributeRegion::PatchConst);
        ASSERT_MSG(bine_dwordAddr.IsImmediate(), "patch addr non imm, inst {}",
                   fmt::ptr(bine_dwordAddr.Inst()));
        bine_ir.SetPatch(IR::PatchGeneric((bine_dwordAddr.U32() >> 2) + bine_offDw), bine_component);
    };
    if (bine_numDwords == 1) {
        bine_writeDword(bine_addr, IR::U32{bine_data}, 0);
    } else {
        for (u32 bine_i = 0; bine_i < bine_numDwords; bine_i++) {
            bine_writeDword(bine_addr, IR::U32{bine_ir.CompositeExtract(bine_data, bine_i)}, bine_i);
        }
    }
    bine_inst.Invalidate();
}

void LowerHullLdsRead(IR::Block& bine_block, IR::Inst& bine_inst, const Info& bine_info,
                      const RuntimeInfo& bine_runtimeInfo) {
    IR::IREmitter bine_ir{bine_block, IR::Block::InstructionList::s_iterator_to(bine_inst)};
    const IR::U32 bine_addr{bine_inst.Arg(0)};
    const AttributeRegion bine_region = RegionOf(&bine_inst, bine_info, bine_runtimeInfo);
    ASSERT_MSG(bine_region == AttributeRegion::InputCP || bine_region == AttributeRegion::OutputCP,
               "Unhandled read of patchconst attribute in hull shader");
    const bool bine_tcsOutput = bine_region == AttributeRegion::OutputCP;
    const u32 bine_stride =
        bine_tcsOutput ? bine_runtimeInfo.sw.tcs.hs_output_cp_stride : bine_runtimeInfo.sw.tcs.ls_stride;
    const u32 bine_numDwords = bine_inst.GetOpcode() == Opcode::LoadSharedU32 ? 1 : 2;
    bine_inst.ReplaceUsesWithAndRemove(LoadDwords(
        bine_ir, bine_numDwords, [&](u32 bine_i) { return ReadControlPoint(bine_ir, bine_addr, bine_stride, bine_i, bine_tcsOutput); }));
}

/// A passthrough hull shader copies its input control point to its output first.
void CopyInputsToOutputs(IR::Program& bine_program, const RuntimeInfo& bine_runtimeInfo) {
    IR::Block* const bine_entry = bine_program.blocks.front();
    auto bine_it = std::ranges::find_if(bine_entry->Instructions(), [](const IR::Inst& bine_inst) {
        return bine_inst.GetOpcode() == Opcode::Prologue;
    });
    // After Prologue and SetExec.
    ASSERT(bine_it != bine_entry->end());
    ++bine_it;
    ASSERT(bine_it != bine_entry->end());
    ++bine_it;
    IR::IREmitter bine_ir{*bine_entry, bine_it};
    const u32 bine_numAttributes = Common::AlignUp(bine_runtimeInfo.sw.tcs.ls_stride, 16) >> 4;
    const auto bine_invocationId = bine_ir.GetAttributeU32(IR::Attribute::InvocationId);
    for (u32 bine_attr = 0; bine_attr < bine_numAttributes; bine_attr++) {
        for (u32 bine_comp = 0; bine_comp < 4; bine_comp++) {
            const IR::F32 bine_value =
                bine_ir.GetTessGenericAttribute(bine_invocationId, bine_ir.Imm32(bine_attr), bine_ir.Imm32(bine_comp));
            bine_ir.SetTcsGenericAttribute(bine_value, bine_ir.Imm32(bine_attr), bine_ir.Imm32(bine_comp));
        }
    }
    // (The patch constant part runs in every invocation; as all compute the same, that is
    // equivalent to running it in invocation 0.)
}

/// Finds the tessellation constants V# through the addresses of LDS accesses and reads it.
void FindTessConstants(IR::Program& bine_program, RuntimeInfo& bine_runtimeInfo,
                       TessellationDataConstantBuffer& bine_constants) {
    Info& bine_info = bine_program.info;
    const auto bine_findRead = [](IR::Inst* bine_inst) -> std::optional<IR::Inst*> {
        if (bine_inst->GetOpcode() == Opcode::ReadConstBuffer) {
            return bine_inst;
        }
        return std::nullopt;
    };
    for (IR::Block* const bine_block : bine_program.blocks) {
        // The first LDS access with a constant buffer read in its address, per block.
        for (IR::Inst& bine_inst : bine_block->Instructions()) {
            switch (bine_inst.GetOpcode()) {
            case Opcode::LoadSharedU32:
            case Opcode::LoadSharedU64:
            case Opcode::WriteSharedU32:
            case Opcode::WriteSharedU64:
                break;
            default:
                continue;
            }
            const auto bine_read = IR::BreadthFirstSearch(bine_inst.Arg(0), bine_findRead);
            if (!bine_read) {
                continue;
            }
            const auto bine_location = FindTessConstantSharp(*bine_read);
            if (!bine_location) {
                UNREACHABLE_MSG("Failed to match tess constant sharp");
            }
            if (bine_info.tess_consts_dword_offset >= 0) {
                // (Another constant buffer read could feed an LDS address.)
                ASSERT_MSG(static_cast<s32>(bine_location->dword_off) == bine_info.tess_consts_dword_offset &&
                               bine_location->ptr_base == bine_info.tess_consts_ptr_base,
                           "TessConstants V# is ambiguous");
            }
            bine_info.tess_consts_ptr_base = bine_location->ptr_base;
            bine_info.tess_consts_dword_offset = static_cast<s32>(bine_location->dword_off);
            bine_info.ReadTessConstantBuffer(bine_constants);
            bine_runtimeInfo.InitFromTessConstants(bine_constants);
            break;
        }
    }
    ASSERT(bine_info.tess_consts_dword_offset >= 0);
}

/// Strides become constants; the region bases are counted on the LDS accesses and become 0.
void ResolveTessConstantReads(IR::Program& bine_program, const TessellationDataConstantBuffer& bine_constants) {
    const Info& bine_info = bine_program.info;
    RegionBaseWalker bine_walker;
    for (IR::Block* const bine_block : bine_program.blocks) {
        for (IR::Inst& bine_inst : bine_block->Instructions()) {
            if (bine_inst.GetOpcode() != Opcode::ReadConstBuffer) {
                continue;
            }
            const auto bine_location = FindTessConstantSharp(&bine_inst);
            if (!bine_location || bine_location->ptr_base != bine_info.tess_consts_ptr_base ||
                bine_location->dword_off != bine_info.tess_consts_dword_offset) {
                continue;
            }
            const IR::Value bine_index = bine_inst.Arg(1);
            ASSERT_MSG(bine_index.IsImmediate(), "Tessellation constant read with dynamic index");
            ASSERT(bine_index.U32() <= static_cast<u32>(TessConstantAttribute::FirstEdgeTessFactorIndex));
            const auto bine_attr = static_cast<TessConstantAttribute>(bine_index.U32());
            switch (bine_attr) {
            case TessConstantAttribute::LsStride:
                // (Would need to be runtime state for a domain shader.)
                ASSERT(bine_info.sw_stage == SwStage::TessellationControl);
                bine_inst.ReplaceUsesWithAndRemove(IR::Value(bine_constants.ls_stride));
                break;
            case TessConstantAttribute::HsCpStride:
                bine_inst.ReplaceUsesWithAndRemove(IR::Value(bine_constants.hs_cp_stride));
                break;
            case TessConstantAttribute::HsNumPatch:
            case TessConstantAttribute::HsOutputBase:
            case TessConstantAttribute::PatchConstBase:
                bine_walker.Walk(&bine_inst, bine_attr);
                bine_inst.ReplaceUsesWithAndRemove(IR::Value(0u));
                break;
            case TessConstantAttribute::PatchConstSize:
            case TessConstantAttribute::PatchOutputSize:
            case TessConstantAttribute::OffChipTessellationFactorThreshold:
            case TessConstantAttribute::FirstEdgeTessFactorIndex:
                break;
            default:
                UNREACHABLE_MSG("Read past end of TessConstantsBuffer");
            }
        }
    }
}

/// The hull shader's V1 fields: PatchIdInVgt (bits 0-7) becomes 0, InvocationId (bits 8-12) the
/// attribute (0 in a passthrough shader, where Bloodborne uses it in patch constant addresses).
void ResolvePackedHullIds(IR::Program& bine_program, const RuntimeInfo& bine_runtimeInfo) {
    for (IR::Block* const bine_block : bine_program.blocks) {
        for (auto bine_it = bine_block->Instructions().begin(); bine_it != bine_block->Instructions().end(); ++bine_it) {
            IR::Inst& bine_inst = *bine_it;
            const IR::Value bine_value{&bine_inst};
            const auto bine_isV1Field = [&](u32 bine_offset, u32 bine_count) {
                const IR::Inst* const bine_bfe = BitfieldExtract(bine_value, bine_offset, bine_count, false);
                return bine_bfe && IsAttributeRead(bine_bfe->Arg(0), IR::Attribute::PackedHullInvocationInfo);
            };
            if (bine_isV1Field(0, 8)) {
                bine_inst.ReplaceUsesWithAndRemove(IR::Value(0u));
            } else if (bine_isV1Field(8, 5)) {
                IR::IREmitter bine_ir{*bine_block, bine_it};
                const IR::Value bine_invocationId =
                    bine_runtimeInfo.sw.tcs.IsPassthrough()
                        ? IR::Value{bine_ir.Imm32(0)}
                        : IR::Value{bine_ir.GetAttributeU32(IR::Attribute::InvocationId)};
                bine_inst.ReplaceUsesWithAndRemove(bine_invocationId);
            }
        }
    }
}

} // namespace

void HullShaderTransform(IR::Program& bine_program, const RuntimeInfo& bine_runtimeInfo) {
    const Info& bine_info = bine_program.info;
    for (IR::Block* const bine_block : bine_program.blocks) {
        for (IR::Inst& bine_inst : bine_block->Instructions()) {
            switch (bine_inst.GetOpcode()) {
            case Opcode::StoreBufferU32:
            case Opcode::StoreBufferU32x2:
            case Opcode::StoreBufferU32x3:
            case Opcode::StoreBufferU32x4:
                LowerTessFactorStore(*bine_block, bine_inst, bine_runtimeInfo);
                break;
            case Opcode::WriteSharedU32:
            case Opcode::WriteSharedU64:
                LowerHullLdsWrite(*bine_block, bine_inst, bine_info, bine_runtimeInfo);
                break;
            case Opcode::LoadSharedU32:
            case Opcode::LoadSharedU64:
                LowerHullLdsRead(*bine_block, bine_inst, bine_info, bine_runtimeInfo);
                break;
            default:
                break;
            }
        }
    }
    if (bine_runtimeInfo.sw.tcs.IsPassthrough()) {
        CopyInputsToOutputs(bine_program, bine_runtimeInfo);
    }
}

void DomainShaderTransform(const IR::Program& bine_program, const RuntimeInfo& bine_runtimeInfo) {
    const Info& bine_info = bine_program.info;
    for (IR::Block* const bine_block : bine_program.blocks) {
        for (IR::Inst& bine_inst : bine_block->Instructions()) {
            const Opcode bine_op = bine_inst.GetOpcode();
            if (bine_op != Opcode::LoadSharedU32 && bine_op != Opcode::LoadSharedU64) {
                continue;
            }
            IR::IREmitter bine_ir{*bine_block, IR::Block::InstructionList::s_iterator_to(bine_inst)};
            const IR::U32 bine_addr{bine_inst.Arg(0)};
            const AttributeRegion bine_region = RegionOf(&bine_inst, bine_info, bine_runtimeInfo);
            const auto bine_read = [&](u32 bine_offDw) -> IR::F32 {
                if (bine_region == AttributeRegion::OutputCP) {
                    return ReadControlPoint(bine_ir, bine_addr, bine_runtimeInfo.sw.tcs.hs_output_cp_stride,
                                            bine_offDw, false);
                }
                ASSERT(bine_region == AttributeRegion::PatchConst);
                return bine_ir.GetPatch(IR::PatchGeneric((bine_addr.U32() >> 2) + bine_offDw));
            };
            bine_inst.ReplaceUsesWithAndRemove(
                LoadDwords(bine_ir, bine_op == Opcode::LoadSharedU32 ? 1 : 2, bine_read));
        }
    }
}

void TessellationPreprocess(IR::Program& bine_program, RuntimeInfo& bine_runtimeInfo) {
    TessellationDataConstantBuffer bine_constants;
    FindTessConstants(bine_program, bine_runtimeInfo, bine_constants);
    ResolveTessConstantReads(bine_program, bine_constants);
    if (bine_program.info.sw_stage == SwStage::TessellationControl) {
        ResolvePackedHullIds(bine_program, bine_runtimeInfo);
    }
    ConstantPropagationPass(bine_program.post_order_blocks);
}

} // namespace Shader::Optimization
