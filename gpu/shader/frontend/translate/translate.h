// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator: GCN instructions to IR. One Translator per program; Translate()
// emits a block's instructions in order, each through its encoding group (Emit*) and opcode
// handler. Registers are read and written with Get/Set instructions (made SSA later); the
// handlers are split by unit over scalar_alu, scalar_memory, scalar_flow, vector_alu,
// vector_memory, vector_interpolation, data_share and export.
#pragma once

#include <array>
#include <optional>
#include <span>
#include <unordered_map>

#include "shader/frontend/instruction.h"
#include "shader/ir/basic_block.h"
#include "shader/ir/condition.h"
#include "shader/ir/ir_emitter.h"
#include "shader/frontend/fetch_shader.h"
#include "shader/info.h"

namespace Shader {
class Info;
class Profile;
} // namespace Shader

namespace Shader::Gcn {

#define BB_CONDITION_OPS(X)                \
    X(F)                                   \
    X(EQ)                                  \
    X(LG) /* NE */                         \
    X(GT)                                  \
    X(GE)                                  \
    X(LT)                                  \
    X(LE)                                  \
    X(TRU)                                 \
    X(U)

#define BB_ATOMIC_OPS(X)                   \
    X(Swap)                                \
    X(CmpSwap)                             \
    X(Add)                                 \
    X(Sub)                                 \
    X(Smin)                                \
    X(Umin)                                \
    X(Smax)                                \
    X(Umax)                                \
    X(And)                                 \
    X(Or)                                  \
    X(Xor)                                 \
    X(Inc)                                 \
    X(Dec)                                 \
    X(FCmpSwap)                            \
    X(Fmin)                                \
    X(Fmax)

#define BB_NEGATE_MODES(X)                 \
    X(None)                                \
    X(Src1)                                \
    X(Result)

#define BB_ENUM_ITEM(name) name,

enum class ConditionOp : u32 {
    BB_CONDITION_OPS(BB_ENUM_ITEM)
};

enum class AtomicOp : u32 {
    BB_ATOMIC_OPS(BB_ENUM_ITEM)
};

enum class NegateMode : u32 {
    BB_NEGATE_MODES(BB_ENUM_ITEM)
};

#undef BB_ENUM_ITEM
#undef BB_NEGATE_MODES
#undef BB_ATOMIC_OPS
#undef BB_CONDITION_OPS

/// The two halves of a packed 16-bit pair (VOP3P).
template <typename T>
using pk_type = std::pair<T, T>;

/// VGPRs that can hold barycentrics at fragment shader entry (mapped to their attribute).
static constexpr size_t InterpLaneCount = 16;

class Translator {
public:
    explicit Translator(Info& lf_info, const RuntimeInfo& lf_runtime,
                        const Profile& lf_profile);

    void Translate(IR::Block* lf_block, const u32 lf_pc, IR::Condition lf_cond,
                   std::span<const GcnInst> lf_inst_list);
    void TranslateInstruction(const GcnInst& lf_inst);

    // Instruction categories
    void EmitPrologue(IR::Block* lf_first_block);
    void EmitFetch(const GcnInst& lf_inst);
    void EmitExport(const GcnInst& lf_inst);
    void EmitFlowControl(const GcnInst& lf_inst);
    void EmitScalarAlu(const GcnInst& lf_inst);
    void EmitScalarMemory(const GcnInst& lf_inst);
    void EmitVectorAlu(const GcnInst& lf_inst);
    void EmitVectorInterpolation(const GcnInst& lf_inst);
    void EmitDataShare(const GcnInst& lf_inst);
    void EmitVectorMemory(const GcnInst& lf_inst);

    // Instruction encodings
    void EmitSOPC(const GcnInst& lf_inst);
    void EmitSOPK(const GcnInst& lf_inst);

    // Scalar ALU
    // SOP2
    void S_ADD_U32(const GcnInst& lf_inst);
    void S_SUB_U32(const GcnInst& lf_inst);
    void S_SUBB_U32(const GcnInst& lf_inst);
    void S_ADD_I32(const GcnInst& lf_inst);
    void S_SUB_I32(const GcnInst& lf_inst);
    void S_ADDC_U32(const GcnInst& lf_inst);
    void S_MIN_U32(bool lf_is_signed, const GcnInst& lf_inst);
    void S_MAX_U32(bool lf_is_signed, const GcnInst& lf_inst);
    void S_CSELECT_B32(const GcnInst& lf_inst);
    void S_CSELECT_B64(const GcnInst& lf_inst);
    void S_AND_B32(NegateMode lf_negate, const GcnInst& lf_inst);
    void S_AND_B64(NegateMode lf_negate, const GcnInst& lf_inst);
    void S_OR_B32(const GcnInst& lf_inst);
    void S_OR_B64(NegateMode lf_negate, bool lf_is_xor, const GcnInst& lf_inst);
    void S_XOR_B32(const GcnInst& lf_inst);
    void S_LSHL_B32(const GcnInst& lf_inst);
    void S_LSHL_B64(const GcnInst& lf_inst);
    void S_LSHR_B32(const GcnInst& lf_inst);
    void S_ASHR_I32(const GcnInst& lf_inst);
    void S_ASHR_I64(const GcnInst& lf_inst);
    void S_BFM_B32(const GcnInst& lf_inst);
    void S_MUL_I32(const GcnInst& lf_inst);
    void S_BFE(const GcnInst& lf_inst, bool lf_is_signed);
    void S_BFE_I32(const GcnInst& lf_inst);
    void S_ABSDIFF_I32(const GcnInst& lf_inst);
    void S_NOT_B32(const GcnInst& lf_inst);

    // SOPK
    void S_MOVK(const GcnInst& lf_inst, bool lf_is_conditional);
    void S_CMPK(ConditionOp lf_cond, bool lf_is_signed, const GcnInst& lf_inst);
    void S_ADDK_I32(const GcnInst& lf_inst);
    void S_MULK_I32(const GcnInst& lf_inst);

    // SOP1
    void S_MOV(const GcnInst& lf_inst);
    void S_MOV_B64(const GcnInst& lf_inst);
    void S_NOT_B64(const GcnInst& lf_inst);
    void S_BREV_B32(const GcnInst& lf_inst);
    void S_BCNT1_I32_B32(const GcnInst& lf_inst);
    void S_BCNT1_I32_B64(const GcnInst& lf_inst);
    void S_FF1_I32_B32(const GcnInst& lf_inst);
    void S_FF1_I32_B64(const GcnInst& lf_inst);
    void S_FLBIT_I32_B32(const GcnInst& lf_inst);
    void S_FLBIT_I32_B64(const GcnInst& lf_inst);
    void S_BITSET_B32(const GcnInst& lf_inst, u32 lf_bit_value);
    void S_BITSET_B64(const GcnInst& lf_inst, u32 lf_bit_value);
    void S_GETPC_B64(const GcnInst& lf_inst);
    void S_SAVEEXEC_B64(NegateMode lf_negate, bool lf_is_or, const GcnInst& lf_inst);
    void S_ABS_I32(const GcnInst& lf_inst);

    // SOPC
    void S_CMP(ConditionOp lf_cond, bool lf_is_signed, const GcnInst& lf_inst);
    void S_BITCMP(bool lf_compare_mode, u32 lf_bits, const GcnInst& lf_inst);

    // SOPP
    void S_BARRIER();
    void S_SENDMSG(const GcnInst& lf_inst);

    // Scalar Memory
    // SMRD
    void S_LOAD_DWORD(int lf_num_dwords, const GcnInst& lf_inst);
    void S_BUFFER_LOAD_DWORD(int lf_num_dwords, const GcnInst& lf_inst);
    void S_MEMTIME(const GcnInst& lf_inst);

    // Vector ALU: the plain arithmetic goes through the Vop* templates in EmitVectorAlu; these
    // are the instructions with their own semantics.
    // VOP2
    void V_CNDMASK_B32(const GcnInst& lf_inst);
    void V_READLANE_B32(const GcnInst& lf_inst);
    void V_WRITELANE_B32(const GcnInst& lf_inst);
    void V_MUL_F32(const GcnInst& lf_inst);
    void V_MUL_LEGACY_F32(const GcnInst& lf_inst);
    void V_MAC_LEGACY_F32(const GcnInst& lf_inst);
    void V_MUL_I32_I24(const GcnInst& lf_inst, bool lf_is_signed);
    void V_MIN_F32(const GcnInst& lf_inst, bool is_legacy = false);
    void V_MAX_F32(const GcnInst& lf_inst, bool is_legacy = false);
    void V_BFM_B32(const GcnInst& lf_inst);
    void V_MAC_F32(const GcnInst& lf_inst);
    void V_ADD_I32(const GcnInst& lf_inst);
    void V_SUB_I32(const GcnInst& lf_inst);
    void V_SUBREV_I32(const GcnInst& lf_inst);
    void V_ADDC_U32(const GcnInst& lf_inst);
    void V_SUBB_U32(const GcnInst& lf_inst);
    void V_SUBBREV_U32(const GcnInst& lf_inst);
    void V_LDEXP_F32(const GcnInst& lf_inst);
    void V_CVT_PKNORM_U16_F32(const GcnInst& lf_inst);
    void V_CVT_PKNORM_I16_F32(const GcnInst& lf_inst);
    void V_CVT_PKRTZ_F16_F32(const GcnInst& lf_inst);

    // VOP1
    void V_MOV(const GcnInst& lf_inst);
    void V_READFIRSTLANE_B32(const GcnInst& lf_inst);
    void V_CVT_F16_F32(const GcnInst& lf_inst);
    void V_CVT_F32_F16(const GcnInst& lf_inst);
    void V_CVT_OFF_F32_I4(const GcnInst& lf_inst);
    void V_CVT_F32_UBYTE(u32 lf_index, const GcnInst& lf_inst);
    void V_RCP_LEGACY_F32(const GcnInst& lf_inst);
    void V_RCP_CLAMP_F32(const GcnInst& lf_inst);
    void V_RSQ_CLAMP_F32(const GcnInst& lf_inst);
    void V_FFBH_U32(const GcnInst& lf_inst);
    void V_FFBH_I32(const GcnInst& lf_inst);
    void V_MOVRELD_B32(const GcnInst& lf_inst);
    void V_MOVRELS_B32(const GcnInst& lf_inst);
    void V_MOVRELSD_B32(const GcnInst& lf_inst);

    // VOPC
    /// `negated`: a V_CMP_N* form, whose compare is unordered (true for NaN) under BB_GCN_NAN.
    template <typename T>
    void V_CMP(ConditionOp lf_op, bool lf_is_signed, bool lf_set_exec, const GcnInst& lf_inst,
               bool negated = false);
    void V_CMP_CLASS_F32(const GcnInst& lf_inst);

    // VOP3a
    void V_MAD_LEGACY_F32(const GcnInst& lf_inst);
    void V_MAD_I32_I24(const GcnInst& lf_inst, bool lf_is_signed = true);
    void V_CUBEID_F32(const GcnInst& lf_inst);
    void V_CUBESC_F32(const GcnInst& lf_inst);
    void V_CUBETC_F32(const GcnInst& lf_inst);
    void V_CUBEMA_F32(const GcnInst& lf_inst);
    void V_BFE_U32(bool lf_is_signed, const GcnInst& lf_inst);
    void V_SAD_U32(const GcnInst& lf_inst);
    void V_CVT_PK_U16_U32(const GcnInst& lf_inst);
    void V_CVT_PK_I16_I32(const GcnInst& lf_inst);
    void V_CVT_PK_U8_F32(const GcnInst& lf_inst);
    void V_ALIGNBIT_B32(const GcnInst& lf_inst);
    void V_ALIGNBYTE_B32(const GcnInst& lf_inst);
    void V_MAD_U64_U32(const GcnInst& lf_inst);

    // VOP3P
    void V_MAD_MIX_F32(const GcnInst& lf_inst);
    void V_MAD_MIXLO_F16(const GcnInst& lf_inst);
    void V_MAD_MIXHI_F16(const GcnInst& lf_inst);

    // Vector interpolation
    // VINTRP
    void V_INTERP_P1_F32(const GcnInst& lf_inst);
    void V_INTERP_P2_F32(const GcnInst& lf_inst);
    void V_INTERP_MOV_F32(const GcnInst& lf_inst);

    // Data share
    // DS
    template <typename T = IR::U32>
    void DS_OP(const GcnInst& lf_inst, AtomicOp lf_op, bool lf_rtn);
    void DS_WRITE(int lf_bit_size, bool lf_is_signed, bool lf_is_pair, bool lf_stride64, const GcnInst& lf_inst);
    void DS_READ(int lf_bit_size, bool lf_is_signed, bool lf_is_pair, bool lf_stride64, const GcnInst& lf_inst);
    void DS_SWIZZLE_B32(const GcnInst& lf_inst);
    void DS_APPEND(const GcnInst& lf_inst);
    void DS_CONSUME(const GcnInst& lf_inst);
    void DS_CMPST(int lf_bit_size, bool lf_rtn, const GcnInst& lf_inst);

    // Buffer Memory
    // MUBUF / MTBUF
    void BUFFER_LOAD(u32 lf_num_dwords, bool lf_is_inst_typed, bool lf_is_buffer_typed, const GcnInst& lf_inst,
                     u32 scalar_width = 32, bool lf_is_signed = false);
    void BUFFER_STORE(u32 lf_num_dwords, bool lf_is_inst_typed, bool lf_is_buffer_typed, const GcnInst& lf_inst,
                      u32 scalar_width = 32);
    template <typename T = IR::U32>
    void BUFFER_ATOMIC(AtomicOp lf_op, const GcnInst& lf_inst);

    // Image Memory
    // MIMG
    void IMAGE_LOAD(bool lf_has_mip, const GcnInst& lf_inst);
    void IMAGE_STORE(bool lf_has_mip, const GcnInst& lf_inst);
    void IMAGE_GET_RESINFO(const GcnInst& lf_inst);
    void IMAGE_ATOMIC(AtomicOp lf_op, const GcnInst& lf_inst);
    void IMAGE_SAMPLE(const GcnInst& lf_inst);
    void IMAGE_GATHER(const GcnInst& lf_inst);
    void IMAGE_GET_LOD(const GcnInst& lf_inst);

private:
    template <typename T = IR::U32>
    [[nodiscard]] T GetSrc(const InstOperand& lf_operand);
    template <typename T = IR::U32, bool lf_is_signed = false>
    [[nodiscard]] T GetSrc16(const InstOperand& lf_operand);
    template <typename T = IR::U64>
    [[nodiscard]] T GetSrc64(const InstOperand& lf_operand);
    [[nodiscard]] IR::F32 GetSrcMix(const InstOperand& lf_operand);
    template <typename T = IR::U32, bool lf_is_signed = false>
    [[nodiscard]] pk_type<T> GetSrcPk(const InstOperand& lf_operand);
    void SetDst(const InstOperand& lf_operand, const IR::U32F32& lf_value);
    template <bool lf_is_signed = false>
    void SetDst16(const InstOperand& lf_operand, const IR::U32F32& lf_value);
    void SetDst64(const InstOperand& lf_operand, const IR::U64F64& lf_value_raw);
    template <typename T = IR::U32, bool lf_is_signed = false>
    void SetDstPk(const InstOperand& lf_operand, const pk_type<T>& lf_value);

    /// A MUBUF/MTBUF address: (index, VGPR offset, SGPR offset), absent parts 0.
    IR::Value BufferAddress(const GcnInst& lf_inst);

    // Vector ALU helpers
    /// An operand of type T (U32/F32, or U64/F64 from a register pair).
    template <typename T>
    T ReadSrc(const InstOperand& lf_operand);
    /// D = op(S0[, S1[, S2]]): sources of type T read in order, written as 64 bits if dst64.
    template <typename T, bool dst64 = false, typename Op>
    void VopUnary(const GcnInst& lf_inst, Op&& lf_op);
    template <typename T, bool dst64 = false, typename Op>
    void VopBinary(const GcnInst& lf_inst, Op&& lf_op);
    template <typename T, bool dst64 = false, typename Op>
    void VopTernary(const GcnInst& lf_inst, Op&& lf_op);
    /// The same on 16-bit halves (OP_SEL), the result into a half of D.
    template <typename T, bool lf_is_signed = false, typename Op>
    void Vop16(const GcnInst& lf_inst, Op&& lf_op);
    /// VOP3P: op on the low and the high lanes of packed sources.
    template <typename T, bool lf_is_signed = false, typename Op>
    void VopPacked(const GcnInst& lf_inst, Op&& lf_op);
    IR::U32 GetCarryIn(const GcnInst& lf_inst);
    void SetCarryOut(const GcnInst& lf_inst, const IR::U1& lf_carry);
    IR::F32 LegacyMul(const IR::F32& lf_a, const IR::F32& lf_b);
    IR::F32 ClampInfToMax(const IR::F32& lf_value);
    IR::U32 VMovRelSHelper(u32 lf_src_vgprno, const IR::U32 lf_m0);
    void VMovRelDHelper(u32 lf_dst_vgprno, const IR::U32 lf_src_val, const IR::U32 lf_m0);

    IR::F32 SelectCubeResult(const IR::F32& lf_x, const IR::F32& lf_y, const IR::F32& lf_z,
                             const IR::F32& lf_x_res, const IR::F32& lf_y_res, const IR::F32& lf_z_res);

    void ExportRenderTarget(const GcnInst& lf_inst);
    void ExportDepth(const GcnInst& lf_inst);
    void LogMissingOpcode(const GcnInst& lf_inst);

    IR::VectorReg GetScratchVgpr(u32 lf_offset);

private:
    IR::IREmitter ir;
    Info& info;
    std::unordered_map<u32, IR::VectorReg> vgpr_map;
    const RuntimeInfo& runtime_info;
    std::optional<FetchShaderData> fetch_data{};
    const Profile& profile;
    std::array<IR::Attribute, InterpLaneCount> vgpr_to_interp{};
    u32 next_vgpr_num;
    bool opcode_missing{false};
    u32 pc{0};
};

} // namespace Shader::Gcn
