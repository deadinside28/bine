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
    explicit Translator(Info& bine_lfInfo, const RuntimeInfo& bine_lfRuntime,
                        const Profile& bine_lfProfile);

    void Translate(IR::Block* bine_lfBlock, const u32 bine_lfPc, IR::Condition bine_lfCond,
                   std::span<const GcnInst> bine_lfInstList);
    void TranslateInstruction(const GcnInst& bine_lfInst);

    // Instruction categories
    void EmitPrologue(IR::Block* bine_lfFirstBlock);
    void EmitFetch(const GcnInst& bine_lfInst);
    void EmitExport(const GcnInst& bine_lfInst);
    void EmitFlowControl(const GcnInst& bine_lfInst);
    void EmitScalarAlu(const GcnInst& bine_lfInst);
    void EmitScalarMemory(const GcnInst& bine_lfInst);
    void EmitVectorAlu(const GcnInst& bine_lfInst);
    void EmitVectorInterpolation(const GcnInst& bine_lfInst);
    void EmitDataShare(const GcnInst& bine_lfInst);
    void EmitVectorMemory(const GcnInst& bine_lfInst);

    // Instruction encodings
    void EmitSOPC(const GcnInst& bine_lfInst);
    void EmitSOPK(const GcnInst& bine_lfInst);

    // Scalar ALU
    // SOP2
    void S_ADD_U32(const GcnInst& bine_lfInst);
    void S_SUB_U32(const GcnInst& bine_lfInst);
    void S_SUBB_U32(const GcnInst& bine_lfInst);
    void S_ADD_I32(const GcnInst& bine_lfInst);
    void S_SUB_I32(const GcnInst& bine_lfInst);
    void S_ADDC_U32(const GcnInst& bine_lfInst);
    void S_MIN_U32(bool bine_lfIsSigned, const GcnInst& bine_lfInst);
    void S_MAX_U32(bool bine_lfIsSigned, const GcnInst& bine_lfInst);
    void S_CSELECT_B32(const GcnInst& bine_lfInst);
    void S_CSELECT_B64(const GcnInst& bine_lfInst);
    void S_AND_B32(NegateMode bine_lfNegate, const GcnInst& bine_lfInst);
    void S_AND_B64(NegateMode bine_lfNegate, const GcnInst& bine_lfInst);
    void S_OR_B32(const GcnInst& bine_lfInst);
    void S_OR_B64(NegateMode bine_lfNegate, bool bine_lfIsXor, const GcnInst& bine_lfInst);
    void S_XOR_B32(const GcnInst& bine_lfInst);
    void S_LSHL_B32(const GcnInst& bine_lfInst);
    void S_LSHL_B64(const GcnInst& bine_lfInst);
    void S_LSHR_B32(const GcnInst& bine_lfInst);
    void S_ASHR_I32(const GcnInst& bine_lfInst);
    void S_ASHR_I64(const GcnInst& bine_lfInst);
    void S_BFM_B32(const GcnInst& bine_lfInst);
    void S_MUL_I32(const GcnInst& bine_lfInst);
    void S_BFE(const GcnInst& bine_lfInst, bool bine_lfIsSigned);
    void S_BFE_I32(const GcnInst& bine_lfInst);
    void S_ABSDIFF_I32(const GcnInst& bine_lfInst);
    void S_NOT_B32(const GcnInst& bine_lfInst);

    // SOPK
    void S_MOVK(const GcnInst& bine_lfInst, bool bine_lfIsConditional);
    void S_CMPK(ConditionOp bine_lfCond, bool bine_lfIsSigned, const GcnInst& bine_lfInst);
    void S_ADDK_I32(const GcnInst& bine_lfInst);
    void S_MULK_I32(const GcnInst& bine_lfInst);

    // SOP1
    void S_MOV(const GcnInst& bine_lfInst);
    void S_MOV_B64(const GcnInst& bine_lfInst);
    void S_NOT_B64(const GcnInst& bine_lfInst);
    void S_BREV_B32(const GcnInst& bine_lfInst);
    void S_BCNT1_I32_B32(const GcnInst& bine_lfInst);
    void S_BCNT1_I32_B64(const GcnInst& bine_lfInst);
    void S_FF1_I32_B32(const GcnInst& bine_lfInst);
    void S_FF1_I32_B64(const GcnInst& bine_lfInst);
    void S_FLBIT_I32_B32(const GcnInst& bine_lfInst);
    void S_FLBIT_I32_B64(const GcnInst& bine_lfInst);
    void S_BITSET_B32(const GcnInst& bine_lfInst, u32 bine_lfBitValue);
    void S_BITSET_B64(const GcnInst& bine_lfInst, u32 bine_lfBitValue);
    void S_GETPC_B64(const GcnInst& bine_lfInst);
    void S_SAVEEXEC_B64(NegateMode bine_lfNegate, bool bine_lfIsOr, const GcnInst& bine_lfInst);
    void S_ABS_I32(const GcnInst& bine_lfInst);

    // SOPC
    void S_CMP(ConditionOp bine_lfCond, bool bine_lfIsSigned, const GcnInst& bine_lfInst);
    void S_BITCMP(bool bine_lfCompareMode, u32 bine_lfBits, const GcnInst& bine_lfInst);

    // SOPP
    void S_BARRIER();
    void S_SENDMSG(const GcnInst& bine_lfInst);

    // Scalar Memory
    // SMRD
    void S_LOAD_DWORD(int bine_lfNumDwords, const GcnInst& bine_lfInst);
    void S_BUFFER_LOAD_DWORD(int bine_lfNumDwords, const GcnInst& bine_lfInst);
    void S_MEMTIME(const GcnInst& bine_lfInst);

    // Vector ALU: the plain arithmetic goes through the Vop* templates in EmitVectorAlu; these
    // are the instructions with their own semantics.
    // VOP2
    void V_CNDMASK_B32(const GcnInst& bine_lfInst);
    void V_READLANE_B32(const GcnInst& bine_lfInst);
    void V_WRITELANE_B32(const GcnInst& bine_lfInst);
    void V_MUL_F32(const GcnInst& bine_lfInst);
    void V_MUL_LEGACY_F32(const GcnInst& bine_lfInst);
    void V_MAC_LEGACY_F32(const GcnInst& bine_lfInst);
    void V_MUL_I32_I24(const GcnInst& bine_lfInst, bool bine_lfIsSigned);
    void V_MIN_F32(const GcnInst& bine_lfInst, bool bine_isLegacy = false);
    void V_MAX_F32(const GcnInst& bine_lfInst, bool bine_isLegacy = false);
    void V_BFM_B32(const GcnInst& bine_lfInst);
    void V_MAC_F32(const GcnInst& bine_lfInst);
    void V_ADD_I32(const GcnInst& bine_lfInst);
    void V_SUB_I32(const GcnInst& bine_lfInst);
    void V_SUBREV_I32(const GcnInst& bine_lfInst);
    void V_ADDC_U32(const GcnInst& bine_lfInst);
    void V_SUBB_U32(const GcnInst& bine_lfInst);
    void V_SUBBREV_U32(const GcnInst& bine_lfInst);
    void V_LDEXP_F32(const GcnInst& bine_lfInst);
    void V_CVT_PKNORM_U16_F32(const GcnInst& bine_lfInst);
    void V_CVT_PKNORM_I16_F32(const GcnInst& bine_lfInst);
    void V_CVT_PKRTZ_F16_F32(const GcnInst& bine_lfInst);

    // VOP1
    void V_MOV(const GcnInst& bine_lfInst);
    void V_READFIRSTLANE_B32(const GcnInst& bine_lfInst);
    void V_CVT_F16_F32(const GcnInst& bine_lfInst);
    void V_CVT_F32_F16(const GcnInst& bine_lfInst);
    void V_CVT_OFF_F32_I4(const GcnInst& bine_lfInst);
    void V_CVT_F32_UBYTE(u32 bine_lfIndex, const GcnInst& bine_lfInst);
    void V_RCP_LEGACY_F32(const GcnInst& bine_lfInst);
    void V_RCP_CLAMP_F32(const GcnInst& bine_lfInst);
    void V_RSQ_CLAMP_F32(const GcnInst& bine_lfInst);
    void V_FFBH_U32(const GcnInst& bine_lfInst);
    void V_FFBH_I32(const GcnInst& bine_lfInst);
    void V_MOVRELD_B32(const GcnInst& bine_lfInst);
    void V_MOVRELS_B32(const GcnInst& bine_lfInst);
    void V_MOVRELSD_B32(const GcnInst& bine_lfInst);

    // VOPC
    /// `negated`: a V_CMP_N* form, whose compare is unordered (true for NaN) under BB_GCN_NAN.
    template <typename T>
    void V_CMP(ConditionOp bine_lfOp, bool bine_lfIsSigned, bool bine_lfSetExec, const GcnInst& bine_lfInst,
               bool bine_negated = false);
    void V_CMP_CLASS_F32(const GcnInst& bine_lfInst);

    // VOP3a
    void V_MAD_LEGACY_F32(const GcnInst& bine_lfInst);
    void V_MAD_I32_I24(const GcnInst& bine_lfInst, bool bine_lfIsSigned = true);
    void V_CUBEID_F32(const GcnInst& bine_lfInst);
    void V_CUBESC_F32(const GcnInst& bine_lfInst);
    void V_CUBETC_F32(const GcnInst& bine_lfInst);
    void V_CUBEMA_F32(const GcnInst& bine_lfInst);
    void V_BFE_U32(bool bine_lfIsSigned, const GcnInst& bine_lfInst);
    void V_SAD_U32(const GcnInst& bine_lfInst);
    void V_CVT_PK_U16_U32(const GcnInst& bine_lfInst);
    void V_CVT_PK_I16_I32(const GcnInst& bine_lfInst);
    void V_CVT_PK_U8_F32(const GcnInst& bine_lfInst);
    void V_ALIGNBIT_B32(const GcnInst& bine_lfInst);
    void V_ALIGNBYTE_B32(const GcnInst& bine_lfInst);
    void V_MAD_U64_U32(const GcnInst& bine_lfInst);

    // VOP3P
    void V_MAD_MIX_F32(const GcnInst& bine_lfInst);
    void V_MAD_MIXLO_F16(const GcnInst& bine_lfInst);
    void V_MAD_MIXHI_F16(const GcnInst& bine_lfInst);

    // Vector interpolation
    // VINTRP
    void V_INTERP_P1_F32(const GcnInst& bine_lfInst);
    void V_INTERP_P2_F32(const GcnInst& bine_lfInst);
    void V_INTERP_MOV_F32(const GcnInst& bine_lfInst);

    // Data share
    // DS
    template <typename T = IR::U32>
    void DS_OP(const GcnInst& bine_lfInst, AtomicOp bine_lfOp, bool bine_lfRtn);
    void DS_WRITE(int bine_lfBitSize, bool bine_lfIsSigned, bool bine_lfIsPair, bool bine_lfStride64, const GcnInst& bine_lfInst);
    void DS_READ(int bine_lfBitSize, bool bine_lfIsSigned, bool bine_lfIsPair, bool bine_lfStride64, const GcnInst& bine_lfInst);
    void DS_SWIZZLE_B32(const GcnInst& bine_lfInst);
    void DS_APPEND(const GcnInst& bine_lfInst);
    void DS_CONSUME(const GcnInst& bine_lfInst);
    void DS_CMPST(int bine_lfBitSize, bool bine_lfRtn, const GcnInst& bine_lfInst);

    // Buffer Memory
    // MUBUF / MTBUF
    void BUFFER_LOAD(u32 bine_lfNumDwords, bool bine_lfIsInstTyped, bool bine_lfIsBufferTyped, const GcnInst& bine_lfInst,
                     u32 bine_scalarWidth = 32, bool bine_lfIsSigned = false);
    void BUFFER_STORE(u32 bine_lfNumDwords, bool bine_lfIsInstTyped, bool bine_lfIsBufferTyped, const GcnInst& bine_lfInst,
                      u32 bine_scalarWidth = 32);
    template <typename T = IR::U32>
    void BUFFER_ATOMIC(AtomicOp bine_lfOp, const GcnInst& bine_lfInst);

    // Image Memory
    // MIMG
    void IMAGE_LOAD(bool bine_lfHasMip, const GcnInst& bine_lfInst);
    void IMAGE_STORE(bool bine_lfHasMip, const GcnInst& bine_lfInst);
    void IMAGE_GET_RESINFO(const GcnInst& bine_lfInst);
    void IMAGE_ATOMIC(AtomicOp bine_lfOp, const GcnInst& bine_lfInst);
    void IMAGE_SAMPLE(const GcnInst& bine_lfInst);
    void IMAGE_GATHER(const GcnInst& bine_lfInst);
    void IMAGE_GET_LOD(const GcnInst& bine_lfInst);

private:
    template <typename T = IR::U32>
    [[nodiscard]] T GetSrc(const InstOperand& bine_lfOperand);
    template <typename T = IR::U32, bool lf_is_signed = false>
    [[nodiscard]] T GetSrc16(const InstOperand& bine_lfOperand);
    template <typename T = IR::U64>
    [[nodiscard]] T GetSrc64(const InstOperand& bine_lfOperand);
    [[nodiscard]] IR::F32 GetSrcMix(const InstOperand& bine_lfOperand);
    template <typename T = IR::U32, bool lf_is_signed = false>
    [[nodiscard]] pk_type<T> GetSrcPk(const InstOperand& bine_lfOperand);
    void SetDst(const InstOperand& bine_lfOperand, const IR::U32F32& bine_lfValue);
    template <bool lf_is_signed = false>
    void SetDst16(const InstOperand& bine_lfOperand, const IR::U32F32& bine_lfValue);
    void SetDst64(const InstOperand& bine_lfOperand, const IR::U64F64& bine_lfValueRaw);
    template <typename T = IR::U32, bool lf_is_signed = false>
    void SetDstPk(const InstOperand& bine_lfOperand, const pk_type<T>& bine_lfValue);

    /// A MUBUF/MTBUF address: (index, VGPR offset, SGPR offset), absent parts 0.
    IR::Value BufferAddress(const GcnInst& bine_lfInst);

    // Vector ALU helpers
    /// An operand of type T (U32/F32, or U64/F64 from a register pair).
    template <typename T>
    T ReadSrc(const InstOperand& bine_lfOperand);
    /// D = op(S0[, S1[, S2]]): sources of type T read in order, written as 64 bits if dst64.
    template <typename T, bool dst64 = false, typename Op>
    void VopUnary(const GcnInst& bine_lfInst, Op&& bine_lfOp);
    template <typename T, bool dst64 = false, typename Op>
    void VopBinary(const GcnInst& bine_lfInst, Op&& bine_lfOp);
    template <typename T, bool dst64 = false, typename Op>
    void VopTernary(const GcnInst& bine_lfInst, Op&& bine_lfOp);
    /// The same on 16-bit halves (OP_SEL), the result into a half of D.
    template <typename T, bool lf_is_signed = false, typename Op>
    void Vop16(const GcnInst& bine_lfInst, Op&& bine_lfOp);
    /// VOP3P: op on the low and the high lanes of packed sources.
    template <typename T, bool lf_is_signed = false, typename Op>
    void VopPacked(const GcnInst& bine_lfInst, Op&& bine_lfOp);
    IR::U32 GetCarryIn(const GcnInst& bine_lfInst);
    void SetCarryOut(const GcnInst& bine_lfInst, const IR::U1& bine_lfCarry);
    IR::F32 LegacyMul(const IR::F32& bine_lfA, const IR::F32& bine_lfB);
    IR::F32 ClampInfToMax(const IR::F32& bine_lfValue);
    IR::U32 VMovRelSHelper(u32 bine_lfSrcVgprno, const IR::U32 bine_lfM0);
    void VMovRelDHelper(u32 bine_lfDstVgprno, const IR::U32 bine_lfSrcVal, const IR::U32 bine_lfM0);

    IR::F32 SelectCubeResult(const IR::F32& bine_lfX, const IR::F32& bine_lfY, const IR::F32& bine_lfZ,
                             const IR::F32& bine_lfXRes, const IR::F32& bine_lfYRes, const IR::F32& bine_lfZRes);

    void ExportRenderTarget(const GcnInst& bine_lfInst);
    void ExportDepth(const GcnInst& bine_lfInst);
    void LogMissingOpcode(const GcnInst& bine_lfInst);

    IR::VectorReg GetScratchVgpr(u32 bine_lfOffset);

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
