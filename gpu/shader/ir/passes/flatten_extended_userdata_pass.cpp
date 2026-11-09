// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Shaders read descriptors and constants through pointers in their user data (s_load_dword from
// shader resource tables, possibly several levels deep, with computed offsets). The host shader
// reads one flat buffer instead: this pass gives every such read (ReadConst, and constant buffer
// reads that produce sharps) a slot in it after the user data registers, and generates the x86
// "SRT walker" that fills the buffer at draw time: it follows the same pointers from the user
// data, recomputing dynamic offsets from slots already copied.
//
// Reads that compute the same value (global value numbering over the pointer and offset
// arithmetic) share a slot. A walker load from unmapped memory (a stale pointer) faults; the
// fault handler supplies 0 for that invocation and resumes without changing shared code.
#include <atomic>
#include <mutex>
#include <optional>
#include <queue>
#include <unordered_map>

#include <boost/container/flat_map.hpp>
#include <boost/container/small_vector.hpp>
#include <magic_enum/magic_enum.hpp>
#include <xbyak/xbyak.h>
#include <xbyak/xbyak_util.h>

#include "common/arch.h"
#include "common/assert.h"
#include "common/decoder.h"
#include "common/hash.h"
#include "common/io_file.h"
#include "common/logging/log.h"
#include "common/path_util.h"
#include "common/signal_context.h"
#include "core/emulator_settings.h"
#include "core/signals.h"
#include "shader/ir/ir_emitter.h"
#include "shader/ir/passes/ir_passes.h"
#include "shader/ir/passes/srt.h"
#include "shader/ir/program.h"
#include "shader/info.h"

#ifdef ARCH_X86_64

namespace Shader {

namespace {

using namespace Xbyak::util;

/// All walkers live in one executable buffer. Published instructions are immutable.
struct WalkerCode {
    std::mutex mutex;
    Xbyak::CodeGenerator code{32_MB};
    const u8* start{};
    std::atomic<size_t> published_size{0};
};

WalkerCode& Walkers() {
    static WalkerCode bine_walkers;
    return bine_walkers;
}

/// Supply zero for this failed load only. Patching the shared MOV raced with other threads'
/// fault handlers and permanently discarded valid data on later draws using the same walker.
bool HandleFaultingWalkerLoad(void* bine_context, void* bine_faultAddress) {
    WalkerCode& bine_walkers = Walkers();
    const u8* const bine_code = static_cast<const u8*>(Common::GetRip(bine_context));
    const size_t bine_publishedSize = bine_walkers.published_size.load(std::memory_order_acquire);
    if (!bine_publishedSize || bine_code < bine_walkers.start || bine_code >= bine_walkers.start + bine_publishedSize) {
        return false;
    }
    ZydisDecodedInstruction bine_instruction;
    ZydisDecodedOperand bine_operands[ZYDIS_MAX_OPERAND_COUNT];
    const ZyanStatus bine_status = Common::Decoder::Instance()->decodeInstruction(
        bine_instruction, bine_operands, const_cast<u8*>(bine_code), 15);
    if (!ZYAN_SUCCESS(bine_status) || bine_instruction.mnemonic != ZYDIS_MNEMONIC_MOV ||
        bine_operands[0].type != ZYDIS_OPERAND_TYPE_REGISTER ||
        bine_operands[1].type != ZYDIS_OPERAND_TYPE_MEMORY) {
        return false;
    }
    auto& bine_registers = static_cast<ucontext_t*>(bine_context)->uc_mcontext.gregs;
    switch (bine_operands[0].reg.value) {
    case ZYDIS_REGISTER_RDI:
        bine_registers[REG_RDI] = 0;
        break;
    case ZYDIS_REGISTER_R10D:
        bine_registers[REG_R10] = 0; // a 32-bit MOV also clears the upper half
        break;
    default:
        return false;
    }
    bine_registers[REG_RIP] += bine_instruction.length;
    static std::atomic<u64> bine_faults{0};
    const u64 bine_count = bine_faults.fetch_add(1, std::memory_order_relaxed) + 1;
    if (bine_count <= 5 || (bine_count & (bine_count - 1)) == 0) {
        LOG_WARNING(Render_Recompiler, "SRT walker read unavailable memory at {} (instruction {}, "
                    "{} reads so far); supplied zero for this draw", bine_faultAddress,
                    static_cast<const void*>(bine_code), bine_count);
    }
    return true;
}

/// The walker buffer, with the fault handler registered on first use (lock held).
Xbyak::CodeGenerator& WalkerBuffer(WalkerCode& bine_walkers) {
    if (!bine_walkers.start) {
        bine_walkers.start = bine_walkers.code.getCurr();
        // After the memory tracking handler.
        constexpr u32 bine_priority = 2;
        Core::Signals::Instance()->RegisterAccessViolationHandler(HandleFaultingWalkerLoad,
                                                                  bine_priority);
    }
    return bine_walkers.code;
}

void DumpWalker(const Info& bine_info, const u8* bine_code, size_t bine_size) {
    using namespace Common::FS;
    const auto bine_dir = GetUserPath(PathType::ShaderDir) / "dumps";
    std::filesystem::create_directories(bine_dir);
    const auto bine_name = fmt::format("{}_{:#018x}.srtprogram.txt", bine_info.hw_stage, bine_info.pgm_hash);
    const IOFile bine_file{bine_dir / bine_name, FileAccessMode::Create, FileType::TextFile};
    ZydisDecodedInstruction bine_instruction;
    ZydisDecodedOperand bine_operands[ZYDIS_MAX_OPERAND_COUNT];
    for (u64 bine_address = u64(bine_code); bine_address < u64(bine_code) + bine_size; bine_address += bine_instruction.length) {
        auto* const bine_decoder = Common::Decoder::Instance();
        if (!ZYAN_SUCCESS(bine_decoder->decodeInstruction(bine_instruction, bine_operands,
                                                     reinterpret_cast<void*>(bine_address)))) {
            break;
        }
        bine_file.WriteString(bine_decoder->disassembleInst(bine_instruction, bine_operands, bine_address) + "\n");
    }
}

} // namespace

PFN_SrtWalker RegisterWalkerCode(const u8* bine_ptr, size_t bine_size) {
    WalkerCode& bine_walkers = Walkers();
    std::scoped_lock bine_lock{bine_walkers.mutex};
    Xbyak::CodeGenerator& bine_c = WalkerBuffer(bine_walkers);
    const auto bine_func = bine_c.getCurr<PFN_SrtWalker>();
    bine_c.db(bine_ptr, bine_size);
    bine_c.ready();
    bine_walkers.published_size.store(bine_c.getSize(), std::memory_order_release);
    return bine_func;
}

} // namespace Shader

namespace Shader::Optimization {

namespace {

using IR::Opcode;
using namespace Xbyak::util;

/// Value numbers of the pointer and offset arithmetic: equal numbers, equal values.
class ValueNumbering {
public:
    u32 Number(const IR::Value& bine_value) {
        if (const auto bine_it = numbers.find(bine_value); bine_it != numbers.end()) {
            return bine_it->second;
        }
        IR::Inst* const bine_inst = bine_value.TryInst();
        if (!bine_inst || !IsPure(bine_inst->GetOpcode())) {
            return New(bine_value);
        }
        Key bine_key;
        bine_key.reserve(2 + bine_inst->NumArgs());
        bine_key.push_back(static_cast<u32>(bine_inst->GetOpcode()));
        bine_key.push_back(bine_inst->Flags<u32>());
        for (size_t bine_i = 0; bine_i < bine_inst->NumArgs(); bine_i++) {
            bine_key.push_back(Number(bine_inst->Arg(bine_i)));
        }
        if (const auto bine_it = by_key.find(bine_key); bine_it != by_key.end()) {
            numbers[bine_value] = bine_it->second;
            return bine_it->second;
        }
        const u32 bine_number = New(bine_value);
        by_key.emplace(std::move(bine_key), bine_number);
        return bine_number;
    }

private:
    using Key = boost::container::small_vector<u32, 8>;
    struct KeyHash {
        size_t operator()(const Key& bine_key) const {
            u64 bine_hash = 0;
            for (const u32 bine_element : bine_key) {
                bine_hash = HashCombine(bine_hash, u64(bine_element));
            }
            return bine_hash;
        }
    };

    static bool IsPure(Opcode bine_op) {
        switch (bine_op) {
        case Opcode::GetUserData:
        case Opcode::CompositeConstructU32x2:
        case Opcode::ReadConst:
        case Opcode::ReadConstBuffer:
        case Opcode::IAdd32:
        case Opcode::ISub32:
        case Opcode::IMul32:
        case Opcode::ShiftLeftLogical32:
        case Opcode::ShiftRightLogical32:
        case Opcode::BitwiseAnd32:
        case Opcode::BitwiseOr32:
        case Opcode::BitwiseXor32:
        case Opcode::BitwiseNot32:
        case Opcode::UMin32:
        case Opcode::UMax32:
        case Opcode::BitFieldUExtract:
            return true;
        default:
            return false;
        }
    }

    u32 New(const IR::Value& bine_value) {
        const u32 bine_number = next++;
        numbers[bine_value] = bine_number;
        return bine_number;
    }

    std::unordered_map<IR::Value, u32> numbers;
    std::unordered_map<Key, u32, KeyHash> by_key;
    u32 next{};
};

/// Offsets read through one pointer, ordered: immediates by value, then instructions in
/// program order (blocks by address).
struct OffsetOrder {
    bool operator()(const IR::Value& bine_a, const IR::Value& bine_b) const {
        if (bine_a.IsImmediate() != bine_b.IsImmediate()) {
            return bine_a.IsImmediate();
        }
        if (bine_a.IsImmediate()) {
            return bine_a.U32() < bine_b.U32();
        }
        const IR::Inst* const bine_aInst = bine_a.Inst();
        const IR::Inst* const bine_bInst = bine_b.Inst();
        const IR::Block* const bine_block = bine_aInst->GetParent();
        if (bine_block != bine_bInst->GetParent()) {
            return bine_block < bine_bInst->GetParent();
        }
        const auto& bine_list = bine_block->Instructions();
        for (auto bine_it = bine_list.iterator_to(*bine_aInst); bine_it != bine_list.end(); ++bine_it) {
            if (&*bine_it == bine_bInst) {
                return true;
            }
        }
        return false;
    }
};

using OffsetReads = boost::container::flat_map<IR::Value, IR::Inst*, OffsetOrder>;

u16 FlatbufOffset(const IR::Inst* bine_inst) {
    switch (bine_inst->GetOpcode()) {
    case Opcode::ReadConstBuffer:
        return bine_inst->Flags<IR::BufferInstInfo>().flatbuf_off_dw;
    case Opcode::ReadConst:
        return bine_inst->Flags<u16>();
    default:
        UNREACHABLE_MSG("Instruction not supported");
    }
}

void SetFlatbufOffset(IR::Inst* bine_inst, u16 bine_offset) {
    switch (bine_inst->GetOpcode()) {
    case Opcode::ReadConstBuffer: {
        auto bine_flags = bine_inst->Flags<IR::BufferInstInfo>();
        bine_flags.flatbuf_off_dw.Assign(bine_offset);
        bine_inst->SetFlags(bine_flags);
        break;
    }
    case Opcode::ReadConst:
        bine_inst->SetFlags(bine_offset);
        break;
    default:
        UNREACHABLE_MSG("Instruction not supported");
    }
}

bool IsConstantMemoryValue(const IR::Value& bine_value) {
    const IR::Inst* const bine_inst = bine_value.TryInst();
    if (!bine_inst) {
        return false;
    }
    const Opcode bine_op = bine_inst->GetOpcode();
    return bine_op == Opcode::GetUserData || bine_op == Opcode::ReadConst || bine_op == Opcode::ReadConstBuffer;
}

/// Operations a walker can recompute an offset with.
bool IsOffsetArithmetic(Opcode bine_op) {
    switch (bine_op) {
    case Opcode::GetUserData:
    case Opcode::ReadConst:
    case Opcode::ReadConstBuffer:
    case Opcode::IAdd32:
    case Opcode::ISub32:
    case Opcode::IMul32:
    case Opcode::ShiftLeftLogical32:
    case Opcode::ShiftRightLogical32:
    case Opcode::BitwiseAnd32:
    case Opcode::BitwiseOr32:
    case Opcode::BitwiseXor32:
    case Opcode::BitwiseNot32:
    case Opcode::UMin32:
    case Opcode::UMax32:
    case Opcode::BitFieldUExtract:
        return true;
    default:
        return false;
    }
}

/// Builds one walker. Calling convention: rdi the user data (then the current table), rsi the
/// flat buffer; offsets are computed in r10d with ecx and edx as scratch.
class WalkerBuilder {
public:
    explicit WalkerBuilder(Xbyak::CodeGenerator& bine_c) : c{bine_c} {}

    ValueNumbering numbering;
    /// The reads through each pointer (by its value number's first instruction).
    std::unordered_map<IR::Inst*, OffsetReads> pointer_reads;
    /// User data pointers the walk starts from, by register.
    boost::container::small_flat_map<IR::ScalarReg, IR::Inst*, 1> roots;
    /// The first instruction of each value number.
    std::unordered_map<u32, IR::Inst*> first_of;
    u16 next_slot{};

    IR::Inst* Canonical(IR::Inst* bine_inst) {
        return first_of.try_emplace(numbering.Number(IR::Value{bine_inst}), bine_inst).first->second;
    }

    /// Copies everything read through `table` (loaded from `table_off_dw` of the current table),
    /// then walks the tables among them.
    void Visit(const IR::Value& bine_tableOffDw, IR::Inst* bine_table) {
        if (bine_table->GetOpcode() != Opcode::GetUserData && FlatbufOffset(bine_table) == 0) {
            // The pointer itself was not copied.
            return;
        }
        if (!PushTable(bine_tableOffDw)) {
            LOG_ERROR(Render_Recompiler, "Failed to compute offset for SRT walker");
            return;
        }
        OffsetReads* const bine_reads = ReadsThrough(bine_table);
        ASSERT(bine_reads);
        // Contiguous in the guest table, contiguous in the flat buffer.
        for (const auto& [bine_offDw, bine_readEnt] : *bine_reads) {
            if (bine_offDw.IsImmediate()) {
                c.mov(r10d, ptr[rdi + (bine_offDw.U32() << 2)]);
            } else {
                if (!Compute(r10d, bine_offDw)) {
                    LOG_ERROR(Render_Recompiler, "Failed to compute offset for SRT walker");
                    continue;
                }
                c.shl(r10d, 2);
                c.mov(r10d, dword[rdi + r10]);
            }
            c.mov(ptr[rsi + (next_slot << 2)], r10d);
            SetFlatbufOffset(bine_readEnt, next_slot++);
        }
        for (const auto& [bine_offDw, bine_readEnt] : *bine_reads) {
            if (ReadsThrough(bine_readEnt)) {
                Visit(bine_offDw, bine_readEnt);
            }
        }
        c.pop(rdi);
    }

private:
    OffsetReads* ReadsThrough(IR::Inst* bine_inst) {
        const auto bine_it = pointer_reads.find(bine_inst);
        return bine_it != pointer_reads.end() ? &bine_it->second : nullptr;
    }

    /// Saves the current table and loads the 48-bit pointer at `off_dw` of it.
    bool PushTable(const IR::Value& bine_offDw) {
        c.push(rdi);
        if (bine_offDw.IsImmediate()) {
            c.mov(rdi, ptr[rdi + (bine_offDw.U32() << 2)]);
        } else {
            if (!Compute(r10d, bine_offDw)) {
                c.pop(rdi);
                return false;
            }
            c.shl(r10d, 2);
            c.mov(rdi, ptr[rdi + r10]);
        }
        c.mov(r10, 0xFFFFFFFFFFFFULL);
        c.and_(rdi, r10);
        return true;
    }

    /// reg = a op b. `op_imm` takes an immediate, `op_mem` the other operand on the stack.
    template <typename OpImm, typename OpMem>
    bool Binary(Xbyak::Reg32 bine_reg, const IR::Inst* bine_inst, OpImm&& bine_opImm, OpMem&& bine_opMem) {
        const IR::Value bine_a = bine_inst->Arg(0);
        const IR::Value bine_b = bine_inst->Arg(1);
        if (bine_a.IsImmediate()) {
            return Compute(bine_reg, bine_b) && (bine_opImm(bine_reg, bine_a.U32()), true);
        }
        if (bine_b.IsImmediate()) {
            return Compute(bine_reg, bine_a) && (bine_opImm(bine_reg, bine_b.U32()), true);
        }
        if (!Compute(bine_reg, bine_a)) {
            return false;
        }
        c.push(bine_reg.cvt64());
        if (!Compute(bine_reg, bine_b)) {
            c.add(rsp, 8);
            return false;
        }
        bine_opMem(bine_reg, dword[rsp]);
        c.add(rsp, 8);
        return true;
    }

    /// reg = a shift b: `by_imm` shifts reg by an immediate, `by_cl` by cl.
    template <typename ByImm, typename ByCl>
    bool ShiftOp(Xbyak::Reg32 bine_reg, const IR::Inst* bine_inst, ByImm&& bine_byImm, ByCl&& bine_byCl) {
        const IR::Value bine_a = bine_inst->Arg(0);
        const IR::Value bine_b = bine_inst->Arg(1);
        if (bine_b.IsImmediate()) {
            return Compute(bine_reg, bine_a) && (bine_byImm(bine_reg, bine_b.U32()), true);
        }
        if (bine_a.IsImmediate()) {
            if (!Compute(bine_reg, bine_b)) {
                return false;
            }
            c.mov(ecx, bine_reg);
            c.mov(bine_reg, bine_a.U32());
            bine_byCl(bine_reg);
            return true;
        }
        if (!Compute(bine_reg, bine_b)) {
            return false;
        }
        c.push(bine_reg.cvt64());
        if (!Compute(bine_reg, bine_a)) {
            c.add(rsp, 8);
            return false;
        }
        c.pop(rcx);
        bine_byCl(bine_reg);
        return true;
    }

    bool BitFieldUExtract(Xbyak::Reg32 bine_reg, const IR::Inst* bine_inst) {
        const IR::Value bine_base = bine_inst->Arg(0);
        const IR::Value bine_offset = bine_inst->Arg(1);
        const IR::Value bine_count = bine_inst->Arg(2);
        if (bine_base.IsImmediate()) {
            c.mov(bine_reg, bine_base.U32());
        } else if (!Compute(bine_reg, bine_base)) {
            return false;
        }
        bool bine_onStack = false;
        if (bine_offset.IsImmediate()) {
            c.shr(bine_reg, bine_offset.U32());
        } else {
            c.push(bine_reg.cvt64());
            bine_onStack = true;
            if (!Compute(bine_reg, bine_offset)) {
                c.add(rsp, 8);
                return false;
            }
            c.mov(ecx, bine_reg);
            c.shr(dword[rsp], cl);
        }
        if (bine_count.IsImmediate()) {
            if (bine_onStack) {
                c.pop(bine_reg.cvt64());
            }
            if (bine_count.U32() < 32) {
                c.and_(bine_reg, (1U << bine_count.U32()) - 1);
            }
            return true;
        }
        if (!bine_onStack) {
            c.push(bine_reg.cvt64());
        }
        if (!Compute(bine_reg, bine_count)) {
            c.add(rsp, 8);
            return false;
        }
        c.mov(edx, 1u);
        c.mov(ecx, bine_reg);
        c.shl(edx, cl);
        c.sub(edx, 1);
        c.and_(dword[rsp], edx);
        c.pop(bine_reg.cvt64());
        return true;
    }

    /// reg = the value of `off_dw` at draw time (from user data and slots already copied).
    bool Compute(Xbyak::Reg32 bine_reg, const IR::Value& bine_offDw) {
        ASSERT(bine_reg != ecx && bine_reg != edx);
        IR::Inst* const bine_inst = bine_offDw.Inst();
        switch (bine_inst->GetOpcode()) {
        case Opcode::GetUserData:
            c.mov(bine_reg, ptr[rsi + (static_cast<u32>(bine_inst->Arg(0).ScalarReg()) << 2)]);
            return true;
        case Opcode::ReadConst:
        case Opcode::ReadConstBuffer: {
            const u16 bine_slot = FlatbufOffset(Canonical(bine_inst));
            if (bine_slot == 0) {
                return false;
            }
            c.mov(bine_reg, ptr[rsi + (bine_slot << 2)]);
            return true;
        }
        default:
            break;
        }
        if (!IsOffsetArithmetic(bine_inst->GetOpcode())) {
            LOG_ERROR(Render_Recompiler, "Unexpected instruction for offset computation, {}",
                      magic_enum::enum_name(bine_inst->GetOpcode()));
            return false;
        }
        ASSERT(!bine_inst->AreAllArgsImmediates());
        switch (bine_inst->GetOpcode()) {
        case Opcode::IAdd32:
            return Binary(bine_reg, bine_inst, [&](auto bine_r, u32 bine_imm) { c.add(bine_r, bine_imm); },
                          [&](auto bine_r, const auto& bine_m) { c.add(bine_r, bine_m); });
        case Opcode::ISub32: {
            const IR::Value bine_a = bine_inst->Arg(0);
            const IR::Value bine_b = bine_inst->Arg(1);
            if (bine_b.IsImmediate()) {
                return Compute(bine_reg, bine_a) && (c.sub(bine_reg, bine_b.U32()), true);
            }
            // a - b = -b + a
            if (bine_a.IsImmediate()) {
                return Compute(bine_reg, bine_b) && (c.neg(bine_reg), c.add(bine_reg, bine_a.U32()), true);
            }
            if (!Compute(bine_reg, bine_a)) {
                return false;
            }
            c.push(bine_reg.cvt64());
            if (!Compute(bine_reg, bine_b)) {
                c.add(rsp, 8);
                return false;
            }
            c.neg(bine_reg);
            c.add(bine_reg, dword[rsp]);
            c.add(rsp, 8);
            return true;
        }
        case Opcode::IMul32:
            return Binary(bine_reg, bine_inst, [&](auto bine_r, u32 bine_imm) { c.imul(bine_r, bine_r, bine_imm); },
                          [&](auto bine_r, const auto& bine_m) { c.imul(bine_r, bine_m); });
        case Opcode::BitwiseAnd32:
            return Binary(bine_reg, bine_inst, [&](auto bine_r, u32 bine_imm) { c.and_(bine_r, bine_imm); },
                          [&](auto bine_r, const auto& bine_m) { c.and_(bine_r, bine_m); });
        case Opcode::BitwiseOr32:
            return Binary(bine_reg, bine_inst, [&](auto bine_r, u32 bine_imm) { c.or_(bine_r, bine_imm); },
                          [&](auto bine_r, const auto& bine_m) { c.or_(bine_r, bine_m); });
        case Opcode::BitwiseXor32:
            return Binary(bine_reg, bine_inst, [&](auto bine_r, u32 bine_imm) { c.xor_(bine_r, bine_imm); },
                          [&](auto bine_r, const auto& bine_m) { c.xor_(bine_r, bine_m); });
        case Opcode::UMin32:
            return Binary(
                bine_reg, bine_inst,
                [&](auto bine_r, u32 bine_imm) {
                    c.mov(ecx, bine_imm);
                    c.cmp(bine_r, ecx);
                    c.cmova(bine_r, ecx);
                },
                [&](auto bine_r, const auto& bine_m) {
                    c.cmp(bine_r, bine_m);
                    c.cmova(bine_r, bine_m);
                });
        case Opcode::UMax32:
            return Binary(
                bine_reg, bine_inst,
                [&](auto bine_r, u32 bine_imm) {
                    c.mov(ecx, bine_imm);
                    c.cmp(bine_r, ecx);
                    c.cmovb(bine_r, ecx);
                },
                [&](auto bine_r, const auto& bine_m) {
                    c.cmp(bine_r, bine_m);
                    c.cmovb(bine_r, bine_m);
                });
        case Opcode::ShiftLeftLogical32:
            return ShiftOp(bine_reg, bine_inst, [&](auto bine_r, u32 bine_imm) { c.shl(bine_r, bine_imm); },
                           [&](auto bine_r) { c.shl(bine_r, cl); });
        case Opcode::ShiftRightLogical32:
            return ShiftOp(bine_reg, bine_inst, [&](auto bine_r, u32 bine_imm) { c.shr(bine_r, bine_imm); },
                           [&](auto bine_r) { c.shr(bine_r, cl); });
        case Opcode::BitwiseNot32:
            return Compute(bine_reg, bine_inst->Arg(0)) && (c.not_(bine_reg), true);
        case Opcode::BitFieldUExtract:
            return BitFieldUExtract(bine_reg, bine_inst);
        default:
            UNREACHABLE();
        }
    }

    Xbyak::CodeGenerator& c;
};

/// s_add_u32 s12, s2, off; s_addc_u32 s13, s3, 0; s_load_dword s16, s[12:13], 0: the pointer
/// becomes s[2:3] and the byte offset joins the read's dword offset.
void FoldPointerAdd(IR::Inst& bine_inst) {
    if (bine_inst.GetOpcode() != Opcode::ReadConst) {
        return;
    }
    IR::Inst* const bine_pointer = bine_inst.Arg(0).Inst();
    const IR::Inst* const bine_lo = bine_pointer->Arg(0).TryInst();
    const IR::Inst* const bine_hi = bine_pointer->Arg(1).TryInst();
    if (!bine_lo || !bine_hi || bine_lo->GetOpcode() != Opcode::IAdd32 || bine_hi->GetOpcode() != Opcode::IAdd32) {
        return;
    }
    IR::Value bine_base;
    IR::Value bine_byteOffset;
    if (IsConstantMemoryValue(bine_lo->Arg(0))) {
        bine_base = bine_lo->Arg(0);
        bine_byteOffset = bine_lo->Arg(1);
    } else if (IsConstantMemoryValue(bine_lo->Arg(1))) {
        bine_base = bine_lo->Arg(1);
        bine_byteOffset = bine_lo->Arg(0);
    } else {
        return;
    }
    // The high half adds the carry: select(carry, 1, 0).
    const IR::Inst* const bine_carry = bine_hi->Arg(1).TryInst();
    if (!bine_carry || bine_carry->GetOpcode() != Opcode::SelectU32 || !bine_carry->Arg(1).IsImmediate() ||
        !bine_carry->Arg(2).IsImmediate() || bine_carry->Arg(1).U32() != 1 || bine_carry->Arg(2).U32() != 0) {
        return;
    }
    bine_pointer->SetArg(0, bine_base);
    bine_pointer->SetArg(1, bine_hi->Arg(0));
    for (const auto& [user, operand] : bine_pointer->Uses()) {
        ASSERT(user->GetOpcode() == Opcode::ReadConst && operand == 0);
        IR::IREmitter bine_ir{*user->GetParent(), IR::Block::InstructionList::s_iterator_to(*user)};
        const IR::U32 bine_offset{user->Arg(1)};
        const IR::U32 bine_add = bine_byteOffset.IsImmediate()
                                ? bine_ir.Imm32(bine_byteOffset.U32() >> 2u)
                                : IR::U32{bine_ir.ShiftRightLogical(IR::U32{bine_byteOffset}, bine_ir.Imm32(2u))};
        if (bine_offset.IsImmediate() && bine_add.IsImmediate()) {
            user->SetArg(1, bine_ir.Imm32(bine_offset.U32() + bine_add.U32()));
        } else {
            user->SetArg(1, bine_ir.IAdd(bine_offset, bine_add));
        }
    }
}

using InstVector = boost::container::small_vector<IR::Inst*, 32>;

/// The reads to flatten, in reverse post order: ReadConsts and sharp-producing constant buffer
/// reads, and the other constant buffer reads their offsets are computed from.
InstVector CollectReads(IR::Program& bine_program) {
    InstVector bine_reads;
    InstVector bine_visited;
    std::queue<IR::Inst*> bine_queue;
    const auto bine_enqueue = [&](IR::Inst* bine_inst) {
        if (std::ranges::find(bine_visited, bine_inst) == bine_visited.end()) {
            bine_visited.push_back(bine_inst);
            bine_queue.push(bine_inst);
        }
    };
    for (auto bine_it = bine_program.post_order_blocks.rbegin(); bine_it != bine_program.post_order_blocks.rend();
         ++bine_it) {
        for (IR::Inst& bine_inst : **bine_it) {
            const Opcode bine_op = bine_inst.GetOpcode();
            if (bine_op != Opcode::ReadConst && bine_op != Opcode::ReadConstBuffer) {
                continue;
            }
            if (bine_op == Opcode::ReadConstBuffer && !bine_inst.Flags<IR::BufferInstInfo>().sharp_source) {
                continue;
            }
            FoldPointerAdd(bine_inst);
            bine_reads.push_back(&bine_inst);
            const IR::Value bine_offset = bine_inst.Arg(1);
            if (bine_offset.IsImmediate()) {
                continue;
            }
            bine_queue.push(bine_offset.Inst());
            while (!bine_queue.empty()) {
                IR::Inst* const bine_term = bine_queue.front();
                bine_queue.pop();
                const Opcode bine_termOp = bine_term->GetOpcode();
                if (bine_termOp == Opcode::ReadConstBuffer) {
                    if (!bine_term->Flags<IR::BufferInstInfo>().sharp_source.Value()) {
                        bine_reads.push_back(bine_term);
                        if (!bine_term->Arg(1).IsImmediate()) {
                            bine_enqueue(bine_term->Arg(1).Inst());
                        }
                    }
                    continue;
                }
                if (bine_termOp == Opcode::GetUserData || bine_termOp == Opcode::ReadConst ||
                    !IsOffsetArithmetic(bine_termOp)) {
                    continue;
                }
                for (size_t bine_arg = bine_term->NumArgs(); bine_arg--;) {
                    if (!bine_term->Arg(bine_arg).IsImmediate()) {
                        bine_enqueue(bine_term->Arg(bine_arg).Inst());
                    }
                }
            }
        }
    }
    return bine_reads;
}

} // namespace

void FlattenExtendedUserdataPass(IR::Program& bine_program) {
    WalkerCode& bine_walkers = Walkers();
    std::scoped_lock bine_lock{bine_walkers.mutex};
    WalkerBuilder bine_builder{bine_walkers.code};

    const InstVector bine_reads = CollectReads(bine_program);
    for (IR::Inst* const bine_read : bine_reads) {
        if (bine_builder.Canonical(bine_read) != bine_read) {
            continue;
        }
        const IR::Inst* const bine_pointer = bine_read->Arg(0).Inst();
        const IR::Inst* const bine_lo = bine_pointer->Arg(0).TryInst();
        if (bine_lo && bine_lo->GetOpcode() == Opcode::ReadFirstLane) {
            continue;
        }
        ASSERT_MSG(IsConstantMemoryValue(bine_pointer->Arg(0)),
                   "ReadConst base low not from constant memory");
        ASSERT_MSG(IsConstantMemoryValue(bine_pointer->Arg(1)),
                   "ReadConst base high not from constant memory");
        IR::Inst* const bine_table = bine_builder.Canonical(bine_pointer->Arg(0).Inst());
        bine_builder.pointer_reads[bine_table][bine_read->Arg(1)] = bine_read;
        if (bine_table->GetOpcode() == Opcode::GetUserData) {
            bine_builder.roots[bine_table->Arg(0).ScalarReg()] = bine_table;
        }
    }

    Info& bine_info = bine_program.info;
    if (!bine_builder.roots.empty()) {
        Xbyak::CodeGenerator& bine_c = WalkerBuffer(bine_walkers);
        bine_info.srt_info.walker_func = bine_c.getCurr<PFN_SrtWalker>();
        bine_builder.next_slot = NUM_USER_DATA_REGS;
        ASSERT(bine_builder.next_slot == bine_info.srt_info.flattened_bufsize_dw);
        for (const auto& [sgpr, root] : bine_builder.roots) {
            bine_builder.Visit(IR::Value(static_cast<u32>(sgpr)), root);
        }
        bine_c.ret();
        bine_c.ready();
        bine_walkers.published_size.store(bine_c.getSize(), std::memory_order_release);
        const auto* const bine_code = reinterpret_cast<const u8*>(bine_info.srt_info.walker_func);
        bine_info.srt_info.walker_func_size = bine_c.getCurr() - bine_code;
        if (EmulatorSettings.IsDumpShaders()) {
            DumpWalker(bine_info, bine_code, bine_info.srt_info.walker_func_size);
        }
        bine_info.srt_info.flattened_bufsize_dw = bine_builder.next_slot;
    }

    // Duplicates take the slot of their value number's first read.
    for (IR::Inst* const bine_read : bine_reads) {
        ASSERT(bine_builder.first_of.contains(bine_builder.numbering.Number(IR::Value{bine_read})));
        SetFlatbufOffset(bine_read, FlatbufOffset(bine_builder.Canonical(bine_read)));
    }
    bine_info.RefreshFlatBuf();
}

} // namespace Shader::Optimization

#else

namespace Shader {

PFN_SrtWalker RegisterWalkerCode(const u8* ptr, size_t size) {
    UNREACHABLE_MSG("RegisterWalkerCode unimplemented for target architecture.");
}

void Optimization::FlattenExtendedUserdataPass(IR::Program& program) {
    UNREACHABLE_MSG("FlattenExtendedUserdataPass unimplemented for target architecture.");
}

} // namespace Shader

#endif
