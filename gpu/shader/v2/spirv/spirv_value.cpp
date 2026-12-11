// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bbport translator v2, step 5: SPIR-V types, constants, SSA value materialization and the
// register values a program has on entry. SGPR entry values are ordinary wave-uniform loads
// from the user-data block; VGPR entry values are vertex attributes, an unresolved VINTRP input,
// or undef in a fragment program.
#include "shader/v2/spirv/spirv_builder.h"

#include <cstring>
#include <bit>
#include <algorithm>

#include "shader/v2/host.h"

namespace GcnV2::Spirv {

namespace {

[[nodiscard]] bool IsSinkLatencyTrigger(Ir::Op op) noexcept {
    switch (op) {
    case Ir::Op::ImageSample:
    case Ir::Op::ImageGather:
    case Ir::Op::ImageLoad:
    case Ir::Op::Barrier:
        return true;
    default:
        return false;
    }
}

[[nodiscard]] bool IsSafeLazyEntryConsumerOp(Ir::Op op) noexcept {
    switch (op) {
    case Ir::Op::Make64:
    case Ir::Op::IAdd:
    case Ir::Op::Lo32:
    case Ir::Op::Hi32:
    case Ir::Op::ZeroExtend:
    case Ir::Op::SignExtend:
    case Ir::Op::ScalarLoad:
    case Ir::Op::BufferLoad:
        return true;
    default:
        return false;
    }
}

} // namespace

Sirit::Id Builder::T(Basic basic) {
    const u32 key = u32(basic);
    if (const auto it = basic_types_.find(key); it != basic_types_.end()) {
        return it->second;
    }
    Sirit::Id id{};
    switch (basic) {
    case Basic::Bool:
        id = module_.TypeBool();
        break;
    case Basic::U8:
        module_.AddCapability(spv::Capability::Int8);
        id = module_.TypeUInt(8);
        break;
    case Basic::U16:
        module_.AddCapability(spv::Capability::Int16);
        id = module_.TypeUInt(16);
        break;
    case Basic::I16:
        module_.AddCapability(spv::Capability::Int16);
        id = module_.TypeSInt(16);
        break;
    case Basic::U32:
        id = module_.TypeUInt(32);
        break;
    case Basic::I32:
        id = module_.TypeSInt(32);
        break;
    case Basic::U64:
        module_.AddCapability(spv::Capability::Int64);
        id = module_.TypeUInt(64);
        break;
    case Basic::I64:
        module_.AddCapability(spv::Capability::Int64);
        id = module_.TypeSInt(64);
        break;
    case Basic::F16:
        module_.AddCapability(spv::Capability::Float16);
        id = module_.TypeFloat(16);
        break;
    case Basic::F32:
        id = module_.TypeFloat(32);
        break;
    case Basic::F64:
        module_.AddCapability(spv::Capability::Float64);
        id = module_.TypeFloat(64);
        break;
    }
    basic_types_.emplace(key, id);
    return id;
}

Sirit::Id Builder::Vec(Sirit::Id component, u32 count) {
    const u64 key = u64(component.value) | (u64(count) << 32);
    if (const auto it = vector_types_.find(key); it != vector_types_.end()) {
        return it->second;
    }
    const Sirit::Id id = module_.TypeVector(component, int(count));
    vector_types_.emplace(key, id);
    return id;
}

Sirit::Id Builder::Ptr(spv::StorageClass storage, Sirit::Id type) {
    const u64 key = u64(u32(storage)) | (u64(type.value) << 32);
    if (const auto it = pointer_types_.find(key); it != pointer_types_.end()) {
        return it->second;
    }
    const Sirit::Id id = module_.TypePointer(storage, type);
    pointer_types_.emplace(key, id);
    return id;
}

Sirit::Id Builder::TypeOf(Ir::Type type) {
    constexpr Basic kUnsignedMap[] = {
        Basic::U32, // Undefined
        Basic::Bool, // U1
        Basic::U32, // B32
        Basic::U64, // B64
        Basic::F16, // F16
        Basic::F32, // F32
        Basic::F64, // F64
    };
    const auto idx = static_cast<std::size_t>(type);
    return T(idx < std::size(kUnsignedMap) ? kUnsignedMap[idx] : Basic::U32);
}

Sirit::Id Builder::SignedTypeOf(Ir::Type type) {
    if (type == Ir::Type::B32) {
        return T(Basic::I32);
    }
    if (type == Ir::Type::B64) {
        return T(Basic::I64);
    }
    if (type == Ir::Type::F16 || type == Ir::Type::F32 || type == Ir::Type::F64) {
        return TypeOf(type);
    }
    return T(Basic::Bool);
}

Sirit::Id Builder::Undef(Sirit::Id type) {
    if (const auto it = undefs_.find(type.value); it != undefs_.end()) {
        return it->second;
    }
    const Sirit::Id id = module_.OpUndef(type);
    undefs_.emplace(type.value, id);
    spv_types_[id.value] = type;
    return id;
}

Sirit::Id Builder::ConstInt(Sirit::Id type, u64 bits) {
    const auto key = std::pair<u32, u64>{type.value, bits};
    if (const auto it = constants_.find(key); it != constants_.end()) {
        return it->second;
    }
    Sirit::Id id{};
    if (type.value == T(Basic::Bool).value) {
        id = bits != 0 ? module_.ConstantTrue(type) : module_.ConstantFalse(type);
    } else if (type.value == T(Basic::U64).value || type.value == T(Basic::I64).value ||
               type.value == T(Basic::F64).value) {
        id = module_.Constant(type, std::uint64_t(bits));
    } else {
        // A 32-bit integer, a half, or a float: the literal is the raw word.
        id = module_.Constant(type, std::uint32_t(bits));
    }
    constants_.emplace(key, id);
    spv_types_[id.value] = type;
    const_bits_.emplace(id.value,
                        std::pair<u64, u32>{type.value == T(Basic::Bool).value ? (bits != 0 ? 1 : 0)
                                                                              : bits,
                                            BasicWidth(type)});
    if (type.value == T(Basic::U32).value) {
        const_words_.emplace(id.value, u32(bits));
    }
    return id;
}

Sirit::Id Builder::ConstU32(u32 value) {
    return ConstInt(T(Basic::U32), value);
}

bool Builder::WordConstant(Sirit::Id value, u32& bits) const {
    const auto it = const_words_.find(value.value);
    if (it == const_words_.end()) {
        return false;
    }
    bits = it->second;
    return true;
}

bool Builder::ConstantOf(Sirit::Id value, u64& bits, u32& width) const {
    const auto it = const_bits_.find(value.value);
    if (it == const_bits_.end()) {
        return false;
    }
    bits = it->second.first;
    width = it->second.second;
    return true;
}

Sirit::Id Builder::AddU32(Sirit::Id left, Sirit::Id right) {
    u32 a = 0;
    u32 b = 0;
    const bool ca = WordConstant(left, a);
    const bool cb = WordConstant(right, b);
    if (ca && cb) {
        return ConstU32(a + b);
    }
    if (ca && a == 0u) {
        return AsU32(right);
    }
    if (cb && b == 0u) {
        return AsU32(left);
    }
    return NoteType(module_.OpIAdd(T(Basic::U32), AsU32(left), AsU32(right)), T(Basic::U32));
}

Sirit::Id Builder::MulU32(Sirit::Id left, Sirit::Id right) {
    u32 a = 0;
    u32 b = 0;
    const bool ca = WordConstant(left, a);
    const bool cb = WordConstant(right, b);
    if (ca && cb) {
        return ConstU32(a * b);
    }
    if ((ca && a == 0u) || (cb && b == 0u)) {
        return ConstU32(0u);
    }
    if (ca && a == 1u) {
        return AsU32(right);
    }
    if (cb && b == 1u) {
        return AsU32(left);
    }
    return NoteType(module_.OpIMul(T(Basic::U32), AsU32(left), AsU32(right)), T(Basic::U32));
}

bool Builder::UserDataSlot(u32 index, u32& slot) const {
    const u32 count = stage_interface_.user_data_reg_count;
    if (index >= count || (user_data_mask_ & (1u << index)) == 0) {
        return false;
    }
    const u32 rank = std::popcount(user_data_mask_ & ((1u << index) - 1u));
    slot = user_data_vertex_ ? count - 1u - rank : rank;
    return true;
}

Sirit::Id Builder::UserDataWord(u32 index) {
    if (custom_emitter_ != nullptr) {
        Sirit::Id custom{};
        if (custom_emitter_->TryEmitUserDataWord(*this, index, custom)) {
            return custom;
        }
    }
    u32 slot = 0;
    if (UserDataSlot(index, slot)) {
        if (table_) {
            return TableWord(4u + slot);
        }
        const Sirit::Id pointer = module_.OpAccessChain(
            Ptr(spv::StorageClass::PushConstant, T(Basic::U32)), PushData(), ConstU32(4u),
            ConstU32(slot));
        return module_.OpLoad(T(Basic::U32), pointer);
    }
    if (table_) {
        return FlatWord(index);
    }
    const Sirit::Id pointer = module_.OpAccessChain(
        Ptr(spv::StorageClass::StorageBuffer, T(Basic::U32)), UserDataVar(), ConstU32(0),
        ConstU32(index));
    return module_.OpLoad(T(Basic::U32), pointer);
}

Sirit::Id Builder::ConstU64(u64 value) {
    return ConstInt(T(Basic::U64), value);
}

Sirit::Id Builder::SpecConstantU32(u32 spec_id) {
    if (const auto it = spec_constants_.find(spec_id); it != spec_constants_.end()) {
        return it->second;
    }
    // The default is the id: Sirit merges identical OpSpecConstant words, and two ids must stay
    // two declarations. The pipeline overrides every value from the draw's color state.
    const Sirit::Id id{module_.SpecConstant(T(Basic::U32), spec_id)};
    module_.Decorate(id, spv::Decoration::SpecId, spec_id);
    spec_constants_.emplace(spec_id, id);
    spv_types_[id.value] = T(Basic::U32);
    return id;
}

Sirit::Id Builder::ConstBool(bool value) {
    return ConstInt(T(Basic::Bool), value ? 1 : 0);
}

Sirit::Id Builder::ConstF32(float value) {
    return ConstInt(T(Basic::F32), std::bit_cast<u32>(value));
}

Sirit::Id Builder::SpvTypeOf(Sirit::Id value) const {
    const auto it = spv_types_.find(value.value);
    return it == spv_types_.end() ? Sirit::Id{} : it->second;
}

Sirit::Id Builder::NoteType(Sirit::Id value, Sirit::Id type) {
    if (value.value != 0 && type.value != 0) {
        spv_types_[value.value] = type;
    }
    return value;
}

u32 Builder::BasicWidth(Sirit::Id type) const {
    for (u32 i = 0; i <= u32(Basic::F64); ++i) {
        const auto it = basic_types_.find(i);
        if (it == basic_types_.end() || it->second.value != type.value) {
            continue;
        }
        switch (Basic(i)) {
        case Basic::Bool: return 1;
        case Basic::U8: return 8;
        case Basic::U16:
        case Basic::I16:
        case Basic::F16: return 16;
        case Basic::U32:
        case Basic::I32:
        case Basic::F32: return 32;
        case Basic::U64:
        case Basic::I64:
        case Basic::F64: return 64;
        }
    }
    return 0;
}

Sirit::Id Builder::As(Sirit::Id value, Sirit::Id type) {
    const Sirit::Id from = SpvTypeOf(value);
    if (value.value == 0 || from.value == 0 || from.value == type.value) {
        return value;
    }
    u64 bits = 0;
    u32 width = 0;
    const bool constant = ConstantOf(value, bits, width);
    if (from.value == T(Basic::Bool).value) {
        // A predicate is not bit-castable to a number: materialize the 0/1 value instead.
        // The one of a float type is 1.0, not the raw word 1 (the smallest denormal).
        Sirit::Id one = ConstInt(type, 1);
        if (type.value == T(Basic::F32).value) {
            one = ConstF32(1.0f);
        } else if (type.value == T(Basic::F64).value) {
            one = ConstInt(type, std::bit_cast<u64>(1.0));
        } else if (type.value == T(Basic::F16).value) {
            one = ConstInt(type, 0x3c00u);
        }
        if (constant) {
            return bits != 0 ? one : ConstInt(type, 0);
        }
        const Sirit::Id result = module_.OpSelect(type, value, one, ConstInt(type, 0));
        spv_types_[result.value] = type;
        return result;
    }
    if (type.value == T(Basic::Bool).value) {
        if (constant) {
            return ConstBool(bits != 0);
        }
        const Sirit::Id zero = ConstInt(from, 0);
        const Sirit::Id result = module_.OpINotEqual(type, value, zero);
        spv_types_[result.value] = type;
        return result;
    }
    const u32 from_width = BasicWidth(from);
    const u32 type_width = BasicWidth(type);
    if (from_width != 0 && type_width != 0 && from_width != type_width) {
        // OpBitcast cannot change the total bit width. Refuse instead of relying on the
        // validator to reject the module: a width mismatch means the caller has the wrong IR type.
        Fail("bitcast_width", std::to_string(from_width) + "->" + std::to_string(type_width));
        return value;
    }
    if (constant && width != 0 && width == type_width) {
        // Bitcasting a constant is a constant of the target type: the mask arithmetic of a
        // narrowed EXEC folds instead of running a 64-bit OpUConvert per use.
        return ConstInt(type, bits);
    }
    // bitcast(bitcast(x)): x itself while the same label still sees its definition. Common with
    // B32 IR values whose natural SPIR-V form is a float (a varying, a texel, a select). An
    // origin defined inside a selection does not dominate the merge, hence the label epoch.
    const auto origin = bitcast_origin_.find(value.value);
    if (origin != bitcast_origin_.end() && origin->second.second == label_epoch_ &&
        SpvTypeOf(origin->second.first).value == type.value) {
        return origin->second.first;
    }
    const Sirit::Id result = module_.OpBitcast(type, value);
    spv_types_[result.value] = type;
    bitcast_origin_[result.value] = {value, label_epoch_};
    return result;
}

Sirit::Id Builder::AsU32(Sirit::Id value) {
    return As(value, T(Basic::U32));
}

Sirit::Id Builder::AsI32(Sirit::Id value) {
    return As(value, T(Basic::I32));
}

Sirit::Id Builder::AsU64(Sirit::Id value) {
    return As(value, T(Basic::U64));
}

Sirit::Id Builder::AsI64(Sirit::Id value) {
    return As(value, T(Basic::I64));
}

Sirit::Id Builder::AsF32(Sirit::Id value) {
    return As(value, T(Basic::F32));
}

Sirit::Id Builder::AsF64(Sirit::Id value) {
    return As(value, T(Basic::F64));
}

Sirit::Id Builder::AsF16(Sirit::Id value) {
    return As(value, T(Basic::F16));
}

Sirit::Id Builder::BoolToU32(Sirit::Id value) {
    if (SpvTypeOf(value).value == T(Basic::U32).value) {
        return value;
    }
    u64 bits = 0;
    u32 width = 0;
    if (ConstantOf(value, bits, width) && width == 1) {
        return ConstU32(bits != 0 ? 1 : 0);
    }
    const Sirit::Id result =
        module_.OpSelect(T(Basic::U32), value, ConstU32(1), ConstU32(0));
    spv_types_[result.value] = T(Basic::U32);
    return result;
}

Sirit::Id Builder::U32ToBool(Sirit::Id value) {
    u64 bits = 0;
    u32 width = 0;
    if (ConstantOf(value, bits, width) && width == 32) {
        return ConstBool(bits != 0);
    }
    const Sirit::Id result = module_.OpINotEqual(T(Basic::Bool), AsU32(value), ConstU32(0));
    spv_types_[result.value] = T(Basic::Bool);
    return result;
}

Sirit::Id Builder::Value(u32 id) {
    if (id == Ir::NoValue || id >= values_.size()) {
        ++forward_missing_;
        return Undef(T(Basic::U32));
    }
    if (value_ready_[id] != 0) {
        if (state_machine_ && id < sm_spill_.size() && sm_spill_[id] != 0 &&
            current_block_ != Ir::NoBlock && program_.Value(id).block != current_block_) {
            // The state machine's switch is the only predecessor of a case block, so a value
            // defined in another block is not dominated by its definition in the emitted CFG.
            const Sirit::Id type = TypeOf(program_.Value(id).type);
            return NoteType(module_.OpLoad(type, sm_spill_vars_[id]), type);
        }
        return values_[id];
    }
    if (program_.Value(id).kind == Ir::ValueKind::Entry) {
        MaterializeEntry(id);
        if (value_ready_[id] != 0) {
            return values_[id];
        }
    }
    if (custom_emitter_ != nullptr && custom_emitter_->TryEmitLazyValue(*this, id)) {
        if (value_ready_[id] != 0) {
            return values_[id];
        }
    }
    ++forward_missing_;
    if (missing_id_ == Ir::NoValue) {
        missing_id_ = id;
        const Ir::ValueInfo& info = program_.Value(id);
        missing_what_ = "phase " + phase_ + " value " + std::to_string(id) + " kind " +
                        std::to_string(u32(info.kind)) + " block " +
                        std::to_string(info.block) + " type " + Ir::TypeName(info.type) +
                        " used before definition";
    }
    return Undef(TypeOf(program_.Value(id).type));
}

Sirit::Id Builder::ValueOrUndef(u32 id) {
    return Value(id);
}

void Builder::SetValue(u32 id, Sirit::Id spv, Sirit::Id type) {
    if (id == Ir::NoValue || id >= values_.size()) {
        return;
    }
    if (stage_ != Core::ShaderStage::Compute && subgroup_size_ == 32 && live_mask_.value != 0 &&
        type.value == T(Basic::U64).value && program_.Value(id).kind != Ir::ValueKind::Phi &&
        id < wave_masks_.size() && wave_masks_[id]) {
        // Fragment helpers need EXEC bits for derivative calculations; ballot participation
        // is not guaranteed for helpers. Preserve low32 there, but scalar zero tests below
        // only wait for participating lanes. Other graphics stages use the entry live mask.
        // Phi incoming masks are already clipped; emitting ALU between OpPhi is invalid and
        // would also replace the ID that deferred phi patching must retain.
        spv = module_.OpBitwiseAnd(type, spv,
            stage_ == Core::ShaderStage::Fragment ? ConstU64(0xffffffffu) : live_mask_);
    }
    if (stage_ != Core::ShaderStage::Compute && subgroup_size_ == 32 &&
        type.value == T(Basic::U32).value && program_.Value(id).kind != Ir::ValueKind::Phi &&
        id < wave_masks_.size() && wave_masks_[id] == 4) {
        // A logical wave32 has no high mask word, including a complemented saved high word.
        spv = ConstU32(0);
    }
    values_[id] = spv;
    value_types_[id] = type;
    value_ready_[id] = 1;
    if (spv.value != 0 && type.value != 0) {
        spv_types_[spv.value] = type;
    }
    if (state_machine_ && id < sm_spill_.size() && sm_spill_[id] != 0 &&
        current_block_ != Ir::NoBlock) {
        const Ir::ValueInfo& info = program_.Value(id);
        // Phis are stored by the predecessor's terminator; every other spilled value is
        // written where the IR defines it, including values materialized by an instruction
        // without being the machine instruction's own result (SCC/EXEC of a VOPC, for one).
        if (info.kind == Ir::ValueKind::Inst && info.block == current_block_) {
            // A value may be represented in a natural SPIR-V type (a float select) while the
            // spill variable holds the IR's bit type; store the same bits as that type.
            module_.OpStore(sm_spill_vars_[id], As(spv, TypeOf(info.type)));
        }
    }
}

Sirit::Id Builder::EntryValueOfVar(u32 var, Ir::Type type) {
    if (var != Ir::NoVar) {
        for (u32 id = 0; id < program_.values.size(); ++id) {
            const Ir::ValueInfo& value = program_.values[id];
            if (value.kind == Ir::ValueKind::Entry && value.var == var) {
                return Value(id);
            }
        }
    }
    return Undef(TypeOf(type));
}

bool Builder::IsLoweredStageInst(const Ir::Inst& inst, const Ir::MemInfo& mem) const {
    return custom_emitter_ != nullptr && custom_emitter_->IsLoweredStageInst(*this, inst, mem);
}

bool Builder::EntryReachesLiveInst(u32 entry_id) const {
    if (entry_id >= program_.values.size()) {
        return true;
    }
    std::vector<u8> tainted(program_.values.size(), 0);
    tainted[entry_id] = 1;
    const auto is_tainted = [&](u32 v) noexcept { return v < tainted.size() && tainted[v] != 0; };
    const auto mark_if_live_control = [this](u32 var_id) noexcept {
        return var_id != Ir::NoVar && program_.reg_model != nullptr &&
               program_.reg_model->IsControlVar(u16(var_id));
    };
    const auto inst_consumes_tainted = [&](const Ir::Inst& inst) -> bool {
        if (inst.op == Ir::Op::Nop) {
            return false;
        }
        const auto args = program_.Args(inst);
        if (!Ir::IsMemoryOp(inst.op) || inst.imm >= program_.mem.size() ||
            !IsLoweredStageInst(inst, program_.mem[inst.imm])) {
            return std::any_of(args.begin(), args.end(), is_tainted);
        }
        // Lowered stage I/O (HS factor stores, ES/GS ring loads & stores) never
        // evaluates its elided V# resource or system-SGPR soffset via Value().
        const Ir::MemInfo& mem = program_.mem[inst.imm];
        if (mem.kind == Ir::MemKind::BufferStore) {
            if (mem.data_arg != Ir::NoArg) {
                const u32 end = std::min<u32>(mem.data_arg + mem.data_words, u32(args.size()));
                for (u32 w = mem.data_arg; w < end; ++w) {
                    if (is_tainted(args[w])) {
                        return true;
                    }
                }
            }
            return stage_ == Core::ShaderStage::TessControl && mem.address_arg != Ir::NoArg &&
                   mem.address_arg < args.size() && is_tainted(args[mem.address_arg]);
        }
        if (mem.kind == Ir::MemKind::BufferLoad && stage_ == Core::ShaderStage::Geometry) {
            const u32 varg = (mem.flags & Ir::MemIdxen) != 0   ? mem.index_arg
                             : (mem.flags & Ir::MemOffen) != 0 ? mem.address_arg
                                                               : Ir::NoArg;
            return varg != Ir::NoArg && varg < args.size() && is_tainted(args[varg]);
        }
        return false;
    };
    for (bool progress = true; progress;) {
        progress = false;
        for (const auto& block : program_.blocks) {
            if (block.branch_cond != Ir::NoValue && is_tainted(block.branch_cond)) {
                return true;
            }
            for (const auto& phi : block.phis) {
                const auto inc = program_.Incoming(phi);
                if (!std::any_of(inc.begin(), inc.end(), is_tainted)) {
                    continue;
                }
                if (mark_if_live_control(phi.var)) {
                    return true;
                }
                if (phi.result != Ir::NoValue && phi.result < tainted.size() &&
                    tainted[phi.result] == 0) {
                    tainted[phi.result] = 1;
                    progress = true;
                }
            }
            for (const auto& inst : block.insts) {
                if (!inst_consumes_tainted(inst)) {
                    continue;
                }
                if (inst.op != Ir::Op::Copy && inst.op != Ir::Op::Bitcast) {
                    return true;
                }
                if (inst.result == Ir::NoValue ||
                    mark_if_live_control(program_.Value(inst.result).var)) {
                    return true;
                }
                if (inst.result < tainted.size() && tainted[inst.result] == 0) {
                    tainted[inst.result] = 1;
                    progress = true;
                }
            }
        }
    }
    return false;
}

void Builder::MaterializeEntry(u32 id) {
    const Ir::ValueInfo& value = program_.Value(id);
    const Sirit::Id type = TypeOf(value.type);
    if (value.var == Ir::NoVar) {
        SetValue(id, Undef(type), type);
        return;
    }
    const u16 var_id = u16(value.var);
    if (program_.reg_model != nullptr && program_.reg_model->IsExecVar(var_id)) {
        if (stage_ != Core::ShaderStage::Fragment && value.type == Ir::Type::B64) {
            SetValue(id, BallotMask(ConstBool(true)), type);
            return;
        }
        SetValue(id, ConstInt(type, value.entry_bits), type);
        return;
    }
    if (program_.reg_model != nullptr &&
        (program_.reg_model->IsCondVar(var_id) || program_.reg_model->IsCarryVar(var_id) ||
         program_.reg_model->IsAuxVar(var_id))) {
        SetValue(id, ConstInt(type, value.entry_bits), type);
        return;
    }
    if (current_block_ == Ir::NoBlock && !state_machine_ && V2EnvOn("BB_V2_SINK_BDA_ADDR")) {
        bool used_by_phi_var = false;
        for (const Ir::Block& blk : program_.blocks) {
            for (const Ir::Phi& phi : blk.phis) {
                if (phi.var == value.var) {
                    used_by_phi_var = true;
                    break;
                }
            }
            if (used_by_phi_var) {
                break;
            }
        }
        if (!used_by_phi_var && !uses_.HasUses(id) && !EntryReachesLiveInst(id)) {
            SetValue(id, Undef(type), type);
            return;
        }
        u16 defer_uniform_idx = 0;
        const bool is_sys_input = std::any_of(
            stage_interface_.system_inputs.begin(), stage_interface_.system_inputs.end(),
            [&](const Core::SystemValueBinding& sys) { return sys.entry_var == value.var; });
        if (!used_by_phi_var && !is_sys_input && custom_emitter_ == nullptr &&
            value.type == Ir::Type::B32 && value.uniform && program_.reg_model != nullptr &&
            program_.reg_model->IsUniformReg(var_id, defer_uniform_idx) && uses_.Count(id) == 1u) {
            const Ir::Use& u = uses_.UsesOf(id)[0];
            if (u.kind == Ir::UseKind::Inst && u.block == 0u && !program_.blocks.empty() &&
                !IsLoopHeader(CfgOfIr(0u)) && u.index < program_.blocks[0].insts.size()) {
                const Ir::Block& entry_blk = program_.blocks[0];
                const Ir::Inst& consumer = entry_blk.insts[u.index];
                if ((consumer.flags & Ir::FlagRegionMerge) == 0 &&
                    IsSafeLazyEntryConsumerOp(consumer.op)) {
                    u32 region_depth = 0;
                    bool seen_latency = false;
                    for (u32 k = 0; k < u.index; ++k) {
                        const Ir::Op op = entry_blk.insts[k].op;
                        if (op == Ir::Op::LaneRegionBegin) {
                            ++region_depth;
                        } else if (op == Ir::Op::LaneRegionEnd && region_depth > 0) {
                            --region_depth;
                        } else if (IsSinkLatencyTrigger(op)) {
                            seen_latency = true;
                        }
                    }
                    if (region_depth == 0u && seen_latency) {
                        // Defer materialization until Builder::Value(id) reaches the sunken address
                        // construct after the high-latency texture/barrier sequence.
                        return;
                    }
                }
            }
        }
    }
    if (custom_emitter_ != nullptr) {
        Sirit::Id custom{};
        if (custom_emitter_->TryMaterializeEntryVar(*this, id, value.var, value.type, custom)) {
            SetValue(id, custom, type);
            return;
        }
    }
    for (const Core::SystemValueBinding& sys : stage_interface_.system_inputs) {
        if (sys.entry_var != value.var) {
            continue;
        }
        if (value.type != Ir::Type::B32) {
            SetValue(id, Undef(type), type);
            return;
        }
        if (!sys.enabled) {
            SetValue(id, ConstU32(0u), type);
            return;
        }
        const auto emit_shifted_vertex_index = [&](spv::BuiltIn raw_idx, spv::BuiltIn base_idx,
                                                   bool subtract_base) {
            const Sirit::Id raw = VertexBuiltin(raw_idx);
            return subtract_base ? module_.OpISub(type, raw, VertexBuiltin(base_idx)) : raw;
        };
        switch (sys.kind) {
        case Core::SystemValueKind::WorkgroupId:
            SetValue(id, ComputeBuiltin(spv::BuiltIn::WorkgroupId, sys.component), type);
            return;
        case Core::SystemValueKind::LocalInvocationId:
            SetValue(id, ComputeBuiltin(spv::BuiltIn::LocalInvocationId, sys.component), type);
            return;
        case Core::SystemValueKind::BaseVertex:
            SetValue(id, VertexBuiltin(spv::BuiltIn::BaseVertex), type);
            return;
        case Core::SystemValueKind::BaseInstance:
            SetValue(id, VertexBuiltin(spv::BuiltIn::BaseInstance), type);
            return;
        case Core::SystemValueKind::VertexId:
            SetValue(id,
                     emit_shifted_vertex_index(spv::BuiltIn::VertexIndex, spv::BuiltIn::BaseVertex,
                                               stage_interface_.subtract_base_vertex),
                     type);
            return;
        case Core::SystemValueKind::InstanceId:
            SetValue(id,
                     emit_shifted_vertex_index(spv::BuiltIn::InstanceIndex,
                                               spv::BuiltIn::BaseInstance,
                                               stage_interface_.subtract_base_instance),
                     type);
            return;
        case Core::SystemValueKind::FragCoord:
            if (sys.component == 3) {
                const Sirit::Id inv_w = NoteType(
                    module_.OpFDiv(T(Basic::F32), ConstF32(1.0f), FragCoordComponent(3)),
                    T(Basic::F32));
                SetValue(id, AsU32(inv_w), type);
            } else {
                SetValue(id, AsU32(FragCoordComponent(sys.component)), type);
            }
            return;
        case Core::SystemValueKind::FrontFacing: {
            const Sirit::Id front = module_.OpLoad(
                T(Basic::Bool), FragmentBuiltin(spv::BuiltIn::FrontFacing, T(Basic::Bool)));
            const Sirit::Id selected =
                stage_interface_.front_face_all_bits
                    ? module_.OpSelect(T(Basic::U32), front, ConstU32(1u), ConstU32(0u))
                    : AsU32(NoteType(
                          module_.OpSelect(T(Basic::F32), front, ConstF32(1.0f), ConstF32(-1.0f)),
                          T(Basic::F32)));
            SetValue(id, selected, type);
            return;
        }
        case Core::SystemValueKind::Ancillary: {
            const Sirit::Id sample = module_.OpLoad(
                T(Basic::U32), FragmentBuiltin(spv::BuiltIn::SampleId, T(Basic::U32)));
            const Sirit::Id layer = module_.OpLoad(
                T(Basic::U32), FragmentBuiltin(spv::BuiltIn::Layer, T(Basic::U32)));
            const Sirit::Id sample_bits = module_.OpShiftLeftLogical(
                T(Basic::U32), module_.OpBitwiseAnd(T(Basic::U32), sample, ConstU32(0xFu)),
                ConstU32(8u));
            const Sirit::Id layer_bits = module_.OpShiftLeftLogical(
                T(Basic::U32), module_.OpBitwiseAnd(T(Basic::U32), layer, ConstU32(0x7FFu)),
                ConstU32(16u));
            SetValue(id, module_.OpBitwiseOr(T(Basic::U32), sample_bits, layer_bits), type);
            return;
        }
        case Core::SystemValueKind::SampleMask: {
            const Sirit::Id t_u32 = T(Basic::U32);
            const u32 active_samples = std::clamp<u32>(stage_interface_.num_samples, 1u, 16u);
            Sirit::Id coverage = ConstU32(1u);
            if (active_samples > 1u) {
                const Sirit::Id mask_var = FragmentBuiltin(
                    spv::BuiltIn::SampleMask, module_.TypeArray(t_u32, ConstU32(1u)));
                const Sirit::Id raw_mask = module_.OpLoad(
                    t_u32,
                    module_.OpAccessChain(Ptr(spv::StorageClass::Input, t_u32), mask_var,
                                          ConstU32(0u)));
                coverage = module_.OpBitwiseAnd(t_u32, raw_mask,
                                                ConstU32((1u << active_samples) - 1u));
            }
            const Sirit::Id helper_flag = module_.OpLoad(
                T(Basic::Bool), FragmentBuiltin(spv::BuiltIn::HelperInvocation, T(Basic::Bool)));
            SetValue(id, module_.OpSelect(t_u32, helper_flag, ConstU32(0u), coverage), type);
            return;
        }
        case Core::SystemValueKind::PrimitiveId:
            SetValue(id, module_.OpLoad(T(Basic::U32), TessPrimitiveIdVar()), type);
            return;
        case Core::SystemValueKind::InvocationId: {
            const Sirit::Id t_u32 = T(Basic::U32);
            const Sirit::Id inv = module_.OpLoad(t_u32, TessInvocationIdVar());
            SetValue(id, module_.OpShiftLeftLogical(t_u32, inv, ConstU32(8u)), type);
            return;
        }
        case Core::SystemValueKind::TessCoord: {
            const Sirit::Id elem_ptr = module_.OpAccessChain(
                Ptr(spv::StorageClass::Input, T(Basic::F32)), TessCoordVar(), ConstU32(sys.component));
            const Sirit::Id coord_f = module_.OpLoad(T(Basic::F32), elem_ptr);
            SetValue(id, module_.OpBitcast(T(Basic::U32), coord_f), type);
            return;
        }
        default:
            break;
        }
    }
    u16 uniform_idx = 0;
    if (program_.reg_model != nullptr && program_.reg_model->IsUniformReg(var_id, uniform_idx)) {
        if (value.type != Ir::Type::B32) {
            SetValue(id, Undef(type), type);
            return;
        }
        if (stage_ == Core::ShaderStage::Compute &&
            uniform_idx >= stage_interface_.user_data_reg_count) {
            SetValue(id, Undef(type), type);
            return;
        }
        SetValue(id, UserDataWord(uniform_idx), type);
        return;
    }
    u16 lane_idx = 0;
    if (program_.reg_model != nullptr && program_.reg_model->IsLaneReg(var_id, lane_idx)) {
        if (value.type != Ir::Type::B32) {
            SetValue(id, Undef(type), type);
            return;
        }
        if (stage_ == Core::ShaderStage::Compute) {
            SetValue(id,
                     lane_idx < 3 ? ComputeBuiltin(spv::BuiltIn::LocalInvocationId, lane_idx)
                                  : Undef(type),
                     type);
            return;
        }
        if (stage_ == Core::ShaderStage::Vertex) {
            SetValue(id, VertexInputValue(lane_idx), type);
            return;
        }
        if (stage_ == Core::ShaderStage::Fragment) {
            SetValue(id, FragmentInputValue(lane_idx), type);
            return;
        }
        SetValue(id, Undef(type), type);
        return;
    }
    SetValue(id, Undef(type), type);
}

Sirit::Id Builder::VertexInputValue(u32 lane_idx) {
    // Attributes declared in StageInterfaceDesc match via their component_entry_vars (in reverse
    // order so later fetch declarations override earlier prologue registers).
    if (!stage_interface_.inputs.empty()) {
        for (auto it = stage_interface_.inputs.rbegin(); it != stage_interface_.inputs.rend();
             ++it) {
            for (u32 comp = 0; comp < 4; ++comp) {
                const u32 evar = it->component_entry_vars[comp];
                u16 ev_lane = 0;
                if (evar == Ir::NoVar || program_.reg_model == nullptr ||
                    !program_.reg_model->IsLaneReg(u16(evar), ev_lane) || ev_lane != lane_idx) {
                    continue;
                }
                const Core::ComponentSwizzle sel = it->swizzle[comp];
                if (sel == Core::ComponentSwizzle::Zero) {
                    return ConstU32(0u);
                }
                if (sel == Core::ComponentSwizzle::One) {
                    return ConstU32(0x3F800000u);
                }
                const u32 u_sel = u32(sel);
                if (u_sel < u32(Core::ComponentSwizzle::Red)) {
                    return ConstU32(0u);
                }
                return AsU32(
                    VertexAttributeComponent(*it, u_sel - u32(Core::ComponentSwizzle::Red)));
            }
        }
        return Undef(T(Basic::U32));
    }
    // Synthetic vertex module without explicit StageInterfaceDesc::inputs: generic vec4 attributes.
    const Sirit::Id input = VertexInputVar(lane_idx);
    const Sirit::Id pointer = module_.OpAccessChain(Ptr(spv::StorageClass::Input, T(Basic::F32)),
                                                    input, ConstU32(lane_idx & 3));
    const Sirit::Id component = module_.OpLoad(T(Basic::F32), pointer);
    return NoteType(module_.OpBitcast(T(Basic::U32), component), T(Basic::U32));
}

Sirit::Id Builder::FragmentInputValue(u32 lane_idx) {
    if (!stage_interface_.inputs.empty() && program_.reg_model != nullptr) {
        for (auto it = stage_interface_.inputs.rbegin(); it != stage_interface_.inputs.rend();
             ++it) {
            for (u32 comp = 0; comp < 4; ++comp) {
                const u32 evar = it->component_entry_vars[comp];
                u16 ev_lane = 0;
                if (evar == Ir::NoVar || !program_.reg_model->IsLaneReg(u16(evar), ev_lane) ||
                    ev_lane != lane_idx) {
                    continue;
                }
                const InterpPrimary primary =
                    (it->is_flat || it->interp_mode == Core::InterpMode::Flat)
                        ? InterpPrimary::Flat
                    : it->interp_mode == Core::InterpMode::NoPerspective
                        ? InterpPrimary::NoPerspective
                        : InterpPrimary::Smooth;
                const InterpAux aux =
                    it->interp_loc == Core::InterpLocation::Centroid ? InterpAux::Centroid
                    : it->interp_loc == Core::InterpLocation::Sample ? InterpAux::Sample
                                                                     : InterpAux::None;
                const Sirit::Id var = InterpInputVar(it->location, primary, aux);
                if (var.value == 0) {
                    return Undef(T(Basic::U32));
                }
                const Sirit::Id vec = module_.OpLoad(Vec(T(Basic::F32), 4), var);
                const Sirit::Id cval = module_.OpCompositeExtract(T(Basic::F32), vec, comp);
                return NoteType(module_.OpBitcast(T(Basic::U32), cval), T(Basic::U32));
            }
        }
    }
    return Undef(T(Basic::U32));
}

} // namespace GcnV2::Spirv
