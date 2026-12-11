// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "shader/v2/plan/motion_plan.h"

#include <algorithm>
#include <array>
#include <limits>
#include <vector>

namespace GcnV2::Plan {

namespace {

using Core::NoResourceSlot;
using Core::ResourceBindingDesc;
using Core::ResourceKind;
using Ir::MemKind;
using Ir::Op;
using Ir::ValueKind;

constexpr u32 NoDistance = std::numeric_limits<u32>::max();

/// Constant bits behind a value (a bare Const, the halves of a Make64, or a copy of one).
bool ConstBits(const Ir::Program& program, u32 value, u64& bits, u32 depth = 0) {
    if (depth > 16 || value == Ir::NoValue || value >= program.values.size()) {
        return false;
    }
    const Ir::ValueInfo& info = program.Value(value);
    if (info.kind != ValueKind::Inst || info.block == Ir::NoBlock) {
        return false;
    }
    const Ir::Inst& inst = program.blocks[info.block].insts[info.index];
    const auto args = program.Args(inst);
    switch (inst.op) {
    case Op::Const:
        bits = inst.imm;
        return true;
    case Op::Copy:
    case Op::Bitcast:
        return !args.empty() && ConstBits(program, args[0], bits, depth + 1);
    case Op::Lo32: {
        u64 wide = 0;
        if (!args.empty() && ConstBits(program, args[0], wide, depth + 1)) {
            bits = u32(wide);
            return true;
        }
        return false;
    }
    case Op::Hi32: {
        u64 wide = 0;
        if (!args.empty() && ConstBits(program, args[0], wide, depth + 1)) {
            bits = wide >> 32;
            return true;
        }
        return false;
    }
    case Op::Bfe: {
        // V_MUL_U32_U24 and friends take the low 24 bits of both operands: a record stride
        // multiplied through them is still a constant.
        u64 source = 0, offset = 0, width = 0;
        if (args.size() == 3 && (inst.flags & Ir::FlagSigned) == 0 &&
            ConstBits(program, args[0], source, depth + 1) &&
            ConstBits(program, args[1], offset, depth + 1) &&
            ConstBits(program, args[2], width, depth + 1) && offset < 32 && width <= 32) {
            bits = width == 0 ? 0 : (u32(source) >> offset) & u32(0xFFFFFFFFull >> (32 - width));
            return true;
        }
        return false;
    }
    case Op::Make64: {
        u64 lo = 0;
        u64 hi = 0;
        if (args.size() == 2 && ConstBits(program, args[0], lo, depth + 1) &&
            ConstBits(program, args[1], hi, depth + 1)) {
            bits = lo | (hi << 32);
            return true;
        }
        return false;
    }
    default:
        return false;
    }
}

bool ConstU32(const Ir::Program& program, u32 value, u32& bits) {
    u64 wide = 0;
    if (!ConstBits(program, value, wide)) {
        return false;
    }
    bits = u32(wide);
    return true;
}

/// The instruction that produced `value` (a phi has no Inst and is walked by its incomings).
const Ir::Inst* Producer(const Ir::Program& program, u32 value) {
    if (value == Ir::NoValue || value >= program.values.size()) {
        return nullptr;
    }
    const Ir::ValueInfo& info = program.Value(value);
    if (info.kind != ValueKind::Inst || info.block == Ir::NoBlock ||
        info.index >= program.blocks[info.block].insts.size()) {
        return nullptr;
    }
    return &program.blocks[info.block].insts[info.index];
}

const Ir::Phi* PhiOf(const Ir::Program& program, u32 value) {
    if (value == Ir::NoValue || value >= program.values.size()) {
        return nullptr;
    }
    const Ir::ValueInfo& info = program.Value(value);
    if (info.kind != ValueKind::Phi || info.block == Ir::NoBlock) {
        return nullptr;
    }
    for (const Ir::Phi& phi : program.blocks[info.block].phis) {
        if (phi.result == value) {
            return &phi;
        }
    }
    return nullptr;
}

/// The backward distance of every value from the POS0 export data. A memory result's distance
/// is the BFS edge count; a matrix block's distance is the closest of its words, so the matrix
/// applied last (closest to POS0) wins over the model/bone matrices applied before it.
std::vector<u32> PositionDistances(const Ir::Program& program, u32 pos0_export_target) {
    std::vector<u32> distance(program.values.size(), NoDistance);
    std::vector<u32> queue;
    for (const Ir::Block& block : program.blocks) {
        for (const Ir::Inst& inst : block.insts) {
            if (!Ir::IsMemoryOp(inst.op) || inst.imm >= program.mem.size()) {
                continue;
            }
            const Ir::MemInfo& mem = program.mem[inst.imm];
            if (mem.kind != MemKind::Export || mem.exp_target != pos0_export_target ||
                mem.exp_en == 0) {
                continue;
            }
            const auto args = program.Args(inst);
            for (u32 i = 0; i < mem.data_words; ++i) {
                const u32 arg = mem.data_arg + i;
                if (arg < args.size() && args[arg] != Ir::NoValue) {
                    const u32 value = args[arg];
                    if (distance[value] != 0) {
                        distance[value] = 0;
                        queue.push_back(value);
                    }
                }
            }
        }
    }
    for (size_t head = 0; head < queue.size(); ++head) {
        const u32 value = queue[head];
        const u32 next = distance[value] + 1;
        const auto push = [&](u32 arg) {
            if (arg != Ir::NoValue && arg < distance.size() && next < distance[arg]) {
                distance[arg] = next;
                queue.push_back(arg);
            }
        };
        if (const Ir::Inst* inst = Producer(program, value)) {
            for (const u32 arg : program.Args(*inst)) {
                push(arg);
            }
        } else if (const Ir::Phi* phi = PhiOf(program, value)) {
            for (const u32 incoming : program.Incoming(*phi)) {
                push(incoming);
            }
        }
    }
    return distance;
}

enum class IndexOrigin : u8 { None, Instance, Vertex, Attribute, Uniform, Unknown };

struct IndexTrace {
    IndexOrigin origin = IndexOrigin::None;
    u32 stride = 0; ///< a 48/64 byte stride the expression multiplies by
    u32 scale = 1;  ///< cumulative integer factor for nested IMul/Shl addressing
};

IndexOrigin EntryOriginFromInterface(const Core::StageInterfaceDesc* iface, u32 var) {
    if (iface == nullptr) {
        return IndexOrigin::None;
    }
    for (const auto& sys : iface->system_inputs) {
        if (!sys.enabled || sys.entry_var != var) {
            continue;
        }
        if (sys.kind == Core::SystemValueKind::InstanceId ||
            sys.kind == Core::SystemValueKind::BaseInstance) {
            return IndexOrigin::Instance;
        }
        if (sys.kind == Core::SystemValueKind::VertexId ||
            sys.kind == Core::SystemValueKind::BaseVertex) {
            return IndexOrigin::Vertex;
        }
    }
    for (const auto& attr : iface->inputs) {
        for (const u32 cv : attr.component_entry_vars) {
            if (cv != 0xFFFFFFFFu && cv == var) {
                return IndexOrigin::Attribute;
            }
        }
        if (attr.entry_var != 0xFFFFFFFFu && var >= attr.entry_var && var < attr.entry_var + 4u) {
            return IndexOrigin::Attribute;
        }
    }
    return IndexOrigin::None;
}

IndexTrace TraceIndexImpl(const Ir::Program& program, const Core::StageInterfaceDesc* iface,
                          u32 value, u32 depth) {
    if (depth > 12 || value == Ir::NoValue || value >= program.values.size()) {
        return {};
    }
    const Ir::ValueInfo& info = program.Value(value);
    if (info.kind == ValueKind::Entry) {
        if (info.var == Ir::NoVar) {
            return {};
        }
        if (const IndexOrigin explicit_origin = EntryOriginFromInterface(iface, info.var);
            explicit_origin != IndexOrigin::None) {
            return {explicit_origin, 0, 1};
        }
        if (program.VarUniform(info.var)) {
            return {IndexOrigin::Uniform, 0, 1};
        }
        if (iface != nullptr && (!iface->inputs.empty() || !iface->system_inputs.empty())) {
            return {IndexOrigin::Unknown, 0, 1};
        }
        const Ir::RegBankDesc* bank =
            program.reg_model != nullptr ? program.reg_model->FindBank(u16(info.var)) : nullptr;
        if (bank == nullptr || bank->is_uniform) {
            return {};
        }
        const u16 vindex = u16(info.var - bank->base_var);
        if (vindex == 1 || vindex == 2 || vindex == 3) {
            return {IndexOrigin::Instance, 0, 1};
        }
        if (vindex == 0) {
            return {IndexOrigin::Vertex, 0, 1};
        }
        // Fallback for legacy frontends omitting explicit StageInterfaceDesc: vector registers
        // above 3 hold vertex attributes.
        return {IndexOrigin::Attribute, 0, 1};
    }
    if (info.kind == ValueKind::Phi) {
        const Ir::Phi* phi = PhiOf(program, value);
        if (phi == nullptr) {
            return {};
        }
        IndexTrace first;
        for (const u32 incoming : program.Incoming(*phi)) {
            if (incoming == Ir::NoValue) {
                continue;
            }
            const IndexTrace trace = TraceIndexImpl(program, iface, incoming, depth + 1);
            if (trace.origin == IndexOrigin::None) {
                continue;
            }
            if (first.origin == IndexOrigin::None) {
                first = trace;
            } else if (first.origin != trace.origin) {
                return {IndexOrigin::Unknown, std::max(first.stride, trace.stride), first.scale};
            }
            first.stride = std::max(first.stride, trace.stride);
        }
        return first;
    }
    if (info.kind != ValueKind::Inst || info.block == Ir::NoBlock) {
        return {};
    }
    const Ir::Inst& inst = program.blocks[info.block].insts[info.index];
    const auto args = program.Args(inst);
    switch (inst.op) {
    case Op::Copy:
    case Op::Bitcast:
    case Op::Lo32:
    case Op::ZeroExtend:
    case Op::SignExtend:
    case Op::Bfe:
    case Op::Bfi:
    case Op::And:
    case Op::CvtFToU:
    case Op::CvtFToI:
        return args.empty() ? IndexTrace{} : TraceIndexImpl(program, iface, args[0], depth + 1);
    case Op::Make64: {
        IndexTrace trace;
        for (const u32 arg : args) {
            const IndexTrace part = TraceIndexImpl(program, iface, arg, depth + 1);
            if (part.origin != IndexOrigin::None) {
                trace = part;
            }
        }
        return trace;
    }
    case Op::IMul: {
        if (args.size() != 2) {
            return {};
        }
        u32 constant = 0;
        u32 other = Ir::NoValue;
        if (ConstU32(program, args[0], constant)) {
            other = args[1];
        } else if (ConstU32(program, args[1], constant)) {
            other = args[0];
        } else {
            return {IndexOrigin::Unknown, 0, 1};
        }
        IndexTrace trace = TraceIndexImpl(program, iface, other, depth + 1);
        trace.scale *= constant;
        // A palette read through a 16-byte-stride V# or vec4 UBO array multiplies the index by
        // the rows of a matrix (3 or 4) instead of by its byte size.
        if (trace.scale == 48 || trace.scale == 64) {
            trace.stride = trace.scale;
        } else if (constant == 48 || constant == 64) {
            trace.stride = constant;
        } else if (constant == 3 || constant == 4) {
            trace.stride = constant * 16;
        }
        return trace;
    }
    case Op::Shl: {
        if (args.size() != 2) {
            return {};
        }
        u32 shift = 0;
        if (!ConstU32(program, args[1], shift)) {
            return {IndexOrigin::Unknown, 0, 1};
        }
        IndexTrace trace = TraceIndexImpl(program, iface, args[0], depth + 1);
        if (shift < 16) {
            trace.scale <<= shift;
        }
        if (trace.scale == 48 || trace.scale == 64) {
            trace.stride = trace.scale;
        } else if (shift == 6) {
            trace.stride = 64;
        }
        return trace;
    }
    case Op::IAdd:
    case Op::ISub: {
        IndexTrace trace;
        for (const u32 arg : args) {
            trace = TraceIndexImpl(program, iface, arg, depth + 1);
            if (trace.origin == IndexOrigin::Instance || trace.origin == IndexOrigin::Attribute ||
                trace.origin == IndexOrigin::Vertex) {
                return trace;
            }
        }
        return trace;
    }
    default:
        return {IndexOrigin::Unknown, 0, 1};
    }
}

IndexTrace TraceIndex(const Ir::Program& program, const Core::StageInterfaceDesc* iface,
                      u32 value) {
    return TraceIndexImpl(program, iface, value, 0);
}

struct WordSite {
    u32 slot = NoResourceSlot;
    u32 offset = 0; ///< byte offset in the buffer/table
    u32 distance = NoDistance;
    bool constant = false; ///< a table read (S_LOAD through a user-data pointer)
    const Ir::Inst* inst = nullptr;
};

struct MatrixBlock {
    u32 slot = NoResourceSlot;
    u32 offset = 0;
    u32 rows = 0; ///< 3 (3x4) or 4 (4x4)
    u32 distance = NoDistance;
    u32 max_distance = NoDistance;
    bool constant = false;

    [[nodiscard]] u32 bytes() const noexcept {
        return rows * 16;
    }
};

bool Overlaps(const MatrixBlock& block, u32 slot, u32 offset, u32 bytes) {
    return block.slot == slot && offset < block.offset + block.bytes() &&
           block.offset < offset + bytes;
}

u32 StrideOf(std::span<const ResourceBindingDesc> resources, u32 slot) {
    if (slot == NoResourceSlot || slot >= resources.size()) {
        return 0;
    }
    return resources[slot].buffer_stride;
}

} // namespace

const char* CameraLayoutName(CameraLayout layout) noexcept {
    switch (layout) {
    case CameraLayout::None:
        return "none";
    case CameraLayout::View3x4Projection4x4:
        return "view3x4+proj4x4";
    case CameraLayout::ViewProjection4x4:
        return "viewproj4x4";
    }
    return "?";
}

MotionPlan AnalyzeMotionPlan(const Ir::Program& program,
                             std::span<const Core::ResourceBindingDesc> resources,
                             std::span<const u32> node_slots, u32 pos0_export_target,
                             const Core::StageInterfaceDesc* stage_interface) {
    // Every member has a default member initializer; the struct's padding bytes (after
    // camera_layout and has_instance_matrix) are zeroed when the module is serialized.
    MotionPlan motion;
    const std::vector<u32> distance = PositionDistances(program, pos0_export_target);
    if (std::ranges::find_if(distance, [](u32 d) { return d != NoDistance; }) == distance.end()) {
        return motion; // no POS0 export: nothing to analyse
    }

    std::vector<WordSite> words;
    struct IndexedSite {
        const Ir::Inst* inst = nullptr;
        const Ir::MemInfo* mem = nullptr;
        u32 slot = NoResourceSlot;
        IndexTrace index;
        u32 distance = NoDistance;
    };
    std::vector<IndexedSite> indexed;
    bool opaque_on_path = false;

    for (const Ir::Block& block : program.blocks) {
        for (const Ir::Inst& inst : block.insts) {
            if (inst.result == Ir::NoValue || inst.result >= distance.size() ||
                distance[inst.result] == NoDistance) {
                continue;
            }
            if (inst.op == Op::Opaque) {
                opaque_on_path = true;
                continue;
            }
            if (!Ir::IsMemoryOp(inst.op) || inst.imm >= program.mem.size()) {
                continue;
            }
            const Ir::MemInfo& mem = program.mem[inst.imm];
            if (mem.kind != MemKind::BufferLoad && mem.kind != MemKind::ScalarLoad) {
                continue;
            }
            if ((mem.access & Ir::MemRead) == 0) {
                continue;
            }
            const u32 slot = inst.imm < node_slots.size() ? node_slots[inst.imm] : NoResourceSlot;
            if (slot == NoResourceSlot || slot >= resources.size()) {
                continue;
            }
            const ResourceBindingDesc& resource = resources[slot];
            if (resource.kind != ResourceKind::Buffer && resource.kind != ResourceKind::Constant) {
                continue;
            }
            const bool constant = resource.kind == ResourceKind::Constant;
            const auto args = program.Args(inst);
            // An indexed access is a palette/instance lookup, not a matrix row at a fixed
            // offset. It is classified below; the fixed matrix coverage ignores it. A dynamic
            // scalar offset without an index cannot be classified and is left out.
            if ((mem.flags & (Ir::MemIdxen | Ir::MemOffen | Ir::MemAddr64)) != 0) {
                IndexedSite site{&inst, &mem, slot, {}, distance[inst.result]};
                if ((mem.flags & Ir::MemIdxen) != 0 && mem.index_arg != Ir::NoArg &&
                    mem.index_arg < args.size()) {
                    site.index = TraceIndex(program, stage_interface, args[mem.index_arg]);
                } else if ((mem.flags & Ir::MemOffen) != 0 && mem.address_arg != Ir::NoArg &&
                           mem.address_arg < args.size()) {
                    site.index = TraceIndex(program, stage_interface, args[mem.address_arg]);
                }
                indexed.push_back(site);
                continue;
            }
            u64 offset = mem.offset;
            bool foldable = true;
            const auto add = [&](u8 arg_index) {
                if (arg_index == Ir::NoArg || arg_index >= args.size()) {
                    return;
                }
                u64 value = 0;
                if (!ConstBits(program, args[arg_index], value)) {
                    foldable = false;
                    return;
                }
                offset += value;
            };
            add(mem.offset_arg);
            add(mem.soffset_arg);
            if (!foldable || offset > 0xFFFFFFFFull) {
                continue;
            }
            const u32 word_offset = u32(offset) + u32(mem.word) * 4u;
            words.push_back(WordSite{slot, word_offset, distance[inst.result], constant, &inst});
        }
    }

    // Fixed-offset matrix coverage per resource: 16 byte rows. A 4x4 needs 16 read dwords, a
    // 3x4 needs 12. The window start must be 16-byte aligned so a matrix is not invented from
    // an unaligned run of constants.
    struct SlotWords {
        u32 slot = NoResourceSlot;
        bool constant = false;
        std::vector<u32> offsets;
        std::vector<u32> distances;
    };
    std::vector<SlotWords> slots;
    for (const WordSite& word : words) {
        auto it = std::ranges::find_if(
            slots, [&](const SlotWords& s) { return s.slot == word.slot && s.constant == word.constant; });
        if (it == slots.end()) {
            slots.push_back(SlotWords{word.slot, word.constant, {}, {}});
            it = slots.end() - 1;
        }
        it->offsets.push_back(word.offset);
        it->distances.push_back(word.distance);
    }
    std::vector<MatrixBlock> blocks;
    std::vector<MatrixBlock> sparse; // 64-byte windows with fewer than 16 read dwords
    for (SlotWords& slot : slots) {
        std::vector<std::pair<u32, u32>> pairs;
        pairs.reserve(slot.offsets.size());
        for (size_t i = 0; i < slot.offsets.size(); ++i) {
            pairs.emplace_back(slot.offsets[i], slot.distances[i]);
        }
        std::ranges::sort(pairs);
        for (size_t i = 0; i < pairs.size(); ++i) {
            slot.offsets[i] = pairs[i].first;
            slot.distances[i] = pairs[i].second;
        }
        const auto covered = [&](u32 byte) {
            return std::ranges::binary_search(slot.offsets, byte);
        };
        const auto distance_at = [&](u32 byte) {
            u32 best = NoDistance;
            for (u32 i = 0; i < slot.offsets.size(); ++i) {
                if (slot.offsets[i] == byte) {
                    best = std::min(best, slot.distances[i]);
                }
            }
            return best;
        };
        // Dense blocks.
        for (u32 rows : {4u, 3u}) {
            for (const u32 start : slot.offsets) {
                if (start % 16 != 0 || !covered(start)) {
                    continue;
                }
                bool complete = true;
                u32 dist = NoDistance;
                u32 max_dist = 0;
                for (u32 row = 0; row < rows && complete; ++row) {
                    for (u32 dword = 0; dword < 4; ++dword) {
                        const u32 byte = start + row * 16 + dword * 4;
                        if (!covered(byte)) {
                            complete = false;
                            break;
                        }
                        const u32 d = distance_at(byte);
                        dist = std::min(dist, d);
                        max_dist = std::max(max_dist, d);
                    }
                }
                if (!complete) {
                    continue;
                }
                const bool duplicate = std::ranges::any_of(blocks, [&](const MatrixBlock& b) {
                    return b.slot == slot.slot && b.offset == start && b.rows == rows;
                });
                if (!duplicate) {
                    blocks.push_back(
                        MatrixBlock{slot.slot, start, rows, dist, max_dist, slot.constant});
                }
            }
        }
        // Sparse 64-byte windows: the projection of a 3x4 view is often read as a few elements
        // (Bloodborne reads the four non-trivial ones), so a full 4x4 coverage is not required.
        std::vector<u32> bases;
        for (const u32 byte : slot.offsets) {
            const u32 base = byte & ~63u;
            if (std::ranges::find(bases, base) == bases.end()) {
                bases.push_back(base);
            }
        }
        for (const u32 base : bases) {
            u32 count = 0;
            u32 dist = NoDistance;
            for (const u32 byte : slot.offsets) {
                if (byte >= base && byte < base + 64) {
                    ++count;
                    dist = std::min(dist, distance_at(byte));
                }
            }
            if (count >= 3) {
                sparse.push_back(MatrixBlock{slot.slot, base, 4, dist, dist, slot.constant});
            }
        }
    }

    const auto better_block = [](const MatrixBlock& a, const MatrixBlock& b) {
        if (a.max_distance != b.max_distance) {
            return a.max_distance < b.max_distance;
        }
        if (a.distance != b.distance) {
            return a.distance < b.distance;
        }
        const bool a_aligned = (a.offset % a.bytes()) == 0;
        const bool b_aligned = (b.offset % b.bytes()) == 0;
        if (a_aligned != b_aligned) {
            return a_aligned;
        }
        return a.offset < b.offset;
    };
    const auto best_of = [&](const std::vector<MatrixBlock>& list, u32 rows) {
        const MatrixBlock* best = nullptr;
        for (const MatrixBlock& block : list) {
            if (block.rows != rows) {
                continue;
            }
            if (best == nullptr || better_block(block, *best)) {
                best = &block;
            }
        }
        return best;
    };
    const MatrixBlock* best3 = nullptr;
    for (const MatrixBlock& block : blocks) {
        if (block.rows != 3) {
            continue;
        }
        // A 3x4 window inside a dense 4x4 is the same matrix read, not a separate view: the
        // larger reading wins (the instance world matrix is the common 4x4 in the POS0 path).
        if (std::ranges::any_of(blocks, [&](const MatrixBlock& other) {
                return other.rows == 4 && other.slot == block.slot &&
                       other.constant == block.constant &&
                       Overlaps(other, block.slot, block.offset, 48);
            })) {
            continue;
        }
        if (best3 == nullptr || block.distance < best3->distance) {
            best3 = &block;
        }
    }
    const MatrixBlock* best4 = best_of(blocks, 4);
    const MatrixBlock* projection = nullptr;
    if (best3 != nullptr) {
        // The projection is a sparse/dense 4x4 window closer to POS0 than the view (or at the
        // same distance) and outside the view block.
        for (const MatrixBlock& candidate : sparse) {
            if (Overlaps(*best3, candidate.slot, candidate.offset, 64)) {
                continue;
            }
            if (candidate.distance > best3->distance + 2) {
                continue;
            }
            if (projection == nullptr || candidate.distance < projection->distance) {
                projection = &candidate;
            }
        }
        if (projection == nullptr && best4 != nullptr &&
            !Overlaps(*best3, best4->slot, best4->offset, 64) &&
            best4->distance <= best3->distance + 2) {
            projection = best4;
        }
    }
    if (best3 != nullptr && projection != nullptr &&
        (best4 == nullptr || best3->distance <= best4->distance)) {
        motion.camera_layout = CameraLayout::View3x4Projection4x4;
        motion.camera_slot = best3->slot;
        motion.camera_offset = best3->offset;
        motion.projection_slot = projection->slot;
        motion.projection_offset = projection->offset;
    } else if (best4 != nullptr) {
        motion.camera_layout = CameraLayout::ViewProjection4x4;
        motion.camera_slot = best4->slot;
        motion.camera_offset = best4->offset;
        const MatrixBlock* upstream4 = nullptr;
        for (const MatrixBlock& cand : blocks) {
            if (cand.rows == 4 && !Overlaps(*best4, cand.slot, cand.offset, 64) &&
                cand.distance >= best4->distance) {
                if (upstream4 == nullptr || better_block(cand, *upstream4)) {
                    upstream4 = &cand;
                }
            }
        }
        if (upstream4 != nullptr) {
            motion.projection_slot = best4->slot;
            motion.projection_offset = best4->offset;
        } else {
            motion.projection_slot = NoResourceSlot;
            motion.projection_offset = 0;
        }
    } else if (best3 != nullptr) {
        // A view without a recognizable projection cannot build a clip transform: leave the
        // plan empty rather than guess the projection layout.
        motion.camera_layout = CameraLayout::None;
    }

    // Bone palette and instance matrix: the indexed reads whose index comes from a vertex
    // attribute (bones) or from the instance id (the world matrix of one instance).
    for (const IndexedSite& site : indexed) {
        const u32 stride = StrideOf(resources, site.slot);
        const u32 index_stride = site.index.stride;
        if (site.index.origin == IndexOrigin::Instance) {
            if (motion.has_instance_matrix && motion.instance_slot == site.slot) {
                continue;
            }
            motion.has_instance_matrix = true;
            motion.instance_slot = site.slot;
            motion.instance_offset = site.mem->offset;
            motion.instance_stride = stride != 0 ? stride : index_stride;
            motion.instance_4x4 = site.mem->words >= 4;
        } else if (site.index.origin == IndexOrigin::Attribute) {
            // An attribute indexing a buffer is a palette whatever the stride the index shows:
            // with the V# stride set to the matrix size the index is not scaled at all. A
            // false positive only keeps the old (per-index) motion path for the draw.
            const u32 palette_stride = stride != 0 ? stride : index_stride;
            if (motion.has_bone_palette && motion.bone_slot == site.slot) {
                continue;
            }
            motion.has_bone_palette = true;
            motion.bone_slot = site.slot;
            motion.bone_offset = site.mem->offset;
            motion.bone_stride = palette_stride;
        }
    }

    // Procedural vertex offsets: a read on the POS0 path that is neither a matrix row nor an
    // indexed palette/instance lookup (wind, wave, time). An opaque ALU node could hide such a
    // read, so it counts too; the cost of a false positive is only per-instance history.
    if (motion.Valid()) {
        bool procedural = opaque_on_path;
        const auto in_matrix = [&](const WordSite& word) {
            for (const MatrixBlock& block : blocks) {
                if (block.slot == word.slot && block.constant == word.constant &&
                    word.offset >= block.offset && word.offset < block.offset + block.bytes()) {
                    return true;
                }
            }
            if (motion.camera_layout == CameraLayout::View3x4Projection4x4 &&
                projection != nullptr) {
                // The sparse projection elements live in a 64-byte window, not in a dense block.
                if (word.slot == projection->slot && word.constant == projection->constant &&
                    word.offset >= projection->offset &&
                    word.offset < projection->offset + 64) {
                    return true;
                }
            }
            return false;
        };
        for (const WordSite& word : words) {
            if (!in_matrix(word)) {
                procedural = true;
                break;
            }
        }
        if (!procedural) {
            for (const IndexedSite& site : indexed) {
                if (site.index.origin != IndexOrigin::Instance &&
                    site.index.origin != IndexOrigin::Attribute) {
                    procedural = true;
                    break;
                }
            }
        }
        motion.has_procedural_vertex_offset = procedural;
    }
    return motion;
}

} // namespace GcnV2::Plan
