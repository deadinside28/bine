// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Platform-neutral SPIR-V builder for `bine_shader_core`.
// Zero dependencies on GCN/PS4 registers, guest descriptor formats, or ABI v2 layouts.
#pragma once

#include <array>
#include <map>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include <sirit/sirit.h>

#include "shader/core/resource_binding_desc.h"
#include "shader/core/shader_interfaces.h"
#include "shader/core/stage_interface_desc.h"
#include "shader/v2/cfg/cfg.h"
#include "shader/v2/cfg/dominators.h"
#include "shader/v2/cfg/structure.h"
#include "shader/v2/host.h"
#include "shader/v2/ir/program.h"
#include "shader/v2/ir/uses.h"
#include "shader/v2/spirv/spirv_backend.h"

namespace GcnV2::Inject {
struct Program;
}

namespace GcnV2::Spirv {

inline constexpr u32 ContinueKey = 0xFFFFFFFEu;
inline constexpr u32 EntryKey = 0xFFFFFFFDu;
inline constexpr u32 SplitKeyBase = 0xFFFF0000u;

enum class Basic : u8 {
    Bool,
    U8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    F32,
    F64,
};

using InterpPrimary = Core::InterpMode;
using InterpAux = Core::InterpLocation;

class Builder {
public:
    Builder(const Ir::Program& program, const Cfg::Program& cfg,
            const Cfg::Dominators& dominators, const Cfg::Tree& tree,
            std::span<const Core::ResourceBindingDesc> resources,
            std::span<const u32> node_slots, std::span<const u32> node_sampler_slots,
            const Core::StageInterfaceDesc& stage_interface, const Core::BackendOptions& options);

    [[nodiscard]] bool Run(std::vector<u32>& out, Error* error);

    // ---------------------------------------------------------------------------------------
    // Public accessors & emission helpers for ISpirvCustomMemoryEmitter implementations.
    // ---------------------------------------------------------------------------------------
    [[nodiscard]] const Ir::Program& Program() const noexcept {
        return program_;
    }
    [[nodiscard]] const Cfg::Program& Cfg() const noexcept {
        return cfg_;
    }
    [[nodiscard]] std::span<const Core::ResourceBindingDesc> Resources() const noexcept {
        return resources_;
    }
    [[nodiscard]] std::span<const u32> NodeSlots() const noexcept {
        return node_slots_;
    }
    [[nodiscard]] std::span<const u32> NodeSamplerSlots() const noexcept {
        return node_sampler_slots_;
    }
    [[nodiscard]] const Core::StageInterfaceDesc& StageInterface() const noexcept {
        return stage_interface_;
    }
    [[nodiscard]] const Core::BackendOptions& Options() const noexcept {
        return options_;
    }
    [[nodiscard]] Core::ShaderStage Stage() const noexcept {
        return stage_;
    }
    [[nodiscard]] u32 SubgroupSize() const noexcept {
        return subgroup_size_;
    }
    [[nodiscard]] bool StateMachine() const noexcept {
        return state_machine_;
    }
    [[nodiscard]] bool TableEnabled() const noexcept {
        return table_;
    }
    [[nodiscard]] bool TableDrawId() const noexcept {
        return table_draw_id_;
    }
    [[nodiscard]] bool BranchlessTableLoad() const noexcept {
        return branchless_table_load_;
    }
    [[nodiscard]] bool ReadonlySsboDecor() const noexcept {
        return readonly_ssbo_decor_;
    }
    void SetZeroBda(u64 zero_bda) noexcept {
        zero_bda_const_ = zero_bda;
    }
    [[nodiscard]] u64 ZeroBda() const noexcept {
        return zero_bda_const_;
    }
    [[nodiscard]] Sirit::Module& Module() noexcept {
        return module_;
    }
    [[nodiscard]] const Sirit::Module& Module() const noexcept {
        return module_;
    }
    [[nodiscard]] Sirit::Id MainFn() const noexcept {
        return main_fn_;
    }
    [[nodiscard]] Sirit::Id CurrentLabel() const;
    void AddLabel(Sirit::Id label);
    void AddInterface(Sirit::Id var);
    void MarkUsesFlatUd() noexcept {
        uses_flat_ud_ = true;
    }

    bool Fail(std::string reason, std::string detail = {});

    Sirit::Id T(Basic basic);
    Sirit::Id Vec(Sirit::Id component, u32 count);
    Sirit::Id Ptr(spv::StorageClass storage, Sirit::Id type);
    Sirit::Id TypeOf(Ir::Type type);
    Sirit::Id SignedTypeOf(Ir::Type type);
    Sirit::Id Undef(Sirit::Id type);
    Sirit::Id ConstInt(Sirit::Id type, u64 bits);
    Sirit::Id ConstU32(u32 value);
    Sirit::Id ConstU64(u64 value);
    Sirit::Id SpecConstantU32(u32 spec_id);
    Sirit::Id ConstBool(bool value);
    Sirit::Id ConstF32(float value);
    Sirit::Id AddU32(Sirit::Id left, Sirit::Id right);
    Sirit::Id MulU32(Sirit::Id left, Sirit::Id right);
    bool WordConstant(Sirit::Id value, u32& bits) const;
    bool ConstantOf(Sirit::Id value, u64& bits, u32& width) const;

    Sirit::Id As(Sirit::Id value, Sirit::Id type);
    Sirit::Id NoteType(Sirit::Id value, Sirit::Id type);
    Sirit::Id SpvTypeOf(Sirit::Id value) const;
    u32 BasicWidth(Sirit::Id type) const;
    Sirit::Id AsU32(Sirit::Id value);
    Sirit::Id AsI32(Sirit::Id value);
    Sirit::Id AsU64(Sirit::Id value);
    Sirit::Id AsI64(Sirit::Id value);
    Sirit::Id AsF32(Sirit::Id value);
    Sirit::Id AsF64(Sirit::Id value);
    Sirit::Id AsF16(Sirit::Id value);
    Sirit::Id BoolToU32(Sirit::Id value);
    Sirit::Id U32ToBool(Sirit::Id value);

    Sirit::Id Value(u32 id);
    Sirit::Id ValueOrUndef(u32 id);
    void SetValue(u32 id, Sirit::Id spv, Sirit::Id type);
    [[nodiscard]] u64 LabelEpoch() const noexcept {
        return label_epoch_;
    }
    [[nodiscard]] bool ValueReady(u32 id) const noexcept {
        return id < value_ready_.size() && value_ready_[id] != 0;
    }
    [[nodiscard]] Sirit::Id CachedValue(u32 id) const noexcept {
        return id < values_.size() ? values_[id] : Sirit::Id{};
    }
    [[nodiscard]] bool EntryReachesLiveInst(u32 entry_id) const;
    Sirit::Id EntryValueOfVar(u32 var, Ir::Type type);
    [[nodiscard]] u32 CurrentBlock() const noexcept {
        return current_block_;
    }
    void SetBlockExitLabel(u32 ir_block, Sirit::Id label) {
        if (ir_block < block_exit_labels_.size()) {
            block_exit_labels_[ir_block] = label;
        }
    }
    void SetEntryLabel(Sirit::Id label) noexcept {
        entry_label_ = label;
    }
    [[nodiscard]] bool HasFailed() const noexcept {
        return failed_;
    }
    [[nodiscard]] Sirit::Id PushDataVar() const noexcept {
        return push_data_var_;
    }
    void SetPushDataVar(Sirit::Id id) noexcept {
        push_data_var_ = id;
    }
    [[nodiscard]] u32 CfgOfIr(u32 ir_block) const noexcept {
        return ir_block < cfg_of_ir_.size() ? cfg_of_ir_[ir_block] : Cfg::NoBlock;
    }
    Sirit::Id BlockExit(u32 cfg_block);
    [[nodiscard]] bool IsLoopHeader(u32 cfg_block) const;
    [[nodiscard]] bool WritesDepth() const noexcept {
        return writes_depth_;
    }
    void MarkWritesDepth() noexcept {
        writes_depth_ = true;
    }

    [[nodiscard]] u32 MemSlot(const Ir::Inst& inst) const noexcept {
        return inst.imm < node_slots_.size() ? node_slots_[inst.imm] : Core::NoResourceSlot;
    }
    std::vector<u32> MemResults(u32 mem_index);
    [[nodiscard]] bool PagedSlot(u32 slot) const noexcept {
        return slot < resources_.size() && resources_[slot].is_paged;
    }
    [[nodiscard]] bool UsesTableBuffer(u32 slot) const noexcept {
        return table_ && slot != Core::NoResourceSlot && slot < resources_.size() &&
               resources_[slot].kind == Core::ResourceKind::Buffer && !PagedSlot(slot);
    }

    [[nodiscard]] bool EmitScalarLoad(const Ir::Inst& inst, const Ir::MemInfo& mem);
    Sirit::Id BufferAddress(const Ir::Inst& inst, const Ir::MemInfo& mem);
    Sirit::Id BufferStride(u32 slot);
    Sirit::Id BufferOffset(u32 slot);
    Sirit::Id NodeBufferOffset(const Ir::Inst& inst);
    Sirit::Id LoadSubDword(const Ir::Inst& inst, const Ir::MemInfo& mem, Sirit::Id byte_address,
                           u32 bytes);
    [[nodiscard]] bool StoreBufferDword(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                        Sirit::Id byte_address, Sirit::Id value);
    [[nodiscard]] bool StoreSubDword(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                     Sirit::Id byte_address, u32 bytes, Sirit::Id value);
    [[nodiscard]] bool BeginExecGuard(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                      Sirit::Id& merge, Sirit::Id* body = nullptr,
                                      Sirit::Id* from = nullptr);
    [[nodiscard]] bool BeginStoreGuard(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                       Sirit::Id extra_cond, Sirit::Id& merge,
                                       Sirit::Id* body = nullptr, Sirit::Id* from = nullptr);
    void EndExecGuard(Sirit::Id merge);
    Sirit::Id EndExecGuardValue(Sirit::Id merge, Sirit::Id body, Sirit::Id from, Sirit::Id value);
    Sirit::Id ReadComponentConversion(Sirit::Id value, Core::NumberConversion conversion);
    Sirit::Id WriteComponentConversion(Sirit::Id value, Core::NumberConversion conversion);
    Sirit::Id UfloatToF32(u32 mantissa_bits, Sirit::Id bits);
    Sirit::Id F32ToUfloat(u32 mantissa_bits, Sirit::Id value);
    Sirit::Id TableWord(u32 word);
    Sirit::Id TableLoadU64(u32 word);
    Sirit::Id FlatWord(u32 index);
    bool UserDataSlot(u32 index, u32& slot) const;
    Sirit::Id UserDataWord(u32 index);
    Sirit::Id SubgroupLane();
    Sirit::Id BallotMask(Sirit::Id predicate);
    Sirit::Id VertexBuiltin(spv::BuiltIn builtin);
    Sirit::Id FragmentBuiltin(spv::BuiltIn builtin, Sirit::Id type);
    Sirit::Id FragCoordComponent(u32 component);
    Sirit::Id ComputeBuiltin(spv::BuiltIn builtin, u32 component);
    Sirit::Id PositionOutput();
    Sirit::Id VertexOutput(u32 location);
    Sirit::Id VertexOutputAt(u32 location, bool shift);
    Sirit::Id PointSizeOutput();
    Sirit::Id LayerOutput();
    Sirit::Id ViewportIndexOutput();
    Sirit::Id DistanceOutput(bool cull);
    Sirit::Id DepthOutput();
    Sirit::Id MrtOutput(u32 target);
    void WriteComponent(Sirit::Id var, u32 component, Sirit::Id value);
    void WriteScalar(Sirit::Id var, Sirit::Id value);
    void WriteIntScalar(Sirit::Id var, Sirit::Id value);
    void WriteDistance(Sirit::Id var, u32 index, Sirit::Id value);
    Sirit::Id TessCoordVar();
    Sirit::Id TessPrimitiveIdVar();
    Sirit::Id TessInvocationIdVar();
    Sirit::Id TessInputVar();
    Sirit::Id TessOutputVar();
    Sirit::Id TessPatchVar(u32 attribute, bool output);
    Sirit::Id TessLevelOuterVar();
    Sirit::Id TessLevelInnerVar();
    Sirit::Id GeometryInputVar(u32 location);
    Sirit::Id GeometryInputComponent(u32 location, Sirit::Id vertex, u32 component);
    Sirit::Id GeometryPosition(Sirit::Id vertex, u32 component);
    Sirit::Id GlInVar();

    Sirit::Id BufferVar(u32 slot);
    Sirit::Id BufferStruct();
    Sirit::Id DwordRuntimeArray();
    Sirit::Id BufferElementStruct(u32 bytes);
    Sirit::Id BufferElementVar(u32 slot, u32 bytes);
    Sirit::Id ConstantVar(u32 root);
    u32 ConstantRoot(u32 value);
    Sirit::Id FallbackBuffer(u32 root);
    Sirit::Id FallbackImage(u32 root);
    Sirit::Id FallbackSampler(u32 root);
    Sirit::Id BufferForMem(const Ir::Inst& inst, const Ir::MemInfo& mem);
    Sirit::Id BufferForMemElements(const Ir::Inst& inst, const Ir::MemInfo& mem, u32 bytes);
    u32 DescriptorRoot(const Ir::Inst& inst, const Ir::MemInfo& mem);
    Sirit::Id UserDataVar();
    Sirit::Id ImageVar(u32 slot);
    Sirit::Id SamplerVar(u32 slot);
    Sirit::Id LoadImage(const Ir::Inst& inst, const Ir::MemInfo& mem, u32 slot,
                        Sirit::Id image_type);
    Sirit::Id LoadSampler(const Ir::Inst& inst, const Ir::MemInfo& mem, u32 slot);
    u32 BindlessOrdinal(u32 slot, Core::ResourceKind kind) const;
    Sirit::Id BindlessImageArray(Core::BindlessImageClass kind, Sirit::Id element);
    Sirit::Id BindlessSamplerArray(Sirit::Id element);
    Sirit::Id BindlessIndex(bool image, u32 ordinal);
    Sirit::Id ImageType(const Core::ResourceBindingDesc& resource);
    [[nodiscard]] const Core::ResourceBindingDesc* ResourceAt(u32 slot) const noexcept {
        return slot < resources_.size() ? &resources_[slot] : nullptr;
    }
    Sirit::Id ForceDegamma(Sirit::Id vector);
    Sirit::Id DegammaChannel(Sirit::Id value);
    std::array<Sirit::Id, 4> SelectStorageComponents(
        const std::array<Sirit::Id, 4>& texel,
        const std::array<Core::ComponentSwizzle, 4>& mapping, Sirit::Id component_type,
        bool integer);
    Sirit::Id ImageSampledType(const Core::ResourceBindingDesc* resource);
    Sirit::Id ImageResultBits(Sirit::Id value, const Core::ResourceBindingDesc* resource);
    Sirit::Id VertexInputVar(u32 vgpr);
    Sirit::Id VertexInputValue(u32 vgpr);
    Sirit::Id FragmentInputValue(u32 vgpr);
    Sirit::Id PerVertexInputF32(u32 attr, u32 component, u32 vertex);
    Sirit::Id VertexAttributeVar(const Core::StageInputAttr& attribute);
    Sirit::Id VertexAttributeComponent(const Core::StageInputAttr& attribute, u32 component);
    Sirit::Id PushData();
    Sirit::Id TableVar();
    Sirit::Id TableRowIndex();
    Sirit::Id TableRowOutput();
    Sirit::Id TableRowInput();
    Sirit::Id ViewportPushValue(u32 index);
    Sirit::Id MotionParam();
    Sirit::Id InterpInputVar(u32 location, InterpPrimary primary, InterpAux aux);
    Sirit::Id LoadWord(const Ir::Inst& inst, const Ir::MemInfo& mem, Sirit::Id byte_address);
    Sirit::Id WordIndex(Sirit::Id byte_address);
    [[nodiscard]] bool PlainWordBuffer(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                       Sirit::Id& buffer);
    Sirit::Id LoadWordAt(Sirit::Id buffer, Sirit::Id index);
    Sirit::Id LoadTableWord(u32 slot, Sirit::Id byte_address);
    Sirit::Id LoadTableSubDword(u32 slot, Sirit::Id byte_address, u32 bytes);
    [[nodiscard]] u32 TableBufferIndex(u32 slot) const;
    [[nodiscard]] u32 BufferOrdinal(u32 slot) const;
    Sirit::Id LdsVar();
    Sirit::Id UnpackHalf(Sirit::Id bits, bool high);
    Sirit::Id UnpackColor16(Sirit::Id bits, bool high, u32 mrt, Sirit::Id direct = {});
    bool SplitComputeWave() const {
        return stage_ == Core::ShaderStage::Compute && subgroup_size_ == 32;
    }
    Sirit::Id LocalLinearId();
    Sirit::Id WaveScratch();
    Sirit::Id WaveLiveMask();
    Sirit::Id WaveShuffle(Sirit::Id value, Sirit::Id lane);
    Sirit::Id WaveBallot(Sirit::Id predicate);
    [[nodiscard]] bool LaneRegionsEmitted() const {
        return !SplitComputeWave() && !state_machine_ &&
               stage_ != Core::ShaderStage::TessControl && stage_ != Core::ShaderStage::TessEval;
    }
    Sirit::Id LaneBit(u32 mask_value);
    Sirit::Id LaneBitTest(Sirit::Id low, Sirit::Id high);

    static constexpr u32 BufferOffsetDwords = 10;

private:
    // ---------------------------------------------------------------------------------------
    // Types, constants and values.
    // ---------------------------------------------------------------------------------------
    void MaterializeEntry(u32 id);

    // ---------------------------------------------------------------------------------------
    // Program-level checks, control flow, resources and stages.
    // ---------------------------------------------------------------------------------------
    [[nodiscard]] bool CheckSupported();
    [[nodiscard]] bool CollectControl(const Cfg::Node& node);
    [[nodiscard]] bool DeclareResources();
    [[nodiscard]] bool AluSupported(Ir::Op op) const;
    [[nodiscard]] bool MemorySupported(const Ir::Inst& inst, const Ir::MemInfo& mem);

    void EmitPhi(const Ir::Block& block, u32 phi_index, const Ir::Phi& phi);
    void EmitPhis(const Ir::Block& block);
    void EmitTerminator(const Ir::Block& block);
    void PatchPhis();
    void CollectStateMachineSpills();
    void DeclareStateMachine();
    void EmitStateMachinePhis(const Ir::Block& block);
    void EmitStateMachineTerminator(const Ir::Block& block);
    u32 StateOf(u32 cfg_block) const;
    Sirit::Id BranchCondition(const Ir::Block& block);

    Sirit::Id ExitLabel();
    Sirit::Id CfgLabel(u32 cfg_block);
    Sirit::Id BranchTarget(u32 from_cfg, u32 to_cfg);
    Sirit::Id ContinueLabel(u32 header);
    void EnsureSplitMerge(u32 header);
    u32 MergeOf(u32 header) const;
    Sirit::Id MergeLabel(u32 header);
    Sirit::Id SelectionMergeLabel(u32 header);
    Sirit::Id RealLabel(u32 from_cfg, u32 to_cfg);
    u32 SplitRedirectHeader(u32 from_cfg, u32 to_cfg);
    u32 EnclosingSplit(u32 header) const;
    void EmitSplitMerges(u32 merge_cfg);
    void EmitSplitMerge(u32 header);
    void EmitSplitMergesInOrder(std::vector<u32> headers);
    void EmitDeferredSplitMerges();
    [[nodiscard]] bool DeferredSplit(u32 header) const;
    void EmitContinueBlocks(u32 merge_cfg);
    void EmitContinuePhis(u32 header, Sirit::Id label);

    // ---------------------------------------------------------------------------------------
    // Instructions.
    // ---------------------------------------------------------------------------------------
    [[nodiscard]] bool EmitBlock(const Ir::Block& block);
    [[nodiscard]] bool EmitInst(const Ir::Block& block, const Ir::Inst& inst);
    [[nodiscard]] bool EmitAlu(const Ir::Block& block, const Ir::Inst& inst);
    [[nodiscard]] bool EmitAluInt(const Ir::Inst& inst, std::span<const u32> args, Sirit::Id type);
    [[nodiscard]] bool EmitAluFloat(const Ir::Inst& inst, std::span<const u32> args, Sirit::Id type);
    [[nodiscard]] bool EmitAluCompare(const Ir::Inst& inst, std::span<const u32> args,
                                      Sirit::Id type);
    [[nodiscard]] bool EmitAluBit(const Ir::Inst& inst, std::span<const u32> args, Sirit::Id type);
    [[nodiscard]] bool EmitAluLane(const Ir::Inst& inst, std::span<const u32> args, Sirit::Id type);
    [[nodiscard]] bool EmitAluConvert(const Ir::Inst& inst, std::span<const u32> args,
                                      Sirit::Id type);
    [[nodiscard]] Sirit::Id FoldAluConst(Ir::Op op, Sirit::Id type, Sirit::Id left,
                                         Sirit::Id right);
    [[nodiscard]] bool EmitMemory(const Ir::Block& block, const Ir::Inst& inst,
                                  const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitExport(const Ir::Block& block, const Ir::Inst& inst,
                                  const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitInterp(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitBufferLoad(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitBufferStore(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitBufferAtomic(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitSharedAtomic(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitDataShareCounter(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                            bool append);

    struct ImageCtx {
        u32 slot = 0;
        const Core::ResourceBindingDesc* resource = nullptr;
        bool arrayed = false;
        u32 mods = 0;
        Sirit::Id coordinate{};
        Sirit::Id sampled_type{};
        Sirit::Id image_type{};
        Sirit::Id image{};
    };
    struct ImageOffset {
        Sirit::Id value{};
        bool constant = false;
    };
    [[nodiscard]] bool EmitImage(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitImageQuery(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                      const ImageCtx& ctx);
    [[nodiscard]] bool EmitImageSampleOrGather(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                               const ImageCtx& ctx);
    [[nodiscard]] bool EmitImageGather(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                       const ImageCtx& ctx, Sirit::Id sampled,
                                       Sirit::Id sample_coordinate, const ImageOffset& offset,
                                       bool has_offset, bool force_degamma, bool float_samples,
                                       bool no_conversion);
    [[nodiscard]] bool EmitImageSample(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                       const ImageCtx& ctx, Sirit::Id sampled,
                                       Sirit::Id sample_coordinate, const ImageOffset& offset,
                                       bool has_offset, bool force_degamma, bool float_samples,
                                       bool no_conversion);
    [[nodiscard]] bool EmitImageLoadStore(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                          const ImageCtx& ctx);
    [[nodiscard]] Sirit::Id LoadSampledImage(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                             const ImageCtx& ctx, u32& sampler_slot);
    [[nodiscard]] ImageOffset ParseImageOffset(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                               const Core::ResourceBindingDesc* resource,
                                               u32 offset_index);
    [[nodiscard]] Sirit::Id ScaleUnnormalizedCoord(const ImageCtx& ctx, Sirit::Id coordinate);
    void ExtractImageDmask(const Ir::Inst& inst, const Ir::MemInfo& mem, Sirit::Id vec,
                           Sirit::Id sampled_type, const Core::ResourceBindingDesc* word_res);
    [[nodiscard]] bool EmitImageAtomic(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitShared(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitSwizzle(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitBarrier();

    [[nodiscard]] bool IsLoweredStageInst(const Ir::Inst& inst, const Ir::MemInfo& mem) const;
    struct TableBufferInfo {
        Sirit::Id base_u64{};
        Sirit::Id base_lo{};
        Sirit::Id size_u32{};
        Sirit::Id non_null{};
        bool valid = false;
    };
    TableBufferInfo TableEntryDesc(u32 entry);
    TableBufferInfo TableBufferDesc(u32 slot);
    Sirit::Id TableCheckRangeU32(const TableBufferInfo& desc, Sirit::Id byte_offset, u32 bytes,
                                 u32 align);
    [[nodiscard]] bool InLaneRegion() const noexcept {
        return current_block_ != Ir::NoBlock && region_merge_.value > region_tail_.value;
    }
    [[nodiscard]] u64 TableSpineEpoch() const noexcept {
        return current_block_ != Ir::NoBlock ? u64(current_block_)
                                             : ((u64{1} << 63u) | label_epoch_);
    }
    [[nodiscard]] u64 TableActiveEpoch() const noexcept {
        return InLaneRegion() ? ((u64{1} << 63u) | label_epoch_) : TableSpineEpoch();
    }
    [[nodiscard]] bool TryEmitZeroBda(Sirit::Id& out_zero_bda);
    Sirit::Id EmitTableGuardedLoadU32(const TableBufferInfo& desc, Sirit::Id byte_offset,
                                      u32 bytes, u32 align);
    [[nodiscard]] u32 MemLiveMask(u32 mem_index, bool for_gather = false);
    [[nodiscard]] bool EmitTableMultiLoad(u32 slot, Sirit::Id byte_address, u32 words,
                                          std::span<const u32> results, u32 live_mask = ~0u);
    [[nodiscard]] bool EmitTableMultiStore(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                           u32 slot, Sirit::Id byte_address,
                                           std::span<const Sirit::Id> values);
    Sirit::Id TableRangePointer(u32 slot, Sirit::Id byte_address, u32 bytes, Sirit::Id elem_type,
                                Sirit::Id& in_range, bool require_dword_aligned = false);
    Sirit::Id ImageCoordinate(const Ir::Inst& inst, const Ir::MemInfo& mem, bool arrayed,
                              const Core::ResourceBindingDesc* res, bool integer, u32 base,
                              bool cube_sample);
    Sirit::Id LodValue(const Ir::Inst& inst, const Ir::MemInfo& mem, bool arrayed,
                       const Core::ResourceBindingDesc* res);

    // ---------------------------------------------------------------------------------------
    // Interface and resources.
    // ---------------------------------------------------------------------------------------
    [[nodiscard]] bool EmitFragmentClipDistances();
    [[nodiscard]] bool EmitVertexEpilogue();
    [[nodiscard]] bool EmitVertexMotion();
    [[nodiscard]] bool EmitVertexSceneJitter();
    [[nodiscard]] bool EmitFragmentMotion();
    [[nodiscard]] bool EmitInjection();
    void EmitUiEdgeStretch();
    Sirit::Id SwizzledComponent(const std::array<Sirit::Id, 4>& components, u32 mrt, u32 dest);
    Sirit::Id SourcePresent(u32 mrt, u32 source, u32 exp_mask, bool compressed);

    void AnalyzeWaveSync();
    [[nodiscard]] bool NeedsWaveSync() const noexcept { return wave_sync_needed_; }
    [[nodiscard]] bool NeedsWaveBallotSync() const noexcept { return wave_ballot_needed_; }
    void InitWaveSync();
    void WaveRendezvous();
    void CollectWaveMasks();
    bool EmitLaneRegion(const Ir::Inst& inst);

    // ---------------------------------------------------------------------------------------
    // State.
    // ---------------------------------------------------------------------------------------
    const Ir::Program& program_;
    const Cfg::Program& cfg_;
    const Cfg::Dominators& dominators_;
    const Cfg::Tree& tree_;
    std::vector<Core::ResourceBindingDesc> resources_;
    std::vector<u32> node_slots_;
    std::vector<u32> node_sampler_slots_;
    Core::StageInterfaceDesc stage_interface_;
    Core::BackendOptions options_;
    Core::ShaderStage stage_ = Core::ShaderStage::Fragment;
    u64 program_hash_ = 0;
    u32 subgroup_size_ = 64;
    const Inject::Program* injection_ = nullptr;
    Core::ISpirvCustomMemoryEmitter* custom_emitter_ = nullptr;
    bool bindless_ = false;
    bool bindless_all_ = false;
    bool scene_jitter_enabled_ = false;
    bool table_ = false;
    bool table_draw_id_ = false;
    u32 user_data_binding_ = 65535;
    u32 binding_slot_ = 0;
    u32 user_data_mask_ = 0;
    bool user_data_vertex_ = false;
    bool buffer_offsets_ = true;
    bool table_opt_ = true;
    bool mem_live_wide_ = false;
    bool gather_opt_ = true;
    bool smart_interp_ = true;
    bool uniform_bindless_push_ = true;
    bool ssa_opt_ = true;
    bool cfg_struct_opt_ = true;
    bool fast_split_ballot_ = true;
    bool cond_wave_sync_ = true;

    std::vector<u8> wave_masks_;
    Sirit::Id live_mask_{};
    Sirit::Id wave_scratch_{};
    Sirit::Id wave_counters_{};
    Sirit::Id wave_phase_{};
    Sirit::Id wave_ballots_{};
    Sirit::Id wave_ballot_slot_{};
    bool wave_sync_needed_ = false;
    bool wave_ballot_needed_ = false;
    Sirit::Id table_var_ = {};
    Sirit::Id table_push_ = {};
    Sirit::Id table_row_ = {};
    Sirit::Id table_row_io_ = {};
    Sirit::Id table_row_base_ = {};
    u64 table_row_base_epoch_ = ~u64{0};
    std::unordered_map<u32, std::pair<u64, Sirit::Id>> table_words_;

    Sirit::Module module_;

    std::unordered_map<u32, Sirit::Id> basic_types_;
    std::unordered_map<u64, Sirit::Id> vector_types_;
    std::unordered_map<u64, Sirit::Id> pointer_types_;
    std::map<std::pair<u32, u64>, Sirit::Id> constants_;
    std::unordered_map<u32, Sirit::Id> spec_constants_;
    std::unordered_map<u32, Sirit::Id> undefs_;
    Sirit::Id glsl_ = {};
    Sirit::Id fn_type_ = {};
    Sirit::Id main_fn_ = {};
    Sirit::Id entry_label_ = {};
    Sirit::Id exit_label_ = {};
    Sirit::Id scope_subgroup_ = {};
    Sirit::Id subgroup_lane_var_ = {};
    std::unordered_map<u32, u32> const_words_;
    std::unordered_map<u32, std::pair<u64, u32>> const_bits_;
    std::unordered_map<u32, std::pair<Sirit::Id, u64>> bitcast_origin_;
    std::unordered_map<u32, std::pair<Sirit::Id, Sirit::Id>> value64_halves_;
    std::unordered_map<u32, std::pair<u64, Sirit::Id>> lane_bits_;
    Sirit::Id lane_load_ = {};
    u64 lane_load_epoch_ = ~u64{0};
    u64 label_epoch_ = 0;
    Sirit::Id user_data_var_ = {};
    bool uses_flat_ud_ = false;
    Sirit::Id user_data_struct_ = {};
    std::array<Sirit::Id, size_t(Core::BindlessImageClass::Count)> bindless_images_var_{};
    Sirit::Id bindless_samplers_var_ = {};
    Sirit::Id buffer_struct_ = {};
    Sirit::Id dword_array_ = {};
    Sirit::Id buffer_byte_struct_ = {};
    Sirit::Id buffer_half_struct_ = {};

    std::vector<Sirit::Id> values_;
    std::vector<Sirit::Id> value_types_;
    std::vector<u8> value_ready_;
    std::unordered_map<u32, Sirit::Id> spv_types_;
    std::vector<Sirit::Id> block_labels_;
    std::vector<Sirit::Id> cfg_labels_;
    std::vector<Sirit::Id> block_exit_labels_;
    u32 current_block_ = Ir::NoBlock;
    Sirit::Id region_header_{};
    Sirit::Id region_merge_{};
    Sirit::Id region_tail_{};
    std::vector<u32> ir_of_cfg_;
    std::vector<u32> cfg_of_ir_;

    struct LoopControl {
        u32 header = Cfg::NoBlock;
        u32 merge = Cfg::NoBlock;
        Sirit::Id continue_label = {};
        std::vector<u32> backedges;
        bool emitted = false;
    };
    std::vector<LoopControl> loops_;
    std::unordered_map<u32, Sirit::Id> continue_labels_;

    struct BlockControl {
        u32 selection_merge = Cfg::NoBlock;
        u32 loop_header = Cfg::NoBlock;
        Sirit::Id loop_body_label = {};
    };
    std::vector<BlockControl> controls_;
    std::vector<u32> merge_owner_;
    std::vector<Sirit::Id> split_merges_;
    std::vector<u8> split_emitted_;
    std::unordered_map<u32, std::vector<Sirit::Id>> split_values_;

    bool state_machine_ = false;
    Sirit::Id sm_state_var_ = {};
    Sirit::Id sm_header_ = {};
    Sirit::Id sm_dispatch_ = {};
    Sirit::Id sm_join_ = {};
    Sirit::Id sm_done_ = {};
    Sirit::Id sm_continue_ = {};
    std::vector<Sirit::Id> sm_phi_vars_;
    std::vector<Sirit::Id> sm_spill_vars_;
    std::vector<u8> sm_spill_;
    std::vector<u32> sm_state_of_cfg_;

    struct DeferredPhi {
        u32 ir_block = 0;
        u32 phi_index = 0;
        bool in_continue = false;
        u32 header = Cfg::NoBlock;
        std::vector<u32> keys;
        std::vector<Sirit::Id> parents;
    };
    std::vector<DeferredPhi> deferred_;
    std::unordered_map<u32, std::vector<Sirit::Id>> continue_values_;
    u32 patch_cursor_ = 0;
    u32 patch_arg_ = 0;

    std::vector<Sirit::Id> buffer_vars_;
    std::vector<Sirit::Id> buffer_byte_vars_;
    std::vector<Sirit::Id> buffer_half_vars_;
    std::unordered_map<u32, Sirit::Id> constant_vars_;
    std::unordered_map<u32, Sirit::Id> fallback_buffers_;
    std::unordered_map<u32, Sirit::Id> fallback_byte_buffers_;
    std::unordered_map<u32, Sirit::Id> fallback_half_buffers_;
    std::unordered_map<u32, Sirit::Id> fallback_images_;
    std::unordered_map<u32, Sirit::Id> fallback_samplers_;
    std::vector<Sirit::Id> image_vars_;
    std::vector<Sirit::Id> sampler_vars_;
    std::vector<u8> image_storage_;
    Sirit::Id lds_var_ = {};
    std::unordered_map<u32, std::vector<u32>> mem_results_;
    Ir::UseIndex uses_;
    bool has_observable_outputs_ = false;

    std::unordered_map<u32, Sirit::Id> vertex_inputs_;
    std::unordered_map<u32, Sirit::Id> vertex_attribute_vars_;
    std::unordered_map<u32, Sirit::Id> vertex_builtin_vars_;
    Sirit::Id push_data_var_ = {};
    std::unordered_map<u32, Sirit::Id> interp_inputs_;
    std::unordered_map<u32, std::pair<InterpPrimary, InterpAux>> interp_input_qualifiers_;
    struct InterpQualifier {
        InterpPrimary primary = InterpPrimary::Smooth;
        InterpAux aux = InterpAux::None;
    };
    std::array<InterpQualifier, 32> interp_qualifiers_{};
    std::array<u8, 32> interp_qualifier_set_{};
    std::unordered_map<u32, Sirit::Id> fragment_builtin_vars_;
    std::unordered_map<u32, Sirit::Id> geometry_inputs_;
    std::unordered_map<u32, Sirit::Id> tess_patch_vars_;
    Sirit::Id tess_input_var_ = {};
    Sirit::Id tess_output_var_ = {};
    Sirit::Id tess_coord_var_ = {};
    Sirit::Id tess_primitive_id_var_ = {};
    Sirit::Id tess_invocation_id_var_ = {};
    Sirit::Id tess_level_outer_var_ = {};
    Sirit::Id tess_level_inner_var_ = {};
    Sirit::Id gl_in_var_ = {};
    std::unordered_map<u32, Sirit::Id> compute_inputs_;
    std::unordered_map<u32, Sirit::Id> vertex_outputs_;
    std::unordered_map<u32, Sirit::Id> mrt_outputs_;
    Sirit::Id position_output_ = {};
    Sirit::Id depth_output_ = {};
    Sirit::Id point_size_output_ = {};
    Sirit::Id layer_output_ = {};
    Sirit::Id viewport_index_output_ = {};
    Sirit::Id clip_distance_output_ = {};
    Sirit::Id cull_distance_output_ = {};
    std::vector<Sirit::Id> interfaces_;

    std::string reason_;
    std::string detail_;
    bool failed_ = false;
    bool writes_depth_ = false;
    u64 forward_missing_ = 0;
    u32 missing_id_ = Ir::NoValue;
    std::string missing_what_;
    std::string phase_;
    bool branchless_table_load_ = V2EnvOn("BB_V2_BRANCHLESS_TABLE_LOAD");
    bool readonly_ssbo_decor_ = V2EnvOn("BB_V2_READONLY_SSBO_DECOR");
    u64 zero_bda_const_ = 0;
    Sirit::Id zero_bda_cached_ = {};
    u64 zero_bda_epoch_ = ~u64{0};
    std::vector<u8> buffer_written_;
};

} // namespace GcnV2::Spirv
