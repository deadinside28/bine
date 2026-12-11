// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Platform-neutral interfaces for shader frontends, backends, archive scanners,
// and custom SPIR-V memory emitters.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <sirit/sirit.h>

#include "common/types.h"
#include "shader/core/resource_binding_desc.h"
#include "shader/core/stage_interface_desc.h"
#include "shader/v2/cfg/cfg.h"
#include "shader/v2/cfg/dominators.h"
#include "shader/v2/cfg/structure.h"
#include "shader/v2/ir/program.h"
#include "shader/v2/ir/register_model.h"

namespace GcnV2::Inject {
struct Program;
} // namespace GcnV2::Inject

namespace GcnV2::Spirv {
class Builder;
} // namespace GcnV2::Spirv

namespace GcnV2::Core {

enum class VsRoleHint : u8 {
    Unknown = 0,
    Scene3D,
    Skybox,
    FullscreenPass,
    Ui2D,
};

enum class PsMaterialHint : u8 {
    Opaque = 0,
    AlphaTest,
    TranslucentOrRefractive,
};

struct CanonicalStageHints {
    VsRoleHint vs_role = VsRoleHint::Unknown;
    PsMaterialHint ps_class = PsMaterialHint::Opaque;
    bool screen_sampling = false;
    u8 mrt_color_mask = 0;
    u8 mrt_normal_mask = 0;
    u8 mrt_depth_vel_mask = 0;
    bool requires_wave64 = false;
    std::array<u64, 2> surface_uv_mask{};
    std::array<u64, 2> sampler_surface_mask{};

    [[nodiscard]] bool SurfaceImage(u32 slot) const noexcept {
        return slot < 128 && ((surface_uv_mask[slot >> 6] >> (slot & 63)) & 1) != 0;
    }

    [[nodiscard]] bool SurfaceSampler(u32 slot) const noexcept {
        return slot >= 128 || ((sampler_surface_mask[slot >> 6] >> (slot & 63)) & 1) != 0;
    }
};

struct FrontendOutput {
    bool ok = false;
    std::string reason;
    std::string detail;
    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    std::vector<ResourceBindingDesc> resources;
    std::vector<u32> node_slots;
    std::vector<u32> node_sampler_slots;
    StageInterfaceDesc stage_interface;
    CanonicalStageHints hints;
};

/// Optional interface for scanning guest shader archives / game directories
/// without exposing platform container formats to core caches.
class IShaderArchiveScanner {
public:
    struct ScannedProgram {
        u64 hash = 0;
        ShaderStage stage = ShaderStage::Fragment;
        u32 platform_stage_id = 0;
        std::vector<u32> code;
    };

    virtual ~IShaderArchiveScanner() = default;
    [[nodiscard]] virtual std::string ScannerName() const = 0;
    [[nodiscard]] virtual std::vector<ScannedProgram> ScanDirectory(
        std::string_view root_dir, u32 max_programs = 0) const = 0;
    [[nodiscard]] virtual bool ComputeDirectoryFingerprint(std::string_view root_dir,
                                                           u64& out_fingerprint) const = 0;
};

/// Upper boundary: translates guest ISA bytes into neutral CFG + SSA IR + resource/stage descs.
class IShaderFrontend {
public:
    virtual ~IShaderFrontend() = default;
    [[nodiscard]] virtual std::string_view Name() const noexcept = 0;
    [[nodiscard]] virtual const Ir::RegisterModel& GetRegisterModel() const noexcept = 0;
    [[nodiscard]] virtual FrontendOutput TranslateToCore(std::span<const u8> guest_bytes,
                                                         ShaderStage stage) const = 0;
    [[nodiscard]] virtual const IShaderArchiveScanner* ArchiveScanner() const noexcept {
        return nullptr;
    }
};

/// Optional hook through which a platform frontend injects custom SPIR-V memory/stage lowering
/// while keeping `bine_shader_core` free of platform-specific code.
class ISpirvCustomMemoryEmitter {
public:
    virtual ~ISpirvCustomMemoryEmitter() = default;

    /// Called before module generation begins; returns false if custom mode preconditions fail.
    [[nodiscard]] virtual bool CheckPreconditions(Spirv::Builder& builder) = 0;

    /// Whether custom mode requires PhysicalStorageBuffer64 addressing model.
    [[nodiscard]] virtual bool RequiresPhysicalStorageBuffer() const noexcept {
        return false;
    }

    /// Whether custom mode opens inline selections during memory reads inside loops.
    [[nodiscard]] virtual bool RequiresInlineLoopControl() const noexcept {
        return false;
    }

    /// Hook for additional program-level / stage support checks during CheckSupported.
    [[nodiscard]] virtual bool CheckProgramSupported(Spirv::Builder& builder) {
        (void)builder;
        return true;
    }

    /// Optional setup before blocks/labels are created (e.g., lazy descriptor load analysis).
    virtual void PrepareModule(Spirv::Builder& builder) {
        (void)builder;
    }

    /// Declare helper SPIR-V functions prior to `main`.
    virtual void DeclareFunctions(Spirv::Builder& builder) {
        (void)builder;
    }

    /// Declare Function-scope OpVariables at the top of `main`'s entry block.
    virtual void DeclareEntryLocals(Spirv::Builder& builder) {
        (void)builder;
    }

    /// Emit entry-block prologue instructions after Function OpVariables.
    virtual void EmitEntryPrologue(Spirv::Builder& builder) {
        (void)builder;
    }

    /// Optional stage copy/prologue (e.g. passthrough hull copy).
    [[nodiscard]] virtual bool EmitStagePrologue(Spirv::Builder& builder) {
        (void)builder;
        return true;
    }

    /// Emit any custom entry-point execution modes (e.g. tessellation / geometry modes).
    virtual void EmitExecutionModes(Spirv::Builder& builder) {
        (void)builder;
    }

    /// True when `mem` is handled as a platform-lowered stage I/O instruction.
    [[nodiscard]] virtual bool IsLoweredStageInst(const Spirv::Builder& builder,
                                                    const Ir::Inst& inst,
                                                    const Ir::MemInfo& mem) const {
        (void)builder;
        (void)inst;
        (void)mem;
        return false;
    }

    /// Hook for custom instruction support checks; sets `handled` to true when answered.
    [[nodiscard]] virtual bool CheckMemorySupported(Spirv::Builder& builder,
                                                    const Ir::Inst& inst,
                                                    const Ir::MemInfo& mem,
                                                    bool& handled) {
        (void)builder;
        (void)inst;
        (void)mem;
        handled = false;
        return true;
    }

    /// Hook for custom entry-variable materialization.
    [[nodiscard]] virtual bool TryMaterializeEntryVar(Spirv::Builder& builder, u32 entry_id,
                                                     u32 var, Ir::Type type,
                                                     Sirit::Id& out_id) {
        (void)builder;
        (void)entry_id;
        (void)var;
        (void)type;
        (void)out_id;
        return false;
    }

    /// Hook for custom deferred descriptor load emission.
    [[nodiscard]] virtual bool TryEmitLazyValue(Spirv::Builder& builder, u32 value_id) {
        (void)builder;
        (void)value_id;
        return false;
    }

    /// Hook for custom scalar/constant loads.
    [[nodiscard]] virtual bool TryEmitScalarLoad(Spirv::Builder& builder, const Ir::Inst& inst,
                                                 const Ir::MemInfo& mem, bool& handled) {
        (void)builder;
        (void)inst;
        (void)mem;
        handled = false;
        return true;
    }

    /// Hook for custom buffer loads (paged/formatted/resident).
    [[nodiscard]] virtual bool TryEmitBufferLoad(Spirv::Builder& builder, const Ir::Inst& inst,
                                                 const Ir::MemInfo& mem, bool& handled) {
        (void)builder;
        (void)inst;
        (void)mem;
        handled = false;
        return true;
    }

    /// Hook for custom buffer stores (paged/formatted/ring/hull-factor).
    [[nodiscard]] virtual bool TryEmitBufferStore(Spirv::Builder& builder, const Ir::Inst& inst,
                                                  const Ir::MemInfo& mem, bool& handled) {
        (void)builder;
        (void)inst;
        (void)mem;
        handled = false;
        return true;
    }

    /// Hook for custom buffer stride resolution.
    [[nodiscard]] virtual bool TryEmitBufferStride(Spirv::Builder& builder, const Ir::Inst& inst,
                                                   const Ir::MemInfo& mem, u32 slot,
                                                   Sirit::Id& out_id) {
        (void)builder;
        (void)inst;
        (void)mem;
        (void)slot;
        (void)out_id;
        return false;
    }

    /// Hook for custom shared memory / tessellation / swizzle ops.
    [[nodiscard]] virtual bool TryEmitShared(Spirv::Builder& builder, const Ir::Inst& inst,
                                             const Ir::MemInfo& mem, bool& handled) {
        (void)builder;
        (void)inst;
        (void)mem;
        handled = false;
        return true;
    }

    /// Hook for data-share counter append / consume operations.
    [[nodiscard]] virtual bool TryEmitDataShareCounter(Spirv::Builder& builder,
                                                       const Ir::Inst& inst,
                                                       const Ir::MemInfo& mem, bool append,
                                                       bool& handled) {
        (void)builder;
        (void)inst;
        (void)mem;
        (void)append;
        handled = false;
        return true;
    }

    /// Hook for custom image/sampler loading.
    [[nodiscard]] virtual bool TryLoadImage(Spirv::Builder& builder, const Ir::Inst& inst,
                                            const Ir::MemInfo& mem, u32 slot, Sirit::Id image_type,
                                            Sirit::Id& out_id) {
        (void)builder;
        (void)inst;
        (void)mem;
        (void)slot;
        (void)image_type;
        (void)out_id;
        return false;
    }

    [[nodiscard]] virtual bool TryLoadSampler(Spirv::Builder& builder, const Ir::Inst& inst,
                                              const Ir::MemInfo& mem, u32 slot,
                                              Sirit::Id& out_id) {
        (void)builder;
        (void)inst;
        (void)mem;
        (void)slot;
        (void)out_id;
        return false;
    }

    /// True if sampled image handles from this instruction must be decorated NonUniform.
    [[nodiscard]] virtual bool RequiresNonUniformSampledImage(
        const Spirv::Builder& builder, const Ir::Inst& inst, const Ir::MemInfo& mem) const {
        (void)builder;
        (void)inst;
        (void)mem;
        return false;
    }

    /// Hook for custom push-constant / table row word reading.
    [[nodiscard]] virtual bool TryReadSceneJitter(Spirv::Builder&, Sirit::Id&) {
        return false;
    }
    [[nodiscard]] virtual bool TryReadClipPlaneWord(Spirv::Builder&, u32, Sirit::Id&) {
        return false;
    }
    [[nodiscard]] virtual bool TryReadMotionParam(Spirv::Builder& builder, Sirit::Id& out_id) {
        (void)builder;
        (void)out_id;
        return false;
    }

    [[nodiscard]] virtual bool TryReadFlatUserData(Spirv::Builder& builder, u32 index,
                                                   Sirit::Id& out_id) {
        (void)builder;
        (void)index;
        (void)out_id;
        return false;
    }

    [[nodiscard]] virtual bool TryReadPushWord(Spirv::Builder& builder, u32 member,
                                               Sirit::Id& out_id) {
        (void)builder;
        (void)member;
        (void)out_id;
        return false;
    }

    [[nodiscard]] virtual bool TryGetCustomPushBlock(Spirv::Builder& builder, Sirit::Id& out_id) {
        (void)builder;
        (void)out_id;
        return false;
    }

    /// Hook for custom stage-output / export handling.
    [[nodiscard]] virtual bool TryEmitExport(Spirv::Builder& builder, const Ir::Block& block,
                                             const Ir::Inst& inst, const Ir::MemInfo& mem,
                                             bool& handled) {
        (void)builder;
        (void)block;
        (void)inst;
        (void)mem;
        handled = false;
        return true;
    }

    /// Hook for custom image atomic lowering.
    [[nodiscard]] virtual bool TryEmitImageAtomic(Spirv::Builder& builder, const Ir::Inst& inst,
                                                  const Ir::MemInfo& mem, bool& handled) {
        (void)builder;
        (void)inst;
        (void)mem;
        handled = false;
        return true;
    }

    /// Hook for custom user-data word loading.
    [[nodiscard]] virtual bool TryEmitUserDataWord(Spirv::Builder& builder, u32 index,
                                                   Sirit::Id& out_id) {
        (void)builder;
        (void)index;
        (void)out_id;
        return false;
    }

    /// Hook for custom flat table word loading.
    [[nodiscard]] virtual bool TryEmitFlatWord(Spirv::Builder& builder, u32 index,
                                               Sirit::Id& out_id) {
        (void)builder;
        (void)index;
        (void)out_id;
        return false;
    }

    /// Hook for custom word loads (e.g. paged or virtual-memory buffer/scalar dword loads).
    [[nodiscard]] virtual bool TryLoadWord(Spirv::Builder& builder, const Ir::Inst& inst,
                                           const Ir::MemInfo& mem, u32 slot,
                                           Sirit::Id byte_address, Sirit::Id& out_id) {
        (void)builder;
        (void)inst;
        (void)mem;
        (void)slot;
        (void)byte_address;
        (void)out_id;
        return false;
    }

    /// Hook for paged/custom dword buffer stores (called inside an active EXEC guard).
    [[nodiscard]] virtual bool TryEmitPagedBufferStore(Spirv::Builder& builder, u32 slot,
                                                       Sirit::Id byte_address, Sirit::Id value,
                                                       bool& handled) {
        (void)builder;
        (void)slot;
        (void)byte_address;
        (void)value;
        handled = false;
        return true;
    }
};

struct BackendOptions {
    u32 subgroup_size = 64;
    u32 spirv_magic = 0x07230203u;
    bool allow_image_mods = true;
    bool buffer_offsets = true;
    const Inject::Program* injection = nullptr;
    const CanonicalStageHints* upscale = nullptr;
    ISpirvCustomMemoryEmitter* custom_memory_emitter = nullptr;
};

struct BackendResult {
    bool ok = false;
    std::string reason;
    std::string detail;
    std::vector<u32> binary;
    bool uses_flat_ud = false;
};

/// Lower boundary: generates target shader code from neutral SSA IR + resource/stage descs.
class IShaderBackend {
public:
    virtual ~IShaderBackend() = default;
    [[nodiscard]] virtual std::string_view Name() const noexcept = 0;
    [[nodiscard]] virtual BackendResult Emit(
        const Ir::Program& ir, const Cfg::Program& cfg, const Cfg::Dominators& dominators,
        const Cfg::Tree& tree, std::span<const ResourceBindingDesc> resources,
        std::span<const u32> node_slots, std::span<const u32> node_sampler_slots,
        const StageInterfaceDesc& stage_interface, const BackendOptions& options) const = 0;
};

} // namespace GcnV2::Core
