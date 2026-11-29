// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Platform-neutral SPIR-V backend entry point for `bine_shader_core`.
#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/types.h"
#include "shader/core/shader_interfaces.h"

namespace GcnV2::Spirv {

#ifndef BINE_GCNV2_SPIRV_ERROR_DEFINED
#define BINE_GCNV2_SPIRV_ERROR_DEFINED 1
struct Error {
    std::string reason;
    std::string detail;
    bool uses_flat_ud = false;
};
#endif

[[nodiscard]] bool GenerateNeutral(const Ir::Program& program, const Cfg::Program& cfg,
                                   const Cfg::Dominators& dominators, const Cfg::Tree& tree,
                                   std::span<const Core::ResourceBindingDesc> resources,
                                   std::span<const u32> node_slots,
                                   std::span<const u32> node_sampler_slots,
                                   const Core::StageInterfaceDesc& stage_interface,
                                   const Core::BackendOptions& options, std::vector<u32>& out,
                                   Error* error = nullptr);

class SpirvBackend final : public Core::IShaderBackend {
public:
    [[nodiscard]] std::string_view Name() const noexcept override {
        return "spirv";
    }

    [[nodiscard]] Core::BackendResult Emit(
        const Ir::Program& ir, const Cfg::Program& cfg, const Cfg::Dominators& dominators,
        const Cfg::Tree& tree, std::span<const Core::ResourceBindingDesc> resources,
        std::span<const u32> node_slots, std::span<const u32> node_sampler_slots,
        const Core::StageInterfaceDesc& stage_interface,
        const Core::BackendOptions& options) const override;
};

} // namespace GcnV2::Spirv
