// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Platform-neutral auxiliary SPIR-V shader generators (rect/quad tessellation wrappers and
// emulated clip-distance fragment discard pass).
#pragma once

#include <span>
#include <utility>
#include <vector>

#include "common/types.h"

namespace GcnV2::Spirv {

#ifndef BINE_GCNV2_AUX_TESS_KIND_DEFINED
#define BINE_GCNV2_AUX_TESS_KIND_DEFINED
enum class AuxTessKind : u8 {
    QuadListTCS,
    RectListTCS,
    PassthroughTES,
};
#endif

[[nodiscard]] std::vector<u32> EmitAuxTessShader(AuxTessKind kind,
                                                 std::span<const u32> param_locations);

[[nodiscard]] std::vector<u32> EmitDiscardFragmentShader(
    std::span<const std::pair<u8, u8>> clip_components);

} // namespace GcnV2::Spirv
