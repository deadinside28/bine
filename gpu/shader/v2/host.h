// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "bine/base.h"
#include "common/types.h"

namespace GcnV2 {

/// Host-provided policy hooks so `gpu/shader/v2/` stays decoupled from game profiles
/// and loader mod-registry symbols. Unset callbacks fall back to neutral defaults.
struct ShaderHostCallbacks {
    bool (*defer_lane_select)() = nullptr;
    bool (*lane_regions)() = nullptr;
    bool (*access_words)() = nullptr;
    bool (*export_f16_direct)() = nullptr;
    bool (*allow_image_mods)() = nullptr;
    bool (*defer_stats)() = nullptr;
    bool (*inject_active)() = nullptr;
    const char* (*mods_dir)() = nullptr;
    u32 (*spirv_header_magic)() = nullptr;
    bool (*enumerate_mod_folders)(std::vector<std::string>& folders) = nullptr;
    bool (*resolve_shader_alias)(std::string_view alias, std::string_view stage, u64& hash) = nullptr;
};

void SetShaderHostCallbacks(const ShaderHostCallbacks& callbacks);
[[nodiscard]] const ShaderHostCallbacks& GetShaderHostCallbacks();

[[nodiscard]] inline bool V2EnvOn(const char* name) noexcept {
    return bine_env_on(nullptr, name) != 0;
}

[[nodiscard]] inline bool V2EnvOff(const char* name) noexcept {
    return bine_env_off(nullptr, name) != 0;
}

} // namespace GcnV2
