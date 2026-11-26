// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: one JSON object (a line of BINE_SHADER_CATALOG) for a shader module. Shared by
// the layer and the offline tool (bine-shader-catalog), so both write the same schema.

#pragma once

#include <string>
#include <vector>

#include "shader_roles.h"
#include "spirv_info.h"

namespace BineShaderMods {

/// A module record: identity, interface, descriptors, instruction histogram, roles and reasons.
/// `pipeline` may be null; `replaced` marks a module a mod replaced in this run.
std::string ModuleJson(const ModuleInfo& module, const PipelineFacts* pipeline, bool replaced);

/// JSON pieces shared by the catalog and the frame records (BINE_SHADER_FRAMES).
void AppendJsonString(std::string& out, const std::string& value);
void AppendJsonKey(std::string& out, bool& first, const char* key);
void AppendRolesJson(std::string& out, bool& first, const std::vector<RoleVerdict>& roles);

} // namespace BineShaderMods
