// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: stable shader names. A SPIR-V hash changes whenever the frontend's translator
// does (another DXVK version, another bine build); the game's own shader does not. The name a mod
// is found by (dir/<name>.spv, before dir/<hash>.spv) comes from standard places, in this order: a
// debug-utils name (a VkDebugUtilsObjectNameInfoEXT in the pNext chain of a pipeline stage, or
// vkSetDebugUtilsObjectNameEXT on a shader module), else the file name of the module's own
// OpSource. DXVK writes the game shader's hash there ("FS_<SHA-1 of the DXBC>"): no frontend
// patch and no table between versions. bine's own frontend does the same for its GCN programs.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

namespace BineShaderMods::Names {

/// The shader-module name a VkDebugUtilsObjectNameInfoEXT in `pnext` gives, as a file stem
/// (characters outside [A-Za-z0-9_.-] become '_'); empty without one.
std::string InChain(const void* pnext);
/// `name` as a file stem (see InChain).
std::string Stem(const char* name);
/// The file name of the module's OpSource (its OpString), as a file stem; empty without one.
/// Frontends put the game shader's own identity there: DXVK writes "VS_/FS_/CS_<SHA-1 of the
/// DXBC>", which does not change with the DXVK version.
std::string InSpirv(const uint32_t* code, size_t bytes);

/// The module with SPIR-V `hash` is called `stem` (both directions are kept).
void Note(uint64_t hash, const std::string& stem);
/// The stem of `hash`, empty when the frontend never named it.
std::string Of(uint64_t hash);
/// The hashes a mod file stem stands for: the hash itself for 16 hex digits, else the modules
/// with that name.
std::vector<uint64_t> HashesOf(const std::string& stem);

/// Shader modules by handle (vkSetDebugUtilsObjectNameEXT names a handle, mods go by hash).
void NoteModule(VkShaderModule module, uint64_t hash);
void ForgetModule(VkShaderModule module);
/// The hash of a module created through the layer; 0 when unknown.
uint64_t ModuleHash(VkShaderModule module);

} // namespace BineShaderMods::Names
