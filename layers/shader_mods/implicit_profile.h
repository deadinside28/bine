// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: zero-launch-options activation. The implicit layer manifest
// (VkLayer_bine_implicit.json) has no enable_environment, so the loader loads the layer into every
// Vulkan application. ImplicitProfile decides whether the layer does anything at all:
//
//   1. DISABLE_BINE_MODS=1 or BINE_SHADER_MODS_LAYER_DISABLE=1 -> inactive.
//   2. any of the explicit BINE_* variables below -> active in the classic environment mode
//      (an old VkLayer_bine_shader_mods.json workflow keeps working unchanged); a matching game
//      profile is still parsed, and only the keys the environment sets are overridden.
//   3. otherwise a per-game profile <config>/bine/games/steam_<AppId>.conf or exe_<name>.conf
//      (key=value, '#' starts a comment) activates the layer for that game only.
//
// Every consumer reads its setting through Lookup(env_name, profile_key): an explicit environment
// variable always wins over the profile. With no profile and no variables Active() is false and
// bine_shader_mods.cpp returns the next layer's function pointers for the hot commands, so an
// unrelated application pays for one instance/device creation, not per draw.

#pragma once

namespace BineShaderMods::ImplicitProfile {

/// Reads the environment and the profile once; safe to call from any thread and any entry point.
void Initialize();

/// The same library was inserted twice (the explicit and the implicit manifest both enabled):
/// running the layer twice over one process would recurse through the next-layer pointers, so the
/// duplicate insertion turns interception off instead.
void DisableDuplicateInsertion();

/// Whether the layer has any work to do in this process.
bool Active();

/// The profile's key/value (empty when no profile or the key is absent).
const char* Value(const char* profile_key);

/// `env_name` when set and non-empty, else the profile's `profile_key` (null when neither is set).
/// The returned pointer stays valid for the rest of the process.
const char* Lookup(const char* env_name, const char* profile_key);

/// "env", "env+profile:<path>", "profile:<path>", "disable", "duplicate" or "none"
/// (diagnostics and the profile test).
const char* Source();

/// The profile that was found, if any.
const char* ProfilePath();

/// The directory profiles are read from (`BINE_MODS_CONFIG_DIR`, XDG or ~/.config/bine/games);
/// null when the environment has no home at all.
const char* ConfigDirectory();

/// The path a menu save should write: the active profile, else the first candidate name
/// (steam_<AppId>.conf or exe_<basename>.conf) in ConfigDirectory(). Null when there is nowhere
/// to write.
const char* SuggestedProfilePath();

} // namespace BineShaderMods::ImplicitProfile
