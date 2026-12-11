// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: the implicit layer's activation profile (implicit_profile.h).

#include "implicit_profile.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#if defined(__linux__)
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "layer_state.h"

namespace BineShaderMods::ImplicitProfile {

namespace {

struct Profile {
    bool initialized = false;
    bool found = false;
    bool enabled = false;
    bool disabled_by_env = false;
    bool explicit_env = false;
    std::string path;
    std::string source = "none"; // written once by Load(), read without a lock afterwards
    std::map<std::string, std::string, std::less<>> values;
    // Load() runs under call_once; DisableDuplicateInsertion() may still flip `enabled` from
    // another thread while Active() reads it via `enabled_atomic`. `duplicate` is a separate
    // atomic because Source() must return a pointer that is never invalidated by rewriting a
    // std::string.
    std::mutex runtime_mutex;
    std::atomic<bool> initialized_atomic{false};
    std::atomic<bool> enabled_atomic{false};
    std::atomic<bool> duplicate{false};
};

Profile& State() {
    static Profile profile;
    return profile;
}

std::once_flag once;

bool Set(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && value[0] != '\0';
}

bool DisableSet(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return false;
    }
    // "0" is the documented way to keep the layer on for one process despite a global default.
    return std::strcmp(value, "0") != 0;
}

bool ExplicitEnvironment() {
    static const char* const names[] = {
        "BINE_SHADER_MODS_LAYER", "BINE_FRAME_PIPELINE_PLUGIN", "BINE_SHADER_CATALOG",
        "BINE_SHADER_FRAMES",     "BINE_SHADER_DUMP",           "BINE_SHADER_MODS",
        "BINE_SCALE_MODE",        "BINE_RENDER_SCALE",
    };
    for (const char* name : names) {
        if (Set(name)) {
            return true;
        }
    }
    return false;
}

std::string Trim(const std::string& text) {
    size_t begin = 0;
    size_t end = text.size();
    while (begin < end && (text[begin] == ' ' || text[begin] == '\t' || text[begin] == '\r')) {
        ++begin;
    }
    while (end > begin && (text[end - 1] == ' ' || text[end - 1] == '\t' || text[end - 1] == '\r')) {
        --end;
    }
    return text.substr(begin, end - begin);
}

/// A file name component built from external input: no separators, no parent references.
bool SafeName(const std::string& name) {
    if (name.empty() || name.size() > 200 || name == "." || name == "..") {
        return false;
    }
    for (const char character : name) {
        const bool safe = (character >= 'a' && character <= 'z') ||
                          (character >= 'A' && character <= 'Z') ||
                          (character >= '0' && character <= '9') || character == '.' ||
                          character == '_' || character == '-' || character == '+';
        if (!safe) {
            return false;
        }
    }
    return name.find("..") == std::string::npos;
}

std::string ConfigDir() {
    if (const char* value = std::getenv("BINE_MODS_CONFIG_DIR"); value != nullptr && value[0] != '\0') {
        return value;
    }
    if (const char* value = std::getenv("XDG_CONFIG_HOME"); value != nullptr && value[0] != '\0') {
        return std::string{value} + "/bine/games";
    }
    if (const char* value = std::getenv("HOME"); value != nullptr && value[0] != '\0') {
        return std::string{value} + "/.config/bine/games";
    }
    return {};
}

std::string BaseName(const std::string& path) {
    // Both separators: Wine/Proton put a Windows path (C:\Games\game.exe) into argv[0].
    const size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

std::string ExecutablePath() {
#if defined(__linux__)
    char buffer[4096];
    const ssize_t length = readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
    if (length > 0) {
        buffer[length] = '\0';
        return buffer;
    }
#endif
    return {};
}

/// argv[0] from /proc/self/cmdline: Wine keeps the Windows executable name there when the Linux
/// process is wine/proton/preloader (the meaningful name is not /proc/self/exe).
std::string FirstArgument() {
    std::ifstream file{"/proc/self/cmdline", std::ios::binary};
    if (!file) {
        return {};
    }
    std::string argument;
    std::getline(file, argument, '\0');
    return argument;
}

char AsciiLower(char character) {
    return character >= 'A' && character <= 'Z' ? static_cast<char>(character - 'A' + 'a')
                                                : character;
}

bool EqualsIgnoreCase(const std::string& left, const std::string& right) {
    if (left.size() != right.size()) {
        return false;
    }
    for (size_t i = 0; i < left.size(); ++i) {
        if (AsciiLower(left[i]) != AsciiLower(right[i])) {
            return false;
        }
    }
    return true;
}

std::string StripExeExtension(const std::string& name) {
    if (name.size() > 4 && EqualsIgnoreCase(name.substr(name.size() - 4), ".exe")) {
        return name.substr(0, name.size() - 4);
    }
    return name;
}

bool WineLike(const std::string& name) {
    const char* const prefixes[] = {"wine", "proton", "preloader"};
    for (const char* prefix : prefixes) {
        bool matches = true;
        for (size_t i = 0; prefix[i] != '\0'; ++i) {
            if (i >= name.size() || AsciiLower(name[i]) != prefix[i]) {
                matches = false;
                break;
            }
        }
        if (matches) {
            return true;
        }
    }
    return false;
}

void AddName(std::vector<std::string>* names, const std::string& name) {
    if (SafeName(name) && std::find(names->begin(), names->end(), name) == names->end()) {
        names->push_back(name);
    }
}

std::vector<std::string> CandidateExeNames() {
    std::vector<std::string> exes;
    const std::string executable = ExecutablePath();
    const std::string exe_name = BaseName(executable);
    auto push_exe = [&](const std::string& value) {
        if (!value.empty() && std::find(exes.begin(), exes.end(), value) == exes.end()) {
            exes.push_back(value);
        }
    };
    if (WineLike(exe_name)) {
        const std::string argument = BaseName(FirstArgument());
        if (!argument.empty()) {
            push_exe(argument);
            const std::string stem = StripExeExtension(argument);
            if (stem != argument) {
                push_exe(stem);
            }
        }
    }
    push_exe(exe_name);
    const std::string exe_stem = StripExeExtension(exe_name);
    if (exe_stem != exe_name) {
        push_exe(exe_stem);
    }
    return exes;
}

std::vector<std::string> CandidateNames() {
    std::vector<std::string> names;
    // Steam sets SteamAppId for the running game and SteamGameId in some launch paths.
    for (const char* variable : {"SteamAppId", "SteamGameId"}) {
        const char* value = std::getenv(variable);
        if (value != nullptr && value[0] != '\0') {
            AddName(&names, std::string{"steam_"} + value + ".conf");
        }
    }
    const std::string executable = ExecutablePath();
    const std::string exe_name = BaseName(executable);
    AddName(&names, "exe_" + exe_name + ".conf");
    if (WineLike(exe_name)) {
        const std::string argument = BaseName(FirstArgument());
        if (!argument.empty()) {
            AddName(&names, "exe_" + argument + ".conf");
            const std::string stem = StripExeExtension(argument);
            if (stem != argument) {
                AddName(&names, "exe_" + stem + ".conf");
                AddName(&names, stem + ".conf");
            } else {
                AddName(&names, "exe_" + argument + ".exe.conf");
                AddName(&names, argument + ".conf");
            }
        }
    } else if (!exe_name.empty()) {
        const std::string stem = StripExeExtension(exe_name);
        AddName(&names, stem + ".conf");
    }
    return names;
}

std::vector<std::string> SplitCommaValues(const std::string& text) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= text.size()) {
        const size_t comma = text.find(',', start);
        const std::string item =
            Trim(comma == std::string::npos ? text.substr(start) : text.substr(start, comma - start));
        if (!item.empty()) {
            out.push_back(item);
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return out;
}

std::string FindProfileByMetadata(const std::string& directory) {
#if defined(__linux__)
    std::vector<std::string> steam_ids;
    for (const char* variable : {"SteamAppId", "SteamGameId"}) {
        const char* value = std::getenv(variable);
        if (value != nullptr && value[0] != '\0') {
            const std::string trimmed = Trim(value);
            if (!trimmed.empty() &&
                std::find(steam_ids.begin(), steam_ids.end(), trimmed) == steam_ids.end()) {
                steam_ids.push_back(trimmed);
            }
        }
    }
    const std::vector<std::string> exe_candidates = CandidateExeNames();
    if (steam_ids.empty() && exe_candidates.empty()) {
        return {};
    }
    DIR* dir = opendir(directory.c_str());
    if (dir == nullptr) {
        return {};
    }
    constexpr size_t kMaxScannedProfiles = 256;
    std::vector<std::string> files;
    while (files.size() < kMaxScannedProfiles) {
        const dirent* entry = readdir(dir);
        if (entry == nullptr) {
            break;
        }
        const std::string name = entry->d_name;
        if (name.empty() || name[0] == '.' || name.size() <= 5 ||
            name.compare(name.size() - 5, 5, ".conf") != 0) {
            continue;
        }
        const std::string path = directory + "/" + name;
        struct stat st{};
        if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
            continue;
        }
        files.push_back(name);
    }
    closedir(dir);
    std::sort(files.begin(), files.end());

    std::string steam_match;
    std::string exe_match;
    for (const std::string& name : files) {
        const std::string path = directory + "/" + name;
        std::ifstream file{path};
        if (!file) {
            continue;
        }
        std::string line;
        for (int lineno = 0; lineno < 64 && std::getline(file, line); ++lineno) {
            line = Trim(line);
            if (line.empty() || line[0] == '#') {
                continue;
            }
            const size_t equals = line.find('=');
            if (equals == std::string::npos) {
                continue;
            }
            const std::string key = Trim(line.substr(0, equals));
            const std::string value = Trim(line.substr(equals + 1));
            if (value.empty()) {
                continue;
            }
            if ((key == "steam_id" || key == "match_steam_id" || key == "steam_app_id") &&
                steam_match.empty() && !steam_ids.empty()) {
                for (const std::string& candidate : SplitCommaValues(value)) {
                    if (std::find(steam_ids.begin(), steam_ids.end(), candidate) != steam_ids.end()) {
                        steam_match = path;
                        break;
                    }
                }
            } else if ((key == "exe" || key == "match_exe") && exe_match.empty() &&
                       !exe_candidates.empty()) {
                for (const std::string& candidate : SplitCommaValues(value)) {
                    const std::string candidate_stem = StripExeExtension(BaseName(candidate));
                    const std::string candidate_base = BaseName(candidate);
                    for (const std::string& actual : exe_candidates) {
                        if (EqualsIgnoreCase(actual, candidate_base) ||
                            EqualsIgnoreCase(actual, candidate_stem)) {
                            exe_match = path;
                            break;
                        }
                    }
                    if (!exe_match.empty()) {
                        break;
                    }
                }
            }
            if (!steam_match.empty()) {
                return steam_match;
            }
        }
    }
    return exe_match;
#else
    (void)directory;
    return {};
#endif
}

bool ParseEnabled(const std::string& value) {
    return value == "1" || value == "true" || value == "yes" || value == "on";
}

void ParseProfile(Profile* profile, const std::string& path) {
    std::ifstream file{path};
    if (!file) {
        return;
    }
    std::string line;
    bool any_key = false;
    bool enabled_set = false;
    bool enabled = true;
    while (std::getline(file, line)) {
        line = Trim(line);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const size_t equals = line.find('=');
        if (equals == std::string::npos) {
            Log("bine-shader-mods: profile %s: ignoring line without '='\n", path.c_str());
            continue;
        }
        const std::string key = Trim(line.substr(0, equals));
        const std::string value = Trim(line.substr(equals + 1));
        if (key.empty()) {
            continue;
        }
        if (key == "enabled") {
            enabled_set = true;
            enabled = ParseEnabled(value);
            if (!enabled && value != "0" && value != "false" && value != "no" && value != "off") {
                Log("bine-shader-mods: profile %s: unknown enabled=%s, layer stays off\n",
                    path.c_str(), value.c_str());
            }
            any_key = true;
            continue;
        }
        if (value.empty()) {
            profile->values.erase(key);
            continue;
        }
        profile->values[key] = value;
        any_key = true;
    }
    // A file with only comments does not silently turn the layer on for that game.
    profile->enabled = (enabled_set ? enabled : true) && any_key;
}

bool FindProfile(Profile* profile, const std::string& directory) {
    for (const std::string& name : CandidateNames()) {
        const std::string path = directory + "/" + name;
        std::ifstream probe{path};
        if (!probe) {
            continue;
        }
        probe.close();
        profile->found = true;
        profile->path = path;
        ParseProfile(profile, path);
        return true;
    }
    const std::string metadata_path = FindProfileByMetadata(directory);
    if (!metadata_path.empty()) {
        profile->found = true;
        profile->path = metadata_path;
        ParseProfile(profile, metadata_path);
        return true;
    }
    return false;
}

void Load(Profile* profile) {
    profile->initialized = true;
    if (DisableSet("DISABLE_BINE_MODS") || DisableSet("BINE_SHADER_MODS_LAYER_DISABLE")) {
        profile->disabled_by_env = true;
        profile->source = "disable";
        Log("bine-shader-mods: layer disabled by DISABLE_BINE_MODS/"
            "BINE_SHADER_MODS_LAYER_DISABLE\n");
        return;
    }
    const bool explicit_env = ExplicitEnvironment();
    profile->explicit_env = explicit_env;
    // The profile is parsed even in environment mode: an explicit variable overrides only its own
    // key (Lookup), while the game profile still supplies the keys the environment does not set
    // (plugin, plugin_mode, intercept_roles, ...). This is what docs/FRAME_PIPELINE_SDK.md
    // promises: "any explicit variable overrides the profile value", not "any variable disables
    // the profile".
    const std::string directory = ConfigDir();
    const bool found = !directory.empty() && FindProfile(profile, directory);
    if (explicit_env) {
        profile->enabled = true; // an explicit BINE_* variable means the old env mode, profile or not
        if (found) {
            profile->source = "env+profile:" + profile->path;
            Log("bine-shader-mods: explicit environment; profile %s: layer active\n",
                profile->path.c_str());
        } else {
            profile->source = "env";
        }
        return;
    }
    if (directory.empty()) {
        profile->source = "none";
        Log("bine-shader-mods: no explicit environment and no profile directory; "
            "layer inactive\n");
        return;
    }
    if (!found) {
        profile->source = "none";
        Log("bine-shader-mods: no explicit environment and no profile in %s; layer inactive\n",
            directory.c_str());
        return;
    }
    profile->source = "profile:" + profile->path;
    Log("bine-shader-mods: profile %s: %s\n", profile->path.c_str(),
        profile->enabled ? "layer active" : "layer off");
}

} // namespace

void Initialize() {
    if (State().initialized_atomic.load(std::memory_order_acquire)) {
        return;
    }
    std::call_once(once, [] {
        Profile& state = State();
        Load(&state);
        state.enabled_atomic.store(state.enabled, std::memory_order_relaxed);
        state.initialized_atomic.store(true, std::memory_order_release);
    });
}

bool Active() {
    if (!State().initialized_atomic.load(std::memory_order_acquire)) {
        Initialize();
    }
    return State().enabled_atomic.load(std::memory_order_acquire);
}

void DisableDuplicateInsertion() {
    Initialize();
    bool changed = false;
    {
        std::scoped_lock guard{State().runtime_mutex};
        if (State().enabled) {
            State().enabled = false;
            State().enabled_atomic.store(false, std::memory_order_release);
            State().duplicate.store(true, std::memory_order_release);
            changed = true;
        }
    }
    if (changed) {
        Log("bine-shader-mods: the layer is inserted twice (explicit and implicit manifest); "
            "interception is off for this process\n");
    }
}

const char* Value(const char* profile_key) {
    Initialize();
    if (profile_key == nullptr) {
        return nullptr;
    }
    const auto it = State().values.find(profile_key);
    return it != State().values.end() ? it->second.c_str() : nullptr;
}

const char* Lookup(const char* env_name, const char* profile_key) {
    Initialize();
    if (env_name != nullptr) {
        const char* value = std::getenv(env_name);
        if (value != nullptr && value[0] != '\0') {
            return value;
        }
    }
    return Value(profile_key);
}

const char* Source() {
    Initialize();
    // `source` is written once by Load() (call_once) and never mutated afterwards; duplicate
    // insertion has its own atomic flag so this function never returns a dangling c_str().
    if (State().duplicate.load(std::memory_order_acquire)) {
        return "duplicate";
    }
    return State().source.c_str();
}

const char* ProfilePath() {
    Initialize();
    return State().found ? State().path.c_str() : nullptr;
}

const char* ConfigDirectory() {
    static const std::string directory = ConfigDir();
    return directory.empty() ? nullptr : directory.c_str();
}

const char* SuggestedProfilePath() {
    Initialize();
    if (State().found) {
        return State().path.c_str();
    }
    static const std::string path = [] {
        const std::string directory = ConfigDir();
        if (directory.empty()) {
            return std::string{};
        }
        const std::vector<std::string> names = CandidateNames();
        if (!names.empty()) {
            return directory + "/" + names.front();
        }
        const std::string executable = BaseName(ExecutablePath());
        return executable.empty() ? std::string{} : directory + "/exe_" + executable + ".conf";
    }();
    return path.empty() ? nullptr : path.c_str();
}

} // namespace BineShaderMods::ImplicitProfile
