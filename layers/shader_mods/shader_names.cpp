// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT

#include "shader_names.h"

#include <cctype>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace BineShaderMods::Names {

namespace {

std::mutex mutex;
std::unordered_map<uint64_t, std::string> stem_of;                 // hash -> name
std::unordered_multimap<std::string, uint64_t> hashes_of;          // name -> hashes
std::unordered_map<VkShaderModule, uint64_t> module_hashes;

bool IsHashStem(const std::string& stem) {
    return stem.size() == 16 &&
           stem.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos;
}

} // namespace

std::string Stem(const char* name) {
    std::string stem;
    for (const char* c = name; c != nullptr && *c != '\0' && stem.size() < 200; ++c) {
        const unsigned char ch = static_cast<unsigned char>(*c);
        stem.push_back(std::isalnum(ch) || ch == '_' || ch == '-' || ch == '.' ? char(ch) : '_');
    }
    // A name that looks like a hash would shadow the hash files.
    return IsHashStem(stem) ? "n_" + stem : stem;
}

std::string InChain(const void* pnext) {
    for (auto* node = static_cast<const VkBaseInStructure*>(pnext); node; node = node->pNext) {
        if (node->sType != VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT) {
            continue;
        }
        const auto* info = reinterpret_cast<const VkDebugUtilsObjectNameInfoEXT*>(node);
        if (info->pObjectName != nullptr && info->pObjectName[0] != '\0') {
            return Stem(info->pObjectName);
        }
    }
    return {};
}

std::string InSpirv(const uint32_t* code, size_t bytes) {
    constexpr uint32_t OpSource = 3, OpString = 7, OpFunction = 54;
    const size_t words = bytes / 4;
    if (code == nullptr || words < 5 || code[0] != 0x07230203u) {
        return {};
    }
    std::unordered_map<uint32_t, std::string> strings;
    for (size_t at = 5; at < words;) {
        const uint32_t count = code[at] >> 16;
        const uint32_t opcode = code[at] & 0xffffu;
        if (count == 0 || at + count > words || opcode == OpFunction) {
            break; // the debug section is before the functions
        }
        if (opcode == OpString && count >= 3) {
            const char* text = reinterpret_cast<const char*>(&code[at + 2]);
            strings[code[at + 1]] = std::string(text, strnlen(text, (count - 2) * 4));
        } else if (opcode == OpSource && count >= 4) {
            const auto it = strings.find(code[at + 3]); // SourceLanguage, Version, File
            return it != strings.end() ? Stem(it->second.c_str()) : std::string{};
        }
        at += count;
    }
    return {};
}

void Note(uint64_t hash, const std::string& stem) {
    if (stem.empty()) {
        return;
    }
    std::scoped_lock lock{mutex};
    auto [it, added] = stem_of.try_emplace(hash, stem);
    if (!added) {
        if (it->second == stem) {
            return;
        }
        // Renamed: the old name no longer stands for this module.
        const auto [first, last] = hashes_of.equal_range(it->second);
        for (auto old = first; old != last; ++old) {
            if (old->second == hash) {
                hashes_of.erase(old);
                break;
            }
        }
        it->second = stem;
    }
    hashes_of.emplace(stem, hash);
}

std::string Of(uint64_t hash) {
    std::scoped_lock lock{mutex};
    const auto it = stem_of.find(hash);
    return it != stem_of.end() ? it->second : std::string{};
}

std::vector<uint64_t> HashesOf(const std::string& stem) {
    if (IsHashStem(stem)) {
        return {std::strtoull(stem.c_str(), nullptr, 16)};
    }
    std::scoped_lock lock{mutex};
    std::vector<uint64_t> hashes;
    const auto [first, last] = hashes_of.equal_range(stem);
    for (auto it = first; it != last; ++it) {
        hashes.push_back(it->second);
    }
    return hashes;
}

void NoteModule(VkShaderModule module, uint64_t hash) {
    std::scoped_lock lock{mutex};
    module_hashes[module] = hash;
}

void ForgetModule(VkShaderModule module) {
    std::scoped_lock lock{mutex};
    module_hashes.erase(module);
}

uint64_t ModuleHash(VkShaderModule module) {
    std::scoped_lock lock{mutex};
    const auto it = module_hashes.find(module);
    return it != module_hashes.end() ? it->second : 0;
}

} // namespace BineShaderMods::Names
