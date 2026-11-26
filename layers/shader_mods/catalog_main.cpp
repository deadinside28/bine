// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine-shader-catalog: the offline half of BINE_SHADER_CATALOG. Reads SPIR-V dumps (BINE_SHADER_DUMP
// output, or any directory of *.spv) and writes the same module lines the layer writes, plus a short
// role summary. It is built from the layer's own parser and role table, not a second implementation.
//
//   bine-shader-catalog CATALOG.jsonl DUMP_DIR [DUMP_DIR...]
//
// The summary goes to stdout; the module lines go to CATALOG.jsonl.

#include <xxhash.h>

#include "spirv_info.h"
#include "shader_roles.h"
#include "shader_json.h"

#include <vector>
#include <utility>
#include <unordered_set>
#include <string>
#include <set>
#include <map>
#include <fstream>
#include <filesystem>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cinttypes>
#include <cctype>
#include <algorithm>

namespace {

bool IsHashStem(const std::string& stem) {
    return stem.size() == 16 &&
           stem.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos;
}

std::string SanitizeStem(const std::string& text) {
    std::string stem;
    for (const char character : text) {
        if (stem.size() >= 200) {
            break;
        }
        const unsigned char value = static_cast<unsigned char>(character);
        stem.push_back((std::isalnum(value) || character == '_' || character == '-' ||
                        character == '.')
                           ? character
                           : '_');
    }
    return IsHashStem(stem) ? "n_" + stem : stem;
}

struct Entry {
    std::string path;
    uint64_t hash = 0;
    std::string name;
    BineShaderMods::ModuleInfo info;
};

bool ReadSpirv(const std::string& path, std::vector<uint32_t>* words) {
    std::error_code ec;
    const std::uintmax_t byte_len = std::filesystem::file_size(path, ec);
    if (ec || byte_len < 20u || (byte_len % sizeof(uint32_t)) != 0u ||
        byte_len > (uint64_t{1} << 30)) {
        return false;
    }
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (fp == nullptr) {
        return false;
    }
    words->resize(static_cast<size_t>(byte_len / sizeof(uint32_t)));
    const size_t nread = std::fread(words->data(), 1, static_cast<size_t>(byte_len), fp);
    std::fclose(fp);
    return nread == static_cast<size_t>(byte_len) && !words->empty() &&
           words->front() == 0x07230203u;
}

// --- reading back a catalog with BINE_SHADER_FRAMES lines -------------------------------------
//
// The schema is this tool's own (shader_catalog.cpp, shader_frames.cpp): the parser is not a
// general JSON reader, it only extracts the keys a frame_pipeline/module line always has. Frame
// reasons are strings and may contain any text; keys are searched with their quotes and colon.

bool FindKey(const std::string& line, const char* key, size_t* pos, size_t from = 0) {
    const size_t found = line.find(key, from);
    if (found == std::string::npos) {
        return false;
    }
    *pos = found + std::strlen(key);
    return true;
}

/// The first `delimiter` outside a JSON string (names may contain `]`, `}`, `{`).
size_t FindDelimiter(const std::string& text, size_t from, char delimiter) {
    bool in_string = false;
    bool escaped = false;
    for (size_t i = from; i < text.size(); ++i) {
        const char character = text[i];
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (character == '\\') {
                escaped = true;
            } else if (character == '"') {
                in_string = false;
            }
        } else if (character == '"') {
            in_string = true;
        } else if (character == delimiter) {
            return i;
        }
    }
    return std::string::npos;
}

bool ParseStringAt(const std::string& line, size_t pos, std::string* out) {
    while (pos < line.size() && line[pos] == ' ') {
        ++pos;
    }
    if (pos >= line.size() || line[pos] != '"') {
        return false;
    }
    ++pos;
    out->clear();
    for (; pos < line.size(); ++pos) {
        const char ch = line[pos];
        if (ch == '"') {
            return true;
        }
        if (ch != '\\' || pos + 1 >= line.size()) {
            out->push_back(ch);
            continue;
        }
        const char esc = line[++pos];
        if (esc == 'u') {
            if (pos + 4 < line.size()) {
                pos += 4;
            } else {
                pos = line.size();
            }
            out->push_back('?');
            continue;
        }
        constexpr std::string_view kEscKeys = "nrtbf";
        constexpr std::string_view kEscVals = "\n\r\t\b\f";
        const size_t kidx = kEscKeys.find(esc);
        out->push_back(kidx != std::string_view::npos ? kEscVals[kidx] : esc);
    }
    return false;
}

bool StringField(const std::string& line, const char* key, std::string* value) {
    size_t pos = 0;
    return FindKey(line, key, &pos) && ParseStringAt(line, pos, value);
}

bool UintField(const std::string& line, const char* key, uint64_t* value) {
    size_t pos = 0;
    if (!FindKey(line, key, &pos)) {
        return false;
    }
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(line.c_str() + pos, &end, 10);
    if (end == line.c_str() + pos) {
        return false;
    }
    *value = parsed;
    return true;
}

bool BoolField(const std::string& line, const char* key) {
    size_t pos = 0;
    return FindKey(line, key, &pos) && line.compare(pos, 4, "true") == 0;
}

struct RoleFact {
    std::string role;
    std::string confidence;
};

std::vector<RoleFact> RolesOf(const std::string& line) {
    std::vector<RoleFact> roles;
    size_t search = 0;
    size_t pos = 0;
    while (FindKey(line, "\"role\":", &pos, search)) {
        RoleFact fact;
        size_t value = pos;
        if (!ParseStringAt(line, value, &fact.role)) {
            break;
        }
        size_t confidence = 0;
        if (FindKey(line, "\"confidence\":", &confidence, pos)) {
            size_t begin = confidence;
            while (begin < line.size() && line[begin] == ' ') {
                ++begin;
            }
            const size_t end = line.find_first_of(",}", begin);
            if (end != std::string::npos) {
                fact.confidence = line.substr(begin, end - begin);
            }
        }
        roles.push_back(std::move(fact));
        search = (confidence != 0 ? confidence : pos) + 1;
    }
    return roles;
}

struct ShaderStage {
    std::string stage;
    std::string hash;
    std::string name;
};

/// `"<key>": [ { "stage": ..., "hash": ..., "name": ... }, ... ]` from a frame line.
std::vector<ShaderStage> StagesOf(const std::string& line, const char* key) {
    std::vector<ShaderStage> stages;
    const std::string marker = std::string(key) + ":[";
    size_t section = 0;
    if (!FindKey(line, marker.c_str(), &section)) {
        return stages;
    }
    const size_t end = FindDelimiter(line, section, ']');
    if (end == std::string::npos) {
        return stages;
    }
    const std::string array = line.substr(section, end - section);
    size_t pos = 0;
    while ((pos = FindDelimiter(array, pos, '{')) != std::string::npos) {
        const size_t close = FindDelimiter(array, pos + 1, '}');
        if (close == std::string::npos) {
            break;
        }
        const std::string object = array.substr(pos, close - pos + 1);
        ShaderStage stage;
        StringField(object, "\"stage\":", &stage.stage);
        StringField(object, "\"hash\":", &stage.hash);
        StringField(object, "\"name\":", &stage.name);
        if (!stage.hash.empty()) {
            stages.push_back(std::move(stage));
        }
        pos = close + 1;
    }
    return stages;
}

std::string RolesText(const std::vector<RoleFact>& roles) {
    std::string text;
    for (const RoleFact& role : roles) {
        if (!text.empty()) {
            text += ", ";
        }
        text += role.role;
        if (!role.confidence.empty()) {
            text += " " + role.confidence;
        }
    }
    return text;
}

struct ShaderRow {
    std::string hash;
    std::string name;
    std::string stage;
    std::map<std::string, std::string> roles; // role -> best confidence (or empty)
    std::set<std::string> placements;
};

void AddRole(ShaderRow* row, const std::string& role, const std::string& confidence) {
    if (role.empty()) {
        return;
    }
    auto it = row->roles.find(role);
    if (it == row->roles.end() || confidence > it->second) {
        row->roles[role] = confidence;
    }
}

std::string ArrayField(const std::string& line, const char* key) {
    size_t pos = 0;
    if (!FindKey(line, key, &pos)) {
        return {};
    }
    const size_t end = FindDelimiter(line, pos, ']');
    return end == std::string::npos ? std::string{} : line.substr(pos, end - pos);
}

int Summary(const std::string& path) {
    std::ifstream file(path);
    if (!file) {
        std::fprintf(stderr, "bine-shader-catalog: cannot read %s\n", path.c_str());
        return 1;
    }
    std::map<std::string, ShaderRow> rows;
    size_t modules = 0;
    size_t frame_lines = 0;
    std::string line;
    while (std::getline(file, line)) {
        if (line.find("\"kind\":\"module_name\"") != std::string::npos) {
            std::string hash, name;
            StringField(line, "\"hash\":", &hash);
            StringField(line, "\"name\":", &name);
            if (!hash.empty() && !name.empty()) {
                rows[hash].name = name;
            }
            continue;
        }
        if (line.find("\"kind\":\"module\"") != std::string::npos) {
            ++modules;
            std::string hash, name, stage;
            StringField(line, "\"hash\":", &hash);
            // `name` is a top-level field before `stage`; later objects also have `name`
            // (inputs, descriptors), so do not take the first one in the whole line.
            const size_t stage_pos = line.find("\"stage\":");
            const std::string head =
                stage_pos == std::string::npos ? line : line.substr(0, stage_pos);
            StringField(head, "\"name\":", &name);
            StringField(line, "\"stage\":", &stage);
            if (hash.empty()) {
                continue;
            }
            ShaderRow& row = rows[hash];
            row.hash = hash;
            if (!name.empty()) {
                row.name = name;
            }
            if (!stage.empty()) {
                row.stage = stage;
            }
            for (const RoleFact& role : RolesOf(line)) {
                AddRole(&row, role.role, role.confidence);
            }
            continue;
        }
        if (line.find("\"type\":\"frame_") == std::string::npos) {
            continue;
        }
        ++frame_lines;
        uint64_t frame = 0, pass = 0, passes = 0;
        UintField(line, "\"frame\":", &frame);
        const std::vector<RoleFact> roles = RolesOf(line);
        std::string placement;
        if (line.find("\"type\":\"frame_pipeline\"") != std::string::npos) {
            UintField(line, "\"pass\":", &pass);
            UintField(line, "\"passes\":", &passes);
            placement = "frame " + std::to_string(frame) + " pass " + std::to_string(pass) +
                        "/" + std::to_string(passes);
            std::string flags;
            if (BoolField(line, "\"final\":")) {
                flags += "final";
            }
            if (BoolField(line, "\"swapchain\":")) {
                flags += flags.empty() ? "swapchain" : ", swapchain";
            }
            const std::string extent = ArrayField(line, "\"extent\":[");
            if (!extent.empty()) {
                flags += flags.empty() ? extent : ", " + extent;
            }
            if (!flags.empty()) {
                placement += " (" + flags + ")";
            }
        } else if (line.find("\"type\":\"frame_dispatch\"") != std::string::npos) {
            placement = "frame " + std::to_string(frame) + " dispatch";
            uint64_t after_pass = 0;
            if (UintField(line, "\"after_pass\":", &after_pass) &&
                UintField(line, "\"passes\":", &passes)) {
                placement += " after pass " + std::to_string(after_pass) + "/" +
                             std::to_string(passes);
            }
            std::string flags;
            const std::string groups = ArrayField(line, "\"groups\":[");
            if (!groups.empty()) {
                flags += groups;
            }
            const std::string extent = ArrayField(line, "\"extent\":[");
            if (!extent.empty()) {
                flags += flags.empty() ? extent : " -> " + extent;
            }
            if (!flags.empty()) {
                placement += " (" + flags + ")";
            }
        } else {
            continue; // frame_pass: no shader stage of its own
        }
        const std::string role_text = RolesText(roles);
        if (!role_text.empty()) {
            placement += ": " + role_text;
        }
        const auto add = [&](const ShaderStage& stage) {
            ShaderRow& row = rows[stage.hash];
            row.hash = stage.hash;
            if (!stage.name.empty()) {
                row.name = stage.name;
            }
            if (!stage.stage.empty()) {
                row.stage = stage.stage;
            }
            row.placements.insert(placement);
            for (const RoleFact& role : roles) {
                AddRole(&row, role.role, role.confidence);
            }
        };
        for (const ShaderStage& stage : StagesOf(line, "\"stages\"")) {
            add(stage);
        }
        for (const ShaderStage& stage : StagesOf(line, "\"library_stages\"")) {
            add(stage);
        }
    }
    std::vector<const ShaderRow*> sorted;
    for (const auto& [hash, row] : rows) {
        (void)hash;
        sorted.push_back(&row);
    }
    std::sort(sorted.begin(), sorted.end(), [](const ShaderRow* a, const ShaderRow* b) {
        const std::string& left = a->name.empty() ? a->hash : a->name;
        const std::string& right = b->name.empty() ? b->hash : b->name;
        return left != right ? left < right : a->hash < b->hash;
    });
    const auto join_roles = [](const std::map<std::string, std::string>& role_map) {
        std::string text;
        for (const auto& [name_str, conf_str] : role_map) {
            if (!text.empty()) {
                text += ", ";
            }
            text += name_str;
            if (!conf_str.empty()) {
                text += ' ';
                text += conf_str;
            }
        }
        return text;
    };
    std::printf("%-40s %-10s %-60s %s\n", "shader", "stage", "roles", "frame placement");
    for (const ShaderRow* row : sorted) {
        std::string label = row->name.empty() ? row->hash : row->name;
        if (!row->name.empty() && row->name != row->hash) {
            label += " (" + row->hash + ")";
        }
        const std::string roles = join_roles(row->roles);
        std::string where;
        for (const std::string& placement : row->placements) {
            if (!where.empty()) {
                where += "; ";
            }
            where += placement;
        }
        std::printf("%-40.40s %-10.10s %-60.60s %s\n", label.c_str(),
                    row->stage.empty() ? "-" : row->stage.c_str(),
                    roles.empty() ? "unknown" : roles.c_str(),
                    where.empty() ? "not used in the recorded frames" : where.c_str());
    }
    std::printf("summary: %zu module(s), %zu shader(s), %zu frame line(s)\n", modules,
                sorted.size(), frame_lines);
    if (frame_lines == 0) {
        std::printf("no frame lines: run the game with BINE_SHADER_FRAMES=N[:K] and "
                    "BINE_SHADER_CATALOG=this file\n");
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--summary") == 0) {
        return Summary(argv[2]);
    }
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: bine-shader-catalog CATALOG.jsonl DUMP_DIR [DUMP_DIR...]\n"
                     "       bine-shader-catalog --summary CATALOG.jsonl\n"
                     "  the first form writes one JSON line per *.spv (module facts, roles and\n"
                     "  reasons); --summary reads a catalog written by the layer (BINE_SHADER_FRAMES\n"
                     "  adds frame lines) and prints shader -> roles + where in the frame\n");
        return 2;
    }
    const std::string output_path = argv[1];
    std::vector<Entry> entries;
    std::unordered_set<uint64_t> seen;
    size_t files = 0;
    size_t skipped = 0;
    for (int arg = 2; arg < argc; ++arg) {
        std::error_code error;
        const std::filesystem::path root = argv[arg];
        if (!std::filesystem::is_directory(root, error)) {
            std::fprintf(stderr, "bine-shader-catalog: %s is not a directory\n", argv[arg]);
            return 2;
        }
        for (const auto& item : std::filesystem::recursive_directory_iterator(
                 root, std::filesystem::directory_options::skip_permission_denied, error)) {
            if (!item.is_regular_file(error) || item.path().extension() != ".spv") {
                continue;
            }
            ++files;
            std::vector<uint32_t> words;
            if (!ReadSpirv(item.path().string(), &words)) {
                ++skipped;
                continue;
            }
            const uint64_t hash = XXH3_64bits(words.data(), words.size() * 4);
            if (!seen.insert(hash).second) {
                continue;
            }
            Entry entry;
            entry.path = item.path().string();
            entry.hash = hash;
            entry.info.hash = hash;
            if (!BineShaderMods::ParseSpirv(words.data(), words.size() * 4, &entry.info)) {
                ++skipped;
                continue;
            }
            const std::string stem = item.path().stem().string();
            entry.name = !IsHashStem(stem) ? stem : SanitizeStem(entry.info.source_file);
            entry.info.name = entry.name;
            entries.push_back(std::move(entry));
        }
    }

    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        return a.name != b.name ? a.name < b.name : a.hash < b.hash;
    });

    std::FILE* output = std::fopen(output_path.c_str(), "w");
    if (output == nullptr) {
        std::fprintf(stderr, "bine-shader-catalog: cannot write %s\n", output_path.c_str());
        return 1;
    }
    std::map<std::string, size_t> stages;
    std::map<std::string, size_t> roles;
    size_t weak = 0;
    for (const Entry& entry : entries) {
        const std::string line = BineShaderMods::ModuleJson(entry.info, nullptr, false);
        std::fwrite(line.data(), 1, line.size(), output);
        std::fputc('\n', output);
        ++stages[BineShaderMods::StageName(entry.info.stage)];
        const auto verdicts = BineShaderMods::Classify(entry.info, nullptr);
        bool strong = false;
        for (const auto& verdict : verdicts) {
            ++roles[verdict.role];
            strong = strong || verdict.confidence >= 0.5f;
        }
        weak += strong ? 0 : 1;
    }
    std::fclose(output);

    std::printf("modules: %zu (from %zu .spv files, %zu unreadable)\n", entries.size(), files,
                skipped);
    std::printf("stages:");
    for (const auto& [stage, count] : stages) {
        std::printf(" %s=%zu", stage.c_str(), count);
    }
    std::printf("\nroles (a module may have several):");
    std::vector<std::pair<std::string, size_t>> sorted_roles(roles.begin(), roles.end());
    std::sort(sorted_roles.begin(), sorted_roles.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    for (const auto& [role, count] : sorted_roles) {
        std::printf(" %s=%zu", role.c_str(), count);
    }
    std::printf("\nmodules without a role of confidence >= 0.5: %zu\n", weak);
    std::printf("catalog: %s\n", output_path.c_str());
    return 0;
}
