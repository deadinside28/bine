// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT

#include "shader_json.h"

#include <cinttypes>
#include <cstdio>
#include <utility>

namespace BineShaderMods {

void AppendJsonString(std::string& out, const std::string& value) {
    out.push_back('"');
    for (const unsigned char character : value) {
        switch (character) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (character < 0x20) {
                char escape[8];
                std::snprintf(escape, sizeof(escape), "\\u%04x", character);
                out += escape;
            } else {
                out.push_back(static_cast<char>(character));
            }
            break;
        }
    }
    out.push_back('"');
}

void AppendJsonKey(std::string& out, bool& first, const char* key) {
    if (!first) {
        out.push_back(',');
    }
    first = false;
    AppendJsonString(out, key);
    out.push_back(':');
}

void AppendRolesJson(std::string& out, bool& first, const std::vector<RoleVerdict>& roles) {
    if (roles.empty()) {
        return;
    }
    AppendJsonKey(out, first, "roles");
    out.push_back('[');
    bool first_role = true;
    for (const RoleVerdict& role : roles) {
        if (!first_role) {
            out.push_back(',');
        }
        first_role = false;
        out.push_back('{');
        bool first_field = true;
        AppendJsonKey(out, first_field, "role");
        AppendJsonString(out, role.role);
        AppendJsonKey(out, first_field, "confidence");
        // Integer formatting: a game may set LC_NUMERIC, and "0,65" is not JSON.
        int percent = static_cast<int>(role.confidence * 100.0f + 0.5f);
        if (percent < 0) {
            percent = 0;
        }
        out += std::to_string(percent / 100);
        out.push_back('.');
        const int fraction = percent % 100;
        if (fraction < 10) {
            out.push_back('0');
        }
        out += std::to_string(fraction);
        if (!role.reasons.empty()) {
            AppendJsonKey(out, first_field, "reasons");
            out.push_back('[');
            bool first_reason = true;
            for (const std::string& reason : role.reasons) {
                if (!first_reason) {
                    out.push_back(',');
                }
                first_reason = false;
                AppendJsonString(out, reason);
            }
            out.push_back(']');
        }
        out.push_back('}');
    }
    out.push_back(']');
}

namespace {

void AppendString(std::string& out, const std::string& value) { AppendJsonString(out, value); }

void AppendKey(std::string& out, bool& first, const char* key) {
    AppendJsonKey(out, first, key);
}

void AppendIo(std::string& out, const ShaderIo& io) {
    out.push_back('{');
    bool first = true;
    if (io.location >= 0) {
        AppendKey(out, first, "location");
        out += std::to_string(io.location);
    }
    if (io.component >= 0) {
        AppendKey(out, first, "component");
        out += std::to_string(io.component);
    }
    if (io.builtin >= 0) {
        AppendKey(out, first, "builtin");
        AppendString(out, BuiltinName(io.builtin));
    }
    if (!io.name.empty()) {
        AppendKey(out, first, "name");
        AppendString(out, io.name);
    }
    if (!io.semantic.empty()) {
        AppendKey(out, first, "semantic");
        AppendString(out, io.semantic);
    }
    if (!io.type.empty()) {
        AppendKey(out, first, "type");
        AppendString(out, io.type);
    }
    if (io.width != 0) {
        AppendKey(out, first, "width");
        out += std::to_string(io.width);
    }
    out.push_back('}');
}

void AppendDescriptor(std::string& out, const Descriptor& descriptor) {
    out.push_back('{');
    bool first = true;
    AppendKey(out, first, "set");
    out += std::to_string(descriptor.set);
    AppendKey(out, first, "binding");
    out += std::to_string(descriptor.binding);
    AppendKey(out, first, "kind");
    AppendString(out, DescriptorKindName(descriptor.kind));
    if (!descriptor.dim.empty()) {
        AppendKey(out, first, "dim");
        AppendString(out, descriptor.dim);
    }
    if (!descriptor.image_format.empty()) {
        AppendKey(out, first, "format");
        AppendString(out, descriptor.image_format);
    }
    if (descriptor.depth) {
        AppendKey(out, first, "depth");
        out += "true";
    }
    if (descriptor.arrayed) {
        AppendKey(out, first, "arrayed");
        out += "true";
    }
    if (descriptor.runtime_array) {
        AppendKey(out, first, "runtime_array");
        out += "true";
    }
    if (descriptor.array_count != 0) {
        AppendKey(out, first, "array");
        out += std::to_string(descriptor.array_count);
    }
    if (descriptor.size != 0) {
        AppendKey(out, first, "size");
        out += std::to_string(descriptor.size);
    }
    if (descriptor.members != 0) {
        AppendKey(out, first, "members");
        out += std::to_string(descriptor.members);
    }
    if (descriptor.non_writable) {
        AppendKey(out, first, "readonly");
        out += "true";
    }
    if (descriptor.non_readable) {
        AppendKey(out, first, "writeonly");
        out += "true";
    }
    if (descriptor.reads != 0) {
        AppendKey(out, first, "reads");
        out += std::to_string(descriptor.reads);
    }
    if (descriptor.writes != 0) {
        AppendKey(out, first, "writes");
        out += std::to_string(descriptor.writes);
    }
    if (!descriptor.name.empty()) {
        AppendKey(out, first, "name");
        AppendString(out, descriptor.name);
    }
    out.push_back('}');
}

void AppendOps(std::string& out, const OpCounts& ops) {
    out.push_back('{');
    bool first = true;
    const std::pair<const char*, uint32_t> values[] = {
        {"total", ops.total},
        {"samples", ops.samples},
        {"fetches", ops.fetches},
        {"gathers", ops.gathers},
        {"image_queries", ops.image_queries},
        {"image_reads", ops.image_reads},
        {"image_writes", ops.image_writes},
        {"dot", ops.dot},
        {"matrix", ops.matrix},
        {"discard", ops.discard},
        {"derivatives", ops.derivatives},
        {"atomics", ops.atomics},
        {"barriers", ops.barriers},
        {"loops", ops.loops},
        {"branches", ops.branches},
        {"exp_log", ops.exp_log},
        {"clamps", ops.clamps},
        {"subgroup", ops.subgroup},
        {"ray_queries", ops.ray_queries},
        {"trace_rays", ops.trace_rays},
    };
    for (const auto& [key, value] : values) {
        AppendKey(out, first, key);
        out += std::to_string(value);
    }
    out.push_back('}');
}

void AppendRoles(std::string& out, const std::vector<RoleVerdict>& roles) {
    out.push_back('[');
    bool first_role = true;
    for (const RoleVerdict& role : roles) {
        if (!first_role) {
            out.push_back(',');
        }
        first_role = false;
        out.push_back('{');
        bool first_field = true;
        AppendKey(out, first_field, "role");
        AppendString(out, role.role);
        AppendKey(out, first_field, "confidence");
        // Integer formatting: a game may set LC_NUMERIC, and "0,65" is not JSON.
        int percent = static_cast<int>(role.confidence * 100.0f + 0.5f);
        if (percent < 0) {
            percent = 0;
        }
        out += std::to_string(percent / 100);
        out.push_back('.');
        const int fraction = percent % 100;
        if (fraction < 10) {
            out.push_back('0');
        }
        out += std::to_string(fraction);
        if (!role.reasons.empty()) {
            AppendKey(out, first_field, "reasons");
            out.push_back('[');
            bool first_reason = true;
            for (const std::string& reason : role.reasons) {
                if (!first_reason) {
                    out.push_back(',');
                }
                first_reason = false;
                AppendString(out, reason);
            }
            out.push_back(']');
        }
        out.push_back('}');
    }
    out.push_back(']');
}

void AppendList(std::string& out, bool& first, const char* key,
                const std::vector<ShaderIo>& items) {
    if (items.empty()) {
        return;
    }
    AppendKey(out, first, key);
    out.push_back('[');
    bool first_item = true;
    for (const ShaderIo& item : items) {
        if (!first_item) {
            out.push_back(',');
        }
        first_item = false;
        AppendIo(out, item);
    }
    out.push_back(']');
}

} // namespace

std::string ModuleJson(const ModuleInfo& module, const PipelineFacts* pipeline, bool replaced) {
    std::string out;
    out.reserve(768);
    out.push_back('{');
    bool first = true;
    AppendKey(out, first, "kind");
    AppendString(out, "module");
    AppendKey(out, first, "hash");
    char hash[32];
    std::snprintf(hash, sizeof(hash), "%016" PRIx64, module.hash);
    AppendString(out, hash);
    if (!module.name.empty()) {
        AppendKey(out, first, "name");
        AppendString(out, module.name);
    }
    AppendKey(out, first, "stage");
    AppendString(out, StageName(module.stage));
    if (!module.entry.empty()) {
        AppendKey(out, first, "entry");
        AppendString(out, module.entry);
    }
    if (module.entry_points > 1) {
        AppendKey(out, first, "entry_points");
        out += std::to_string(module.entry_points);
    }
    if (!module.source_language.empty()) {
        AppendKey(out, first, "source_language");
        AppendString(out, module.source_language);
    }
    if (!module.source_file.empty()) {
        AppendKey(out, first, "source_file");
        AppendString(out, module.source_file);
    }
    if (!module.strings.empty()) {
        AppendKey(out, first, "strings");
        out.push_back('[');
        bool first_string = true;
        for (const std::string& value : module.strings) {
            if (!first_string) {
                out.push_back(',');
            }
            first_string = false;
            AppendString(out, value);
        }
        out.push_back(']');
    }

    AppendList(out, first, "inputs", module.inputs);
    AppendList(out, first, "outputs", module.outputs);
    if (!module.descriptors.empty()) {
        AppendKey(out, first, "descriptors");
        out.push_back('[');
        bool first_descriptor = true;
        for (const Descriptor& descriptor : module.descriptors) {
            if (!first_descriptor) {
                out.push_back(',');
            }
            first_descriptor = false;
            AppendDescriptor(out, descriptor);
        }
        out.push_back(']');
    }

    AppendKey(out, first, "push_bytes");
    out += std::to_string(module.push_bytes);
    if (module.push_members != 0) {
        AppendKey(out, first, "push_members");
        out += std::to_string(module.push_members);
    }
    if (module.workgroup_bytes != 0) {
        AppendKey(out, first, "workgroup_bytes");
        out += std::to_string(module.workgroup_bytes);
    }
    if (module.local_size[0] != 0 || module.local_size[1] != 0 || module.local_size[2] != 0) {
        AppendKey(out, first, "local_size");
        out += "[" + std::to_string(module.local_size[0]) + "," +
               std::to_string(module.local_size[1]) + "," +
               std::to_string(module.local_size[2]) + "]";
    }
    AppendKey(out, first, "colors");
    out += std::to_string(module.color_outputs);
    AppendKey(out, first, "inputs_with_location");
    out += std::to_string(module.regular_inputs);
    if (module.frag_depth) {
        AppendKey(out, first, "frag_depth");
        out += "true";
    }
    if (module.frag_coord) {
        AppendKey(out, first, "frag_coord");
        out += "true";
    }
    if (module.vertex_index) {
        AppendKey(out, first, "vertex_index");
        out += "true";
    }
    if (module.instance_index) {
        AppendKey(out, first, "instance_index");
        out += "true";
    }
    if (module.position_output) {
        AppendKey(out, first, "position_output");
        out += "true";
    }
    if (module.point_size_output) {
        AppendKey(out, first, "point_size_output");
        out += "true";
    }
    if (module.ray_query) {
        AppendKey(out, first, "ray_query");
        out += "true";
    }
    if (module.ray_tracing) {
        AppendKey(out, first, "ray_tracing");
        out += "true";
    }
    if (module.acceleration_structure) {
        AppendKey(out, first, "acceleration_structure");
        out += "true";
    }
    AppendKey(out, first, "ops");
    AppendOps(out, module.ops);
    AppendKey(out, first, "roles");
    AppendRoles(out, Classify(module, pipeline));
    if (replaced) {
        AppendKey(out, first, "replaced");
        out += "true";
    }
    out.push_back('}');
    return out;
}

} // namespace BineShaderMods
