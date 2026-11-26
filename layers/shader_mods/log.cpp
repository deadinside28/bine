// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT

#include <cstdlib>
#include <mutex>
#include <cstdarg>
#include <cstdio>

#include "layer_state.h"

namespace BineShaderMods {

void Log(const char* format, ...) {
    static std::FILE* const out = [] {
        const char* path = std::getenv("BINE_SHADER_MODS_LOG");
        std::FILE* file = path != nullptr && path[0] != '\0' ? std::fopen(path, "a") : nullptr;
        return file != nullptr ? file : stderr;
    }();
    static std::mutex log_mutex;
    std::scoped_lock lock{log_mutex};
    va_list args;
    va_start(args, format);
    std::vfprintf(out, format, args);
    va_end(args);
    std::fflush(out);
}

} // namespace BineShaderMods
