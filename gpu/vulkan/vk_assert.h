// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine vulkan: platform-neutral fatal invariant checks for BineCore's Vulkan backend.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>

#include <fmt/format.h>

#include "common/logging/log.h"

namespace BineCore::Vulkan::Detail {

[[noreturn]] inline void FailInvariant(const char* file, int line, std::string&& message) {
    ::Common::Log::Write(::Common::Log::Class::Render_Vulkan, ::Common::Log::Level::critical, file,
                         line, std::string{message});
    std::fprintf(stderr, "[BineCore Vulkan FATAL] %s:%d: %s\n", file ? file : "<unknown>", line,
                 message.c_str());
    std::fflush(stderr);
    std::abort();
}

} // namespace BineCore::Vulkan::Detail

#define BINE_VK_ASSERT(expr)                                                                       \
    do {                                                                                           \
        if (expr) [[likely]] {                                                                     \
            break;                                                                                 \
        }                                                                                          \
        ::BineCore::Vulkan::Detail::FailInvariant(__FILE__, __LINE__,                                        \
                                        fmt::format("Assertion failed: {}", #expr));               \
    } while (false)

#define BINE_VK_ASSERT_MSG(expr, ...)                                                              \
    do {                                                                                           \
        if (expr) [[likely]] {                                                                     \
            break;                                                                                 \
        }                                                                                          \
        ::BineCore::Vulkan::Detail::FailInvariant(__FILE__, __LINE__, fmt::format(__VA_ARGS__));             \
    } while (false)
