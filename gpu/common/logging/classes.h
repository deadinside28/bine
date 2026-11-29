// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine core: the log classes the core itself emits. The list is built from the LOG_* call sites
// in this repository, not from another emulator's class table; a frontend or module that logs
// more categories keeps its own list next to its own logger.
#pragma once

namespace Common {
namespace Log {
namespace Class {

#define BINE_LOG_CLASS(name, text) constexpr auto name = text

// gpu/common/path_util.cpp is the only core call site today.
BINE_LOG_CLASS(Common_Filesystem, "Common.Filesystem");

#undef BINE_LOG_CLASS

} // namespace Class
} // namespace Log
} // namespace Common
