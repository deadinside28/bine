# SPDX-FileCopyrightText: Copyright 2026 bine contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
file(READ "${HEADER_FILE}" HEADER_CONTENT)
string(REPLACE "#pragma once" "#pragma once\n#include <cstdint>" HEADER_CONTENT "${HEADER_CONTENT}")
file(WRITE "${HEADER_FILE}" "${HEADER_CONTENT}")
