// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "shader/v2/host.h"

#include <mutex>

namespace GcnV2 {

namespace {
std::mutex& HostMutex() {
    static std::mutex mutex;
    return mutex;
}

ShaderHostCallbacks& HostStorage() {
    static ShaderHostCallbacks callbacks;
    return callbacks;
}
} // namespace

void SetShaderHostCallbacks(const ShaderHostCallbacks& callbacks) {
    std::scoped_lock lock{HostMutex()};
    HostStorage() = callbacks;
}

const ShaderHostCallbacks& GetShaderHostCallbacks() {
    std::scoped_lock lock{HostMutex()};
    return HostStorage();
}

} // namespace GcnV2
