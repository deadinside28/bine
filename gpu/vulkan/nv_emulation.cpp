// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "vulkan/nv_emulation.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace BineCore::Vulkan::NvEmulation {

namespace {

void EnsureImitateNvidiaEnv(const BineEnvOps* env_ops, const char* limits_label) {
    static std::atomic<bool> logged_override{false};
    const char* const imitate = bine_env_get(env_ops, "BB_IMITATE_NVIDIA");
    if (imitate != nullptr && imitate[0] == '0' && !logged_override.exchange(true)) {
        std::printf("GPU: BB_EMULATE_NV_LIMITS=%s overrides BB_IMITATE_NVIDIA=%s\n",
                    limits_label ? limits_label : "1", imitate);
    }
#ifndef _WIN32
    setenv("BB_IMITATE_NVIDIA", "1", 1);
#else
    _putenv_s("BB_IMITATE_NVIDIA", "1");
#endif
}

} // namespace

LimitsMode EvaluateMode(const BineEnvOps* env_ops, std::uint32_t override_mode) {
    LimitsMode selected = LimitsMode::Off;
    const char* label = "1";
    if (override_mode == BINE_VK_NV_LIMITS_OFF) {
        return LimitsMode::Off;
    }
    if (override_mode == BINE_VK_NV_LIMITS_PASCAL) {
        selected = LimitsMode::Pascal;
        label = "1";
    } else if (override_mode == BINE_VK_NV_LIMITS_TURING) {
        selected = LimitsMode::Turing;
        label = "turing";
    } else {
        const char* const value = bine_env_get(env_ops, "BB_EMULATE_NV_LIMITS");
        if (value != nullptr && std::strcmp(value, "turing") == 0) {
            selected = LimitsMode::Turing;
            label = value;
        } else if (value != nullptr && value[0] == '1') {
            selected = LimitsMode::Pascal;
            label = value;
        }
    }
    if (selected != LimitsMode::Off) {
        EnsureImitateNvidiaEnv(env_ops, label);
    }
    return selected;
}

LimitsMode Mode() {
    return EvaluateMode(nullptr, BINE_VK_NV_LIMITS_AUTO);
}

bool Enabled() {
    return Mode() != LimitsMode::Off;
}

bool BarycentricsKept() {
    return Mode() == LimitsMode::Turing;
}

bool ExtensionMissing(std::string_view name) {
    constexpr std::string_view Kept = "VK_AMD_device_coherent_memory";
    return name.starts_with("VK_AMD_") && name != Kept;
}

} // namespace BineCore::Vulkan::NvEmulation
