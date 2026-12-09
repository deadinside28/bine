// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "vulkan/shader_module.h"

#include "vulkan/vk_assert.h"

namespace BineCore::Vulkan {

vk::Result TryCompileSPV(std::span<const u32> code, vk::Device device,
                         vk::ShaderModule* out_module) {
    if (out_module == nullptr) {
        return vk::Result::eErrorInitializationFailed;
    }
    const auto [result, module] = device.createShaderModule({
        .codeSize = code.size_bytes(),
        .pCode = code.data(),
    });
    *out_module = module;
    return result;
}

vk::ShaderModule CompileSPV(std::span<const u32> code, vk::Device device) {
    vk::ShaderModule module{};
    const vk::Result result = TryCompileSPV(code, device, &module);
    BINE_VK_ASSERT_MSG(result == vk::Result::eSuccess, "shader module: {}", vk::to_string(result));
    return module;
}

} // namespace BineCore::Vulkan
