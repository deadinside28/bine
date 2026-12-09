// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "textures/format_class.h"

#include <cstring>

#include <vulkan/vulkan_format_traits.hpp>

namespace BineCore::Textures {

bool IsVulkanFormatCompatible(vk::Format base_format, vk::Format view_format) noexcept {
    if (base_format == view_format || view_format == vk::Format::eUndefined) {
        return true;
    }
    if (base_format == vk::Format::eUndefined) {
        return false;
    }
    const char* base_cls = vk::compatibilityClass(base_format);
    const char* view_cls = vk::compatibilityClass(view_format);
    if (base_cls == view_cls || std::strcmp(base_cls, view_cls) == 0) {
        return true;
    }
    return std::strcmp(vk::compressionScheme(base_format), "BC") == 0 &&
           !vk::isCompressed(view_format) &&
           vk::blockSize(base_format) == vk::blockSize(view_format);
}

} // namespace BineCore::Textures
