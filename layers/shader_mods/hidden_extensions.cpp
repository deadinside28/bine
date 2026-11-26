// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT

#include "hidden_extensions.h"

#include <cstdlib>
#include <cstring>

#include "drs_viewport.h"

namespace BineShaderMods::Hidden {
namespace {

bool HideDescriptorHeapEnabled() {
    if (!DrsViewport::Active()) {
        return false;
    }
    const char* env = std::getenv("BINE_DRS_HIDE_DESCRIPTOR_HEAP");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

bool HideDescriptorBufferEnabled() {
    if (!DrsViewport::Active()) {
        return false;
    }
    const char* env = std::getenv("BINE_DRS_HIDE_DESCRIPTOR_BUFFER");
    return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
}

} // namespace

bool Is(const char* name) {
    if (name == nullptr) {
        return false;
    }
    if (std::strcmp(name, VK_EXT_SHADER_MODULE_IDENTIFIER_EXTENSION_NAME) == 0) {
        return true;
    }
    if (HideDescriptorHeapEnabled() && std::strcmp(name, "VK_EXT_descriptor_heap") == 0) {
        return true;
    }
    if (HideDescriptorBufferEnabled() && std::strcmp(name, "VK_EXT_descriptor_buffer") == 0) {
        return true;
    }
    return false;
}

VkResult Answer(const std::vector<VkExtensionProperties>& all, uint32_t* count,
                VkExtensionProperties* properties) {
    std::vector<VkExtensionProperties> kept;
    for (const VkExtensionProperties& extension : all) {
        if (!Is(extension.extensionName)) {
            kept.push_back(extension);
        }
    }
    if (properties == nullptr) {
        *count = static_cast<uint32_t>(kept.size());
        return VK_SUCCESS;
    }
    const uint32_t written = *count < kept.size() ? *count : static_cast<uint32_t>(kept.size());
    std::memcpy(properties, kept.data(), written * sizeof(VkExtensionProperties));
    *count = written;
    return written < kept.size() ? VK_INCOMPLETE : VK_SUCCESS;
}

void ClearFeatures(void* pnext) {
    const bool hide_heap = HideDescriptorHeapEnabled();
    const bool hide_buffer = HideDescriptorBufferEnabled();
    for (auto* node = static_cast<VkBaseOutStructure*>(pnext); node; node = node->pNext) {
        if (node->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT*>(node)
                ->shaderModuleIdentifier = VK_FALSE;
        }
#ifdef VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT
        if (hide_heap &&
            node->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceDescriptorHeapFeaturesEXT*>(node)->descriptorHeap =
                VK_FALSE;
        }
#else
        (void)hide_heap;
#endif
#ifdef VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT
        if (hide_buffer &&
            node->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT) {
            reinterpret_cast<VkPhysicalDeviceDescriptorBufferFeaturesEXT*>(node)
                ->descriptorBuffer = VK_FALSE;
        }
#else
        (void)hide_buffer;
#endif
    }
}

} // namespace BineShaderMods::Hidden
