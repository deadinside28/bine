// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT

#include "hidden_extensions.h"

#include <cstdlib>
#include <cstring>

namespace BineShaderMods::Hidden {
namespace {

bool HideDescriptorHeapEnabled(bool drs_active) {
    if (!drs_active) {
        return false;
    }
    const char* env = std::getenv("BINE_DRS_HIDE_DESCRIPTOR_HEAP");
    return env != nullptr && std::strcmp(env, "0") != 0;
}

bool HideDescriptorBufferEnabled(bool drs_active) {
    if (!drs_active) {
        return false;
    }
    const char* env = std::getenv("BINE_DRS_HIDE_DESCRIPTOR_BUFFER");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

} // namespace

bool Is(const char* name, bool drs_active) {
    if (name == nullptr) {
        return false;
    }
    if (std::strcmp(name, VK_EXT_SHADER_MODULE_IDENTIFIER_EXTENSION_NAME) == 0) {
        return true;
    }
    if (HideDescriptorHeapEnabled(drs_active) && std::strcmp(name, "VK_EXT_descriptor_heap") == 0) {
        return true;
    }
    if (HideDescriptorBufferEnabled(drs_active) &&
        std::strcmp(name, "VK_EXT_descriptor_buffer") == 0) {
        return true;
    }
    return false;
}

VkResult Answer(const std::vector<VkExtensionProperties>& all, bool drs_active, uint32_t* count,
                VkExtensionProperties* properties) {
    std::vector<VkExtensionProperties> kept;
    for (const VkExtensionProperties& extension : all) {
        if (!Is(extension.extensionName, drs_active)) {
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

void ClearFeatures(void* pnext, bool drs_active) {
    const bool hide_heap = HideDescriptorHeapEnabled(drs_active);
    const bool hide_buffer = HideDescriptorBufferEnabled(drs_active);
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
