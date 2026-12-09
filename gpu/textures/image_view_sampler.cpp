// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "textures/image_view_sampler.h"

#include <algorithm>
#include <array>

#include "vulkan/platform.h"

namespace BineCore::Textures {

std::unique_ptr<CoreImageView> CoreImageView::Create(const Vulkan::Instance& instance,
                                                     const BineGpuImageViewConfig& config) {
    const vk::Device dev = instance.GetDevice();
    if (!dev || config.image == 0) {
        return nullptr;
    }

    vk::ImageUsageFlags view_usage{config.image_usage};
    if (config.is_storage == 0u) {
        view_usage &= ~vk::ImageUsageFlagBits::eStorage;
    }

    vk::ImageViewMinLodCreateInfoEXT min_lod_ext{};
    const bool use_min_lod =
        (config.min_lod_fixed_4_8 != 0u) && instance.IsImageViewMinLodSupported();
    if (use_min_lod) {
        const uint32_t max_mip =
            config.base_mip_level + std::max<uint32_t>(config.level_count, 1u) - 1u;
        min_lod_ext.minLod = std::min(static_cast<float>(config.min_lod_fixed_4_8) * (1.0f / 256.0f),
                                      static_cast<float>(max_mip));
    }

    vk::ImageViewUsageCreateInfo usage_ext{};
    usage_ext.pNext = use_min_lod ? &min_lod_ext : nullptr;
    usage_ext.usage = view_usage;

    const vk::Format requested_fmt = static_cast<vk::Format>(config.format);
    const vk::Format actual_fmt =
        (config.format_features != 0ull)
            ? instance.GetSupportedFormat(requested_fmt,
                                          vk::FormatFeatureFlags2{config.format_features})
            : requested_fmt;

    vk::ImageViewCreateInfo view_ci{};
    view_ci.pNext = (view_usage != vk::ImageUsageFlags{}) ? static_cast<const void*>(&usage_ext)
                                                          : (use_min_lod
                                                                 ? static_cast<const void*>(&min_lod_ext)
                                                                 : nullptr);
    view_ci.image = vk::Image{static_cast<VkImage>(config.image)};
    view_ci.viewType = static_cast<vk::ImageViewType>(config.view_type);
    view_ci.format = actual_fmt;
    view_ci.components = vk::ComponentMapping{
        static_cast<vk::ComponentSwizzle>(config.swizzle_r),
        static_cast<vk::ComponentSwizzle>(config.swizzle_g),
        static_cast<vk::ComponentSwizzle>(config.swizzle_b),
        static_cast<vk::ComponentSwizzle>(config.swizzle_a),
    };
    view_ci.subresourceRange = vk::ImageSubresourceRange{
        vk::ImageAspectFlags{config.aspect_mask},
        config.base_mip_level,
        config.level_count,
        config.base_array_layer,
        config.layer_count,
    };

    auto [res, created] = dev.createImageViewUnique(view_ci);
    if (res != vk::Result::eSuccess) {
        return nullptr;
    }

    auto out = std::unique_ptr<CoreImageView>(new CoreImageView());
    out->view_ = std::move(created);
    out->state_.vk_image_view =
        static_cast<BineGpuVkImageView>(static_cast<VkImageView>(*out->view_));
    out->state_.actual_format = static_cast<uint32_t>(actual_fmt);
    out->state_.aspect_mask = config.aspect_mask;

    if (config.debug_name != nullptr && config.debug_name[0] != '\0') {
        (void)Vulkan::SetObjectNameRaw(
            dev, vk::ObjectType::eImageView,
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(out->state_.vk_image_view)),
            config.debug_name);
    }
    return out;
}

std::unique_ptr<CoreSampler> CoreSampler::Create(const Vulkan::Instance& instance,
                                                 const BineGpuSamplerConfig& config) {
    const vk::Device dev = instance.GetDevice();
    if (!dev) {
        return nullptr;
    }

    const bool aniso_ok =
        (config.anisotropy_enable != 0u) && instance.IsAnisotropicFilteringSupported();
    vk::BorderColor border = static_cast<vk::BorderColor>(config.border_color);
    if (border == vk::BorderColor::eFloatCustomEXT && !instance.IsCustomBorderColorSupported()) {
        border = vk::BorderColor::eFloatOpaqueBlack;
    }

    vk::SamplerCustomBorderColorCreateInfoEXT custom_ci{};
    if (border == vk::BorderColor::eFloatCustomEXT) {
        const std::array<float, 4> rgba = {config.custom_border_rgba[0],
                                           config.custom_border_rgba[1],
                                           config.custom_border_rgba[2],
                                           config.custom_border_rgba[3]};
        custom_ci.customBorderColor = vk::ClearColorValue{rgba};
        custom_ci.format = vk::Format::eR32G32B32A32Sfloat;
    }

    const float max_bias = std::max(0.0f, instance.MaxSamplerLodBias());
    const float max_aniso = std::max(1.0f, instance.MaxSamplerAnisotropy());

    vk::SamplerCreateInfo samp_ci{};
    samp_ci.pNext = (border == vk::BorderColor::eFloatCustomEXT) ? &custom_ci : nullptr;
    samp_ci.magFilter = static_cast<vk::Filter>(config.mag_filter);
    samp_ci.minFilter = static_cast<vk::Filter>(config.min_filter);
    samp_ci.mipmapMode = static_cast<vk::SamplerMipmapMode>(config.mipmap_mode);
    samp_ci.addressModeU = static_cast<vk::SamplerAddressMode>(config.address_mode_u);
    samp_ci.addressModeV = static_cast<vk::SamplerAddressMode>(config.address_mode_v);
    samp_ci.addressModeW = static_cast<vk::SamplerAddressMode>(config.address_mode_w);
    samp_ci.mipLodBias = std::clamp(config.mip_lod_bias, -max_bias, max_bias);
    samp_ci.anisotropyEnable = aniso_ok ? VK_TRUE : VK_FALSE;
    samp_ci.maxAnisotropy = aniso_ok ? std::clamp(config.max_anisotropy, 1.0f, max_aniso) : 1.0f;
    samp_ci.compareEnable = (config.compare_enable != 0u) ? VK_TRUE : VK_FALSE;
    samp_ci.compareOp = static_cast<vk::CompareOp>(config.compare_op);
    samp_ci.minLod = config.min_lod;
    samp_ci.maxLod = config.max_lod;
    samp_ci.borderColor = border;
    samp_ci.unnormalizedCoordinates = VK_FALSE;

    auto [res, created] = dev.createSamplerUnique(samp_ci);
    if (res != vk::Result::eSuccess) {
        return nullptr;
    }
    return std::unique_ptr<CoreSampler>(new CoreSampler(std::move(created)));
}

} // namespace BineCore::Textures
