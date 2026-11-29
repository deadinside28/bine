// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Platform-neutral resource binding descriptors for the shader translator core.
// Zero platform/ISA dependencies (no GCN, PS4, or guest descriptor layouts).
#pragma once

#include <array>
#include <cstdint>

#include "common/types.h"

namespace GcnV2::Core {

enum class ResourceKind : u8 {
    Buffer,
    Image,
    Sampler,
    Constant,
    Shared,
    Gds,
};

enum ResourceUsage : u32 {
    UsageRead = 0x0001u,
    UsageWrite = 0x0002u,
    UsageAtomic = 0x0004u,
    UsageSample = 0x0008u,
    UsageGather = 0x0010u,
    UsageLoad = 0x0020u,
    UsageStore = 0x0040u,
    UsageQuery = 0x0080u,
    UsageCompare = 0x0100u,
    UsageFormatted = 0x0200u,
    UsageTyped = 0x0400u,
    UsageR128 = 0x0800u,
    UsageArray = 0x1000u,
    UsageGatherLevelZero = 0x2000u,
};

enum class ComponentSwizzle : u8 {
    Zero = 0u,
    One = 1u,
    Red = 4u,
    Green = 5u,
    Blue = 6u,
    Alpha = 7u,
};

struct SwizzleMapping {
    std::array<ComponentSwizzle, 4> components{
        ComponentSwizzle::Red,
        ComponentSwizzle::Green,
        ComponentSwizzle::Blue,
        ComponentSwizzle::Alpha,
    };

    [[nodiscard]] constexpr bool IsIdentity() const noexcept {
        constexpr std::array<ComponentSwizzle, 4> kDefault{
            ComponentSwizzle::Red,
            ComponentSwizzle::Green,
            ComponentSwizzle::Blue,
            ComponentSwizzle::Alpha,
        };
        return components == kDefault;
    }

    [[nodiscard]] constexpr u16 Pack() const noexcept {
        if (IsIdentity()) {
            return 0u;
        }
        u32 bits = 0u;
        u32 shift = 0u;
        for (const ComponentSwizzle swz : components) {
            bits |= (static_cast<u32>(swz) & 7u) << shift;
            shift += 3u;
        }
        return static_cast<u16>(bits);
    }

    [[nodiscard]] static constexpr SwizzleMapping Unpack(u16 packed) noexcept {
        SwizzleMapping out{};
        if (packed != 0u) {
            for (u32 slot = 0u; slot < 4u; ++slot) {
                const u32 code = (static_cast<u32>(packed) >> (slot * 3u)) & 7u;
                out.components[slot] = static_cast<ComponentSwizzle>(code);
            }
        }
        return out;
    }

    bool operator==(const SwizzleMapping&) const noexcept = default;
};

enum class NumericFormat : u8 {
    Unknown = 0u,
    Unorm = 1u,
    Snorm = 2u,
    Uscaled = 3u,
    Sscaled = 4u,
    Uint = 5u,
    Sint = 6u,
    Srgb = 7u,
    Float = 8u,
    SnormNz = 9u,
};

enum class NumberConversion : u32 {
    None = 0u,
    UintToUscaled = 1u,
    SintToSscaled = 2u,
    UnormToUbnorm = 3u,
    Sint8ToSnormNz = 4u,
    Sint16ToSnormNz = 5u,
    Uint32ToUnorm = 6u,
    SrgbToNorm = 7u,
};

enum class ImageDim : u8 {
    Dim1D = 0u,
    Dim2D = 1u,
    Dim3D = 2u,
};

enum class SampleClass : u8 {
    Float = 0u,
    UInt = 1u,
    SInt = 2u,
};

enum class ImageFormatClass : u8 {
    Unknown = 0u,
    R32Uint = 1u,
    R32Sint = 2u,
    R32Float = 3u,
};

enum class BindlessImageClass : u32 {
    Plain2D = 0x00u,
    Array2D = 0x01u,
    Depth2D = 0x02u,
    Depth2DArray = 0x03u,
    UInt2D = 0x04u,
    UInt2DArray = 0x05u,
    SInt2D = 0x06u,
    SInt2DArray = 0x07u,
    Float1D = 0x08u,
    Float1DArray = 0x09u,
    UInt1D = 0x0Au,
    UInt1DArray = 0x0Bu,
    SInt1D = 0x0Cu,
    SInt1DArray = 0x0Du,
    Float3D = 0x0Eu,
    UInt3D = 0x0Fu,
    SInt3D = 0x10u,
    Count = 0x11u,
};

inline constexpr u32 NoResourceSlot = 0xFFFFFFFFu;

/// Platform-neutral description of a single shader resource slot consumed by the backend.
struct ResourceBindingDesc {
    u32 slot = 0;
    ResourceKind kind = ResourceKind::Buffer;
    u32 usage_mask = 0;
    u32 vk_format = 0; ///< Optional VkFormat (numeric value) when known
    NumericFormat numeric_format = NumericFormat::Unknown;
    NumberConversion num_conversion = NumberConversion::None;
    std::array<ComponentSwizzle, 4> swizzle{
        ComponentSwizzle::Red,
        ComponentSwizzle::Green,
        ComponentSwizzle::Blue,
        ComponentSwizzle::Alpha,
    };
    ImageDim dim = ImageDim::Dim2D;
    SampleClass sample_class = SampleClass::Float;
    ImageFormatClass storage_format = ImageFormatClass::Unknown;
    bool arrayed = false;
    bool cube_coords = false;
    bool is_srgb = false;
    bool force_unnormalized = false;
    bool force_degamma = false;
    bool apply_scene_mip_bias = false;
    bool bindless_eligible = false;
    BindlessImageClass bindless_class = BindlessImageClass::Count;
    bool is_paged = false;
    bool is_lowered_stage_io = false;
    u32 binding = 0;
    u32 descriptor_set = 0;
    u32 constant_root = 0;
    u32 buffer_ordinal = 0;      ///< Dense index among Buffer resources
    u32 table_buffer_index = 0;  ///< Dense index in per-draw table (when table_mode)
    u32 buffer_stride = 0;       ///< Optional static element stride in bytes
    u16 storage_swizzle = 0;     ///< Packed storage-image destination selects (0 = identity)
    u32 sampler_edits = 0;       ///< Opaque sampler edit mask for frontend/binder
    u64 opaque_frontend_key = 0; ///< Frontend-defined key (e.g. sharp/spec key)

    bool operator==(const ResourceBindingDesc&) const noexcept = default;
};

[[nodiscard]] constexpr const char* ResourceKindName(ResourceKind kind) noexcept {
    switch (kind) {
    case ResourceKind::Buffer:
        return "buffer";
    case ResourceKind::Image:
        return "image";
    case ResourceKind::Sampler:
        return "sampler";
    case ResourceKind::Constant:
        return "constant";
    case ResourceKind::Shared:
        return "shared";
    case ResourceKind::Gds:
        return "gds";
    }
    return "unknown";
}

} // namespace GcnV2::Core
