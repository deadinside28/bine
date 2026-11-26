// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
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
    UsageRead = 1u << 0,
    UsageWrite = 1u << 1,
    UsageAtomic = 1u << 2,
    UsageSample = 1u << 3,
    UsageGather = 1u << 4,
    UsageLoad = 1u << 5,
    UsageStore = 1u << 6,
    UsageQuery = 1u << 7,
    UsageCompare = 1u << 8,
    UsageFormatted = 1u << 9,
    UsageTyped = 1u << 10,
    UsageR128 = 1u << 11,
    UsageArray = 1u << 12,
    UsageGatherLevelZero = 1u << 13,
};

enum class ComponentSwizzle : u8 {
    Zero = 0,
    One = 1,
    Red = 4,
    Green = 5,
    Blue = 6,
    Alpha = 7,
};

struct SwizzleMapping {
    std::array<ComponentSwizzle, 4> components{
        ComponentSwizzle::Red,
        ComponentSwizzle::Green,
        ComponentSwizzle::Blue,
        ComponentSwizzle::Alpha,
    };

    [[nodiscard]] constexpr bool IsIdentity() const noexcept {
        return components[0] == ComponentSwizzle::Red &&
               components[1] == ComponentSwizzle::Green &&
               components[2] == ComponentSwizzle::Blue &&
               components[3] == ComponentSwizzle::Alpha;
    }

    [[nodiscard]] constexpr u16 Pack() const noexcept {
        if (IsIdentity()) {
            return 0;
        }
        u16 packed = 0;
        for (u32 i = 0; i < 4; ++i) {
            packed |= u16((u32(components[i]) & 7u) << (3 * i));
        }
        return packed;
    }

    [[nodiscard]] static constexpr SwizzleMapping Unpack(u16 packed) noexcept {
        if (packed == 0) {
            return {};
        }
        SwizzleMapping m{};
        for (u32 i = 0; i < 4; ++i) {
            m.components[i] = ComponentSwizzle((packed >> (3 * i)) & 7u);
        }
        return m;
    }

    bool operator==(const SwizzleMapping&) const noexcept = default;
};

enum class NumericFormat : u8 {
    Unknown = 0,
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Srgb,
    Float,
    SnormNz,
};

enum class NumberConversion : u32 {
    None = 0,
    UintToUscaled = 1,
    SintToSscaled = 2,
    UnormToUbnorm = 3,
    Sint8ToSnormNz = 4,
    Sint16ToSnormNz = 5,
    Uint32ToUnorm = 6,
    SrgbToNorm = 7,
};

enum class ImageDim : u8 {
    Dim1D,
    Dim2D,
    Dim3D,
};

enum class SampleClass : u8 {
    Float,
    UInt,
    SInt,
};

enum class ImageFormatClass : u8 {
    Unknown,
    R32Uint,
    R32Sint,
    R32Float,
};

enum class BindlessImageClass : u32 {
    Plain2D = 0,
    Array2D = 1,
    Depth2D = 2,
    Depth2DArray = 3,
    UInt2D = 4,
    UInt2DArray = 5,
    SInt2D = 6,
    SInt2DArray = 7,
    Float1D = 8,
    Float1DArray = 9,
    UInt1D = 10,
    UInt1DArray = 11,
    SInt1D = 12,
    SInt1DArray = 13,
    Float3D = 14,
    UInt3D = 15,
    SInt3D = 16,
    Count = 17,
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
