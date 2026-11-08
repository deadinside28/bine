// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader ABI v2, bindless (BB_V2_BINDLESS=1): the global sampled-image and sampler arrays
// live in set 1, and the per-draw indices are a block of the push constants that follows
// Shader::PushData. A Vulkan sampled-image array holds one SPIR-V image type, so there is one
// array per (arrayed, depth) pair: plain 2D, 2D array (cubes are 2D arrays), depth compare 2D
// and depth compare 2D array. A program that needs more indices falls back to the per-slot
// descriptors.
#pragma once

#include <array>

#include "common/types.h"

namespace Shader::AbiV2 {

inline constexpr u32 BindlessSet = 1;

/// Set-1 bindings: four sampled-image arrays and the sampler array. A binding is not an array
/// ordinal: the module picks the array from the plan's usage flags and the binder from the same.
inline constexpr u32 BindlessImageBinding2D = 0;
inline constexpr u32 BindlessSamplerBinding = 1;
inline constexpr u32 BindlessImageBinding2DArray = 2;
inline constexpr u32 BindlessImageBindingDepth2D = 3;
inline constexpr u32 BindlessImageBindingDepth2DArray = 4;

/// The image type an element of the array has. Order: bit 0 arrayed, bit 1 depth (compare).
enum class BindlessImageKind : u32 {
    Plain2D = 0,
    Array2D = 1,
    Depth2D = 2,
    Depth2DArray = 3,
};

inline constexpr u32 BindlessImageKindCount = 4;

[[nodiscard]] constexpr BindlessImageKind BindlessKind(bool arrayed, bool depth) noexcept {
    return BindlessImageKind(u32(arrayed) | (u32(depth) << 1));
}

[[nodiscard]] constexpr u32 BindlessImageBinding(BindlessImageKind kind) noexcept {
    constexpr std::array<u32, BindlessImageKindCount> bindings{
        BindlessImageBinding2D, BindlessImageBinding2DArray, BindlessImageBindingDepth2D,
        BindlessImageBindingDepth2DArray};
    return bindings[u32(kind)];
}

/// The array sizes. The device limits are checked in Instance before the mode is enabled; the
/// 2D array is the one step 1 used, the others cover array/cube and compare images.
inline constexpr std::array<u32, BindlessImageKindCount> BindlessImageCapacity{4096, 1024, 512,
                                                                              256};
inline constexpr u32 BindlessImageCapacityTotal =
    BindlessImageCapacity[0] + BindlessImageCapacity[1] + BindlessImageCapacity[2] +
    BindlessImageCapacity[3];
inline constexpr u32 BindlessSamplerCapacity = 1024;

/// Per-stage indices in the push block. image_count * 4 + sampler_count * 4 must fit after
/// Shader::PushData (128 bytes) in the device's maxPushConstantsSize (256 on RADV/NVIDIA). The
/// image indices are one dense ordinal over all images of the plan (whatever their array), so
/// the binder and the module agree without encoding the kind in the push block.
inline constexpr u32 BindlessMaxStageImages = 24;
inline constexpr u32 BindlessMaxStageSamplers = 8;

/// The second push block (the mod injection's starts at the same offset; a bindless pipeline
/// never carries both: the injection and bindless are mutually exclusive).
inline constexpr u32 BindlessPushOffset = 128;
inline constexpr u32 BindlessSamplerOffset =
    BindlessPushOffset + BindlessMaxStageImages * u32(sizeof(u32));

struct BindlessPushData {
    /// Index into the set-1 image array of the resource's kind, by the dense ordinal of the
    /// plan's images.
    std::array<u32, BindlessMaxStageImages> image{};
    /// Index into the set-1 sampler array, by the dense ordinal of the plan's samplers.
    std::array<u32, BindlessMaxStageSamplers> sampler{};
};

static_assert(BindlessPushOffset + sizeof(BindlessPushData) <= 256,
              "the bindless push block must fit the 256-byte push constant limit");

} // namespace Shader::AbiV2
