// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine textures: platform-neutral 2D/3D extent and subresource span PODs.
#pragma once

#include <cstdint>

namespace BineCore::Textures {

struct Extent2D {
    uint32_t width{1};
    uint32_t height{1};
    auto operator<=>(const Extent2D&) const noexcept = default;
};

struct Extent3D {
    uint32_t width{1};
    uint32_t height{1};
    uint32_t depth{1};
    auto operator<=>(const Extent3D&) const noexcept = default;
};

struct SubresourceBase {
    uint32_t level{0};
    uint32_t layer{0};
    auto operator<=>(const SubresourceBase&) const noexcept = default;
};

struct SubresourceExtent {
    uint32_t levels{1};
    uint32_t layers{1};
    auto operator<=>(const SubresourceExtent&) const noexcept = default;
};

struct SubresourceRange {
    SubresourceBase base{};
    SubresourceExtent extent{};
    auto operator<=>(const SubresourceRange&) const noexcept = default;
};

} // namespace BineCore::Textures
