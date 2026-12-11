// SPDX-License-Identifier: MIT
#pragma once

namespace BineShaderMods::DrsViewport {

enum class ReactiveSource { None, Legacy, Blend, Skinning };

constexpr ReactiveSource SelectReactiveSource(bool split, bool transparent, bool alpha_test,
                                              bool skinning) {
    if (!split) {
        return transparent || alpha_test ? ReactiveSource::Legacy : ReactiveSource::None;
    }
    if (transparent) {
        return ReactiveSource::Blend;
    }
    return skinning ? ReactiveSource::Skinning : ReactiveSource::None;
}

// A current/previous MVP pair only reprojects the already-deformed vertex. A palette
// sourced from a buffer SRV is not captured by the kinematic UBO path.
constexpr bool HasSkinningMotion(bool kinematic, bool has_palette, bool palette_is_srv,
                                  unsigned palette_stride) {
    return kinematic && has_palette && !palette_is_srv && palette_stride >= 64;
}

} // namespace BineShaderMods::DrsViewport
