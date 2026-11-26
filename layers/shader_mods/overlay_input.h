// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: input for the Insert menu (overlay_input.h).
//
// The layer never grabs input: the game keeps receiving every key. Two independent sources are
// polled at present time:
//   * X11 via dlopen(libX11.so.6) + XQueryKeymap, so a Proton/XWayland game that does not forward
//     keys to us still toggles the menu. No hard link to libX11: a Wayland-only session simply
//     falls back to the control file.
//   * a control file (default $XDG_RUNTIME_DIR/bine/overlay.ctl), written atomically by
//     `bine-mod-ctl overlay toggle` or by a test. The first poll records the file without
//     applying it; later changes are read and executed one command per line.
//
// Polling is time-sliced (30 ms X11, 100 ms control file) so a closed menu costs a clock read per
// present, not an X round trip.

#pragma once

namespace BineShaderMods::Overlay {

/// Polls X11/control-file edges and applies them to the menu model. Safe to call on every present.
void PollInput();

} // namespace BineShaderMods::Overlay
