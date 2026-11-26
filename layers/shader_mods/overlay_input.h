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
// Polling runs on a dedicated background thread (30 ms cadence) so vkQueuePresentKHR never
// performs XQueryKeymap IPC round-trips or control-file stat/open syscalls; detected key edges are
// queued in an atomic bitmask and drained on present.

#pragma once

namespace BineShaderMods::Overlay {

using StatusWriter = void (*)();

/// Registers the periodic status-file writer invoked by the background input/status thread.
void SetStatusWriter(StatusWriter writer);

/// Starts the background input/status thread (once) and drains any queued X11/toggle actions into
/// the menu model. Performs zero syscalls and zero blocking IPC on the calling thread.
void PollInput();

/// Stops and joins the background input/status thread (safe to call multiple times).
void ShutdownInput();

} // namespace BineShaderMods::Overlay
