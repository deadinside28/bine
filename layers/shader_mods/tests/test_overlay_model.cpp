// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// test_overlay_model: unit test for the Insert menu's model and draw list (no Vulkan device).
//
// The environment (BINE_MODS_CONFIG_DIR, SteamAppId, BINE_OVERLAY_CTL/STATUS) is set by
// test_overlay_model.sh before the binary starts; ImplicitProfile reads its profile once, so this
// test never touches the user's real profile.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "overlay_model.h"
#include "overlay_ui.h"

namespace {

int failures = 0;

void Check(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

bool Nearly(float left, float right, float epsilon = 1e-4f) {
    return std::fabs(left - right) <= epsilon;
}

std::string ReadFile(const std::string& path) {
    std::ifstream file{path};
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

int CountLinesWith(const std::string& text, const std::string& prefix) {
    int count = 0;
    std::istringstream lines{text};
    std::string line;
    while (std::getline(lines, line)) {
        if (line.rfind(prefix, 0) == 0) {
            ++count;
        }
    }
    return count;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_overlay_model <work-dir>\n");
        return 2;
    }
    const std::string work = argv[1];
    const std::string mode = argc >= 3 ? argv[2] : std::string{};
    const bool scale_only = mode == "scale_only";
    const bool scale_saved = mode == "scale_saved";
    const bool denoiser = mode == "denoiser";
    // A profile that only sets scale_mode (or a non-upscaler plugin) must not become owned by the
    // menu: the other invocations run with this profile in their own config directory. "scale_only"
    // saves its untouched settings into work/scale_saved/, and "scale_saved" is a fresh process on
    // that saved profile: the round trip must not turn it into an explicit overlay_upscaler=off.
    const std::string config = scale_only      ? work + "/scale_only"
                               : scale_saved   ? work + "/scale_saved"
                               : denoiser      ? work + "/denoiser"
                                               : work;
    const std::string profile = config + "/steam_424242.conf";
    const std::string saved = work + "/saved.conf";

    if (scale_only || scale_saved || denoiser) {
        std::filesystem::create_directories(config);
    }
    if (scale_only) {
        std::ofstream file{profile};
        file << "enabled=1\n"
                "overlay=1\n"
                "scale_mode=swapchain_upscale\n";
    } else if (denoiser) {
        std::ofstream file{profile};
        file << "enabled=1\n"
                "overlay=1\n"
                "plugin=" << work << "/libdenoiser.so\n"
                "scale_mode=native_split\n";
    } else if (!scale_saved) {
        std::ofstream file{profile};
        file << "# user profile\n"
                "enabled=1\n"
                "overlay=1\n"
                "overlay_key=F9\n"
                "upscaler_role=synthesized\n"
                "plugin=" << work << "/libbine_upscaler.so\n"
                "scale_mode=drs_viewport\n"
                "render_scale=0.59\n"
                "sharpness=0.10\n";
    }
    {
        std::ofstream file{saved};
        file << "# keep this comment\n"
                "enabled=1\n"
                "plugin=/tmp/libbine_upscaler.so\n"
                "custom_key=keep-me\n"
                "sharpness=0.10\n";
    }

    setenv("BINE_MODS_CONFIG_DIR", config.c_str(), 1);
    setenv("SteamAppId", "424242", 1);
    setenv("BINE_OVERLAY_CTL", (work + "/overlay.ctl").c_str(), 1);
    setenv("BINE_OVERLAY_STATUS", (work + "/overlay.status").c_str(), 1);

    BineShaderMods::Overlay::ResetForTest();
    BineShaderMods::Overlay::Initialize();

    Check(BineShaderMods::Overlay::Enabled(), "overlay=1 enables the menu");
    if (scale_saved) {
        // Fresh process on the file written by "scale_only": the save must keep the profile's
        // scale_mode working and must not become an explicit overlay_upscaler=off.
        Check(BineShaderMods::Overlay::Upscaler() == BineShaderMods::Overlay::UpscalerMode::kOff,
              "the saved round trip still starts with the menu's upscaler off");
        Check(!BineShaderMods::Overlay::UpscalerChoiceExplicit(),
              "the saved round trip is not an explicit upscaler choice");
        Check(!BineShaderMods::Overlay::SuppressFramePlugin(),
              "the saved round trip keeps the profile's frame plugin path");
        if (failures != 0) {
            std::fprintf(stderr, "test_overlay_model: %d failure(s)\n", failures);
            return 1;
        }
        std::printf("test_overlay_model: scale_mode-only profile round trip OK\n");
        return 0;
    }
    if (denoiser) {
        Check(BineShaderMods::Overlay::Upscaler() == BineShaderMods::Overlay::UpscalerMode::kOff,
              "a denoiser profile starts with the menu's upscaler off");
        Check(!BineShaderMods::Overlay::UpscalerChoiceExplicit(),
              "a denoiser profile is not owned by the menu");
        Check(!BineShaderMods::Overlay::SuppressFramePlugin(),
              "a non-upscaler plugin is not suppressed by the menu");
        Check(BineShaderMods::Overlay::RuntimePluginPath() == nullptr,
              "the menu does not replace a denoiser with the bundled upscaler");
        if (failures != 0) {
            std::fprintf(stderr, "test_overlay_model: %d failure(s)\n", failures);
            return 1;
        }
        std::printf("test_overlay_model: denoiser profile stays third-party OK\n");
        return 0;
    }
    if (scale_only) {
        Check(BineShaderMods::Overlay::Upscaler() == BineShaderMods::Overlay::UpscalerMode::kOff,
              "scale_mode alone leaves the menu's upscaler off");
        Check(BineShaderMods::Overlay::RuntimePluginPath() == nullptr,
              "scale_mode alone does not load the bundled upscaler");
        Check(!BineShaderMods::Overlay::SuppressFramePlugin(),
              "scale_mode alone keeps the profile's frame plugin path");
        const BineShaderMods::Overlay::MenuSnapshot snapshot =
            BineShaderMods::Overlay::Snapshot();
        Check(snapshot.item_count == 6 && std::strstr(snapshot.items[1].value,
                                                      "swapchain_upscale") != nullptr,
              "scale_mode is shown as restart-only");
        Check(!BineShaderMods::Overlay::UpscalerChoiceExplicit(),
              "the untouched menu does not own the profile's scale mode");
        const std::string round_trip = work + "/scale_saved/steam_424242.conf";
        Check(BineShaderMods::Overlay::SaveProfileTo(round_trip),
              "saving an untouched scale_mode-only profile succeeds");
        const std::string round_trip_text = ReadFile(round_trip);
        Check(round_trip_text.find("overlay_upscaler=") == std::string::npos,
              "an untouched menu does not save overlay_upscaler=off");
        Check(round_trip_text.find("scale_mode=swapchain_upscale") != std::string::npos,
              "the saved profile keeps its scale_mode");
        Check(round_trip_text.find("overlay_key=Insert") != std::string::npos,
              "the saved profile gets the default overlay key");
        Check(BineShaderMods::Overlay::HandleCommand("upscaler=builtin"),
              "an explicit menu choice is accepted");
        Check(BineShaderMods::Overlay::UpscalerChoiceExplicit(),
              "a menu choice is marked explicit");
        Check(BineShaderMods::Overlay::RuntimePluginPath() != nullptr,
              "an explicit menu choice loads the bundled upscaler");
        if (failures != 0) {
            std::fprintf(stderr, "test_overlay_model: %d failure(s)\n", failures);
            return 1;
        }
        std::printf("test_overlay_model: scale_mode-only profile stays off OK\n");
        return 0;
    }
    Check(std::strcmp(BineShaderMods::Overlay::KeyName(), "F9") == 0, "overlay_key is read");
    Check(BineShaderMods::Overlay::Upscaler() ==
              BineShaderMods::Overlay::UpscalerMode::kBuiltin,
          "upscaler_role=synthesized selects the bundled spatial upscaler without fsr3 backend");
    Check(BineShaderMods::Overlay::RuntimeRenderScale() == 0.0f,
          "the profile's render_scale stays authoritative until the user changes it");
    Check(Nearly(BineShaderMods::Overlay::Sharpness(), 0.10f), "sharpness is read from profile");

    BineShaderMods::Overlay::MenuSnapshot closed = BineShaderMods::Overlay::Snapshot();
    Check(!closed.open && closed.item_count == 6, "six items, menu starts closed");
    BineShaderMods::Overlay::UiDrawList empty;
    BineShaderMods::Overlay::BuildUi(closed, nullptr, 0, 640, 360, &empty);
    Check(empty.vertices.empty(), "closed menu draws nothing");

    BineShaderMods::Overlay::Toggle();
    Check(BineShaderMods::Overlay::IsOpen(), "toggle opens the menu");
    BineShaderMods::Overlay::MenuSnapshot open = BineShaderMods::Overlay::Snapshot();
    Check(open.open && open.item_count == 6, "open snapshot");
    Check(open.tab == BineShaderMods::Overlay::MenuTab::kUpscaler, "starts on Upscaler tab");
    Check(std::strcmp(open.items[0].label, "Upscaler") == 0, "item 0 is the upscaler");
    Check(open.items[1].restart, "scale_mode is marked restart-only");
    Check(!open.items[2].restart, "drs_viewport applies presets live");
    Check(open.items[3].is_slider, "sharpness is a visual slider");
    Check(std::strcmp(open.items[4].label, "Reactive mask") == 0, "item 4 is reactive mask");
    Check(std::strcmp(open.items[5].label, "Mip LOD bias") == 0, "item 5 is mip LOD bias");

    // Tab switching and new controls
    BineShaderMods::Overlay::NoteCpuTelemetry(42, 12, 8, 2);
    Check(BineShaderMods::Overlay::HandleCommand("tab"), "tab command switches to Telemetry");
    Check(BineShaderMods::Overlay::CurrentTab() == BineShaderMods::Overlay::MenuTab::kTelemetry,
          "tab 1 is Telemetry");
    const BineShaderMods::Overlay::MenuSnapshot telem_snap = BineShaderMods::Overlay::Snapshot();
    Check(telem_snap.item_count == 7, "Telemetry tab has 7 rows");
    Check(std::strcmp(telem_snap.items[4].label, "Layer CPU") == 0 &&
              std::strstr(telem_snap.items[4].value, "42 us") != nullptr,
          "Telemetry tab reports Layer CPU microseconds");
    {
        BineShaderMods::Overlay::UiDrawList base_ui;
        BineShaderMods::Overlay::MenuSnapshot snap_short = telem_snap;
        std::snprintf(snap_short.items[3].label, sizeof(snap_short.items[3].label), "DRS");
        snap_short.items[3].value[0] = '\0';
        BineShaderMods::Overlay::BuildUi(snap_short, nullptr, 0, 1280, 720, &base_ui);

        BineShaderMods::Overlay::UiDrawList full_ui;
        BineShaderMods::Overlay::MenuSnapshot snap_full = snap_short;
        const char* kDrsVal = "active (30 p, 432 sh)";
        std::snprintf(snap_full.items[3].value, sizeof(snap_full.items[3].value), "%s", kDrsVal);
        BineShaderMods::Overlay::BuildUi(snap_full, nullptr, 0, 1280, 720, &full_ui);
        const size_t expected_quads = std::strlen(kDrsVal);
        const size_t added_quads = (full_ui.vertices.size() - base_ui.vertices.size()) / 6;
        Check(added_quads == expected_quads,
              "Telemetry DRS row renders full 'active (30 p, 432 sh)' value without clipping");
    }
    Check(BineShaderMods::Overlay::HandleCommand("tab_next"), "tab_next switches to Profile");
    Check(BineShaderMods::Overlay::CurrentTab() == BineShaderMods::Overlay::MenuTab::kProfile,
          "tab 2 is Profile");
    Check(BineShaderMods::Overlay::Snapshot().item_count == 3, "Profile tab has 3 rows");
    Check(BineShaderMods::Overlay::HandleCommand("tab=upscaler"),
          "tab=upscaler returns to Upscaler tab");
    Check(BineShaderMods::Overlay::HandleCommand("reactive=legacy"),
          "reactive=legacy is accepted");
    Check(BineShaderMods::Overlay::ReactiveSetting() ==
              BineShaderMods::Overlay::ReactiveMode::kLegacy,
          "reactive=legacy updates state");
    Check(BineShaderMods::Overlay::HandleCommand("mip_bias=off"), "mip_bias=off is accepted");
    Check(!BineShaderMods::Overlay::MipBiasEnabled(), "mip_bias=off updates state");

    // Navigation and preset changes published to the hot path.
    BineShaderMods::Overlay::MoveSelection(2);
    BineShaderMods::Overlay::Adjust(-1);
    Check(Nearly(BineShaderMods::Overlay::RuntimeRenderScale(), 0.67f),
          "left from Balanced selects Quality 0.67");
    BineShaderMods::Overlay::Adjust(1);
    Check(Nearly(BineShaderMods::Overlay::RuntimeRenderScale(), 0.59f),
          "right returns to Balanced 0.59");
    BineShaderMods::Overlay::Activate();
    Check(Nearly(BineShaderMods::Overlay::RuntimeRenderScale(), 0.50f),
          "Enter cycles to Performance 0.50");
    BineShaderMods::Overlay::HandleCommand("preset=quality");
    Check(Nearly(BineShaderMods::Overlay::RuntimeRenderScale(), 0.67f),
          "preset=quality sets render_scale 0.67");
    BineShaderMods::Overlay::HandleCommand("render_scale=0.82");
    Check(Nearly(BineShaderMods::Overlay::RuntimeRenderScale(), 0.82f),
          "render_scale=0.82 is applied live");
    BineShaderMods::Overlay::MenuSnapshot custom = BineShaderMods::Overlay::Snapshot();
    Check(std::strstr(custom.items[2].value, "custom 0.82") != nullptr,
          "a non-preset render_scale is shown as custom");

    BineShaderMods::Overlay::HandleCommand("sharpness=0.53");
    Check(Nearly(BineShaderMods::Overlay::Sharpness(), 0.55f), "sharpness snaps to 0.05");
    BineShaderMods::Overlay::HandleCommand("sharpness=1.40");
    Check(Nearly(BineShaderMods::Overlay::Sharpness(), 1.00f), "sharpness clamps to 1.0");
    BineShaderMods::Overlay::HandleCommand("sharpness=-0.20");
    Check(Nearly(BineShaderMods::Overlay::Sharpness(), 0.00f), "sharpness clamps to 0.0");
    BineShaderMods::Overlay::HandleCommand("sharpness=0.50");
    Check(Nearly(BineShaderMods::Overlay::Sharpness(), 0.50f), "sharpness 0.50");

    Check(!BineShaderMods::Overlay::HandleCommand("upscaler=external"),
          "external is refused without upscaler_backend");
    Check(BineShaderMods::Overlay::HandleCommand("upscaler=off"), "upscaler=off is accepted");
    Check(BineShaderMods::Overlay::Upscaler() == BineShaderMods::Overlay::UpscalerMode::kOff,
          "off is published");
    Check(BineShaderMods::Overlay::RuntimePluginPath() == nullptr,
          "off stops the menu from loading the bundled upscaler");
    Check(BineShaderMods::Overlay::SuppressFramePlugin(),
          "off suppresses the profile's upscaler plugin");
    Check(BineShaderMods::Overlay::HandleCommand("upscaler=builtin"),
          "builtin is accepted next to the bundled upscaler");
    Check(!BineShaderMods::Overlay::SuppressFramePlugin(),
          "builtin restores the profile's upscaler plugin");
    Check(BineShaderMods::Overlay::RuntimePluginPath() != nullptr,
          "builtin publishes a plugin path");
    Check(std::strstr(BineShaderMods::Overlay::HostBackendPath(), "libbine") == nullptr,
          "builtin requests the plugin's spatial path");
    Check(BineShaderMods::Overlay::HandleCommand("scale_mode=swapchain_upscale"),
          "scale_mode=swapchain_upscale is accepted");
    BineShaderMods::Overlay::MenuSnapshot restart = BineShaderMods::Overlay::Snapshot();
    Check(std::strstr(restart.items[2].value, "after restart") != nullptr,
          "preset is restart-only in swapchain_upscale");
    Check(!BineShaderMods::Overlay::HandleCommand("bogus=1"), "unknown keys are rejected");

    // Save preserves unrelated lines and replaces only the menu's keys.
    Check(BineShaderMods::Overlay::SaveProfileTo(saved), "SaveProfileTo writes the profile");
    const std::string text = ReadFile(saved);
    Check(text.find("# keep this comment") != std::string::npos, "comment is preserved");
    Check(text.find("plugin=/tmp/libbine_upscaler.so") != std::string::npos,
          "unrelated keys are preserved");
    Check(text.find("custom_key=keep-me") != std::string::npos, "custom key is preserved");
    Check(CountLinesWith(text, "enabled=") == 1, "enabled is written once");
    Check(CountLinesWith(text, "sharpness=") == 1, "sharpness is written once");
    Check(text.find("overlay=1") != std::string::npos, "overlay=1 is saved");
    Check(text.find("overlay_key=F9") != std::string::npos, "overlay_key is saved");
    Check(text.find("overlay_upscaler=builtin") != std::string::npos,
          "the menu's upscaler choice is saved");
    Check(text.find("scale_mode=swapchain_upscale") != std::string::npos,
          "scale_mode is saved");
    Check(text.find("render_scale=0.82") != std::string::npos, "render_scale is saved");
    Check(text.find("sharpness=0.50") != std::string::npos, "sharpness is saved");

    Check(BineShaderMods::Overlay::HandleCommand("save"), "the save command writes the profile");
    const std::string live = ReadFile(profile);
    Check(live.find("overlay_upscaler=builtin") != std::string::npos,
          "SaveProfile uses the active profile path");

    // The draw list stays inside the swapchain and contains text and rectangles.
    BineShaderMods::Overlay::UiDrawList drawn;
    const char* status[] = {"upscaler: spatial", "render 320x180 display 640x360",
                            "plugin: replaced", "fps 60.0"};
    BineShaderMods::Overlay::BuildUi(BineShaderMods::Overlay::Snapshot(), status, 4, 640, 360,
                                     &drawn);
    Check(!drawn.vertices.empty(), "open menu produces geometry");
    Check(drawn.vertices.size() % 6 == 0, "geometry uses two triangles per quad");
    bool inside = true;
    bool has_text = false;
    bool has_rectangle = false;
    for (const BineShaderMods::Overlay::UiVertex& vertex : drawn.vertices) {
        inside = inside && vertex.x >= 0.0f && vertex.x <= 640.0f && vertex.y >= 0.0f &&
                 vertex.y <= 360.0f;
        has_text = has_text || vertex.u >= 0.0f;
        has_rectangle = has_rectangle || vertex.u < 0.0f;
    }
    Check(inside, "every UI vertex is inside the swapchain");
    Check(has_text, "text quads sample the font atlas");
    Check(has_rectangle, "panel and selection quads use the solid path");

    BineShaderMods::Overlay::HandleCommand("escape");
    Check(!BineShaderMods::Overlay::IsOpen(), "escape closes the menu");
    Check(BineShaderMods::Overlay::HandleCommand("open"), "open command");
    Check(BineShaderMods::Overlay::HandleCommand("close"), "close command");
    Check(!BineShaderMods::Overlay::IsOpen(), "close command closes the menu");

    if (failures != 0) {
        std::fprintf(stderr, "test_overlay_model: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_overlay_model: model, presets, sharpness, save and layout OK\n");
    return 0;
}
