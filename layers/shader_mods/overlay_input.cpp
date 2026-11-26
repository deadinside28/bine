// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: input for the Insert menu (overlay_input.h).

#include "overlay_input.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>

#include "layer_state.h"
#include "overlay_model.h"

namespace BineShaderMods::Overlay {

namespace {

using Clock = std::chrono::steady_clock;

struct X11Api {
    void* display = nullptr;
    int (*query_keymap)(void*, char[32]) = nullptr;
    bool baseline = false;
    unsigned long (*string_to_keysym)(const char*) = nullptr;
    unsigned char (*keysym_to_keycode)(void*, unsigned long) = nullptr;
    unsigned char toggle_code = 0;
    unsigned char toggle_fallbacks[3] = {};
    size_t toggle_fallback_count = 0;
    unsigned char up_code = 0;
    unsigned char down_code = 0;
    unsigned char left_code = 0;
    unsigned char right_code = 0;
    unsigned char enter_code = 0;
    unsigned char escape_code = 0;
    bool previous_toggle = false;
    bool previous_fallbacks[3] = {};
    bool previous_up = false;
    bool previous_down = false;
    bool previous_left = false;
    bool previous_right = false;
    bool previous_enter = false;
    bool previous_escape = false;
    bool ready = false;
};

X11Api g_x11;
std::once_flag g_x11_once;
Clock::time_point g_last_x11_poll{};

// vkQueuePresentKHR can be called from several threads; the X11 state and the control-file
// baseline are shared, so the whole poll runs under one mutex.
std::mutex g_poll_mutex;

bool EqualsNoCase(const char* left, const char* right) {
    if (left == nullptr || right == nullptr) {
        return false;
    }
    while (*left != '\0' && *right != '\0') {
        char a = *left++;
        char b = *right++;
        if (a >= 'A' && a <= 'Z') {
            a = static_cast<char>(a - 'A' + 'a');
        }
        if (b >= 'A' && b <= 'Z') {
            b = static_cast<char>(b - 'A' + 'a');
        }
        if (a != b) {
            return false;
        }
    }
    return *left == '\0' && *right == '\0';
}

bool FallbackKeysEnabled() {
    const char* env = std::getenv("BINE_OVERLAY_FALLBACK_KEYS");
    return env == nullptr || env[0] == '\0' || std::strcmp(env, "0") != 0;
}

void LoadX11() {
    void* library = dlopen("libX11.so.6", RTLD_NOW | RTLD_LOCAL);
    if (library == nullptr) {
        Log("bine-shader-mods: overlay input: libX11.so.6 unavailable, using control-file "
            "fallback (%s)\n",
            ControlPath());
        return;
    }
    using OpenDisplay = void* (*)(const char*);
    auto open = reinterpret_cast<OpenDisplay>(
        reinterpret_cast<void (*)()>(dlsym(library, "XOpenDisplay")));
    auto query = reinterpret_cast<int (*)(void*, char[32])>(
        reinterpret_cast<void (*)()>(dlsym(library, "XQueryKeymap")));
    auto to_keysym = reinterpret_cast<unsigned long (*)(const char*)>(
        reinterpret_cast<void (*)()>(dlsym(library, "XStringToKeysym")));
    auto to_keycode = reinterpret_cast<unsigned char (*)(void*, unsigned long)>(
        reinterpret_cast<void (*)()>(dlsym(library, "XKeysymToKeycode")));
    if (open == nullptr || query == nullptr || to_keysym == nullptr || to_keycode == nullptr) {
        Log("bine-shader-mods: overlay input: X11 symbols missing, using control-file "
            "fallback (%s)\n",
            ControlPath());
        return;
    }
    void* display = open(nullptr);
    if (display == nullptr) {
        Log("bine-shader-mods: overlay input: no X11 display, using control-file "
            "fallback (%s)\n",
            ControlPath());
        return;
    }
    g_x11.display = display;
    g_x11.query_keymap = query;
    g_x11.string_to_keysym = to_keysym;
    g_x11.keysym_to_keycode = to_keycode;
    const auto code = [&](const char* name) -> unsigned char {
        const unsigned long keysym = to_keysym(name);
        return keysym != 0 ? to_keycode(display, keysym) : 0;
    };
    g_x11.toggle_code = code(KeyName());
    const auto add_fallback = [&](const char* name) {
        if (g_x11.toggle_fallback_count >= 3) {
            return;
        }
        const unsigned char kc = code(name);
        if (kc == 0 || kc == g_x11.toggle_code) {
            return;
        }
        for (size_t i = 0; i < g_x11.toggle_fallback_count; ++i) {
            if (g_x11.toggle_fallbacks[i] == kc) {
                return;
            }
        }
        g_x11.toggle_fallbacks[g_x11.toggle_fallback_count++] = kc;
    };
    if (EqualsNoCase(KeyName(), "Insert")) {
        add_fallback("KP_Insert");
        if (FallbackKeysEnabled()) {
            add_fallback("F10");
            add_fallback("Home");
        }
    }
    g_x11.up_code = code("Up");
    g_x11.down_code = code("Down");
    g_x11.left_code = code("Left");
    g_x11.right_code = code("Right");
    g_x11.enter_code = code("Return");
    g_x11.escape_code = code("Escape");
    g_x11.ready = true;
    Log("bine-shader-mods: overlay input: X11 active (key=%s code=%u, fallbacks=%zu, "
        "ctl=%s)\n",
        KeyName(), static_cast<unsigned>(g_x11.toggle_code), g_x11.toggle_fallback_count,
        ControlPath());
}

bool Down(const unsigned char keys[32], unsigned char code) {
    return code != 0 && (keys[code / 8] & (1u << (code % 8))) != 0;
}

void PollX11() {
    std::call_once(g_x11_once, LoadX11);
    if (!g_x11.ready || g_x11.query_keymap == nullptr) {
        return;
    }
    const Clock::time_point now = Clock::now();
    if (g_last_x11_poll.time_since_epoch().count() != 0 &&
        now - g_last_x11_poll < std::chrono::milliseconds(30)) {
        return;
    }
    g_last_x11_poll = now;
    unsigned char keys[32] = {};
    g_x11.query_keymap(g_x11.display, reinterpret_cast<char*>(keys));
    const bool toggle = Down(keys, g_x11.toggle_code);
    bool fallback_down[3] = {};
    bool fallback_edge = false;
    for (size_t i = 0; i < g_x11.toggle_fallback_count; ++i) {
        fallback_down[i] = Down(keys, g_x11.toggle_fallbacks[i]);
        if (fallback_down[i] && !g_x11.previous_fallbacks[i]) {
            fallback_edge = true;
        }
    }
    const bool up = Down(keys, g_x11.up_code);
    const bool down = Down(keys, g_x11.down_code);
    const bool left = Down(keys, g_x11.left_code);
    const bool right = Down(keys, g_x11.right_code);
    const bool enter = Down(keys, g_x11.enter_code);
    const bool escape = Down(keys, g_x11.escape_code);
    // The first sample only establishes the baseline: a key held while the game starts must not
    // open the menu by itself.
    if (!g_x11.baseline) {
        g_x11.baseline = true;
        g_x11.previous_toggle = toggle;
        for (size_t i = 0; i < g_x11.toggle_fallback_count; ++i) {
            g_x11.previous_fallbacks[i] = fallback_down[i];
        }
        g_x11.previous_up = up;
        g_x11.previous_down = down;
        g_x11.previous_left = left;
        g_x11.previous_right = right;
        g_x11.previous_enter = enter;
        g_x11.previous_escape = escape;
        return;
    }
    if ((toggle && !g_x11.previous_toggle) || fallback_edge) {
        Toggle();
    }
    if (!IsOpen()) {
        g_x11.previous_toggle = toggle;
        for (size_t i = 0; i < g_x11.toggle_fallback_count; ++i) {
            g_x11.previous_fallbacks[i] = fallback_down[i];
        }
        g_x11.previous_up = up;
        g_x11.previous_down = down;
        g_x11.previous_left = left;
        g_x11.previous_right = right;
        g_x11.previous_enter = enter;
        g_x11.previous_escape = escape;
        return;
    }
    if (up && !g_x11.previous_up) {
        MoveSelection(-1);
    }
    if (down && !g_x11.previous_down) {
        MoveSelection(1);
    }
    if (left && !g_x11.previous_left) {
        Adjust(-1);
    }
    if (right && !g_x11.previous_right) {
        Adjust(1);
    }
    if (enter && !g_x11.previous_enter) {
        Activate();
    }
    if (escape && !g_x11.previous_escape) {
        Close();
    }
    g_x11.previous_toggle = toggle;
    for (size_t i = 0; i < g_x11.toggle_fallback_count; ++i) {
        g_x11.previous_fallbacks[i] = fallback_down[i];
    }
    g_x11.previous_up = up;
    g_x11.previous_down = down;
    g_x11.previous_left = left;
    g_x11.previous_right = right;
    g_x11.previous_enter = enter;
    g_x11.previous_escape = escape;
}

struct ControlFile {
    bool initialized = false;
    bool seen = false;    // at least one successful stat
    bool baseline = false; // the first existing file was recorded without executing it
    ino_t inode = 0;
    off_t size = 0;
    long long seconds = 0;
    long nanoseconds = 0;
    Clock::time_point last_check{};
};

ControlFile g_control;
ControlFile g_toggle_trigger;

void PollToggleTrigger(const char* ctl_path) {
    if (ctl_path == nullptr || ctl_path[0] == '\0') {
        return;
    }
    const std::string trigger_path = std::string{ctl_path} + ".toggle";
    struct stat status {};
    if (stat(trigger_path.c_str(), &status) != 0) {
        if (!g_toggle_trigger.seen) {
            g_toggle_trigger.baseline = true;
        }
        g_toggle_trigger.initialized = false;
        return;
    }
    g_toggle_trigger.seen = true;
    const bool changed = !g_toggle_trigger.initialized || status.st_ino != g_toggle_trigger.inode ||
                         status.st_size != g_toggle_trigger.size ||
                         status.st_mtim.tv_sec != g_toggle_trigger.seconds ||
                         status.st_mtim.tv_nsec != g_toggle_trigger.nanoseconds;
    g_toggle_trigger.initialized = true;
    g_toggle_trigger.inode = status.st_ino;
    g_toggle_trigger.size = status.st_size;
    g_toggle_trigger.seconds = status.st_mtim.tv_sec;
    g_toggle_trigger.nanoseconds = status.st_mtim.tv_nsec;
    if (!changed) {
        return;
    }
    if (!g_toggle_trigger.baseline) {
        g_toggle_trigger.baseline = true;
        return;
    }
    unlink(trigger_path.c_str());
    g_toggle_trigger.initialized = false;
    Toggle();
}

void PollControlFile() {
    const Clock::time_point now = Clock::now();
    if (g_control.last_check.time_since_epoch().count() != 0 &&
        now - g_control.last_check < std::chrono::milliseconds(100)) {
        return;
    }
    g_control.last_check = now;
    const char* path = ControlPath();
    if (path == nullptr || path[0] == '\0') {
        return;
    }
    PollToggleTrigger(path);
    struct stat status {};
    if (stat(path, &status) != 0) {
        // No file at startup means there is no stale command to protect against: the first file
        // that appears later must be executed.
        if (!g_control.seen) {
            g_control.baseline = true;
        }
        g_control.initialized = false;
        return;
    }
    g_control.seen = true;
    const bool changed = !g_control.initialized || status.st_ino != g_control.inode ||
                         status.st_size != g_control.size ||
                         status.st_mtim.tv_sec != g_control.seconds ||
                         status.st_mtim.tv_nsec != g_control.nanoseconds;
    g_control.initialized = true;
    g_control.inode = status.st_ino;
    g_control.size = status.st_size;
    g_control.seconds = status.st_mtim.tv_sec;
    g_control.nanoseconds = status.st_mtim.tv_nsec;
    if (!changed) {
        return;
    }
    // First sight records the file without applying it: a stale command from a previous run must
    // not pop the menu open.
    if (!g_control.baseline) {
        g_control.baseline = true;
        return;
    }
    std::FILE* file = std::fopen(path, "r");
    if (file == nullptr) {
        return;
    }
    // The path can be replaced between stat() and fopen(): record the identity of the file that was
    // actually opened, or the next poll sees the new file as changed again and runs the commands
    // twice. This holds for the atomic replace bine-mod-ctl does; an in-place rewrite of the same
    // inode can still be sampled twice.
    struct stat opened {};
    if (fstat(fileno(file), &opened) == 0) {
        g_control.inode = opened.st_ino;
        g_control.size = opened.st_size;
        g_control.seconds = opened.st_mtim.tv_sec;
        g_control.nanoseconds = opened.st_mtim.tv_nsec;
    }
    char buffer[8192];
    const size_t count = std::fread(buffer, 1, sizeof(buffer) - 1, file);
    std::fclose(file);
    buffer[count] = '\0';
    size_t begin = 0;
    int executed = 0;
    while (begin < count && executed < 16) {
        const size_t newline = std::strchr(buffer + begin, '\n') != nullptr
                                   ? static_cast<size_t>(std::strchr(buffer + begin, '\n') -
                                                         buffer)
                                   : count;
        std::string line{buffer + begin, newline - begin};
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (HandleCommand(line.c_str())) {
            ++executed;
        }
        if (newline == count) {
            break;
        }
        begin = newline + 1;
    }
}

} // namespace

void PollInput() {
    if (!Enabled()) {
        return;
    }
    std::scoped_lock guard{g_poll_mutex};
    PollControlFile();
    PollX11();
}

} // namespace BineShaderMods::Overlay
