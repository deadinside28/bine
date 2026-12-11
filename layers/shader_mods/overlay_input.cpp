// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: input for the Insert menu (overlay_input.h).

#include "overlay_input.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

#include <dlfcn.h>
#include <sys/stat.h>
#include <ctime>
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
    unsigned char tab_code = 0;
    unsigned char q_code = 0;
    unsigned char e_code = 0;
    bool previous_toggle = false;
    bool previous_fallbacks[3] = {};
    bool previous_up = false;
    bool previous_down = false;
    bool previous_left = false;
    bool previous_right = false;
    bool previous_enter = false;
    bool previous_escape = false;
    bool previous_tab = false;
    bool previous_q = false;
    bool previous_e = false;
    bool ready = false;
};

X11Api g_x11;
std::once_flag g_x11_once;

enum ActionBit : uint32_t {
    kActionToggle = 1u << 0,
    kActionUp = 1u << 1,
    kActionDown = 1u << 2,
    kActionLeft = 1u << 3,
    kActionRight = 1u << 4,
    kActionEnter = 1u << 5,
    kActionEscape = 1u << 6,
    kActionTabNext = 1u << 7,
    kActionTabPrev = 1u << 8,
};

std::atomic<uint32_t> g_pending_actions{0};
std::atomic<StatusWriter> g_status_writer{nullptr};

void QueueAction(uint32_t bit) {
    g_pending_actions.fetch_or(bit, std::memory_order_release);
}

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
    g_x11.tab_code = code("Tab");
    g_x11.q_code = code("q");
    g_x11.e_code = code("e");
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
    const bool tab = Down(keys, g_x11.tab_code);
    const bool q = Down(keys, g_x11.q_code);
    const bool e = Down(keys, g_x11.e_code);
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
        g_x11.previous_tab = tab;
        g_x11.previous_q = q;
        g_x11.previous_e = e;
        return;
    }
    uint32_t actions = 0;
    if ((toggle && !g_x11.previous_toggle) || fallback_edge) {
        actions |= kActionToggle;
    }
    if (IsOpen()) {
        if (up && !g_x11.previous_up) {
            actions |= kActionUp;
        }
        if (down && !g_x11.previous_down) {
            actions |= kActionDown;
        }
        if (left && !g_x11.previous_left) {
            actions |= kActionLeft;
        }
        if (right && !g_x11.previous_right) {
            actions |= kActionRight;
        }
        if (enter && !g_x11.previous_enter) {
            actions |= kActionEnter;
        }
        if (escape && !g_x11.previous_escape) {
            actions |= kActionEscape;
        }
        if ((tab && !g_x11.previous_tab) || (e && !g_x11.previous_e)) {
            actions |= kActionTabNext;
        }
        if (q && !g_x11.previous_q) {
            actions |= kActionTabPrev;
        }
    }
    if (actions != 0) {
        QueueAction(actions);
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
    g_x11.previous_tab = tab;
    g_x11.previous_q = q;
    g_x11.previous_e = e;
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

void PollToggleTrigger(const char* trigger_path) {
    if (trigger_path == nullptr || trigger_path[0] == '\0') {
        return;
    }
    struct stat status {};
    if (stat(trigger_path, &status) != 0) {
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
    unlink(trigger_path);
    g_toggle_trigger.initialized = false;
    QueueAction(kActionToggle);
}

void PollControlFile(const char* path, const char* trigger_path) {
    if (path == nullptr || path[0] == '\0') {
        return;
    }
    PollToggleTrigger(trigger_path);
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
        char* nl_ptr = std::strchr(buffer + begin, '\n');
        const size_t newline = nl_ptr != nullptr ? static_cast<size_t>(nl_ptr - buffer) : count;
        size_t end = newline;
        if (end > begin && buffer[end - 1] == '\r') {
            --end;
        }
        const char saved_ch = buffer[end];
        buffer[end] = '\0';
        if (HandleCommand(buffer + begin)) {
            ++executed;
        }
        buffer[end] = saved_ch;
        if (newline == count) {
            break;
        }
        begin = newline + 1;
    }
}

struct InputWorker {
    std::mutex mutex;
    std::condition_variable cv;
    std::thread thread;
    bool stop = false;
    std::atomic<bool> running{false};

    ~InputWorker() {
        Stop();
    }

    void Start() {
        std::scoped_lock guard{mutex};
        if (thread.joinable()) {
            return;
        }
        stop = false;
        running.store(true, std::memory_order_release);
        thread = std::thread([this] { Run(); });
    }

    void Stop() {
        std::thread to_join;
        {
            std::scoped_lock guard{mutex};
            if (!thread.joinable()) {
                return;
            }
            stop = true;
            running.store(false, std::memory_order_release);
            cv.notify_all();
            to_join = std::move(thread);
        }
        to_join.join();
    }

    void NotifyWake() { cv.notify_one(); }

    void Run() {
        std::string cached_ctl;
        std::string cached_trigger;
        if (const char* init_ctl = ControlPath(); init_ctl != nullptr && init_ctl[0] != '\0') {
            cached_ctl = init_ctl;
            cached_trigger = cached_ctl + ".toggle";
        }
        for (;;) {
            const uint64_t t0 = CpuTelemetry::MonoNs();
            if (cached_ctl.empty()) {
                if (const char* p = ControlPath(); p != nullptr && p[0] != '\0') {
                    cached_ctl = p;
                    cached_trigger = cached_ctl + ".toggle";
                }
            }
            PollControlFile(cached_ctl.c_str(), cached_trigger.c_str());
            PollX11();
            CpuTelemetry::AddInputNs(CpuTelemetry::MonoNs() - t0);
            if (StatusWriter writer = g_status_writer.load(std::memory_order_acquire)) {
                writer();
            }
            // Adaptive background polling: ~16.7 Hz (60 ms) while closed, ~55.6 Hz (18 ms) open.
            const auto sleep_dur =
                IsOpen() ? std::chrono::milliseconds(18) : std::chrono::milliseconds(60);
            std::unique_lock lock{mutex};
            if (cv.wait_for(lock, sleep_dur, [this] { return stop; })) {
                break;
            }
        }
    }
};

InputWorker g_worker;

} // namespace

void SetStatusWriter(StatusWriter writer) {
    g_status_writer.store(writer, std::memory_order_release);
}

void PollInput() {
    if (!Enabled()) {
        return;
    }
    if (!g_worker.running.load(std::memory_order_acquire)) {
        g_worker.Start();
    }
    const uint32_t actions = g_pending_actions.exchange(0, std::memory_order_acq_rel);
    if (actions == 0) {
        return;
    }
    const uint64_t t0 = CpuTelemetry::MonoNs();
    if ((actions & kActionToggle) != 0) {
        Toggle();
        g_worker.NotifyWake();
    }
    if (!IsOpen()) {
        CpuTelemetry::AddInputNs(CpuTelemetry::MonoNs() - t0);
        return;
    }
    if ((actions & kActionUp) != 0) {
        MoveSelection(-1);
    }
    if ((actions & kActionDown) != 0) {
        MoveSelection(1);
    }
    if ((actions & kActionLeft) != 0) {
        Adjust(-1);
    }
    if ((actions & kActionRight) != 0) {
        Adjust(1);
    }
    if ((actions & kActionEnter) != 0) {
        Activate();
    }
    if ((actions & kActionEscape) != 0) {
        Close();
    }
    if ((actions & kActionTabNext) != 0) {
        SwitchTab(1);
    }
    if ((actions & kActionTabPrev) != 0) {
        SwitchTab(-1);
    }
    CpuTelemetry::AddInputNs(CpuTelemetry::MonoNs() - t0);
}

void ShutdownInput() {
    g_worker.Stop();
}

} // namespace BineShaderMods::Overlay
