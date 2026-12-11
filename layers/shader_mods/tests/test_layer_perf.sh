#!/usr/bin/env bash
# test_layer_perf.sh [LAYER_DIR]: hot-path CPU overhead & X11 non-blocking present test for
# VK_LAYER_BINE_shader_mods (`scale_mode=drs_viewport`, `render_scale=0.50`, `libbine_upscaler.so`).
#
# Verifies:
#   1. 100k GDPA vkCmdBindPipeline + vkCmdDrawIndexed, 100k full DXVK draw loops (1T & 4T),
#      100k descriptor template/set updates, 50k barriers, 50 full upscale frames, and 500 presents.
#   2. Zero blocking XQueryKeymap calls on vkQueuePresentKHR (`present_xquerykeymap=0`) via LD_PRELOAD spy.
#   3. Built-in zero-alloc CPU telemetry (`layer_cpu_us`, `submit_us`, `present_us`, `input_us`) in overlay.status.
set -euo pipefail
mkdir -p /tmp/opencode
here=$(cd "$(dirname "$0")" && pwd)
layer_dir=${1:-$here/../../out/layers}
if [[ ! -d "$layer_dir" && -z "${1:-}" && -d "$here/../../../out/layers" ]]; then
    layer_dir="$here/../../../out/layers"
fi
layer_dir=$(cd "$layer_dir" 2>/dev/null && pwd) || layer_dir=${1:-$here/../../out/layers}
if [[ ! -f $layer_dir/libbine_shader_mods.so || ! -f $layer_dir/libbine_upscaler.so ]]; then
    echo "no layer build in $layer_dir; run: bash layers/shader_mods/build.sh" >&2
    exit 2
fi
work=$(mktemp -d "${TMPDIR:-/tmp}/bine-layer-perf.XXXXXX")
if ! mkdir -p "$work/bin" || ! cp /bin/true "$work/bin/probe" 2>/dev/null || ! "$work/bin/probe" 2>/dev/null; then
    rm -rf "$work"
    work=$(mktemp -d "$layer_dir/../bine-layer-perf.XXXXXX")
fi
XVFB_PID=""
trap 'rm -rf "$work" 2>/dev/null || true; if [[ -n "$XVFB_PID" ]]; then kill "$XVFB_PID" 2>/dev/null || true; fi' EXIT
mkdir -p "$work/spv" "$work/conf/bine/games" "$work/home" "$work/rt/bine"

cat > "$work/x11_spy.c" << 'CEOF'
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <string.h>

static atomic_ulong g_total_xqk = 0;
static atomic_ulong g_present_xqk = 0;
static _Thread_local int g_in_present = 0;
static int (*g_real_xqk)(void*, char[32]) = NULL;

void bine_bench_enter_present(void) { g_in_present = 1; }
void bine_bench_leave_present(void) { g_in_present = 0; }
unsigned long bine_bench_total_xquerykeymap(void) { return atomic_load(&g_total_xqk); }
unsigned long bine_bench_present_xquerykeymap(void) { return atomic_load(&g_present_xqk); }

static int spy_XQueryKeymap(void* dpy, char keys[32]) {
    atomic_fetch_add(&g_total_xqk, 1);
    if (g_in_present) atomic_fetch_add(&g_present_xqk, 1);
    return g_real_xqk ? g_real_xqk(dpy, keys) : 0;
}

void* dlsym(void* handle, const char* symbol) {
    static void* (*real_dlsym)(void*, const char*) = NULL;
    if (!real_dlsym) {
        real_dlsym = (void* (*)(void*, const char*))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    }
    void* sym = real_dlsym(handle, symbol);
    if (symbol && strcmp(symbol, "XQueryKeymap") == 0 && sym != NULL) {
        g_real_xqk = (int (*)(void*, char[32]))sym;
        return (void*)&spy_XQueryKeymap;
    }
    return sym;
}
CEOF

nix-shell -p gcc glslang vulkan-headers vulkan-loader xorg.libX11 --run "
    glslangValidator -V '$here/shaders/metaphor_scene.vert' -o '$work/spv/scene.vert.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/metaphor_scene.frag' -o '$work/spv/scene.frag.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/metaphor_ui.vert' -o '$work/spv/ui.vert.spv' >/dev/null &&
    glslangValidator -V '$here/shaders/metaphor_ui.frag' -o '$work/spv/ui.frag.spv' >/dev/null &&
    gcc -O2 -shared -fPIC '$work/x11_spy.c' -ldl -o '$work/libx11_spy.so' &&
    g++ -std=c++20 -O2 -Wall -Wextra -Werror '$here/test_layer_perf.cpp' \
        -lvulkan -lX11 -ldl -pthread -o '$work/test_layer_perf'"

if [[ -z "${DISPLAY:-}" ]] && command -v Xvfb >/dev/null 2>&1; then
    Xvfb :98 -screen 0 1280x720x24 >/dev/null 2>&1 &
    XVFB_PID=$!
    sleep 0.25
    export DISPLAY=:98
fi

cat > "$work/conf/bine/games/test_layer_perf.conf" <<CONF
plugin = $layer_dir/libbine_upscaler.so
plugin_mode = replace
intercept_roles = upscaler
scale_mode = drs_viewport
render_scale = 0.50
jitter_mode = projection
overlay = 1
CONF

echo "--- baseline (DISABLE_BINE_MODS=1) ---"
env DISPLAY="${DISPLAY:-}" XDG_CONFIG_HOME="$work/conf" XDG_RUNTIME_DIR="$work/rt" HOME="$work/home" \
    VK_ADD_LAYER_PATH="$layer_dir" VK_INSTANCE_LAYERS=VK_LAYER_BINE_shader_mods \
    DISABLE_BINE_MODS=1 LD_PRELOAD="$work/libx11_spy.so" \
    "$work/test_layer_perf" "$work/spv/scene.vert.spv" "$work/spv/scene.frag.spv" \
    "$work/spv/ui.vert.spv" "$work/spv/ui.frag.spv"

echo "--- active layer (drs_viewport 0.50 + upscaler) ---"
out_log="$work/active.out"
err_log="$work/active.err"
env DISPLAY="${DISPLAY:-}" XDG_CONFIG_HOME="$work/conf" XDG_RUNTIME_DIR="$work/rt" HOME="$work/home" \
    VK_ADD_LAYER_PATH="$layer_dir" VK_INSTANCE_LAYERS=VK_LAYER_BINE_shader_mods \
    BINE_UPSCALER_BACKEND=fsr3 BINE_OVERLAY_STATUS="$work/rt/bine/overlay.status" \
    LD_PRELOAD="$work/libx11_spy.so" \
    "$work/test_layer_perf" "$work/spv/scene.vert.spv" "$work/spv/scene.frag.spv" \
    "$work/spv/ui.vert.spv" "$work/spv/ui.frag.spv" 2>"$err_log" | tee "$out_log"

grep -q "present_xquerykeymap=0" "$out_log"
test -f "$work/rt/bine/overlay.status"
grep -q "^layer_cpu_us=" "$work/rt/bine/overlay.status"
grep -q "^submit_us=" "$work/rt/bine/overlay.status"
grep -q "^present_us=" "$work/rt/bine/overlay.status"
grep -q "^input_us=" "$work/rt/bine/overlay.status"
echo "--- overlay.status telemetry ---"
grep -E "^(fps|upscaler|layer_cpu_us|submit_us|present_us|input_us)=" "$work/rt/bine/overlay.status"
echo "stderr_lines=$(wc -l < "$err_log")"
echo "test_layer_perf: OK"
