#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
BUILD_DIR="${BINE_BUILD_DIR:-$ROOT/out/build}"
RUN_TESTS=0
for arg in "$@"; do
    case "$arg" in
        --test) RUN_TESTS=1 ;;
    esac
done

GENERATOR=()
if command -v ninja >/dev/null 2>&1; then
    GENERATOR=(-G Ninja)
fi

cmake -S "$ROOT" -B "$BUILD_DIR" "${GENERATOR[@]}" -DCMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE:-RelWithDebInfo}"
cmake --build "$BUILD_DIR"

# The PC-games Vulkan layer (layers/shader_mods) is built for Linux and Windows; macOS runs the
# PS4 frontends only for now.
if [[ "$(uname -s)" == Darwin ]]; then
    echo "bine: layers/shader_mods is not built on macOS"
elif [[ -f "$ROOT/layers/shader_mods/build.sh" ]]; then
    bash "$ROOT/layers/shader_mods/build.sh"
fi

if [[ "$RUN_TESTS" == "1" ]]; then
    ctest --test-dir "$BUILD_DIR" --output-on-failure
    if command -v python3 >/dev/null 2>&1; then
        PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s "$ROOT/tests" -p 'test_*.py'
    fi
fi
