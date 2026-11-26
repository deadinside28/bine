// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "bine/frontend.h"
#include "bine/shader_frontend_abi.h"
#include "shim/bine_frontend_loader.h"
#include "shim/bine_host_bridge.h"

extern "C" const BineShaderCoreApi* bine_shader_core_get_api(void);

namespace {

void Check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

} // namespace

int main(int argc, char** argv) {
    const char* path = (argc > 1 && argv[1] && *argv[1]) ? argv[1] : BINE_PS4_MODULE_PATH;
    const BineCoreApi* core_api = BineHost::EnsureStandaloneCoreApi(bine_shader_core_get_api());
    Check(core_api != nullptr, "BineHost::CoreApi() must be populated");
    Check(core_api->shader_core_api != nullptr, "BineCoreApi::shader_core_api must be non-null");

    for (int iter = 0; iter < 2; ++iter) {
        BineHost::LoadedFrontendModule loaded{};
        const bool ok = BineHost::LoadFrontendModule(path, core_api, loaded);
        if (!ok) {
            std::fprintf(stderr, "FAIL: LoadFrontendModule(%s): %s\n", path, loaded.error.c_str());
            return 1;
        }
        Check(loaded.module != nullptr, "module pointer non-null");
        Check(loaded.module->frontend_id != nullptr &&
                  std::strcmp(loaded.module->frontend_id, "bine.ps4") == 0,
              "frontend_id == bine.ps4");
        Check(loaded.module->get_memory_ops != nullptr, "get_memory_ops present");
        Check(loaded.module->get_game_hints != nullptr, "get_game_hints present");
        Check(loaded.module->get_mod_host_ops != nullptr, "get_mod_host_ops present");
        Check(loaded.module->get_runtime_services != nullptr, "get_runtime_services present");

        BineHost::UnloadFrontendModule(loaded);
        Check(loaded.library == nullptr && loaded.module == nullptr, "unloaded cleanly");
    }

    std::printf("PASS: frontend dlopen load/init/shutdown (%s)\n", path);
    return 0;
}
