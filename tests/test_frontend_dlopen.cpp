// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#ifndef _WIN32
#include <sys/wait.h>
#endif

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

int RunBineHostSelfTest(const char* host_bin, const char* frontend_path) {
    if (!host_bin || !*host_bin) {
        return 0;
    }
    const std::string cmd =
        std::string("\"") + host_bin + "\" --frontend \"" + frontend_path + "\" --self-test";
    const int status = std::system(cmd.c_str());
    if (status == -1) {
        return -1;
    }
#ifndef _WIN32
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    return -1;
#else
    return status;
#endif
}

} // namespace

int main(int argc, char** argv) {
    const char* path = (argc > 1 && argv[1] && *argv[1]) ? argv[1] : BINE_PS4_MODULE_PATH;
    const char* host_bin = (argc > 2 && argv[2] && *argv[2]) ? argv[2] : std::getenv("BINE_HOST_BIN");
    const BineCoreApi* core_api =
        bine_core_host_ensure_standalone_core_api(bine_shader_core_get_api());
    Check(core_api != nullptr, "BineHost::CoreApi() must be populated");
    Check(core_api->struct_size >= sizeof(BineCoreApi), "BineCoreApi::struct_size valid");
    Check(core_api->shader_core_api != nullptr, "BineCoreApi::shader_core_api must be non-null");

    for (int iter = 0; iter < 2; ++iter) {
        BineHost::LoadedFrontendModule loaded{};
        const bool ok = BineHost::LoadFrontendModule(path, core_api, loaded);
        if (!ok) {
            std::fprintf(stderr, "FAIL: LoadFrontendModule(%s): %s\n", path, loaded.error.c_str());
            return 1;
        }
        Check(loaded.module != nullptr, "module pointer non-null");
        Check(loaded.module->frontend_id != nullptr && loaded.module->frontend_id[0] != '\0',
              "frontend_id non-empty");

        const bool is_ps4 = std::strcmp(loaded.module->frontend_id, "bine.ps4") == 0;
        if (is_ps4) {
            Check(loaded.module->get_memory_ops != nullptr, "bine.ps4 get_memory_ops present");
            Check(loaded.module->get_game_hints != nullptr, "bine.ps4 get_game_hints present");
            Check(loaded.module->get_mod_host_ops != nullptr, "bine.ps4 get_mod_host_ops present");
            Check(loaded.module->get_runtime_services != nullptr,
                  "bine.ps4 get_runtime_services present");
            Check(loaded.module->run != nullptr, "bine.ps4 run() must be non-null");
            Check(loaded.module->handle_fault != nullptr, "bine.ps4 handle_fault() must be non-null");
            Check(loaded.module->poll_input != nullptr, "bine.ps4 poll_input() must be non-null");
        }

        const BineGuestMemoryOps* mem =
            loaded.module->get_memory_ops ? loaded.module->get_memory_ops() : nullptr;
        const BineGameHints* hints =
            loaded.module->get_game_hints ? loaded.module->get_game_hints() : nullptr;
        const BineModHostOps* mods =
            loaded.module->get_mod_host_ops ? loaded.module->get_mod_host_ops() : nullptr;
        const BineRuntimeServices* svc =
            loaded.module->get_runtime_services ? loaded.module->get_runtime_services() : nullptr;

        if (is_ps4) {
            Check(mem != nullptr, "bine.ps4 get_memory_ops() must be non-null");
            Check(hints != nullptr, "bine.ps4 get_game_hints() must be non-null");
            Check(mods != nullptr, "bine.ps4 get_mod_host_ops() must be non-null");
            Check(svc != nullptr, "bine.ps4 get_runtime_services() must be non-null");
        }
        if (mem != nullptr) {
            Check(mem->struct_size >= sizeof(BineGuestMemoryOps) &&
                      mem->abi_version == BINE_FRONTEND_ABI_VERSION,
                  "BineGuestMemoryOps ABI valid");
        }
        if (hints != nullptr) {
            Check(hints->struct_size >= sizeof(BineGameHints) &&
                      hints->abi_version == BINE_FRONTEND_ABI_VERSION,
                  "BineGameHints ABI valid");
        }
        if (mods != nullptr) {
            Check(mods->struct_size >= sizeof(BineModHostOps) &&
                      mods->abi_version == BINE_FRONTEND_ABI_VERSION,
                  "BineModHostOps ABI valid");
        }
        if (svc != nullptr) {
            Check(svc->struct_size >= sizeof(BineRuntimeServices) &&
                      svc->abi_version == BINE_FRONTEND_ABI_VERSION,
                  "BineRuntimeServices ABI valid");
        }

        if (loaded.module->load_image != nullptr) {
            BineFrontendImageDesc desc{};
            bine_frontend_image_desc_init(&desc);
            Check(loaded.module->load_image(&desc) == 0, "load_image(&empty_desc) == 0");
        }
        if (loaded.module->run != nullptr) {
            char arg0[] = "test_frontend_dlopen";
            char arg1[] = "--self-test";
            char* run_argv[] = {arg0, arg1, nullptr};
            Check(loaded.module->run(2, run_argv) == 0, "run(--self-test) == 0");
        }

        BineHost::UnloadFrontendModule(loaded);
        Check(loaded.library == nullptr && loaded.module == nullptr, "unloaded cleanly");
    }

    if (host_bin && *host_bin) {
        const int host_rc = RunBineHostSelfTest(host_bin, path);
        Check(host_rc == 0, "bine-host --self-test exited 0");
    }

    std::printf("PASS: frontend dlopen load/init/shutdown (%s)\n", path);
    return 0;
}
