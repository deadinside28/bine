// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Production frontend host: loads any BineFrontendModule via dlopen and drives its lifecycle.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "bine/frontend.h"
#include "bine/shader_frontend_abi.h"
#include "shim/bine_frontend_loader.h"
#include "shim/bine_host_bridge.h"

extern "C" const BineShaderCoreApi* bine_shader_core_get_api(void);

namespace {

void PrintUsage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s --frontend <path.so> [--image <path>] [--title-id <id>] "
                 "[--user-dir <dir>] [--game-dir <dir>] [--self-test] [-- ...]\n",
                 argv0);
}

} // namespace

int main(int argc, char** argv) {
    const char* frontend_path = nullptr;
    const char* image_path = nullptr;
    const char* title_id = nullptr;
    const char* user_dir = nullptr;
    const char* game_dir = nullptr;
    bool self_test = false;
    std::vector<char*> passthrough_args;

    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
            PrintUsage(argv[0]);
            return 0;
        }
        if (std::strcmp(arg, "--frontend") == 0 && i + 1 < argc) {
            frontend_path = argv[++i];
        } else if (std::strcmp(arg, "--image") == 0 && i + 1 < argc) {
            image_path = argv[++i];
        } else if (std::strcmp(arg, "--title-id") == 0 && i + 1 < argc) {
            title_id = argv[++i];
        } else if (std::strcmp(arg, "--user-dir") == 0 && i + 1 < argc) {
            user_dir = argv[++i];
        } else if (std::strcmp(arg, "--game-dir") == 0 && i + 1 < argc) {
            game_dir = argv[++i];
        } else if (std::strcmp(arg, "--self-test") == 0) {
            self_test = true;
        } else if (std::strcmp(arg, "--") == 0) {
            for (int j = i + 1; j < argc; ++j) {
                passthrough_args.push_back(argv[j]);
            }
            break;
        } else {
            passthrough_args.push_back(argv[i]);
        }
    }

    if (!frontend_path || !*frontend_path) {
        PrintUsage(argv[0]);
        return 2;
    }

    const BineCoreApi* core_api =
        bine_core_host_ensure_standalone_core_api(bine_shader_core_get_api());
    if (!core_api) {
        std::fprintf(stderr, "bine-host: failed to initialize BineCoreApi\n");
        return 1;
    }

    BineHost::LoadedFrontendModule loaded{};
    if (!BineHost::LoadFrontendModule(frontend_path, core_api, loaded)) {
        std::fprintf(stderr, "bine-host: %s\n", loaded.error.c_str());
        return 1;
    }

    const BineFrontendModule* mod = loaded.module;
    if (mod->get_memory_ops) {
        if (const BineGuestMemoryOps* mem = mod->get_memory_ops()) {
            if (mem->struct_size >= sizeof(BineGuestMemoryOps) &&
                mem->abi_version == BINE_FRONTEND_ABI_VERSION) {
                bine_core_host_register_guest_memory(mem);
            }
        }
    }
    if (mod->get_game_hints) {
        if (const BineGameHints* hints = mod->get_game_hints()) {
            if (hints->struct_size >= sizeof(BineGameHints) &&
                hints->abi_version == BINE_FRONTEND_ABI_VERSION) {
                bine_core_host_register_game_hints(hints);
            }
        }
    }
    if (mod->get_mod_host_ops) {
        if (const BineModHostOps* mods = mod->get_mod_host_ops()) {
            if (mods->struct_size >= sizeof(BineModHostOps) &&
                mods->abi_version == BINE_FRONTEND_ABI_VERSION) {
                bine_core_host_register_mod_host(mods);
            }
        }
    }
    if (mod->get_runtime_services) {
        if (const BineRuntimeServices* svc = mod->get_runtime_services()) {
            if (svc->struct_size >= sizeof(BineRuntimeServices) &&
                svc->abi_version == BINE_FRONTEND_ABI_VERSION) {
                bine_core_host_register_runtime_services(svc);
            }
        }
    }

    int rc = 0;
    if ((image_path || title_id || user_dir || game_dir || self_test) && mod->load_image) {
        BineFrontendImageDesc desc{};
        bine_frontend_image_desc_init(&desc);
        desc.image_path = image_path;
        desc.title_id = title_id;
        desc.user_dir = user_dir;
        desc.game_dir = game_dir;
        rc = mod->load_image(&desc);
        if (rc != 0) {
            std::fprintf(stderr, "bine-host: load_image failed with %d\n", rc);
            BineHost::UnloadFrontendModule(loaded);
            return rc;
        }
    }

    if (mod->run) {
        std::vector<std::string> owned_args;
        owned_args.emplace_back(argv[0]);
        if (self_test) {
            owned_args.emplace_back("--self-test");
        }
        std::vector<char*> run_argv;
        run_argv.reserve(owned_args.size() + passthrough_args.size() + 1);
        for (std::string& s : owned_args) {
            run_argv.push_back(s.data());
        }
        for (char* p : passthrough_args) {
            run_argv.push_back(p);
        }
        run_argv.push_back(nullptr);
        rc = mod->run(static_cast<int>(run_argv.size() - 1), run_argv.data());
    }

    BineHost::UnloadFrontendModule(loaded);
    return rc;
}
