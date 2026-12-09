// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "upscale/vk_fsr4.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "ffx_vk_fsr4_v07.h"
#include "ffx_vk_fsr4_v07_assets.h"
#include "shim/bb_env.h"
#include "upscale/fsr411/fsr411.h"
#include "upscale/vk_fsr_amd.h"

namespace BineCore::Upscale {

namespace {

std::string AssetDir() {
    const char* dir = bb_env("BB_FSR4_DIR");
    return dir && dir[0] ? dir : "fsr4_shaders";
}

const char* Fsr4ModelNameById(int model) noexcept {
    switch (model) {
    case 1:
        return "fp8";
    case 2:
        return "int8";
    case 3:
        return "int8_rdna2";
    case 4:
        return "int8_lite";
    case 5:
        return "lite_exact";
    case 6:
        return "lite_lossy";
    default:
        return "auto";
    }
}

bool ReadFile(const std::string& path, std::vector<u8>& data) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return false;
    }
    data.resize(size_t(file.tellg()));
    file.seekg(0);
    return bool(file.read(reinterpret_cast<char*>(data.data()), std::streamsize(data.size())));
}

FfxFsr4ModelPreset ModelPreset(int preset) {
    switch (preset) {
    case 0:
        return FFX_FSR4_MODEL_PRESET_NATIVE_AA;
    case 1:
        return FFX_FSR4_MODEL_PRESET_QUALITY;
    case 2:
        return FFX_FSR4_MODEL_PRESET_BALANCED;
    case 3:
        return FFX_FSR4_MODEL_PRESET_PERFORMANCE;
    default:
        return FFX_FSR4_MODEL_PRESET_ULTRA_PERFORMANCE;
    }
}

} // namespace

struct Fsr4Upscaler::Impl {
    const Vulkan::Instance& instance;
    SyncBridge sync;
    std::string fsr411_dir;
    std::vector<u8> scratch;
    FfxInterface backend{};
    bool backend_ok = false;
    ffxContext context{};
    bool context_ok = false;
    int model = -1;
    u32 out_width = 0, out_height = 0;
    std::string problem;
    bool fatal = false;
    u64 next_frame_id = 1;
    std::deque<std::pair<u64, u64>> in_flight;

    std::unique_ptr<Fsr411::Upscaler> fsr411;
    int fsr411_model = -1;
    int last_provider_kind = BINE_UPSCALER_KIND_FSR4;
    std::deque<u64> fsr411_ticks;
    std::string fsr411_described;
    const char* fsr411_active_name = nullptr;
    std::atomic<u32> fsr411_models_mask{0};

    std::unique_ptr<Impl> staging;
    std::thread staging_thread;
    std::atomic<bool> staging_done{false};
    int staging_preset = -1;
    u32 staging_width = 0, staging_height = 0;

    std::unique_ptr<Fsr411::Upscaler> staging411;
    std::thread staging411_thread;
    std::atomic<bool> staging411_done{false};
    bool staging411_ultra = false;
    u32 staging411_width = 0, staging411_height = 0;
    int staging411_model = -1;

    std::unique_ptr<FsrAmd> amd;

    Impl(const Vulkan::Instance& instance_, const SyncBridge& sync_, std::string assets_411)
        : instance{instance_}, sync{sync_}, fsr411_dir{std::move(assets_411)} {
        if (fsr411_dir.empty()) {
            const char* env = bb_env("BB_FSR411_DIR");
            fsr411_dir = (env && env[0]) ? env : "fsr4_411";
        }
    }

    ~Impl() {
        if (staging_thread.joinable()) {
            staging_thread.join();
        }
        if (staging411_thread.joinable()) {
            staging411_thread.join();
        }
        if (staging) {
            staging->DestroyObjects();
        }
        Destroy();
    }

    void Destroy(bool recording = false) {
        if (!backend_ok && !context_ok) {
            return;
        }
        if (recording) {
            sync.WaitSubmittedWork();
        } else {
            sync.Finish();
        }
        DestroyObjects();
    }

    void DestroyObjects() {
        if (context_ok) {
            ffxFsr4V07DestroyContext(&context, nullptr);
            context_ok = false;
        }
        if (backend_ok) {
            ffxFsr4VkDestroyContext(reinterpret_cast<FfxFsr4VkContext*>(scratch.data()));
            backend_ok = false;
        }
        backend = {};
        in_flight.clear();
        model = -1;
    }

    void Fail(std::string reason, bool permanent) {
        if (problem != reason) {
            std::printf("Upscaler: FSR 4 unavailable: %s\n", reason.c_str());
        }
        problem = std::move(reason);
        fatal |= permanent;
    }

    bool CreateBackend(int preset, u32 ow, u32 oh) {
        FfxFsr4V07AssetSet assets{};
        if (!ffxFsr4V07BuildAssetSet(ModelPreset(preset), ow, oh, &assets)) {
            Fail("output size is not supported by the v07 model", true);
            return false;
        }
        const std::string dir = AssetDir() + "/";
        std::array<std::vector<u8>, FFX_FSR4_VK_PASS_COUNT> code;
        std::vector<u8> initializer, weights;
        const bool use_opt = !bb_env_off("BB_FSR4_OPT");
        u32 optimized = 0;
        const auto load = [&](const char* name, std::vector<u8>& data) {
            if (use_opt && ReadFile(dir + "opt/" + name, data)) {
                ++optimized;
                return true;
            }
            if (ReadFile(dir + name, data)) {
                return true;
            }
            Fail("missing " + dir + name + " (run tools/fetch_fsr4_assets.sh)", true);
            return false;
        };
        if (!load(assets.pre, code[0])) return false;
        for (u32 pass = 0; pass < FFX_FSR4_MODEL_PASS_COUNT; ++pass) {
            if (!load(assets.model[pass], code[1 + pass])) return false;
        }
        if (!load(assets.post, code[13]) || !load(assets.rcas, code[14]) ||
            !load(assets.spdAutoExposure, code[15]) || !load(assets.initializer, initializer) ||
            !load(assets.prePassWeights, weights)) {
            return false;
        }
        if (initializer.size() != FFX_FSR4_V07_INITIALIZER_BYTES ||
            weights.size() != FFX_FSR4_V07_PRE_PASS_WEIGHTS_BYTES) {
            Fail("model weights have an unexpected size", true);
            return false;
        }
        if (optimized) {
            std::printf("Upscaler: FSR 4, %u passes from %sopt/\n", optimized, dir.c_str());
        }
        static const std::array<std::string, FFX_FSR4_VK_PASS_COUNT> entries = [] {
            std::array<std::string, FFX_FSR4_VK_PASS_COUNT> names;
            names.fill("main");
            for (u32 pass = 1; pass <= FFX_FSR4_MODEL_PASS_COUNT; ++pass) {
                names[pass] = "fsr4_model_v07_i8_pass" + std::to_string(pass);
            }
            return names;
        }();
        FfxFsr4VkCreateInfo ci{};
        ci.device = instance.GetDevice();
        ci.physicalDevice = instance.GetPhysicalDevice();
        for (u32 i = 0; i < FFX_FSR4_VK_PASS_COUNT; ++i) {
            if (code[i].size() % 4) {
                Fail("invalid SPIR-V asset", true);
                return false;
            }
            ci.shaders[i] = {reinterpret_cast<const uint32_t*>(code[i].data()), code[i].size(),
                             entries[i].c_str()};
        }
        ci.modelInitializer = initializer.data();
        ci.modelInitializerSize = initializer.size();
        ci.prePassWeights = weights.data();
        ci.prePassWeightsSize = weights.size();
        scratch.assign(ffxFsr4VkGetScratchMemorySize(), 0);
        ci.scratchBuffer = scratch.data();
        ci.scratchBufferSize = scratch.size();
        if (const VkResult result = ffxFsr4VkCreateContext(&ci, &backend);
            result != VK_SUCCESS) {
            Fail("Vulkan backend creation failed (" + std::to_string(int(result)) + ")", true);
            backend = {};
            return false;
        }
        backend_ok = true;

        const u32 aligned_w = (ow + 7u) & ~7u;
        const u32 aligned_h = (oh + 7u) & ~7u;
        ffxCreateContextDescUpscale up_ci{};
        up_ci.maxUpscaleSize = {.width = aligned_w, .height = aligned_h};
        up_ci.maxRenderSize = up_ci.maxUpscaleSize;
        up_ci.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE | FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
        up_ci.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;

        const auto create_with_backend = [&] {
            ffxFsr4V07SetBackendInterface(&backend);
            const auto res = ffxFsr4V07CreateContext(&context, &up_ci.header, nullptr);
            ffxFsr4V07SetBackendInterface(nullptr);
            return res;
        };
        if (const auto status = create_with_backend(); status != FFX_API_RETURN_OK) {
            Fail("provider context creation failed (" + std::to_string(status) + ")", true);
            return false;
        }
        context_ok = true;
        model = preset;
        out_width = ow;
        out_height = oh;
        std::printf("Upscaler: FSR 4 v07 INT8 %s model, %s tier, output %ux%u\n",
                    ffxFsr4ModelPresetName(ModelPreset(preset)), assets.tier, ow, oh);
        return true;
    }

    void Retire() {
        while (!in_flight.empty() && sync.IsFree(in_flight.front().second)) {
            const u64 retired_frame = in_flight.front().first;
            in_flight.pop_front();
            ffxFsr4VkRetireFrame(&backend, retired_frame);
        }
    }

    VkResult Register(const Image& image, VkAccessFlags access) {
        FfxFsr4VkExternalImageState ext_state{};
        ext_state.accessMask = access;
        ext_state.restoreAccessMask = access;
        ext_state.layout = VK_IMAGE_LAYOUT_GENERAL;
        ext_state.restoreLayout = VK_IMAGE_LAYOUT_GENERAL;
        ext_state.stageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        ext_state.restoreStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        ext_state.view = image.view;
        ext_state.image = image.image;
        ext_state.structSize = sizeof(ext_state);
        return ffxFsr4VkSetExternalImageState(&backend, &ext_state);
    }

    std::unique_ptr<Fsr411::Upscaler> MakeFsr411(int model_id) {
        Fsr411::Features features{.fp8_matrices = instance.IsFsr411Fp8Supported(),
                                  .fp16_matrices = instance.IsFsr411MatrixSupported(),
                                  .integrated = instance.IsIntegrated(),
                                  .model = Fsr4ModelNameById(model_id)};
        fsr411_models_mask.store(Fsr411::AvailableModels(fsr411_dir, features),
                                 std::memory_order_relaxed);
        return std::make_unique<Fsr411::Upscaler>(instance.GetPhysicalDevice(),
                                                  instance.GetDevice(), fsr411_dir, features);
    }

    bool Prepare411(int wanted_model, int preset, u32 ow, u32 oh) {
        const bool ultra = preset >= 4;
        if (!instance.IsFsr411Supported() ||
            (fsr411 && fsr411_model == wanted_model && fsr411->Matches(ultra, ow, oh))) {
            return true;
        }
        if (staging411_thread.joinable()) {
            if (!staging411_done.load(std::memory_order_acquire)) {
                return false;
            }
            staging411_thread.join();
            if (staging411_ultra == ultra && staging411_width == ow && staging411_height == oh &&
                staging411_model == wanted_model) {
                sync.Finish();
                fsr411 = std::move(staging411);
                fsr411_model = staging411_model;
                fsr411_ticks.clear();
                return true;
            }
            staging411.reset();
        }
        staging411 = MakeFsr411(wanted_model);
        staging411_model = wanted_model;
        staging411_ultra = ultra;
        staging411_width = ow;
        staging411_height = oh;
        staging411_done.store(false, std::memory_order_relaxed);
        staging411_thread = std::thread([this] {
            staging411->Build(staging411_ultra, staging411_width, staging411_height);
            staging411_done.store(true, std::memory_order_release);
        });
        std::printf("Upscaler: FSR 4.1.1 %ux%u being built in the background (FSR 3.1 meanwhile)\n",
                    ow, oh);
        return false;
    }

    bool Record411(const Frame& f) {
        if (!instance.IsFsr411Supported()) {
            Fail("FSR 4.1.1 needs INT8 dot products and VK_VALVE_shader_mixed_float_dot_product",
                 true);
            return false;
        }
        if (!fsr411) {
            fsr411_model = f.fsr4_model;
            fsr411 = MakeFsr411(fsr411_model);
        }
        while (fsr411_ticks.size() >= Fsr411::kFramesInFlight) {
            sync.Wait(fsr411_ticks.front());
            fsr411_ticks.pop_front();
        }
        Fsr411::Frame g;
        g.cmdbuf = f.cmdbuf;
        g.color = {f.color.image, f.color.view, f.color.width, f.color.height};
        g.depth = {f.depth.image, f.depth.view, f.depth.width, f.depth.height};
        g.motion = {f.motion.image, f.motion.view, f.motion.width, f.motion.height};
        g.output = {f.output.image, f.output.view, f.output.width, f.output.height};
        g.render_width = f.render_width;
        g.render_height = f.render_height;
        g.ultra_performance = f.preset >= 4;
        g.jitter[0] = f.jitter[0];
        g.jitter[1] = f.jitter[1];
        g.motion_scale[1] = f.motion_y_flip ? -1.0f : 1.0f;
        g.sharpness = f.sharpness;
        g.sharpen = f.sharpen && f.sharpness > 0.0f;
        g.skip_rcas = f.skip_rcas;
        g.lean = f.lean;
        g.reset = f.reset;
        g.auto_exposure = f.auto_exposure;
        if (!fsr411->Record(g)) {
            Fail("FSR 4.1.1: " + fsr411->Error(), fsr411->Error().starts_with("missing"));
            return false;
        }
        fsr411_ticks.push_back(sync.CurrentTick());
        if (const std::string d = fsr411->Describe(); d != fsr411_described) {
            fsr411_described = d;
            std::printf("Upscaler: FSR 4.1.1 replay, %s\n", d.c_str());
            fsr411_active_name = fsr411->ModelName();
        }
        problem.clear();
        return true;
    }

    bool Prepare(int provider_kind, int fsr4_model_id, bool auto_exposure, int preset, u32 ow,
                 u32 oh) {
        last_provider_kind = provider_kind;
        if (provider_kind == BINE_UPSCALER_KIND_FSR_AMD) {
            return !amd || amd->Prepare(ow, oh, auto_exposure, fsr4_model_id);
        }
        if (provider_kind == BINE_UPSCALER_KIND_FSR411) {
            return Prepare411(fsr4_model_id, std::clamp(preset, 0, 4), ow, oh);
        }
        if (fatal || !instance.IsFsr4Int8Supported()) {
            return true;
        }
        preset = std::clamp(preset, 0, 4);
        if (context_ok && preset == model && ow == out_width && oh == out_height) {
            return true;
        }
        if (staging_thread.joinable()) {
            if (!staging_done.load(std::memory_order_acquire)) {
                return false;
            }
            staging_thread.join();
            if (staging_preset == preset && staging_width == ow && staging_height == oh) {
                Install();
                return true;
            }
            staging->DestroyObjects();
            staging.reset();
        }
        staging = std::make_unique<Impl>(instance, sync, fsr411_dir);
        staging_preset = preset;
        staging_width = ow;
        staging_height = oh;
        staging_done.store(false, std::memory_order_relaxed);
        staging_thread = std::thread([this] {
            staging->CreateBackend(staging_preset, staging_width, staging_height);
            staging_done.store(true, std::memory_order_release);
        });
        std::printf(
            "Upscaler: FSR 4 model %ux%u being built in the background (FSR 3.1 meanwhile)\n", ow,
            oh);
        return false;
    }

    void Reset() {
        Destroy();
        if (amd) amd->Reset();
        fsr411.reset();
        fsr411_ticks.clear();
        fsr411_described.clear();
        fsr411_active_name = nullptr;
        problem.clear();
        fatal = false;
    }

    void Install() {
        if (!staging->context_ok) {
            Fail(staging->problem.empty() ? "model creation failed" : staging->problem,
                 staging->fatal);
            staging->DestroyObjects();
            staging.reset();
            return;
        }
        Destroy();
        scratch.swap(staging->scratch);
        backend = staging->backend;
        backend_ok = staging->backend_ok;
        context = staging->context;
        context_ok = staging->context_ok;
        model = staging->model;
        out_width = staging->out_width;
        out_height = staging->out_height;
        staging->backend_ok = staging->context_ok = false;
        staging.reset();
        problem.clear();
    }

    bool Record(const Frame& f) {
        last_provider_kind = f.provider_kind;
        if (f.provider_kind == BINE_UPSCALER_KIND_FSR_AMD) {
            std::string why;
            bool permanent = false;
            if (!amd || !amd->Record(f, why, permanent)) {
                Fail(amd ? why : "AMD's FSR DLLs are not loaded", permanent || !amd);
                return false;
            }
            problem.clear();
            return true;
        }
        if (f.provider_kind == BINE_UPSCALER_KIND_FSR411) {
            return Record411(f);
        }
        if (fatal) {
            return false;
        }
        if (!instance.IsFsr4Int8Supported()) {
            Fail("the GPU lacks INT8 dot product / compute derivative support", true);
            return false;
        }
        const int preset = std::clamp(f.preset, 0, 4);
        if (!context_ok || preset != model || f.output.width != out_width ||
            f.output.height != out_height) {
            Destroy(true);
            if (!CreateBackend(preset, f.output.width, f.output.height)) {
                Destroy(true);
                return false;
            }
        }
        Retire();
        const u64 frame_id = next_frame_id++;
        VkResult begin = ffxFsr4VkBeginFrame(&backend, frame_id);
        while (begin == VK_NOT_READY && !in_flight.empty()) {
            sync.Wait(in_flight.front().second);
            Retire();
            begin = ffxFsr4VkBeginFrame(&backend, frame_id);
        }
        if (begin != VK_SUCCESS) {
            Fail("no free provider frame (" + std::to_string(int(begin)) + ")", false);
            return false;
        }
        const auto abandon = [&] { in_flight.emplace_back(frame_id, sync.CurrentTick()); };
        constexpr VkAccessFlags read = VK_ACCESS_SHADER_READ_BIT;
        const std::array<std::pair<const Image*, VkAccessFlags>, 4> images{{
            {&f.color, read},
            {&f.depth, read},
            {&f.motion, read},
            {&f.output, read | VK_ACCESS_SHADER_WRITE_BIT},
        }};
        static constexpr const char* names[] = {"color", "depth", "motion", "output"};
        for (u32 i = 0; i < images.size(); ++i) {
            if (const VkResult result = Register(*images[i].first, images[i].second);
                result != VK_SUCCESS) {
                Fail(std::string{"external image registration failed ("} + names[i] + ", " +
                         std::to_string(int(result)) + ")",
                     false);
                abandon();
                return false;
            }
        }
        const auto to_ffx_resource = [](const Image& img, u32 fmt, u32 state) {
            return FfxApiResource{
                .resource = reinterpret_cast<void*>(VkImageView(img.view)),
                .description =
                    {
                        .type = FFX_RESOURCE_TYPE_TEXTURE2D,
                        .format = fmt,
                        .width = img.width,
                        .height = img.height,
                        .depth = 1u,
                        .mipCount = 1u,
                    },
                .state = state,
            };
        };
        ffxDispatchDescUpscale dispatch{};
        dispatch.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
        dispatch.commandList = reinterpret_cast<void*>(VkCommandBuffer(f.cmdbuf));
        dispatch.output = to_ffx_resource(f.output, FFX_SURFACE_FORMAT_R16G16B16A16_FLOAT,
                                          FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
        dispatch.motionVectors = to_ffx_resource(f.motion, FFX_SURFACE_FORMAT_R16G16_FLOAT,
                                                 FFX_API_RESOURCE_STATE_COMPUTE_READ);
        dispatch.depth = to_ffx_resource(f.depth, FFX_SURFACE_FORMAT_R32_FLOAT,
                                         FFX_API_RESOURCE_STATE_COMPUTE_READ);
        dispatch.color = to_ffx_resource(f.color, FFX_SURFACE_FORMAT_R16G16B16A16_FLOAT,
                                         FFX_API_RESOURCE_STATE_COMPUTE_READ);
        dispatch.upscaleSize = {f.output.width, f.output.height};
        dispatch.renderSize = {f.render_width, f.render_height};
        dispatch.jitterOffset = {f.jitter[0], f.jitter[1]};
        dispatch.motionVectorScale = {1.0f, f.motion_y_flip ? -1.0f : 1.0f};
        dispatch.enableAutoExposure = f.auto_exposure;
        dispatch.enableSharpening = f.sharpen && f.sharpness > 0.0f;
        dispatch.sharpness = f.sharpness;
        dispatch.reset = f.reset;
        dispatch.preExposure = 1.0f;
        dispatch.frameTimeDelta = f.frame_ms;
        dispatch.viewSpaceToMetersFactor = 1.0f;
        dispatch.cameraFovAngleVertical = f.vertical_fov;
        dispatch.cameraFar = f.far_plane;
        dispatch.cameraNear = f.near_plane;
        if (const auto result = ffxFsr4V07Dispatch(&context, &dispatch.header);
            result != FFX_API_RETURN_OK) {
            Fail("dispatch failed (" + std::to_string(result) + ")", false);
            abandon();
            return false;
        }
        in_flight.emplace_back(frame_id, sync.CurrentTick());
        problem.clear();
        return true;
    }
};

Fsr4Upscaler::Fsr4Upscaler(const Vulkan::Instance& instance, const SyncBridge& sync,
                           const char* fsr411_assets_dir)
    : impl{std::make_unique<Impl>(instance, sync,
                                  fsr411_assets_dir ? std::string{fsr411_assets_dir}
                                                    : std::string{})} {
    impl->amd = std::make_unique<FsrAmd>(instance, sync);
}

Fsr4Upscaler::~Fsr4Upscaler() = default;

bool Fsr4Upscaler::AmdAvailable() const noexcept {
    return impl->amd && impl->amd->Available();
}

bool Fsr4Upscaler::Record(const Frame& frame) {
    return impl->Record(frame);
}

bool Fsr4Upscaler::Prepare(int provider_kind, int fsr4_model, bool auto_exposure, int preset,
                           u32 output_width, u32 output_height) {
    return impl->Prepare(provider_kind, fsr4_model, auto_exposure, preset, output_width,
                         output_height);
}

void Fsr4Upscaler::Reset() {
    impl->Reset();
}

const char* Fsr4Upscaler::Problem() const noexcept {
    return impl->problem.empty() ? nullptr : impl->problem.c_str();
}

bool Fsr4Upscaler::Fatal() const noexcept {
    return impl->fatal;
}

vk::ImageView Fsr4Upscaler::MlsrOutputView() const noexcept {
    return (impl->fsr411 && impl->last_provider_kind == BINE_UPSCALER_KIND_FSR411)
               ? vk::ImageView{impl->fsr411->MlsrOutputView()}
               : vk::ImageView{};
}

void Fsr4Upscaler::GetStatus(BineFsr4StatusOut& out) const noexcept {
    bine_fsr4_status_out_init(&out);
    out.fsr4_models_available = impl->fsr411_models_mask.load(std::memory_order_relaxed);
    out.fsr_amd_models = impl->amd ? impl->amd->AvailableModelsMask() : 0u;
    out.is_fatal = impl->fatal ? 1 : 0;
    out.is_amd_available = AmdAvailable() ? 1 : 0;
    out.fsr4_model_active = impl->fsr411_active_name;
    out.fsr_amd_provider = impl->amd ? impl->amd->ProviderName() : nullptr;
    out.problem = Problem();
}

} // namespace BineCore::Upscale
