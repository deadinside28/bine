// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine upscale & capture: C99 ABI implementation exported from `BineCore` (`libbine_core.so`).
#include "upscale/gpu_upscale_c_abi.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "capture/binecap.h"
#include "capture/btrace.h"
#include "capture/frame_dumper.h"
#include "capture/image_diff.h"
#include "capture/renderdoc_capture.h"
#include "upscale/ffx_shaders.h"
#include "upscale/fg_profile.h"
#include "upscale/fsr411/fsr411.h"
#include "upscale/scene_resolution.h"
#include "upscale/upscale_sync.h"
#include "upscale/upscaler_hints.h"
#include "upscale/v2_camera_tracker.h"
#include "upscale/vk_camera_motion.h"
#include "upscale/vk_dlss.h"
#include "upscale/vk_frame_generation.h"
#include "upscale/vk_fsr4.h"
#include "upscale/vk_fsr_amd.h"
#include "upscale/vk_object_motion.h"
#include "upscale/vk_scene_resolution.h"
#include "upscale/vk_smaa.h"
#include "upscale/vk_temporal_upscaler.h"
#include "upscale/vk_vbao.h"
#include "vulkan/instance.h"

namespace {

using namespace BineCore;
using namespace BineCore::Upscale;

template <typename T>
[[nodiscard]] bool CopyInStruct(const T* src, T& dst) noexcept {
    if (src == nullptr || src->struct_size < 8u ||
        src->abi_version != BINE_GPU_UPSCALE_ABI_VERSION) {
        return false;
    }
    std::memset(&dst, 0, sizeof(dst));
    std::memcpy(&dst, src, std::min<std::size_t>(sizeof(dst), src->struct_size));
    dst.struct_size = static_cast<uint32_t>(sizeof(dst));
    dst.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    return true;
}

template <typename T>
[[nodiscard]] bool PrepareOutStruct(T* out, T& local) noexcept {
    if (out == nullptr || out->struct_size < 8u ||
        out->abi_version != BINE_GPU_UPSCALE_ABI_VERSION) {
        return false;
    }
    std::memset(&local, 0, sizeof(local));
    local.struct_size = std::min<uint32_t>(static_cast<uint32_t>(sizeof(local)), out->struct_size);
    local.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    return true;
}

template <typename T>
void CommitOutStruct(T* out, const T& local) noexcept {
    std::memcpy(out, &local, std::min<std::size_t>(sizeof(local), out->struct_size));
}

void WriteErr(char* err_buf, size_t err_cap, std::string_view msg) noexcept {
    if (!err_buf || err_cap == 0) {
        return;
    }
    const size_t n = std::min<size_t>(msg.size(), err_cap - 1);
    if (n > 0) {
        std::memcpy(err_buf, msg.data(), n);
    }
    err_buf[n] = '\0';
}

bool AllocOutBytes(const std::vector<uint8_t>& vec, uint8_t** out_bytes, uint64_t* out_size,
                   char* err_buf, size_t err_cap) noexcept {
    if (!out_bytes || !out_size) {
        WriteErr(err_buf, err_cap, "null output buffer pointer");
        return false;
    }
    *out_bytes = nullptr;
    *out_size = 0;
    const size_t alloc_sz = std::max<size_t>(vec.size(), 1u);
    auto* mem = static_cast<uint8_t*>(std::malloc(alloc_sz));
    if (!mem) {
        WriteErr(err_buf, err_cap, "out of memory");
        return false;
    }
    if (!vec.empty()) {
        std::memcpy(mem, vec.data(), vec.size());
    }
    *out_bytes = mem;
    *out_size = static_cast<uint64_t>(vec.size());
    return true;
}

inline Vulkan::Instance* UnwrapInstance(BineVkInstanceHandle h) noexcept {
    return reinterpret_cast<Vulkan::Instance*>(h);
}

struct Fsr411Box {
    std::unique_ptr<Fsr411::Upscaler> up;
    std::string last_describe;
};

struct DecodedCapRecordView {
    std::vector<BineCapDescriptorDesc> descriptors;
    std::vector<BineCapConstSliceDesc> slices;
};

struct BineCapDecodedBox {
    BineCap::File file;
    std::vector<DecodedCapRecordView> views;

    void BuildViews() {
        views.resize(file.records.size());
        for (size_t i = 0; i < file.records.size(); ++i) {
            const auto& r = file.records[i];
            auto& v = views[i];
            v.descriptors.resize(r.descriptors.size());
            for (size_t d = 0; d < r.descriptors.size(); ++d) {
                v.descriptors[d].kind = static_cast<uint8_t>(r.descriptors[d].kind);
                v.descriptors[d].dword_count = r.descriptors[d].dword_count;
                v.descriptors[d].reserved = 0;
                v.descriptors[d].reg = r.descriptors[d].reg;
                std::memcpy(v.descriptors[d].dwords, r.descriptors[d].dwords.data(),
                            sizeof(v.descriptors[d].dwords));
            }
            v.slices.resize(r.constants.size());
            for (size_t s = 0; s < r.constants.size(); ++s) {
                v.slices[s].slot = r.constants[s].slot;
                v.slices[s].offset = r.constants[s].offset;
                v.slices[s].bytes =
                    r.constants[s].bytes.empty() ? nullptr : r.constants[s].bytes.data();
                v.slices[s].byte_count = static_cast<uint64_t>(r.constants[s].bytes.size());
            }
        }
    }

    void FillRecordDesc(size_t index, BineCapRecordDesc& dst) const {
        const auto& r = file.records[index];
        const auto& v = views[index];
        dst.hash = r.hash;
        dst.stage = static_cast<uint8_t>(r.stage);
        dst.user_data_vertex = r.user_data_vertex ? 1u : 0u;
        dst.subgroup_size = r.subgroup_size;
        dst.user_data_mask = r.user_data_mask;
        for (size_t c = 0; c < 8; ++c) {
            dst.color_formats[c].data_format = r.color_formats[c].data_format;
            dst.color_formats[c].num_format = r.color_formats[c].num_format;
            dst.color_formats[c].num_conversion = r.color_formats[c].num_conversion;
            dst.color_formats[c].export_format = r.color_formats[c].export_format;
        }
        dst.code_dword_count = static_cast<uint32_t>(r.code.size());
        dst.code_dwords = r.code.empty() ? nullptr : r.code.data();
        dst.user_data_count = static_cast<uint32_t>(r.user_data.size());
        dst.user_data_dwords = r.user_data.empty() ? nullptr : r.user_data.data();
        dst.descriptor_count = static_cast<uint32_t>(v.descriptors.size());
        dst.descriptors = v.descriptors.empty() ? nullptr : v.descriptors.data();
        dst.constant_slice_count = static_cast<uint32_t>(v.slices.size());
        dst.constant_slices = v.slices.empty() ? nullptr : v.slices.data();
    }
};

bool ConvertAbiToCapRecord(const BineCapRecordDesc& src_raw, BineCap::Record& out) {
    BineCapRecordDesc src{};
    if (!CopyInStruct(&src_raw, src)) {
        return false;
    }
    out = BineCap::Record{};
    out.stage = static_cast<BineCap::Stage>(src.stage);
    out.hash = src.hash;
    out.subgroup_size = src.subgroup_size;
    out.user_data_mask = src.user_data_mask;
    out.user_data_vertex = src.user_data_vertex != 0;
    for (size_t c = 0; c < 8; ++c) {
        out.color_formats[c].data_format = src.color_formats[c].data_format;
        out.color_formats[c].num_format = src.color_formats[c].num_format;
        out.color_formats[c].num_conversion = src.color_formats[c].num_conversion;
        out.color_formats[c].export_format = src.color_formats[c].export_format;
    }
    if (src.code_dword_count > 0) {
        if (!src.code_dwords) {
            return false;
        }
        out.code.assign(src.code_dwords, src.code_dwords + src.code_dword_count);
    }
    if (src.user_data_count > 0) {
        if (!src.user_data_dwords) {
            return false;
        }
        out.user_data.assign(src.user_data_dwords, src.user_data_dwords + src.user_data_count);
    }
    if (src.descriptor_count > 0) {
        if (!src.descriptors) {
            return false;
        }
        out.descriptors.resize(src.descriptor_count);
        for (uint32_t d = 0; d < src.descriptor_count; ++d) {
            out.descriptors[d].kind =
                static_cast<BineCap::DescriptorKind>(src.descriptors[d].kind);
            out.descriptors[d].dword_count = src.descriptors[d].dword_count;
            out.descriptors[d].reg = src.descriptors[d].reg;
            std::memcpy(out.descriptors[d].dwords.data(), src.descriptors[d].dwords,
                        sizeof(src.descriptors[d].dwords));
        }
    }
    if (src.constant_slice_count > 0) {
        if (!src.constant_slices) {
            return false;
        }
        out.constants.resize(src.constant_slice_count);
        for (uint32_t s = 0; s < src.constant_slice_count; ++s) {
            out.constants[s].slot = src.constant_slices[s].slot;
            out.constants[s].offset = src.constant_slices[s].offset;
            const uint64_t bc = src.constant_slices[s].byte_count;
            if (bc > 0) {
                if (!src.constant_slices[s].bytes) {
                    return false;
                }
                out.constants[s].bytes.assign(src.constant_slices[s].bytes,
                                              src.constant_slices[s].bytes + bc);
            }
        }
    }
    return true;
}

struct BineTraceDecodedBox {
    BineTrace::File file;
    BineCapDecodedBox shaders_box;
    std::vector<BineTraceSwitchDesc> switch_views;
    BineTraceEnvDesc env_view{};
    BineTraceFrameDesc frame_view{};
    std::vector<BineCapRecordDesc> shader_record_views;
    std::vector<BineTraceRefImageDesc> image_views;

    void BuildViews() {
        if (file.environment.has_value()) {
            const auto& env = *file.environment;
            switch_views.resize(env.switches.size());
            for (size_t i = 0; i < env.switches.size(); ++i) {
                switch_views[i].name = env.switches[i].name.c_str();
                switch_views[i].value = env.switches[i].value.c_str();
            }
            std::memset(&env_view, 0, sizeof(env_view));
            env_view.struct_size = static_cast<uint32_t>(sizeof(env_view));
            env_view.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
            env_view.vendor_id = env.vendor_id;
            env_view.device_id = env.device_id;
            env_view.driver_version = env.driver_version;
            env_view.switch_count = static_cast<uint32_t>(switch_views.size());
            env_view.gpu_name = env.gpu_name.c_str();
            env_view.bine_version = env.bine_version.c_str();
            env_view.git_hash = env.git_hash.c_str();
            env_view.switches = switch_views.empty() ? nullptr : switch_views.data();
        }
        if (file.frame.has_value()) {
            const auto& f = *file.frame;
            std::memset(&frame_view, 0, sizeof(frame_view));
            frame_view.struct_size = static_cast<uint32_t>(sizeof(frame_view));
            frame_view.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
            frame_view.frame_number = f.frame_number;
            frame_view.fps_x100 = f.fps_x100;
            frame_view.draws = f.draws;
            frame_view.v2_draws = f.v2_draws;
            frame_view.stage_a_us_x100 = f.stage_a_us_x100;
            frame_view.stage_b_us_x100 = f.stage_b_us_x100;
            frame_view.vram_used_mb = f.vram_used_mb;
            frame_view.ring_submits = f.ring_submits;
            frame_view.ring_waits = f.ring_waits;
            frame_view.gpu_waits = f.gpu_waits;
        }
        shaders_box.file = file.shaders;
        shaders_box.BuildViews();
        shader_record_views.resize(shaders_box.file.records.size());
        for (size_t i = 0; i < shader_record_views.size(); ++i) {
            std::memset(&shader_record_views[i], 0, sizeof(BineCapRecordDesc));
            shader_record_views[i].struct_size = static_cast<uint32_t>(sizeof(BineCapRecordDesc));
            shader_record_views[i].abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
            shaders_box.FillRecordDesc(i, shader_record_views[i]);
        }
        image_views.resize(file.images.size());
        for (size_t i = 0; i < file.images.size(); ++i) {
            const auto& im = file.images[i];
            std::memset(&image_views[i], 0, sizeof(BineTraceRefImageDesc));
            image_views[i].struct_size = static_cast<uint32_t>(sizeof(BineTraceRefImageDesc));
            image_views[i].abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
            image_views[i].name = im.name.c_str();
            image_views[i].width = im.width;
            image_views[i].height = im.height;
            image_views[i].format = static_cast<uint32_t>(im.format);
            image_views[i].pixel_hash = im.pixel_hash;
            image_views[i].pixels = im.pixels.empty() ? nullptr : im.pixels.data();
            image_views[i].pixel_byte_count = static_cast<uint64_t>(im.pixels.size());
        }
    }
};

bool ConvertAbiToTraceFile(const BineTraceFileDesc* raw_desc, BineTrace::File& out) {
    BineTraceFileDesc desc{};
    if (!CopyInStruct(raw_desc, desc)) {
        return false;
    }
    out = BineTrace::File{};
    if (desc.environment != nullptr) {
        BineTraceEnvDesc ed{};
        if (!CopyInStruct(desc.environment, ed)) {
            return false;
        }
        BineTrace::Environment env{};
        env.vendor_id = ed.vendor_id;
        env.device_id = ed.device_id;
        env.driver_version = ed.driver_version;
        if (ed.gpu_name) env.gpu_name = ed.gpu_name;
        if (ed.bine_version) env.bine_version = ed.bine_version;
        if (ed.git_hash) env.git_hash = ed.git_hash;
        if (ed.switch_count > 0) {
            if (!ed.switches) return false;
            env.switches.resize(ed.switch_count);
            for (uint32_t i = 0; i < ed.switch_count; ++i) {
                if (ed.switches[i].name) env.switches[i].name = ed.switches[i].name;
                if (ed.switches[i].value) env.switches[i].value = ed.switches[i].value;
            }
        }
        out.environment = std::move(env);
    }
    if (desc.frame != nullptr) {
        BineTraceFrameDesc fd{};
        if (!CopyInStruct(desc.frame, fd)) {
            return false;
        }
        BineTrace::Frame fr{};
        fr.frame_number = fd.frame_number;
        fr.fps_x100 = fd.fps_x100;
        fr.draws = fd.draws;
        fr.v2_draws = fd.v2_draws;
        fr.stage_a_us_x100 = fd.stage_a_us_x100;
        fr.stage_b_us_x100 = fd.stage_b_us_x100;
        fr.vram_used_mb = fd.vram_used_mb;
        fr.ring_submits = fd.ring_submits;
        fr.ring_waits = fd.ring_waits;
        fr.gpu_waits = fd.gpu_waits;
        out.frame = fr;
    }
    if (desc.shader_record_count > 0) {
        if (!desc.shader_records) return false;
        out.shaders.records.resize(desc.shader_record_count);
        for (uint32_t i = 0; i < desc.shader_record_count; ++i) {
            if (!ConvertAbiToCapRecord(desc.shader_records[i], out.shaders.records[i])) {
                return false;
            }
        }
    }
    if (desc.image_count > 0) {
        if (!desc.images) return false;
        out.images.resize(desc.image_count);
        for (uint32_t i = 0; i < desc.image_count; ++i) {
            BineTraceRefImageDesc id{};
            if (!CopyInStruct(&desc.images[i], id)) {
                return false;
            }
            if (id.name) out.images[i].name = id.name;
            out.images[i].width = id.width;
            out.images[i].height = id.height;
            out.images[i].format = static_cast<BineTrace::PixelFormat>(id.format);
            out.images[i].pixel_hash = id.pixel_hash;
            if (id.pixel_byte_count > 0) {
                if (!id.pixels) return false;
                out.images[i].pixels.assign(id.pixels, id.pixels + id.pixel_byte_count);
            }
        }
    }
    return true;
}

Dlss::Resource ToDlssRes(const BineUpscaleImageDesc& d) noexcept {
    return Dlss::Resource{
        .image = vk::Image{reinterpret_cast<VkImage>(d.image)},
        .view = vk::ImageView{reinterpret_cast<VkImageView>(d.view)},
        .format = static_cast<vk::Format>(d.format),
        .aspect = vk::ImageAspectFlags{d.aspect},
        .width = d.width,
        .height = d.height,
    };
}

Fsr4Upscaler::Image ToFsr4Img(const BineUpscaleImageDesc& d) noexcept {
    return Fsr4Upscaler::Image{
        .image = vk::Image{reinterpret_cast<VkImage>(d.image)},
        .view = vk::ImageView{reinterpret_cast<VkImageView>(d.view)},
        .width = d.width,
        .height = d.height,
        .format = static_cast<vk::Format>(d.format),
    };
}

V2Camera::Camera ToV2Cam(const BineCameraPoseDesc& d) noexcept {
    V2Camera::Camera c{};
    std::memcpy(c.view.data(), d.view, sizeof(c.view));
    std::memcpy(c.inv_view.data(), d.inv_view, sizeof(c.inv_view));
    std::memcpy(c.proj.data(), d.proj, sizeof(c.proj));
    c.valid = d.valid != 0;
    c.translation_known = d.translation_known != 0;
    return c;
}

void FromV2Cam(const V2Camera::Camera& c, BineCameraPoseDesc& d) noexcept {
    std::memcpy(d.view, c.view.data(), sizeof(d.view));
    std::memcpy(d.inv_view, c.inv_view.data(), sizeof(d.inv_view));
    std::memcpy(d.proj, c.proj.data(), sizeof(d.proj));
    d.valid = c.valid ? 1 : 0;
    d.translation_known = c.translation_known ? 1 : 0;
}

std::mutex g_dlss_str_mutex;
std::string g_dlss_problem_cache;
std::string g_dlss_fg_problem_cache;

} // namespace

extern "C" {

// --- DLSS ---------------------------------------------------------------------------------------

static int32_t AbiDlssQualityForScale(float scale) {
    try {
        return Dlss::QualityForScale(scale);
    } catch (...) {
        return 0;
    }
}

static int32_t AbiDlssIsLoaded(void) {
    try {
        return Dlss::Get() != nullptr ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiDlssIsAvailable(void) {
    try {
        const Dlss* d = Dlss::Get();
        return (d && d->Available()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiDlssFrameGenMaxCount(void) {
    try {
        const Dlss* d = Dlss::Get();
        return d ? d->FrameGenMaxCount() : 0;
    } catch (...) {
        return 0;
    }
}

static const char* AbiDlssGetProblem(void) {
    try {
        const Dlss* d = Dlss::Get();
        if (!d) {
            return "the DLSS bridge and NVIDIA's DLSS library are not installed";
        }
        std::scoped_lock lock{g_dlss_str_mutex};
        g_dlss_problem_cache = d->Problem();
        return g_dlss_problem_cache.empty() ? nullptr : g_dlss_problem_cache.c_str();
    } catch (...) {
        return "DLSS error";
    }
}

static const char* AbiDlssGetFrameGenProblem(void) {
    try {
        const Dlss* d = Dlss::Get();
        if (!d) {
            return "the DLSS bridge and NVIDIA's DLSS library are not installed";
        }
        std::scoped_lock lock{g_dlss_str_mutex};
        g_dlss_fg_problem_cache = d->FrameGenProblem();
        return g_dlss_fg_problem_cache.empty() ? nullptr : g_dlss_fg_problem_cache.c_str();
    } catch (...) {
        return "DLSS FG error";
    }
}

static uint32_t AbiDlssQueryInstanceExtensions(const char** out_names, uint32_t max_names) {
    try {
        Dlss* d = Dlss::Get();
        if (!d) return 0u;
        std::vector<const char*> exts;
        d->AppendInstanceExtensions(exts);
        if (out_names && max_names > 0) {
            const uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(exts.size()), max_names);
            for (uint32_t i = 0; i < n; ++i) out_names[i] = exts[i];
        }
        return static_cast<uint32_t>(exts.size());
    } catch (...) {
        return 0u;
    }
}

static uint32_t AbiDlssQueryDeviceExtensions(BineGpuVkInstance instance,
                                             BineGpuVkPhysicalDevice physical,
                                             const char** out_names, uint32_t max_names) {
    try {
        Dlss* d = Dlss::Get();
        if (!d || !instance || !physical) return 0u;
        std::vector<const char*> exts;
        d->AppendDeviceExtensions(vk::Instance{static_cast<VkInstance>(instance)},
                                  vk::PhysicalDevice{static_cast<VkPhysicalDevice>(physical)},
                                  exts);
        if (out_names && max_names > 0) {
            const uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(exts.size()), max_names);
            for (uint32_t i = 0; i < n; ++i) out_names[i] = exts[i];
        }
        return static_cast<uint32_t>(exts.size());
    } catch (...) {
        return 0u;
    }
}

static void AbiDlssInitialize(BineGpuVkInstance instance, BineGpuVkPhysicalDevice physical,
                              BineGpuVkDevice device, BineGpuPFN_vkGetInstanceProcAddr gipa,
                              BineGpuPFN_vkGetDeviceProcAddr gdpa) {
    try {
        Dlss* d = Dlss::Get();
        if (!d || !instance || !physical || !device) return;
        d->Initialize(vk::Instance{static_cast<VkInstance>(instance)},
                      vk::PhysicalDevice{static_cast<VkPhysicalDevice>(physical)},
                      vk::Device{static_cast<VkDevice>(device)},
                      reinterpret_cast<PFN_vkGetInstanceProcAddr>(gipa),
                      reinterpret_cast<PFN_vkGetDeviceProcAddr>(gdpa));
    } catch (...) {
    }
}

static void AbiDlssDisable(const char* reason) {
    try {
        if (Dlss* d = Dlss::Get()) {
            d->Disable(reason ? std::string_view{reason} : std::string_view{});
        }
    } catch (...) {
    }
}

static void AbiDlssShutdown(void) {
    try {
        if (Dlss* d = Dlss::Get()) {
            d->Shutdown();
        }
    } catch (...) {
    }
}

static int32_t AbiDlssHasFeature(const BineDlssFeatureDesc* raw_desc) {
    try {
        BineDlssFeatureDesc desc{};
        if (!CopyInStruct(raw_desc, desc)) return 0;
        const Dlss* d = Dlss::Get();
        if (!d) return 0;
        return d->HasFeature({desc.input_width, desc.input_height, desc.output_width,
                              desc.output_height, desc.quality, desc.hdr != 0})
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiDlssCreateFeature(BineGpuVkCommandBuffer cmdbuf,
                                    const BineDlssFeatureDesc* raw_desc) {
    try {
        BineDlssFeatureDesc desc{};
        if (!cmdbuf || !CopyInStruct(raw_desc, desc)) return 0;
        Dlss* d = Dlss::Get();
        if (!d) return 0;
        return d->CreateFeature(vk::CommandBuffer{static_cast<VkCommandBuffer>(cmdbuf)},
                                {desc.input_width, desc.input_height, desc.output_width,
                                 desc.output_height, desc.quality, desc.hdr != 0})
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiDlssEvaluate(BineGpuVkCommandBuffer cmdbuf, const BineDlssEvalDesc* raw_eval) {
    try {
        BineDlssEvalDesc eval{};
        if (!cmdbuf || !CopyInStruct(raw_eval, eval)) return 0;
        Dlss* d = Dlss::Get();
        if (!d) return 0;
        return d->Evaluate(vk::CommandBuffer{static_cast<VkCommandBuffer>(cmdbuf)},
                           Dlss::Frame{
                               .color = ToDlssRes(eval.color),
                               .depth = ToDlssRes(eval.depth),
                               .motion = ToDlssRes(eval.motion),
                               .output = ToDlssRes(eval.output),
                               .jitter_x = eval.jitter_x,
                               .jitter_y = eval.jitter_y,
                               .reset = eval.reset != 0,
                               .frame_ms = eval.frame_ms,
                               .sharpness = eval.sharpness,
                           })
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiDlssReleaseFeature(void) {
    try {
        if (Dlss* d = Dlss::Get()) d->ReleaseFeature();
    } catch (...) {
    }
}

static int32_t AbiDlssHasFrameGen(const BineDlssFrameGenDesc* raw_desc) {
    try {
        BineDlssFrameGenDesc desc{};
        if (!CopyInStruct(raw_desc, desc)) return 0;
        const Dlss* d = Dlss::Get();
        if (!d) return 0;
        return d->HasFrameGen({desc.width, desc.height, static_cast<vk::Format>(desc.format),
                               desc.render_width, desc.render_height})
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiDlssCreateFrameGen(BineGpuVkCommandBuffer cmdbuf,
                                     const BineDlssFrameGenDesc* raw_desc) {
    try {
        BineDlssFrameGenDesc desc{};
        if (!cmdbuf || !CopyInStruct(raw_desc, desc)) return 0;
        Dlss* d = Dlss::Get();
        if (!d) return 0;
        return d->CreateFrameGen(vk::CommandBuffer{static_cast<VkCommandBuffer>(cmdbuf)},
                                 {desc.width, desc.height, static_cast<vk::Format>(desc.format),
                                  desc.render_width, desc.render_height})
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiDlssEvaluateFrameGen(BineGpuVkCommandBuffer cmdbuf,
                                       const BineDlssFrameGenEvalDesc* raw_eval) {
    try {
        BineDlssFrameGenEvalDesc eval{};
        if (!cmdbuf || !CopyInStruct(raw_eval, eval)) return 0;
        Dlss* d = Dlss::Get();
        if (!d) return 0;
        Dlss::FrameGenFrame f{};
        f.backbuffer = ToDlssRes(eval.backbuffer);
        f.depth = ToDlssRes(eval.depth);
        f.motion = ToDlssRes(eval.motion);
        f.output = ToDlssRes(eval.output);
        f.hudless = ToDlssRes(eval.hudless);
        f.jitter_x = eval.jitter_x;
        f.jitter_y = eval.jitter_y;
        f.camera_near = eval.camera_near;
        f.camera_far = eval.camera_far;
        f.camera_fov = eval.camera_fov;
        std::memcpy(f.camera_position.data(), eval.camera_position, sizeof(eval.camera_position));
        std::memcpy(f.camera_up.data(), eval.camera_up, sizeof(eval.camera_up));
        std::memcpy(f.camera_right.data(), eval.camera_right, sizeof(eval.camera_right));
        std::memcpy(f.camera_forward.data(), eval.camera_forward, sizeof(eval.camera_forward));
        f.depth_inverted = eval.depth_inverted != 0;
        f.has_matrices = eval.has_matrices != 0;
        std::memcpy(f.view_to_clip.data(), eval.view_to_clip, sizeof(eval.view_to_clip));
        std::memcpy(f.clip_to_prev_clip.data(), eval.clip_to_prev_clip,
                    sizeof(eval.clip_to_prev_clip));
        std::memcpy(f.prev_clip_to_clip.data(), eval.prev_clip_to_clip,
                    sizeof(eval.prev_clip_to_clip));
        f.reset = eval.reset != 0;
        f.count = eval.count;
        f.index = eval.index;
        return d->EvaluateFrameGen(vk::CommandBuffer{static_cast<VkCommandBuffer>(cmdbuf)}, f) ? 1
                                                                                               : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiDlssReleaseFrameGen(void) {
    try {
        if (Dlss* d = Dlss::Get()) d->ReleaseFrameGen();
    } catch (...) {
    }
}

// --- FSR 4.1.1 ----------------------------------------------------------------------------------

static uint32_t AbiFsr411AvailableModels(const BineFsr411Config* raw_cfg) {
    try {
        BineFsr411Config cfg{};
        if (!CopyInStruct(raw_cfg, cfg)) return 0u;
        Fsr411::Features feat{};
        feat.fp8_matrices = cfg.fp8_matrices != 0;
        feat.fp16_matrices = cfg.fp16_matrices != 0;
        feat.integrated = cfg.integrated != 0;
        if (cfg.model_name && cfg.model_name[0]) feat.model = cfg.model_name;
        const std::string dir = cfg.assets_dir ? cfg.assets_dir : "";
        return static_cast<uint32_t>(Fsr411::AvailableModels(dir, feat));
    } catch (...) {
        return 0u;
    }
}

static BineFsr411Handle AbiFsr411Create(BineGpuVkPhysicalDevice physical, BineGpuVkDevice device,
                                        const BineFsr411Config* raw_cfg) {
    try {
        BineFsr411Config cfg{};
        if (!physical || !device || !CopyInStruct(raw_cfg, cfg)) return nullptr;
        Fsr411::Features feat{};
        feat.fp8_matrices = cfg.fp8_matrices != 0;
        feat.fp16_matrices = cfg.fp16_matrices != 0;
        feat.integrated = cfg.integrated != 0;
        if (cfg.model_name && cfg.model_name[0]) feat.model = cfg.model_name;
        auto box = std::make_unique<Fsr411Box>();
        box->up = std::make_unique<Fsr411::Upscaler>(
            static_cast<VkPhysicalDevice>(physical), static_cast<VkDevice>(device),
            std::string{cfg.assets_dir ? cfg.assets_dir : ""}, std::move(feat));
        return reinterpret_cast<BineFsr411Handle>(box.release());
    } catch (...) {
        return nullptr;
    }
}

static void AbiFsr411Destroy(BineFsr411Handle handle) {
    try {
        delete reinterpret_cast<Fsr411Box*>(handle);
    } catch (...) {
    }
}

static int32_t AbiFsr411Build(BineFsr411Handle handle, int32_t ultra_performance,
                              uint32_t output_width, uint32_t output_height) {
    try {
        auto* box = reinterpret_cast<Fsr411Box*>(handle);
        if (!box || !box->up) return 0;
        return box->up->Build(ultra_performance != 0, output_width, output_height) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiFsr411Matches(const BineFsr411Opaque* handle, int32_t ultra_performance,
                                uint32_t output_width, uint32_t output_height) {
    try {
        const auto* box = reinterpret_cast<const Fsr411Box*>(handle);
        if (!box || !box->up) return 0;
        return box->up->Matches(ultra_performance != 0, output_width, output_height) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiFsr411Record(BineFsr411Handle handle, const BineFsr411FrameDesc* raw_frame) {
    try {
        auto* box = reinterpret_cast<Fsr411Box*>(handle);
        BineFsr411FrameDesc fd{};
        if (!box || !box->up || !CopyInStruct(raw_frame, fd) || !fd.cmdbuf) return 0;
        Fsr411::Frame f{};
        f.cmdbuf = static_cast<VkCommandBuffer>(fd.cmdbuf);
        f.color = {reinterpret_cast<VkImage>(fd.color.image),
                   reinterpret_cast<VkImageView>(fd.color.view), fd.color.width, fd.color.height};
        f.depth = {reinterpret_cast<VkImage>(fd.depth.image),
                   reinterpret_cast<VkImageView>(fd.depth.view), fd.depth.width, fd.depth.height};
        f.motion = {reinterpret_cast<VkImage>(fd.motion.image),
                    reinterpret_cast<VkImageView>(fd.motion.view), fd.motion.width,
                    fd.motion.height};
        f.output = {reinterpret_cast<VkImage>(fd.output.image),
                    reinterpret_cast<VkImageView>(fd.output.view), fd.output.width,
                    fd.output.height};
        f.render_width = fd.render_width;
        f.render_height = fd.render_height;
        f.ultra_performance = (fd.flags & BINE_FSR4_FRAME_ULTRA_PERFORMANCE) != 0;
        f.jitter[0] = fd.jitter[0];
        f.jitter[1] = fd.jitter[1];
        f.motion_scale[0] = fd.motion_scale[0];
        f.motion_scale[1] = fd.motion_scale[1];
        f.pre_exposure = fd.pre_exposure;
        f.sharpness = fd.sharpness;
        f.sharpen = (fd.flags & BINE_FSR4_FRAME_SHARPEN) != 0;
        f.skip_rcas = (fd.flags & BINE_FSR4_FRAME_SKIP_RCAS) != 0;
        f.lean = (fd.flags & BINE_FSR4_FRAME_LEAN) != 0;
        f.reset = (fd.flags & BINE_FSR4_FRAME_RESET) != 0;
        f.auto_exposure = (fd.flags & BINE_FSR4_FRAME_AUTO_EXPOSURE) != 0;
        f.ring_slot = fd.ring_slot;
        return box->up->Record(f) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static const char* AbiFsr411GetError(const BineFsr411Opaque* handle) {
    try {
        const auto* box = reinterpret_cast<const Fsr411Box*>(handle);
        if (!box || !box->up) return "null FSR 4.1.1 handle";
        return box->up->Error().c_str();
    } catch (...) {
        return "FSR 4.1.1 exception";
    }
}

static const char* AbiFsr411Describe(BineFsr411Handle handle) {
    try {
        auto* box = reinterpret_cast<Fsr411Box*>(handle);
        if (!box || !box->up) return "";
        box->last_describe = box->up->Describe();
        return box->last_describe.c_str();
    } catch (...) {
        return "";
    }
}

static const char* AbiFsr411ModelName(const BineFsr411Opaque* handle) {
    try {
        const auto* box = reinterpret_cast<const Fsr411Box*>(handle);
        if (!box || !box->up) return nullptr;
        return box->up->ModelName();
    } catch (...) {
        return nullptr;
    }
}

static BineGpuVkImageView AbiFsr411MlsrOutputView(const BineFsr411Opaque* handle) {
    try {
        const auto* box = reinterpret_cast<const Fsr411Box*>(handle);
        if (!box || !box->up) return nullptr;
        return reinterpret_cast<BineGpuVkImageView>(box->up->MlsrOutputView());
    } catch (...) {
        return nullptr;
    }
}

// --- FSR 4 / FSR AMD / FG AMD -------------------------------------------------------------------

static BineFsr4Handle AbiFsr4Create(BineVkInstanceHandle instance,
                                    const BineUpscaleSyncOps* sync_ops,
                                    const char* fsr411_assets_dir) {
    try {
        auto* inst = UnwrapInstance(instance);
        if (!inst) return nullptr;
        SyncBridge sync(sync_ops);
        if (!sync.IsValid()) return nullptr;
        return reinterpret_cast<BineFsr4Handle>(
            new Fsr4Upscaler(*inst, sync, fsr411_assets_dir));
    } catch (...) {
        return nullptr;
    }
}

static void AbiFsr4Destroy(BineFsr4Handle handle) {
    try {
        delete reinterpret_cast<Fsr4Upscaler*>(handle);
    } catch (...) {
    }
}

static int32_t AbiFsr4Prepare(BineFsr4Handle handle, int32_t provider_kind, int32_t fsr4_model,
                              int32_t auto_exposure, int32_t preset, uint32_t output_width,
                              uint32_t output_height) {
    try {
        auto* up = reinterpret_cast<Fsr4Upscaler*>(handle);
        if (!up) return 0;
        return up->Prepare(provider_kind, fsr4_model, auto_exposure != 0, preset, output_width,
                           output_height)
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiFsr4Record(BineFsr4Handle handle, const BineFsr4FrameDesc* raw_frame) {
    try {
        auto* up = reinterpret_cast<Fsr4Upscaler*>(handle);
        BineFsr4FrameDesc fd{};
        if (!up || !CopyInStruct(raw_frame, fd) || !fd.cmdbuf) return 0;
        Fsr4Upscaler::Frame f{};
        f.cmdbuf = vk::CommandBuffer{static_cast<VkCommandBuffer>(fd.cmdbuf)};
        f.color = ToFsr4Img(fd.color);
        f.depth = ToFsr4Img(fd.depth);
        f.motion = ToFsr4Img(fd.motion);
        f.output = ToFsr4Img(fd.output);
        f.render_width = fd.render_width;
        f.render_height = fd.render_height;
        f.preset = fd.preset;
        f.provider_kind = fd.provider_kind;
        f.fsr4_model = fd.fsr4_model;
        f.jitter = {fd.jitter[0], fd.jitter[1]};
        f.frame_ms = fd.frame_ms;
        f.near_plane = fd.near_plane;
        f.far_plane = fd.far_plane;
        f.vertical_fov = fd.vertical_fov;
        f.sharpness = fd.sharpness;
        f.sharpen = (fd.flags & BINE_FSR4_FRAME_SHARPEN) != 0;
        f.reset = (fd.flags & BINE_FSR4_FRAME_RESET) != 0;
        f.auto_exposure = (fd.flags & BINE_FSR4_FRAME_AUTO_EXPOSURE) != 0;
        f.skip_rcas = (fd.flags & BINE_FSR4_FRAME_SKIP_RCAS) != 0;
        f.lean = (fd.flags & BINE_FSR4_FRAME_LEAN) != 0;
        f.motion_y_flip = (fd.flags & BINE_FSR4_FRAME_MOTION_Y_FLIP) != 0;
        return up->Record(f) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiFsr4Reset(BineFsr4Handle handle) {
    try {
        if (auto* up = reinterpret_cast<Fsr4Upscaler*>(handle)) up->Reset();
    } catch (...) {
    }
}

static const char* AbiFsr4GetProblem(const BineFsr4Opaque* handle) {
    try {
        const auto* up = reinterpret_cast<const Fsr4Upscaler*>(handle);
        return up ? up->Problem() : nullptr;
    } catch (...) {
        return nullptr;
    }
}

static int32_t AbiFsr4IsFatal(const BineFsr4Opaque* handle) {
    try {
        const auto* up = reinterpret_cast<const Fsr4Upscaler*>(handle);
        return (up && up->Fatal()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiFsr4IsAmdAvailable(const BineFsr4Opaque* handle) {
    try {
        const auto* up = reinterpret_cast<const Fsr4Upscaler*>(handle);
        return (up && up->AmdAvailable()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static BineGpuVkImageView AbiFsr4MlsrOutputView(const BineFsr4Opaque* handle) {
    try {
        const auto* up = reinterpret_cast<const Fsr4Upscaler*>(handle);
        if (!up) return nullptr;
        return reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(up->MlsrOutputView()));
    } catch (...) {
        return nullptr;
    }
}

static int32_t AbiFsr4GetStatus(const BineFsr4Opaque* handle, BineFsr4StatusOut* out_status) {
    try {
        const auto* up = reinterpret_cast<const Fsr4Upscaler*>(handle);
        BineFsr4StatusOut local{};
        if (!up || !PrepareOutStruct(out_status, local)) return 0;
        up->GetStatus(local);
        CommitOutStruct(out_status, local);
        return 1;
    } catch (...) {
        return 0;
    }
}

static BineFsrAmdHandle AbiFsrAmdCreate(BineVkInstanceHandle instance,
                                        const BineUpscaleSyncOps* sync_ops) {
    try {
        auto* inst = UnwrapInstance(instance);
        if (!inst) return nullptr;
        SyncBridge sync(sync_ops);
        if (!sync.IsValid()) return nullptr;
        return reinterpret_cast<BineFsrAmdHandle>(new FsrAmd(*inst, sync));
    } catch (...) {
        return nullptr;
    }
}

static void AbiFsrAmdDestroy(BineFsrAmdHandle handle) {
    try {
        delete reinterpret_cast<FsrAmd*>(handle);
    } catch (...) {
    }
}

static int32_t AbiFsrAmdAvailable(const BineFsrAmdOpaque* handle) {
    try {
        const auto* p = reinterpret_cast<const FsrAmd*>(handle);
        return (p && p->Available()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiFsrAmdPrepare(BineFsrAmdHandle handle, uint32_t output_width,
                                uint32_t output_height, int32_t auto_exposure) {
    try {
        auto* p = reinterpret_cast<FsrAmd*>(handle);
        if (!p) return 0;
        return p->Prepare(output_width, output_height, auto_exposure != 0) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiFsrAmdRecord(BineFsrAmdHandle handle, const BineFsr4FrameDesc* raw_frame,
                               char* err_buf, size_t err_cap, int32_t* out_fatal) {
    try {
        if (out_fatal) *out_fatal = 0;
        auto* p = reinterpret_cast<FsrAmd*>(handle);
        BineFsr4FrameDesc fd{};
        if (!p || !CopyInStruct(raw_frame, fd) || !fd.cmdbuf) {
            WriteErr(err_buf, err_cap, "invalid arguments");
            return 0;
        }
        Fsr4Upscaler::Frame f{};
        f.cmdbuf = vk::CommandBuffer{static_cast<VkCommandBuffer>(fd.cmdbuf)};
        f.color = ToFsr4Img(fd.color);
        f.depth = ToFsr4Img(fd.depth);
        f.motion = ToFsr4Img(fd.motion);
        f.output = ToFsr4Img(fd.output);
        f.render_width = fd.render_width;
        f.render_height = fd.render_height;
        f.preset = fd.preset;
        f.provider_kind = fd.provider_kind;
        f.fsr4_model = fd.fsr4_model;
        f.jitter = {fd.jitter[0], fd.jitter[1]};
        f.frame_ms = fd.frame_ms;
        f.near_plane = fd.near_plane;
        f.far_plane = fd.far_plane;
        f.vertical_fov = fd.vertical_fov;
        f.sharpness = fd.sharpness;
        f.sharpen = (fd.flags & BINE_FSR4_FRAME_SHARPEN) != 0;
        f.reset = (fd.flags & BINE_FSR4_FRAME_RESET) != 0;
        f.auto_exposure = (fd.flags & BINE_FSR4_FRAME_AUTO_EXPOSURE) != 0;
        f.skip_rcas = (fd.flags & BINE_FSR4_FRAME_SKIP_RCAS) != 0;
        f.lean = (fd.flags & BINE_FSR4_FRAME_LEAN) != 0;
        f.motion_y_flip = (fd.flags & BINE_FSR4_FRAME_MOTION_Y_FLIP) != 0;
        std::string prob;
        bool fatal = false;
        const bool ok = p->Record(f, prob, fatal);
        if (out_fatal) *out_fatal = fatal ? 1 : 0;
        if (!ok) WriteErr(err_buf, err_cap, prob);
        return ok ? 1 : 0;
    } catch (...) {
        WriteErr(err_buf, err_cap, "FsrAmd exception");
        return 0;
    }
}

static void AbiFsrAmdReset(BineFsrAmdHandle handle) {
    try {
        if (auto* p = reinterpret_cast<FsrAmd*>(handle)) p->Reset();
    } catch (...) {
    }
}

static BineFgAmdHandle AbiFgAmdCreate(BineVkInstanceHandle instance,
                                      const BineUpscaleSyncOps* sync_ops) {
    try {
        auto* inst = UnwrapInstance(instance);
        if (!inst) return nullptr;
        SyncBridge sync(sync_ops);
        if (!sync.IsValid()) return nullptr;
        return reinterpret_cast<BineFgAmdHandle>(new FgAmd(*inst, sync));
    } catch (...) {
        return nullptr;
    }
}

static void AbiFgAmdDestroy(BineFgAmdHandle handle) {
    try {
        delete reinterpret_cast<FgAmd*>(handle);
    } catch (...) {
    }
}

static int32_t AbiFgAmdAvailable(const BineFgAmdOpaque* handle) {
    try {
        const auto* p = reinterpret_cast<const FgAmd*>(handle);
        return (p && p->Available()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiFgAmdReady(const BineFgAmdOpaque* handle) {
    try {
        const auto* p = reinterpret_cast<const FgAmd*>(handle);
        return (p && p->Ready()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiFgAmdEnsure(BineFgAmdHandle handle, uint32_t render_w, uint32_t render_h,
                              uint32_t out_w, uint32_t out_h, uint32_t vk_format,
                              int32_t* out_created, char* err_buf, size_t err_cap) {
    try {
        if (out_created) *out_created = 0;
        auto* p = reinterpret_cast<FgAmd*>(handle);
        if (!p) {
            WriteErr(err_buf, err_cap, "null FgAmd handle");
            return 0;
        }
        bool created = false;
        std::string prob;
        const bool ok = p->Ensure(render_w, render_h, out_w, out_h,
                                  static_cast<vk::Format>(vk_format), created, prob);
        if (out_created) *out_created = created ? 1 : 0;
        if (!ok) WriteErr(err_buf, err_cap, prob);
        return ok ? 1 : 0;
    } catch (...) {
        WriteErr(err_buf, err_cap, "FgAmd exception");
        return 0;
    }
}

static void AbiFgAmdRelease(BineFgAmdHandle handle) {
    try {
        if (auto* p = reinterpret_cast<FgAmd*>(handle)) p->Destroy();
    } catch (...) {
    }
}

static int32_t AbiFgAmdRecord(BineFgAmdHandle handle, const BineFgAmdFrameDesc* raw_frame,
                              char* err_buf, size_t err_cap) {
    try {
        auto* p = reinterpret_cast<FgAmd*>(handle);
        BineFgAmdFrameDesc fd{};
        if (!p || !CopyInStruct(raw_frame, fd) || !fd.cmdbuf) {
            WriteErr(err_buf, err_cap, "invalid arguments");
            return 0;
        }
        FgAmd::Frame f{};
        f.cmdbuf = vk::CommandBuffer{static_cast<VkCommandBuffer>(fd.cmdbuf)};
        f.color = ToFsr4Img(fd.color);
        f.hudless = ToFsr4Img(fd.hudless);
        f.depth = ToFsr4Img(fd.depth);
        f.motion = ToFsr4Img(fd.motion);
        f.output = ToFsr4Img(fd.output);
        f.jitter[0] = fd.jitter[0];
        f.jitter[1] = fd.jitter[1];
        f.frame_ms = fd.frame_ms;
        f.near_plane = fd.near_plane;
        f.far_plane = fd.far_plane;
        f.vertical_fov = fd.vertical_fov;
        std::memcpy(f.camera_position, fd.camera_position, sizeof(f.camera_position));
        std::memcpy(f.camera_up, fd.camera_up, sizeof(f.camera_up));
        std::memcpy(f.camera_right, fd.camera_right, sizeof(f.camera_right));
        std::memcpy(f.camera_forward, fd.camera_forward, sizeof(f.camera_forward));
        f.reset = fd.reset != 0;
        f.frame_id = fd.frame_id;
        std::string prob;
        const bool ok = p->Record(f, prob);
        if (!ok) WriteErr(err_buf, err_cap, prob);
        return ok ? 1 : 0;
    } catch (...) {
        WriteErr(err_buf, err_cap, "FgAmd exception");
        return 0;
    }
}

// --- FfxShaders & FgProfile ---------------------------------------------------------------------

static void AbiFfxShadersInstall(void) {
    try {
        FfxShaders::Install();
    } catch (...) {
    }
}

static int32_t AbiFgProfileEnabled(void) {
    try {
        return FgProfile::Enabled() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiFgProfileBegin(BineVkInstanceHandle instance, BineGpuVkCommandBuffer cmdbuf) {
    try {
        auto* inst = UnwrapInstance(instance);
        if (!inst || !cmdbuf) return;
        FgProfile::Begin(*inst, vk::CommandBuffer{static_cast<VkCommandBuffer>(cmdbuf)});
    } catch (...) {
    }
}

static void AbiFgProfileEnd(BineGpuVkCommandBuffer cmdbuf) {
    try {
        if (!cmdbuf) return;
        FgProfile::End(vk::CommandBuffer{static_cast<VkCommandBuffer>(cmdbuf)});
    } catch (...) {
    }
}

// --- SMAA & VBAO --------------------------------------------------------------------------------

static BineSmaaHandle AbiSmaaCreate(BineVkInstanceHandle instance,
                                    const BineUpscaleSyncOps* sync_ops) {
    try {
        auto* inst = UnwrapInstance(instance);
        if (!inst) return nullptr;
        SyncBridge sync(sync_ops);
        if (!sync.IsValid()) return nullptr;
        return reinterpret_cast<BineSmaaHandle>(new Smaa(*inst, sync));
    } catch (...) {
        return nullptr;
    }
}

static void AbiSmaaDestroy(BineSmaaHandle handle) {
    try {
        delete reinterpret_cast<Smaa*>(handle);
    } catch (...) {
    }
}

static int32_t AbiSmaaRecord(BineSmaaHandle handle, BineGpuVkImageView color_view,
                             int32_t color_layout, uint32_t width, uint32_t height) {
    try {
        auto* s = reinterpret_cast<Smaa*>(handle);
        if (!s || !color_view) return 0;
        return s->Record(vk::ImageView{reinterpret_cast<VkImageView>(color_view)},
                         static_cast<vk::ImageLayout>(color_layout), width, height)
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

static BineGpuVkImage AbiSmaaGetOutput(const BineSmaaOpaque* handle) {
    try {
        const auto* s = reinterpret_cast<const Smaa*>(handle);
        if (!s) return nullptr;
        return reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(s->Output()));
    } catch (...) {
        return nullptr;
    }
}

static BineVbaoHandle AbiVbaoCreate(BineVkInstanceHandle instance,
                                    const BineUpscaleSyncOps* sync_ops) {
    try {
        auto* inst = UnwrapInstance(instance);
        if (!inst) return nullptr;
        SyncBridge sync(sync_ops);
        if (!sync.IsValid()) return nullptr;
        return reinterpret_cast<BineVbaoHandle>(new Vbao(*inst, sync));
    } catch (...) {
        return nullptr;
    }
}

static void AbiVbaoDestroy(BineVbaoHandle handle) {
    try {
        delete reinterpret_cast<Vbao*>(handle);
    } catch (...) {
    }
}

static void AbiVbaoRecordAoPass(BineVbaoHandle handle, const BineVbaoAoPassDesc* raw_desc) {
    try {
        auto* v = reinterpret_cast<Vbao*>(handle);
        BineVbaoAoPassDesc desc{};
        if (!v || !CopyInStruct(raw_desc, desc)) return;
        v->RecordAoPass(desc);
    } catch (...) {
    }
}

static void AbiVbaoRecordDebugView(BineVbaoHandle handle, const BineVbaoDebugViewDesc* raw_desc) {
    try {
        auto* v = reinterpret_cast<Vbao*>(handle);
        BineVbaoDebugViewDesc desc{};
        if (!v || !CopyInStruct(raw_desc, desc)) return;
        v->RecordDebugView(desc);
    } catch (...) {
    }
}

// --- UpscalerHints, V2Camera & CameraMotion -----------------------------------------------------

static int32_t AbiHintsEnabled(void) {
    try {
        return UpscalerHints::Enabled() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiHintsSmartMipBias(void) {
    try {
        return UpscalerHints::SmartMipBias() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static uint32_t AbiHintsClassifySceneDraw(const BineUpscaleStageHints* vs_hints,
                                          const BineUpscaleStageHints* fs_hints,
                                          const BineUpscaleDrawStateDesc* raw_state) {
    try {
        BineUpscaleDrawStateDesc st{};
        if (!CopyInStruct(raw_state, st)) return BINE_SCENE_DRAW_NONE;
        BineUpscaleStageHints vs_copy{}, fs_copy{};
        const BineUpscaleStageHints* vs_ptr = nullptr;
        const BineUpscaleStageHints* fs_ptr = nullptr;
        if (vs_hints) {
            if (!CopyInStruct(vs_hints, vs_copy)) return BINE_SCENE_DRAW_NONE;
            vs_ptr = &vs_copy;
        }
        if (fs_hints) {
            if (!CopyInStruct(fs_hints, fs_copy)) return BINE_SCENE_DRAW_NONE;
            fs_ptr = &fs_copy;
        }
        return UpscalerHints::ClassifySceneDraw(vs_ptr, fs_ptr, st);
    } catch (...) {
        return BINE_SCENE_DRAW_NONE;
    }
}

static void AbiHintsNoteDraw(const BineUpscaleStageHints* vs_hints,
                             const BineUpscaleStageHints* fs_hints) {
    try {
        BineUpscaleStageHints vs_copy{}, fs_copy{};
        const BineUpscaleStageHints* vs_ptr = nullptr;
        const BineUpscaleStageHints* fs_ptr = nullptr;
        if (vs_hints && CopyInStruct(vs_hints, vs_copy)) vs_ptr = &vs_copy;
        if (fs_hints && CopyInStruct(fs_hints, fs_copy)) fs_ptr = &fs_copy;
        UpscalerHints::NoteDraw(vs_ptr, fs_ptr);
    } catch (...) {
    }
}

static void AbiHintsNoteSampler(int32_t biased) {
    try {
        UpscalerHints::NoteSampler(biased != 0);
    } catch (...) {
    }
}

static int32_t AbiV2CameraGetMode(void) {
    try {
        return V2Camera::GetMode();
    } catch (...) {
        return BINE_V2_CAMERA_OFF;
    }
}

static uint32_t AbiV2CameraBytes(uint8_t camera_layout) {
    try {
        return V2Camera::CameraBytes(camera_layout);
    } catch (...) {
        return 0u;
    }
}

static int32_t AbiV2CameraFromViewAndProj(const float* view_12, const float* proj_16,
                                          BineCameraPoseDesc* out_pose) {
    try {
        BineCameraPoseDesc local{};
        if (!view_12 || !proj_16 || !PrepareOutStruct(out_pose, local)) return 0;
        V2Camera::Camera cam{};
        const bool ok = V2Camera::FromViewAndProjection(view_12, proj_16, cam);
        FromV2Cam(cam, local);
        CommitOutStruct(out_pose, local);
        return ok ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiV2CameraFromViewProj(const float* view_proj_16, BineCameraPoseDesc* out_pose) {
    try {
        BineCameraPoseDesc local{};
        if (!view_proj_16 || !PrepareOutStruct(out_pose, local)) return 0;
        V2Camera::Camera cam{};
        const bool ok = V2Camera::FromViewProjection(view_proj_16, cam);
        FromV2Cam(cam, local);
        CommitOutStruct(out_pose, local);
        return ok ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static float AbiV2CameraMaxReprojectionError(const BineCameraPoseDesc* a_cur,
                                             const BineCameraPoseDesc* a_prev,
                                             const BineCameraPoseDesc* b_cur,
                                             const BineCameraPoseDesc* b_prev, float width,
                                             float height) {
    try {
        BineCameraPoseDesc ac{}, ap{}, bc{}, bp{};
        if (!CopyInStruct(a_cur, ac) || !CopyInStruct(a_prev, ap) || !CopyInStruct(b_cur, bc) ||
            !CopyInStruct(b_prev, bp)) {
            return 0.0f;
        }
        return V2Camera::MaxReprojectionError(ToV2Cam(ac), ToV2Cam(ap), ToV2Cam(bc), ToV2Cam(bp),
                                              width, height);
    } catch (...) {
        return 0.0f;
    }
}

static void AbiV2CameraSetWorld(const float position_3[3], const float forward_3[3]) {
    try {
        if (!position_3 || !forward_3) return;
        V2Camera::SetWorldCamera(position_3, forward_3);
    } catch (...) {
    }
}

static void AbiV2CameraClearWorld(void) {
    try {
        V2Camera::ClearWorldCamera();
    } catch (...) {
    }
}

static int32_t AbiV2CameraGetWorld(float out_position_3[3], float out_forward_3[3]) {
    try {
        if (!out_position_3 || !out_forward_3) return 0;
        return V2Camera::WorldCamera(out_position_3, out_forward_3) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static BineCameraMotionHandle AbiCameraMotionCreate(BineVkInstanceHandle instance,
                                                    const BineUpscaleSyncOps* sync_ops) {
    try {
        auto* inst = UnwrapInstance(instance);
        if (!inst) return nullptr;
        SyncBridge sync(sync_ops);
        if (!sync.IsValid()) return nullptr;
        return reinterpret_cast<BineCameraMotionHandle>(new CameraMotion(*inst, sync));
    } catch (...) {
        return nullptr;
    }
}

static void AbiCameraMotionDestroy(BineCameraMotionHandle handle) {
    try {
        delete reinterpret_cast<CameraMotion*>(handle);
    } catch (...) {
    }
}

static int32_t AbiCameraMotionDebugOverlayEnabled(const BineCameraMotionOpaque* handle) {
    try {
        const auto* cm = reinterpret_cast<const CameraMotion*>(handle);
        return (cm && cm->DebugOverlayEnabled()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiCameraMotionEnabled(const BineCameraMotionOpaque* handle) {
    try {
        const auto* cm = reinterpret_cast<const CameraMotion*>(handle);
        return (cm && cm->Enabled()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiCameraMotionRecord(BineCameraMotionHandle handle,
                                  const BineCameraMotionRecordDesc* raw_rec,
                                  const BineCameraPoseDesc* raw_cur,
                                  const BineCameraPoseDesc* raw_prev, const float jitter[2],
                                  const float prev_jitter[2]) {
    try {
        auto* cm = reinterpret_cast<CameraMotion*>(handle);
        BineCameraMotionRecordDesc rec{};
        BineCameraPoseDesc cur{}, prev{};
        if (!cm || !CopyInStruct(raw_rec, rec) || !CopyInStruct(raw_cur, cur) ||
            !CopyInStruct(raw_prev, prev)) {
            return;
        }
        const float zero[2] = {0.0f, 0.0f};
        cm->RecordMotion(rec, cur, prev, jitter ? jitter : zero, prev_jitter ? prev_jitter : zero);
    } catch (...) {
    }
}

static void AbiCameraMotionRecordOverlay(BineCameraMotionHandle handle,
                                         const BineCameraOverlayDesc* raw_ov,
                                         const BineCameraPoseDesc* raw_cur,
                                         const BineCameraPoseDesc* raw_prev, const float jitter[2],
                                         const float prev_jitter[2]) {
    try {
        auto* cm = reinterpret_cast<CameraMotion*>(handle);
        BineCameraOverlayDesc ov{};
        BineCameraPoseDesc cur{}, prev{};
        if (!cm || !CopyInStruct(raw_ov, ov) || !CopyInStruct(raw_cur, cur) ||
            !CopyInStruct(raw_prev, prev)) {
            return;
        }
        const float zero[2] = {0.0f, 0.0f};
        cm->RecordOverlay(ov, cur, prev, jitter ? jitter : zero, prev_jitter ? prev_jitter : zero);
    } catch (...) {
    }
}

// --- ObjectMotion -------------------------------------------------------------------------------

static BineObjectMotionHandle AbiObjectMotionCreate(BineVkInstanceHandle instance,
                                                    const BineUpscaleSyncOps* sync_ops,
                                                    const BineObjectMotionConfig* raw_cfg,
                                                    uint64_t* out_params_bda,
                                                    uint64_t* out_positions_bda) {
    try {
        if (out_params_bda) *out_params_bda = 0;
        if (out_positions_bda) *out_positions_bda = 0;
        auto* inst = UnwrapInstance(instance);
        BineObjectMotionConfig cfg{};
        if (!inst || !CopyInStruct(raw_cfg, cfg)) return nullptr;
        SyncBridge sync(sync_ops);
        if (!sync.IsValid()) return nullptr;
        uint64_t p_bda = 0, pos_bda = 0;
        auto* om = new ObjectMotion(*inst, sync, cfg, p_bda, pos_bda);
        if (out_params_bda) *out_params_bda = p_bda;
        if (out_positions_bda) *out_positions_bda = pos_bda;
        return reinterpret_cast<BineObjectMotionHandle>(om);
    } catch (...) {
        return nullptr;
    }
}

static void AbiObjectMotionDestroy(BineObjectMotionHandle handle) {
    try {
        delete reinterpret_cast<ObjectMotion*>(handle);
    } catch (...) {
    }
}

static int32_t AbiObjectMotionEnabled(const BineObjectMotionOpaque* handle) {
    try {
        const auto* om = reinterpret_cast<const ObjectMotion*>(handle);
        return (om && om->Enabled()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiObjectMotionTracing(const BineObjectMotionOpaque* handle) {
    try {
        const auto* om = reinterpret_cast<const ObjectMotion*>(handle);
        return (om && om->Tracing()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiObjectMotionOnFrameStart(BineObjectMotionHandle handle, int32_t active,
                                        int32_t stats_enabled) {
    try {
        if (auto* om = reinterpret_cast<ObjectMotion*>(handle)) {
            om->OnFrameStart(active != 0, stats_enabled != 0);
        }
    } catch (...) {
    }
}

static void AbiObjectMotionInvalidateHistory(BineObjectMotionHandle handle) {
    try {
        if (auto* om = reinterpret_cast<ObjectMotion*>(handle)) {
            om->InvalidateHistory();
        }
    } catch (...) {
    }
}

static uint32_t AbiObjectMotionPrepareDraw(BineObjectMotionHandle handle,
                                           const BineObjectMotionDrawDesc* raw_draw,
                                           int32_t disabled_toggle) {
    try {
        auto* om = reinterpret_cast<ObjectMotion*>(handle);
        BineObjectMotionDrawDesc draw{};
        if (!om || !CopyInStruct(raw_draw, draw)) return 0u;
        return om->PrepareDraw(draw, disabled_toggle != 0);
    } catch (...) {
        return 0u;
    }
}

static uint32_t AbiObjectMotionPrepareInstancedDraw(BineObjectMotionHandle handle,
                                                    const BineObjectMotionDrawDesc* raw_draw,
                                                    const uint64_t* instance_hashes,
                                                    uint32_t instance_count, int32_t static_world,
                                                    int32_t disabled_toggle) {
    try {
        auto* om = reinterpret_cast<ObjectMotion*>(handle);
        BineObjectMotionDrawDesc draw{};
        if (!om || !CopyInStruct(raw_draw, draw) || (instance_count > 0 && !instance_hashes)) {
            return 0u;
        }
        return om->PrepareInstancedDraw(draw,
                                        std::span<const uint64_t>(instance_hashes, instance_count),
                                        static_world != 0, disabled_toggle != 0);
    } catch (...) {
        return 0u;
    }
}

static int32_t AbiObjectMotionMoving(BineObjectMotionHandle handle, uint64_t vs_hash,
                                     uint64_t vertex_binding_hash, uint32_t num_indices,
                                     uint32_t first_instance, uint64_t palette_hash,
                                     int32_t has_anchor, const float anchor_3[3]) {
    try {
        auto* om = reinterpret_cast<ObjectMotion*>(handle);
        if (!om) return 1;
        const float zero[3] = {0.0f, 0.0f, 0.0f};
        return om->Moving(vs_hash, vertex_binding_hash, num_indices, first_instance, palette_hash,
                          has_anchor != 0, anchor_3 ? anchor_3 : zero)
                   ? 1
                   : 0;
    } catch (...) {
        return 1;
    }
}

static int32_t AbiObjectMotionAcquireAttachment(BineObjectMotionHandle handle, uint32_t width,
                                                uint32_t height,
                                                BineObjectMotionTargetOut* out_target) {
    try {
        auto* om = reinterpret_cast<ObjectMotion*>(handle);
        BineObjectMotionTargetOut local{};
        if (!om || !PrepareOutStruct(out_target, local)) return 0;
        if (!om->AcquireAttachment(width, height, local)) return 0;
        CommitOutStruct(out_target, local);
        return 1;
    } catch (...) {
        return 0;
    }
}

static void AbiObjectMotionRestoreClear(BineObjectMotionHandle handle, uint32_t width,
                                        uint32_t height) {
    try {
        if (auto* om = reinterpret_cast<ObjectMotion*>(handle)) {
            om->RestoreClear(width, height);
        }
    } catch (...) {
    }
}

static BineGpuVkImageView AbiObjectMotionPrepareRead(BineObjectMotionHandle handle, uint32_t width,
                                                     uint32_t height, int32_t* out_valid) {
    try {
        if (out_valid) *out_valid = 0;
        auto* om = reinterpret_cast<ObjectMotion*>(handle);
        if (!om) return nullptr;
        bool valid = false;
        const vk::ImageView view = om->PrepareRead(width, height, valid);
        if (out_valid) *out_valid = valid ? 1 : 0;
        return reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(view));
    } catch (...) {
        return nullptr;
    }
}

static BineGpuVkImageView AbiObjectMotionGetView(const BineObjectMotionOpaque* handle) {
    try {
        const auto* om = reinterpret_cast<const ObjectMotion*>(handle);
        if (!om) return nullptr;
        return reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(om->View()));
    } catch (...) {
        return nullptr;
    }
}

static BineGpuVkImage AbiObjectMotionGetImage(const BineObjectMotionOpaque* handle, uint32_t width,
                                              uint32_t height) {
    try {
        const auto* om = reinterpret_cast<const ObjectMotion*>(handle);
        if (!om) return nullptr;
        return reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(om->Image(width, height)));
    } catch (...) {
        return nullptr;
    }
}

// --- SceneTargets -------------------------------------------------------------------------------

static BineSceneTargetsHandle AbiSceneTargetsCreate(BineVkInstanceHandle instance,
                                                    const BineUpscaleSyncOps* sync_ops) {
    try {
        auto* inst = UnwrapInstance(instance);
        if (!inst) return nullptr;
        SyncBridge sync(sync_ops);
        if (!sync.IsValid()) return nullptr;
        return reinterpret_cast<BineSceneTargetsHandle>(new SceneTargets(*inst, sync));
    } catch (...) {
        return nullptr;
    }
}

static void AbiSceneTargetsDestroy(BineSceneTargetsHandle handle) {
    try {
        delete reinterpret_cast<SceneTargets*>(handle);
    } catch (...) {
    }
}

static int32_t AbiSceneTargetsDepthProxies(const BineSceneTargetsOpaque* handle) {
    try {
        const auto* st = reinterpret_cast<const SceneTargets*>(handle);
        return (st && st->DepthProxies()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiSceneTargetsIsBlittable(const BineSceneTargetsOpaque* handle,
                                          uint32_t vk_format) {
    try {
        const auto* st = reinterpret_cast<const SceneTargets*>(handle);
        return (st && st->Blittable(static_cast<vk::Format>(vk_format))) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiSceneTargetsIsShaderResampled(const BineSceneTargetsOpaque* handle,
                                                const BineSceneNativeImageDesc* raw_desc) {
    try {
        const auto* st = reinterpret_cast<const SceneTargets*>(handle);
        BineSceneNativeImageDesc desc{};
        if (!st || !CopyInStruct(raw_desc, desc)) return 0;
        return st->ShaderResampled(desc) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiSceneTargetsSetNative(BineSceneTargetsHandle handle, uint32_t native_w,
                                     uint32_t native_h) {
    try {
        if (auto* st = reinterpret_cast<SceneTargets*>(handle)) {
            st->SetNative(SceneResolution::Size{native_w, native_h});
        }
    } catch (...) {
    }
}

static int32_t AbiSceneTargetsSetSize(BineSceneTargetsHandle handle, uint32_t next_w,
                                      uint32_t next_h) {
    try {
        auto* st = reinterpret_cast<SceneTargets*>(handle);
        if (!st) return 0;
        return st->SetSize(SceneResolution::Size{next_w, next_h}) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiSceneTargetsGetState(const BineSceneTargetsOpaque* handle, uint32_t* out_size_w,
                                    uint32_t* out_size_h, uint32_t* out_native_w,
                                    uint32_t* out_native_h, uint64_t* out_generation) {
    try {
        const auto* st = reinterpret_cast<const SceneTargets*>(handle);
        if (!st) return;
        u32 sw = 0, sh = 0, nw = 0, nh = 0;
        u64 gen = 0;
        st->GetState(sw, sh, nw, nh, gen);
        if (out_size_w) *out_size_w = sw;
        if (out_size_h) *out_size_h = sh;
        if (out_native_w) *out_native_w = nw;
        if (out_native_h) *out_native_h = nh;
        if (out_generation) *out_generation = gen;
    } catch (...) {
    }
}

static int32_t AbiSceneTargetsTracks(const BineSceneTargetsOpaque* handle, uint64_t uid) {
    try {
        const auto* st = reinterpret_cast<const SceneTargets*>(handle);
        return (st && st->Tracks(uid)) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiSceneTargetsProxyCurrent(const BineSceneTargetsOpaque* handle, uint64_t uid,
                                           uint32_t level, uint32_t levels, int32_t is_depth,
                                           int32_t allow_depth_proxies) {
    try {
        const auto* st = reinterpret_cast<const SceneTargets*>(handle);
        if (!st) return 0;
        return st->ProxyCurrent(uid, level, levels, is_depth != 0, allow_depth_proxies != 0) ? 1
                                                                                             : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiSceneTargetsIsDirty(const BineSceneTargetsOpaque* handle, uint64_t uid,
                                      uint32_t level) {
    try {
        const auto* st = reinterpret_cast<const SceneTargets*>(handle);
        return (st && st->IsDirty(uid, level)) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiSceneTargetsAttachment(BineSceneTargetsHandle handle,
                                         const BineSceneNativeImageDesc* raw_native,
                                         uint32_t proxy_w, uint32_t proxy_h,
                                         const BineSceneViewDesc* raw_view,
                                         int32_t* out_needs_native_fill,
                                         BineSceneTargetOut* out_target) {
    try {
        if (out_needs_native_fill) *out_needs_native_fill = 0;
        auto* st = reinterpret_cast<SceneTargets*>(handle);
        BineSceneNativeImageDesc nd{};
        BineSceneViewDesc vd{};
        BineSceneTargetOut local{};
        if (!st || !CopyInStruct(raw_native, nd) || !CopyInStruct(raw_view, vd) ||
            !PrepareOutStruct(out_target, local)) {
            return 0;
        }
        bool needs_fill = false;
        if (!st->Attachment(nd, proxy_w, proxy_h, vd, needs_fill, local)) return 0;
        if (out_needs_native_fill) *out_needs_native_fill = needs_fill ? 1 : 0;
        CommitOutStruct(out_target, local);
        return 1;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiSceneTargetsRead(BineSceneTargetsHandle handle,
                                   const BineSceneNativeImageDesc* raw_native, uint32_t proxy_w,
                                   uint32_t proxy_h, const BineSceneViewDesc* raw_view,
                                   uint64_t dst_stages, uint64_t dst_access,
                                   int32_t* out_needs_native_fill, BineSceneTargetOut* out_target) {
    try {
        if (out_needs_native_fill) *out_needs_native_fill = 0;
        auto* st = reinterpret_cast<SceneTargets*>(handle);
        BineSceneNativeImageDesc nd{};
        BineSceneViewDesc vd{};
        BineSceneTargetOut local{};
        if (!st || !CopyInStruct(raw_native, nd) || !CopyInStruct(raw_view, vd) ||
            !PrepareOutStruct(out_target, local)) {
            return 0;
        }
        bool needs_fill = false;
        if (!st->Read(nd, proxy_w, proxy_h, vd, vk::PipelineStageFlags2{dst_stages},
                      vk::AccessFlags2{dst_access}, needs_fill, local)) {
            return 0;
        }
        if (out_needs_native_fill) *out_needs_native_fill = needs_fill ? 1 : 0;
        CommitOutStruct(out_target, local);
        return 1;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiSceneTargetsSampleProxy(BineSceneTargetsHandle handle,
                                          const BineSceneNativeImageDesc* raw_native,
                                          const BineSceneViewDesc* raw_view,
                                          int32_t allow_depth_proxies,
                                          BineSceneTargetOut* out_target) {
    try {
        auto* st = reinterpret_cast<SceneTargets*>(handle);
        BineSceneNativeImageDesc nd{};
        BineSceneViewDesc vd{};
        BineSceneTargetOut local{};
        if (!st || !CopyInStruct(raw_native, nd) || !CopyInStruct(raw_view, vd) ||
            !PrepareOutStruct(out_target, local)) {
            return 0;
        }
        if (!st->SampleProxy(nd, vd, allow_depth_proxies != 0, local)) return 0;
        CommitOutStruct(out_target, local);
        return 1;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiSceneTargetsPrepareSample(BineSceneTargetsHandle handle,
                                            const BineSceneNativeImageDesc* raw_native,
                                            uint32_t level) {
    try {
        auto* st = reinterpret_cast<SceneTargets*>(handle);
        BineSceneNativeImageDesc nd{};
        if (!st || !CopyInStruct(raw_native, nd)) {
            return static_cast<int32_t>(vk::ImageLayout::eUndefined);
        }
        return static_cast<int32_t>(st->PrepareSample(nd, level));
    } catch (...) {
        return static_cast<int32_t>(vk::ImageLayout::eUndefined);
    }
}

static void AbiSceneTargetsRecordCopy(BineSceneTargetsHandle handle,
                                      const BineSceneNativeImageDesc* raw_native, uint32_t level,
                                      int32_t to_native) {
    try {
        auto* st = reinterpret_cast<SceneTargets*>(handle);
        BineSceneNativeImageDesc nd{};
        if (!st || !CopyInStruct(raw_native, nd)) return;
        st->RecordCopy(nd, level, to_native != 0);
    } catch (...) {
    }
}

static void AbiSceneTargetsNoteNativeWrite(BineSceneTargetsHandle handle, uint64_t uid,
                                           uint32_t level) {
    try {
        if (auto* st = reinterpret_cast<SceneTargets*>(handle)) {
            st->NoteNativeWrite(uid, level);
        }
    } catch (...) {
    }
}

static void AbiSceneTargetsBeginClear(BineSceneTargetsHandle handle, uint64_t uid,
                                      uint32_t base_level, uint32_t level_count) {
    try {
        if (auto* st = reinterpret_cast<SceneTargets*>(handle)) {
            st->BeginClear(uid, base_level, level_count);
        }
    } catch (...) {
    }
}

static void AbiSceneTargetsEndClear(BineSceneTargetsHandle handle, uint64_t uid,
                                    uint32_t base_level, uint32_t level_count,
                                    const float clear_rgba[4]) {
    try {
        auto* st = reinterpret_cast<SceneTargets*>(handle);
        if (!st || !clear_rgba) return;
        st->EndClear(uid, base_level, level_count, clear_rgba);
    } catch (...) {
    }
}

static int32_t AbiSceneTargetsCopyProxy(BineSceneTargetsHandle handle,
                                        const BineSceneNativeImageDesc* raw_src,
                                        const BineSceneNativeImageDesc* raw_dst,
                                        uint32_t dst_proxy_w, uint32_t dst_proxy_h,
                                        int32_t debug_log) {
    try {
        auto* st = reinterpret_cast<SceneTargets*>(handle);
        BineSceneNativeImageDesc src{}, dst{};
        if (!st || !CopyInStruct(raw_src, src) || !CopyInStruct(raw_dst, dst)) return 0;
        return st->CopyProxy(src, dst, dst_proxy_w, dst_proxy_h, debug_log != 0) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static uint32_t AbiSceneTargetsListTrackedUids(const BineSceneTargetsOpaque* handle,
                                               uint64_t* out_uids, uint32_t max_uids) {
    try {
        const auto* st = reinterpret_cast<const SceneTargets*>(handle);
        if (!st) return 0u;
        return st->ListTrackedUids(out_uids, max_uids);
    } catch (...) {
        return 0u;
    }
}

static void AbiSceneTargetsEvictUids(BineSceneTargetsHandle handle, const uint64_t* dead_uids,
                                     uint32_t dead_count) {
    try {
        auto* st = reinterpret_cast<SceneTargets*>(handle);
        if (!st || (dead_count > 0 && !dead_uids)) return;
        st->EvictUids(std::span<const uint64_t>(dead_uids, dead_count));
    } catch (...) {
    }
}

// --- FrameGeneration ----------------------------------------------------------------------------

static BineFrameGenHandle AbiFrameGenCreate(BineVkInstanceHandle instance,
                                            const BineUpscaleSyncOps* sync_ops) {
    try {
        auto* inst = UnwrapInstance(instance);
        if (!inst) return nullptr;
        SyncBridge sync(sync_ops);
        if (!sync.IsValid()) return nullptr;
        return reinterpret_cast<BineFrameGenHandle>(new FrameGeneration(*inst, sync));
    } catch (...) {
        return nullptr;
    }
}

static void AbiFrameGenDestroy(BineFrameGenHandle handle) {
    try {
        delete reinterpret_cast<FrameGeneration*>(handle);
    } catch (...) {
    }
}

static int32_t AbiFrameGenWanted(const BineFrameGenOpaque* handle) {
    try {
        const auto* fg = reinterpret_cast<const FrameGeneration*>(handle);
        return (fg && fg->Wanted()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiFrameGenProvider(const BineFrameGenOpaque* handle) {
    try {
        const auto* fg = reinterpret_cast<const FrameGeneration*>(handle);
        return fg ? fg->Provider() : BINE_FRAME_GEN_OFF;
    } catch (...) {
        return BINE_FRAME_GEN_OFF;
    }
}

static uint32_t AbiFrameGenWantedCount(const BineFrameGenOpaque* handle) {
    try {
        const auto* fg = reinterpret_cast<const FrameGeneration*>(handle);
        return fg ? fg->WantedCount() : 0u;
    } catch (...) {
        return 0u;
    }
}

static int32_t AbiFrameGenIsAsync(const BineFrameGenOpaque* handle) {
    try {
        const auto* fg = reinterpret_cast<const FrameGeneration*>(handle);
        return (fg && fg->Async()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiFrameGenSyncSettings(BineFrameGenHandle handle, int32_t chosen_provider,
                                       int32_t multiplier, BineFrameGenStatusOut* out_status) {
    try {
        auto* fg = reinterpret_cast<FrameGeneration*>(handle);
        if (!fg) return 0;
        if (out_status) {
            BineFrameGenStatusOut local{};
            if (!PrepareOutStruct(out_status, local)) return 0;
            fg->SyncSettings(chosen_provider, multiplier, &local);
            CommitOutStruct(out_status, local);
        } else {
            fg->SyncSettings(chosen_provider, multiplier, nullptr);
        }
        return 1;
    } catch (...) {
        return 0;
    }
}

static void AbiFrameGenCaptureScene(BineFrameGenHandle handle,
                                    const BineFrameGenSceneDesc* raw_scene) {
    try {
        auto* fg = reinterpret_cast<FrameGeneration*>(handle);
        BineFrameGenSceneDesc sd{};
        if (!fg || !CopyInStruct(raw_scene, sd)) return;
        fg->CaptureScene(sd);
    } catch (...) {
    }
}

static void AbiFrameGenCaptureHudless(BineFrameGenHandle handle, BineGpuVkImage color_image) {
    try {
        auto* fg = reinterpret_cast<FrameGeneration*>(handle);
        if (!fg || !color_image) return;
        fg->CaptureHudless(vk::Image{reinterpret_cast<VkImage>(color_image)});
    } catch (...) {
    }
}

static void AbiFrameGenInterpolate(BineFrameGenHandle handle, BineGpuVkImage color_image,
                                   uint64_t display_id, int32_t hudless_disabled_toggle) {
    try {
        auto* fg = reinterpret_cast<FrameGeneration*>(handle);
        if (!fg || !color_image) return;
        fg->Interpolate(vk::Image{reinterpret_cast<VkImage>(color_image)}, display_id,
                        hudless_disabled_toggle != 0);
    } catch (...) {
    }
}

static uint32_t AbiFrameGenTakeOutputs(BineFrameGenHandle handle, uint64_t display_id,
                                       BineFrameGenOutputDesc* out_frames, uint32_t max_frames) {
    try {
        auto* fg = reinterpret_cast<FrameGeneration*>(handle);
        if (!fg || (max_frames > 0 && !out_frames)) return 0u;
        for (uint32_t i = 0; i < max_frames; ++i) {
            if (out_frames[i].struct_size < 8u ||
                out_frames[i].abi_version != BINE_GPU_UPSCALE_ABI_VERSION) {
                return 0u;
            }
        }
        std::array<BineFrameGenOutputDesc, BINE_UPSCALE_MAX_GENERATED_FRAMES> local{};
        for (auto& item : local) {
            item.struct_size = static_cast<uint32_t>(sizeof(BineFrameGenOutputDesc));
            item.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
        }
        const uint32_t cap =
            std::min<uint32_t>(max_frames, static_cast<uint32_t>(local.size()));
        const uint32_t count = fg->TakeOutputs(display_id, local.data(), cap);
        for (uint32_t i = 0; i < count; ++i) {
            local[i].struct_size = out_frames[i].struct_size;
            CommitOutStruct(&out_frames[i], local[i]);
        }
        return count;
    } catch (...) {
        return 0u;
    }
}

static void AbiFrameGenNoteDisplayLut(BineFrameGenHandle handle, BineGpuVkImageView lut_view,
                                      BineGpuVkSampler lut_sampler, int32_t lut_layout) {
    try {
        auto* fg = reinterpret_cast<FrameGeneration*>(handle);
        if (!fg || !lut_view || !lut_sampler) return;
        fg->NoteDisplayLut(vk::ImageView{reinterpret_cast<VkImageView>(lut_view)},
                           vk::Sampler{reinterpret_cast<VkSampler>(lut_sampler)},
                           static_cast<vk::ImageLayout>(lut_layout));
    } catch (...) {
    }
}

static void AbiFrameGenApplyDisplayLut(BineFrameGenHandle handle,
                                       const BineFrameGenOutputDesc* raw_output) {
    try {
        auto* fg = reinterpret_cast<FrameGeneration*>(handle);
        BineFrameGenOutputDesc out{};
        if (!fg || !CopyInStruct(raw_output, out)) return;
        fg->ApplyDisplayLut(out);
    } catch (...) {
    }
}

static void AbiFrameGenRecordDisplayLut(BineFrameGenHandle handle, BineGpuVkCommandBuffer cmdbuf,
                                        const BineFrameGenOutputDesc* raw_output) {
    try {
        auto* fg = reinterpret_cast<FrameGeneration*>(handle);
        BineFrameGenOutputDesc out{};
        if (!fg || !cmdbuf || !CopyInStruct(raw_output, out)) return;
        fg->RecordDisplayLut(vk::CommandBuffer{static_cast<VkCommandBuffer>(cmdbuf)}, out);
    } catch (...) {
    }
}

static void AbiFrameGenReleaseOutput(BineFrameGenHandle handle, uint32_t target, uint64_t frame,
                                     BineGpuVkSemaphore semaphore, uint64_t value) {
    try {
        auto* fg = reinterpret_cast<FrameGeneration*>(handle);
        if (!fg) return;
        fg->ReleaseOutput(target, frame, vk::Semaphore{reinterpret_cast<VkSemaphore>(semaphore)},
                          value);
    } catch (...) {
    }
}

// --- TemporalUpscaler ---------------------------------------------------------------------------

static BineUpscalerHandle AbiUpscalerCreate(BineVkInstanceHandle instance,
                                            const BineUpscaleSyncOps* sync_ops,
                                            BineCameraMotionHandle camera_motion,
                                            BineFrameGenHandle frame_gen,
                                            const BineUpscalerConfig* raw_cfg) {
    try {
        auto* inst = UnwrapInstance(instance);
        BineUpscalerConfig cfg{};
        if (!inst || !CopyInStruct(raw_cfg, cfg)) return nullptr;
        SyncBridge sync(sync_ops);
        if (!sync.IsValid()) return nullptr;
        return reinterpret_cast<BineUpscalerHandle>(
            new TemporalUpscaler(*inst, sync, reinterpret_cast<CameraMotion*>(camera_motion),
                                 reinterpret_cast<FrameGeneration*>(frame_gen), cfg));
    } catch (...) {
        return nullptr;
    }
}

static void AbiUpscalerDestroy(BineUpscalerHandle handle) {
    try {
        delete reinterpret_cast<TemporalUpscaler*>(handle);
    } catch (...) {
    }
}

static void AbiUpscalerSyncParams(BineUpscalerHandle handle,
                                  const BineUpscalerRuntimeParams* raw_params,
                                  int32_t reset_fsr4) {
    try {
        auto* tu = reinterpret_cast<TemporalUpscaler*>(handle);
        BineUpscalerRuntimeParams p{};
        if (!tu || !CopyInStruct(raw_params, p)) return;
        tu->SyncParams(p, reset_fsr4 != 0);
    } catch (...) {
    }
}

static void AbiUpscalerNoteReset(BineUpscalerHandle handle, uint32_t why) {
    try {
        if (auto* tu = reinterpret_cast<TemporalUpscaler*>(handle)) tu->NoteReset(why);
    } catch (...) {
    }
}

static int32_t AbiUpscalerHasFailed(const BineUpscalerOpaque* handle) {
    try {
        const auto* tu = reinterpret_cast<const TemporalUpscaler*>(handle);
        return (tu && tu->HasFailed()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiUpscalerConsumeDispatchFailed(BineUpscalerHandle handle) {
    try {
        auto* tu = reinterpret_cast<TemporalUpscaler*>(handle);
        return (tu && tu->ConsumeDispatchFailed()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiUpscalerDepthBlitSupported(const BineUpscalerOpaque* handle) {
    try {
        const auto* tu = reinterpret_cast<const TemporalUpscaler*>(handle);
        return (tu && tu->DepthBlitSupported()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiUpscalerIsAmdAvailable(const BineUpscalerOpaque* handle) {
    try {
        const auto* tu = reinterpret_cast<const TemporalUpscaler*>(handle);
        return (tu && tu->IsAmdAvailable()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiUpscalerGetStatus(const BineUpscalerOpaque* handle,
                                    BineUpscalerStatusOut* out_status) {
    try {
        const auto* tu = reinterpret_cast<const TemporalUpscaler*>(handle);
        BineUpscalerStatusOut local{};
        if (!tu || !PrepareOutStruct(out_status, local)) return 0;
        tu->GetStatus(local);
        CommitOutStruct(out_status, local);
        return 1;
    } catch (...) {
        return 0;
    }
}

static BineGpuVkImageView AbiUpscalerCachedView(BineUpscalerHandle handle, BineGpuVkImage image,
                                                uint64_t uid, uint32_t vk_format, uint32_t aspect) {
    try {
        auto* tu = reinterpret_cast<TemporalUpscaler*>(handle);
        if (!tu || !image) return nullptr;
        const vk::ImageView v =
            tu->CachedView(vk::Image{reinterpret_cast<VkImage>(image)}, uid,
                           static_cast<vk::Format>(vk_format), vk::ImageAspectFlags{aspect});
        return reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(v));
    } catch (...) {
        return nullptr;
    }
}

static int32_t AbiUpscalerRecordOpaqueSnapshot(BineUpscalerHandle handle, uint32_t render_w,
                                               uint32_t render_h, uint32_t out_w, uint32_t out_h,
                                               int32_t hdr, BineGpuVkImage source_image,
                                               int32_t source_layout) {
    try {
        auto* tu = reinterpret_cast<TemporalUpscaler*>(handle);
        if (!tu || !source_image) return 0;
        return tu->RecordOpaqueSnapshot(render_w, render_h, out_w, out_h, hdr != 0,
                                        vk::Image{reinterpret_cast<VkImage>(source_image)},
                                        static_cast<vk::ImageLayout>(source_layout))
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiUpscalerRecordSceneComposite(BineUpscalerHandle handle, uint32_t render_w,
                                               uint32_t render_h, BineGpuVkImage color_image,
                                               BineGpuVkImageView proxy_view) {
    try {
        auto* tu = reinterpret_cast<TemporalUpscaler*>(handle);
        if (!tu) return 0;
        return tu->RecordSceneComposite(render_w, render_h,
                                        vk::Image{reinterpret_cast<VkImage>(color_image)},
                                        vk::ImageView{reinterpret_cast<VkImageView>(proxy_view)})
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiUpscalerRunHdr(BineUpscalerHandle handle,
                                 const BineUpscalerHdrRunDesc* raw_desc,
                                 const BineCameraPoseDesc* raw_cur_cam,
                                 const BineCameraPoseDesc* raw_prev_cam, const float jitter[2],
                                 const float prev_jitter[2], int32_t camera_cut) {
    try {
        auto* tu = reinterpret_cast<TemporalUpscaler*>(handle);
        BineUpscalerHdrRunDesc desc{};
        BineCameraPoseDesc cur{}, prev{};
        if (!tu || !CopyInStruct(raw_desc, desc) || !CopyInStruct(raw_cur_cam, cur) ||
            !CopyInStruct(raw_prev_cam, prev)) {
            return 0;
        }
        const float zero[2] = {0.0f, 0.0f};
        return tu->RunHdr(desc, cur, prev, jitter ? jitter : zero, prev_jitter ? prev_jitter : zero,
                          camera_cut != 0)
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiUpscalerRunScaled(BineUpscalerHandle handle,
                                    const BineUpscalerScaledRunDesc* raw_desc,
                                    const BineCameraPoseDesc* raw_cur_cam,
                                    const BineCameraPoseDesc* raw_prev_cam, const float jitter[2],
                                    const float prev_jitter[2], int32_t camera_cut,
                                    BineGpuVkImage* out_ui_image) {
    try {
        if (out_ui_image) *out_ui_image = nullptr;
        auto* tu = reinterpret_cast<TemporalUpscaler*>(handle);
        BineUpscalerScaledRunDesc desc{};
        BineCameraPoseDesc cur{}, prev{};
        if (!tu || !CopyInStruct(raw_desc, desc) || !CopyInStruct(raw_cur_cam, cur) ||
            !CopyInStruct(raw_prev_cam, prev)) {
            return 0;
        }
        const float zero[2] = {0.0f, 0.0f};
        vk::Image ui_img{};
        const bool ok = tu->RunScaled(desc, cur, prev, jitter ? jitter : zero,
                                      prev_jitter ? prev_jitter : zero, camera_cut != 0, ui_img);
        if (out_ui_image) {
            *out_ui_image = reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(ui_img));
        }
        return ok ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiUpscalerRunUiOnly(BineUpscalerHandle handle,
                                 const BineUpscalerUiOnlyDesc* raw_desc) {
    try {
        auto* tu = reinterpret_cast<TemporalUpscaler*>(handle);
        BineUpscalerUiOnlyDesc desc{};
        if (!tu || !CopyInStruct(raw_desc, desc)) return;
        tu->RunUiOnly(desc);
    } catch (...) {
    }
}

static void AbiUpscalerPrepareUiDepth(BineUpscalerHandle handle, uint32_t ui_w, uint32_t ui_h,
                                      uint32_t ui_color_fmt, uint32_t ui_depth_fmt,
                                      const BineUpscaleImageDesc* raw_depth_src) {
    try {
        auto* tu = reinterpret_cast<TemporalUpscaler*>(handle);
        if (!tu) return;
        BineUpscaleImageDesc depth_src{};
        const BineUpscaleImageDesc* src_ptr = nullptr;
        if (raw_depth_src && CopyInStruct(raw_depth_src, depth_src)) {
            src_ptr = &depth_src;
        }
        tu->PrepareUiDepth(ui_w, ui_h, static_cast<vk::Format>(ui_color_fmt),
                           static_cast<vk::Format>(ui_depth_fmt), src_ptr);
    } catch (...) {
    }
}

static BineGpuVkImage AbiUpscalerRunSmaa(BineUpscalerHandle handle, BineGpuVkImageView view,
                                         int32_t layout, uint32_t width, uint32_t height) {
    try {
        auto* tu = reinterpret_cast<TemporalUpscaler*>(handle);
        if (!tu || !view) return nullptr;
        const vk::Image out =
            tu->RunSmaa(vk::ImageView{reinterpret_cast<VkImageView>(view)},
                        static_cast<vk::ImageLayout>(layout), width, height);
        return reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(out));
    } catch (...) {
        return nullptr;
    }
}

static BineGpuVkImageView AbiUpscalerAcquireUiColorView(BineUpscalerHandle handle,
                                                        uint32_t view_format,
                                                        const uint32_t swizzle_4[4],
                                                        int32_t for_sampled,
                                                        BineGpuVkImage* out_ui_image) {
    try {
        if (out_ui_image) *out_ui_image = nullptr;
        auto* tu = reinterpret_cast<TemporalUpscaler*>(handle);
        if (!tu) return nullptr;
        vk::ComponentMapping mapping{};
        if (swizzle_4) {
            mapping.r = static_cast<vk::ComponentSwizzle>(swizzle_4[0]);
            mapping.g = static_cast<vk::ComponentSwizzle>(swizzle_4[1]);
            mapping.b = static_cast<vk::ComponentSwizzle>(swizzle_4[2]);
            mapping.a = static_cast<vk::ComponentSwizzle>(swizzle_4[3]);
        }
        vk::Image ui_img{};
        const vk::ImageView v = tu->AcquireUiColorView(static_cast<vk::Format>(view_format),
                                                       mapping, for_sampled != 0, ui_img);
        if (out_ui_image) {
            *out_ui_image = reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(ui_img));
        }
        return reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(v));
    } catch (...) {
        return nullptr;
    }
}

static BineGpuVkImageView AbiUpscalerGetUiDepthView(const BineUpscalerOpaque* handle) {
    try {
        const auto* tu = reinterpret_cast<const TemporalUpscaler*>(handle);
        if (!tu) return nullptr;
        return reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(tu->GetUiDepthView()));
    } catch (...) {
        return nullptr;
    }
}

static BineGpuVkImageView AbiUpscalerAcquireDisplayView(BineUpscalerHandle handle,
                                                        uint64_t display_addr,
                                                        uint32_t image_format, uint32_t view_format,
                                                        uint32_t ui_w, uint32_t ui_h,
                                                        int32_t redirect_active) {
    try {
        auto* tu = reinterpret_cast<TemporalUpscaler*>(handle);
        if (!tu) return nullptr;
        const vk::ImageView v = tu->AcquireDisplayView(
            display_addr, static_cast<vk::Format>(image_format),
            static_cast<vk::Format>(view_format), ui_w, ui_h, redirect_active != 0);
        return reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(v));
    } catch (...) {
        return nullptr;
    }
}

static int32_t AbiUpscalerGetDisplayOverride(BineUpscalerHandle handle, uint64_t display_addr,
                                             BineGpuVkImage* out_image, uint32_t* out_format,
                                             uint32_t* out_w, uint32_t* out_h) {
    try {
        auto* tu = reinterpret_cast<TemporalUpscaler*>(handle);
        if (!tu) return 0;
        vk::Image img{};
        vk::Format fmt = vk::Format::eUndefined;
        u32 w = 0, h = 0;
        if (!tu->GetDisplayOverride(display_addr, img, fmt, w, h)) return 0;
        if (out_image) *out_image = reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(img));
        if (out_format) *out_format = static_cast<uint32_t>(fmt);
        if (out_w) *out_w = w;
        if (out_h) *out_h = h;
        return 1;
    } catch (...) {
        return 0;
    }
}

// --- RenderDoc & FrameDumper --------------------------------------------------------------------

static int32_t AbiRenderdocIsAvailable(void) {
    try {
        return Capture::RenderDoc::IsAvailable() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiRenderdocTriggerCapture(void) {
    try {
        Capture::RenderDoc::TriggerCapture();
    } catch (...) {
    }
}

static int32_t AbiRenderdocStartFrameCapture(BineGpuVkInstance vk_instance, void* native_window) {
    try {
        return Capture::RenderDoc::StartFrameCapture(static_cast<VkInstance>(vk_instance),
                                                     native_window)
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiRenderdocEndFrameCapture(BineGpuVkInstance vk_instance, void* native_window) {
    try {
        return Capture::RenderDoc::EndFrameCapture(static_cast<VkInstance>(vk_instance),
                                                   native_window)
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiRenderdocIsCapturing(void) {
    try {
        return Capture::RenderDoc::IsCapturing() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiRenderdocSetCaptureFilePathTemplate(const char* path_template) {
    try {
        Capture::RenderDoc::SetCaptureFilePathTemplate(path_template);
    } catch (...) {
    }
}

static void AbiRenderdocSetCaptureTitle(const char* title) {
    try {
        Capture::RenderDoc::SetCaptureTitle(title);
    } catch (...) {
    }
}

static int32_t AbiDumperPollTriggerFrame(uint64_t gpu_frame_number) {
    try {
        return Capture::FrameDumper::PollTriggerFrame(gpu_frame_number);
    } catch (...) {
        return -1;
    }
}

static void AbiDumperDumpImages(BineVkInstanceHandle instance, const BineUpscaleSyncOps* sync_ops,
                                BineGpuVkCommandBuffer cmdbuf, int32_t frame_index,
                                const BineDumpImageDesc* images, uint32_t image_count) {
    try {
        auto* inst = UnwrapInstance(instance);
        if (!inst || !cmdbuf || !images || image_count == 0) return;
        SyncBridge sync(sync_ops);
        if (!sync.IsValid()) return;
        std::vector<Capture::FrameDumper::DumpItem> items;
        items.reserve(image_count);
        for (uint32_t i = 0; i < image_count; ++i) {
            BineDumpImageDesc d{};
            if (!CopyInStruct(&images[i], d)) continue;
            items.push_back(Capture::FrameDumper::DumpItem{
                .image = vk::Image{reinterpret_cast<VkImage>(d.image)},
                .width = d.width,
                .height = d.height,
                .bytes_per_pixel = d.bytes_per_pixel,
                .name = d.name ? d.name : "image",
                .format_tag = d.format_tag ? d.format_tag : "raw",
                .aspect = d.aspect != 0 ? static_cast<vk::ImageAspectFlagBits>(d.aspect)
                                        : vk::ImageAspectFlagBits::eColor,
            });
        }
        if (!items.empty()) {
            Capture::FrameDumper::DumpImages(
                *inst, sync, vk::CommandBuffer{static_cast<VkCommandBuffer>(cmdbuf)}, frame_index,
                items);
        }
    } catch (...) {
    }
}

static void AbiDumperDumpFinalIfDue(BineVkInstanceHandle instance,
                                    const BineUpscaleSyncOps* sync_ops,
                                    BineGpuVkCommandBuffer cmdbuf, BineGpuVkImage image,
                                    uint32_t width, uint32_t height, uint32_t vk_format,
                                    uint64_t gpu_frame_number) {
    try {
        auto* inst = UnwrapInstance(instance);
        if (!inst || !cmdbuf || !image) return;
        SyncBridge sync(sync_ops);
        if (!sync.IsValid()) return;
        Capture::FrameDumper::DumpFinalFrameIfDue(
            *inst, sync, vk::CommandBuffer{static_cast<VkCommandBuffer>(cmdbuf)},
            vk::Image{reinterpret_cast<VkImage>(image)}, width, height,
            static_cast<vk::Format>(vk_format), gpu_frame_number);
    } catch (...) {
    }
}

// --- ImageDiff, BineCap & BineTrace -------------------------------------------------------------

static void AbiCaptureFreeBuffer(void* buffer) {
    try {
        std::free(buffer);
    } catch (...) {
    }
}

static int32_t AbiImageDiffCompare(const BineImageDiffImageDesc* raw_cand,
                                   const BineImageDiffImageDesc* raw_ref,
                                   BineImageDiffMetrics* out_metrics, char* err_buf,
                                   size_t err_cap) {
    try {
        BineImageDiffImageDesc cand{}, ref{};
        BineImageDiffMetrics local{};
        if (!CopyInStruct(raw_cand, cand) || !CopyInStruct(raw_ref, ref) ||
            !PrepareOutStruct(out_metrics, local)) {
            WriteErr(err_buf, err_cap, "invalid struct header");
            return 0;
        }
        if ((cand.rgba_size > 0 && !cand.rgba) || (ref.rgba_size > 0 && !ref.rgba)) {
            WriteErr(err_buf, err_cap, "null image rgba buffer");
            return 0;
        }
        ImageDiff::Image c_img{cand.width, cand.height,
                               std::vector<uint8_t>(cand.rgba, cand.rgba + cand.rgba_size)};
        ImageDiff::Image r_img{ref.width, ref.height,
                               std::vector<uint8_t>(ref.rgba, ref.rgba + ref.rgba_size)};
        ImageDiff::Metrics m{};
        std::string err;
        if (!ImageDiff::Compare(c_img, r_img, m, &err)) {
            WriteErr(err_buf, err_cap, err);
            return 0;
        }
        local.max_abs_diff = m.max_abs_diff;
        local.differing_pixels = m.differing_pixels;
        local.differing_fraction = m.differing_fraction;
        local.mean_abs_error = m.mean_abs_error;
        local.psnr = m.psnr;
        local.ssim = m.ssim;
        local.delta_e = m.delta_e;
        CommitOutStruct(out_metrics, local);
        return 1;
    } catch (...) {
        WriteErr(err_buf, err_cap, "ImageDiff::Compare exception");
        return 0;
    }
}

static int32_t AbiImageDiffBuildMap(const BineImageDiffImageDesc* raw_cand,
                                    const BineImageDiffImageDesc* raw_ref, uint8_t* out_rgba,
                                    size_t out_cap) {
    try {
        BineImageDiffImageDesc cand{}, ref{};
        if (!out_rgba || !CopyInStruct(raw_cand, cand) || !CopyInStruct(raw_ref, ref)) return 0;
        if ((cand.rgba_size > 0 && !cand.rgba) || (ref.rgba_size > 0 && !ref.rgba)) return 0;
        ImageDiff::Image c_img{cand.width, cand.height,
                               std::vector<uint8_t>(cand.rgba, cand.rgba + cand.rgba_size)};
        ImageDiff::Image r_img{ref.width, ref.height,
                               std::vector<uint8_t>(ref.rgba, ref.rgba + ref.rgba_size)};
        const ImageDiff::Image diff = ImageDiff::DiffMap(c_img, r_img);
        if (!diff.Valid() || out_cap < diff.rgba.size()) return 0;
        std::memcpy(out_rgba, diff.rgba.data(), diff.rgba.size());
        return 1;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiImageDiffLoadFile(const char* path, int32_t file_kind, uint32_t* out_width,
                                    uint32_t* out_height, uint8_t** out_rgba,
                                    uint64_t* out_rgba_size, char* err_buf, size_t err_cap) {
    try {
        if (!path || !out_width || !out_height || !out_rgba || !out_rgba_size) {
            WriteErr(err_buf, err_cap, "null argument");
            return 0;
        }
        ImageDiff::Image img{};
        std::string err;
        bool ok = false;
        if (file_kind == BINE_CAPTURE_IMAGE_PPM) {
            ok = ImageDiff::LoadPpm(path, img, &err);
        } else if (file_kind == BINE_CAPTURE_IMAGE_PAM) {
            ok = ImageDiff::LoadPam(path, img, &err);
        } else {
            ok = ImageDiff::Load(path, img, &err);
        }
        if (!ok) {
            WriteErr(err_buf, err_cap, err);
            return 0;
        }
        if (!AllocOutBytes(img.rgba, out_rgba, out_rgba_size, err_buf, err_cap)) {
            return 0;
        }
        *out_width = img.width;
        *out_height = img.height;
        return 1;
    } catch (...) {
        WriteErr(err_buf, err_cap, "ImageDiff::Load exception");
        return 0;
    }
}

static int32_t AbiImageDiffSaveFile(const char* path, int32_t file_kind,
                                    const BineImageDiffImageDesc* raw_image, char* err_buf,
                                    size_t err_cap) {
    try {
        BineImageDiffImageDesc desc{};
        if (!path || !CopyInStruct(raw_image, desc) || (desc.rgba_size > 0 && !desc.rgba)) {
            WriteErr(err_buf, err_cap, "invalid arguments");
            return 0;
        }
        ImageDiff::Image img{desc.width, desc.height,
                             std::vector<uint8_t>(desc.rgba, desc.rgba + desc.rgba_size)};
        std::string err;
        const bool ok = (file_kind == BINE_CAPTURE_IMAGE_PPM)
                            ? ImageDiff::SavePpm(path, img, &err)
                            : ImageDiff::SavePam(path, img, &err);
        if (!ok) WriteErr(err_buf, err_cap, err);
        return ok ? 1 : 0;
    } catch (...) {
        WriteErr(err_buf, err_cap, "ImageDiff::Save exception");
        return 0;
    }
}

static const char* AbiBinecapStageName(uint8_t stage) {
    try {
        return BineCap::StageName(static_cast<BineCap::Stage>(stage));
    } catch (...) {
        return "unknown";
    }
}

static int32_t AbiBinecapParseStage(const char* text, size_t text_len, uint8_t* out_stage) {
    try {
        if (!text || !out_stage) return 0;
        BineCap::Stage st{};
        if (!BineCap::ParseStage(std::string_view{text, text_len}, st)) return 0;
        *out_stage = static_cast<uint8_t>(st);
        return 1;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiBinecapReadHeader(const uint8_t* data, size_t data_size,
                                    BineCapHeaderDesc* out_hdr, char* err_buf, size_t err_cap) {
    try {
        BineCapHeaderDesc local{};
        if (!data || !PrepareOutStruct(out_hdr, local)) {
            WriteErr(err_buf, err_cap, "invalid arguments");
            return 0;
        }
        BineCap::Header h{};
        std::string err;
        if (!BineCap::ReadHeader(std::span<const uint8_t>(data, data_size), h, &err)) {
            WriteErr(err_buf, err_cap, err);
            return 0;
        }
        local.version = h.version;
        local.record_count = h.record_count;
        local.payload_size = h.payload_size;
        local.payload_hash = h.payload_hash;
        CommitOutStruct(out_hdr, local);
        return 1;
    } catch (...) {
        WriteErr(err_buf, err_cap, "BineCap::ReadHeader exception");
        return 0;
    }
}

static int32_t AbiBinecapSerialize(const BineCapRecordDesc* records, uint32_t record_count,
                                   uint8_t** out_bytes, uint64_t* out_size, char* err_buf,
                                   size_t err_cap) {
    try {
        if (record_count > 0 && !records) {
            WriteErr(err_buf, err_cap, "null records pointer");
            return 0;
        }
        BineCap::File f{};
        f.records.resize(record_count);
        for (uint32_t i = 0; i < record_count; ++i) {
            if (!ConvertAbiToCapRecord(records[i], f.records[i])) {
                WriteErr(err_buf, err_cap, "invalid BineCapRecordDesc");
                return 0;
            }
        }
        std::vector<uint8_t> bytes;
        std::string err;
        if (!BineCap::Serialize(f, bytes, &err)) {
            WriteErr(err_buf, err_cap, err);
            return 0;
        }
        return AllocOutBytes(bytes, out_bytes, out_size, err_buf, err_cap) ? 1 : 0;
    } catch (...) {
        WriteErr(err_buf, err_cap, "BineCap::Serialize exception");
        return 0;
    }
}

static int32_t AbiBinecapSave(const char* path, const BineCapRecordDesc* records,
                              uint32_t record_count, char* err_buf, size_t err_cap) {
    try {
        if (!path || (record_count > 0 && !records)) {
            WriteErr(err_buf, err_cap, "invalid arguments");
            return 0;
        }
        BineCap::File f{};
        f.records.resize(record_count);
        for (uint32_t i = 0; i < record_count; ++i) {
            if (!ConvertAbiToCapRecord(records[i], f.records[i])) {
                WriteErr(err_buf, err_cap, "invalid BineCapRecordDesc");
                return 0;
            }
        }
        std::string err;
        if (!BineCap::Save(path, f, &err)) {
            WriteErr(err_buf, err_cap, err);
            return 0;
        }
        return 1;
    } catch (...) {
        WriteErr(err_buf, err_cap, "BineCap::Save exception");
        return 0;
    }
}

static BineCapDecodedHandle AbiBinecapDeserialize(const uint8_t* data, size_t data_size,
                                                  char* err_buf, size_t err_cap) {
    try {
        if (!data && data_size > 0) {
            WriteErr(err_buf, err_cap, "null data pointer");
            return nullptr;
        }
        auto box = std::make_unique<BineCapDecodedBox>();
        std::string err;
        if (!BineCap::Deserialize(std::span<const uint8_t>(data, data_size), box->file, &err)) {
            WriteErr(err_buf, err_cap, err);
            return nullptr;
        }
        box->BuildViews();
        return reinterpret_cast<BineCapDecodedHandle>(box.release());
    } catch (...) {
        WriteErr(err_buf, err_cap, "BineCap::Deserialize exception");
        return nullptr;
    }
}

static BineCapDecodedHandle AbiBinecapLoad(const char* path, char* err_buf, size_t err_cap) {
    try {
        if (!path) {
            WriteErr(err_buf, err_cap, "null path");
            return nullptr;
        }
        auto box = std::make_unique<BineCapDecodedBox>();
        std::string err;
        if (!BineCap::Load(path, box->file, &err)) {
            WriteErr(err_buf, err_cap, err);
            return nullptr;
        }
        box->BuildViews();
        return reinterpret_cast<BineCapDecodedHandle>(box.release());
    } catch (...) {
        WriteErr(err_buf, err_cap, "BineCap::Load exception");
        return nullptr;
    }
}

static uint32_t AbiBinecapDecodedCount(const BineCapDecodedOpaque* decoded) {
    try {
        const auto* box = reinterpret_cast<const BineCapDecodedBox*>(decoded);
        return box ? static_cast<uint32_t>(box->file.records.size()) : 0u;
    } catch (...) {
        return 0u;
    }
}

static int32_t AbiBinecapDecodedGetRecord(const BineCapDecodedOpaque* decoded, uint32_t index,
                                          BineCapRecordDesc* out_record) {
    try {
        const auto* box = reinterpret_cast<const BineCapDecodedBox*>(decoded);
        BineCapRecordDesc local{};
        if (!box || index >= box->file.records.size() || !PrepareOutStruct(out_record, local)) {
            return 0;
        }
        box->FillRecordDesc(index, local);
        CommitOutStruct(out_record, local);
        return 1;
    } catch (...) {
        return 0;
    }
}

static void AbiBinecapDecodedDestroy(BineCapDecodedHandle decoded) {
    try {
        delete reinterpret_cast<BineCapDecodedBox*>(decoded);
    } catch (...) {
    }
}

static uint64_t AbiBtracePixelHash(const uint8_t* rgba, size_t byte_size) {
    try {
        if (!rgba && byte_size > 0) return 0u;
        return BineTrace::PixelHash(std::span<const uint8_t>(rgba, byte_size));
    } catch (...) {
        return 0u;
    }
}

static int32_t AbiBtraceReadHeader(const uint8_t* data, size_t data_size,
                                   BineTraceHeaderDesc* out_hdr, char* err_buf, size_t err_cap) {
    try {
        BineTraceHeaderDesc local{};
        if (!data || !PrepareOutStruct(out_hdr, local)) {
            WriteErr(err_buf, err_cap, "invalid arguments");
            return 0;
        }
        BineTrace::Header h{};
        std::string err;
        if (!BineTrace::ReadHeader(std::span<const uint8_t>(data, data_size), h, &err)) {
            WriteErr(err_buf, err_cap, err);
            return 0;
        }
        local.version = h.version;
        local.section_count = h.section_count;
        local.payload_size = h.payload_size;
        local.payload_hash = h.payload_hash;
        CommitOutStruct(out_hdr, local);
        return 1;
    } catch (...) {
        WriteErr(err_buf, err_cap, "BineTrace::ReadHeader exception");
        return 0;
    }
}

static int32_t AbiBtraceSerialize(const BineTraceFileDesc* file_desc, uint8_t** out_bytes,
                                  uint64_t* out_size, char* err_buf, size_t err_cap) {
    try {
        BineTrace::File f{};
        if (!ConvertAbiToTraceFile(file_desc, f)) {
            WriteErr(err_buf, err_cap, "invalid BineTraceFileDesc");
            return 0;
        }
        std::vector<uint8_t> bytes;
        std::string err;
        if (!BineTrace::Serialize(f, bytes, &err)) {
            WriteErr(err_buf, err_cap, err);
            return 0;
        }
        return AllocOutBytes(bytes, out_bytes, out_size, err_buf, err_cap) ? 1 : 0;
    } catch (...) {
        WriteErr(err_buf, err_cap, "BineTrace::Serialize exception");
        return 0;
    }
}

static int32_t AbiBtraceSave(const char* path, const BineTraceFileDesc* file_desc, char* err_buf,
                             size_t err_cap) {
    try {
        if (!path) {
            WriteErr(err_buf, err_cap, "null path");
            return 0;
        }
        BineTrace::File f{};
        if (!ConvertAbiToTraceFile(file_desc, f)) {
            WriteErr(err_buf, err_cap, "invalid BineTraceFileDesc");
            return 0;
        }
        std::string err;
        if (!BineTrace::Save(path, f, &err)) {
            WriteErr(err_buf, err_cap, err);
            return 0;
        }
        return 1;
    } catch (...) {
        WriteErr(err_buf, err_cap, "BineTrace::Save exception");
        return 0;
    }
}

static BineTraceDecodedHandle AbiBtraceDeserialize(const uint8_t* data, size_t data_size,
                                                   char* err_buf, size_t err_cap) {
    try {
        if (!data && data_size > 0) {
            WriteErr(err_buf, err_cap, "null data pointer");
            return nullptr;
        }
        auto box = std::make_unique<BineTraceDecodedBox>();
        std::string err;
        if (!BineTrace::Deserialize(std::span<const uint8_t>(data, data_size), box->file, &err)) {
            WriteErr(err_buf, err_cap, err);
            return nullptr;
        }
        box->BuildViews();
        return reinterpret_cast<BineTraceDecodedHandle>(box.release());
    } catch (...) {
        WriteErr(err_buf, err_cap, "BineTrace::Deserialize exception");
        return nullptr;
    }
}

static BineTraceDecodedHandle AbiBtraceLoad(const char* path, char* err_buf, size_t err_cap) {
    try {
        if (!path) {
            WriteErr(err_buf, err_cap, "null path");
            return nullptr;
        }
        auto box = std::make_unique<BineTraceDecodedBox>();
        std::string err;
        if (!BineTrace::Load(path, box->file, &err)) {
            WriteErr(err_buf, err_cap, err);
            return nullptr;
        }
        box->BuildViews();
        return reinterpret_cast<BineTraceDecodedHandle>(box.release());
    } catch (...) {
        WriteErr(err_buf, err_cap, "BineTrace::Load exception");
        return nullptr;
    }
}

static int32_t AbiBtraceDecodedGetView(const BineTraceDecodedOpaque* decoded,
                                       BineTraceFileDesc* out_desc) {
    try {
        const auto* box = reinterpret_cast<const BineTraceDecodedBox*>(decoded);
        BineTraceFileDesc local{};
        if (!box || !PrepareOutStruct(out_desc, local)) return 0;
        local.environment = box->file.environment.has_value() ? &box->env_view : nullptr;
        local.frame = box->file.frame.has_value() ? &box->frame_view : nullptr;
        local.shader_record_count = static_cast<uint32_t>(box->shader_record_views.size());
        local.shader_records =
            box->shader_record_views.empty() ? nullptr : box->shader_record_views.data();
        local.image_count = static_cast<uint32_t>(box->image_views.size());
        local.images = box->image_views.empty() ? nullptr : box->image_views.data();
        CommitOutStruct(out_desc, local);
        return 1;
    } catch (...) {
        return 0;
    }
}

static void AbiBtraceDecodedDestroy(BineTraceDecodedHandle decoded) {
    try {
        delete reinterpret_cast<BineTraceDecodedBox*>(decoded);
    } catch (...) {
    }
}

static const BineGpuUpscaleApi kGpuUpscaleApi = {
    sizeof(BineGpuUpscaleApi),
    BINE_GPU_UPSCALE_ABI_VERSION,
    /* DLSS */
    &AbiDlssQualityForScale,
    &AbiDlssIsLoaded,
    &AbiDlssIsAvailable,
    &AbiDlssFrameGenMaxCount,
    &AbiDlssGetProblem,
    &AbiDlssGetFrameGenProblem,
    &AbiDlssQueryInstanceExtensions,
    &AbiDlssQueryDeviceExtensions,
    &AbiDlssInitialize,
    &AbiDlssDisable,
    &AbiDlssShutdown,
    &AbiDlssHasFeature,
    &AbiDlssCreateFeature,
    &AbiDlssEvaluate,
    &AbiDlssReleaseFeature,
    &AbiDlssHasFrameGen,
    &AbiDlssCreateFrameGen,
    &AbiDlssEvaluateFrameGen,
    &AbiDlssReleaseFrameGen,
    /* FSR 4.1.1 */
    &AbiFsr411AvailableModels,
    &AbiFsr411Create,
    &AbiFsr411Destroy,
    &AbiFsr411Build,
    &AbiFsr411Matches,
    &AbiFsr411Record,
    &AbiFsr411GetError,
    &AbiFsr411Describe,
    &AbiFsr411ModelName,
    &AbiFsr411MlsrOutputView,
    /* FSR 4 / FSR AMD / FG AMD */
    &AbiFsr4Create,
    &AbiFsr4Destroy,
    &AbiFsr4Prepare,
    &AbiFsr4Record,
    &AbiFsr4Reset,
    &AbiFsr4GetProblem,
    &AbiFsr4IsFatal,
    &AbiFsr4IsAmdAvailable,
    &AbiFsr4MlsrOutputView,
    &AbiFsr4GetStatus,
    &AbiFsrAmdCreate,
    &AbiFsrAmdDestroy,
    &AbiFsrAmdAvailable,
    &AbiFsrAmdPrepare,
    &AbiFsrAmdRecord,
    &AbiFsrAmdReset,
    &AbiFgAmdCreate,
    &AbiFgAmdDestroy,
    &AbiFgAmdAvailable,
    &AbiFgAmdReady,
    &AbiFgAmdEnsure,
    &AbiFgAmdRelease,
    &AbiFgAmdRecord,
    /* FfxShaders & FgProfile */
    &AbiFfxShadersInstall,
    &AbiFgProfileEnabled,
    &AbiFgProfileBegin,
    &AbiFgProfileEnd,
    /* SMAA & VBAO */
    &AbiSmaaCreate,
    &AbiSmaaDestroy,
    &AbiSmaaRecord,
    &AbiSmaaGetOutput,
    &AbiVbaoCreate,
    &AbiVbaoDestroy,
    &AbiVbaoRecordAoPass,
    &AbiVbaoRecordDebugView,
    /* Hints, V2Camera & CameraMotion */
    &AbiHintsEnabled,
    &AbiHintsSmartMipBias,
    &AbiHintsClassifySceneDraw,
    &AbiHintsNoteDraw,
    &AbiHintsNoteSampler,
    &AbiV2CameraGetMode,
    &AbiV2CameraBytes,
    &AbiV2CameraFromViewAndProj,
    &AbiV2CameraFromViewProj,
    &AbiV2CameraMaxReprojectionError,
    &AbiV2CameraSetWorld,
    &AbiV2CameraClearWorld,
    &AbiV2CameraGetWorld,
    &AbiCameraMotionCreate,
    &AbiCameraMotionDestroy,
    &AbiCameraMotionDebugOverlayEnabled,
    &AbiCameraMotionEnabled,
    &AbiCameraMotionRecord,
    &AbiCameraMotionRecordOverlay,
    /* ObjectMotion */
    &AbiObjectMotionCreate,
    &AbiObjectMotionDestroy,
    &AbiObjectMotionEnabled,
    &AbiObjectMotionTracing,
    &AbiObjectMotionOnFrameStart,
    &AbiObjectMotionInvalidateHistory,
    &AbiObjectMotionPrepareDraw,
    &AbiObjectMotionPrepareInstancedDraw,
    &AbiObjectMotionMoving,
    &AbiObjectMotionAcquireAttachment,
    &AbiObjectMotionRestoreClear,
    &AbiObjectMotionPrepareRead,
    &AbiObjectMotionGetView,
    &AbiObjectMotionGetImage,
    /* SceneTargets */
    &AbiSceneTargetsCreate,
    &AbiSceneTargetsDestroy,
    &AbiSceneTargetsDepthProxies,
    &AbiSceneTargetsIsBlittable,
    &AbiSceneTargetsIsShaderResampled,
    &AbiSceneTargetsSetNative,
    &AbiSceneTargetsSetSize,
    &AbiSceneTargetsGetState,
    &AbiSceneTargetsTracks,
    &AbiSceneTargetsProxyCurrent,
    &AbiSceneTargetsIsDirty,
    &AbiSceneTargetsAttachment,
    &AbiSceneTargetsRead,
    &AbiSceneTargetsSampleProxy,
    &AbiSceneTargetsPrepareSample,
    &AbiSceneTargetsRecordCopy,
    &AbiSceneTargetsNoteNativeWrite,
    &AbiSceneTargetsBeginClear,
    &AbiSceneTargetsEndClear,
    &AbiSceneTargetsCopyProxy,
    &AbiSceneTargetsListTrackedUids,
    &AbiSceneTargetsEvictUids,
    /* FrameGeneration */
    &AbiFrameGenCreate,
    &AbiFrameGenDestroy,
    &AbiFrameGenWanted,
    &AbiFrameGenProvider,
    &AbiFrameGenWantedCount,
    &AbiFrameGenIsAsync,
    &AbiFrameGenSyncSettings,
    &AbiFrameGenCaptureScene,
    &AbiFrameGenCaptureHudless,
    &AbiFrameGenInterpolate,
    &AbiFrameGenTakeOutputs,
    &AbiFrameGenNoteDisplayLut,
    &AbiFrameGenApplyDisplayLut,
    &AbiFrameGenRecordDisplayLut,
    &AbiFrameGenReleaseOutput,
    /* TemporalUpscaler */
    &AbiUpscalerCreate,
    &AbiUpscalerDestroy,
    &AbiUpscalerSyncParams,
    &AbiUpscalerNoteReset,
    &AbiUpscalerHasFailed,
    &AbiUpscalerConsumeDispatchFailed,
    &AbiUpscalerDepthBlitSupported,
    &AbiUpscalerIsAmdAvailable,
    &AbiUpscalerGetStatus,
    &AbiUpscalerCachedView,
    &AbiUpscalerRecordOpaqueSnapshot,
    &AbiUpscalerRecordSceneComposite,
    &AbiUpscalerRunHdr,
    &AbiUpscalerRunScaled,
    &AbiUpscalerRunUiOnly,
    &AbiUpscalerPrepareUiDepth,
    &AbiUpscalerRunSmaa,
    &AbiUpscalerAcquireUiColorView,
    &AbiUpscalerGetUiDepthView,
    &AbiUpscalerAcquireDisplayView,
    &AbiUpscalerGetDisplayOverride,
    /* RenderDoc, FrameDumper, ImageDiff, BineCap & BineTrace */
    &AbiRenderdocIsAvailable,
    &AbiRenderdocTriggerCapture,
    &AbiRenderdocStartFrameCapture,
    &AbiRenderdocEndFrameCapture,
    &AbiRenderdocIsCapturing,
    &AbiRenderdocSetCaptureFilePathTemplate,
    &AbiRenderdocSetCaptureTitle,
    &AbiDumperPollTriggerFrame,
    &AbiDumperDumpImages,
    &AbiDumperDumpFinalIfDue,
    &AbiCaptureFreeBuffer,
    &AbiImageDiffCompare,
    &AbiImageDiffBuildMap,
    &AbiImageDiffLoadFile,
    &AbiImageDiffSaveFile,
    &AbiBinecapStageName,
    &AbiBinecapParseStage,
    &AbiBinecapReadHeader,
    &AbiBinecapSerialize,
    &AbiBinecapSave,
    &AbiBinecapDeserialize,
    &AbiBinecapLoad,
    &AbiBinecapDecodedCount,
    &AbiBinecapDecodedGetRecord,
    &AbiBinecapDecodedDestroy,
    &AbiBtracePixelHash,
    &AbiBtraceReadHeader,
    &AbiBtraceSerialize,
    &AbiBtraceSave,
    &AbiBtraceDeserialize,
    &AbiBtraceLoad,
    &AbiBtraceDecodedGetView,
    &AbiBtraceDecodedDestroy,
};

BINE_API_EXPORT const BineGpuUpscaleApi* bine_gpu_upscale_get_api(void) {
    return &kGpuUpscaleApi;
}

} // extern "C"
