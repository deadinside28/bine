// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "vulkan/instance.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <tuple>
#if defined(__GLIBC__)
#include <execinfo.h>
#endif

#include <fmt/ranges.h>
#include <vk_mem_alloc.h>

#include "capture/frame_dumper.h"
#include "vulkan/nv_emulation.h"
#include "vulkan/vk_assert.h"

namespace BineCore::Vulkan {

namespace {

constexpr u32 kDefaultBindlessImageCapacityTotal = 10112u;
constexpr u32 kDefaultBindlessSamplerCapacity = 1024u;
constexpr u32 kDefaultBindlessMinPushConstants = 256u;

constexpr std::array<std::string_view, 8> NvidiaMissingExtensions = {
    VK_AMD_SHADER_EXPLICIT_VERTEX_PARAMETER_EXTENSION_NAME,
    VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME,
    VK_AMD_SHADER_IMAGE_LOAD_STORE_LOD_EXTENSION_NAME,
    VK_AMD_GCN_SHADER_EXTENSION_NAME,
    VK_AMD_SHADER_TRINARY_MINMAX_EXTENSION_NAME,
    VK_AMD_MIXED_ATTACHMENT_SAMPLES_EXTENSION_NAME,
    VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME,
    VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME,
};

vk::FormatFeatureFlags2 NvidiaMissingFeatures(vk::Format format) {
    using F = vk::FormatFeatureFlagBits2;
    const vk::FormatFeatureFlags2 storage =
        F::eStorageImage | F::eStorageReadWithoutFormat | F::eStorageWriteWithoutFormat;
    const vk::FormatFeatureFlags2 copy = F::eTransferSrc | F::eTransferDst;
    switch (format) {
    case vk::Format::eR8Srgb:
        return F::eColorAttachment;
    case vk::Format::eR8G8Srgb:
        return F::eSampledImage | F::eColorAttachment | copy;
    case vk::Format::eA2B10G10R10SnormPack32:
    case vk::Format::eA2B10G10R10SintPack32:
        return F::eSampledImage | storage | F::eColorAttachment | copy;
    case vk::Format::eR32G32B32Uint:
    case vk::Format::eR32G32B32Sint:
    case vk::Format::eR32G32B32Sfloat:
        return F::eSampledImage | copy;
    case vk::Format::eR5G6B5UnormPack16:
    case vk::Format::eA1R5G5B5UnormPack16:
        return storage;
    case vk::Format::eR5G5B5A1UnormPack16:
    case vk::Format::eB4G4R4A4UnormPack16:
        return storage | F::eColorAttachment;
    case vk::Format::eD16UnormS8Uint:
        return F::eDepthStencilAttachment;
    default:
        return {};
    }
}

u64 LargestDeviceLocalHeap(const vk::PhysicalDeviceMemoryProperties& memory) {
    u64 largest = 0;
    for (u32 i = 0; i < memory.memoryHeapCount; ++i) {
        if (memory.memoryHeaps[i].flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
            largest = std::max<u64>(largest, memory.memoryHeaps[i].size);
        }
    }
    return largest;
}

std::tuple<bool, bool, bool, u64> Rank(vk::PhysicalDevice dev, u32 target_api_version) {
    const auto props = dev.getProperties();
    return {props.apiVersion >= target_api_version,
            props.deviceType == vk::PhysicalDeviceType::eDiscreteGpu,
            props.deviceType != vk::PhysicalDeviceType::eCpu,
            LargestDeviceLocalHeap(dev.getMemoryProperties())};
}

std::string VersionString(u32 version) {
    return fmt::format("{}.{}.{}", VK_VERSION_MAJOR(version), VK_VERSION_MINOR(version),
                       VK_VERSION_PATCH(version));
}

std::string DriverVersionString(vk::DriverId driver, u32 version) {
    if (driver == vk::DriverId::eNvidiaProprietary) {
        return fmt::format("{}.{}.{}.{}", version >> 22, (version >> 14) & 0xff,
                           (version >> 6) & 0xff, version & 0x3f);
    }
    if (driver == vk::DriverId::eIntelProprietaryWindows) {
        return fmt::format("{}.{}", version >> 14, version & 0x3fff);
    }
    return VersionString(version);
}

template <typename T>
void Link(void**& tail, T& feats) {
    *tail = &feats;
    tail = &feats.pNext;
}

std::atomic<const Instance*> g_stats_instance{nullptr};

[[nodiscard]] bool ResolveTriState(int32_t tri, const BineEnvOps* ops, const char* env_name,
                                   bool default_val) {
    if (tri == BINE_VK_TRISTATE_ON) {
        return true;
    }
    if (tri == BINE_VK_TRISTATE_OFF) {
        return false;
    }
    const char* val = bine_env_get(ops, env_name);
    if (val == nullptr || *val == '\0') {
        return default_val;
    }
    if (default_val) {
        return val[0] != '0';
    }
    return val[0] == '1';
}

} // namespace

Instance::Instance(const BineVkInstanceConfig& config)
    : config_{config},
      owns_handles_{true} {
    CopyConfigPointers();
    instance = CreateInstance(config_, &get_instance_proc_addr_);
    raw_instance_ = *instance;
    validation_enabled = config_.enable_validation != 0u;
    if (validation_enabled) {
        debug_callback = CreateDebugCallback(raw_instance_, config_.log_sink);
    }
    ParseWaveOverrides();
    const u32 target_api =
        config_.target_api_version != 0u ? config_.target_api_version : TargetVulkanApiVersion;
    PickPhysicalDevice(config_.device_index);
    ReadProperties();
    BINE_VK_ASSERT_MSG(properties.apiVersion >= target_api,
                       "the GPU supports Vulkan {}.{}; {} needs {}.{}",
                       VK_VERSION_MAJOR(properties.apiVersion),
                       VK_VERSION_MINOR(properties.apiVersion),
                       config_.app_name ? config_.app_name : "bine",
                       VK_VERSION_MAJOR(target_api), VK_VERSION_MINOR(target_api));
    CreateDevice();
    raw_device_ = *device;
    get_device_proc_addr_ = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
    CreateAllocator();
    ComputeMemoryBudget();
    ReadFormats();
}

Instance::Instance(ExternalWrapTag, const BineVkExternalDeviceDesc& desc,
                   const BineVkInstanceConfig* optional_config)
    : owns_handles_{false},
      get_instance_proc_addr_{desc.get_instance_proc_addr},
      get_device_proc_addr_{desc.get_device_proc_addr},
      raw_instance_{static_cast<VkInstance>(desc.instance)},
      physical_device{static_cast<VkPhysicalDevice>(desc.physical_device)},
      raw_device_{static_cast<VkDevice>(desc.device)},
      allocator{static_cast<VmaAllocator>(desc.allocator)},
      graphics_queue{static_cast<VkQueue>(desc.graphics_queue)},
      graphics_family{desc.graphics_queue_family} {
    if (optional_config != nullptr) {
        config_ = *optional_config;
    } else {
        bine_vk_instance_config_init(&config_);
    }
    CopyConfigPointers();
    validation_enabled = config_.enable_validation != 0u;

    if (get_instance_proc_addr_ != nullptr && raw_instance_ && raw_device_ &&
        get_device_proc_addr_ != nullptr) {
        VULKAN_HPP_DEFAULT_DISPATCHER.init(static_cast<VkInstance>(raw_instance_),
                                           get_instance_proc_addr_,
                                           static_cast<VkDevice>(raw_device_),
                                           get_device_proc_addr_);
    } else if (get_instance_proc_addr_ != nullptr) {
        VULKAN_HPP_DEFAULT_DISPATCHER.init(get_instance_proc_addr_);
        if (raw_instance_) {
            VULKAN_HPP_DEFAULT_DISPATCHER.init(raw_instance_);
        }
        if (raw_device_) {
            VULKAN_HPP_DEFAULT_DISPATCHER.init(raw_device_);
        }
    }

    const auto nv_mode = NvEmulation::EvaluateMode(config_.env_ops, config_.nv_limits_mode);
    emulates_nv_limits = (nv_mode != NvEmulation::LimitsMode::Off);
    nv_barycentrics_kept_ = (nv_mode == NvEmulation::LimitsMode::Turing);
    ResolveImitateAndVramConfig();

    const u32 native_sub = desc.subgroup_size != 0u ? desc.subgroup_size : 64u;
    vk11_props.subgroupSize = native_sub;
    vk13_features.subgroupSizeControl = VK_TRUE;
    vk13_props.minSubgroupSize = 32u;
    vk13_props.maxSubgroupSize = 64u;
    vk13_props.requiredSubgroupSizeStages =
        vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute;
    subgroup_size = emulates_nv_limits ? 32u : native_sub;

    properties.apiVersion =
        config_.target_api_version != 0u ? config_.target_api_version : TargetVulkanApiVersion;
    properties.vendorID = imitate_nvidia_ ? 0x10DEu : 0x1002u;
    driver_id = imitate_nvidia_ ? vk::DriverId::eNvidiaProprietary : vk::DriverId::eMesaRadv;
    properties.limits.nonCoherentAtomSize =
        desc.non_coherent_atom_size != 0u ? desc.non_coherent_atom_size : 64u;
    properties.limits.minStorageBufferOffsetAlignment = imitate_nvidia_ ? 16u : 4u;
    properties.limits.minUniformBufferOffsetAlignment = imitate_nvidia_ ? 64u : 16u;
    properties.limits.maxPushConstantsSize = 256u;
    properties.limits.maxSamplerAllocationCount = 4096u;
    std::snprintf(properties.deviceName.data(), properties.deviceName.size(), "%s",
                  config_.app_name ? config_.app_name : "BineWrappedDevice");

    if (config_.unified_memory_override != BINE_VK_TRISTATE_AUTO) {
        is_integrated_ = (config_.unified_memory_override == BINE_VK_TRISTATE_ON);
    } else {
        const char* u_env = bine_env_get(config_.env_ops, "BB_UNIFIED_MEMORY");
        is_integrated_ = (u_env && *u_env) ? (u_env[0] == '1') : false;
    }
    if (config_.on_device_integrated != nullptr) {
        config_.on_device_integrated(config_.user_data, is_integrated_ ? 1 : 0);
    }
    total_memory_budget = vram_limit_bytes_ != 0ull ? vram_limit_bytes_ : (4ull << 30);
    ParseWaveOverrides();
}

std::unique_ptr<Instance> Instance::WrapExternal(const BineVkExternalDeviceDesc& desc,
                                                 const BineVkInstanceConfig* optional_config) {
    return std::unique_ptr<Instance>(new Instance(ExternalWrapTag{}, desc, optional_config));
}

Instance::~Instance() {
    const Instance* expected = this;
    g_stats_instance.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel);
    if (allocator != nullptr) {
        Capture::FrameDumper::ReleaseAllocatorPool(allocator);
    }
    if (owns_handles_ && allocator != nullptr) {
        vmaDestroyAllocator(allocator);
        allocator = nullptr;
    }
}

void Instance::ParseWaveOverrides() {
    forced_waves_.clear();
    forced_compute_wave64_hashes_.clear();

    const char* wave_spec = config_.wave_override_spec != nullptr
                                ? config_.wave_override_spec
                                : bine_env_get(config_.env_ops, "BB_V2_WAVE");
    if (wave_spec != nullptr && wave_spec[0] != '\0') {
        std::string_view rest{wave_spec};
        while (!rest.empty()) {
            const size_t comma = rest.find(',');
            std::string_view item = rest.substr(0, comma);
            rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
            const size_t equals = item.find('=');
            const std::string_view name =
                equals == std::string_view::npos ? std::string_view{"*"} : item.substr(0, equals);
            const std::string_view number =
                equals == std::string_view::npos ? item : item.substr(equals + 1);
            const std::string text{number};
            char* end = nullptr;
            const u32 size = u32(std::strtoul(text.c_str(), &end, 10));
            if (end == text.c_str() || *end != '\0' || (size != 32 && size != 64)) {
                std::printf("GPU: BB_V2_WAVE: ignoring '%s' (expected 32 or 64)\n",
                            std::string(item).c_str());
                continue;
            }
            const auto add = [this, size](vk::ShaderStageFlagBits forced_stage) {
                forced_waves_.push_back({forced_stage, size});
            };
            if (name == "*") {
                for (const vk::ShaderStageFlagBits forced_stage :
                     {vk::ShaderStageFlagBits::eVertex,
                      vk::ShaderStageFlagBits::eTessellationControl,
                      vk::ShaderStageFlagBits::eTessellationEvaluation,
                      vk::ShaderStageFlagBits::eGeometry,
                      vk::ShaderStageFlagBits::eFragment,
                      vk::ShaderStageFlagBits::eCompute}) {
                    add(forced_stage);
                }
            } else if (name == "vertex") {
                add(vk::ShaderStageFlagBits::eVertex);
            } else if (name == "tess_control" || name == "tcs") {
                add(vk::ShaderStageFlagBits::eTessellationControl);
            } else if (name == "tess_eval" || name == "tes") {
                add(vk::ShaderStageFlagBits::eTessellationEvaluation);
            } else if (name == "geometry" || name == "gs") {
                add(vk::ShaderStageFlagBits::eGeometry);
            } else if (name == "fragment" || name == "fs") {
                add(vk::ShaderStageFlagBits::eFragment);
            } else if (name == "compute" || name == "cs") {
                add(vk::ShaderStageFlagBits::eCompute);
            }
        }
        if (!forced_waves_.empty()) {
            std::printf("GPU: BB_V2_WAVE=%s (diagnostic) forces the subgroup size of the stages "
                        "whose driver accepts it\n",
                        wave_spec);
        }
    }

    const char* w64_spec = config_.compute_wave64_hashes != nullptr
                               ? config_.compute_wave64_hashes
                               : bine_env_get(config_.env_ops, "BB_V2_WAVE64_COMPUTE");
    if (w64_spec != nullptr && w64_spec[0] != '\0') {
        std::string_view rest{w64_spec};
        while (!rest.empty()) {
            const size_t comma = rest.find(',');
            std::string_view item = rest.substr(0, comma);
            rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
            if (item.starts_with("0x") || item.starts_with("0X")) {
                item.remove_prefix(2);
            }
            const std::string text{item};
            char* end = nullptr;
            const unsigned long long hash = std::strtoull(text.c_str(), &end, 16);
            if (end == text.c_str() || *end != '\0') {
                std::printf("GPU: BB_V2_WAVE64_COMPUTE: ignoring '%s' (expected a hex hash)\n",
                            std::string(item).c_str());
                continue;
            }
            forced_compute_wave64_hashes_.push_back(u64(hash));
        }
        if (!forced_compute_wave64_hashes_.empty()) {
            std::printf(
                "GPU: BB_V2_WAVE64_COMPUTE=%s (diagnostic) forces a 64-lane subgroup for %zu "
                "compute program(s)\n",
                w64_spec, forced_compute_wave64_hashes_.size());
        }
    }
}

void Instance::ResolveImitateAndVramConfig() {
    imitate_nvidia_ = emulates_nv_limits ||
                      ResolveTriState(config_.imitate_nvidia, config_.env_ops, "BB_IMITATE_NVIDIA",
                                      false);
    if (imitate_nvidia_) {
        static std::atomic<bool> logged_imitate{false};
#ifndef _WIN32
        setenv("BB_GUEST_UNCACHED", "1", 0);
        setenv("BB_VRAM_LIMIT_MB", "5600", 0);
        setenv("BB_BREADCRUMB_READS", "1", 0);
#endif
        if (!logged_imitate.exchange(true)) {
            std::printf("GPU: imitating NVIDIA (GTX 1060, Pascal): driver ID, extensions, "
                        "alignments, formats; guest memory uncached for the GPU "
                        "(BB_IMITATE_NVIDIA)\n");
        }
    }

    if (config_.vram_limit_bytes != 0ull) {
        vram_limit_bytes_ = config_.vram_limit_bytes;
    } else {
        const s64 mib = bine_env_int(config_.env_ops, "BB_VRAM_LIMIT_MB", 0ll);
        if (mib > 0) {
            static std::atomic<bool> logged_vram{false};
            if (!logged_vram.exchange(true)) {
                std::printf("GPU: VRAM budget limited to %lld MiB (BB_VRAM_LIMIT_MB)\n",
                            static_cast<long long>(mib));
            }
            vram_limit_bytes_ = static_cast<u64>(mib) << 20;
        }
    }
}

void Instance::PickPhysicalDevice(s32 device_index) {
    const auto devices = Check<"enumerate GPUs">(raw_instance_.enumeratePhysicalDevices(),
                                                 config_.on_device_lost, config_.user_data);
    BINE_VK_ASSERT_MSG(!devices.empty(), "no GPU with Vulkan found");

    const char* drivers = std::getenv("VK_DRIVER_FILES");
    if (drivers && std::strstr(drivers, "/vulkan/nvidia/") &&
        std::ranges::none_of(devices, [](vk::PhysicalDevice dev) {
            return dev.getProperties().vendorID == 0x10de;
        })) {
        std::printf("GPU: WARNING: the host's NVIDIA Vulkan driver did not load, another GPU is "
                    "used (see the loader's errors above; --vulkan-info lists the NVIDIA "
                    "libraries it could not find)\n");
    }
    if (device_index >= 0) {
        BINE_VK_ASSERT_MSG(u32(device_index) < devices.size(), "GPU {} asked for; there are {}",
                           device_index, devices.size());
        physical_device = devices[device_index];
        return;
    }
    const u32 target_api =
        config_.target_api_version != 0u ? config_.target_api_version : TargetVulkanApiVersion;
    physical_device =
        *std::ranges::max_element(devices, [target_api](vk::PhysicalDevice a, vk::PhysicalDevice b) {
            return Rank(a, target_api) < Rank(b, target_api);
        });
}

void Instance::ReadProperties() {
    const auto nv_mode = NvEmulation::EvaluateMode(config_.env_ops, config_.nv_limits_mode);
    emulates_nv_limits = (nv_mode != NvEmulation::LimitsMode::Off);
    nv_barycentrics_kept_ = (nv_mode == NvEmulation::LimitsMode::Turing);
    ResolveImitateAndVramConfig();

    const auto chain = physical_device.getProperties2<
        vk::PhysicalDeviceProperties2, vk::PhysicalDeviceVulkan11Properties,
        vk::PhysicalDeviceVulkan12Properties, vk::PhysicalDeviceVulkan13Properties,
        vk::PhysicalDevicePushDescriptorPropertiesKHR, vk::PhysicalDeviceMultiDrawPropertiesEXT,
        vk::PhysicalDeviceDriverProperties,
        vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT>();
    properties = chain.get().properties;
    vk11_props = chain.get<vk::PhysicalDeviceVulkan11Properties>();
    vk12_props = chain.get<vk::PhysicalDeviceVulkan12Properties>();
    vk13_props = chain.get<vk::PhysicalDeviceVulkan13Properties>();
    max_push_descriptors =
        chain.get<vk::PhysicalDevicePushDescriptorPropertiesKHR>().maxPushDescriptors;
    max_multi_draw_count =
        chain.get<vk::PhysicalDeviceMultiDrawPropertiesEXT>().maxMultiDrawCount;
    const auto& driver = chain.get<vk::PhysicalDeviceDriverProperties>();
    driver_id = driver.driverID;
    const auto& gpl_props = chain.get<vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT>();
    gpl_fast_linking = gpl_props.graphicsPipelineLibraryFastLinking;
    gpl_independent_interpolation =
        gpl_props.graphicsPipelineLibraryIndependentInterpolationDecoration;
    memory_properties = physical_device.getMemoryProperties();

    if (config_.unified_memory_override != BINE_VK_TRISTATE_AUTO) {
        is_integrated_ = (config_.unified_memory_override == BINE_VK_TRISTATE_ON);
    } else {
        const char* u_env = bine_env_get(config_.env_ops, "BB_UNIFIED_MEMORY");
        is_integrated_ = (u_env && *u_env)
                             ? (u_env[0] == '1')
                             : (properties.deviceType == vk::PhysicalDeviceType::eIntegratedGpu);
    }
    if (config_.on_device_integrated != nullptr) {
        config_.on_device_integrated(config_.user_data, is_integrated_ ? 1 : 0);
    }

    const auto [result, extensions] = physical_device.enumerateDeviceExtensionProperties();
    Check<"list the GPU's extensions">(result, config_.on_device_lost, config_.user_data);

    const bool keep_barycentrics = emulates_nv_limits && nv_barycentrics_kept_;
    available_extensions.reserve(extensions.size());
    for (const auto& extension : extensions) {
        const std::string_view name = extension.extensionName.data();
        const bool nv_missing =
            (std::ranges::find(NvidiaMissingExtensions, name) != std::ranges::end(NvidiaMissingExtensions)) &&
            !(keep_barycentrics && name == VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
        if (imitate_nvidia_ &&
            (nv_missing || (emulates_nv_limits && NvEmulation::ExtensionMissing(name)))) {
            continue;
        }
        available_extensions.emplace_back(name);
    }

    std::printf("GPU: %s%s, %llu MiB VRAM; %s %s (%s), Vulkan %s\n",
                properties.deviceName.data(), is_integrated_ ? " (integrated)" : "",
                static_cast<unsigned long long>(LargestDeviceLocalHeap(memory_properties) >> 20),
                driver.driverName.data(),
                DriverVersionString(driver_id, properties.driverVersion).c_str(),
                driver.driverInfo.data(), VersionString(properties.apiVersion).c_str());
    if (driver_id == vk::DriverId::eMesaRadv) {
        const u32 radv_major = VK_API_VERSION_MAJOR(properties.driverVersion);
        const u32 radv_minor = VK_API_VERSION_MINOR(properties.driverVersion);
        if (radv_major < 26u || (radv_major == 26u && radv_minor < 2u)) {
            LOG_WARNING(Render_Vulkan,
                        "Mesa RADV {}.{} is older than 26.2.0: known GPU hangs exist with GPL, "
                        "secondary command buffers, and NULL PS depth passes",
                        radv_major, radv_minor);
        }
    }
    if (imitate_nvidia_) {
        driver_id = vk::DriverId::eNvidiaProprietary;
        properties.limits.minStorageBufferOffsetAlignment =
            std::max<vk::DeviceSize>(properties.limits.minStorageBufferOffsetAlignment, 16);
        properties.limits.minUniformBufferOffsetAlignment =
            std::max<vk::DeviceSize>(properties.limits.minUniformBufferOffsetAlignment, 64);
    }
    subgroup_size = emulates_nv_limits ? 32u : vk11_props.subgroupSize;
    if (emulates_nv_limits) {
        std::printf("GPU: emulating NVIDIA limits (BB_EMULATE_NV_LIMITS%s): subgroup size %u "
                    "(required where the driver lists the stage: %s; the other stages keep its "
                    "default of %u), no VK_AMD_* device extensions except "
                    "VK_AMD_device_coherent_memory, %s\n",
                    nv_barycentrics_kept_ ? "=turing" : "=1", subgroup_size,
                    RequiredSubgroupStagesString().c_str(), vk11_props.subgroupSize,
                    nv_barycentrics_kept_
                        ? "VK_KHR_fragment_shader_barycentric kept (Turing)"
                        : "no fragment shader barycentrics (Pascal)");
    }
    LOG_INFO(Render_Vulkan, "Subgroup size {}; extensions: {}", vk11_props.subgroupSize,
             fmt::join(available_extensions, ", "));
}

bool Instance::ForcesComputeWave64(u64 program_hash) const noexcept {
    return (std::ranges::find(forced_compute_wave64_hashes_, program_hash) != std::ranges::end(forced_compute_wave64_hashes_)) &&
           IsSubgroupSize64Supported(vk::ShaderStageFlagBits::eCompute);
}

u32 Instance::ComputeSubgroupSize(u64 program_hash) const noexcept {
    if (ForcesComputeWave64(program_hash)) {
        return 64u;
    }
    return SubgroupSize(vk::ShaderStageFlagBits::eCompute);
}

u32 Instance::ForcedWaveSize(vk::ShaderStageFlagBits stage) const noexcept {
    for (const ForcedStageWave& choice : forced_waves_) {
        if (choice.stage != stage) {
            continue;
        }
        if ((choice.size == 32u && IsSubgroupSize32Supported(stage)) ||
            (choice.size == 64u && IsSubgroupSize64Supported(stage))) {
            return choice.size;
        }
    }
    return 0u;
}

std::string Instance::RequiredSubgroupStagesString() const {
    std::string names;
    const auto add = [&](vk::ShaderStageFlagBits stage, const char* name) {
        if (!(vk13_props.requiredSubgroupSizeStages & stage)) {
            return;
        }
        if (!names.empty()) {
            names += ", ";
        }
        names += name;
    };
    add(vk::ShaderStageFlagBits::eVertex, "vertex");
    add(vk::ShaderStageFlagBits::eTessellationControl, "tessellation control");
    add(vk::ShaderStageFlagBits::eTessellationEvaluation, "tessellation evaluation");
    add(vk::ShaderStageFlagBits::eGeometry, "geometry");
    add(vk::ShaderStageFlagBits::eFragment, "fragment");
    add(vk::ShaderStageFlagBits::eCompute, "compute");
    add(vk::ShaderStageFlagBits::eTaskEXT, "task");
    add(vk::ShaderStageFlagBits::eMeshEXT, "mesh");
    return names.empty() ? "none" : names;
}

void Instance::CreateDevice() {
    const auto query = physical_device.getFeatures2<
        vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceVulkan13Features,
        vk::PhysicalDeviceVulkan12Features, vk::PhysicalDeviceVulkan11Features,
        vk::PhysicalDeviceShaderClockFeaturesKHR,
        vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT,
        vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT,
        vk::PhysicalDeviceRobustness2FeaturesEXT,
        vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT,
        vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR,
        vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT,
        vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR,
#ifdef VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME
        vk::PhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE,
#endif
        vk::PhysicalDeviceCooperativeMatrixFeaturesKHR, vk::PhysicalDeviceShaderFloat8FeaturesEXT,
        vk::PhysicalDevicePresentIdFeaturesKHR, vk::PhysicalDeviceAntiLagFeaturesAMD,
        vk::PhysicalDeviceFaultFeaturesEXT, vk::PhysicalDeviceMultiDrawFeaturesEXT,
        vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR,
        vk::PhysicalDeviceMaintenance7FeaturesKHR,
        vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT,
        vk::PhysicalDeviceDepthClipControlFeaturesEXT,
        vk::PhysicalDeviceDepthClipEnableFeaturesEXT,
        vk::PhysicalDeviceProvokingVertexFeaturesEXT,
        vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT>();
    features = query.get().features;
    const auto& vk11 = query.get<vk::PhysicalDeviceVulkan11Features>();
    vk11_features = vk11;
    vk12_features = query.get<vk::PhysicalDeviceVulkan12Features>();
    vk13_features = query.get<vk::PhysicalDeviceVulkan13Features>();

    std::vector<const char*> enabled;
    const auto has = [&](std::string_view name) {
        return (std::ranges::find(available_extensions, name) != std::ranges::end(available_extensions));
    };
    const auto enable = [&](const char* name) {
        if (!has(name)) {
            LOG_INFO(Render_Vulkan, "Extension {} unavailable", name);
            return false;
        }
        enabled.push_back(name);
        return true;
    };

    for (const char* required :
         {VK_KHR_SWAPCHAIN_EXTENSION_NAME, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME,
          VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME, VK_EXT_ROBUSTNESS_2_EXTENSION_NAME}) {
        BINE_VK_ASSERT_MSG(enable(required), "the GPU lacks the Vulkan extension {}", required);
    }

    const bool stats_wanted =
        (config_.shader_stats_wanted == BINE_VK_TRISTATE_ON) ||
        (config_.shader_stats_wanted == BINE_VK_TRISTATE_AUTO &&
         bine_env_get(config_.env_ops, "BB_SHADER_STATS") != nullptr &&
         bine_env_get(config_.env_ops, "BB_SHADER_STATS")[0] != '\0');
    bool pipeline_stats = false;
    if (stats_wanted) {
        pipeline_stats =
            query.get<vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR>()
                .pipelineExecutableInfo &&
            enable(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        if (!pipeline_stats) {
            LOG_WARNING(Render_Vulkan,
                        "VK_KHR_pipeline_executable_properties unavailable: shader stats disabled");
        }
    }

    const auto& robustness = query.get<vk::PhysicalDeviceRobustness2FeaturesEXT>();
    BINE_VK_ASSERT_MSG(
        robustness.robustBufferAccess2 && robustness.robustImageAccess2 && robustness.nullDescriptor,
        "the GPU lacks robustBufferAccess2, robustImageAccess2 or nullDescriptor");

    ext.maintenance_5 = enable(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
    ext.maintenance_7 = query.get<vk::PhysicalDeviceMaintenance7FeaturesKHR>().maintenance7 &&
                        enable(VK_KHR_MAINTENANCE_7_EXTENSION_NAME);
    ext.maintenance_8 = enable(VK_KHR_MAINTENANCE_8_EXTENSION_NAME);
    ext.buffer_marker = enable(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
    if (ext.buffer_marker && vk13_features.synchronization2) {
        enable(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
    }
    ext.feedback_loop = has(VK_EXT_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_EXTENSION_NAME) &&
                        has(VK_EXT_ATTACHMENT_FEEDBACK_LOOP_DYNAMIC_STATE_EXTENSION_NAME);
    if (ext.feedback_loop) {
        enable(VK_EXT_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_EXTENSION_NAME);
        enable(VK_EXT_ATTACHMENT_FEEDBACK_LOOP_DYNAMIC_STATE_EXTENSION_NAME);
    }
    ext.depth_range_unrestricted = enable(VK_EXT_DEPTH_RANGE_UNRESTRICTED_EXTENSION_NAME);
    ext.dynamic_state_3 = enable(VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
    const auto& dyn3_feats = query.get<vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT>();
    ext.dynamic_rendering_unused_attachments =
        query.get<vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT>()
            .dynamicRenderingUnusedAttachments &&
        enable(VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_EXTENSION_NAME);
    ext.custom_border_color = enable(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME);
    ext.depth_clip_control =
        query.get<vk::PhysicalDeviceDepthClipControlFeaturesEXT>().depthClipControl &&
        enable(VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME);
    ext.depth_clip_enable =
        query.get<vk::PhysicalDeviceDepthClipEnableFeaturesEXT>().depthClipEnable &&
        enable(VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME);
    dynamic_color_write_mask =
        ext.dynamic_state_3 && bool(dyn3_feats.extendedDynamicState3ColorWriteMask);
    dynamic_depth_clip_enable = ext.dynamic_state_3 && ext.depth_clip_enable &&
                                bool(dyn3_feats.extendedDynamicState3DepthClipEnable);
    dynamic_depth_clip_negative_one_to_one =
        ext.dynamic_state_3 && ext.depth_clip_control &&
        bool(dyn3_feats.extendedDynamicState3DepthClipNegativeOneToOne);
    dynamic_depth_clamp_enable = ext.dynamic_state_3 && bool(features.depthClamp) &&
                                 bool(dyn3_feats.extendedDynamicState3DepthClampEnable);
    dynamic_polygon_mode = ext.dynamic_state_3 && bool(features.fillModeNonSolid) &&
                           bool(dyn3_feats.extendedDynamicState3PolygonMode);
    ext.vertex_input_dynamic_state = enable(VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME);

    const bool gpl_wanted =
        ResolveTriState(config_.gpl_wanted, config_.env_ops, "BB_GPL_PRECOMPILE", false);
    const auto& gpl_feats = query.get<vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT>();
    ext.graphics_pipeline_library = gpl_wanted && gpl_feats.graphicsPipelineLibrary &&
                                    has(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME) &&
                                    has(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME);
    if (ext.graphics_pipeline_library) {
        enable(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
        enable(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME);
    }

    const bool multi_draw_wanted =
        ResolveTriState(config_.multi_draw_wanted, config_.env_ops, "BB_MULTI_DRAW", true);
    ext.multi_draw = multi_draw_wanted && max_multi_draw_count >= 2 &&
                     query.get<vk::PhysicalDeviceMultiDrawFeaturesEXT>().multiDraw &&
                     enable(VK_EXT_MULTI_DRAW_EXTENSION_NAME);

    ext.list_restart = enable(VK_EXT_PRIMITIVE_TOPOLOGY_LIST_RESTART_EXTENSION_NAME);
    const auto& restart = query.get<vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT>();
    list_restart = restart.primitiveTopologyListRestart;
    patch_list_restart = restart.primitiveTopologyPatchListRestart;
    ext.explicit_vertex_parameter = enable(VK_AMD_SHADER_EXPLICIT_VERTEX_PARAMETER_EXTENSION_NAME);
    ext.barycentric = !ext.explicit_vertex_parameter &&
                      enable(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
    ext.provoking_vertex =
        query.get<vk::PhysicalDeviceProvokingVertexFeaturesEXT>().provokingVertexLast &&
        enable(VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME);
    dynamic_provoking_vertex_mode = ext.dynamic_state_3 && ext.provoking_vertex &&
                                    bool(dyn3_feats.extendedDynamicState3ProvokingVertexMode);
    ext.stencil_export = enable(VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME);
    ext.image_load_store_lod = enable(VK_AMD_SHADER_IMAGE_LOAD_STORE_LOD_EXTENSION_NAME);
    ext.amd_gcn_shader = enable(VK_AMD_GCN_SHADER_EXTENSION_NAME);
    ext.trinary_minmax = enable(VK_AMD_SHADER_TRINARY_MINMAX_EXTENSION_NAME);
    ext.nv_mixed_samples = enable(VK_NV_FRAMEBUFFER_MIXED_SAMPLES_EXTENSION_NAME);
    ext.amd_mixed_samples = enable(VK_AMD_MIXED_ATTACHMENT_SAMPLES_EXTENSION_NAME);
    ext.atomic_float = enable(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    ext.atomic_float2 = enable(VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME);
    const auto& atomics = query.get<vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT>();
    atomic_float_buffer_minmax = atomics.shaderBufferFloat32AtomicMinMax;
    atomic_float_image_minmax = atomics.shaderImageFloat32AtomicMinMax;
    ext.workgroup_layout = enable(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);
    const auto& layout = query.get<vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR>();
    workgroup_layout_16bit = layout.workgroupMemoryExplicitLayout16BitAccess;
    ext.view_2d_of_3d = enable(VK_EXT_IMAGE_2D_VIEW_OF_3D_EXTENSION_NAME);
    const auto& views = query.get<vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT>();
    view_2d_of_3d = views.image2DViewOf3D && views.sampler2DViewOf3D;
    ext.image_view_min_lod = enable(VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME);
    ext.memory_budget = enable(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    ext.device_fault = query.get<vk::PhysicalDeviceFaultFeaturesEXT>().deviceFault &&
                       enable(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
    ext.memory_fd = enable(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    ext.dma_buf = ext.memory_fd && enable(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    ext.memory_host = enable(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);

    if (ResolveTriState(config_.guest_uncached, config_.env_ops, "BB_GUEST_UNCACHED", false)) {
        ext.guest_uncached = enable(VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME);
    }

    ext.compute_derivatives = enable(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
    const auto& derivatives = query.get<vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR>();
    derivatives_linear = derivatives.computeDerivativeGroupLinear;
#ifdef VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME
    ext.mixed_float_dot = query.get<vk::PhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE>()
                              .shaderMixedFloatDotProductFloat16AccFloat32 &&
                          enable(VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME);
#else
    ext.mixed_float_dot = false;
#endif
    ext.cooperative_matrix =
        query.get<vk::PhysicalDeviceCooperativeMatrixFeaturesKHR>().cooperativeMatrix &&
        enable(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    ext.float8 = ext.cooperative_matrix &&
                 query.get<vk::PhysicalDeviceShaderFloat8FeaturesEXT>()
                     .shaderFloat8CooperativeMatrix &&
                 enable(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
    ext.shader_clock = enable(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
    ext.present_id = query.get<vk::PhysicalDevicePresentIdFeaturesKHR>().presentId &&
                     enable(VK_KHR_PRESENT_ID_EXTENSION_NAME);
    ext.low_latency2 = ext.present_id && enable(VK_NV_LOW_LATENCY_2_EXTENSION_NAME);

#ifdef _WIN32
    constexpr bool kDefaultAntiLag = true;
#else
    constexpr bool kDefaultAntiLag = false;
#endif
    const bool anti_lag_wanted =
        ResolveTriState(config_.anti_lag, config_.env_ops, "BB_ANTI_LAG", kDefaultAntiLag);
    ext.anti_lag = !ext.low_latency2 && anti_lag_wanted &&
                   query.get<vk::PhysicalDeviceAntiLagFeaturesAMD>().antiLag &&
                   enable(VK_AMD_ANTI_LAG_EXTENSION_NAME);
    subgroup_clock = query.get<vk::PhysicalDeviceShaderClockFeaturesKHR>().shaderSubgroupClock;

#ifdef VK_EXT_descriptor_heap
    vk::PhysicalDeviceDescriptorHeapFeaturesEXT descriptor_heap_feat{};
    if (config_.descriptor_heap_wanted == BINE_VK_TRISTATE_ON &&
        has(VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME)) {
        const auto heap_query =
            physical_device.getFeatures2<vk::PhysicalDeviceFeatures2,
                                         vk::PhysicalDeviceDescriptorHeapFeaturesEXT>();
        if (heap_query.get<vk::PhysicalDeviceDescriptorHeapFeaturesEXT>().descriptorHeap &&
            enable(VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME)) {
            ext.descriptor_heap = true;
            descriptor_heap_feat.descriptorHeap = VK_TRUE;
        }
    }
#endif

    // Queues.
    const auto families = physical_device.getQueueFamilyProperties();
    const auto graphics_it = std::ranges::find_if(families, [](const auto& family) {
        return bool(family.queueFlags & vk::QueueFlagBits::eGraphics);
    });
    BINE_VK_ASSERT_MSG(graphics_it != families.end(), "the GPU has no graphics queue");
    graphics_family = u32(graphics_it - families.begin());
    static constexpr float priority = 1.0f;
    std::vector<vk::DeviceQueueCreateInfo> queues{{
        .queueFamilyIndex = graphics_family,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    }};

    static constexpr std::array<float, 2> compute_priorities{1.0f, 1.0f};
    u32 async_index = NoFamily;
    {
        const auto compute_it = std::ranges::find_if(families, [](const auto& family) {
            return !(family.queueFlags & vk::QueueFlagBits::eGraphics) &&
                   (family.queueFlags & vk::QueueFlagBits::eCompute) && family.queueCount > 0;
        });
        if (compute_it != families.end()) {
            u32 count = 0;
            if (ResolveTriState(config_.readback_queue, config_.env_ops, "BB_READBACK_QUEUE",
                                true)) {
                readback_family = u32(compute_it - families.begin());
                ++count;
            }
            if (ResolveTriState(config_.async_compute_queue, config_.env_ops, "BB_FG_ASYNC",
                                false) &&
                compute_it->queueCount > count) {
                async_index = count++;
            }
            if (count > 0) {
                compute_family = u32(compute_it - families.begin());
                queues.push_back({
                    .queueFamilyIndex = compute_family,
                    .queueCount = count,
                    .pQueuePriorities = compute_priorities.data(),
                });
            }
        }
    }

    const bool robust_access =
        ResolveTriState(config_.robustness, config_.env_ops, "BB_ROBUSTNESS", true);
    const bool bindless_requested =
        ResolveTriState(config_.bindless_wanted, config_.env_ops, "BB_V2_BINDLESS", true);

    const auto& caps = features;
    const auto& caps12 = vk12_features;
    const auto& caps13 = vk13_features;
    vk::PhysicalDeviceFeatures2 core{
        .features{
            .robustBufferAccess = robust_access && caps.robustBufferAccess,
            .imageCubeArray = caps.imageCubeArray,
            .independentBlend = caps.independentBlend,
            .geometryShader = caps.geometryShader,
            .tessellationShader = caps.tessellationShader,
            .sampleRateShading = caps.sampleRateShading,
            .dualSrcBlend = caps.dualSrcBlend,
            .logicOp = caps.logicOp,
            .multiDrawIndirect = caps.multiDrawIndirect,
            .depthClamp = caps.depthClamp,
            .depthBiasClamp = caps.depthBiasClamp,
            .fillModeNonSolid = caps.fillModeNonSolid,
            .depthBounds = caps.depthBounds,
            .wideLines = caps.wideLines,
            .multiViewport = caps.multiViewport,
            .samplerAnisotropy = caps.samplerAnisotropy,
            .occlusionQueryPrecise = caps.occlusionQueryPrecise,
            .vertexPipelineStoresAndAtomics = caps.vertexPipelineStoresAndAtomics,
            .fragmentStoresAndAtomics = caps.fragmentStoresAndAtomics,
            .shaderImageGatherExtended = caps.shaderImageGatherExtended,
            .shaderStorageImageExtendedFormats = caps.shaderStorageImageExtendedFormats,
            .shaderStorageImageMultisample = caps.shaderStorageImageMultisample,
            .shaderStorageImageWriteWithoutFormat = caps.shaderStorageImageWriteWithoutFormat,
            .shaderSampledImageArrayDynamicIndexing =
                bindless_requested && caps.shaderSampledImageArrayDynamicIndexing,
            .shaderClipDistance = caps.shaderClipDistance,
            .shaderFloat64 = caps.shaderFloat64,
            .shaderInt64 = caps.shaderInt64,
            .shaderInt16 = caps.shaderInt16,
            .sparseBinding = caps.sparseBinding,
            .sparseResidencyBuffer = caps.sparseResidencyBuffer,
            .inheritedQueries = caps.inheritedQueries,
        },
    };
    vk::PhysicalDeviceVulkan11Features enable11{
        .storageBuffer16BitAccess = vk11.storageBuffer16BitAccess,
        .shaderDrawParameters = vk11.shaderDrawParameters,
    };
    vk::PhysicalDeviceVulkan12Features enable12{
        .samplerMirrorClampToEdge = caps12.samplerMirrorClampToEdge,
        .drawIndirectCount = caps12.drawIndirectCount,
        .storageBuffer8BitAccess = caps12.storageBuffer8BitAccess,
        .shaderBufferInt64Atomics = caps12.shaderBufferInt64Atomics,
        .shaderSharedInt64Atomics = caps12.shaderSharedInt64Atomics,
        .shaderFloat16 = caps12.shaderFloat16,
        .shaderInt8 = caps12.shaderInt8,
        .descriptorIndexing = bindless_requested && caps12.descriptorIndexing,
        .shaderSampledImageArrayNonUniformIndexing =
            bindless_requested && caps12.shaderSampledImageArrayNonUniformIndexing,
        .descriptorBindingSampledImageUpdateAfterBind =
            bindless_requested && caps12.descriptorBindingSampledImageUpdateAfterBind,
        .descriptorBindingPartiallyBound =
            bindless_requested && caps12.descriptorBindingPartiallyBound,
        .scalarBlockLayout = caps12.scalarBlockLayout,
        .uniformBufferStandardLayout = caps12.uniformBufferStandardLayout,
        .separateDepthStencilLayouts = caps12.separateDepthStencilLayouts,
        .hostQueryReset = caps12.hostQueryReset,
        .timelineSemaphore = caps12.timelineSemaphore,
        .bufferDeviceAddress = caps12.bufferDeviceAddress,
        .bufferDeviceAddressCaptureReplay = caps12.bufferDeviceAddressCaptureReplay,
        .vulkanMemoryModel = caps12.vulkanMemoryModel,
        .vulkanMemoryModelDeviceScope = caps12.vulkanMemoryModelDeviceScope,
        .shaderOutputLayer = caps12.shaderOutputLayer,
    };
    enable12.shaderSubgroupExtendedTypes = caps12.shaderSubgroupExtendedTypes;
    vk::PhysicalDeviceVulkan13Features enable13{
        .robustImageAccess = robust_access && caps13.robustImageAccess,
        .shaderDemoteToHelperInvocation = caps13.shaderDemoteToHelperInvocation,
        .subgroupSizeControl = caps13.subgroupSizeControl,
        .computeFullSubgroups = caps13.computeFullSubgroups,
        .synchronization2 = caps13.synchronization2,
        .dynamicRendering = caps13.dynamicRendering,
        .shaderIntegerDotProduct = caps13.shaderIntegerDotProduct,
        .maintenance4 = caps13.maintenance4,
    };
    vk::PhysicalDeviceRobustness2FeaturesEXT robust_feat{
        .robustBufferAccess2 = robust_access,
        .robustImageAccess2 = robust_access,
        .nullDescriptor = true};
    robust_buffer_access2 =
        robust_feat.robustBufferAccess2 != 0 && robust_feat.nullDescriptor != 0;
    vk::PhysicalDeviceVertexAttributeDivisorFeatures divisor{.vertexAttributeInstanceRateDivisor =
                                                                 true};
    vk::PhysicalDeviceCustomBorderColorFeaturesEXT border{
        .customBorderColors = true, .customBorderColorWithoutFormat = true};
    vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT dynamic3{
        .extendedDynamicState3DepthClampEnable = dynamic_depth_clamp_enable,
        .extendedDynamicState3PolygonMode = dynamic_polygon_mode,
        .extendedDynamicState3ColorWriteMask = dynamic_color_write_mask,
        .extendedDynamicState3DepthClipEnable = dynamic_depth_clip_enable,
        .extendedDynamicState3ProvokingVertexMode = dynamic_provoking_vertex_mode,
        .extendedDynamicState3DepthClipNegativeOneToOne = dynamic_depth_clip_negative_one_to_one};
    vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT unused_attachments{
        .dynamicRenderingUnusedAttachments = true};
    vk::PhysicalDeviceDepthClipControlFeaturesEXT clip_control{.depthClipControl = true};
    vk::PhysicalDeviceDepthClipEnableFeaturesEXT clip_enable{.depthClipEnable = true};
    vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT vertex_input{.vertexInputDynamicState =
                                                                          true};
    vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl{.graphicsPipelineLibrary = true};
    vk::PhysicalDeviceMultiDrawFeaturesEXT multi_draw{.multiDraw = true};
    vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT list_restart_enable{
        .primitiveTopologyListRestart = list_restart,
        .primitiveTopologyPatchListRestart = patch_list_restart};
    vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR barycentric{
        .fragmentShaderBarycentric = true};
    vk::PhysicalDeviceProvokingVertexFeaturesEXT provoking{.provokingVertexLast = true};
    vk::PhysicalDeviceMaintenance5FeaturesKHR maintenance5{.maintenance5 = true};
    vk::PhysicalDeviceMaintenance7FeaturesKHR maintenance7{.maintenance7 = true};
    vk::PhysicalDeviceMaintenance8FeaturesKHR maintenance8{.maintenance8 = true};
    vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT feedback_layout{
        .attachmentFeedbackLoopLayout = true};
    vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT feedback_state{
        .attachmentFeedbackLoopDynamicState = true};
    vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT atomic2{
        .shaderBufferFloat32AtomicMinMax = atomic_float_buffer_minmax,
        .shaderImageFloat32AtomicMinMax = atomic_float_image_minmax};
    vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR workgroup{
        .workgroupMemoryExplicitLayout = layout.workgroupMemoryExplicitLayout,
        .workgroupMemoryExplicitLayoutScalarBlockLayout =
            layout.workgroupMemoryExplicitLayoutScalarBlockLayout,
        .workgroupMemoryExplicitLayout16BitAccess = workgroup_layout_16bit};
    vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT view3d{
        .image2DViewOf3D = views.image2DViewOf3D, .sampler2DViewOf3D = views.sampler2DViewOf3D};
    vk::PhysicalDeviceImageViewMinLodFeaturesEXT min_lod{.minLod = true};
    vk::PhysicalDeviceShaderClockFeaturesKHR clock{.shaderSubgroupClock = subgroup_clock};
    vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR derivatives_enable{
        .computeDerivativeGroupQuads = derivatives.computeDerivativeGroupQuads,
        .computeDerivativeGroupLinear = derivatives_linear};
#ifdef VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME
    vk::PhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE mixed_dot{
        .shaderMixedFloatDotProductFloat16AccFloat32 = true};
#endif
    vk::PhysicalDeviceCooperativeMatrixFeaturesKHR matrix{.cooperativeMatrix = true};
    vk::PhysicalDeviceShaderFloat8FeaturesEXT float8{.shaderFloat8 = true,
                                                     .shaderFloat8CooperativeMatrix = true};
    vk::PhysicalDeviceCoherentMemoryFeaturesAMD coherent{.deviceCoherentMemory = true};
    vk::PhysicalDevicePresentIdFeaturesKHR present_id{.presentId = true};
    vk::PhysicalDeviceAntiLagFeaturesAMD anti_lag{.antiLag = true};
    vk::PhysicalDeviceFaultFeaturesEXT fault{.deviceFault = true};
    vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR pipeline_properties{
        .pipelineExecutableInfo = true};

    vk::DeviceCreateInfo create_info{
        .queueCreateInfoCount = u32(queues.size()),
        .pQueueCreateInfos = queues.data(),
    };
    void** tail = const_cast<void**>(&create_info.pNext);
    Link(tail, core);
    Link(tail, enable11);
    Link(tail, enable12);
    Link(tail, enable13);
    Link(tail, robust_feat);
    Link(tail, divisor);
    const auto link_if = [&](bool on, auto& feat_struct) {
        if (on) {
            Link(tail, feat_struct);
        }
    };
    link_if(ext.custom_border_color, border);
    link_if(ext.dynamic_state_3, dynamic3);
    link_if(ext.dynamic_rendering_unused_attachments, unused_attachments);
    link_if(ext.depth_clip_control, clip_control);
    link_if(ext.depth_clip_enable, clip_enable);
    link_if(ext.vertex_input_dynamic_state, vertex_input);
    link_if(ext.graphics_pipeline_library, gpl);
    link_if(ext.multi_draw, multi_draw);
    link_if(ext.list_restart, list_restart_enable);
    link_if(ext.barycentric, barycentric);
    link_if(ext.provoking_vertex, provoking);
    link_if(ext.maintenance_5, maintenance5);
    link_if(ext.maintenance_7, maintenance7);
    link_if(ext.maintenance_8, maintenance8);
    link_if(ext.feedback_loop, feedback_layout);
    link_if(ext.feedback_loop, feedback_state);
    link_if(ext.atomic_float2, atomic2);
    link_if(ext.workgroup_layout, workgroup);
    link_if(ext.view_2d_of_3d, view3d);
    link_if(ext.image_view_min_lod, min_lod);
    link_if(ext.shader_clock, clock);
    link_if(ext.compute_derivatives, derivatives_enable);
#ifdef VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME
    link_if(ext.mixed_float_dot, mixed_dot);
#endif
    link_if(ext.cooperative_matrix, matrix);
    link_if(ext.float8, float8);
    link_if(ext.guest_uncached, coherent);
    link_if(ext.present_id, present_id);
    link_if(ext.anti_lag, anti_lag);
    link_if(ext.device_fault, fault);
    link_if(pipeline_stats, pipeline_properties);
#ifdef VK_EXT_descriptor_heap
    link_if(ext.descriptor_heap, descriptor_heap_feat);
#endif

    const size_t own_extensions = enabled.size();
    if (config_.query_extra_device_extensions != nullptr) {
        std::array<const char*, 64> extra_exts{};
        const u32 count = config_.query_extra_device_extensions(
            config_.user_data,
            static_cast<BineGpuVkInstance>(static_cast<VkInstance>(raw_instance_)),
            static_cast<BineGpuVkPhysicalDevice>(static_cast<VkPhysicalDevice>(physical_device)),
            extra_exts.data(), static_cast<u32>(extra_exts.size()));
        const u32 clamped = std::min<u32>(count, static_cast<u32>(extra_exts.size()));
        for (u32 i = 0; i < clamped; ++i) {
            const char* name = extra_exts[i];
            if (name != nullptr &&
                std::ranges::none_of(enabled, [&](const char* e) {
                    return std::string_view{e} == name;
                })) {
                enabled.push_back(name);
            }
        }
    }

    const auto create = [&] {
        create_info.enabledExtensionCount = u32(enabled.size());
        create_info.ppEnabledExtensionNames = enabled.data();
        return physical_device.createDeviceUnique(create_info);
    };
    auto created = create();
    if (created.result != vk::Result::eSuccess && enabled.size() > own_extensions) {
        LOG_WARNING(Render_Vulkan,
                    "Device creation with optional extra extensions failed ({}): retrying without",
                    vk::to_string(created.result));
        if (config_.on_extra_device_extensions_failed != nullptr) {
            config_.on_extra_device_extensions_failed(config_.user_data,
                                                      static_cast<int32_t>(created.result));
        }
        enabled.resize(own_extensions);
        created = create();
    }
    device = Check<"create the Vulkan device">(std::move(created), config_.on_device_lost,
                                               config_.user_data);
    VULKAN_HPP_DEFAULT_DISPATCHER.init(*device);

    const u32 req_img_cap = config_.bindless_image_capacity_total != 0u
                                ? config_.bindless_image_capacity_total
                                : kDefaultBindlessImageCapacityTotal;
    const u32 req_smp_cap = config_.bindless_sampler_capacity != 0u
                                ? config_.bindless_sampler_capacity
                                : kDefaultBindlessSamplerCapacity;
    const u32 req_push_cap = config_.bindless_min_push_constants_size != 0u
                                 ? config_.bindless_min_push_constants_size
                                 : kDefaultBindlessMinPushConstants;

    bindless = bindless_requested && vk12_features.descriptorIndexing &&
               features.shaderSampledImageArrayDynamicIndexing &&
               vk12_features.shaderSampledImageArrayNonUniformIndexing &&
               vk12_features.descriptorBindingSampledImageUpdateAfterBind &&
               vk12_features.descriptorBindingPartiallyBound &&
               vk12_props.maxPerStageDescriptorUpdateAfterBindSampledImages >= req_img_cap &&
               vk12_props.maxDescriptorSetUpdateAfterBindSampledImages >= req_img_cap &&
               vk12_props.maxPerStageDescriptorUpdateAfterBindSamplers >= req_smp_cap &&
               vk12_props.maxDescriptorSetUpdateAfterBindSamplers >= req_smp_cap &&
               properties.limits.maxPushConstantsSize >= req_push_cap;
    if (bindless_requested) {
        std::printf("V2 bindless: %s\n", bindless ? "device support ok" : "unsupported");
    }

    const auto& dispatch = VULKAN_HPP_DEFAULT_DISPATCHER;
    const auto require_cmd = [](bool& flag, const void* command, const char* name) {
        if (flag && !command) {
            LOG_WARNING(Render_Vulkan, "{} is enabled but its commands are not resolved: off",
                        name);
            flag = false;
        }
    };
    require_cmd(pipeline_stats,
                reinterpret_cast<const void*>(dispatch.vkGetPipelineExecutablePropertiesKHR),
                VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    require_cmd(pipeline_stats,
                reinterpret_cast<const void*>(dispatch.vkGetPipelineExecutableStatisticsKHR),
                VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    if (config_.on_shader_stats_available != nullptr) {
        config_.on_shader_stats_available(config_.user_data, pipeline_stats ? 1 : 0);
    }
    require_cmd(ext.buffer_marker,
                reinterpret_cast<const void*>(dispatch.vkCmdWriteBufferMarkerAMD),
                VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
    if (ext.buffer_marker && vk13_features.synchronization2 &&
        !dispatch.vkCmdWriteBufferMarker2AMD && dispatch.vkGetDeviceProcAddr) {
        VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdWriteBufferMarker2AMD =
            reinterpret_cast<PFN_vkCmdWriteBufferMarker2AMD>(
                dispatch.vkGetDeviceProcAddr(*device, "vkCmdWriteBufferMarker2AMD"));
    }
    buffer_marker_2 = ext.buffer_marker && vk13_features.synchronization2 &&
                      dispatch.vkCmdWriteBufferMarker2AMD != nullptr;
    require_cmd(ext.vertex_input_dynamic_state,
                reinterpret_cast<const void*>(dispatch.vkCmdSetVertexInputEXT),
                VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME);
    const char* const kEds3Name = VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME;
    require_cmd(dynamic_color_write_mask, reinterpret_cast<const void*>(dispatch.vkCmdSetColorWriteMaskEXT), kEds3Name);
    require_cmd(dynamic_depth_clamp_enable, reinterpret_cast<const void*>(dispatch.vkCmdSetDepthClampEnableEXT), kEds3Name);
    require_cmd(dynamic_polygon_mode, reinterpret_cast<const void*>(dispatch.vkCmdSetPolygonModeEXT), kEds3Name);
    require_cmd(dynamic_depth_clip_enable, reinterpret_cast<const void*>(dispatch.vkCmdSetDepthClipEnableEXT), kEds3Name);
    require_cmd(dynamic_provoking_vertex_mode, reinterpret_cast<const void*>(dispatch.vkCmdSetProvokingVertexModeEXT), kEds3Name);
    require_cmd(dynamic_depth_clip_negative_one_to_one, reinterpret_cast<const void*>(dispatch.vkCmdSetDepthClipNegativeOneToOneEXT), kEds3Name);
    require_cmd(ext.multi_draw, reinterpret_cast<const void*>(dispatch.vkCmdDrawMultiEXT),
                VK_EXT_MULTI_DRAW_EXTENSION_NAME);
    require_cmd(ext.multi_draw, reinterpret_cast<const void*>(dispatch.vkCmdDrawMultiIndexedEXT),
                VK_EXT_MULTI_DRAW_EXTENSION_NAME);
    if (multi_draw_wanted) {
        std::printf("Multi-draw: %s (max %u)\n",
                    ext.multi_draw ? "device support ok" : "unsupported", max_multi_draw_count);
    }
    require_cmd(ext.dynamic_state_3,
                reinterpret_cast<const void*>(dispatch.vkCmdSetColorWriteMaskEXT),
                VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
    if (!ext.dynamic_state_3 || !dispatch.vkCmdSetDepthClipEnableEXT) {
        dynamic_depth_clip_enable = false;
    }
    if (!ext.dynamic_state_3 || !dispatch.vkCmdSetDepthClipNegativeOneToOneEXT) {
        dynamic_depth_clip_negative_one_to_one = false;
    }
    if (!ext.dynamic_state_3 || !dispatch.vkCmdSetDepthClampEnableEXT) {
        dynamic_depth_clamp_enable = false;
    }
    require_cmd(ext.memory_fd, reinterpret_cast<const void*>(dispatch.vkGetMemoryFdKHR),
                VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    ext.dma_buf = ext.dma_buf && ext.memory_fd;
    require_cmd(ext.memory_host,
                reinterpret_cast<const void*>(dispatch.vkGetMemoryHostPointerPropertiesEXT),
                VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    BINE_VK_ASSERT_MSG(
        dispatch.vkCmdPushDescriptorSetKHR,
        "the driver does not resolve vkCmdPushDescriptorSetKHR (VK_KHR_push_descriptor)");

    if (config_.on_device_created != nullptr) {
        config_.on_device_created(
            config_.user_data,
            static_cast<BineGpuVkInstance>(static_cast<VkInstance>(raw_instance_)),
            static_cast<BineGpuVkPhysicalDevice>(static_cast<VkPhysicalDevice>(physical_device)),
            static_cast<BineGpuVkDevice>(static_cast<VkDevice>(*device)));
    }
    graphics_queue = device->getQueue(graphics_family, 0);
    if (readback_family != NoFamily) {
        readback_queue = device->getQueue(readback_family, 0);
        LOG_INFO(Render_Vulkan, "Readback queue: family {}", readback_family);
    }
    if (async_index != NoFamily) {
        async_compute_queue = device->getQueue(compute_family, async_index);
        LOG_INFO(Render_Vulkan, "Async compute queue: family {} queue {}", compute_family,
                 async_index);
    }
}

void Instance::CreateAllocator() {
    const VmaVulkanFunctions functions{
        .vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr,
        .vkGetDeviceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr,
    };

    if (config_.vma_block_bytes != 0ull) {
        vma_block_size_ = config_.vma_block_bytes;
    } else {
        const s64 mb = bine_env_int(config_.env_ops, "BB_VMA_BLOCK_MB", 64ll);
        vma_block_size_ = static_cast<u64>(std::max<s64>(1ll, mb)) << 20;
    }

    const VmaDeviceMemoryCallbacks callbacks{
        .pfnAllocate = [](VmaAllocator, uint32_t mem_type, VkDeviceMemory memory, VkDeviceSize size,
                          void* user_ptr) {
            const auto* self = static_cast<const Instance*>(user_ptr);
            if (self == nullptr) {
                return;
            }
            const bool print_stacks = ResolveTriState(self->config_.big_alloc_stacks,
                                                      self->config_.env_ops,
                                                      "BB_BIG_ALLOC_STACKS", false);
#if defined(__GLIBC__)
            static std::atomic<u32> stacks_printed{0};
            if (print_stacks && size >= (VkDeviceSize{64} << 20) && size != self->vma_block_size_ &&
                stacks_printed.fetch_add(1, std::memory_order_relaxed) < 60) {
                void* frames[24];
                const int depth = backtrace(frames, 24);
                std::printf("Big allocation: %llu MiB, from:\n",
                            static_cast<unsigned long long>(size >> 20));
                std::fflush(stdout);
                backtrace_symbols_fd(frames, depth, 1);
            }
#else
            (void)print_stacks;
#endif
            if (self->config_.on_device_memory_event != nullptr) {
                self->config_.on_device_memory_event(
                    self->config_.user_data, mem_type,
                    static_cast<BineGpuVkDeviceMemory>(memory), size, 1, self->vma_block_size_);
            }
        },
        .pfnFree = [](VmaAllocator, uint32_t mem_type, VkDeviceMemory memory, VkDeviceSize size,
                      void* user_ptr) {
            const auto* self = static_cast<const Instance*>(user_ptr);
            if (self != nullptr && self->config_.on_device_memory_event != nullptr) {
                self->config_.on_device_memory_event(
                    self->config_.user_data, mem_type,
                    static_cast<BineGpuVkDeviceMemory>(memory), size, 0, self->vma_block_size_);
            }
        },
        .pUserData = this,
    };

    const u32 target_api =
        config_.target_api_version != 0u ? config_.target_api_version : TargetVulkanApiVersion;
    const VmaAllocatorCreateInfo info{
        .flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT,
        .physicalDevice = physical_device,
        .device = raw_device_,
        .preferredLargeHeapBlockSize = vma_block_size_,
        .pDeviceMemoryCallbacks = &callbacks,
        .pVulkanFunctions = &functions,
        .instance = raw_instance_,
        .vulkanApiVersion = target_api,
    };
    Check<"create the memory allocator">(vk::Result(vmaCreateAllocator(&info, &allocator)),
                                         config_.on_device_lost, config_.user_data);
    g_stats_instance.store(this, std::memory_order_release);
}

void Instance::QueryVmaDeviceUsage(u64& out_block_bytes, u64& out_allocation_bytes) const noexcept {
    out_block_bytes = 0;
    out_allocation_bytes = 0;
    if (allocator == nullptr) {
        return;
    }
    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
    vmaGetHeapBudgets(allocator, budgets.data());
    for (u32 heap = 0; heap < memory_properties.memoryHeapCount; ++heap) {
        if (memory_properties.memoryHeaps[heap].flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
            out_block_bytes += budgets[heap].statistics.blockBytes;
            out_allocation_bytes += budgets[heap].statistics.allocationBytes;
        }
    }
}

void Instance::QueryVmaDeviceBudget(u64& out_usage_bytes, u64& out_budget_bytes) const noexcept {
    out_usage_bytes = 0;
    out_budget_bytes = 0;
    if (allocator == nullptr) {
        return;
    }
    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
    vmaGetHeapBudgets(allocator, budgets.data());
    for (u32 heap = 0; heap < memory_properties.memoryHeapCount; ++heap) {
        if (memory_properties.memoryHeaps[heap].flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
            out_usage_bytes += budgets[heap].usage;
            out_budget_bytes += budgets[heap].budget;
        }
    }
}

void VmaDeviceUsage(u64& block_bytes, u64& allocation_bytes) {
    block_bytes = 0;
    allocation_bytes = 0;
    if (const Instance* inst = g_stats_instance.load(std::memory_order_acquire)) {
        inst->QueryVmaDeviceUsage(block_bytes, allocation_bytes);
    }
}

void VmaDeviceBudget(u64& usage_bytes, u64& budget_bytes) {
    usage_bytes = 0;
    budget_bytes = 0;
    if (const Instance* inst = g_stats_instance.load(std::memory_order_acquire)) {
        inst->QueryVmaDeviceBudget(usage_bytes, budget_bytes);
    }
}

void Instance::ComputeMemoryBudget() {
    vk::PhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    vk::PhysicalDeviceMemoryProperties2 props{.pNext = ext.memory_budget ? &budget : nullptr};
    physical_device.getMemoryProperties2(&props);
    const auto& heaps = props.memoryProperties;
    u64 initial_usage = 0;
    u64 local_memory = 0;
    for (u32 i = 0; i < heaps.memoryHeapCount; ++i) {
        const bool local = bool(heaps.memoryHeaps[i].flags & vk::MemoryHeapFlagBits::eDeviceLocal);
        if (!local && !is_integrated_) {
            continue;
        }
        counted_heaps.push_back(i);
        local_memory += local ? heaps.memoryHeaps[i].size : 0;
        if (ext.memory_budget) {
            initial_usage += budget.heapUsage[i];
            total_memory_budget += budget.heapBudget[i];
        } else {
            total_memory_budget += heaps.memoryHeaps[i].size;
        }
    }
    if (vram_limit_bytes_ != 0ull) {
        total_memory_budget = std::min(total_memory_budget, vram_limit_bytes_);
    }
    if (!is_integrated_) {
        total_memory_budget -= std::min<u64>(total_memory_budget / 8, 1_GB);
        return;
    }
    const s64 available = s64(total_memory_budget - initial_usage);
    total_memory_budget = u64(std::max<s64>(available - s64(8_GB), s64(local_memory)));
}

u64 Instance::GetDeviceMemoryUsage() const {
    if (!physical_device) {
        return 0ull;
    }
    vk::PhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    vk::PhysicalDeviceMemoryProperties2 props{.pNext = &budget};
    physical_device.getMemoryProperties2(&props);
    u64 usage = 0;
    for (const u32 heap : counted_heaps) {
        usage += budget.heapUsage[heap];
    }
    return usage;
}

u64 Instance::GetDeviceMemoryBudgetNow() const {
    if (!physical_device) {
        return total_memory_budget;
    }
    vk::PhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    vk::PhysicalDeviceMemoryProperties2 props{.pNext = &budget};
    physical_device.getMemoryProperties2(&props);
    u64 total = 0;
    for (const u32 heap : counted_heaps) {
        total += budget.heapBudget[heap];
    }
    return vram_limit_bytes_ != 0ull ? std::min(total, vram_limit_bytes_) : total;
}

void Instance::ReadFormats() {
    const auto read_fmt = [&](vk::Format fmt) {
        if (!format_features.contains(fmt)) {
            vk::FormatProperties3 props3{};
            vk::FormatProperties2 props2{.pNext = &props3};
            physical_device.getFormatProperties2(fmt, &props2);
            vk::FormatFeatureFlags2 feats = props3.optimalTilingFeatures | props3.bufferFeatures;
            if (imitate_nvidia_) {
                feats &= ~NvidiaMissingFeatures(fmt);
            }
            format_features.emplace(fmt, feats);
        }
    };

    if (config_.format_requirements != nullptr && config_.format_requirement_count != 0u) {
        for (u32 i = 0; i < config_.format_requirement_count; ++i) {
            read_fmt(static_cast<vk::Format>(config_.format_requirements[i].vk_format));
        }
    }
    for (const auto fmt :
         {vk::Format::eR8G8Unorm, vk::Format::eR8Unorm, vk::Format::eD32SfloatS8Uint,
          vk::Format::eD24UnormS8Uint, vk::Format::eB8G8R8A8Srgb, vk::Format::eB8G8R8A8Unorm,
          vk::Format::eA2R10G10B10UnormPack32}) {
        read_fmt(fmt);
    }

    vk::PhysicalDeviceImageFormatInfo2 view_info{};
    view_info.format = vk::Format::eBc1RgbaUnormBlock;
    view_info.type = vk::ImageType::e2D;
    view_info.tiling = vk::ImageTiling::eOptimal;
    view_info.usage = vk::ImageUsageFlagBits::eSampled;
    view_info.flags = vk::ImageCreateFlagBits::eBlockTexelViewCompatible;
    const vk::ResultValue<vk::ImageFormatProperties2> block_view =
        physical_device.getImageFormatProperties2(view_info);
    block_texel_view = (block_view.result == vk::Result::eSuccess);

    if (config_.format_requirements != nullptr && config_.format_requirement_count != 0u) {
        for (u32 i = 0; i < config_.format_requirement_count; ++i) {
            const auto& req = config_.format_requirements[i];
            const auto fmt = static_cast<vk::Format>(req.vk_format);
            const auto flags = static_cast<vk::FormatFeatureFlags2>(req.required_features2);
            if (!IsFormatSupported(fmt, flags)) {
                if (req.category == 1u) {
                    LOG_WARNING(Render_Vulkan, "Depth format {} (z {}, stencil {}) lacks {}",
                                vk::to_string(fmt), req.format_tag_a, req.format_tag_b,
                                vk::to_string(flags & ~FormatFeatures(fmt)));
                } else {
                    LOG_WARNING(Render_Vulkan, "Format {} (data {}, number {}) lacks {}",
                                vk::to_string(fmt), req.format_tag_a, req.format_tag_b,
                                vk::to_string(flags & ~FormatFeatures(fmt)));
                }
            }
        }
    }
}

vk::ResultValue<vk::ImageFormatProperties2> Instance::GetImageFormatProperties(
    vk::Format format, vk::ImageType type, vk::ImageTiling tiling, vk::ImageUsageFlags usage,
    vk::ImageCreateFlags flags) const {
    const ImageFormatKey key{format, type, tiling, usage, flags};
    {
        std::scoped_lock lock{image_format_mutex};
        if (const auto it = image_format_cache.find(key); it != image_format_cache.end()) {
            vk::ImageFormatProperties2 props{};
            props.imageFormatProperties = it->second.properties;
            return {it->second.result, std::move(props)};
        }
    }
    auto answer = physical_device.getImageFormatProperties2(vk::PhysicalDeviceImageFormatInfo2{
        .format = format,
        .type = type,
        .tiling = tiling,
        .usage = usage,
        .flags = flags,
    });
    if (answer.result == vk::Result::eSuccess ||
        answer.result == vk::Result::eErrorFormatNotSupported) {
        const ImageFormatValue value{.result = answer.result,
                                     .properties = answer.value.imageFormatProperties};
        std::scoped_lock lock{image_format_mutex};
        image_format_cache.try_emplace(key, value);
    }
    return answer;
}

vk::FormatFeatureFlags2 Instance::FormatFeatures(vk::Format format) const {
    if (const auto it = format_features.find(format); it != format_features.end()) {
        return it->second;
    }
    if (!physical_device) {
        return {};
    }
    vk::FormatProperties3 props3{};
    vk::FormatProperties2 props2{.pNext = &props3};
    physical_device.getFormatProperties2(format, &props2);
    vk::FormatFeatureFlags2 feats = props3.optimalTilingFeatures | props3.bufferFeatures;
    if (imitate_nvidia_) {
        feats &= ~NvidiaMissingFeatures(format);
    }
    return feats;
}

bool Instance::IsFormatSupported(vk::Format format, vk::FormatFeatureFlags2 flags) const {
    return format == vk::Format::eUndefined || (FormatFeatures(format) & flags) == flags;
}

vk::Format Instance::GetSupportedFormat(vk::Format format, vk::FormatFeatureFlags2 flags) const {
    if (IsFormatSupported(format, flags)) [[likely]] {
        return format;
    }
    const auto first_supported = [&](std::initializer_list<vk::Format> candidates) {
        for (const auto candidate : candidates) {
            if (IsFormatSupported(candidate, flags)) {
                return candidate;
            }
        }
        return format;
    };
    switch (format) {
    case vk::Format::eD16UnormS8Uint:
        return first_supported({vk::Format::eD24UnormS8Uint, vk::Format::eD32SfloatS8Uint});
    case vk::Format::eR8Srgb:
        return first_supported({vk::Format::eR8Unorm});
    case vk::Format::eR8G8Srgb:
        return first_supported({vk::Format::eR8G8Unorm});
    default:
        return format;
    }
}

void Instance::CopyConfigPointers() {
    if (config_.log_sink != nullptr && config_.log_sink->struct_size >= 8u &&
        config_.log_sink->abi_version == BINE_BASE_ABI_VERSION) {
        bine_log_sink_init(&owned_log_sink_);
        std::memcpy(&owned_log_sink_, config_.log_sink,
                    std::min<std::size_t>(sizeof(owned_log_sink_), config_.log_sink->struct_size));
        owned_log_sink_.struct_size = static_cast<uint32_t>(sizeof(owned_log_sink_));
        has_log_sink_ = true;
        config_.log_sink = &owned_log_sink_;
    } else {
        config_.log_sink = nullptr;
    }

    if (config_.env_ops != nullptr && config_.env_ops->struct_size >= 8u &&
        config_.env_ops->abi_version == BINE_BASE_ABI_VERSION) {
        bine_env_ops_init(&owned_env_ops_);
        std::memcpy(&owned_env_ops_, config_.env_ops,
                    std::min<std::size_t>(sizeof(owned_env_ops_), config_.env_ops->struct_size));
        owned_env_ops_.struct_size = static_cast<uint32_t>(sizeof(owned_env_ops_));
        has_env_ops_ = true;
        config_.env_ops = &owned_env_ops_;
    } else {
        config_.env_ops = nullptr;
    }
}

void Instance::FillCaps(BineVkDeviceCaps& out) const noexcept {
    bine_vk_device_caps_init(&out);
    out.instance = static_cast<BineGpuVkInstance>(static_cast<VkInstance>(raw_instance_));
    out.physical_device =
        static_cast<BineGpuVkPhysicalDevice>(static_cast<VkPhysicalDevice>(physical_device));
    out.device = static_cast<BineGpuVkDevice>(static_cast<VkDevice>(raw_device_));
    out.allocator = reinterpret_cast<BineGpuVmaAllocator>(allocator);
    out.graphics_queue = static_cast<BineGpuVkQueue>(static_cast<VkQueue>(graphics_queue));
    out.present_queue = static_cast<BineGpuVkQueue>(static_cast<VkQueue>(graphics_queue));
    out.readback_queue = static_cast<BineGpuVkQueue>(static_cast<VkQueue>(readback_queue));
    out.async_compute_queue =
        static_cast<BineGpuVkQueue>(static_cast<VkQueue>(async_compute_queue));
    out.get_instance_proc_addr = get_instance_proc_addr_;
    out.get_device_proc_addr = get_device_proc_addr_;
    out.graphics_family = graphics_family;
    out.present_family = graphics_family;
    out.readback_family = readback_family;
    out.compute_family = compute_family;
    out.vendor_id = properties.vendorID;
    out.device_id = properties.deviceID;
    out.api_version = properties.apiVersion;
    out.driver_version = properties.driverVersion;
    out.device_type = static_cast<u32>(properties.deviceType);
    out.driver_id = static_cast<u32>(driver_id);
    out.native_subgroup_size = vk11_props.subgroupSize;
    out.subgroup_size = subgroup_size;
    out.min_subgroup_size = vk13_props.minSubgroupSize;
    out.max_subgroup_size = vk13_props.maxSubgroupSize;
    out.required_subgroup_size_stages =
        static_cast<u32>(static_cast<VkShaderStageFlags>(vk13_props.requiredSubgroupSizeStages));
    out.max_compute_shared_memory_size = properties.limits.maxComputeSharedMemorySize;
    out.max_sampler_anisotropy = properties.limits.maxSamplerAnisotropy;
    out.max_sampler_lod_bias = properties.limits.maxSamplerLodBias;
    out.non_coherent_atom_size = properties.limits.nonCoherentAtomSize;
    out.min_storage_buffer_offset_alignment = properties.limits.minStorageBufferOffsetAlignment;
    out.min_uniform_buffer_offset_alignment = properties.limits.minUniformBufferOffsetAlignment;
    out.total_memory_budget = total_memory_budget;
    out.max_push_descriptors = max_push_descriptors;
    out.max_push_constants_size = properties.limits.maxPushConstantsSize;
    out.max_multi_draw_count = max_multi_draw_count;
    out.max_sampler_allocation_count = GetMaxSamplerAllocationCount();
    out.max_framebuffer_width = properties.limits.maxFramebufferWidth;
    out.max_framebuffer_height = properties.limits.maxFramebufferHeight;
    out.max_viewport_width = properties.limits.maxViewportDimensions[0];
    out.max_viewport_height = properties.limits.maxViewportDimensions[1];
    out.max_vertex_input_binding_stride = properties.limits.maxVertexInputBindingStride;
    out.depth_sample_counts = static_cast<u32>(static_cast<VkSampleCountFlags>(GetDepthSampleCounts()));
    out.color_sample_counts = static_cast<u32>(static_cast<VkSampleCountFlags>(GetColorSampleCounts()));

    u64 feat = 0;
    const auto set_f = [&feat](bool cond, u64 bit) noexcept {
        if (cond) {
            feat |= bit;
        }
    };
    set_f(IsStorageImageWriteWithoutFormatEnabled(), BINE_VK_FEAT_STORAGE_IMAGE_WRITE_WITHOUT_FMT);
    set_f(IsAnisotropicFilteringSupported(), BINE_VK_FEAT_SAMPLER_ANISOTROPY);
    set_f(IsDepthBoundsSupported(), BINE_VK_FEAT_DEPTH_BOUNDS);
    set_f(IsShaderInt16Supported(), BINE_VK_FEAT_SHADER_INT16);
    set_f(IsShaderInt64Supported(), BINE_VK_FEAT_SHADER_INT64);
    set_f(IsShaderFloat64Supported(), BINE_VK_FEAT_SHADER_FLOAT64);
    set_f(SupportsBindless(), BINE_VK_FEAT_BINDLESS);
    set_f(SupportsBufferDeviceAddress(), BINE_VK_FEAT_BUFFER_DEVICE_ADDRESS);
    set_f(HasBufferAddressReplay(), BINE_VK_FEAT_BUFFER_ADDRESS_REPLAY);
    set_f(SupportsShaderDrawParameters(), BINE_VK_FEAT_SHADER_DRAW_PARAMETERS);
    set_f(IsOcclusionQueryPrecise(), BINE_VK_FEAT_OCCLUSION_QUERY_PRECISE);
    set_f(IsInheritedQueriesSupported(), BINE_VK_FEAT_INHERITED_QUERIES);
    set_f(IsGeometryStageSupported(), BINE_VK_FEAT_GEOMETRY_SHADER);
    set_f(IsTessellationSupported(), BINE_VK_FEAT_TESSELLATION_SHADER);
    set_f(IsLogicOpSupported(), BINE_VK_FEAT_LOGIC_OP);
    set_f(IsShaderFloat16Supported(), BINE_VK_FEAT_SHADER_FLOAT16);
    set_f(IsShaderInt8Supported(), BINE_VK_FEAT_SHADER_INT8);
    set_f(IsBufferInt64AtomicsSupported(), BINE_VK_FEAT_BUFFER_INT64_ATOMICS);
    set_f(IsSharedInt64AtomicsSupported(), BINE_VK_FEAT_SHARED_INT64_ATOMICS);
    set_f(IsSubgroupSizeControlEnabled(), BINE_VK_FEAT_SUBGROUP_SIZE_CONTROL);
    set_f(vk13_features.computeFullSubgroups != 0, BINE_VK_FEAT_COMPUTE_FULL_SUBGROUPS);
    set_f(vk12_features.storageBuffer8BitAccess != 0, BINE_VK_FEAT_STORAGE_BUFFER_8BIT);
    set_f(vk13_features.shaderIntegerDotProduct != 0, BINE_VK_FEAT_SHADER_INTEGER_DOT_PRODUCT);
    set_f(features.shaderStorageImageExtendedFormats != 0,
          BINE_VK_FEAT_STORAGE_IMAGE_EXTENDED_FORMATS);
    set_f(vk12_features.vulkanMemoryModel != 0, BINE_VK_FEAT_VULKAN_MEMORY_MODEL);
    set_f(IsRobustBufferAccess2Enabled(), BINE_VK_FEAT_ROBUST_BUFFER_ACCESS2);
    set_f(IsBlockTexelViewSupported(), BINE_VK_FEAT_BLOCK_TEXEL_VIEW);
    set_f(gpl_fast_linking, BINE_VK_FEAT_GPL_FAST_LINKING);
    set_f(gpl_independent_interpolation, BINE_VK_FEAT_GPL_INDEPENDENT_INTERPOLATION);
    set_f(IsBufferMarker2Supported(), BINE_VK_FEAT_BUFFER_MARKER_2);
    set_f(list_restart, BINE_VK_FEAT_LIST_RESTART);
    set_f(patch_list_restart, BINE_VK_FEAT_PATCH_LIST_RESTART);
    set_f(view_2d_of_3d, BINE_VK_FEAT_VIEW_2D_OF_3D);
    set_f(subgroup_clock, BINE_VK_FEAT_SUBGROUP_CLOCK);
    set_f(derivatives_linear, BINE_VK_FEAT_DERIVATIVES_LINEAR);
    set_f(workgroup_layout_16bit, BINE_VK_FEAT_WORKGROUP_LAYOUT_16BIT);
    set_f(atomic_float_buffer_minmax, BINE_VK_FEAT_ATOMIC_FLOAT_BUFFER_MINMAX);
    set_f(atomic_float_image_minmax, BINE_VK_FEAT_ATOMIC_FLOAT_IMAGE_MINMAX);
    set_f(dynamic_color_write_mask, BINE_VK_FEAT_DYNAMIC_COLOR_WRITE_MASK);
    set_f(dynamic_depth_clip_enable, BINE_VK_FEAT_DYNAMIC_DEPTH_CLIP_ENABLE);
    set_f(dynamic_depth_clamp_enable, BINE_VK_FEAT_DYNAMIC_DEPTH_CLAMP_ENABLE);
    set_f(dynamic_depth_clip_negative_one_to_one, BINE_VK_FEAT_DYNAMIC_DEPTH_CLIP_NEG_ONE_ONE);
    set_f(dynamic_polygon_mode, (1ull << 46));
    set_f(dynamic_provoking_vertex_mode, (1ull << 47));
    set_f(IsValidationEnabled(), BINE_VK_FEAT_VALIDATION_ENABLED);
    set_f(EmulatesNvidiaLimits(), BINE_VK_FEAT_EMULATES_NV_LIMITS);
    set_f(IsIntegrated(), BINE_VK_FEAT_IS_INTEGRATED);
    set_f(IsAmdGfx8(), BINE_VK_FEAT_IS_AMD_GFX8);
    out.core_feature_flags = feat;

    u64 ext_bits = 0;
    const auto set_e = [&ext_bits](bool cond, u64 bit) noexcept {
        if (cond) {
            ext_bits |= bit;
        }
    };
    set_e(ext.maintenance_5, BINE_VK_EXT_MAINTENANCE_5);
    set_e(ext.maintenance_7, BINE_VK_EXT_MAINTENANCE_7);
    set_e(ext.maintenance_8, BINE_VK_EXT_MAINTENANCE_8);
    set_e(ext.buffer_marker, BINE_VK_EXT_BUFFER_MARKER);
    set_e(ext.feedback_loop, BINE_VK_EXT_FEEDBACK_LOOP);
    set_e(ext.depth_range_unrestricted, BINE_VK_EXT_DEPTH_RANGE_UNRESTRICTED);
    set_e(ext.dynamic_state_3, BINE_VK_EXT_DYNAMIC_STATE_3);
    set_e(ext.dynamic_rendering_unused_attachments, BINE_VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACH);
    set_e(ext.custom_border_color, BINE_VK_EXT_CUSTOM_BORDER_COLOR);
    set_e(ext.depth_clip_control, BINE_VK_EXT_DEPTH_CLIP_CONTROL);
    set_e(ext.depth_clip_enable, BINE_VK_EXT_DEPTH_CLIP_ENABLE);
    set_e(ext.vertex_input_dynamic_state, BINE_VK_EXT_VERTEX_INPUT_DYNAMIC_STATE);
    set_e(ext.graphics_pipeline_library, BINE_VK_EXT_GRAPHICS_PIPELINE_LIBRARY);
    set_e(ext.multi_draw, BINE_VK_EXT_MULTI_DRAW);
    set_e(ext.list_restart, BINE_VK_EXT_LIST_RESTART);
    set_e(ext.explicit_vertex_parameter, BINE_VK_EXT_EXPLICIT_VERTEX_PARAMETER);
    set_e(ext.barycentric, BINE_VK_EXT_BARYCENTRIC);
    set_e(ext.provoking_vertex, BINE_VK_EXT_PROVOKING_VERTEX);
    set_e(ext.stencil_export, BINE_VK_EXT_STENCIL_EXPORT);
    set_e(ext.image_load_store_lod, BINE_VK_EXT_IMAGE_LOAD_STORE_LOD);
    set_e(ext.amd_gcn_shader, BINE_VK_EXT_AMD_GCN_SHADER);
    set_e(ext.trinary_minmax, BINE_VK_EXT_TRINARY_MINMAX);
    set_e(ext.nv_mixed_samples, BINE_VK_EXT_NV_MIXED_SAMPLES);
    set_e(ext.amd_mixed_samples, BINE_VK_EXT_AMD_MIXED_SAMPLES);
    set_e(ext.atomic_float, BINE_VK_EXT_ATOMIC_FLOAT);
    set_e(ext.atomic_float2, BINE_VK_EXT_ATOMIC_FLOAT2);
    set_e(ext.workgroup_layout, BINE_VK_EXT_WORKGROUP_LAYOUT);
    set_e(ext.view_2d_of_3d, BINE_VK_EXT_VIEW_2D_OF_3D);
    set_e(ext.image_view_min_lod, BINE_VK_EXT_IMAGE_VIEW_MIN_LOD);
    set_e(ext.memory_budget, BINE_VK_EXT_MEMORY_BUDGET);
    set_e(ext.device_fault, BINE_VK_EXT_DEVICE_FAULT);
    set_e(ext.memory_fd, BINE_VK_EXT_MEMORY_FD);
    set_e(ext.dma_buf, BINE_VK_EXT_DMA_BUF);
    set_e(ext.memory_host, BINE_VK_EXT_MEMORY_HOST);
    set_e(ext.guest_uncached, BINE_VK_EXT_GUEST_UNCACHED);
    set_e(ext.compute_derivatives, BINE_VK_EXT_COMPUTE_DERIVATIVES);
    set_e(ext.mixed_float_dot, BINE_VK_EXT_MIXED_FLOAT_DOT);
    set_e(ext.cooperative_matrix, BINE_VK_EXT_COOPERATIVE_MATRIX);
    set_e(ext.float8, BINE_VK_EXT_FLOAT8);
    set_e(ext.shader_clock, BINE_VK_EXT_SHADER_CLOCK);
    set_e(ext.present_id, BINE_VK_EXT_PRESENT_ID);
    set_e(ext.low_latency2, BINE_VK_EXT_LOW_LATENCY2);
    set_e(ext.anti_lag, BINE_VK_EXT_ANTI_LAG);
    set_e(ext.descriptor_heap, BINE_VK_EXT_DESCRIPTOR_HEAP);
    out.ext_flags = ext_bits;

    std::memcpy(out.device_name, properties.deviceName.data(),
                std::min<std::size_t>(sizeof(out.device_name) - 1, properties.deviceName.size()));
    out.device_name[sizeof(out.device_name) - 1] = '\0';
}

void Instance::CopyVkStructs(void* out_vk_props, std::size_t vk_props_size, void* out_vk_mem_props,
                             std::size_t vk_mem_props_size, void* out_vk12_props,
                             std::size_t vk12_props_size) const noexcept {
    if (out_vk_props != nullptr && vk_props_size == sizeof(VkPhysicalDeviceProperties)) {
        const VkPhysicalDeviceProperties raw_props = properties;
        std::memcpy(out_vk_props, &raw_props, sizeof(raw_props));
    }
    if (out_vk_mem_props != nullptr &&
        vk_mem_props_size == sizeof(VkPhysicalDeviceMemoryProperties)) {
        const VkPhysicalDeviceMemoryProperties raw_mem = memory_properties;
        std::memcpy(out_vk_mem_props, &raw_mem, sizeof(raw_mem));
    }
    if (out_vk12_props != nullptr &&
        vk12_props_size == sizeof(VkPhysicalDeviceVulkan12Properties)) {
        const VkPhysicalDeviceVulkan12Properties raw_vk12 = vk12_props;
        std::memcpy(out_vk12_props, &raw_vk12, sizeof(raw_vk12));
    }
}

} // namespace BineCore::Vulkan
