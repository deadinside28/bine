// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine vulkan: platform-neutral Vulkan instance, physical/logical device selection, queue families,
// VMA allocator, capability queries, and format feature caching.
#pragma once

#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "bine/base.h"
#include "bine/gpu_vulkan_abi.h"
#include "common/types.h"
#include "vulkan/platform.h"

VK_DEFINE_HANDLE(VmaAllocator)

namespace BineCore::Vulkan {

class Instance {
public:
    explicit Instance(const BineVkInstanceConfig& config);
    [[nodiscard]] static std::unique_ptr<Instance> WrapExternal(
        const BineVkExternalDeviceDesc& desc,
        const BineVkInstanceConfig* optional_config = nullptr);
    ~Instance();

    Instance(const Instance&) = delete;
    Instance& operator=(const Instance&) = delete;

    [[nodiscard]] vk::Instance GetInstance() const noexcept {
        return raw_instance_;
    }
    [[nodiscard]] vk::Device GetDevice() const noexcept {
        return raw_device_;
    }
    [[nodiscard]] vk::PhysicalDevice GetPhysicalDevice() const noexcept {
        return physical_device;
    }
    [[nodiscard]] VmaAllocator GetAllocator() const noexcept {
        return allocator;
    }
    [[nodiscard]] PFN_vkGetInstanceProcAddr GetInstanceProcAddr() const noexcept {
        return get_instance_proc_addr_;
    }
    [[nodiscard]] PFN_vkGetDeviceProcAddr GetDeviceProcAddr() const noexcept {
        return get_device_proc_addr_;
    }

    [[nodiscard]] const BineEnvOps* GetEnvOps() const noexcept {
        return config_.env_ops;
    }
    [[nodiscard]] BineVkDeviceLostFn GetDeviceLostCallback() const noexcept {
        return config_.on_device_lost;
    }
    [[nodiscard]] void* GetCallbackUserData() const noexcept {
        return config_.user_data;
    }
    void NotifyDeviceLost(const char* context) const noexcept {
        if (config_.on_device_lost != nullptr) {
            config_.on_device_lost(config_.user_data, context);
        }
    }

    void FillCaps(BineVkDeviceCaps& out_caps) const noexcept;
    void CopyVkStructs(void* out_vk_props, std::size_t vk_props_size, void* out_vk_mem_props,
                       std::size_t vk_mem_props_size, void* out_vk12_props,
                       std::size_t vk12_props_size) const noexcept;

    // Queues.
    static constexpr u32 NoFamily = ~0u;
    [[nodiscard]] u32 GetGraphicsQueueFamilyIndex() const noexcept {
        return graphics_family;
    }
    [[nodiscard]] u32 GetPresentQueueFamilyIndex() const noexcept {
        return graphics_family;
    }
    [[nodiscard]] vk::Queue GetGraphicsQueue() const noexcept {
        return graphics_queue;
    }
    [[nodiscard]] vk::Queue GetPresentQueue() const noexcept {
        return graphics_queue;
    }
    [[nodiscard]] vk::Queue GetReadbackQueue() const noexcept {
        return readback_queue;
    }
    [[nodiscard]] u32 GetReadbackQueueFamilyIndex() const noexcept {
        return readback_family;
    }
    [[nodiscard]] vk::Queue GetAsyncComputeQueue() const noexcept {
        return async_compute_queue;
    }
    [[nodiscard]] u32 GetComputeQueueFamilyIndex() const noexcept {
        return compute_family;
    }
    [[nodiscard]] std::mutex& AsyncComputeMutex() const noexcept {
        return async_compute_mutex;
    }

    [[nodiscard]] const vk::PhysicalDeviceProperties& GetProperties() const noexcept {
        return properties;
    }
    [[nodiscard]] u32 GetVendorID() const noexcept {
        return properties.vendorID;
    }
    [[nodiscard]] vk::DriverId GetDriverID() const noexcept {
        return driver_id;
    }
    [[nodiscard]] u32 ApiVersion() const noexcept {
        return properties.apiVersion;
    }
    [[nodiscard]] bool IsAmdGfx8() const noexcept {
        if (properties.vendorID != 0x1002) {
            return false;
        }
        const std::string_view name{properties.deviceName.data()};
        for (const std::string_view chip :
             {"POLARIS", "TONGA", "FIJI", "ICELAND", "CARRIZO", "STONEY", "VEGAM"}) {
            if (name.find(chip) != std::string_view::npos) {
                return true;
            }
        }
        return false;
    }
    [[nodiscard]] bool IsIntegrated() const noexcept {
        return is_integrated_;
    }

    // Limits & wave sizing.
    [[nodiscard]] float MaxSamplerAnisotropy() const noexcept {
        return properties.limits.maxSamplerAnisotropy;
    }
    [[nodiscard]] float MaxSamplerLodBias() const noexcept {
        return properties.limits.maxSamplerLodBias;
    }
    [[nodiscard]] u32 MaxComputeSharedMemorySize() const noexcept {
        return properties.limits.maxComputeSharedMemorySize;
    }
    [[nodiscard]] u32 SubgroupSize() const noexcept {
        return subgroup_size;
    }
    [[nodiscard]] u32 SubgroupSize(vk::ShaderStageFlagBits stage) const noexcept {
        const u32 forced = ForcedWaveSize(stage);
        if (forced != 0) {
            return forced;
        }
        if (emulates_nv_limits) {
            return IsSubgroupSize32Supported(stage) ? 32u : vk11_props.subgroupSize;
        }
        return IsSubgroupSize64Supported(stage) ? 64u : vk11_props.subgroupSize;
    }
    [[nodiscard]] u32 ForcedWaveSize(vk::ShaderStageFlagBits stage) const noexcept;
    [[nodiscard]] bool ForcesComputeWave64(u64 program_hash) const noexcept;
    [[nodiscard]] u32 ComputeSubgroupSize(u64 program_hash) const noexcept;
    [[nodiscard]] bool CanAutoWave32(vk::ShaderStageFlagBits stage) const noexcept {
        return ForcedWaveSize(stage) == 0 && !emulates_nv_limits && SubgroupSize(stage) != 32u &&
               IsSubgroupSize32Supported(stage);
    }
    [[nodiscard]] bool CanAutoComputeWave32(u64 program_hash) const noexcept {
        return !ForcesComputeWave64(program_hash) &&
               CanAutoWave32(vk::ShaderStageFlagBits::eCompute);
    }
    [[nodiscard]] vk::DeviceSize NonCoherentAtomSize() const noexcept {
        return properties.limits.nonCoherentAtomSize;
    }
    [[nodiscard]] vk::DeviceSize StorageMinAlignment() const noexcept {
        return properties.limits.minStorageBufferOffsetAlignment;
    }
    [[nodiscard]] vk::DeviceSize UniformMinAlignment() const noexcept {
        return properties.limits.minUniformBufferOffsetAlignment;
    }
    [[nodiscard]] u32 MaxPushDescriptors() const noexcept {
        return max_push_descriptors;
    }
    [[nodiscard]] u32 MaxPushConstants() const noexcept {
        return properties.limits.maxPushConstantsSize;
    }
    [[nodiscard]] u32 GetMaxFramebufferHeight() const noexcept {
        return properties.limits.maxFramebufferHeight;
    }
    [[nodiscard]] u32 GetMaxFramebufferWidth() const noexcept {
        return properties.limits.maxFramebufferWidth;
    }
    [[nodiscard]] u32 GetMaxViewportHeight() const noexcept {
        return properties.limits.maxViewportDimensions[1];
    }
    [[nodiscard]] u32 GetMaxViewportWidth() const noexcept {
        return properties.limits.maxViewportDimensions[0];
    }
    [[nodiscard]] u32 GetMaxVertexInputBindingStride() const noexcept {
        return properties.limits.maxVertexInputBindingStride;
    }
    [[nodiscard]] u32 GetMaxSamplerAllocationCount() const noexcept {
        const u32 reported = properties.limits.maxSamplerAllocationCount;
        constexpr vk::DriverId kKosmickrisp = static_cast<vk::DriverId>(28);
        return driver_id == kKosmickrisp ? 1024u : reported;
    }
    [[nodiscard]] vk::SampleCountFlags GetDepthSampleCounts() const noexcept {
        return properties.limits.framebufferDepthSampleCounts &
               properties.limits.framebufferStencilSampleCounts;
    }
    [[nodiscard]] vk::SampleCountFlags GetColorSampleCounts() const noexcept {
        return properties.limits.framebufferColorSampleCounts;
    }
    [[nodiscard]] const vk::PhysicalDeviceMemoryProperties& GetMemoryProperties() const noexcept {
        return memory_properties;
    }
    [[nodiscard]] const vk::PhysicalDeviceVulkan12Properties& GetVk12Properties() const noexcept {
        return vk12_props;
    }

    // Core features.
    [[nodiscard]] bool IsStorageImageWriteWithoutFormatEnabled() const noexcept {
        return features.shaderStorageImageWriteWithoutFormat;
    }
    [[nodiscard]] bool IsAnisotropicFilteringSupported() const noexcept {
        return features.samplerAnisotropy;
    }
    [[nodiscard]] bool IsDepthBoundsSupported() const noexcept {
        return features.depthBounds;
    }
    [[nodiscard]] bool IsShaderInt16Supported() const noexcept {
        return features.shaderInt16;
    }
    [[nodiscard]] bool IsShaderInt64Supported() const noexcept {
        return features.shaderInt64;
    }
    [[nodiscard]] bool IsShaderFloat64Supported() const noexcept {
        return features.shaderFloat64;
    }
    [[nodiscard]] bool SupportsBindless() const noexcept {
        return bindless;
    }
    [[nodiscard]] bool SupportsBufferDeviceAddress() const noexcept {
        return vk12_features.bufferDeviceAddress;
    }
    [[nodiscard]] bool SupportsShaderDrawParameters() const noexcept {
        return vk11_features.shaderDrawParameters;
    }
    [[nodiscard]] bool IsOcclusionQueryPrecise() const noexcept {
        return features.occlusionQueryPrecise;
    }
    [[nodiscard]] bool IsInheritedQueriesSupported() const noexcept {
        return features.inheritedQueries;
    }
    [[nodiscard]] bool IsGeometryStageSupported() const noexcept {
        return features.geometryShader;
    }
    [[nodiscard]] bool IsTessellationSupported() const noexcept {
        return features.tessellationShader;
    }
    [[nodiscard]] bool IsLogicOpSupported() const noexcept {
        return features.logicOp;
    }
    [[nodiscard]] bool IsShaderFloat16Supported() const noexcept {
        return vk12_features.shaderFloat16;
    }
    [[nodiscard]] bool HasLowLatency() const noexcept {
        return ext.low_latency2;
    }
    [[nodiscard]] bool HasAntiLag() const noexcept {
        return ext.anti_lag;
    }
    [[nodiscard]] bool HasBufferAddressReplay() const noexcept {
        return vk12_features.bufferDeviceAddressCaptureReplay;
    }
    [[nodiscard]] bool HasPresentId() const noexcept {
        return ext.present_id;
    }
    [[nodiscard]] bool IsShaderFloat16Enabled() const noexcept {
        return vk12_features.shaderFloat16;
    }
    [[nodiscard]] bool IsShaderInt8Supported() const noexcept {
        return vk12_features.shaderInt8;
    }
    [[nodiscard]] bool IsBufferInt64AtomicsSupported() const noexcept {
        return vk12_features.shaderBufferInt64Atomics;
    }
    [[nodiscard]] bool IsSharedInt64AtomicsSupported() const noexcept {
        return vk12_features.shaderSharedInt64Atomics;
    }
    [[nodiscard]] bool IsSubgroupSizeControlEnabled() const noexcept {
        return vk13_features.subgroupSizeControl;
    }
    [[nodiscard]] bool IsSubgroupSize32Supported(vk::ShaderStageFlagBits stage) const noexcept {
        return SupportsForcedSubgroupLanes(32u, stage);
    }
    [[nodiscard]] bool IsSubgroupSize64Supported(vk::ShaderStageFlagBits stage) const noexcept {
        return SupportsForcedSubgroupLanes(64u, stage);
    }
    [[nodiscard]] bool EmulatesNvidiaLimits() const noexcept {
        return emulates_nv_limits;
    }
    [[nodiscard]] std::string RequiredSubgroupStagesString() const;
    [[nodiscard]] bool IsRobustBufferAccess2Enabled() const noexcept {
        return robust_buffer_access2;
    }
    [[nodiscard]] bool IsValidationEnabled() const noexcept {
        return validation_enabled;
    }
    [[nodiscard]] bool HasDynamicRenderingUnusedAttachments() const noexcept {
        return ext.dynamic_rendering_unused_attachments;
    }

    // Extensions.
    [[nodiscard]] bool IsMaintenance8Supported() const noexcept {
        return ext.maintenance_8;
    }
    [[nodiscard]] bool IsDeviceFaultSupported() const noexcept {
        return ext.device_fault;
    }
    [[nodiscard]] bool IsBufferMarkerSupported() const noexcept {
        return ext.buffer_marker;
    }
    [[nodiscard]] bool IsBufferMarker2Supported() const noexcept {
        return buffer_marker_2;
    }
    [[nodiscard]] bool IsAttachmentFeedbackLoopLayoutSupported() const noexcept {
        return ext.feedback_loop;
    }
    [[nodiscard]] bool IsCustomBorderColorSupported() const noexcept {
        return ext.custom_border_color;
    }
    [[nodiscard]] bool IsShaderStencilExportSupported() const noexcept {
        return ext.stencil_export;
    }
    [[nodiscard]] bool IsDepthClipControlSupported() const noexcept {
        return ext.depth_clip_control;
    }
    [[nodiscard]] bool IsDepthClipEnableSupported() const noexcept {
        return ext.depth_clip_enable;
    }
    [[nodiscard]] bool IsDepthRangeUnrestrictedSupported() const noexcept {
        return ext.depth_range_unrestricted;
    }
    [[nodiscard]] bool IsExtendedDynamicState3Supported() const noexcept {
        return ext.dynamic_state_3;
    }
    [[nodiscard]] bool IsDynamicColorWriteMaskSupported() const noexcept {
        return ext.dynamic_state_3 && dynamic_color_write_mask;
    }
    [[nodiscard]] bool IsDynamicDepthClipEnableSupported() const noexcept {
        return ext.dynamic_state_3 && dynamic_depth_clip_enable && ext.depth_clip_enable;
    }
    [[nodiscard]] bool IsDynamicDepthClipNegativeOneToOneSupported() const noexcept {
        return ext.dynamic_state_3 && dynamic_depth_clip_negative_one_to_one &&
               ext.depth_clip_control;
    }
    [[nodiscard]] bool IsDynamicDepthClampEnableSupported() const noexcept {
        return ext.dynamic_state_3 && dynamic_depth_clamp_enable;
    }
    [[nodiscard]] bool IsDynamicPolygonModeSupported() const noexcept {
        return ext.dynamic_state_3 && dynamic_polygon_mode;
    }
    [[nodiscard]] bool IsDynamicProvokingVertexModeSupported() const noexcept {
        return ext.dynamic_state_3 && dynamic_provoking_vertex_mode && ext.provoking_vertex;
    }
    [[nodiscard]] bool IsGplEds3Supported() const noexcept {
        return IsDynamicPolygonModeSupported() && IsDynamicDepthClampEnableSupported() &&
               IsDynamicDepthClipEnableSupported() &&
               IsDynamicDepthClipNegativeOneToOneSupported() &&
               IsDynamicProvokingVertexModeSupported();
    }
    [[nodiscard]] bool HasMaintenance7() const noexcept {
        return ext.maintenance_7;
    }
    [[nodiscard]] bool IsVertexInputDynamicState() const noexcept {
        return ext.vertex_input_dynamic_state;
    }
    [[nodiscard]] bool IsGraphicsPipelineLibrarySupported() const noexcept {
        return ext.graphics_pipeline_library;
    }
    [[nodiscard]] bool IsGplFastLinkingSupported() const noexcept {
        return ext.graphics_pipeline_library && gpl_fast_linking;
    }
    [[nodiscard]] bool IsGplIndependentInterpolationSupported() const noexcept {
        return ext.graphics_pipeline_library && gpl_independent_interpolation;
    }
    [[nodiscard]] bool IsMultiDrawSupported() const noexcept {
        return ext.multi_draw;
    }
    [[nodiscard]] u32 MaxMultiDrawCount() const noexcept {
        return max_multi_draw_count;
    }
    [[nodiscard]] bool IsFragmentShaderBarycentricSupported() const noexcept {
        return ext.barycentric;
    }
    [[nodiscard]] bool IsAmdShaderExplicitVertexParameterSupported() const noexcept {
        return ext.explicit_vertex_parameter;
    }
    [[nodiscard]] bool IsListRestartSupported() const noexcept {
        return ext.list_restart && list_restart;
    }
    [[nodiscard]] bool IsPatchListRestartSupported() const noexcept {
        return ext.list_restart && patch_list_restart;
    }
    [[nodiscard]] bool IsProvokingVertexSupported() const noexcept {
        return ext.provoking_vertex;
    }
    [[nodiscard]] bool IsImageLoadStoreLodSupported() const noexcept {
        return ext.image_load_store_lod;
    }
    [[nodiscard]] bool IsAmdGcnShaderSupported() const noexcept {
        return ext.amd_gcn_shader;
    }
    [[nodiscard]] bool IsAmdShaderTrinaryMinMaxSupported() const noexcept {
        return ext.trinary_minmax;
    }
    [[nodiscard]] bool IsShaderAtomicFloatBuffer32MinMaxSupported() const noexcept {
        return ext.atomic_float2 && atomic_float_buffer_minmax;
    }
    [[nodiscard]] bool IsShaderAtomicFloatImage32MinMaxSupported() const noexcept {
        return ext.atomic_float2 && atomic_float_image_minmax;
    }
    [[nodiscard]] bool IsWorkgroupMemoryExplicitLayoutSupported() const noexcept {
        return ext.workgroup_layout && workgroup_layout_16bit;
    }
    [[nodiscard]] bool IsMixedDepthSamplesSupported() const noexcept {
        return ext.nv_mixed_samples || ext.amd_mixed_samples;
    }
    [[nodiscard]] bool IsMixedAnySamplesSupported() const noexcept {
        return ext.amd_mixed_samples;
    }
    [[nodiscard]] bool Is2dViewOf3dSupported() const noexcept {
        return ext.view_2d_of_3d && view_2d_of_3d;
    }
    [[nodiscard]] bool IsImageViewMinLodSupported() const noexcept {
        return ext.image_view_min_lod;
    }
    [[nodiscard]] bool IsBlockTexelViewSupported() const noexcept {
        return block_texel_view;
    }
    [[nodiscard]] bool IsShaderSubgroupClockSupported() const noexcept {
        return ext.shader_clock && subgroup_clock;
    }
    [[nodiscard]] bool IsGuestMemoryExportSupported() const noexcept {
        return ext.memory_fd && ext.dma_buf;
    }
    [[nodiscard]] bool IsHostMemoryImportSupported() const noexcept {
        return ext.memory_host;
    }
    [[nodiscard]] bool IsGuestUncached() const noexcept {
        return ext.guest_uncached;
    }
    [[nodiscard]] bool IsDescriptorHeapExtSupported() const noexcept {
        return ext.descriptor_heap;
    }

    // Upscaler capability gates.
    [[nodiscard]] bool IsFsr4Int8Supported() const noexcept {
        const bool scalar_types =
            vk12_features.shaderFloat16 && vk12_features.shaderInt8 && features.shaderInt16;
        const bool dot_and_storage =
            vk13_features.shaderIntegerDotProduct && features.shaderStorageImageExtendedFormats;
        return scalar_types && dot_and_storage && ext.compute_derivatives && derivatives_linear;
    }
    [[nodiscard]] bool IsFsr411Supported() const noexcept {
        return IsFsr4Int8Supported() && ext.mixed_float_dot;
    }
    [[nodiscard]] bool IsFsr411MatrixSupported() const noexcept {
        const bool coop_ok = ext.cooperative_matrix && vk12_features.vulkanMemoryModel;
        const bool subgroup_ok = vk13_features.subgroupSizeControl &&
                                 vk13_features.computeFullSubgroups &&
                                 vk12_features.storageBuffer8BitAccess;
        return IsFsr411Supported() && coop_ok && subgroup_ok;
    }
    [[nodiscard]] bool IsFsr411Fp8Supported() const noexcept {
        return IsFsr411MatrixSupported() && ext.float8;
    }
    [[nodiscard]] bool IsFloat8MatrixSupported() const noexcept {
        return ext.float8;
    }

    // Memory.
    [[nodiscard]] bool CanReportMemoryUsage() const noexcept {
        return ext.memory_budget;
    }
    [[nodiscard]] u64 GetDeviceMemoryUsage() const;
    [[nodiscard]] u64 GetDeviceMemoryBudgetNow() const;
    [[nodiscard]] u64 GetTotalMemoryBudget() const noexcept {
        return total_memory_budget;
    }
    void QueryVmaDeviceUsage(u64& out_block_bytes, u64& out_allocation_bytes) const noexcept;
    void QueryVmaDeviceBudget(u64& out_usage_bytes, u64& out_budget_bytes) const noexcept;

    // Formats.
    [[nodiscard]] vk::Format GetSupportedFormat(vk::Format format,
                                                vk::FormatFeatureFlags2 flags) const;
    [[nodiscard]] bool IsFormatSupported(vk::Format format, vk::FormatFeatureFlags2 flags) const;
    [[nodiscard]] vk::ResultValue<vk::ImageFormatProperties2> GetImageFormatProperties(
        vk::Format format, vk::ImageType type, vk::ImageTiling tiling, vk::ImageUsageFlags usage,
        vk::ImageCreateFlags flags) const;

private:
    struct ExternalWrapTag {};
    Instance(ExternalWrapTag, const BineVkExternalDeviceDesc& desc,
             const BineVkInstanceConfig* optional_config);

    bool SupportsForcedSubgroupLanes(u32 lanes, vk::ShaderStageFlagBits stage) const noexcept {
        return vk13_features.subgroupSizeControl && vk13_props.minSubgroupSize <= lanes &&
               vk13_props.maxSubgroupSize >= lanes &&
               static_cast<bool>(vk13_props.requiredSubgroupSizeStages & stage);
    }

    struct ForcedStageWave {
        vk::ShaderStageFlagBits stage;
        u32 size;
    };

    struct ImageFormatKey {
        vk::Format format;
        vk::ImageType type;
        vk::ImageTiling tiling;
        vk::ImageUsageFlags usage;
        vk::ImageCreateFlags flags;
        bool operator==(const ImageFormatKey&) const = default;
    };
    struct ImageFormatKeyHash {
        std::size_t operator()(const ImageFormatKey& key) const noexcept {
            u64 acc = 0xcbf29ce484222325ull;
            const auto feed = [&acc](u32 part) noexcept {
                acc ^= static_cast<u64>(part);
                acc *= 0x100000001b3ull;
            };
            feed(static_cast<u32>(key.format));
            feed(static_cast<u32>(key.type));
            feed(static_cast<u32>(key.tiling));
            feed(static_cast<u32>(static_cast<VkImageUsageFlags>(key.usage)));
            feed(static_cast<u32>(static_cast<VkImageCreateFlags>(key.flags)));
            return static_cast<std::size_t>(acc ^ (acc >> 32));
        }
    };
    struct ImageFormatValue {
        vk::Result result;
        vk::ImageFormatProperties properties;
    };

    void ParseWaveOverrides();
    void ResolveImitateAndVramConfig();
    void PickPhysicalDevice(s32 device_index);
    void ReadProperties();
    void CreateDevice();
    void CreateAllocator();
    void ComputeMemoryBudget();
    void ReadFormats();
    [[nodiscard]] vk::FormatFeatureFlags2 FormatFeatures(vk::Format format) const;

    struct Extensions {
        bool maintenance_5, maintenance_7, maintenance_8, buffer_marker, feedback_loop,
            depth_range_unrestricted, dynamic_state_3, custom_border_color, depth_clip_control,
            depth_clip_enable, vertex_input_dynamic_state, list_restart, explicit_vertex_parameter,
            barycentric, provoking_vertex, stencil_export, image_load_store_lod, amd_gcn_shader,
            trinary_minmax, nv_mixed_samples, amd_mixed_samples, atomic_float, atomic_float2,
            workgroup_layout, view_2d_of_3d, image_view_min_lod, memory_budget, memory_fd, dma_buf,
            memory_host, compute_derivatives, mixed_float_dot, cooperative_matrix, float8,
            shader_clock, guest_uncached, present_id, low_latency2, anti_lag, device_fault,
            multi_draw, dynamic_rendering_unused_attachments, graphics_pipeline_library,
            descriptor_heap;
    };

    void CopyConfigPointers();

    BineVkInstanceConfig config_{};
    BineLogSink owned_log_sink_{};
    bool has_log_sink_{false};
    BineEnvOps owned_env_ops_{};
    bool has_env_ops_{false};
    bool owns_handles_{true};
    PFN_vkGetInstanceProcAddr get_instance_proc_addr_{nullptr};
    PFN_vkGetDeviceProcAddr get_device_proc_addr_{nullptr};
    vk::UniqueInstance instance;
    vk::Instance raw_instance_{};
    vk::UniqueDebugUtilsMessengerEXT debug_callback;
    vk::PhysicalDevice physical_device{};
    vk::UniqueDevice device;
    vk::Device raw_device_{};
    VmaAllocator allocator{};
    u64 vma_block_size_{0};
    vk::Queue async_compute_queue{};
    vk::Queue readback_queue{};
    vk::Queue graphics_queue{};
    u32 compute_family = NoFamily;
    u32 readback_family = NoFamily;
    u32 graphics_family = 0;
    mutable std::mutex async_compute_mutex;

    vk::DriverId driver_id{};
    u32 subgroup_size = 0;
    bool emulates_nv_limits = false;
    bool nv_barycentrics_kept_ = false;
    bool imitate_nvidia_ = false;
    bool is_integrated_ = false;
    u64 vram_limit_bytes_ = 0;
    u32 max_push_descriptors = 0;
    u32 max_multi_draw_count = 0;
    vk::PhysicalDeviceVulkan13Properties vk13_props{};
    vk::PhysicalDeviceVulkan12Properties vk12_props{};
    vk::PhysicalDeviceVulkan11Properties vk11_props{};
    vk::PhysicalDeviceMemoryProperties memory_properties{};
    vk::PhysicalDeviceProperties properties{};
    vk::PhysicalDeviceVulkan13Features vk13_features{};
    vk::PhysicalDeviceVulkan12Features vk12_features{};
    vk::PhysicalDeviceVulkan11Features vk11_features{};
    vk::PhysicalDeviceFeatures features{};
    Extensions ext{};

    bool bindless = false;
    bool block_texel_view = false;
    bool list_restart = false;
    bool patch_list_restart = false;
    bool view_2d_of_3d = false;
    bool subgroup_clock = false;
    bool derivatives_linear = false;
    bool robust_buffer_access2 = false;
    bool workgroup_layout_16bit = false;
    bool atomic_float_buffer_minmax = false;
    bool atomic_float_image_minmax = false;
    bool dynamic_color_write_mask = false;
    bool dynamic_depth_clip_enable = false;
    bool dynamic_depth_clamp_enable = false;
    bool dynamic_polygon_mode = false;
    bool dynamic_provoking_vertex_mode = false;
    bool dynamic_depth_clip_negative_one_to_one = false;
    bool validation_enabled = false;
    bool gpl_fast_linking = false;
    bool gpl_independent_interpolation = false;
    bool buffer_marker_2 = false;

    std::vector<ForcedStageWave> forced_waves_;
    std::vector<u64> forced_compute_wave64_hashes_;
    std::vector<u32> counted_heaps;
    u64 total_memory_budget = 0;
    mutable std::mutex image_format_mutex;
    std::unordered_map<vk::Format, vk::FormatFeatureFlags2> format_features;
    std::vector<std::string> available_extensions;
    mutable std::unordered_map<ImageFormatKey, ImageFormatValue, ImageFormatKeyHash>
        image_format_cache;
};

void VmaDeviceUsage(u64& block_bytes, u64& allocation_bytes);
void VmaDeviceBudget(u64& usage_bytes, u64& budget_bytes);

} // namespace BineCore::Vulkan
