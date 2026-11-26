// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// test_rt_hooks: E2E and unit test for VK_KHR_ray_tracing_pipeline / RayQuery interception in
// VK_LAYER_BINE_shader_mods:
//   1. Unit check of ParseSpirv on synthetic SPIR-V with OpConvertUToAccelerationStructureKHR
//      (4447), OpExecuteCallableKHR (4446), OpReportIntersectionKHR (5334) and
//      OpRayQueryGetIntersectionTriangleVertexPositionsKHR (5340).
//   2. On a device created WITHOUT VK_KHR_ray_tracing_pipeline, vkGetDeviceProcAddr must return
//      nullptr for vkCreateRayTracingPipelinesKHR and vkCmdTraceRays* (no dangling layer stubs).
//   3. With --no-frames (Frames::Enabled() == false), vkGetDeviceProcAddr for vkCmdTraceRays*
//      must return the raw driver function pointer (0 overhead passthrough).
//   4. On a physical device supporting VK_KHR_ray_tracing_pipeline (e.g. RADV 7800 XT), creates an
//      RT device, compiles an RT pipeline library with an inline VkShaderModuleCreateInfo stage and
//      a real VkDeferredOperationKHR, links an executable RT pipeline via pLibraryInfo
//      (stageCount == 0), builds a valid SBT and dispatches vkCmdTraceRaysKHR +
//      vkCmdTraceRaysIndirectKHR under VK_LAYER_KHRONOS_validation with 0 VUIDs.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "../spirv_info.h"

namespace {

int Fail(const char* what, VkResult result = VK_ERROR_INITIALIZATION_FAILED) {
    std::fprintf(stderr, "test_rt_hooks: FAIL: %s (%d)\n", what, static_cast<int>(result));
    return 1;
}

std::vector<uint32_t> ReadSpirv(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return {};
    }
    const std::streamsize bytes = file.tellg();
    if (bytes <= 0 || bytes % 4 != 0) {
        return {};
    }
    std::vector<uint32_t> words(static_cast<size_t>(bytes) / 4);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(words.data()), bytes);
    return words;
}

uint32_t MemoryType(VkPhysicalDevice physical, uint32_t bits, VkMemoryPropertyFlags properties) {
    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(physical, &memory);
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0 &&
            (memory.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool HasDeviceExtension(VkPhysicalDevice physical, const char* name) {
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr) != VK_SUCCESS ||
        count == 0) {
        return false;
    }
    std::vector<VkExtensionProperties> exts(count);
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, exts.data());
    for (const VkExtensionProperties& ext : exts) {
        if (std::strcmp(ext.extensionName, name) == 0) {
            return true;
        }
    }
    return false;
}

bool IsFromLayerSo(PFN_vkVoidFunction fn) {
    if (fn == nullptr) {
        return false;
    }
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(fn), &info) == 0 || info.dli_fname == nullptr) {
        return false;
    }
    return std::strstr(info.dli_fname, "libbine_shader_mods") != nullptr;
}

bool TestSpirvRtOpcodesUnit() {
    using namespace BineShaderMods;
    auto op = [](uint16_t opcode, uint16_t word_count) -> uint32_t {
        return (static_cast<uint32_t>(word_count) << 16) | opcode;
    };
    // Minimal SPIR-V compute module exercising OpCapability RayQueryKHR (4472),
    // OpTypeRayQueryKHR (4472), OpTypeAccelerationStructureKHR (5341),
    // OpConvertUToAccelerationStructureKHR (4447), OpRayQueryInitializeKHR (4473),
    // OpRayQueryProceedKHR (4477), OpRayQueryGetIntersectionTriangleVertexPositionsKHR (5340),
    // OpReportIntersectionKHR (5334) and OpExecuteCallableKHR (4446).
    const uint32_t words[] = {
        0x07230203u, 0x00010500u, 0u, 32u, 0u,
        op(17, 2), 1u,                      // OpCapability Shader
        op(17, 2), 4472u,                   // OpCapability RayQueryKHR
        op(14, 3), 0u, 1u,                  // OpMemoryModel Logical GLSL450
        op(15, 5), 5u, 1u, 0x6e69616du, 0u, // OpEntryPoint GLCompute %1 "main\0"
        op(16, 6), 1u, 17u, 8u, 8u, 1u,     // OpExecutionMode %1 LocalSize 8 8 1
        op(19, 2), 2u,                      // %2 = OpTypeVoid
        op(33, 3), 3u, 2u,                  // %3 = OpTypeFunction %2
        op(5341, 2), 4u,                    // %4 = OpTypeAccelerationStructureKHR
        op(4472, 2), 5u,                    // %5 = OpTypeRayQueryKHR
        op(54, 5), 2u, 1u, 0u, 3u,          // %1 = OpFunction %2 None %3
        op(248, 2), 6u,                     // %6 = OpLabel
        op(4447, 4), 4u, 7u, 8u,            // %7 = OpConvertUToAccelerationStructureKHR %4 %8
        op(4473, 9), 9u, 7u, 0u, 0u, 0u, 0u, 0u, 0u, // OpRayQueryInitializeKHR
        op(4477, 4), 10u, 11u, 9u,          // OpRayQueryProceedKHR
        op(5340, 5), 12u, 13u, 9u, 0u,      // OpRayQueryGetIntersectionTriangleVertexPositionsKHR
        op(5334, 5), 10u, 14u, 0u, 0u,      // OpReportIntersectionKHR
        op(4446, 3), 0u, 0u,                // OpExecuteCallableKHR
        op(253, 1),                         // OpReturn
        op(56, 1),                          // OpFunctionEnd
    };
    ModuleInfo info;
    if (!ParseSpirv(words, sizeof(words), &info)) {
        std::fprintf(stderr, "ParseSpirv rejected synthetic RayQuery module\n");
        return false;
    }
    if (info.entry != "main" || info.stage != Stage::Compute || !info.ray_query ||
        !info.ray_tracing || !info.acceleration_structure || info.ops.ray_queries != 6 ||
        info.ops.trace_rays != 0) {
        std::fprintf(stderr,
                     "unexpected ModuleInfo: entry=%s stage=%d rq=%d rt=%d as=%d ray_queries=%u "
                     "trace_rays=%u\n",
                     info.entry.c_str(), static_cast<int>(info.stage), info.ray_query,
                     info.ray_tracing, info.acceleration_structure, info.ops.ray_queries,
                     info.ops.trace_rays);
        return false;
    }
    return true;
}

int TestNullGdpaWithoutExtension(VkInstance instance, VkPhysicalDevice physical, uint32_t family) {
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;

    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;

    VkDevice device = VK_NULL_HANDLE;
    const VkResult res = vkCreateDevice(physical, &device_info, nullptr, &device);
    if (res != VK_SUCCESS) {
        return Fail("vkCreateDevice (no RT extension)", res);
    }

    auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
        vkGetInstanceProcAddr(instance, "vkGetDeviceProcAddr"));
    if (gdpa == nullptr) {
        vkDestroyDevice(device, nullptr);
        return Fail("vkGetInstanceProcAddr(vkGetDeviceProcAddr)");
    }

    const char* const rt_funcs[] = {
        "vkCreateRayTracingPipelinesKHR",
        "vkCmdTraceRaysKHR",
        "vkCmdTraceRaysIndirectKHR",
        "vkCmdTraceRaysIndirect2KHR",
    };
    for (const char* fn : rt_funcs) {
        if (gdpa(device, fn) != nullptr || vkGetDeviceProcAddr(device, fn) != nullptr) {
            vkDestroyDevice(device, nullptr);
            std::fprintf(stderr,
                         "test_rt_hooks: %s was non-null on a device without RT extension\n", fn);
            return 1;
        }
    }

    vkDestroyDevice(device, nullptr);
    std::printf("test_rt_hooks: no-extension gdpa nullptr check OK\n");
    return 0;
}

struct RtResources {
    VkInstance instance = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkDestroyDeferredOperationKHR destroy_deferred_op = nullptr;
    VkDeferredOperationKHR deferred_op = VK_NULL_HANDLE;
    VkCommandPool cp = VK_NULL_HANDLE;
    VkBuffer sbt_buffer = VK_NULL_HANDLE;
    VkDeviceMemory sbt_mem = VK_NULL_HANDLE;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VkImageView out_view = VK_NULL_HANDLE;
    VkImage out_image = VK_NULL_HANDLE;
    VkDeviceMemory img_mem = VK_NULL_HANDLE;
    VkPipeline trace_pipeline = VK_NULL_HANDLE;
    VkPipeline exec_lib_pipeline = VK_NULL_HANDLE;
    VkPipeline linked_exec_pipeline = VK_NULL_HANDLE;
    VkPipeline deferred_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout trace_layout = VK_NULL_HANDLE;
    VkPipelineLayout exec_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout trace_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout exec_dsl = VK_NULL_HANDLE;
    VkShaderModule trace_rgen_mod = VK_NULL_HANDLE;
    VkShaderModule exec_rgen_mod = VK_NULL_HANDLE;
    VkShaderModule miss_mod = VK_NULL_HANDLE;

    ~RtResources() {
        if (device != VK_NULL_HANDLE) {
            if (cp != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device, cp, nullptr);
            }
            if (sbt_buffer != VK_NULL_HANDLE) {
                vkDestroyBuffer(device, sbt_buffer, nullptr);
            }
            if (sbt_mem != VK_NULL_HANDLE) {
                vkFreeMemory(device, sbt_mem, nullptr);
            }
            if (dp != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(device, dp, nullptr);
            }
            if (out_view != VK_NULL_HANDLE) {
                vkDestroyImageView(device, out_view, nullptr);
            }
            if (out_image != VK_NULL_HANDLE) {
                vkDestroyImage(device, out_image, nullptr);
            }
            if (img_mem != VK_NULL_HANDLE) {
                vkFreeMemory(device, img_mem, nullptr);
            }
            if (deferred_pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(device, deferred_pipeline, nullptr);
            }
            if (linked_exec_pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(device, linked_exec_pipeline, nullptr);
            }
            if (exec_lib_pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(device, exec_lib_pipeline, nullptr);
            }
            if (trace_pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(device, trace_pipeline, nullptr);
            }
            if (deferred_op != VK_NULL_HANDLE && destroy_deferred_op != nullptr) {
                destroy_deferred_op(device, deferred_op, nullptr);
            }
            if (trace_layout != VK_NULL_HANDLE) {
                vkDestroyPipelineLayout(device, trace_layout, nullptr);
            }
            if (exec_layout != VK_NULL_HANDLE) {
                vkDestroyPipelineLayout(device, exec_layout, nullptr);
            }
            if (trace_dsl != VK_NULL_HANDLE) {
                vkDestroyDescriptorSetLayout(device, trace_dsl, nullptr);
            }
            if (exec_dsl != VK_NULL_HANDLE) {
                vkDestroyDescriptorSetLayout(device, exec_dsl, nullptr);
            }
            if (trace_rgen_mod != VK_NULL_HANDLE) {
                vkDestroyShaderModule(device, trace_rgen_mod, nullptr);
            }
            if (exec_rgen_mod != VK_NULL_HANDLE) {
                vkDestroyShaderModule(device, exec_rgen_mod, nullptr);
            }
            if (miss_mod != VK_NULL_HANDLE) {
                vkDestroyShaderModule(device, miss_mod, nullptr);
            }
            vkDestroyDevice(device, nullptr);
        }
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
        }
    }
};

} // namespace

int main(int argc, char** argv) {
    const bool no_frames_mode = argc == 2 && std::strcmp(argv[1], "--no-frames") == 0;
    if (!no_frames_mode && argc != 4) {
        std::fprintf(
            stderr,
            "usage: %s [--no-frames | rt_trace.rgen.spv rt_exec.rgen.spv rt_miss.rmiss.spv]\n",
            argv[0]);
        return 2;
    }
    if (!TestSpirvRtOpcodesUnit()) {
        return 1;
    }

    std::vector<uint32_t> trace_rgen_code;
    std::vector<uint32_t> exec_rgen_code;
    std::vector<uint32_t> miss_code;
    if (!no_frames_mode) {
        trace_rgen_code = ReadSpirv(argv[1]);
        exec_rgen_code = ReadSpirv(argv[2]);
        miss_code = ReadSpirv(argv[3]);
        if (trace_rgen_code.empty() || exec_rgen_code.empty() || miss_code.empty()) {
            return Fail("failed to read input SPIR-V files");
        }
    }

    const VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO,
                                     nullptr,
                                     "bine-rt-hooks-test",
                                     1,
                                     nullptr,
                                     0,
                                     VK_API_VERSION_1_3};
    std::vector<const char*> layers;
    if (const char* val = std::getenv("BINE_ENABLE_VALIDATION");
        val != nullptr && std::strcmp(val, "1") == 0) {
        layers.push_back("VK_LAYER_KHRONOS_validation");
    }
    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app_info;
    instance_info.enabledLayerCount = static_cast<uint32_t>(layers.size());
    instance_info.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();

    RtResources res;
    VkResult result = vkCreateInstance(&instance_info, nullptr, &res.instance);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateInstance", result);
    }

    uint32_t physical_count = 0;
    vkEnumeratePhysicalDevices(res.instance, &physical_count, nullptr);
    if (physical_count == 0) {
        return Fail("no Vulkan physical devices");
    }
    std::vector<VkPhysicalDevice> physicals(physical_count);
    vkEnumeratePhysicalDevices(res.instance, &physical_count, physicals.data());

    auto find_ComputeQueue = [](VkPhysicalDevice phys) -> uint32_t {
        uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, nullptr);
        std::vector<VkQueueFamilyProperties> props(count);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, props.data());
        for (uint32_t i = 0; i < count; ++i) {
            if ((props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
                return i;
            }
        }
        return UINT32_MAX;
    };

    if (!no_frames_mode) {
        const uint32_t base_family = find_ComputeQueue(physicals[0]);
        if (base_family == UINT32_MAX) {
            return Fail("no compute queue on physicals[0]");
        }
        if (TestNullGdpaWithoutExtension(res.instance, physicals[0], base_family) != 0) {
            return 1;
        }
    }

    // Find a physical device that supports VK_KHR_ray_tracing_pipeline.
    VkPhysicalDevice rt_physical = VK_NULL_HANDLE;
    uint32_t rt_family = UINT32_MAX;
    bool has_pipeline_library = false;
    bool has_maintenance5 = false;
    for (VkPhysicalDevice candidate : physicals) {
        if (!HasDeviceExtension(candidate, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) ||
            !HasDeviceExtension(candidate, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) ||
            !HasDeviceExtension(candidate, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME)) {
            continue;
        }
        VkPhysicalDeviceMaintenance5FeaturesKHR maint5_feat{};
        maint5_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
        VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt_feat{};
        rt_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
        rt_feat.pNext = HasDeviceExtension(candidate, VK_KHR_MAINTENANCE_5_EXTENSION_NAME)
                            ? &maint5_feat
                            : nullptr;
        VkPhysicalDeviceAccelerationStructureFeaturesKHR as_feat{};
        as_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        as_feat.pNext = &rt_feat;
        VkPhysicalDeviceBufferDeviceAddressFeatures bda_feat{};
        bda_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
        bda_feat.pNext = &as_feat;
        VkPhysicalDeviceFeatures2 feat2{};
        feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feat2.pNext = &bda_feat;
        vkGetPhysicalDeviceFeatures2(candidate, &feat2);
        if (rt_feat.rayTracingPipeline == VK_TRUE &&
            rt_feat.rayTracingPipelineTraceRaysIndirect == VK_TRUE &&
            as_feat.accelerationStructure == VK_TRUE && bda_feat.bufferDeviceAddress == VK_TRUE) {
            const uint32_t fam = find_ComputeQueue(candidate);
            if (fam != UINT32_MAX) {
                rt_physical = candidate;
                rt_family = fam;
                has_pipeline_library =
                    HasDeviceExtension(candidate, VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
                has_maintenance5 = maint5_feat.maintenance5 == VK_TRUE;
                break;
            }
        }
    }

    if (rt_physical == VK_NULL_HANDLE) {
        std::printf("test_rt_hooks: SKIP live RT pipeline test (no VK_KHR_ray_tracing_pipeline "
                    "device)\n");
        return 0;
    }

    VkPhysicalDeviceProperties dev_props{};
    vkGetPhysicalDeviceProperties(rt_physical, &dev_props);
    std::printf("test_rt_hooks: using RT device '%s'\n", dev_props.deviceName);

    VkPhysicalDeviceRayTracingPipelinePropertiesKHR rt_props{};
    rt_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &rt_props;
    vkGetPhysicalDeviceProperties2(rt_physical, &props2);

    VkPhysicalDeviceMaintenance5FeaturesKHR maint5_feat{};
    maint5_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
    maint5_feat.maintenance5 = VK_TRUE;
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt_feat{};
    rt_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
    rt_feat.rayTracingPipeline = VK_TRUE;
    rt_feat.rayTracingPipelineTraceRaysIndirect = VK_TRUE;
    rt_feat.pNext = has_maintenance5 ? &maint5_feat : nullptr;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_feat{};
    as_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    as_feat.accelerationStructure = VK_TRUE;
    as_feat.pNext = &rt_feat;
    VkPhysicalDeviceBufferDeviceAddressFeatures bda_feat{};
    bda_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    bda_feat.bufferDeviceAddress = VK_TRUE;
    bda_feat.pNext = &as_feat;

    std::vector<const char*> rt_exts = {
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
    };
    if (has_pipeline_library) {
        rt_exts.push_back(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
    }
    if (has_maintenance5) {
        rt_exts.push_back(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
    }

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = rt_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;

    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.pNext = &bda_feat;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    device_info.enabledExtensionCount = static_cast<uint32_t>(rt_exts.size());
    device_info.ppEnabledExtensionNames = rt_exts.data();

    result = vkCreateDevice(rt_physical, &device_info, nullptr, &res.device);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateDevice (RT)", result);
    }

    auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
        vkGetInstanceProcAddr(res.instance, "vkGetDeviceProcAddr"));
    if (gdpa == nullptr) {
        return Fail("vkGetInstanceProcAddr(vkGetDeviceProcAddr)");
    }

    const PFN_vkVoidFunction raw_create_rt = gdpa(res.device, "vkCreateRayTracingPipelinesKHR");
    const PFN_vkVoidFunction raw_trace_rays = gdpa(res.device, "vkCmdTraceRaysKHR");
    const PFN_vkVoidFunction raw_trace_indirect = gdpa(res.device, "vkCmdTraceRaysIndirectKHR");
    if (raw_create_rt == nullptr || raw_trace_rays == nullptr || raw_trace_indirect == nullptr) {
        return Fail("gdpa returned nullptr for enabled RT functions");
    }
    if (!IsFromLayerSo(raw_create_rt)) {
        return Fail("vkCreateRayTracingPipelinesKHR did not resolve to libbine_shader_mods.so");
    }
    if (no_frames_mode) {
        if (IsFromLayerSo(raw_trace_rays) || IsFromLayerSo(raw_trace_indirect)) {
            return Fail("vkCmdTraceRays* resolved to layer hook when Frames::Enabled() == false");
        }
        std::printf("test_rt_hooks: Frames::Enabled()==false raw driver ptr check OK\n");
        return 0;
    }
    if (!IsFromLayerSo(raw_trace_rays) || !IsFromLayerSo(raw_trace_indirect)) {
        return Fail("vkCmdTraceRays* did not resolve to layer hook when Frames::Enabled() == true");
    }

    auto create_rt_pipelines = reinterpret_cast<PFN_vkCreateRayTracingPipelinesKHR>(raw_create_rt);
    auto get_rt_group_handles = reinterpret_cast<PFN_vkGetRayTracingShaderGroupHandlesKHR>(
        gdpa(res.device, "vkGetRayTracingShaderGroupHandlesKHR"));
    auto cmd_trace_rays = reinterpret_cast<PFN_vkCmdTraceRaysKHR>(raw_trace_rays);
    auto cmd_trace_rays_indirect =
        reinterpret_cast<PFN_vkCmdTraceRaysIndirectKHR>(raw_trace_indirect);
    auto create_deferred_op = reinterpret_cast<PFN_vkCreateDeferredOperationKHR>(
        gdpa(res.device, "vkCreateDeferredOperationKHR"));
    auto join_deferred_op = reinterpret_cast<PFN_vkDeferredOperationJoinKHR>(
        gdpa(res.device, "vkDeferredOperationJoinKHR"));
    auto get_deferred_result = reinterpret_cast<PFN_vkGetDeferredOperationResultKHR>(
        gdpa(res.device, "vkGetDeferredOperationResultKHR"));
    res.destroy_deferred_op = reinterpret_cast<PFN_vkDestroyDeferredOperationKHR>(
        gdpa(res.device, "vkDestroyDeferredOperationKHR"));
    if (get_rt_group_handles == nullptr || create_deferred_op == nullptr ||
        join_deferred_op == nullptr || get_deferred_result == nullptr ||
        res.destroy_deferred_op == nullptr) {
        return Fail("gdpa returned nullptr for RT/deferred operation functions");
    }

    auto make_module = [&](const std::vector<uint32_t>& code) -> VkShaderModule {
        VkShaderModuleCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        info.codeSize = code.size() * 4;
        info.pCode = code.data();
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(res.device, &info, nullptr, &mod) != VK_SUCCESS) {
            return VK_NULL_HANDLE;
        }
        return mod;
    };

    res.trace_rgen_mod = make_module(trace_rgen_code);
    res.exec_rgen_mod = make_module(exec_rgen_code);
    res.miss_mod = make_module(miss_code);
    if (res.trace_rgen_mod == VK_NULL_HANDLE || res.exec_rgen_mod == VK_NULL_HANDLE ||
        res.miss_mod == VK_NULL_HANDLE) {
        return Fail("vkCreateShaderModule");
    }

    // Pipeline 1 (trace_rgen + miss): exercises AS + storage_image layout and OpTraceRayKHR.
    const VkDescriptorSetLayoutBinding trace_bindings[2] = {
        {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR,
         nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo trace_dsl_info{};
    trace_dsl_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    trace_dsl_info.bindingCount = 2;
    trace_dsl_info.pBindings = trace_bindings;
    result = vkCreateDescriptorSetLayout(res.device, &trace_dsl_info, nullptr, &res.trace_dsl);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateDescriptorSetLayout (trace)", result);
    }

    VkPipelineLayoutCreateInfo trace_pl_info{};
    trace_pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    trace_pl_info.setLayoutCount = 1;
    trace_pl_info.pSetLayouts = &res.trace_dsl;
    result = vkCreatePipelineLayout(res.device, &trace_pl_info, nullptr, &res.trace_layout);
    if (result != VK_SUCCESS) {
        return Fail("vkCreatePipelineLayout (trace)", result);
    }

    // Pipeline 2/3 layout (exec_rgen + miss): writes a storage image during vkCmdTraceRaysKHR.
    const VkDescriptorSetLayoutBinding exec_binding = {
        0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr};
    VkDescriptorSetLayoutCreateInfo exec_dsl_info{};
    exec_dsl_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    exec_dsl_info.bindingCount = 1;
    exec_dsl_info.pBindings = &exec_binding;
    result = vkCreateDescriptorSetLayout(res.device, &exec_dsl_info, nullptr, &res.exec_dsl);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateDescriptorSetLayout (exec)", result);
    }

    VkPipelineLayoutCreateInfo exec_pl_info{};
    exec_pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    exec_pl_info.setLayoutCount = 1;
    exec_pl_info.pSetLayouts = &res.exec_dsl;
    result = vkCreatePipelineLayout(res.device, &exec_pl_info, nullptr, &res.exec_layout);
    if (result != VK_SUCCESS) {
        return Fail("vkCreatePipelineLayout (exec)", result);
    }

    auto make_stage = [](VkShaderStageFlagBits stage, VkShaderModule mod,
                         const void* pnext = nullptr) {
        VkPipelineShaderStageCreateInfo s{};
        s.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        s.pNext = pnext;
        s.stage = stage;
        s.module = mod;
        s.pName = "main";
        return s;
    };

    const VkPipelineShaderStageCreateInfo trace_stages[2] = {
        make_stage(VK_SHADER_STAGE_RAYGEN_BIT_KHR, res.trace_rgen_mod),
        make_stage(VK_SHADER_STAGE_MISS_BIT_KHR, res.miss_mod),
    };
    VkRayTracingShaderGroupCreateInfoKHR groups[2]{};
    for (int i = 0; i < 2; ++i) {
        groups[i].sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
        groups[i].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
        groups[i].generalShader = static_cast<uint32_t>(i);
        groups[i].closestHitShader = VK_SHADER_UNUSED_KHR;
        groups[i].anyHitShader = VK_SHADER_UNUSED_KHR;
        groups[i].intersectionShader = VK_SHADER_UNUSED_KHR;
    }

    VkRayTracingPipelineCreateInfoKHR trace_info{};
    trace_info.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR;
    trace_info.stageCount = 2;
    trace_info.pStages = trace_stages;
    trace_info.groupCount = 2;
    trace_info.pGroups = groups;
    trace_info.maxPipelineRayRecursionDepth = 1;
    trace_info.layout = res.trace_layout;
    trace_info.basePipelineIndex = -1;

    result = create_rt_pipelines(res.device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &trace_info,
                                 nullptr, &res.trace_pipeline);
    if (result != VK_SUCCESS || res.trace_pipeline == VK_NULL_HANDLE) {
        return Fail("vkCreateRayTracingPipelinesKHR (trace_pipeline)", result);
    }

    // Create a real VkDeferredOperationKHR and an inline VkShaderModuleCreateInfo stage (when
    // VK_KHR_maintenance5 is supported).
    result = create_deferred_op(res.device, nullptr, &res.deferred_op);
    if (result != VK_SUCCESS || res.deferred_op == VK_NULL_HANDLE) {
        return Fail("vkCreateDeferredOperationKHR", result);
    }

    VkShaderModuleCreateInfo inline_miss_module{};
    inline_miss_module.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    inline_miss_module.codeSize = miss_code.size() * 4;
    inline_miss_module.pCode = miss_code.data();

    VkDebugUtilsObjectNameInfoEXT inline_miss_name{};
    inline_miss_name.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT;
    inline_miss_name.pNext = &inline_miss_module;
    inline_miss_name.objectType = VK_OBJECT_TYPE_SHADER_MODULE;
    inline_miss_name.pObjectName = "rt_inline_miss";

    const VkPipelineShaderStageCreateInfo deferred_stages[2] = {
        make_stage(VK_SHADER_STAGE_RAYGEN_BIT_KHR, res.exec_rgen_mod),
        has_maintenance5
            ? make_stage(VK_SHADER_STAGE_MISS_BIT_KHR, VK_NULL_HANDLE, &inline_miss_name)
            : make_stage(VK_SHADER_STAGE_MISS_BIT_KHR, res.miss_mod),
    };

    VkRayTracingPipelineCreateInfoKHR deferred_rt_info{};
    deferred_rt_info.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR;
    deferred_rt_info.stageCount = 2;
    deferred_rt_info.pStages = deferred_stages;
    deferred_rt_info.groupCount = 2;
    deferred_rt_info.pGroups = groups;
    deferred_rt_info.maxPipelineRayRecursionDepth = 1;
    deferred_rt_info.layout = res.exec_layout;
    deferred_rt_info.basePipelineIndex = -1;

    result = create_rt_pipelines(res.device, res.deferred_op, VK_NULL_HANDLE, 1, &deferred_rt_info,
                                 nullptr, &res.deferred_pipeline);
    if (result == VK_OPERATION_DEFERRED_KHR) {
        do {
            result = join_deferred_op(res.device, res.deferred_op);
        } while (result == VK_THREAD_IDLE_KHR || result == VK_THREAD_DONE_KHR);
        if (result != VK_SUCCESS) {
            return Fail("vkDeferredOperationJoinKHR", result);
        }
        result = get_deferred_result(res.device, res.deferred_op);
    }
    if ((result != VK_SUCCESS && result != VK_OPERATION_NOT_DEFERRED_KHR) ||
        res.deferred_pipeline == VK_NULL_HANDLE) {
        return Fail("vkCreateRayTracingPipelinesKHR (deferred)", result);
    }

    const VkPipelineShaderStageCreateInfo exec_stages[2] = {
        make_stage(VK_SHADER_STAGE_RAYGEN_BIT_KHR, res.exec_rgen_mod),
        has_maintenance5
            ? make_stage(VK_SHADER_STAGE_MISS_BIT_KHR, VK_NULL_HANDLE, &inline_miss_module)
            : make_stage(VK_SHADER_STAGE_MISS_BIT_KHR, res.miss_mod),
    };

    VkRayTracingPipelineInterfaceCreateInfoKHR lib_iface{};
    lib_iface.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_INTERFACE_CREATE_INFO_KHR;
    lib_iface.maxPipelineRayPayloadSize = 16;
    lib_iface.maxPipelineRayHitAttributeSize = 8;

    VkRayTracingPipelineCreateInfoKHR lib_rt_info{};
    lib_rt_info.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR;
    lib_rt_info.flags = has_pipeline_library ? VK_PIPELINE_CREATE_LIBRARY_BIT_KHR : 0;
    lib_rt_info.stageCount = 2;
    lib_rt_info.pStages = exec_stages;
    lib_rt_info.groupCount = 2;
    lib_rt_info.pGroups = groups;
    lib_rt_info.maxPipelineRayRecursionDepth = 1;
    lib_rt_info.pLibraryInterface = has_pipeline_library ? &lib_iface : nullptr;
    lib_rt_info.layout = res.exec_layout;
    lib_rt_info.basePipelineIndex = -1;

    result = create_rt_pipelines(res.device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &lib_rt_info,
                                 nullptr, &res.exec_lib_pipeline);
    if (result != VK_SUCCESS || res.exec_lib_pipeline == VK_NULL_HANDLE) {
        return Fail("vkCreateRayTracingPipelinesKHR (library)", result);
    }

    VkPipeline active_exec_pipeline = res.exec_lib_pipeline;
    if (has_pipeline_library) {
        VkPipelineLibraryCreateInfoKHR lib_link_info{};
        lib_link_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR;
        lib_link_info.libraryCount = 1;
        lib_link_info.pLibraries = &res.exec_lib_pipeline;

        VkRayTracingPipelineCreateInfoKHR linked_info{};
        linked_info.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR;
        linked_info.stageCount = 0;
        linked_info.pStages = nullptr;
        linked_info.groupCount = 0;
        linked_info.pGroups = nullptr;
        linked_info.maxPipelineRayRecursionDepth = 1;
        linked_info.pLibraryInfo = &lib_link_info;
        linked_info.pLibraryInterface = &lib_iface;
        linked_info.layout = res.exec_layout;
        linked_info.basePipelineIndex = -1;

        result = create_rt_pipelines(res.device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &linked_info,
                                     nullptr, &res.linked_exec_pipeline);
        if (result != VK_SUCCESS || res.linked_exec_pipeline == VK_NULL_HANDLE) {
            return Fail("vkCreateRayTracingPipelinesKHR (linked pLibraryInfo)", result);
        }
        active_exec_pipeline = res.linked_exec_pipeline;
    }

    // Create 16x16 RGBA16F storage output image.
    VkImageCreateInfo img_info{};
    img_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    img_info.imageType = VK_IMAGE_TYPE_2D;
    img_info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    img_info.extent = {16, 16, 1};
    img_info.mipLevels = 1;
    img_info.arrayLayers = 1;
    img_info.samples = VK_SAMPLE_COUNT_1_BIT;
    img_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    img_info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    img_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    result = vkCreateImage(res.device, &img_info, nullptr, &res.out_image);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateImage", result);
    }

    VkMemoryRequirements img_req{};
    vkGetImageMemoryRequirements(res.device, res.out_image, &img_req);
    VkMemoryAllocateInfo img_alloc{};
    img_alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    img_alloc.allocationSize = img_req.size;
    img_alloc.memoryTypeIndex =
        MemoryType(rt_physical, img_req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (img_alloc.memoryTypeIndex == UINT32_MAX) {
        img_alloc.memoryTypeIndex = MemoryType(rt_physical, img_req.memoryTypeBits, 0);
    }
    if (img_alloc.memoryTypeIndex == UINT32_MAX) {
        return Fail("no memory type for out_image");
    }
    result = vkAllocateMemory(res.device, &img_alloc, nullptr, &res.img_mem);
    if (result != VK_SUCCESS) {
        return Fail("vkAllocateMemory (out_image)", result);
    }
    result = vkBindImageMemory(res.device, res.out_image, res.img_mem, 0);
    if (result != VK_SUCCESS) {
        return Fail("vkBindImageMemory (out_image)", result);
    }

    VkImageViewCreateInfo view_info{};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = res.out_image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    result = vkCreateImageView(res.device, &view_info, nullptr, &res.out_view);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateImageView", result);
    }

    // Allocate descriptor set for active_exec_pipeline.
    const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1};
    VkDescriptorPoolCreateInfo dp_info{};
    dp_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_info.maxSets = 1;
    dp_info.poolSizeCount = 1;
    dp_info.pPoolSizes = &pool_size;
    result = vkCreateDescriptorPool(res.device, &dp_info, nullptr, &res.dp);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateDescriptorPool", result);
    }

    VkDescriptorSet exec_set = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ds_alloc{};
    ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ds_alloc.descriptorPool = res.dp;
    ds_alloc.descriptorSetCount = 1;
    ds_alloc.pSetLayouts = &res.exec_dsl;
    result = vkAllocateDescriptorSets(res.device, &ds_alloc, &exec_set);
    if (result != VK_SUCCESS) {
        return Fail("vkAllocateDescriptorSets", result);
    }

    const VkDescriptorImageInfo storage_img_info = {VK_NULL_HANDLE, res.out_view,
                                                    VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = exec_set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write.pImageInfo = &storage_img_info;
    vkUpdateDescriptorSets(res.device, 1, &write, 0, nullptr);

    // Create SBT buffer with VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR |
    // VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT.
    const uint32_t handle_size = rt_props.shaderGroupHandleSize;
    const uint32_t handle_align =
        rt_props.shaderGroupHandleAlignment != 0 ? rt_props.shaderGroupHandleAlignment : 32u;
    const uint32_t base_align =
        rt_props.shaderGroupBaseAlignment != 0 ? rt_props.shaderGroupBaseAlignment : 64u;
    const uint32_t stride = (handle_size + handle_align - 1u) & ~(handle_align - 1u);

    VkBufferCreateInfo sbt_buf_info{};
    sbt_buf_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    sbt_buf_info.size = base_align * 6 + stride * 2;
    sbt_buf_info.usage = VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR |
                         VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    result = vkCreateBuffer(res.device, &sbt_buf_info, nullptr, &res.sbt_buffer);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateBuffer (SBT)", result);
    }

    VkMemoryRequirements sbt_req{};
    vkGetBufferMemoryRequirements(res.device, res.sbt_buffer, &sbt_req);
    VkMemoryAllocateFlagsInfo alloc_flags{};
    alloc_flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    alloc_flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo sbt_alloc{};
    sbt_alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    sbt_alloc.pNext = &alloc_flags;
    sbt_alloc.allocationSize = sbt_req.size;
    sbt_alloc.memoryTypeIndex =
        MemoryType(rt_physical, sbt_req.memoryTypeBits,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (sbt_alloc.memoryTypeIndex == UINT32_MAX) {
        return Fail("no host-visible memory type for SBT buffer");
    }
    result = vkAllocateMemory(res.device, &sbt_alloc, nullptr, &res.sbt_mem);
    if (result != VK_SUCCESS) {
        return Fail("vkAllocateMemory (SBT)", result);
    }
    result = vkBindBufferMemory(res.device, res.sbt_buffer, res.sbt_mem, 0);
    if (result != VK_SUCCESS) {
        return Fail("vkBindBufferMemory (SBT)", result);
    }

    VkBufferDeviceAddressInfo bda_info{};
    bda_info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bda_info.buffer = res.sbt_buffer;
    const VkDeviceAddress raw_addr = vkGetBufferDeviceAddress(res.device, &bda_info);
    if (raw_addr == 0) {
        return Fail("vkGetBufferDeviceAddress returned 0");
    }
    const VkDeviceAddress aligned_rgen_addr =
        (raw_addr + base_align - 1u) & ~static_cast<VkDeviceAddress>(base_align - 1u);
    const VkDeviceAddress aligned_miss_addr = aligned_rgen_addr + base_align;
    const VkDeviceAddress def_rgen_addr = aligned_miss_addr + base_align;
    const VkDeviceAddress def_miss_addr = def_rgen_addr + base_align;
    const VkDeviceAddress indirect_addr = def_miss_addr + base_align;

    std::vector<uint8_t> handles(handle_size * 2, 0);
    result = get_rt_group_handles(res.device, active_exec_pipeline, 0, 2, handles.size(),
                                  handles.data());
    if (result != VK_SUCCESS) {
        return Fail("vkGetRayTracingShaderGroupHandlesKHR (linked)", result);
    }
    std::vector<uint8_t> def_handles(handle_size * 2, 0);
    result = get_rt_group_handles(res.device, res.deferred_pipeline, 0, 2, def_handles.size(),
                                  def_handles.data());
    if (result != VK_SUCCESS) {
        return Fail("vkGetRayTracingShaderGroupHandlesKHR (deferred)", result);
    }

    void* sbt_mapped = nullptr;
    result = vkMapMemory(res.device, res.sbt_mem, 0, VK_WHOLE_SIZE, 0, &sbt_mapped);
    if (result != VK_SUCCESS || sbt_mapped == nullptr) {
        return Fail("vkMapMemory (SBT)", result);
    }
    std::memset(sbt_mapped, 0, sbt_buf_info.size);
    std::memcpy(static_cast<uint8_t*>(sbt_mapped) + (aligned_rgen_addr - raw_addr), handles.data(),
                handle_size);
    std::memcpy(static_cast<uint8_t*>(sbt_mapped) + (aligned_miss_addr - raw_addr),
                handles.data() + handle_size, handle_size);
    std::memcpy(static_cast<uint8_t*>(sbt_mapped) + (def_rgen_addr - raw_addr), def_handles.data(),
                handle_size);
    std::memcpy(static_cast<uint8_t*>(sbt_mapped) + (def_miss_addr - raw_addr),
                def_handles.data() + handle_size, handle_size);
    const VkTraceRaysIndirectCommandKHR indirect_cmd = {8, 8, 1};
    std::memcpy(static_cast<uint8_t*>(sbt_mapped) + (indirect_addr - raw_addr), &indirect_cmd,
                sizeof(indirect_cmd));
    vkUnmapMemory(res.device, res.sbt_mem);

    const VkStridedDeviceAddressRegionKHR rgen_region = {aligned_rgen_addr, stride, stride};
    const VkStridedDeviceAddressRegionKHR miss_region = {aligned_miss_addr, stride, stride};
    const VkStridedDeviceAddressRegionKHR def_rgen_region = {def_rgen_addr, stride, stride};
    const VkStridedDeviceAddressRegionKHR def_miss_region = {def_miss_addr, stride, stride};
    const VkStridedDeviceAddressRegionKHR empty_region = {0, 0, 0};

    VkCommandPoolCreateInfo cp_info{};
    cp_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_info.queueFamilyIndex = rt_family;
    result = vkCreateCommandPool(res.device, &cp_info, nullptr, &res.cp);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateCommandPool", result);
    }

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cb_alloc{};
    cb_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cb_alloc.commandPool = res.cp;
    cb_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_alloc.commandBufferCount = 1;
    result = vkAllocateCommandBuffers(res.device, &cb_alloc, &cmd);
    if (result != VK_SUCCESS) {
        return Fail("vkAllocateCommandBuffers", result);
    }

    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    result = vkBeginCommandBuffer(cmd, &begin);
    if (result != VK_SUCCESS) {
        return Fail("vkBeginCommandBuffer", result);
    }

    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = 0;
    barrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = res.out_image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, 0, 0, nullptr, 0, nullptr, 1,
                         &barrier);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, active_exec_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, res.exec_layout, 0, 1,
                            &exec_set, 0, nullptr);
    cmd_trace_rays(cmd, &rgen_region, &miss_region, &empty_region, &empty_region, 16, 16, 2);

    VkMemoryBarrier mem_barrier{};
    mem_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mem_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mem_barrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                         VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, 0, 1, &mem_barrier, 0,
                         nullptr, 0, nullptr);
    cmd_trace_rays_indirect(cmd, &rgen_region, &miss_region, &empty_region, &empty_region,
                            indirect_addr);

    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                         VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, 0, 1, &mem_barrier, 0,
                         nullptr, 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, res.deferred_pipeline);
    cmd_trace_rays(cmd, &def_rgen_region, &def_miss_region, &empty_region, &empty_region, 16, 16,
                   1);

    result = vkEndCommandBuffer(cmd);
    if (result != VK_SUCCESS) {
        return Fail("vkEndCommandBuffer", result);
    }

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(res.device, rt_family, 0, &queue);
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    result = vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
    if (result != VK_SUCCESS) {
        return Fail("vkQueueSubmit", result);
    }
    result = vkQueueWaitIdle(queue);
    if (result != VK_SUCCESS) {
        return Fail("vkQueueWaitIdle", result);
    }

    std::printf("test_rt_hooks: live RT pipeline + vkCmdTraceRaysKHR OK\n");
    return 0;
}
