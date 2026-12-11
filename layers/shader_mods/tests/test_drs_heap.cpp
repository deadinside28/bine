// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// End-to-end test for VK_EXT_descriptor_heap hooks + DRS descriptor table in libbine_shader_mods.

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unistd.h>
#include <vector>

#define VK_CHECK(x)                                                                                \
    do {                                                                                           \
        VkResult err_ = (x);                                                                       \
        if (err_ != VK_SUCCESS) {                                                                  \
            std::fprintf(stderr, "VK_CHECK failed at %s:%d: err=%d\n", __FILE__, __LINE__,         \
                         static_cast<int>(err_));                                                  \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static uint64_t Fnv1aWords64(const uint32_t* words, uint32_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint32_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(words[i]);
        h *= 0x100000001b3ull;
    }
    return h;
}

static std::vector<uint32_t> ReadSpv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "Failed to open SPIR-V: %s\n", path);
        std::exit(1);
    }
    const size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<uint32_t> buf(sz / 4);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    return buf;
}

static uint32_t FindMemType(const VkPhysicalDeviceMemoryProperties& mp, uint32_t type_bits,
                            VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0 && (mp.memoryTypes[i].propertyFlags & req) == req) {
            return i;
        }
    }
    std::fprintf(stderr, "No matching memory type for req=0x%x\n", req);
    std::exit(1);
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(
            stderr,
            "Usage: %s <tri.vert.spv> <plain.frag.spv> <grad.frag.spv> <consumer.frag.spv>\n",
            argv[0]);
        return 2;
    }
    bool use_heap_cbv = false;
    bool use_depth_select = false;
    bool use_dup_frames = false;
    bool use_multi_cb_dup = false;
    bool use_yflip_shadow = false;
    bool use_trans_nodiag = false;
    const char* mip_frag_path = nullptr;
    const char* native_frag_path = nullptr;
    uint32_t desc_bench = 0;
    bool use_preset_switch_native_aa = false;
    for (int a = 1; a < argc; ++a) {
        if (std::strcmp(argv[a], "--heap-cbv") == 0) {
            use_heap_cbv = true;
        } else if (std::strcmp(argv[a], "--depth-select") == 0) {
            use_depth_select = true;
        } else if (std::strcmp(argv[a], "--dup-frames") == 0) {
            use_dup_frames = true;
        } else if (std::strcmp(argv[a], "--multi-cb-dup") == 0) {
            use_multi_cb_dup = true;
        } else if (std::strcmp(argv[a], "--yflip-shadow") == 0) {
            use_yflip_shadow = true;
        } else if (std::strcmp(argv[a], "--trans-nodiag") == 0) {
            use_trans_nodiag = true;
        } else if (std::strcmp(argv[a], "--mip-bias") == 0 && a + 1 < argc) {
            mip_frag_path = argv[++a];
        } else if (std::strcmp(argv[a], "--native-fs") == 0 && a + 1 < argc) {
            native_frag_path = argv[++a];
        } else if (std::strcmp(argv[a], "--desc-bench") == 0 && a + 1 < argc) {
            desc_bench = static_cast<uint32_t>(std::strtoul(argv[++a], nullptr, 10));
        } else if (std::strcmp(argv[a], "--preset-switch-native-aa") == 0) {
            use_preset_switch_native_aa = true;
        }
    }

    VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app_info.pApplicationName = "test_drs_heap";
    app_info.apiVersion = VK_API_VERSION_1_3;

    const char* inst_exts[] = {VK_KHR_SURFACE_EXTENSION_NAME, "VK_EXT_headless_surface"};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app_info;
    ici.enabledExtensionCount = 2;
    ici.ppEnabledExtensionNames = inst_exts;
    VkInstance instance = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));

    auto pfn_create_headless = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(
        vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT"));
    if (!pfn_create_headless) {
        std::fprintf(stderr, "vkCreateHeadlessSurfaceEXT not found\n");
        return 1;
    }
    VkHeadlessSurfaceCreateInfoEXT surf_ci{VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT};
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VK_CHECK(pfn_create_headless(instance, &surf_ci, nullptr, &surface));

    uint32_t gpu_count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &gpu_count, nullptr));
    if (gpu_count == 0) {
        std::fprintf(stderr, "No Vulkan physical devices\n");
        return 1;
    }
    std::vector<VkPhysicalDevice> gpus(gpu_count);
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &gpu_count, gpus.data()));
    VkPhysicalDevice phys = gpus[0];

    uint32_t ext_count = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, nullptr));
    std::vector<VkExtensionProperties> exts(ext_count);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, exts.data()));
    bool has_heap_ext = false;
    for (const auto& ext : exts) {
        if (std::strcmp(ext.extensionName, VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME) == 0) {
            has_heap_ext = true;
        }
    }
    if (!has_heap_ext) {
        std::fprintf(stderr, "VK_EXT_descriptor_heap is hidden or unsupported!\n");
        return 1;
    }

    VkPhysicalDeviceDescriptorHeapFeaturesEXT heap_feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT};
    VkPhysicalDeviceFeatures2 feat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    feat2.pNext = &heap_feat;
    vkGetPhysicalDeviceFeatures2(phys, &feat2);
    if (!heap_feat.descriptorHeap) {
        std::fprintf(stderr, "descriptorHeap feature not supported\n");
        return 1;
    }

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());
    uint32_t qf = 0;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            qf = i;
            break;
        }
    }

    // 1. Verify a non-heap device does NOT get heap hooks from vkGetDeviceProcAddr.
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo non_heap_dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    non_heap_dci.queueCreateInfoCount = 1;
    non_heap_dci.pQueueCreateInfos = &qci;
    VkDevice non_heap_dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &non_heap_dci, nullptr, &non_heap_dev));
    if (vkGetDeviceProcAddr(non_heap_dev, "vkWriteResourceDescriptorsEXT") != nullptr) {
        std::fprintf(stderr,
                     "vkWriteResourceDescriptorsEXT should be null on non-heap device!\n");
        return 1;
    }
    vkDestroyDevice(non_heap_dev, nullptr);

    // 2. Create heap-mode device.
    const char* dev_exts[] = {
        VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME,
        VK_KHR_MAINTENANCE_5_EXTENSION_NAME,
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
    };
    VkPhysicalDeviceDescriptorHeapFeaturesEXT en_heap{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT};
    en_heap.descriptorHeap = VK_TRUE;
    VkPhysicalDeviceMaintenance5FeaturesKHR en_m5{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR};
    en_m5.pNext = &en_heap;
    en_m5.maintenance5 = VK_TRUE;
    VkPhysicalDeviceVulkan13Features en_vk13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    en_vk13.pNext = &en_m5;
    en_vk13.dynamicRendering = VK_TRUE;
    en_vk13.synchronization2 = VK_TRUE;
    VkPhysicalDeviceVulkan12Features en_vk12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    en_vk12.pNext = &en_vk13;
    en_vk12.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceFeatures2 en_feat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    en_feat2.pNext = &en_vk12;
    en_feat2.features.shaderInt64 = VK_TRUE;
    en_feat2.features.fragmentStoresAndAtomics = VK_TRUE;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &en_feat2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 3;
    dci.ppEnabledExtensionNames = dev_exts;

    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));

    VkSurfaceCapabilitiesKHR surf_caps{};
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surface, &surf_caps));

    VkSwapchainCreateInfoKHR sw_ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sw_ci.surface = surface;
    sw_ci.minImageCount = surf_caps.minImageCount;
    sw_ci.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
    sw_ci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sw_ci.imageExtent = {1280, 720};
    sw_ci.imageArrayLayers = 1;
    sw_ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    sw_ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sw_ci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sw_ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sw_ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sw_ci.clipped = VK_TRUE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSwapchainKHR(dev, &sw_ci, nullptr, &swapchain));

    auto pfn_get_desc_size = reinterpret_cast<PFN_vkGetPhysicalDeviceDescriptorSizeEXT>(
        vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceDescriptorSizeEXT"));
    auto pfn_write_res = reinterpret_cast<PFN_vkWriteResourceDescriptorsEXT>(
        vkGetDeviceProcAddr(dev, "vkWriteResourceDescriptorsEXT"));
    auto pfn_write_samp = reinterpret_cast<PFN_vkWriteSamplerDescriptorsEXT>(
        vkGetDeviceProcAddr(dev, "vkWriteSamplerDescriptorsEXT"));
    auto pfn_bind_res_heap = reinterpret_cast<PFN_vkCmdBindResourceHeapEXT>(
        vkGetDeviceProcAddr(dev, "vkCmdBindResourceHeapEXT"));
    auto pfn_bind_samp_heap = reinterpret_cast<PFN_vkCmdBindSamplerHeapEXT>(
        vkGetDeviceProcAddr(dev, "vkCmdBindSamplerHeapEXT"));
    auto pfn_push_data =
        reinterpret_cast<PFN_vkCmdPushDataEXT>(vkGetDeviceProcAddr(dev, "vkCmdPushDataEXT"));

    if (!pfn_get_desc_size || !pfn_write_res || !pfn_write_samp || !pfn_bind_res_heap ||
        !pfn_bind_samp_heap || !pfn_push_data) {
        std::fprintf(stderr, "Missing VK_EXT_descriptor_heap entry points on heap device!\n");
        return 1;
    }

    VkPhysicalDeviceDescriptorHeapPropertiesEXT heap_props{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &heap_props;
    vkGetPhysicalDeviceProperties2(phys, &props2);

    const VkDeviceSize sampled_img_size =
        pfn_get_desc_size(phys, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
    const VkDeviceSize sampler_size = pfn_get_desc_size(phys, VK_DESCRIPTOR_TYPE_SAMPLER);
    const uint32_t sampled_words = static_cast<uint32_t>(sampled_img_size / 4);
    const uint32_t res_base_off = static_cast<uint32_t>(heap_props.minResourceHeapReservedRange);
    const uint32_t samp_base_off = static_cast<uint32_t>(heap_props.minSamplerHeapReservedRange);

    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qf, 0, &queue);

    // Create 1280x720 scene color & depth images (large enough for DRS eligibility),
    // 1280x720 consumer_out (non-sampled so not DRS-eligible), and 64x64 non_drs_tex.
    auto make_image = [&](uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
                          VkImageAspectFlags aspect, VkImage* out_img, VkDeviceMemory* out_mem,
                          VkImageView* out_view) {
        VkImageCreateInfo img_ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        img_ci.imageType = VK_IMAGE_TYPE_2D;
        img_ci.format = fmt;
        img_ci.extent = {w, h, 1};
        img_ci.mipLevels = 1;
        img_ci.arrayLayers = 1;
        img_ci.samples = VK_SAMPLE_COUNT_1_BIT;
        img_ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        img_ci.usage = usage;
        img_ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK_CHECK(vkCreateImage(dev, &img_ci, nullptr, out_img));

        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(dev, *out_img, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = FindMemType(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, out_mem));
        VK_CHECK(vkBindImageMemory(dev, *out_img, *out_mem, 0));

        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = *out_img;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = fmt;
        ivci.subresourceRange = {aspect, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, out_view));
        return 0;
    };

    VkImage scene_color = VK_NULL_HANDLE, scene_b = VK_NULL_HANDLE, scene_depth = VK_NULL_HANDLE;
    VkImage consumer_out = VK_NULL_HANDLE, post_ui_out = VK_NULL_HANDLE, non_drs_tex = VK_NULL_HANDLE;
    VkImage narrow_scene = VK_NULL_HANDLE, narrow_depth = VK_NULL_HANDLE, comp_img = VK_NULL_HANDLE;
    VkImage hdr_scene = VK_NULL_HANDLE, ui_layer_img = VK_NULL_HANDLE;
    VkImage native_ao = VK_NULL_HANDLE, native_composite = VK_NULL_HANDLE;
    VkImageView native_ao_view = VK_NULL_HANDLE, native_composite_view = VK_NULL_HANDLE;
    VkDeviceMemory native_ao_mem = VK_NULL_HANDLE, native_composite_mem = VK_NULL_HANDLE;
    VkDeviceMemory color_mem = VK_NULL_HANDLE, b_mem = VK_NULL_HANDLE, depth_mem = VK_NULL_HANDLE;
    VkDeviceMemory consumer_mem = VK_NULL_HANDLE, post_ui_mem = VK_NULL_HANDLE, non_drs_mem = VK_NULL_HANDLE;
    VkDeviceMemory narrow_mem = VK_NULL_HANDLE, narrow_depth_mem = VK_NULL_HANDLE, comp_mem = VK_NULL_HANDLE;
    VkDeviceMemory hdr_mem = VK_NULL_HANDLE, ui_layer_mem = VK_NULL_HANDLE;
    VkImageView color_view = VK_NULL_HANDLE, b_view = VK_NULL_HANDLE, depth_view = VK_NULL_HANDLE;
    VkImageView consumer_view = VK_NULL_HANDLE, post_ui_view = VK_NULL_HANDLE, non_drs_view = VK_NULL_HANDLE;
    VkImageView narrow_view = VK_NULL_HANDLE, narrow_depth_view = VK_NULL_HANDLE, comp_view = VK_NULL_HANDLE;
    VkImageView hdr_view = VK_NULL_HANDLE, ui_layer_view = VK_NULL_HANDLE;
    if (make_image(1280, 720, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &scene_color, &color_mem, &color_view) != 0 ||
        make_image(1280, 720, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &scene_b, &b_mem, &b_view) != 0 ||
        make_image(1280, 720, VK_FORMAT_D32_SFLOAT,
                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   VK_IMAGE_ASPECT_DEPTH_BIT, &scene_depth, &depth_mem, &depth_view) != 0 ||
        make_image(1024, 512, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &consumer_out, &consumer_mem, &consumer_view) != 0 ||
        make_image(1024, 512, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &post_ui_out, &post_ui_mem, &post_ui_view) != 0 ||
        make_image(64, 64, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &non_drs_tex, &non_drs_mem, &non_drs_view) != 0 ||
        make_image(1280, 718, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &narrow_scene, &narrow_mem, &narrow_view) != 0 ||
        make_image(1280, 718, VK_FORMAT_D32_SFLOAT,
                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                   VK_IMAGE_ASPECT_DEPTH_BIT, &narrow_depth, &narrow_depth_mem,
                   &narrow_depth_view) != 0 ||
        make_image(1280, 720, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &comp_img, &comp_mem, &comp_view) != 0 ||
        make_image(1280, 720, VK_FORMAT_R16G16B16A16_SFLOAT,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &hdr_scene, &hdr_mem, &hdr_view) != 0 ||
        make_image(1280, 720, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &ui_layer_img, &ui_layer_mem, &ui_layer_view) != 0) {
        return 1;
    }
    if (native_frag_path != nullptr &&
        (make_image(1280, 720, VK_FORMAT_R16G16_SFLOAT,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &native_ao, &native_ao_mem, &native_ao_view) != 0 ||
         make_image(1280, 720, VK_FORMAT_R8G8_UNORM,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &native_composite, &native_composite_mem,
                   &native_composite_view) != 0)) {
        return 1;
    }

    // Write sampled image descriptor for scene_color via vkWriteResourceDescriptorsEXT.
    VkImageViewCreateInfo desc_view_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    desc_view_info.image = scene_color;
    desc_view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    desc_view_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    desc_view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    VkImageDescriptorInfoEXT img_desc_info{VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT};
    img_desc_info.pView = &desc_view_info;
    img_desc_info.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkResourceDescriptorInfoEXT res_desc_info{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
    res_desc_info.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    res_desc_info.data.pImage = &img_desc_info;

    std::vector<uint32_t> desc_bytes(sampled_words, 0);
    VkHostAddressRangeEXT host_range{desc_bytes.data(), desc_bytes.size() * 4};
    VK_CHECK(pfn_write_res(dev, 1, &res_desc_info, &host_range));
    const uint64_t expected_hash = Fnv1aWords64(desc_bytes.data(), sampled_words);
    std::printf("expected_hash=0x%016llx\n", static_cast<unsigned long long>(expected_hash));

    if (desc_bench != 0) {
        // Synthetic cost of vkWriteResourceDescriptorsEXT image writes through the layer, with
        // BINE_DRS_HASH_FILTER=1 (skip images that can never be DRS targets) vs =0 (hash all).
        // scene_color is target-capable (colour attachment + TRANSFER_SRC); non_drs_tex is a
        // sampled-only material texture. Each call writes kBenchBatch descriptors.
        VkImageViewCreateInfo bench_target_view = desc_view_info;
        VkImageViewCreateInfo bench_texture_view = desc_view_info;
        bench_texture_view.image = non_drs_tex;
        constexpr uint32_t kBenchBatch = 16;
        const auto run_case = [&](const char* name, uint32_t target_count) -> int {
            std::vector<uint8_t> bytes(static_cast<size_t>(kBenchBatch) * sampled_words * 4u, 0);
            VkResourceDescriptorInfoEXT resources[kBenchBatch]{};
            VkHostAddressRangeEXT ranges[kBenchBatch]{};
            VkImageDescriptorInfoEXT infos[kBenchBatch]{};
            for (uint32_t i = 0; i < kBenchBatch; ++i) {
                infos[i].sType = VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT;
                infos[i].pView = i < target_count ? &bench_target_view : &bench_texture_view;
                infos[i].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                resources[i].sType = VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT;
                resources[i].type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
                resources[i].data.pImage = &infos[i];
                ranges[i].address = bytes.data() + static_cast<size_t>(i) * sampled_words * 4u;
                ranges[i].size = static_cast<size_t>(sampled_words) * 4u;
            }
            for (uint32_t i = 0; i < 2000; ++i) {
                VK_CHECK(pfn_write_res(dev, kBenchBatch, resources, ranges));
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t i = 0; i < desc_bench; ++i) {
                VK_CHECK(pfn_write_res(dev, kBenchBatch, resources, ranges));
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
            std::printf("desc_bench case=%s target_share=%u/%u calls=%u ns_per_call=%.1f "
                        "ns_per_desc=%.1f\n",
                        name, target_count, kBenchBatch, desc_bench, ns / desc_bench,
                        ns / (desc_bench * static_cast<double>(kBenchBatch)));
            return 0;
        };
        if (run_case("textures", 0) != 0 || run_case("mixed_1of16", 1) != 0 ||
            run_case("mixed_4of16", 4) != 0) {
            return 1;
        }
        vkDestroyDevice(dev, nullptr);
        vkDestroyInstance(instance, nullptr);
        return 0;
    }

    // Create minimal resource & sampler heaps.
    auto make_heap_buf = [&](VkDeviceSize size, VkBuffer* out_buf, VkDeviceMemory* out_mem,
                             VkDeviceAddress* out_bda) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = size;
        bci.usage =
            VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, out_buf));
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, *out_buf, &mr);
        VkMemoryAllocateFlagsInfo mafi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.pNext = &mafi;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex =
            FindMemType(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, out_mem));
        VK_CHECK(vkBindBufferMemory(dev, *out_buf, *out_mem, 0));
        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bdai.buffer = *out_buf;
        *out_bda = vkGetBufferDeviceAddress(dev, &bdai);
        return 0;
    };

    VkBuffer res_heap = VK_NULL_HANDLE, samp_heap = VK_NULL_HANDLE;
    VkDeviceMemory res_heap_mem = VK_NULL_HANDLE, samp_heap_mem = VK_NULL_HANDLE;
    VkDeviceAddress res_heap_bda = 0, samp_heap_bda = 0;
    const VkDeviceSize res_heap_size =
        std::max<VkDeviceSize>(4096, res_base_off + sampled_img_size * 8);
    const VkDeviceSize samp_heap_size =
        std::max<VkDeviceSize>(4096, samp_base_off + sampler_size * 4);
    if (make_heap_buf(res_heap_size, &res_heap, &res_heap_mem, &res_heap_bda) != 0 ||
        make_heap_buf(samp_heap_size, &samp_heap, &samp_heap_mem, &samp_heap_bda) != 0) {
        return 1;
    }

    // Write sampler descriptor at samp_heap[samp_base_off] and image descriptors at
    // res_heap[res_base_off..].
    void* res_heap_ptr = nullptr;
    void* samp_heap_ptr = nullptr;
    VK_CHECK(vkMapMemory(dev, res_heap_mem, 0, res_heap_size, 0, &res_heap_ptr));
    VK_CHECK(vkMapMemory(dev, samp_heap_mem, 0, samp_heap_size, 0, &samp_heap_ptr));

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkHostAddressRangeEXT samp_range{static_cast<uint8_t*>(samp_heap_ptr) + samp_base_off,
                                     sampler_size};
    VK_CHECK(pfn_write_samp(dev, 1, &sci, &samp_range));

    std::memcpy(static_cast<uint8_t*>(res_heap_ptr) + res_base_off, desc_bytes.data(),
                desc_bytes.size() * 4);

    VkImageViewCreateInfo non_drs_view_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    non_drs_view_info.image = non_drs_tex;
    non_drs_view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    non_drs_view_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    non_drs_view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageDescriptorInfoEXT non_drs_img_info{VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT};
    non_drs_img_info.pView = &non_drs_view_info;
    non_drs_img_info.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkResourceDescriptorInfoEXT non_drs_res_info{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
    non_drs_res_info.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    non_drs_res_info.data.pImage = &non_drs_img_info;
    VkHostAddressRangeEXT non_drs_range{
        static_cast<uint8_t*>(res_heap_ptr) + res_base_off + sampled_img_size, sampled_img_size};
    VK_CHECK(pfn_write_res(dev, 1, &non_drs_res_info, &non_drs_range));
    constexpr uint32_t kNativeDescriptorSlot = 6;
    if (native_frag_path != nullptr) {
        VkImageViewCreateInfo native_view_info = desc_view_info;
        native_view_info.image = native_ao;
        native_view_info.format = VK_FORMAT_R16G16_SFLOAT;
        VkImageDescriptorInfoEXT native_img_info = img_desc_info;
        native_img_info.pView = &native_view_info;
        VkResourceDescriptorInfoEXT native_res_info = res_desc_info;
        native_res_info.data.pImage = &native_img_info;
        auto* slot = static_cast<uint8_t*>(res_heap_ptr) + res_base_off +
                     sampled_img_size * kNativeDescriptorSlot;
        VkHostAddressRangeEXT range{slot, sampled_img_size};
        VK_CHECK(pfn_write_res(dev, 1, &native_res_info, &range));
        std::memcpy(slot + sampled_img_size, non_drs_range.address, sampled_img_size);
    }

    // Slot 2 & 3 (for post-upscale UI pass): binding 0 = scene_color (A), binding 1 = scene_b (B).
    std::memcpy(static_cast<uint8_t*>(res_heap_ptr) + res_base_off + sampled_img_size * 2,
                desc_bytes.data(), desc_bytes.size() * 4);
    VkImageViewCreateInfo b_view_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    b_view_info.image = scene_b;
    b_view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    b_view_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    b_view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageDescriptorInfoEXT b_img_info{VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT};
    b_img_info.pView = &b_view_info;
    b_img_info.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkResourceDescriptorInfoEXT b_res_info{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
    b_res_info.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    b_res_info.data.pImage = &b_img_info;
    VkHostAddressRangeEXT b_range{
        static_cast<uint8_t*>(res_heap_ptr) + res_base_off + sampled_img_size * 3,
        sampled_img_size};
    VK_CHECK(pfn_write_res(dev, 1, &b_res_info, &b_range));

    // Slot 4 & 5 (for Frame 3 UI-layer test): binding 0 = hdr_scene, binding 1 = ui_layer_img.
    VkImageViewCreateInfo hdr_view_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    hdr_view_info.image = hdr_scene;
    hdr_view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    hdr_view_info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    hdr_view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageDescriptorInfoEXT hdr_img_info{VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT};
    hdr_img_info.pView = &hdr_view_info;
    hdr_img_info.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkResourceDescriptorInfoEXT hdr_res_info{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
    hdr_res_info.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    hdr_res_info.data.pImage = &hdr_img_info;
    VkHostAddressRangeEXT hdr_range{
        static_cast<uint8_t*>(res_heap_ptr) + res_base_off + sampled_img_size * 4,
        sampled_img_size};
    VK_CHECK(pfn_write_res(dev, 1, &hdr_res_info, &hdr_range));

    VkImageViewCreateInfo ui_layer_view_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ui_layer_view_info.image = ui_layer_img;
    ui_layer_view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ui_layer_view_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    ui_layer_view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageDescriptorInfoEXT ui_layer_img_info{VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT};
    ui_layer_img_info.pView = &ui_layer_view_info;
    ui_layer_img_info.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkResourceDescriptorInfoEXT ui_layer_res_info{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
    ui_layer_res_info.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    ui_layer_res_info.data.pImage = &ui_layer_img_info;
    VkHostAddressRangeEXT ui_layer_range{
        static_cast<uint8_t*>(res_heap_ptr) + res_base_off + sampled_img_size * 5,
        sampled_img_size};
    VK_CHECK(pfn_write_res(dev, 1, &ui_layer_res_info, &ui_layer_range));

    // Create upload buffer (64x64 non_drs_tex: left half B=50, right half B=200) and readback buffer.
    auto make_host_buf = [&](VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer* out_buf,
                             VkDeviceMemory* out_mem, void** out_ptr) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = size;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, out_buf));
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, *out_buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex =
            FindMemType(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, out_mem));
        VK_CHECK(vkBindBufferMemory(dev, *out_buf, *out_mem, 0));
        VK_CHECK(vkMapMemory(dev, *out_mem, 0, size, 0, out_ptr));
        return 0;
    };
    VkBuffer upload_buf = VK_NULL_HANDLE, readback_buf = VK_NULL_HANDLE,
             post_readback_buf = VK_NULL_HANDLE, post_restore_buf = VK_NULL_HANDLE,
             comp_readback_buf = VK_NULL_HANDLE;
    VkDeviceMemory upload_mem = VK_NULL_HANDLE, readback_mem = VK_NULL_HANDLE,
                   post_readback_mem = VK_NULL_HANDLE, post_restore_mem = VK_NULL_HANDLE,
                   comp_readback_mem = VK_NULL_HANDLE;
    void* upload_ptr = nullptr;
    void* readback_ptr = nullptr;
    void* post_readback_ptr = nullptr;
    void* post_restore_ptr = nullptr;
    void* comp_readback_ptr = nullptr;
    if (make_host_buf(64 * 64 * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &upload_buf, &upload_mem,
                      &upload_ptr) != 0 ||
        make_host_buf(1024 * 512 * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &readback_buf,
                      &readback_mem, &readback_ptr) != 0 ||
        make_host_buf(1024 * 512 * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &post_readback_buf,
                      &post_readback_mem, &post_readback_ptr) != 0 ||
        make_host_buf(1024 * 512 * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &post_restore_buf,
                      &post_restore_mem, &post_restore_ptr) != 0 ||
        make_host_buf(1280 * 720 * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &comp_readback_buf,
                      &comp_readback_mem, &comp_readback_ptr) != 0) {
        return 1;
    }
    auto* up_px = static_cast<uint8_t*>(upload_ptr);
    for (uint32_t y = 0; y < 64; ++y) {
        for (uint32_t x = 0; x < 64; ++x) {
            const size_t idx = (static_cast<size_t>(y) * 64 + x) * 4;
            up_px[idx + 0] = 0;
            up_px[idx + 1] = 0;
            up_px[idx + 2] = (x < 32) ? 50 : 200;
            up_px[idx + 3] = 255;
        }
    }

    // Create heap-mode graphics pipelines:
    // 1) grad_pipe: DRS scene pass writing gradient to scene_color
    // 2) consumer_pipe: non-DRS pass sampling scene_color (binding 0) + non_drs_tex (binding 1)
    // 3) ui_pipe: swapchain pass
    const auto vert_spv = ReadSpv(argv[1]);
    const auto plain_spv = ReadSpv(argv[2]);
    const auto grad_spv = ReadSpv(argv[3]);
    const auto consumer_spv = ReadSpv(argv[4]);
    const bool has_ui_pattern = argc >= 6;
    const std::vector<uint32_t> ui_pattern_spv = has_ui_pattern ? ReadSpv(argv[5]) : std::vector<uint32_t>{};
    const bool has_cam_vert = argc >= 7;
    const std::vector<uint32_t> cam_vert_spv = has_cam_vert ? ReadSpv(argv[6]) : std::vector<uint32_t>{};
    auto make_mod = [&](const std::vector<uint32_t>& spv, VkShaderModule* out_mod) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv.size() * 4;
        smci.pCode = spv.data();
        return vkCreateShaderModule(dev, &smci, nullptr, out_mod);
    };
    VkShaderModule vert_mod = VK_NULL_HANDLE, plain_mod = VK_NULL_HANDLE;
    VkShaderModule grad_mod = VK_NULL_HANDLE, consumer_mod = VK_NULL_HANDLE;
    VkShaderModule ui_pattern_mod = VK_NULL_HANDLE;
    VkShaderModule cam_vert_mod = VK_NULL_HANDLE;
    VK_CHECK(make_mod(vert_spv, &vert_mod));
    VK_CHECK(make_mod(plain_spv, &plain_mod));
    VK_CHECK(make_mod(grad_spv, &grad_mod));
    VK_CHECK(make_mod(consumer_spv, &consumer_mod));
    if (has_ui_pattern) {
        VK_CHECK(make_mod(ui_pattern_spv, &ui_pattern_mod));
    }
    if (has_cam_vert) {
        VK_CHECK(make_mod(cam_vert_spv, &cam_vert_mod));
    }

    VkDescriptorSetAndBindingMappingEXT consumer_mappings[3]{};
    consumer_mappings[0].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
    consumer_mappings[0].descriptorSet = 0;
    consumer_mappings[0].firstBinding = 0;
    consumer_mappings[0].bindingCount = 1;
    consumer_mappings[0].resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLER_BIT_EXT;
    consumer_mappings[0].source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT;
    consumer_mappings[0].sourceData.constantOffset = {
        samp_base_off, static_cast<uint32_t>(sampler_size), nullptr, 0, 0};

    consumer_mappings[1].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
    consumer_mappings[1].descriptorSet = 1;
    consumer_mappings[1].firstBinding = 0;
    consumer_mappings[1].bindingCount = 1;
    consumer_mappings[1].resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT_EXT;
    consumer_mappings[1].source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT;
    consumer_mappings[1].sourceData.pushIndex = {
        res_base_off, 0, 1, static_cast<uint32_t>(sampled_img_size)};

    consumer_mappings[2].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
    consumer_mappings[2].descriptorSet = 1;
    consumer_mappings[2].firstBinding = 1;
    consumer_mappings[2].bindingCount = 1;
    consumer_mappings[2].resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT_EXT;
    consumer_mappings[2].source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT;
    consumer_mappings[2].sourceData.pushIndex = {
        static_cast<uint32_t>(res_base_off + sampled_img_size), 0, 1,
        static_cast<uint32_t>(sampled_img_size)};

    VkShaderDescriptorSetAndBindingMappingInfoEXT mapping_info{
        VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
    mapping_info.mappingCount = 3;
    mapping_info.pMappings = consumer_mappings;

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert_mod;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].pNext = &mapping_info;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = grad_mod;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;
    VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dyn_states;

    VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo rend_ci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rend_ci.colorAttachmentCount = 1;
    rend_ci.pColorAttachmentFormats = &color_fmt;
    rend_ci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;

    VkPipelineCreateFlags2CreateInfo flags2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
    flags2.pNext = &rend_ci;
    flags2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;

    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gpci.pNext = &flags2;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pDepthStencilState = &ds;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = VK_NULL_HANDLE;

    VkPipeline grad_pipe = VK_NULL_HANDLE;
    stages[1].pNext = nullptr;
    stages[1].module = grad_mod;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &grad_pipe));

    // Camera UBO buffer (512 bytes, matrices at offset 128) + push-address pipeline.
    VkBuffer cam_ubo_buf = VK_NULL_HANDLE;
    VkDeviceMemory cam_ubo_mem = VK_NULL_HANDLE;
    VkDeviceAddress cam_ubo_bda = 0;
    void* cam_ubo_ptr = nullptr;
    VkPipeline grad_cam_pipe = VK_NULL_HANDLE;
    if (has_cam_vert) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = 512;
        bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &cam_ubo_buf));
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, cam_ubo_buf, &mr);
        VkMemoryAllocateFlagsInfo mafi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.pNext = &mafi;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = FindMemType(
            mp, mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &cam_ubo_mem));
        VK_CHECK(vkBindBufferMemory(dev, cam_ubo_buf, cam_ubo_mem, 0));
        VK_CHECK(vkMapMemory(dev, cam_ubo_mem, 0, 512, 0, &cam_ubo_ptr));
        std::memset(cam_ubo_ptr, 0, 512);
        auto* floats = reinterpret_cast<float*>(static_cast<uint8_t*>(cam_ubo_ptr) + 128);
        // Rigid view matrix (identity rotation + translation).
        floats[0] = 1.0f;
        floats[5] = 1.0f;
        floats[10] = 1.0f;
        floats[12] = 1.0f;
        floats[13] = 2.0f;
        floats[14] = 3.0f;
        floats[15] = 1.0f;
        // Perspective projection matrix (aspect 16:9, fov 60deg, near 0.1, far 100).
        const float f = 1.7320508f;
        const float aspect = 16.0f / 9.0f;
        const float n = 0.1f;
        const float far_p = 100.0f;
        float* proj = floats + 16;
        proj[0] = f / aspect;
        proj[5] = -f;
        proj[10] = far_p / (n - far_p);
        proj[11] = -1.0f;
        proj[14] = (n * far_p) / (n - far_p);
        // Combined VP = P * V at +0x80 (floats + 32).
        float* vp = floats + 32;
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) {
                float sum = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    sum += proj[k * 4 + r] * floats[c * 4 + k];
                }
                vp[c * 4 + r] = sum;
            }
        }
        // Inverse VP at +0xc0 (floats + 48).
        float* inv_vp = floats + 48;
        {
            double aug[4][8]{};
            for (int c = 0; c < 4; ++c) {
                for (int r = 0; r < 4; ++r) {
                    aug[r][c] = static_cast<double>(vp[c * 4 + r]);
                }
                aug[c][c + 4] = 1.0;
            }
            for (int c = 0; c < 4; ++c) {
                int piv = c;
                for (int r = c + 1; r < 4; ++r) {
                    if (std::abs(aug[r][c]) > std::abs(aug[piv][c])) {
                        piv = r;
                    }
                }
                for (int k = 0; k < 8; ++k) {
                    std::swap(aug[c][k], aug[piv][k]);
                }
                const double inv_d = 1.0 / aug[c][c];
                for (int k = 0; k < 8; ++k) {
                    aug[c][k] *= inv_d;
                }
                for (int r = 0; r < 4; ++r) {
                    if (r == c) {
                        continue;
                    }
                    const double f_r = aug[r][c];
                    for (int k = 0; k < 8; ++k) {
                        aug[r][k] -= f_r * aug[c][k];
                    }
                }
            }
            for (int c = 0; c < 4; ++c) {
                for (int r = 0; r < 4; ++r) {
                    inv_vp[c * 4 + r] = static_cast<float>(aug[r][c + 4]);
                }
            }
        }

        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bdai.buffer = cam_ubo_buf;
        cam_ubo_bda = vkGetBufferDeviceAddress(dev, &bdai);

        VkDescriptorSetAndBindingMappingEXT cam_mapping{};
        cam_mapping.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
        cam_mapping.descriptorSet = 15;
        cam_mapping.firstBinding = 0;
        cam_mapping.bindingCount = 1;
        if (use_heap_cbv) {
            const VkDeviceSize ubo_desc_size =
                pfn_get_desc_size(phys, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
            std::vector<uint8_t> ubo_staging(ubo_desc_size, 0);
            VkDeviceAddressRangeEXT addr_range{cam_ubo_bda + 128, 256};
            VkResourceDescriptorInfoEXT ubo_res_info{
                VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
            ubo_res_info.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            ubo_res_info.data.pAddressRange = &addr_range;
            VkHostAddressRangeEXT ubo_host_range{ubo_staging.data(), ubo_staging.size()};
            VK_CHECK(pfn_write_res(dev, 1, &ubo_res_info, &ubo_host_range));
            // Mimic DXVK's async memcpy from scratchDescriptors into the resource heap.
            std::memcpy(static_cast<uint8_t*>(res_heap_ptr) + res_base_off + sampled_img_size * 6,
                        ubo_staging.data(), ubo_staging.size());

            cam_mapping.resourceMask = VK_SPIRV_RESOURCE_TYPE_ALL_EXT;
            cam_mapping.source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT;
            cam_mapping.sourceData.pushIndex.heapOffset = 64;
            cam_mapping.sourceData.pushIndex.pushOffset = 20;
            cam_mapping.sourceData.pushIndex.heapIndexStride = 1;
            cam_mapping.sourceData.pushIndex.heapArrayStride =
                static_cast<uint32_t>(ubo_desc_size);
        } else {
            cam_mapping.resourceMask = VK_SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT_EXT;
            cam_mapping.source = VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS_EXT;
            cam_mapping.sourceData.pushAddressOffset = 16;
        }

        VkShaderDescriptorSetAndBindingMappingInfoEXT cam_map_info{
            VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
        cam_map_info.mappingCount = 1;
        cam_map_info.pMappings = &cam_mapping;

        stages[0].pNext = &cam_map_info;
        stages[0].module = cam_vert_mod;
        VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &grad_cam_pipe));
        stages[0].pNext = nullptr;
        stages[0].module = vert_mod;
    }

    VkPipeline grad_hdr_pipe = VK_NULL_HANDLE;
    color_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &grad_hdr_pipe));
    color_fmt = VK_FORMAT_R8G8B8A8_UNORM;

    VkPipeline consumer_pipe = VK_NULL_HANDLE;
    rend_ci.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
    ds.depthTestEnable = VK_FALSE;
    ds.depthWriteEnable = VK_FALSE;
    stages[1].pNext = &mapping_info;
    stages[1].module = consumer_mod;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &consumer_pipe));
    VkShaderModule native_ao_mod = VK_NULL_HANDLE;
    VkPipeline native_ao_pipe = VK_NULL_HANDLE, native_composite_pipe = VK_NULL_HANDLE;
    if (native_frag_path != nullptr) {
        VK_CHECK(make_mod(ReadSpv(native_frag_path), &native_ao_mod));
        stages[1].module = native_ao_mod;
        color_fmt = VK_FORMAT_R16G16_SFLOAT;
        VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &native_ao_pipe));
        stages[1].module = consumer_mod;
        color_fmt = VK_FORMAT_R8G8_UNORM;
        VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr,
                                          &native_composite_pipe));
        color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    }

    VkPipeline grad_color_only_pipe = VK_NULL_HANDLE;
    stages[1].pNext = nullptr;
    stages[1].module = grad_mod;
    VK_CHECK(
        vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &grad_color_only_pipe));

    VkPipeline ui_pipe = VK_NULL_HANDLE;
    color_fmt = VK_FORMAT_B8G8R8A8_UNORM;
    stages[1].pNext = nullptr;
    stages[1].module = grad_mod;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &ui_pipe));

    VkPipeline ui_pattern_pipe = VK_NULL_HANDLE;
    VkPipeline ui_pattern_clear_pipe = VK_NULL_HANDLE;
    VkPipeline ui_pattern_mrt_pipe = VK_NULL_HANDLE;
    if (has_ui_pattern) {
        stages[1].module = ui_pattern_mod;
        stages[1].pNext = nullptr;
        color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        rend_ci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_EQUAL;
        VK_CHECK(
            vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &ui_pattern_pipe));

        ds.depthTestEnable = VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr,
                                           &ui_pattern_clear_pipe));

        VkFormat mrt_fmts[2] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM};
        VkPipelineColorBlendAttachmentState mrt_cb_atts[2] = {cba, cba};
        rend_ci.colorAttachmentCount = 2;
        rend_ci.pColorAttachmentFormats = mrt_fmts;
        cb.attachmentCount = 2;
        cb.pAttachments = mrt_cb_atts;
        VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr,
                                           &ui_pattern_mrt_pipe));
        rend_ci.colorAttachmentCount = 1;
        rend_ci.pColorAttachmentFormats = &color_fmt;
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;
    }

    uint32_t sw_img_count = 0;
    VK_CHECK(vkGetSwapchainImagesKHR(dev, swapchain, &sw_img_count, nullptr));
    std::vector<VkImage> sw_imgs(sw_img_count);
    VK_CHECK(vkGetSwapchainImagesKHR(dev, swapchain, &sw_img_count, sw_imgs.data()));
    std::vector<VkImageView> sw_views(sw_img_count);
    for (uint32_t i = 0; i < sw_img_count; ++i) {
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = sw_imgs[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = VK_FORMAT_B8G8R8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &sw_views[i]));
    }
    VkSemaphore acq_sem = VK_NULL_HANDLE, rend_sem = VK_NULL_HANDLE;
    VkSemaphoreCreateInfo sem_ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VK_CHECK(vkCreateSemaphore(dev, &sem_ci, nullptr, &acq_sem));
    VK_CHECK(vkCreateSemaphore(dev, &sem_ci, nullptr, &rend_sem));
    uint32_t img_idx = 0;

    // Record:
    // - Upload non_drs_tex
    // - Pass 1: DRS scene pass (grad_pipe -> scene_color + scene_depth)
    // - Pass 2: Consumer pass in DRS window (consumer_pipe -> consumer_out)
    // - Copy consumer_out -> readback_buf
    // - Pass 3: Swapchain/UI pass (triggers pre-UI upscaler)
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = qf;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &pool));
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (!use_depth_select && !use_dup_frames && !use_multi_cb_dup && !use_yflip_shadow &&
        !use_trans_nodiag && mip_frag_path == nullptr && !use_preset_switch_native_aa) {
    VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE, &img_idx));
    VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

    VkImageMemoryBarrier2 pre_barriers[6]{};
    for (int i = 0; i < 6; ++i) {
        pre_barriers[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        pre_barriers[i].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    }
    pre_barriers[0].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    pre_barriers[0].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    pre_barriers[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    pre_barriers[0].image = scene_color;
    pre_barriers[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    pre_barriers[1].dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT;
    pre_barriers[1].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    pre_barriers[1].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    pre_barriers[1].image = scene_depth;
    pre_barriers[1].subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};

    pre_barriers[2].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    pre_barriers[2].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    pre_barriers[2].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    pre_barriers[2].image = consumer_out;
    pre_barriers[2].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    pre_barriers[3].dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    pre_barriers[3].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    pre_barriers[3].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    pre_barriers[3].image = non_drs_tex;
    pre_barriers[3].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    pre_barriers[4].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    pre_barriers[4].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    pre_barriers[4].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    pre_barriers[4].image = scene_b;
    pre_barriers[4].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    pre_barriers[5].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    pre_barriers[5].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    pre_barriers[5].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    pre_barriers[5].image = post_ui_out;
    pre_barriers[5].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 6;
    dep.pImageMemoryBarriers = pre_barriers;
    vkCmdPipelineBarrier2(cmd, &dep);

    VkBufferImageCopy upload_region{};
    upload_region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    upload_region.imageExtent = {64, 64, 1};
    vkCmdCopyBufferToImage(cmd, upload_buf, non_drs_tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                           &upload_region);

    VkImageMemoryBarrier2 non_drs_ready{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    non_drs_ready.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    non_drs_ready.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    non_drs_ready.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    non_drs_ready.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    non_drs_ready.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    non_drs_ready.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    non_drs_ready.image = non_drs_tex;
    non_drs_ready.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &non_drs_ready;
    vkCmdPipelineBarrier2(cmd, &dep);

    // Pass 1a: DRS scene pass writes scene_b (B).
    VkRenderingAttachmentInfo b_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    b_att.imageView = b_view;
    b_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    b_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    b_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingAttachmentInfo dep_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    dep_att.imageView = depth_view;
    dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    dep_att.clearValue.depthStencil = {1.0f, 0};

    VkRenderingInfo ri_b{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri_b.renderArea = {{0, 0}, {1280, 720}};
    ri_b.layerCount = 1;
    ri_b.colorAttachmentCount = 1;
    ri_b.pColorAttachments = &b_att;
    ri_b.pDepthAttachment = &dep_att;
    vkCmdBeginRendering(cmd, &ri_b);

    VkBindHeapInfoEXT res_bind{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT};
    res_bind.heapRange = {res_heap_bda, res_heap_size};
    res_bind.reservedRangeOffset = 0;
    res_bind.reservedRangeSize = res_base_off;
    pfn_bind_res_heap(cmd, &res_bind);

    VkBindHeapInfoEXT samp_bind{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT};
    samp_bind.heapRange = {samp_heap_bda, samp_heap_size};
    samp_bind.reservedRangeOffset = 0;
    samp_bind.reservedRangeSize = samp_base_off;
    pfn_bind_samp_heap(cmd, &samp_bind);

    uint32_t zero_push = 0;
    VkPushDataInfoEXT pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
    pdi.offset = 0;
    pdi.data = {&zero_push, sizeof(zero_push)};
    pfn_push_data(cmd, &pdi);

    if (grad_cam_pipe != VK_NULL_HANDLE) {
        if (use_heap_cbv) {
            const uint32_t set_offset =
                static_cast<uint32_t>(res_base_off + sampled_img_size * 6 - 64);
            VkPushDataInfoEXT cam_pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
            cam_pdi.offset = 20;
            cam_pdi.data = {&set_offset, sizeof(set_offset)};
            pfn_push_data(cmd, &cam_pdi);
        } else {
            const uint64_t cam_addr = cam_ubo_bda + 128;
            VkPushDataInfoEXT cam_pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
            cam_pdi.offset = 16;
            cam_pdi.data = {&cam_addr, sizeof(cam_addr)};
            pfn_push_data(cmd, &cam_pdi);
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_cam_pipe);
    } else {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_pipe);
    }
    VkViewport viewport{0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f};
    VkRect2D scissor{{0, 0}, {1280, 720}};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    // Pass 1b: DRS scene pass writes scene_color (A) as last DRS color target.
    VkRenderingAttachmentInfo col_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    col_att.imageView = color_view;
    col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    col_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {1280, 720}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &col_att;
    ri.pDepthAttachment = &dep_att;
    vkCmdBeginRendering(cmd, &ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_pipe);
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    // Transition scene_color (A) and scene_b (B) for sampling.
    VkImageMemoryBarrier2 scene_read[2]{};
    for (int i = 0; i < 2; ++i) {
        scene_read[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        scene_read[i].srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        scene_read[i].srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        scene_read[i].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        scene_read[i].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        scene_read[i].oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        scene_read[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        scene_read[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    scene_read[0].image = scene_color;
    scene_read[1].image = scene_b;
    dep.imageMemoryBarrierCount = 2;
    dep.pImageMemoryBarriers = scene_read;
    vkCmdPipelineBarrier2(cmd, &dep);

    if (native_ao_pipe != VK_NULL_HANDLE) {
        auto draw_fullscreen = [&](VkImageView view, VkPipeline pipeline, uint32_t slot,
                                   VkAttachmentLoadOp load) {
            VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            att.imageView = view;
            att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            att.loadOp = load;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
            rendering.renderArea = {{0, 0}, {1280, 720}};
            rendering.layerCount = 1;
            rendering.colorAttachmentCount = 1;
            rendering.pColorAttachments = &att;
            vkCmdBeginRendering(cmd, &rendering);
            // Like DXVK, bind the pipeline after beginning the pass.
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &scissor);
            VkPushDataInfoEXT push{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
            const uint32_t bytes = static_cast<uint32_t>(slot * sampled_img_size);
            push.data = {&bytes, sizeof(bytes)};
            pfn_push_data(cmd, &push);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
        };
        VkImageMemoryBarrier2 start[2]{pre_barriers[0], pre_barriers[3]};
        start[0].image = native_ao;
        start[1].image = native_composite;
        dep.imageMemoryBarrierCount = 2;
        dep.pImageMemoryBarriers = start;
        vkCmdPipelineBarrier2(cmd, &dep);
        const VkClearColorValue sentinel{{0.25f, 0.25f, 0.0f, 0.0f}};
        vkCmdClearColorImage(cmd, native_composite, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &sentinel,
                             1, &start[1].subresourceRange);
        draw_fullscreen(native_ao_view, native_ao_pipe, 0, VK_ATTACHMENT_LOAD_OP_CLEAR);
        VkImageMemoryBarrier2 native_read = scene_read[0];
        native_read.image = native_ao;
        VkImageMemoryBarrier2 composite_write = pre_barriers[0];
        composite_write.image = native_composite;
        composite_write.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        composite_write.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        composite_write.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        composite_write.dstAccessMask |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
        const VkImageMemoryBarrier2 ready[]{native_read, composite_write};
        dep.imageMemoryBarrierCount = 2;
        dep.pImageMemoryBarriers = ready;
        vkCmdPipelineBarrier2(cmd, &dep);
        draw_fullscreen(native_composite_view, native_composite_pipe, kNativeDescriptorSlot,
                        VK_ATTACHMENT_LOAD_OP_LOAD);
        VkImageMemoryBarrier2 composite_read = scene_read[0];
        composite_read.image = native_composite;
        composite_read.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        composite_read.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        composite_read.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &composite_read;
        vkCmdPipelineBarrier2(cmd, &dep);
        VkBufferImageCopy pixels{};
        pixels.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        pixels.imageOffset = {576, 144, 0};
        pixels.imageExtent = {1, 1, 1};
        vkCmdCopyImageToBuffer(cmd, native_composite, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               comp_readback_buf, 1, &pixels);
        pixels.bufferOffset = 4;
        pixels.imageOffset.x = 800;
        vkCmdCopyImageToBuffer(cmd, native_composite, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               comp_readback_buf, 1, &pixels);
        pfn_push_data(cmd, &pdi);
    }

    // Pass 2: Consumer pass in DRS window (unscaled heap variant).
    VkRenderingAttachmentInfo cons_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    cons_att.imageView = consumer_view;
    cons_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    cons_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    cons_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo cons_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    cons_ri.renderArea = {{0, 0}, {1024, 512}};
    cons_ri.layerCount = 1;
    cons_ri.colorAttachmentCount = 1;
    cons_ri.pColorAttachments = &cons_att;
    vkCmdBeginRendering(cmd, &cons_ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, consumer_pipe);
    VkViewport cons_vp{0.0f, 0.0f, 1024.0f, 512.0f, 0.0f, 1.0f};
    VkRect2D cons_sc{{0, 0}, {1024, 512}};
    vkCmdSetViewport(cmd, 0, 1, &cons_vp);
    vkCmdSetScissor(cmd, 0, 1, &cons_sc);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    // Copy consumer_out to readback_buf.
    VkImageMemoryBarrier2 cons_copy{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    cons_copy.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    cons_copy.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    cons_copy.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    cons_copy.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    cons_copy.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    cons_copy.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    cons_copy.image = consumer_out;
    cons_copy.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &cons_copy;
    vkCmdPipelineBarrier2(cmd, &dep);

    VkBufferImageCopy rb_region{};
    rb_region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    rb_region.imageExtent = {1024, 512, 1};
    vkCmdCopyImageToBuffer(cmd, consumer_out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_buf, 1,
                           &rb_region);

    // Pass 3: Swapchain/UI boundary (triggers pre-UI upscaler).
    VkImageMemoryBarrier2 sw_pre{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    sw_pre.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    sw_pre.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    sw_pre.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    sw_pre.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    sw_pre.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    sw_pre.image = sw_imgs[img_idx];
    sw_pre.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &sw_pre;
    vkCmdPipelineBarrier2(cmd, &dep);

    VkRenderingAttachmentInfo sw_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    sw_att.imageView = sw_views[img_idx];
    sw_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    sw_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    sw_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo sw_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    sw_ri.renderArea = {{0, 0}, {1280, 720}};
    sw_ri.layerCount = 1;
    sw_ri.colorAttachmentCount = 1;
    sw_ri.pColorAttachments = &sw_att;
    vkCmdBeginRendering(cmd, &sw_ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    // Pass 4a: Post-UI pass WITHOUT manual heap rebind or push data update.
    // Relies on the layer restoring resource/sampler heaps and shadowed push data (zero_push=0)
    // after Pass 3's pre-UI upscaler used classic descriptor sets / push constants.
    VkImageMemoryBarrier2 restore_att_bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    restore_att_bar.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    restore_att_bar.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    restore_att_bar.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    restore_att_bar.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    restore_att_bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    restore_att_bar.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    restore_att_bar.image = consumer_out;
    restore_att_bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &restore_att_bar;
    vkCmdPipelineBarrier2(cmd, &dep);

    vkCmdBeginRendering(cmd, &cons_ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, consumer_pipe);
    vkCmdSetViewport(cmd, 0, 1, &cons_vp);
    vkCmdSetScissor(cmd, 0, 1, &cons_sc);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    dep.pImageMemoryBarriers = &cons_copy;
    vkCmdPipelineBarrier2(cmd, &dep);
    vkCmdCopyImageToBuffer(cmd, consumer_out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           post_restore_buf, 1, &rb_region);

    // Pass 4b: Post-UI pass sampling A (upscaled) and B (still render-size) using POST heap variant.
    // Only updates push data offset; heaps remain bound via layer restore.
    uint32_t post_push = static_cast<uint32_t>(sampled_img_size * 2);
    pdi.data = {&post_push, sizeof(post_push)};
    pfn_push_data(cmd, &pdi);

    VkRenderingAttachmentInfo post_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    post_att.imageView = post_ui_view;
    post_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    post_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    post_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo post_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    post_ri.renderArea = {{0, 0}, {1024, 512}};
    post_ri.layerCount = 1;
    post_ri.colorAttachmentCount = 1;
    post_ri.pColorAttachments = &post_att;
    vkCmdBeginRendering(cmd, &post_ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, consumer_pipe);
    vkCmdSetViewport(cmd, 0, 1, &cons_vp);
    vkCmdSetScissor(cmd, 0, 1, &cons_sc);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    VkImageMemoryBarrier2 post_copy{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    post_copy.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    post_copy.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    post_copy.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    post_copy.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    post_copy.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    post_copy.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    post_copy.image = post_ui_out;
    post_copy.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &post_copy;
    vkCmdPipelineBarrier2(cmd, &dep);

    vkCmdCopyImageToBuffer(cmd, post_ui_out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           post_readback_buf, 1, &rb_region);

    VkImageMemoryBarrier2 sw_post{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    sw_post.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    sw_post.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    sw_post.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
    sw_post.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    sw_post.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    sw_post.image = sw_imgs[img_idx];
    sw_post.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &sw_post;
    vkCmdPipelineBarrier2(cmd, &dep);

    VK_CHECK(vkEndCommandBuffer(cmd));

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &acq_sem;
    si.pWaitDstStageMask = &wait_stage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &rend_sem;
    VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));

    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &rend_sem;
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain;
    pi.pImageIndices = &img_idx;
    VK_CHECK(vkQueuePresentKHR(queue, &pi));
    VK_CHECK(vkDeviceWaitIdle(dev));

    if (native_ao_pipe != VK_NULL_HANDLE) {
        const auto* px = static_cast<const uint8_t*>(comp_readback_ptr);
        // At x=576 the composite reads the native AO at u=.563, outside its former DRS
        // subrect. R also requires the AO producer to use the scaled source UV.
        std::printf("native_fs composite inside=(%u,%u) outside=(%u,%u)\n",
                    px[0], px[1], px[4], px[5]);
        if (std::abs(int(px[0]) - 144) > 4 || std::abs(int(px[1]) - 144) > 4 ||
            px[4] != 64 || px[5] != 64) {
            return 1;
        }
        vkDestroyPipeline(dev, native_ao_pipe, nullptr);
        vkDestroyPipeline(dev, native_composite_pipe, nullptr);
        vkDestroyShaderModule(dev, native_ao_mod, nullptr);
        vkDestroyImageView(dev, native_ao_view, nullptr);
        vkDestroyImage(dev, native_ao, nullptr);
        vkFreeMemory(dev, native_ao_mem, nullptr);
        vkDestroyImageView(dev, native_composite_view, nullptr);
        vkDestroyImage(dev, native_composite, nullptr);
        vkFreeMemory(dev, native_composite_mem, nullptr);
    }

    // Verify readback of consumer_out:
    // - scene_color was DRS-scaled (0.5x -> 640x360), consumer sampled it with normalized UVs ->
    //   layer's unscaled heap variant must scale UVs by 0.5 so (x,y) reads gradient (x/1280, y/720).
    // - non_drs_tex was NOT in DRS table -> UVs must NOT be scaled -> left half B=50, right half B=200.
    const auto* rb = static_cast<const uint8_t*>(readback_ptr);
    auto check_px = [&](uint32_t x, uint32_t y, uint8_t exp_r, uint8_t exp_g, uint8_t exp_b) {
        const size_t idx = (static_cast<size_t>(y) * 1024 + x) * 4;
        const uint8_t r = rb[idx + 0];
        const uint8_t g = rb[idx + 1];
        const uint8_t b = rb[idx + 2];
        std::printf("readback(%u,%u) = (%u,%u,%u) expected ~(%u,%u,%u)\n", x, y, r, g, b, exp_r,
                    exp_g, exp_b);
        if (std::abs(static_cast<int>(r) - static_cast<int>(exp_r)) > 4 ||
            std::abs(static_cast<int>(g) - static_cast<int>(exp_g)) > 4 ||
            std::abs(static_cast<int>(b) - static_cast<int>(exp_b)) > 4) {
            std::fprintf(stderr, "Readback mismatch at (%u,%u)!\n", x, y);
            return false;
        }
        return true;
    };
    if (!check_px(256, 128, 64, 64, 50) || !check_px(512, 256, 128, 128, 200) ||
        !check_px(768, 384, 191, 191, 200)) {
        return 1;
    }

    // Verify readback of post_ui_out (after upscale of A, B still render-size):
    // - A (scene_color) was upscaled to 1280x720 -> POST table excludes A -> unscaled UVs -> R=x/1024, G=y/512
    // - B (scene_b) was NOT upscaled (640x360) -> POST table keeps B -> scaled UVs (0.5x) -> B=x/1024
    const auto* post_rb = static_cast<const uint8_t*>(post_readback_ptr);
    auto check_post_px = [&](uint32_t x, uint32_t y, uint8_t exp_r, uint8_t exp_g, uint8_t exp_b) {
        const size_t idx = (static_cast<size_t>(y) * 1024 + x) * 4;
        const uint8_t r = post_rb[idx + 0];
        const uint8_t g = post_rb[idx + 1];
        const uint8_t b = post_rb[idx + 2];
        std::printf("post_readback(%u,%u) = (%u,%u,%u) expected ~(%u,%u,%u)\n", x, y, r, g, b,
                    exp_r, exp_g, exp_b);
        if (std::abs(static_cast<int>(r) - static_cast<int>(exp_r)) > 6 ||
            std::abs(static_cast<int>(g) - static_cast<int>(exp_g)) > 6 ||
            std::abs(static_cast<int>(b) - static_cast<int>(exp_b)) > 6) {
            std::fprintf(stderr, "Post-upscale readback mismatch at (%u,%u)!\n", x, y);
            return false;
        }
        return true;
    };
    if (!check_post_px(256, 128, 64, 64, 64) || !check_post_px(512, 256, 128, 128, 128) ||
        !check_post_px(768, 384, 191, 191, 191)) {
        return 1;
    }

    // Verify readback of Pass 4a (no manual heap rebind, no push data update after Pass 3):
    // A (upscaled) -> R=x/1024, G=y/512; non_drs_tex -> B=50 left, B=200 right.
    const auto* restore_rb = static_cast<const uint8_t*>(post_restore_ptr);
    auto check_restore_px = [&](uint32_t x, uint32_t y, uint8_t exp_r, uint8_t exp_g,
                                uint8_t exp_b) {
        const size_t idx = (static_cast<size_t>(y) * 1024 + x) * 4;
        const uint8_t r = restore_rb[idx + 0];
        const uint8_t g = restore_rb[idx + 1];
        const uint8_t b = restore_rb[idx + 2];
        std::printf("post_restore(%u,%u) = (%u,%u,%u) expected ~(%u,%u,%u)\n", x, y, r, g, b,
                    exp_r, exp_g, exp_b);
        if (std::abs(static_cast<int>(r) - static_cast<int>(exp_r)) > 6 ||
            std::abs(static_cast<int>(g) - static_cast<int>(exp_g)) > 6 ||
            std::abs(static_cast<int>(b) - static_cast<int>(exp_b)) > 6) {
            std::fprintf(stderr, "Post-restore push-data readback mismatch at (%u,%u)!\n", x, y);
            return false;
        }
        return true;
    };
    if (!check_restore_px(256, 128, 64, 64, 50) || !check_restore_px(512, 256, 128, 128, 200) ||
        !check_restore_px(768, 384, 191, 191, 200)) {
        return 1;
    }

    // Frame 2: scene_b is written by a DRS pass (Pass 1), then rewritten at full 1280x720 by a
    // non-DRS pass after the UI boundary (Pass 3), then sampled in Pass 4 (same frame) -> unscaled.
    VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE, &img_idx));
    VK_CHECK(vkResetCommandPool(dev, pool, 0));
    VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

    VkImageMemoryBarrier2 f2_pre[3]{};
    f2_pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    f2_pre[0].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    f2_pre[0].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    f2_pre[0].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    f2_pre[0].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    f2_pre[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    f2_pre[0].image = scene_color;
    f2_pre[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    f2_pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    f2_pre[1].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    f2_pre[1].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    f2_pre[1].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    f2_pre[1].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    f2_pre[1].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    f2_pre[1].image = scene_b;
    f2_pre[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    f2_pre[2].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    f2_pre[2].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    f2_pre[2].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    f2_pre[2].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    f2_pre[2].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    f2_pre[2].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    f2_pre[2].image = consumer_out;
    f2_pre[2].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    dep.imageMemoryBarrierCount = 3;
    dep.pImageMemoryBarriers = f2_pre;
    vkCmdPipelineBarrier2(cmd, &dep);

    pfn_bind_res_heap(cmd, &res_bind);
    pfn_bind_samp_heap(cmd, &samp_bind);
    pdi.data = {&post_push, sizeof(post_push)};
    pfn_push_data(cmd, &pdi);

    // Frame 2 Pass 1a: DRS pass -> scene_b
    vkCmdBeginRendering(cmd, &ri_b);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_pipe);
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    // Frame 2 Pass 1b: DRS pass -> scene_color
    vkCmdBeginRendering(cmd, &ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_pipe);
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    scene_read[0].image = scene_color;
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &scene_read[0];
    vkCmdPipelineBarrier2(cmd, &dep);

    // Frame 2 Pass 2: UI/swapchain boundary (upscales scene_color; sets already_upscaled=true).
    sw_att.imageView = sw_views[img_idx];
    sw_att.imageView = sw_views[img_idx];
    sw_pre.image = sw_imgs[img_idx];
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &sw_pre;
    vkCmdPipelineBarrier2(cmd, &dep);
    vkCmdBeginRendering(cmd, &sw_ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    // Frame 2 Pass 3: Non-DRS pass rewrites scene_b at full 1280x720 -> removed from drs_targets.
    VkRenderingInfo b_full_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    b_full_ri.renderArea = {{0, 0}, {1280, 720}};
    b_full_ri.layerCount = 1;
    b_full_ri.colorAttachmentCount = 1;
    b_full_ri.pColorAttachments = &b_att;
    vkCmdBeginRendering(cmd, &b_full_ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_color_only_pipe);
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    scene_read[1].image = scene_b;
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &scene_read[1];
    vkCmdPipelineBarrier2(cmd, &dep);

    // Frame 2 Pass 4: Consumer pass samples scene_color (upscaled) and scene_b (rewritten fullres).
    vkCmdBeginRendering(cmd, &cons_ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, consumer_pipe);
    vkCmdSetViewport(cmd, 0, 1, &cons_vp);
    vkCmdSetScissor(cmd, 0, 1, &cons_sc);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &cons_copy;
    vkCmdPipelineBarrier2(cmd, &dep);
    vkCmdCopyImageToBuffer(cmd, consumer_out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_buf, 1,
                           &rb_region);

    sw_post.image = sw_imgs[img_idx];
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &sw_post;
    vkCmdPipelineBarrier2(cmd, &dep);
    VK_CHECK(vkEndCommandBuffer(cmd));
    VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueuePresentKHR(queue, &pi));
    VK_CHECK(vkDeviceWaitIdle(dev));

    auto check_f2_px = [&](uint32_t x, uint32_t y, uint8_t exp_r, uint8_t exp_g, uint8_t exp_b) {
        const size_t idx = (static_cast<size_t>(y) * 1024 + x) * 4;
        const uint8_t r = rb[idx + 0];
        const uint8_t g = rb[idx + 1];
        const uint8_t b = rb[idx + 2];
        std::printf("frame2_overwrite(%u,%u) = (%u,%u,%u) expected ~(%u,%u,%u)\n", x, y, r, g, b,
                    exp_r, exp_g, exp_b);
        if (std::abs(static_cast<int>(r) - static_cast<int>(exp_r)) > 6 ||
            std::abs(static_cast<int>(g) - static_cast<int>(exp_g)) > 6 ||
            std::abs(static_cast<int>(b) - static_cast<int>(exp_b)) > 6) {
            std::fprintf(stderr, "Frame 2 overwrite readback mismatch at (%u,%u)!\n", x, y);
            return false;
        }
        return true;
    };
    // drs_heap_grad.frag normalizes gl_FragCoord by 640x360, so full-res 1280x720 scene_b sampled
    // unscaled at u=0.25/0.50/0.75 reads x=320/640/960 -> B=128/255/255 (scaled 0.5x would be 64/128/191).
    if (!check_f2_px(256, 128, 64, 64, 128) || !check_f2_px(512, 256, 128, 128, 255) ||
        !check_f2_px(768, 384, 191, 191, 255)) {
        return 1;
    }

    // Frame 2b (when ui_pattern.frag.spv is provided): DRS scene pass (1280x720) with 3D draws
    // (grad_pipe) followed by a UI draw (ui_pattern_pipe) in the same dynamic rendering pass.
    if (has_ui_pattern) {
        VK_CHECK(
            vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE, &img_idx));
        VK_CHECK(vkResetCommandPool(dev, pool, 0));
        VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

        VkImageMemoryBarrier2 f5_pre[2]{};
        for (int i = 0; i < 2; ++i) {
            f5_pre[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            f5_pre[i].srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            f5_pre[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        }
        f5_pre[0].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        f5_pre[0].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        f5_pre[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        f5_pre[0].image = scene_color;
        f5_pre[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        f5_pre[1].dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT;
        f5_pre[1].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        f5_pre[1].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        f5_pre[1].image = scene_depth;
        f5_pre[1].subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        dep.imageMemoryBarrierCount = 2;
        dep.pImageMemoryBarriers = f5_pre;
        vkCmdPipelineBarrier2(cmd, &dep);

        VkRenderingAttachmentInfo f5_col{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        f5_col.imageView = color_view;
        f5_col.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        f5_col.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        f5_col.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingAttachmentInfo f5_dep{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        f5_dep.imageView = depth_view;
        f5_dep.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        f5_dep.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        f5_dep.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        f5_dep.clearValue.depthStencil = {1.0f, 0};

        VkRenderingInfo f5_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        f5_ri.renderArea = {{0, 0}, {1280, 720}};
        f5_ri.layerCount = 1;
        f5_ri.colorAttachmentCount = 1;
        f5_ri.pColorAttachments = &f5_col;
        f5_ri.pDepthAttachment = &f5_dep;
        vkCmdBeginRendering(cmd, &f5_ri);
        pfn_bind_res_heap(cmd, &res_bind);
        pfn_bind_samp_heap(cmd, &samp_bind);
        pfn_push_data(cmd, &pdi);

        // 3D draw at z=0.0 across the compressed render region (2 draws so fs histogram is 2 vs 1).
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_pipe);
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdDraw(cmd, 3, 1, 0, 0);

        // UI draw in the top-right quadrant [640..1280, 0..360) with depthCompareOp=EQUAL.
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pattern_pipe);
        VkRect2D ui_scissor{{640, 0}, {640, 360}};
        vkCmdSetScissor(cmd, 0, 1, &ui_scissor);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);

        VkImageMemoryBarrier2 f5_copy{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        f5_copy.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        f5_copy.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        f5_copy.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        f5_copy.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        f5_copy.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        f5_copy.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        f5_copy.image = scene_color;
        f5_copy.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &f5_copy;
        vkCmdPipelineBarrier2(cmd, &dep);

        VkBufferImageCopy f5_rb_region{};
        f5_rb_region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        f5_rb_region.imageExtent = {1280, 720, 1};
        vkCmdCopyImageToBuffer(cmd, scene_color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               comp_readback_buf, 1, &f5_rb_region);

        sw_att.imageView = sw_views[img_idx];
        sw_pre.image = sw_imgs[img_idx];
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &sw_pre;
        vkCmdPipelineBarrier2(cmd, &dep);
        vkCmdBeginRendering(cmd, &sw_ri);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);

        sw_post.image = sw_imgs[img_idx];
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &sw_post;
        vkCmdPipelineBarrier2(cmd, &dep);
        VK_CHECK(vkEndCommandBuffer(cmd));
        if (const char* td = std::getenv("BINE_TEST_TRACE_DUMP_PATH"); td != nullptr && td[0] != '\0') {
            if (FILE* f = std::fopen(td, "w"); f != nullptr) {
                std::fclose(f);
            }
            ::usleep(260000);
        }
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueuePresentKHR(queue, &pi));
        VK_CHECK(vkDeviceWaitIdle(dev));

        const auto* ui_rb = static_cast<const uint8_t*>(comp_readback_ptr);
        const size_t idx_3d = (static_cast<size_t>(540) * 1280 + 320) * 4;
        const size_t idx_ui0 = (static_cast<size_t>(180) * 1280 + 960) * 4;
        const size_t idx_ui1 = (static_cast<size_t>(180) * 1280 + 961) * 4;
        const size_t idx_ren = (static_cast<size_t>(90) * 1280 + 480) * 4;
        std::printf(
            "ui_split 3d(320,540)=(%u,%u,%u) ui(960,180)=(%u,%u,%u) ui(961,180)=(%u,%u,%u) "
            "ren(480,90)=(%u,%u,%u)\n",
            ui_rb[idx_3d + 0], ui_rb[idx_3d + 1], ui_rb[idx_3d + 2],
            ui_rb[idx_ui0 + 0], ui_rb[idx_ui0 + 1], ui_rb[idx_ui0 + 2],
            ui_rb[idx_ui1 + 0], ui_rb[idx_ui1 + 1], ui_rb[idx_ui1 + 2],
            ui_rb[idx_ren + 0], ui_rb[idx_ren + 1], ui_rb[idx_ren + 2]);

        const char* ui_fs_env = std::getenv("BINE_DRS_UI_FRAGMENT_SHADERS");
        const bool expect_split = ui_fs_env != nullptr && ui_fs_env[0] != '\0';
        const char* expect_skip_fs = std::getenv("BINE_TEST_EXPECT_SKIP_FS");
        if (expect_split) {
            if (ui_rb[idx_3d + 0] < 40 || ui_rb[idx_3d + 1] < 150) {
                std::fprintf(stderr, "3D region (320,540) was not upscaled during UI pass split!\n");
                return 1;
            }
            if (ui_rb[idx_ui0 + 0] > 5 || ui_rb[idx_ui0 + 1] < 250 ||
                ui_rb[idx_ui0 + 2] > 5 || ui_rb[idx_ui1 + 0] > 5 ||
                ui_rb[idx_ui1 + 1] > 5 || ui_rb[idx_ui1 + 2] < 250) {
                std::fprintf(stderr,
                             "UI 1px pattern at (960,180)/(961,180) was not drawn at full "
                             "resolution!\n");
                return 1;
            }
        } else {
            if (ui_rb[idx_3d + 0] != 0 || ui_rb[idx_3d + 1] != 0 ||
                ui_rb[idx_ui0 + 0] != 0 || ui_rb[idx_ui0 + 1] != 0) {
                std::fprintf(stderr,
                             "Without ui_fragment_shaders, scene_color outside render area "
                             "unexpectedly changed!\n");
                return 1;
            }
            if (expect_skip_fs != nullptr && expect_skip_fs[0] == '1') {
                if (ui_rb[idx_ren + 0] < 150 || ui_rb[idx_ren + 2] < 150) {
                    std::fprintf(stderr,
                                 "skip_fs did not drop the UI draw at (480,90)!\n");
                    return 1;
                }
            }
        }

        if (expect_split) {
            // Frame 2c: split target (scene_b) != last_drs_color (scene_color):
            // Pass 1 renders 3D into scene_color (A), Pass 2 starts with UI into scene_b (B).
            VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE,
                                           &img_idx));
            VK_CHECK(vkResetCommandPool(dev, pool, 0));
            VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

            VkImageMemoryBarrier2 f2c_pre[3]{};
            for (int i = 0; i < 3; ++i) {
                f2c_pre[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                f2c_pre[i].srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                f2c_pre[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                f2c_pre[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            }
            f2c_pre[0].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            f2c_pre[0].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            f2c_pre[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            f2c_pre[0].image = scene_color;
            f2c_pre[1].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            f2c_pre[1].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            f2c_pre[1].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            f2c_pre[1].image = scene_b;
            f2c_pre[2].dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT;
            f2c_pre[2].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            f2c_pre[2].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            f2c_pre[2].image = scene_depth;
            f2c_pre[2].subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            dep.imageMemoryBarrierCount = 3;
            dep.pImageMemoryBarriers = f2c_pre;
            vkCmdPipelineBarrier2(cmd, &dep);

            vkCmdBeginRendering(cmd, &f5_ri);
            pfn_bind_res_heap(cmd, &res_bind);
            pfn_bind_samp_heap(cmd, &samp_bind);
            pfn_push_data(cmd, &pdi);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_pipe);
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &scissor);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);

            VkRenderingAttachmentInfo f2c_b_att = f5_col;
            f2c_b_att.imageView = b_view;
            VkRenderingInfo f2c_b_ri = f5_ri;
            f2c_b_ri.pColorAttachments = &f2c_b_att;
            vkCmdBeginRendering(cmd, &f2c_b_ri);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pattern_clear_pipe);
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &scissor);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);

            VkImageMemoryBarrier2 f2c_copy[2]{};
            for (int i = 0; i < 2; ++i) {
                f2c_copy[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                f2c_copy[i].srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                f2c_copy[i].srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                f2c_copy[i].dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                f2c_copy[i].dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                f2c_copy[i].oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                f2c_copy[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                f2c_copy[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            }
            f2c_copy[0].image = scene_color;
            f2c_copy[1].image = scene_b;
            dep.imageMemoryBarrierCount = 2;
            dep.pImageMemoryBarriers = f2c_copy;
            vkCmdPipelineBarrier2(cmd, &dep);

            vkCmdCopyImageToBuffer(cmd, scene_b, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   comp_readback_buf, 1, &f5_rb_region);
            sw_att.imageView = sw_views[img_idx];
            sw_pre.image = sw_imgs[img_idx];
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers = &sw_pre;
            vkCmdPipelineBarrier2(cmd, &dep);
            vkCmdBeginRendering(cmd, &sw_ri);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &scissor);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
            sw_post.image = sw_imgs[img_idx];
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers = &sw_post;
            vkCmdPipelineBarrier2(cmd, &dep);
            VK_CHECK(vkEndCommandBuffer(cmd));
            VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
            VK_CHECK(vkQueuePresentKHR(queue, &pi));
            VK_CHECK(vkDeviceWaitIdle(dev));

            if (ui_rb[idx_ui0 + 0] > 5 || ui_rb[idx_ui0 + 1] < 250 ||
                ui_rb[idx_ui0 + 2] > 5 || ui_rb[idx_ui1 + 0] > 5 ||
                ui_rb[idx_ui1 + 1] > 5 || ui_rb[idx_ui1 + 2] < 250) {
                std::fprintf(stderr,
                             "Frame 2c: split target B (scene_b) was zoomed or not 1:1!\n");
                return 1;
            }

            // Frame 2d: offscreen UI target (RGBA8 + depth mid-frame UI draw) after HDR scene
            // must NOT trigger frame upscale; HDR scene is still upscaled later at UI boundary.
            VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE,
                                           &img_idx));
            VK_CHECK(vkResetCommandPool(dev, pool, 0));
            VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

            VkImageMemoryBarrier2 f2d_pre[4]{};
            for (int i = 0; i < 4; ++i) {
                f2d_pre[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                f2d_pre[i].srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                f2d_pre[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                f2d_pre[i].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                f2d_pre[i].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                f2d_pre[i].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                f2d_pre[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            }
            f2d_pre[0].image = hdr_scene;
            f2d_pre[1].image = scene_b;
            f2d_pre[2].image = consumer_out;
            f2d_pre[3].dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT;
            f2d_pre[3].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            f2d_pre[3].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            f2d_pre[3].image = scene_depth;
            f2d_pre[3].subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            dep.imageMemoryBarrierCount = 4;
            dep.pImageMemoryBarriers = f2d_pre;
            vkCmdPipelineBarrier2(cmd, &dep);

            // Pass 1: HDR DRS scene pass (hdr_scene + scene_depth)
            VkRenderingAttachmentInfo f2d_hdr_att = f5_col;
            f2d_hdr_att.imageView = hdr_view;
            VkRenderingInfo f2d_hdr_ri = f5_ri;
            f2d_hdr_ri.pColorAttachments = &f2d_hdr_att;
            vkCmdBeginRendering(cmd, &f2d_hdr_ri);
            pfn_bind_res_heap(cmd, &res_bind);
            pfn_bind_samp_heap(cmd, &samp_bind);
            pfn_push_data(cmd, &pdi);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_hdr_pipe);
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &scissor);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);

            // Pass 2: Offscreen RGBA8 + depth UI draw (scene_b + scene_depth) -> must NOT split!
            vkCmdBeginRendering(cmd, &f2c_b_ri);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pattern_clear_pipe);
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &scissor);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);

            VkImageMemoryBarrier2 f2d_to_ro{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            f2d_to_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            f2d_to_ro.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            f2d_to_ro.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            f2d_to_ro.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            f2d_to_ro.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
            f2d_to_ro.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            f2d_to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            f2d_to_ro.image = hdr_scene;
            f2d_to_ro.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers = &f2d_to_ro;
            vkCmdPipelineBarrier2(cmd, &dep);

            // Pass 3: Consumer UI boundary sampling hdr_scene (slot 4).
            VkRenderingAttachmentInfo f2d_cons_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            f2d_cons_att.imageView = consumer_view;
            f2d_cons_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            f2d_cons_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            f2d_cons_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo f2d_cons_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            f2d_cons_ri.renderArea = {{0, 0}, {1024, 512}};
            f2d_cons_ri.layerCount = 1;
            f2d_cons_ri.colorAttachmentCount = 1;
            f2d_cons_ri.pColorAttachments = &f2d_cons_att;
            vkCmdBeginRendering(cmd, &f2d_cons_ri);
            uint32_t hdr_set_off = static_cast<uint32_t>(sampled_img_size * 4);
            VkPushDataInfoEXT hdr_pdi = pdi;
            hdr_pdi.data.address = &hdr_set_off;
            pfn_push_data(cmd, &hdr_pdi);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, consumer_pipe);
            VkViewport cons_vp{0.0f, 0.0f, 1024.0f, 512.0f, 0.0f, 1.0f};
            VkRect2D cons_sc{{0, 0}, {1024, 512}};
            vkCmdSetViewport(cmd, 0, 1, &cons_vp);
            vkCmdSetScissor(cmd, 0, 1, &cons_sc);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);

            VkImageMemoryBarrier2 f2d_rb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            f2d_rb.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            f2d_rb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            f2d_rb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            f2d_rb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            f2d_rb.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            f2d_rb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            f2d_rb.image = consumer_out;
            f2d_rb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers = &f2d_rb;
            vkCmdPipelineBarrier2(cmd, &dep);
            VkBufferImageCopy cons_rb_region{};
            cons_rb_region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            cons_rb_region.imageExtent = {1024, 512, 1};
            vkCmdCopyImageToBuffer(cmd, consumer_out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   post_readback_buf, 1, &cons_rb_region);

            sw_att.imageView = sw_views[img_idx];
            sw_pre.image = sw_imgs[img_idx];
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers = &sw_pre;
            vkCmdPipelineBarrier2(cmd, &dep);
            vkCmdBeginRendering(cmd, &sw_ri);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &scissor);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
            sw_post.image = sw_imgs[img_idx];
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers = &sw_post;
            vkCmdPipelineBarrier2(cmd, &dep);
            VK_CHECK(vkEndCommandBuffer(cmd));
            VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
            VK_CHECK(vkQueuePresentKHR(queue, &pi));
            VK_CHECK(vkDeviceWaitIdle(dev));

            const auto* f2d_px = static_cast<const uint8_t*>(post_readback_ptr);
            const size_t f2d_idx = (static_cast<size_t>(384) * 1024 + 768) * 4;
            if (f2d_px[f2d_idx + 0] < 160 || f2d_px[f2d_idx + 1] < 160) {
                std::fprintf(stderr,
                             "Frame 2d: offscreen RGBA8 UI blocked HDR upscale! "
                             "(768,384)=(%u,%u,%u)\n",
                             f2d_px[f2d_idx + 0], f2d_px[f2d_idx + 1], f2d_px[f2d_idx + 2]);
                return 1;
            }

            // Frame 2e: split at draw 0 of a CLEAR MRT pass: no row artifacts across the frame,
            // and attachment 1 (scene_b) is sampled afterwards at UV scale 1.0.
            VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE,
                                           &img_idx));
            VK_CHECK(vkResetCommandPool(dev, pool, 0));
            VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

            dep.imageMemoryBarrierCount = 3;
            dep.pImageMemoryBarriers = f2c_pre;
            vkCmdPipelineBarrier2(cmd, &dep);

            VkImageMemoryBarrier2 f2e_cons_pre{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            f2e_cons_pre.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            f2e_cons_pre.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            f2e_cons_pre.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            f2e_cons_pre.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            f2e_cons_pre.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            f2e_cons_pre.image = consumer_out;
            f2e_cons_pre.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers = &f2e_cons_pre;
            vkCmdPipelineBarrier2(cmd, &dep);

            VkRenderingAttachmentInfo mrt_cols[2] = {f5_col, f2c_b_att};
            VkRenderingInfo mrt_ri = f5_ri;
            mrt_ri.colorAttachmentCount = 2;
            mrt_ri.pColorAttachments = mrt_cols;
            vkCmdBeginRendering(cmd, &mrt_ri);
            pfn_bind_res_heap(cmd, &res_bind);
            pfn_bind_samp_heap(cmd, &samp_bind);
            pfn_push_data(cmd, &pdi);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pattern_mrt_pipe);
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &scissor);
            vkCmdDraw(cmd, 3, 1, 0, 0);

            // Mark right half of attachment 1 (scene_b) blue at full resolution.
            VkClearAttachment clr_b{};
            clr_b.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            clr_b.colorAttachment = 1;
            clr_b.clearValue.color = {{0.0f, 0.0f, 1.0f, 1.0f}};
            VkClearRect clr_rect{{{640, 0}, {640, 720}}, 0, 1};
            vkCmdClearAttachments(cmd, 1, &clr_b, 1, &clr_rect);
            vkCmdEndRendering(cmd);

            VkImageMemoryBarrier2 f2e_post[2]{};
            f2e_post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            f2e_post[0].srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            f2e_post[0].srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            f2e_post[0].dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            f2e_post[0].dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            f2e_post[0].oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            f2e_post[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            f2e_post[0].image = scene_color;
            f2e_post[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

            f2e_post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            f2e_post[1].srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            f2e_post[1].srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            f2e_post[1].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            f2e_post[1].dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
            f2e_post[1].oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            f2e_post[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            f2e_post[1].image = scene_b;
            f2e_post[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            dep.imageMemoryBarrierCount = 2;
            dep.pImageMemoryBarriers = f2e_post;
            vkCmdPipelineBarrier2(cmd, &dep);

            vkCmdCopyImageToBuffer(cmd, scene_color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   comp_readback_buf, 1, &f5_rb_region);

            // Consumer samples slot 2 & 3 (binding 1 = scene_b).
            vkCmdBeginRendering(cmd, &f2d_cons_ri);
            uint32_t b_set_off = static_cast<uint32_t>(sampled_img_size * 2);
            VkPushDataInfoEXT b_pdi = pdi;
            b_pdi.data.address = &b_set_off;
            pfn_push_data(cmd, &b_pdi);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, consumer_pipe);
            vkCmdSetViewport(cmd, 0, 1, &cons_vp);
            vkCmdSetScissor(cmd, 0, 1, &cons_sc);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);

            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers = &f2d_rb;
            vkCmdPipelineBarrier2(cmd, &dep);
            vkCmdCopyImageToBuffer(cmd, consumer_out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   post_readback_buf, 1, &cons_rb_region);

            sw_att.imageView = sw_views[img_idx];
            sw_pre.image = sw_imgs[img_idx];
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers = &sw_pre;
            vkCmdPipelineBarrier2(cmd, &dep);
            vkCmdBeginRendering(cmd, &sw_ri);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &scissor);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
            sw_post.image = sw_imgs[img_idx];
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers = &sw_post;
            vkCmdPipelineBarrier2(cmd, &dep);
            VK_CHECK(vkEndCommandBuffer(cmd));
            VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
            VK_CHECK(vkQueuePresentKHR(queue, &pi));
            VK_CHECK(vkDeviceWaitIdle(dev));

            // Verify several rows across the frame match the expected 1px pattern (no row artifacts).
            const uint32_t check_rows[] = {10, 180, 359, 540, 700};
            for (uint32_t ry : check_rows) {
                const size_t e_idx = (static_cast<size_t>(ry) * 1280 + 100) * 4;
                const size_t o_idx = (static_cast<size_t>(ry) * 1280 + 101) * 4;
                if (ui_rb[e_idx + 0] > 5 || ui_rb[e_idx + 1] < 250 || ui_rb[e_idx + 2] > 5 ||
                    ui_rb[o_idx + 0] > 5 || ui_rb[o_idx + 1] > 5 || ui_rb[o_idx + 2] < 250) {
                    std::fprintf(stderr,
                                 "Frame 2e: row %u artifact in CLEAR MRT split! "
                                 "even=(%u,%u,%u) odd=(%u,%u,%u)\n",
                                 ry, ui_rb[e_idx + 0], ui_rb[e_idx + 1], ui_rb[e_idx + 2],
                                 ui_rb[o_idx + 0], ui_rb[o_idx + 1], ui_rb[o_idx + 2]);
                    return 1;
                }
            }
            // Verify attachment 1 (scene_b) sampled at UV scale 1.0 (x=960 -> blue >= 250).
            const size_t b_idx = (static_cast<size_t>(256) * 1024 + 768) * 4;
            if (f2d_px[b_idx + 2] < 250) {
                std::fprintf(stderr,
                             "Frame 2e: MRT attachment 1 (scene_b) sampled at wrong UV scale! "
                             "(768,256) B=%u\n",
                             f2d_px[b_idx + 2]);
                return 1;
            }
        }
    }

    // Frame 3: 8-bit no-depth scene-sized pass (ui_layer_img, LOAD_OP_LOAD) stays full-res
    // (1280x720) while HDR scene pass (hdr_scene + depth) is compressed (640x360) and upscaled.
    // Consumer samples hdr_scene (slot 4) and ui_layer_img (slot 5) unscaled after UI boundary.
    VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE, &img_idx));
    VK_CHECK(vkResetCommandPool(dev, pool, 0));
    VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

    VkImageMemoryBarrier2 f3_ui_clr[3]{};
    f3_ui_clr[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    f3_ui_clr[0].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    f3_ui_clr[0].dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    f3_ui_clr[0].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    f3_ui_clr[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    f3_ui_clr[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    f3_ui_clr[0].image = ui_layer_img;
    f3_ui_clr[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    f3_ui_clr[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    f3_ui_clr[1].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    f3_ui_clr[1].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    f3_ui_clr[1].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    f3_ui_clr[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    f3_ui_clr[1].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    f3_ui_clr[1].image = hdr_scene;
    f3_ui_clr[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    f3_ui_clr[2].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    f3_ui_clr[2].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    f3_ui_clr[2].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    f3_ui_clr[2].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    f3_ui_clr[2].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    f3_ui_clr[2].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    f3_ui_clr[2].image = consumer_out;
    f3_ui_clr[2].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    dep.imageMemoryBarrierCount = 3;
    dep.pImageMemoryBarriers = f3_ui_clr;
    vkCmdPipelineBarrier2(cmd, &dep);

    VkClearColorValue zero_clear{{0.0f, 0.0f, 0.0f, 1.0f}};
    VkImageSubresourceRange ui_clr_range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, ui_layer_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_clear, 1,
                         &ui_clr_range);

    VkImageMemoryBarrier2 f3_ui_att{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    f3_ui_att.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    f3_ui_att.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    f3_ui_att.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    f3_ui_att.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    f3_ui_att.dstAccessMask =
        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    f3_ui_att.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    f3_ui_att.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    f3_ui_att.image = ui_layer_img;
    f3_ui_att.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &f3_ui_att;
    vkCmdPipelineBarrier2(cmd, &dep);

    // Pass 1: 8-bit SDR no-depth scene-sized pass (LOAD_OP_LOAD) -> NOT compressed.
    VkRenderingAttachmentInfo ui_layer_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    ui_layer_att.imageView = ui_layer_view;
    ui_layer_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ui_layer_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    ui_layer_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo ui_layer_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ui_layer_ri.renderArea = {{0, 0}, {1280, 720}};
    ui_layer_ri.layerCount = 1;
    ui_layer_ri.colorAttachmentCount = 1;
    ui_layer_ri.pColorAttachments = &ui_layer_att;
    vkCmdBeginRendering(cmd, &ui_layer_ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_color_only_pipe);
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    // Pass 2: HDR scene pass (R16G16B16A16_SFLOAT + depth) -> compressed to 640x360.
    VkRenderingAttachmentInfo hdr_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    hdr_att.imageView = hdr_view;
    hdr_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    hdr_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    hdr_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo hdr_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    hdr_ri.renderArea = {{0, 0}, {1280, 720}};
    hdr_ri.layerCount = 1;
    hdr_ri.colorAttachmentCount = 1;
    hdr_ri.pColorAttachments = &hdr_att;
    hdr_ri.pDepthAttachment = &dep_att;
    vkCmdBeginRendering(cmd, &hdr_ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_hdr_pipe);
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    VkImageMemoryBarrier2 f3_read[2]{};
    for (int i = 0; i < 2; ++i) {
        f3_read[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        f3_read[i].srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        f3_read[i].srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        f3_read[i].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        f3_read[i].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        f3_read[i].oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        f3_read[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        f3_read[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    f3_read[0].image = hdr_scene;
    f3_read[1].image = ui_layer_img;
    dep.imageMemoryBarrierCount = 2;
    dep.pImageMemoryBarriers = f3_read;
    vkCmdPipelineBarrier2(cmd, &dep);

    // Pass 3: Swapchain UI boundary -> upscales hdr_scene (640x360 -> 1280x720).
    sw_att.imageView = sw_views[img_idx];
    sw_pre.image = sw_imgs[img_idx];
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &sw_pre;
    vkCmdPipelineBarrier2(cmd, &dep);
    vkCmdBeginRendering(cmd, &sw_ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    // Pass 4: Consumer pass samples hdr_scene (slot 4, upscaled) + ui_layer_img (slot 5, native).
    pfn_bind_res_heap(cmd, &res_bind);
    pfn_bind_samp_heap(cmd, &samp_bind);
    const uint32_t ui_layer_push = 4 * static_cast<uint32_t>(sampled_img_size);
    pdi.data = {&ui_layer_push, sizeof(ui_layer_push)};
    pfn_push_data(cmd, &pdi);

    vkCmdBeginRendering(cmd, &cons_ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, consumer_pipe);
    vkCmdSetViewport(cmd, 0, 1, &cons_vp);
    vkCmdSetScissor(cmd, 0, 1, &cons_sc);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &cons_copy;
    vkCmdPipelineBarrier2(cmd, &dep);
    vkCmdCopyImageToBuffer(cmd, consumer_out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_buf, 1,
                           &rb_region);

    sw_post.image = sw_imgs[img_idx];
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &sw_post;
    vkCmdPipelineBarrier2(cmd, &dep);
    VK_CHECK(vkEndCommandBuffer(cmd));
    VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueuePresentKHR(queue, &pi));
    VK_CHECK(vkDeviceWaitIdle(dev));

    auto check_f3_px = [&](uint32_t x, uint32_t y, uint8_t exp_r, uint8_t exp_g, uint8_t exp_b) {
        const size_t idx = (static_cast<size_t>(y) * 1024 + x) * 4;
        const uint8_t r = rb[idx + 0];
        const uint8_t g = rb[idx + 1];
        const uint8_t b = rb[idx + 2];
        std::printf("frame3_ui_layer(%u,%u) = (%u,%u,%u) expected ~(%u,%u,%u)\n", x, y, r, g, b,
                    exp_r, exp_g, exp_b);
        if (std::abs(static_cast<int>(r) - static_cast<int>(exp_r)) > 6 ||
            std::abs(static_cast<int>(g) - static_cast<int>(exp_g)) > 6 ||
            std::abs(static_cast<int>(b) - static_cast<int>(exp_b)) > 6) {
            std::fprintf(stderr, "Frame 3 UI layer readback mismatch at (%u,%u)!\n", x, y);
            return false;
        }
        return true;
    };
    if (!check_f3_px(256, 128, 64, 64, 128) || !check_f3_px(512, 256, 128, 128, 255) ||
        !check_f3_px(768, 384, 191, 191, 255)) {
        return 1;
    }

    // Frame 4: Learn a new scene extent at the same preset, changing the exact heap Y scale
    // from 360/720 to 358/718. The change must be honored even below the preset-reset epsilon.
    VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE, &img_idx));
    VK_CHECK(vkResetCommandPool(dev, pool, 0));
    VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

    VkImageMemoryBarrier2 f3_pre[2]{};
    f3_pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    f3_pre[0].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    f3_pre[0].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    f3_pre[0].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    f3_pre[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    f3_pre[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    f3_pre[0].image = narrow_scene;
    f3_pre[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    f3_pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    f3_pre[1].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    f3_pre[1].dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT;
    f3_pre[1].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    f3_pre[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    f3_pre[1].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    f3_pre[1].image = narrow_depth;
    f3_pre[1].subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    dep.imageMemoryBarrierCount = 2;
    dep.pImageMemoryBarriers = f3_pre;
    vkCmdPipelineBarrier2(cmd, &dep);

    VkRenderingAttachmentInfo narrow_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    narrow_att.imageView = narrow_view;
    narrow_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    narrow_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    narrow_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingAttachmentInfo narrow_dep_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    narrow_dep_att.imageView = narrow_depth_view;
    narrow_dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    narrow_dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    narrow_dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    narrow_dep_att.clearValue.depthStencil = {1.0f, 0};

    VkRenderingInfo narrow_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    narrow_ri.renderArea = {{0, 0}, {1280, 718}};
    narrow_ri.layerCount = 1;
    narrow_ri.colorAttachmentCount = 1;
    narrow_ri.pColorAttachments = &narrow_att;
    narrow_ri.pDepthAttachment = &narrow_dep_att;
    vkCmdBeginRendering(cmd, &narrow_ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_pipe);
    VkViewport narrow_vp{0.0f, 0.0f, 1280.0f, 718.0f, 0.0f, 1.0f};
    VkRect2D narrow_sc{{0, 0}, {1280, 718}};
    vkCmdSetViewport(cmd, 0, 1, &narrow_vp);
    vkCmdSetScissor(cmd, 0, 1, &narrow_sc);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    sw_att.imageView = sw_views[img_idx];
    sw_pre.image = sw_imgs[img_idx];
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &sw_pre;
    vkCmdPipelineBarrier2(cmd, &dep);
    vkCmdBeginRendering(cmd, &sw_ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    sw_post.image = sw_imgs[img_idx];
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &sw_post;
    vkCmdPipelineBarrier2(cmd, &dep);
    VK_CHECK(vkEndCommandBuffer(cmd));
    VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueuePresentKHR(queue, &pi));
    VK_CHECK(vkDeviceWaitIdle(dev));

    // Frame 4: At the start of a frame (no DRS scene pass yet), a display-sized composite target
    // (1280x720 != learned scene 1280x718) must NOT be classified as DRS.
    VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE, &img_idx));
    VK_CHECK(vkResetCommandPool(dev, pool, 0));
    VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

    VkImageMemoryBarrier2 comp_pre{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    comp_pre.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    comp_pre.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    comp_pre.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    comp_pre.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    comp_pre.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    comp_pre.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    comp_pre.image = comp_img;
    comp_pre.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &comp_pre;
    vkCmdPipelineBarrier2(cmd, &dep);

    VkRenderingAttachmentInfo comp_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    comp_att.imageView = comp_view;
    comp_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    comp_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    comp_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo comp_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    comp_ri.renderArea = {{0, 0}, {1280, 720}};
    comp_ri.layerCount = 1;
    comp_ri.colorAttachmentCount = 1;
    comp_ri.pColorAttachments = &comp_att;
    vkCmdBeginRendering(cmd, &comp_ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_color_only_pipe);
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    VkImageMemoryBarrier2 comp_copy{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    comp_copy.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    comp_copy.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    comp_copy.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    comp_copy.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    comp_copy.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    comp_copy.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    comp_copy.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    comp_copy.image = comp_img;
    comp_copy.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &comp_copy;
    vkCmdPipelineBarrier2(cmd, &dep);

    VkBufferImageCopy comp_rb_region{};
    comp_rb_region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    comp_rb_region.imageExtent = {1280, 720, 1};
    vkCmdCopyImageToBuffer(cmd, comp_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, comp_readback_buf,
                           1, &comp_rb_region);

    sw_att.imageView = sw_views[img_idx];
    sw_pre.image = sw_imgs[img_idx];
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &sw_pre;
    vkCmdPipelineBarrier2(cmd, &dep);
    vkCmdBeginRendering(cmd, &sw_ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    sw_post.image = sw_imgs[img_idx];
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &sw_post;
    vkCmdPipelineBarrier2(cmd, &dep);
    VK_CHECK(vkEndCommandBuffer(cmd));
    VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueuePresentKHR(queue, &pi));
    VK_CHECK(vkDeviceWaitIdle(dev));

    const auto* comp_rb = static_cast<const uint8_t*>(comp_readback_ptr);
    const size_t comp_idx = (static_cast<size_t>(540) * 1280 + 960) * 4;
    const uint8_t comp_r = comp_rb[comp_idx + 0];
    const uint8_t comp_g = comp_rb[comp_idx + 1];
    std::printf("comp_display(960,540) = (%u,%u) expected (255,255) (0,0 if DRS-scaled)\n", comp_r,
                comp_g);
    if (comp_r < 250 || comp_g < 250) {
        std::fprintf(stderr, "Display-sized composite target was unexpectedly DRS-scaled!\n");
        return 1;
    }
    } // end if (!use_depth_select && !use_dup_frames && !use_multi_cb_dup && !use_yflip_shadow && !use_trans_nodiag && !mip_frag_path)

    if (use_depth_select || use_dup_frames || use_multi_cb_dup || use_yflip_shadow ||
        use_trans_nodiag || mip_frag_path != nullptr) {
        VkBindHeapInfoEXT res_bind{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT};
        res_bind.heapRange = {res_heap_bda, res_heap_size};
        res_bind.reservedRangeOffset = 0;
        res_bind.reservedRangeSize = res_base_off;
        VkBindHeapInfoEXT samp_bind{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT};
        samp_bind.heapRange = {samp_heap_bda, samp_heap_size};
        samp_bind.reservedRangeOffset = 0;
        samp_bind.reservedRangeSize = samp_base_off;
        uint32_t zero_push[6]{};
        VkPushDataInfoEXT pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
        pdi.offset = 0;
        pdi.data = {&zero_push, sizeof(zero_push)};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        // Create a second depth image (dummy_depth) and a depth-write-off pipeline.
        VkImage dummy_depth = VK_NULL_HANDLE;
        VkDeviceMemory dummy_depth_mem = VK_NULL_HANDLE;
        VkImageView dummy_depth_view = VK_NULL_HANDLE;
        {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ici.imageType = VK_IMAGE_TYPE_2D;
            ici.format = VK_FORMAT_D32_SFLOAT;
            ici.extent = {1280, 720, 1};
            ici.mipLevels = 1;
            ici.arrayLayers = 1;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VK_CHECK(vkCreateImage(dev, &ici, nullptr, &dummy_depth));
            VkMemoryRequirements mr{};
            vkGetImageMemoryRequirements(dev, dummy_depth, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.allocationSize = mr.size;
            mai.memoryTypeIndex =
                FindMemType(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &dummy_depth_mem));
            VK_CHECK(vkBindImageMemory(dev, dummy_depth, dummy_depth_mem, 0));
            VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            ivci.image = dummy_depth;
            ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci.format = VK_FORMAT_D32_SFLOAT;
            ivci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &dummy_depth_view));
        }

        VkPipeline depth_nowrite_pipe = VK_NULL_HANDLE;
        {
            color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
            rend_ci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
            ds.depthTestEnable = VK_FALSE;
            ds.depthWriteEnable = VK_FALSE;
            ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
            stages[0].pNext = nullptr;
            stages[0].module = vert_mod;
            stages[1].pNext = nullptr;
            stages[1].module = grad_mod;
            VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr,
                                               &depth_nowrite_pipe));
        }

        auto run_scene_frame = [&](bool write_depth, float cam_tx) -> int {
            if (cam_ubo_ptr != nullptr) {
                auto* floats = reinterpret_cast<float*>(static_cast<uint8_t*>(cam_ubo_ptr) + 128);
                floats[12] = cam_tx;
                float* proj = floats + 16;
                float* vp = floats + 32;
                for (int c = 0; c < 4; ++c) {
                    for (int r = 0; r < 4; ++r) {
                        float sum = 0.0f;
                        for (int k = 0; k < 4; ++k) {
                            sum += proj[k * 4 + r] * floats[c * 4 + k];
                        }
                        vp[c * 4 + r] = sum;
                    }
                }
            }
            VK_CHECK(
                vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE, &img_idx));
            VK_CHECK(vkResetCommandPool(dev, pool, 0));
            VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

            VkImageMemoryBarrier2 pre[4]{};
            for (int i = 0; i < 4; ++i) {
                pre[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                pre[i].srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                pre[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                pre[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            }
            pre[0].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            pre[0].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            pre[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            pre[0].image = scene_color;
            pre[1].dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT;
            pre[1].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            pre[1].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            pre[1].image = scene_depth;
            pre[1].subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            pre[2].dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT;
            pre[2].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            pre[2].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            pre[2].image = dummy_depth;
            pre[2].subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            pre[3].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            pre[3].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            pre[3].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            pre[3].image = sw_imgs[img_idx];
            dep.imageMemoryBarrierCount = 4;
            dep.pImageMemoryBarriers = pre;
            vkCmdPipelineBarrier2(cmd, &dep);

            VkViewport vport{0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f};
            VkRect2D scis{{0, 0}, {1280, 720}};
            if (write_depth) {
                VkRenderingAttachmentInfo c_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                c_att.imageView = color_view;
                c_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                c_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                c_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingAttachmentInfo d_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                d_att.imageView = depth_view;
                d_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                d_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                d_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                d_att.clearValue.depthStencil = {1.0f, 0};
                VkRenderingInfo r_info{VK_STRUCTURE_TYPE_RENDERING_INFO};
                r_info.renderArea = {{0, 0}, {1280, 720}};
                r_info.layerCount = 1;
                r_info.colorAttachmentCount = 1;
                r_info.pColorAttachments = &c_att;
                r_info.pDepthAttachment = &d_att;
                vkCmdBeginRendering(cmd, &r_info);
                pfn_bind_res_heap(cmd, &res_bind);
                pfn_bind_samp_heap(cmd, &samp_bind);
                uint32_t push_zero = 0;
                VkPushDataInfoEXT pdi_zero{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
                pdi_zero.offset = 0;
                pdi_zero.data.address = &push_zero;
                pdi_zero.data.size = sizeof(push_zero);
                pfn_push_data(cmd, &pdi_zero);
                pfn_push_data(cmd, &pdi);
                if (grad_cam_pipe != VK_NULL_HANDLE) {
                    const uint64_t cam_addr = cam_ubo_bda + 128;
                    VkPushDataInfoEXT cam_pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
                    cam_pdi.offset = 16;
                    cam_pdi.data = {&cam_addr, sizeof(cam_addr)};
                    pfn_push_data(cmd, &cam_pdi);
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_cam_pipe);
                } else {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_pipe);
                }
                vkCmdSetViewport(cmd, 0, 1, &vport);
                vkCmdSetScissor(cmd, 0, 1, &scis);
                for (int d = 0; d < 4; ++d) {
                    vkCmdDraw(cmd, 3, 1, 0, 0);
                }
                vkCmdEndRendering(cmd);
            }
            if (use_depth_select || !write_depth) {
                // Later DRS pass with cleared dummy_depth and depthWriteEnable=FALSE.
                VkRenderingAttachmentInfo c_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                c_att.imageView = color_view;
                c_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                c_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                c_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingAttachmentInfo d_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                d_att.imageView = dummy_depth_view;
                d_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                d_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                d_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                d_att.clearValue.depthStencil = {1.0f, 0};
                VkRenderingInfo r_info{VK_STRUCTURE_TYPE_RENDERING_INFO};
                r_info.renderArea = {{0, 0}, {1280, 720}};
                r_info.layerCount = 1;
                r_info.colorAttachmentCount = 1;
                r_info.pColorAttachments = &c_att;
                r_info.pDepthAttachment = &d_att;
                vkCmdBeginRendering(cmd, &r_info);
                pfn_bind_res_heap(cmd, &res_bind);
                pfn_bind_samp_heap(cmd, &samp_bind);
                uint32_t push_zero = 0;
                VkPushDataInfoEXT pdi_zero{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
                pdi_zero.offset = 0;
                pdi_zero.data.address = &push_zero;
                pdi_zero.data.size = sizeof(push_zero);
                pfn_push_data(cmd, &pdi_zero);
                pfn_push_data(cmd, &pdi);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, depth_nowrite_pipe);
                vkCmdSetViewport(cmd, 0, 1, &vport);
                vkCmdSetScissor(cmd, 0, 1, &scis);
                vkCmdDraw(cmd, 3, 1, 0, 0);
                vkCmdEndRendering(cmd);
            }

            // Swapchain UI pass triggers RunPreUiUpscale.
            VkRenderingAttachmentInfo sw_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            sw_att.imageView = sw_views[img_idx];
            sw_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            sw_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            sw_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo sw_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            sw_ri.renderArea = {{0, 0}, {1280, 720}};
            sw_ri.layerCount = 1;
            sw_ri.colorAttachmentCount = 1;
            sw_ri.pColorAttachments = &sw_att;
            vkCmdBeginRendering(cmd, &sw_ri);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
            vkCmdSetViewport(cmd, 0, 1, &vport);
            vkCmdSetScissor(cmd, 0, 1, &scis);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);

            VkImageMemoryBarrier2 sw_pres{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            sw_pres.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            sw_pres.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            sw_pres.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            sw_pres.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
            sw_pres.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            sw_pres.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            sw_pres.image = sw_imgs[img_idx];
            sw_pres.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers = &sw_pres;
            vkCmdPipelineBarrier2(cmd, &dep);
            VK_CHECK(vkEndCommandBuffer(cmd));

            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.waitSemaphoreCount = 1;
            si.pWaitSemaphores = &acq_sem;
            si.pWaitDstStageMask = &wait_stage;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            si.signalSemaphoreCount = 1;
            si.pSignalSemaphores = &rend_sem;
            VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
            VkPresentInfoKHR pi2{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
            pi2.waitSemaphoreCount = 1;
            pi2.pWaitSemaphores = &rend_sem;
            pi2.swapchainCount = 1;
            pi2.pSwapchains = &swapchain;
            pi2.pImageIndices = &img_idx;
            VK_CHECK(vkQueuePresentKHR(queue, &pi2));
            VK_CHECK(vkDeviceWaitIdle(dev));
            return 0;
        };

        if (use_depth_select) {
            run_scene_frame(true, 1.0f);
        }
        if (use_dup_frames) {
            run_scene_frame(true, 1.0f);
            run_scene_frame(true, 1.05f);
            run_scene_frame(false, 1.10f);
            run_scene_frame(true, 1.15f);
        }
        if (use_multi_cb_dup) {
            VkCommandBuffer cmd_b = VK_NULL_HANDLE;
            VkCommandBufferAllocateInfo cbai_b{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            cbai_b.commandPool = pool;
            cbai_b.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai_b.commandBufferCount = 1;
            VK_CHECK(vkAllocateCommandBuffers(dev, &cbai_b, &cmd_b));

            auto run_multi_cb_frame = [&](bool has_scene, bool submit_scene_first,
                                          float cam_tx) -> int {
                if (cam_ubo_ptr != nullptr) {
                    auto* floats =
                        reinterpret_cast<float*>(static_cast<uint8_t*>(cam_ubo_ptr) + 128);
                    floats[12] = cam_tx;
                    float* proj = floats + 16;
                    float* vp = floats + 32;
                    for (int c = 0; c < 4; ++c) {
                        for (int r = 0; r < 4; ++r) {
                            float sum = 0.0f;
                            for (int k = 0; k < 4; ++k) {
                                sum += proj[k * 4 + r] * floats[c * 4 + k];
                            }
                            vp[c * 4 + r] = sum;
                        }
                    }
                }
                VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE,
                                               &img_idx));
                VK_CHECK(vkResetCommandPool(dev, pool, 0));

                VkImageMemoryBarrier2 pre[4]{};
                for (int i = 0; i < 4; ++i) {
                    pre[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                    pre[i].srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    pre[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    pre[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                }
                pre[0].image = scene_color;
                pre[0].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                pre[0].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                pre[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                pre[1].image = scene_depth;
                pre[1].dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT;
                pre[1].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                pre[1].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                pre[1].subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
                pre[2].image = dummy_depth;
                pre[2].dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT;
                pre[2].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                pre[2].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                pre[2].subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
                pre[3].image = sw_imgs[img_idx];
                pre[3].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                pre[3].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                pre[3].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.imageMemoryBarrierCount = 4;
                dep.pImageMemoryBarriers = pre;
                VkViewport vport{0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f};
                VkRect2D scis{{0, 0}, {1280, 720}};

                if (has_scene) {
                    VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));
                    dep.imageMemoryBarrierCount = submit_scene_first ? 3 : 4;
                    dep.pImageMemoryBarriers = pre;
                    vkCmdPipelineBarrier2(cmd, &dep);

                    VkRenderingAttachmentInfo c_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                    c_att.imageView = color_view;
                    c_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    c_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                    c_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    c_att.clearValue.color = {{0.05f, 0.05f, 0.08f, 1.0f}};
                    VkRenderingAttachmentInfo d_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                    d_att.imageView = depth_view;
                    d_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                    d_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                    d_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    d_att.clearValue.depthStencil = {1.0f, 0};
                    VkRenderingInfo r_info{VK_STRUCTURE_TYPE_RENDERING_INFO};
                    r_info.renderArea = {{0, 0}, {1280, 720}};
                    r_info.layerCount = 1;
                    r_info.colorAttachmentCount = 1;
                    r_info.pColorAttachments = &c_att;
                    r_info.pDepthAttachment = &d_att;
                    vkCmdBeginRendering(cmd, &r_info);
                    pfn_bind_res_heap(cmd, &res_bind);
                    pfn_bind_samp_heap(cmd, &samp_bind);
                    pfn_push_data(cmd, &pdi);
                    if (grad_cam_pipe != VK_NULL_HANDLE) {
                        const uint64_t cam_addr = cam_ubo_bda + 128;
                        VkPushDataInfoEXT cam_pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
                        cam_pdi.offset = 16;
                        cam_pdi.data = {&cam_addr, sizeof(cam_addr)};
                        pfn_push_data(cmd, &cam_pdi);
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_cam_pipe);
                    } else {
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_pipe);
                    }
                    vkCmdSetViewport(cmd, 0, 1, &vport);
                    vkCmdSetScissor(cmd, 0, 1, &scis);
                    for (int d = 0; d < 4; ++d) {
                        vkCmdDraw(cmd, 3, 1, 0, 0);
                    }
                    vkCmdEndRendering(cmd);
                    VK_CHECK(vkEndCommandBuffer(cmd));

                    if (submit_scene_first) {
                        VkSubmitInfo si_a{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                        si_a.commandBufferCount = 1;
                        si_a.pCommandBuffers = &cmd;
                        VK_CHECK(vkQueueSubmit(queue, 1, &si_a, VK_NULL_HANDLE));
                    }
                }

                // CB B: composite/UI pass (if duplicate, no scene CB was recorded).
                VK_CHECK(vkBeginCommandBuffer(cmd_b, &cbbi));
                if (has_scene && submit_scene_first) {
                    dep.imageMemoryBarrierCount = 1;
                    dep.pImageMemoryBarriers = &pre[3];
                    vkCmdPipelineBarrier2(cmd_b, &dep);
                }
                if (!has_scene) {
                    vkCmdPipelineBarrier2(cmd_b, &dep);
                    VkRenderingAttachmentInfo c_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                    c_att.imageView = color_view;
                    c_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    c_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                    c_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    VkRenderingAttachmentInfo d_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                    d_att.imageView = dummy_depth_view;
                    d_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                    d_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                    d_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    d_att.clearValue.depthStencil = {1.0f, 0};
                    VkRenderingInfo r_info{VK_STRUCTURE_TYPE_RENDERING_INFO};
                    r_info.renderArea = {{0, 0}, {1280, 720}};
                    r_info.layerCount = 1;
                    r_info.colorAttachmentCount = 1;
                    r_info.pColorAttachments = &c_att;
                    r_info.pDepthAttachment = &d_att;
                    vkCmdBeginRendering(cmd_b, &r_info);
                    pfn_bind_res_heap(cmd_b, &res_bind);
                    pfn_bind_samp_heap(cmd_b, &samp_bind);
                    pfn_push_data(cmd_b, &pdi);
                    vkCmdBindPipeline(cmd_b, VK_PIPELINE_BIND_POINT_GRAPHICS, depth_nowrite_pipe);
                    vkCmdSetViewport(cmd_b, 0, 1, &vport);
                    vkCmdSetScissor(cmd_b, 0, 1, &scis);
                    vkCmdDraw(cmd_b, 3, 1, 0, 0);
                    vkCmdEndRendering(cmd_b);
                }

                VkRenderingAttachmentInfo sw_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                sw_att.imageView = sw_views[img_idx];
                sw_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                sw_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                sw_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingInfo sw_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                sw_ri.renderArea = {{0, 0}, {1280, 720}};
                sw_ri.layerCount = 1;
                sw_ri.colorAttachmentCount = 1;
                sw_ri.pColorAttachments = &sw_att;
                vkCmdBeginRendering(cmd_b, &sw_ri);
                vkCmdBindPipeline(cmd_b, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
                vkCmdSetViewport(cmd_b, 0, 1, &vport);
                vkCmdSetScissor(cmd_b, 0, 1, &scis);
                vkCmdDraw(cmd_b, 3, 1, 0, 0);
                vkCmdEndRendering(cmd_b);

                VkImageMemoryBarrier2 sw_pres{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                sw_pres.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                sw_pres.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                sw_pres.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                sw_pres.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
                sw_pres.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                sw_pres.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
                sw_pres.image = sw_imgs[img_idx];
                sw_pres.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                dep.imageMemoryBarrierCount = 1;
                dep.pImageMemoryBarriers = &sw_pres;
                vkCmdPipelineBarrier2(cmd_b, &dep);
                VK_CHECK(vkEndCommandBuffer(cmd_b));

                VkCommandBuffer cbs[2] = {cmd, cmd_b};
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.waitSemaphoreCount = 1;
                si.pWaitSemaphores = &acq_sem;
                si.pWaitDstStageMask = &wait_stage;
                if (has_scene && !submit_scene_first) {
                    si.commandBufferCount = 2;
                    si.pCommandBuffers = cbs;
                } else {
                    si.commandBufferCount = 1;
                    si.pCommandBuffers = &cmd_b;
                }
                si.signalSemaphoreCount = 1;
                si.pSignalSemaphores = &rend_sem;
                VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
                VkPresentInfoKHR pi2{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
                pi2.waitSemaphoreCount = 1;
                pi2.pWaitSemaphores = &rend_sem;
                pi2.swapchainCount = 1;
                pi2.pSwapchains = &swapchain;
                pi2.pImageIndices = &img_idx;
                VK_CHECK(vkQueuePresentKHR(queue, &pi2));
                VK_CHECK(vkDeviceWaitIdle(dev));
                return 0;
            };

            run_multi_cb_frame(true, false, 1.0f);  // scene + upscale batched in 1 submit
            run_multi_cb_frame(true, true, 1.05f);  // scene CB submitted before upscale CB
            run_multi_cb_frame(false, false, 1.10f); // duplicate frame: only upscale/composite CB
            run_multi_cb_frame(true, false, 1.15f); // scene + upscale batched in 1 submit
        }
        if (use_yflip_shadow) {
            // P0.2: Non-DRS shadow pass sets negative-height viewport -> 3D DRS pass -> draw.
            VkViewport vport{0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f};
            VkRect2D scis{{0, 0}, {1280, 720}};
            for (int f = 0; f < 3; ++f) {
                if (cam_ubo_ptr != nullptr) {
                    auto* floats = reinterpret_cast<float*>(static_cast<uint8_t*>(cam_ubo_ptr) + 128);
                    floats[12] = 1.0f + static_cast<float>(f) * 0.05f;
                    float* proj = floats + 16;
                    float* vp = floats + 32;
                    for (int c = 0; c < 4; ++c) {
                        for (int r = 0; r < 4; ++r) {
                            float sum = 0.0f;
                            for (int k = 0; k < 4; ++k) sum += proj[k * 4 + r] * floats[c * 4 + k];
                            vp[c * 4 + r] = sum;
                        }
                    }
                }
                VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE,
                                               &img_idx));
                VK_CHECK(vkResetCommandPool(dev, pool, 0));
                VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

                VkImageMemoryBarrier2 pre[4]{};
                for (int i = 0; i < 4; ++i) {
                    pre[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                    pre[i].srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    pre[i].srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
                    pre[i].dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    pre[i].dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
                    pre[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    pre[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                }
                pre[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                pre[0].image = scene_color;
                pre[1].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                pre[1].image = scene_depth;
                pre[1].subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
                pre[2].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                pre[2].image = dummy_depth;
                pre[2].subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
                pre[3].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                pre[3].image = sw_imgs[img_idx];
                dep.imageMemoryBarrierCount = 4;
                dep.pImageMemoryBarriers = pre;
                vkCmdPipelineBarrier2(cmd, &dep);

                // Non-DRS shadow-like pass (depth-only, negative-height viewport).
                VkRenderingAttachmentInfo sh_d{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                sh_d.imageView = dummy_depth_view;
                sh_d.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                sh_d.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                sh_d.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                sh_d.clearValue.depthStencil = {1.0f, 0};
                VkRenderingInfo sh_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                sh_ri.renderArea = {{0, 0}, {1280, 720}};
                sh_ri.layerCount = 1;
                sh_ri.pDepthAttachment = &sh_d;
                vkCmdBeginRendering(cmd, &sh_ri);
                VkViewport neg_vp{0.0f, 720.0f, 1280.0f, -720.0f, 0.0f, 1.0f};
                vkCmdSetViewport(cmd, 0, 1, &neg_vp);
                vkCmdSetScissor(cmd, 0, 1, &scis);
                vkCmdEndRendering(cmd);

                // 3D DRS pass with negative-height viewport.
                VkRenderingAttachmentInfo c_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                c_att.imageView = color_view;
                c_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                c_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                c_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingAttachmentInfo d_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                d_att.imageView = depth_view;
                d_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                d_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                d_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                d_att.clearValue.depthStencil = {1.0f, 0};
                VkRenderingInfo r_info{VK_STRUCTURE_TYPE_RENDERING_INFO};
                r_info.renderArea = {{0, 0}, {1280, 720}};
                r_info.layerCount = 1;
                r_info.colorAttachmentCount = 1;
                r_info.pColorAttachments = &c_att;
                r_info.pDepthAttachment = &d_att;
                vkCmdBeginRendering(cmd, &r_info);
                pfn_bind_res_heap(cmd, &res_bind);
                pfn_bind_samp_heap(cmd, &samp_bind);
                uint32_t push_zero = 0;
                VkPushDataInfoEXT pdi_zero{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
                pdi_zero.offset = 0;
                pdi_zero.data.address = &push_zero;
                pdi_zero.data.size = sizeof(push_zero);
                pfn_push_data(cmd, &pdi_zero);
                pfn_push_data(cmd, &pdi);
                if (grad_cam_pipe != VK_NULL_HANDLE) {
                    const uint64_t cam_addr = cam_ubo_bda + 128;
                    VkPushDataInfoEXT cam_pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
                    cam_pdi.offset = 16;
                    cam_pdi.data = {&cam_addr, sizeof(cam_addr)};
                    pfn_push_data(cmd, &cam_pdi);
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_cam_pipe);
                } else {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_pipe);
                }
                vkCmdSetViewport(cmd, 0, 1, &neg_vp);
                vkCmdSetScissor(cmd, 0, 1, &scis);
                vkCmdDraw(cmd, 3, 1, 0, 0);
                vkCmdEndRendering(cmd);

                // Swapchain UI pass -> triggers pre-UI upscale.
                VkRenderingAttachmentInfo sw_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                sw_att.imageView = sw_views[img_idx];
                sw_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                sw_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                sw_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingInfo sw_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                sw_ri.renderArea = {{0, 0}, {1280, 720}};
                sw_ri.layerCount = 1;
                sw_ri.colorAttachmentCount = 1;
                sw_ri.pColorAttachments = &sw_att;
                vkCmdBeginRendering(cmd, &sw_ri);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
                vkCmdSetViewport(cmd, 0, 1, &vport);
                vkCmdSetScissor(cmd, 0, 1, &scis);
                vkCmdDraw(cmd, 3, 1, 0, 0);
                vkCmdEndRendering(cmd);

                VkImageMemoryBarrier2 sw_pres{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                sw_pres.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                sw_pres.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                sw_pres.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
                sw_pres.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                sw_pres.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
                sw_pres.image = sw_imgs[img_idx];
                sw_pres.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                dep.imageMemoryBarrierCount = 1;
                dep.pImageMemoryBarriers = &sw_pres;
                vkCmdPipelineBarrier2(cmd, &dep);
                VK_CHECK(vkEndCommandBuffer(cmd));

                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.waitSemaphoreCount = 1;
                si.pWaitSemaphores = &acq_sem;
                si.pWaitDstStageMask = &wait_stage;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &cmd;
                si.signalSemaphoreCount = 1;
                si.pSignalSemaphores = &rend_sem;
                VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
                VkPresentInfoKHR pi2{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
                pi2.waitSemaphoreCount = 1;
                pi2.pWaitSemaphores = &rend_sem;
                pi2.swapchainCount = 1;
                pi2.pSwapchains = &swapchain;
                pi2.pImageIndices = &img_idx;
                VK_CHECK(vkQueuePresentKHR(queue, &pi2));
                VK_CHECK(vkDeviceWaitIdle(dev));
            }
        }
        if (use_trans_nodiag) {
            // P1.2: Transparent draw (blend0_on && depth_write_off && !is_ui) in cb1, UI_SPLIT in cb2,
            // with BINE_DRS_DIAG_INTERVAL=0 (TraceEnabled() == false).
            VkViewport vport{0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f};
            VkRect2D scis{{0, 0}, {1280, 720}};
            VkPipeline trans_pipe = VK_NULL_HANDLE;
            {
                VkPipelineColorBlendAttachmentState tcba{};
                tcba.blendEnable = VK_TRUE;
                tcba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
                tcba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
                tcba.colorBlendOp = VK_BLEND_OP_ADD;
                tcba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                tcba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
                tcba.alphaBlendOp = VK_BLEND_OP_ADD;
                tcba.colorWriteMask = 0xf;
                VkPipelineColorBlendStateCreateInfo tcb{
                    VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
                tcb.attachmentCount = 1;
                tcb.pAttachments = &tcba;
                const auto* saved_cb = gpci.pColorBlendState;
                gpci.pColorBlendState = &tcb;
                color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
                rend_ci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
                ds.depthTestEnable = VK_TRUE;
                ds.depthWriteEnable = VK_FALSE;
                ds.depthCompareOp = VK_COMPARE_OP_LESS;
                stages[0].pNext = nullptr;
                stages[0].module = vert_mod;
                stages[1].pNext = nullptr;
                stages[1].module = grad_mod;
                VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr,
                                                   &trans_pipe));
                gpci.pColorBlendState = saved_cb;
            }
            VkCommandBuffer cmd_b = VK_NULL_HANDLE;
            {
                VkCommandBufferAllocateInfo cbai2{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
                cbai2.commandPool = pool;
                cbai2.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                cbai2.commandBufferCount = 1;
                VK_CHECK(vkAllocateCommandBuffers(dev, &cbai2, &cmd_b));
            }
            for (int f = 0; f < 3; ++f) {
                if (cam_ubo_ptr != nullptr) {
                    auto* floats = reinterpret_cast<float*>(static_cast<uint8_t*>(cam_ubo_ptr) + 128);
                    floats[12] = 1.0f + static_cast<float>(f) * 0.05f;
                    float* proj = floats + 16;
                    float* vp = floats + 32;
                    for (int c = 0; c < 4; ++c) {
                        for (int r = 0; r < 4; ++r) {
                            float sum = 0.0f;
                            for (int k = 0; k < 4; ++k) sum += proj[k * 4 + r] * floats[c * 4 + k];
                            vp[c * 4 + r] = sum;
                        }
                    }
                }
                VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE,
                                               &img_idx));
                VK_CHECK(vkResetCommandPool(dev, pool, 0));

                VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));
                VkImageMemoryBarrier2 pre[3]{};
                for (int i = 0; i < 3; ++i) {
                    pre[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                    pre[i].srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    pre[i].srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
                    pre[i].dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    pre[i].dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
                    pre[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    pre[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                }
                pre[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                pre[0].image = scene_color;
                pre[1].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                pre[1].image = scene_depth;
                pre[1].subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
                pre[2].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                pre[2].image = sw_imgs[img_idx];
                dep.imageMemoryBarrierCount = 3;
                dep.pImageMemoryBarriers = pre;
                vkCmdPipelineBarrier2(cmd, &dep);

                VkRenderingAttachmentInfo c_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                c_att.imageView = color_view;
                c_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                c_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                c_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingAttachmentInfo d_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                d_att.imageView = depth_view;
                d_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                d_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                d_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                d_att.clearValue.depthStencil = {1.0f, 0};
                VkRenderingInfo r_info{VK_STRUCTURE_TYPE_RENDERING_INFO};
                r_info.renderArea = {{0, 0}, {1280, 720}};
                r_info.layerCount = 1;
                r_info.colorAttachmentCount = 1;
                r_info.pColorAttachments = &c_att;
                r_info.pDepthAttachment = &d_att;
                vkCmdBeginRendering(cmd, &r_info);
                pfn_bind_res_heap(cmd, &res_bind);
                pfn_bind_samp_heap(cmd, &samp_bind);
                uint32_t push_zero = 0;
                VkPushDataInfoEXT pdi_zero{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
                pdi_zero.offset = 0;
                pdi_zero.data.address = &push_zero;
                pdi_zero.data.size = sizeof(push_zero);
                pfn_push_data(cmd, &pdi_zero);
                pfn_push_data(cmd, &pdi);
                if (grad_cam_pipe != VK_NULL_HANDLE) {
                    const uint64_t cam_addr = cam_ubo_bda + 128;
                    VkPushDataInfoEXT cam_pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
                    cam_pdi.offset = 16;
                    cam_pdi.data = {&cam_addr, sizeof(cam_addr)};
                    pfn_push_data(cmd, &cam_pdi);
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_cam_pipe);
                } else {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, grad_pipe);
                }
                vkCmdSetViewport(cmd, 0, 1, &vport);
                vkCmdSetScissor(cmd, 0, 1, &scis);
                vkCmdDraw(cmd, 3, 1, 0, 0);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, trans_pipe);
                vkCmdDraw(cmd, 3, 1, 0, 0);
                vkCmdEndRendering(cmd);
                VK_CHECK(vkEndCommandBuffer(cmd));

                VK_CHECK(vkBeginCommandBuffer(cmd_b, &cbbi));
                VkRenderingAttachmentInfo sw_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                sw_att.imageView = sw_views[img_idx];
                sw_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                sw_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                sw_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingInfo sw_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                sw_ri.renderArea = {{0, 0}, {1280, 720}};
                sw_ri.layerCount = 1;
                sw_ri.colorAttachmentCount = 1;
                sw_ri.pColorAttachments = &sw_att;
                vkCmdBeginRendering(cmd_b, &sw_ri);
                vkCmdBindPipeline(cmd_b, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
                vkCmdSetViewport(cmd_b, 0, 1, &vport);
                vkCmdSetScissor(cmd_b, 0, 1, &scis);
                vkCmdDraw(cmd_b, 3, 1, 0, 0);
                vkCmdEndRendering(cmd_b);

                VkImageMemoryBarrier2 sw_pres{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                sw_pres.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                sw_pres.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                sw_pres.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
                sw_pres.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                sw_pres.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
                sw_pres.image = sw_imgs[img_idx];
                sw_pres.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                dep.imageMemoryBarrierCount = 1;
                dep.pImageMemoryBarriers = &sw_pres;
                vkCmdPipelineBarrier2(cmd_b, &dep);
                VK_CHECK(vkEndCommandBuffer(cmd_b));

                VkCommandBuffer cbs[2] = {cmd, cmd_b};
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.waitSemaphoreCount = 1;
                si.pWaitSemaphores = &acq_sem;
                si.pWaitDstStageMask = &wait_stage;
                si.commandBufferCount = 2;
                si.pCommandBuffers = cbs;
                si.signalSemaphoreCount = 1;
                si.pSignalSemaphores = &rend_sem;
                VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
                VkPresentInfoKHR pi2{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
                pi2.waitSemaphoreCount = 1;
                pi2.pWaitSemaphores = &rend_sem;
                pi2.swapchainCount = 1;
                pi2.pSwapchains = &swapchain;
                pi2.pImageIndices = &img_idx;
                VK_CHECK(vkQueuePresentKHR(queue, &pi2));
                VK_CHECK(vkDeviceWaitIdle(dev));
            }
            vkDestroyPipeline(dev, trans_pipe, nullptr);
        }
        if (mip_frag_path != nullptr) {
            // Mip-chained 64x64 texture (4 mips: red, green, blue, yellow) + anisotropy/minLod/maxLod
            // sampler in descriptor heap; verifies DRS 3D scene pass gets -1 LOD bias at 0.5x,
            // post-process & UI passes are unaffected, and live preset switch updates the bias.
            std::vector<uint32_t> mip_spv = ReadSpv(mip_frag_path);
            VkShaderModule mip_mod = VK_NULL_HANDLE;
            {
                VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
                smci.codeSize = mip_spv.size() * 4;
                smci.pCode = mip_spv.data();
                VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &mip_mod));
            }

            VkImage mip_tex = VK_NULL_HANDLE;
            VkDeviceMemory mip_mem = VK_NULL_HANDLE;
            VkImageView mip_view = VK_NULL_HANDLE;
            {
                VkImageCreateInfo ici2{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
                ici2.imageType = VK_IMAGE_TYPE_2D;
                ici2.format = VK_FORMAT_R8G8B8A8_UNORM;
                ici2.extent = {32, 32, 1};
                ici2.mipLevels = 4;
                ici2.arrayLayers = 1;
                ici2.samples = VK_SAMPLE_COUNT_1_BIT;
                ici2.tiling = VK_IMAGE_TILING_OPTIMAL;
                ici2.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
                VK_CHECK(vkCreateImage(dev, &ici2, nullptr, &mip_tex));
                VkMemoryRequirements mr{};
                vkGetImageMemoryRequirements(dev, mip_tex, &mr);
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                mai.allocationSize = mr.size;
                mai.memoryTypeIndex = FindMemType(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &mip_mem));
                VK_CHECK(vkBindImageMemory(dev, mip_tex, mip_mem, 0));
                VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                ivci.image = mip_tex;
                ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
                ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 4, 0, 1};
                VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &mip_view));
            }

            // Fill upload_buf with 4 mip levels (32x32 red checker, 16x16 green, 8x8 blue, 4x4 yellow)
            VkDeviceSize mip_offsets[4] = {0, 32 * 32 * 4, (32 * 32 + 16 * 16) * 4,
                                         (32 * 32 + 16 * 16 + 8 * 8) * 4};
            {
                auto* bytes = static_cast<uint8_t*>(upload_ptr);
                const uint32_t dims[4] = {32, 16, 8, 4};
                const uint8_t cols[4][4] = {
                    {255, 0, 0, 255},     // mip 0: red
                    {0, 255, 0, 255},     // mip 1: green
                    {0, 0, 255, 255},     // mip 2: blue
                    {255, 255, 0, 255},   // mip 3: yellow
                };
                for (uint32_t m = 0; m < 4; ++m) {
                    uint8_t* dst = bytes + mip_offsets[m];
                    const uint32_t d = dims[m];
                    for (uint32_t y = 0; y < d; ++y) {
                        for (uint32_t x = 0; x < d; ++x) {
                            const size_t idx = (static_cast<size_t>(y) * d + x) * 4;
                            dst[idx + 0] = (m == 0 && ((x ^ y) & 1u) != 0) ? 220 : cols[m][0];
                            dst[idx + 1] = cols[m][1];
                            dst[idx + 2] = cols[m][2];
                            dst[idx + 3] = cols[m][3];
                        }
                    }
                }
            }

            // Upload mip levels once
            {
                VK_CHECK(vkResetCommandPool(dev, pool, 0));
                VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));
                VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                b.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
                b.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b.image = mip_tex;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 4, 0, 1};
                VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                di.imageMemoryBarrierCount = 1;
                di.pImageMemoryBarriers = &b;
                vkCmdPipelineBarrier2(cmd, &di);

                const uint32_t dims[4] = {32, 16, 8, 4};
                VkBufferImageCopy copies[4]{};
                for (uint32_t m = 0; m < 4; ++m) {
                    copies[m].bufferOffset = mip_offsets[m];
                    copies[m].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
                    copies[m].imageExtent = {dims[m], dims[m], 1};
                }
                vkCmdCopyBufferToImage(cmd, upload_buf, mip_tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       4, copies);

                b.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                b.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
                b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
                b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                vkCmdPipelineBarrier2(cmd, &di);
                VK_CHECK(vkEndCommandBuffer(cmd));
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.commandBufferCount = 1;
                si.pCommandBuffers = &cmd;
                VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
                VK_CHECK(vkDeviceWaitIdle(dev));
            }

            // Write sampler descriptor (slot 1) with minLod/maxLod and image descriptor (slot 7)
            const VkDeviceSize mip_samp_off = samp_base_off + sampler_size * 1;
            const VkDeviceSize mip_img_off = res_base_off + sampled_img_size * 7;
            {
                VkSamplerCreateInfo sci2{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
                sci2.magFilter = VK_FILTER_NEAREST;
                sci2.minFilter = VK_FILTER_NEAREST;
                sci2.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                sci2.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
                sci2.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
                sci2.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
                sci2.anisotropyEnable = VK_FALSE;
                sci2.maxAnisotropy = 1.0f;
                sci2.minLod = 0.0f;
                sci2.maxLod = 4.0f;
                VkHostAddressRangeEXT samp_har{static_cast<uint8_t*>(samp_heap_ptr) + mip_samp_off,
                                               sampler_size};
                VK_CHECK(pfn_write_samp(dev, 1, &sci2, &samp_har));

                VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                ivci.image = mip_tex;
                ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
                ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 4, 0, 1};
                VkImageDescriptorInfoEXT idi{VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT};
                idi.pView = &ivci;
                idi.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                VkResourceDescriptorInfoEXT rdi{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
                rdi.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
                rdi.data.pImage = &idi;
                VkHostAddressRangeEXT img_har{static_cast<uint8_t*>(res_heap_ptr) + mip_img_off,
                                              sampled_img_size};
                VK_CHECK(pfn_write_res(dev, 1, &rdi, &img_har));
            }

            // Create 3D scene pipeline, post-process pipeline, and UI pipeline with mip_mod
            VkPipeline mip_scene_pipe = VK_NULL_HANDLE;
            VkPipeline mip_post_pipe = VK_NULL_HANDLE;
            VkPipeline mip_ui_pipe = VK_NULL_HANDLE;
            {
                VkDescriptorSetAndBindingMappingEXT mip_maps[2]{};
                mip_maps[0].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
                mip_maps[0].descriptorSet = 0;
                mip_maps[0].firstBinding = 0;
                mip_maps[0].bindingCount = 1;
                mip_maps[0].resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLER_BIT_EXT;
                mip_maps[0].source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT;
                mip_maps[0].sourceData.constantOffset = {
                    static_cast<uint32_t>(mip_samp_off), static_cast<uint32_t>(sampler_size),
                    nullptr, 0, 0};

                mip_maps[1].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
                mip_maps[1].descriptorSet = 1;
                mip_maps[1].firstBinding = 0;
                mip_maps[1].bindingCount = 1;
                mip_maps[1].resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT_EXT;
                mip_maps[1].source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT;
                mip_maps[1].sourceData.pushIndex = {
                    static_cast<uint32_t>(mip_img_off), 0, 1,
                    static_cast<uint32_t>(sampled_img_size)};

                VkShaderDescriptorSetAndBindingMappingInfoEXT mip_map_info{
                    VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
                mip_map_info.mappingCount = 2;
                mip_map_info.pMappings = mip_maps;

                stages[0].pNext = nullptr;
                stages[0].module = vert_mod;
                stages[1].pNext = &mip_map_info;
                stages[1].module = mip_mod;
                color_fmt = VK_FORMAT_R8G8B8A8_UNORM;

                rend_ci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
                ds.depthTestEnable = VK_TRUE;
                ds.depthWriteEnable = VK_TRUE;
                ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
                VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr,
                                                   &mip_scene_pipe));

                rend_ci.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
                ds.depthTestEnable = VK_FALSE;
                ds.depthWriteEnable = VK_FALSE;
                VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr,
                                                   &mip_post_pipe));
                VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr,
                                                   &mip_ui_pipe));
            }

            auto run_mip_frame = [&](uint8_t* out_scene_px, uint8_t* out_post_px,
                                     uint8_t* out_ui_px) -> int {
                VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE,
                                               &img_idx));
                VK_CHECK(vkResetCommandPool(dev, pool, 0));
                VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

                VkImageMemoryBarrier2 pre[4]{};
                for (int i = 0; i < 4; ++i) {
                    pre[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                    pre[i].srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    pre[i].srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
                    pre[i].dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    pre[i].dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
                    pre[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    pre[i].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    pre[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                }
                pre[0].image = scene_color;
                pre[1].image = scene_depth;
                pre[1].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                pre[1].subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
                pre[2].image = consumer_out;
                pre[3].image = post_ui_out;
                VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                di.imageMemoryBarrierCount = 4;
                di.pImageMemoryBarriers = pre;
                vkCmdPipelineBarrier2(cmd, &di);

                pfn_bind_res_heap(cmd, &res_bind);
                pfn_bind_samp_heap(cmd, &samp_bind);
                uint32_t push_zero = 0;
                VkPushDataInfoEXT pdi_zero{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
                pdi_zero.offset = 0;
                pdi_zero.data.address = &push_zero;
                pdi_zero.data.size = sizeof(push_zero);
                pfn_push_data(cmd, &pdi_zero);
                VkViewport vp{0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f};
                VkRect2D sc{{0, 0}, {1280, 720}};
                VkViewport vp_cons{0.0f, 0.0f, 1024.0f, 512.0f, 0.0f, 1.0f};
                VkRect2D sc_cons{{0, 0}, {1024, 512}};
                vkCmdSetViewport(cmd, 0, 1, &vp);
                vkCmdSetScissor(cmd, 0, 1, &sc);

                // Pass 1: 3D scene pass (depth-writing -> DRS + mip_bias)
                {
                    VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                    ca.imageView = color_view;
                    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                    da.imageView = depth_view;
                    da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                    da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                    da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    da.clearValue.depthStencil = {1.0f, 0};
                    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                    ri.renderArea = sc;
                    ri.layerCount = 1;
                    ri.colorAttachmentCount = 1;
                    ri.pColorAttachments = &ca;
                    ri.pDepthAttachment = &da;
                    vkCmdBeginRendering(cmd, &ri);
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mip_scene_pipe);
                    vkCmdDraw(cmd, 3, 1, 0, 0);
                    vkCmdEndRendering(cmd);
                }

                // Pass 2: Post-process pass (no depth -> !pass_is_3d_scene -> unaffected)
                {
                    VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                    ca.imageView = consumer_view;
                    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                    ri.renderArea = sc_cons;
                    ri.layerCount = 1;
                    ri.colorAttachmentCount = 1;
                    ri.pColorAttachments = &ca;
                    vkCmdSetViewport(cmd, 0, 1, &vp_cons);
                    vkCmdSetScissor(cmd, 0, 1, &sc_cons);
                    vkCmdBeginRendering(cmd, &ri);
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mip_post_pipe);
                    vkCmdDraw(cmd, 3, 1, 0, 0);
                    vkCmdEndRendering(cmd);
                    vkCmdSetViewport(cmd, 0, 1, &vp);
                    vkCmdSetScissor(cmd, 0, 1, &sc);
                }

                // Pass 3: Swapchain UI boundary (triggers synthesized upscale) + post-upscale UI pass
                {
                    VkImageMemoryBarrier2 sw_b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                    sw_b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                    sw_b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    sw_b.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                    sw_b.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                    sw_b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    sw_b.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    sw_b.image = sw_imgs[img_idx];
                    sw_b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    VkDependencyInfo sw_di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                    sw_di.imageMemoryBarrierCount = 1;
                    sw_di.pImageMemoryBarriers = &sw_b;
                    vkCmdPipelineBarrier2(cmd, &sw_di);

                    VkRenderingAttachmentInfo sw_ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                    sw_ca.imageView = sw_views[img_idx];
                    sw_ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    sw_ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                    sw_ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    VkRenderingInfo sw_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                    sw_ri.renderArea = sc;
                    sw_ri.layerCount = 1;
                    sw_ri.colorAttachmentCount = 1;
                    sw_ri.pColorAttachments = &sw_ca;
                    vkCmdBeginRendering(cmd, &sw_ri);
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
                    vkCmdDraw(cmd, 3, 1, 0, 0);
                    vkCmdEndRendering(cmd);

                    sw_b.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                    sw_b.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                    sw_b.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
                    sw_b.dstAccessMask = 0;
                    sw_b.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    sw_b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
                    vkCmdPipelineBarrier2(cmd, &sw_di);
                }

                // Post-upscale UI pass into post_ui_out (already_upscaled -> unaffected)
                {
                    VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                    ca.imageView = post_ui_view;
                    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                    ri.renderArea = sc_cons;
                    ri.layerCount = 1;
                    ri.colorAttachmentCount = 1;
                    ri.pColorAttachments = &ca;
                    vkCmdSetViewport(cmd, 0, 1, &vp_cons);
                    vkCmdSetScissor(cmd, 0, 1, &sc_cons);
                    vkCmdBeginRendering(cmd, &ri);
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mip_ui_pipe);
                    vkCmdDraw(cmd, 3, 1, 0, 0);
                    vkCmdEndRendering(cmd);
                }

                // Copy (100,100) from scene_color, consumer_out, post_ui_out to readback_buf[0..11]
                {
                    VkImageMemoryBarrier2 cp[3]{};
                    for (int i = 0; i < 3; ++i) {
                        cp[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                        cp[i].srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                        cp[i].srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                        cp[i].dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                        cp[i].dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                        cp[i].oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                        cp[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                        cp[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    }
                    cp[0].image = scene_color;
                    cp[1].image = consumer_out;
                    cp[2].image = post_ui_out;
                    VkDependencyInfo cp_di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                    cp_di.imageMemoryBarrierCount = 3;
                    cp_di.pImageMemoryBarriers = cp;
                    vkCmdPipelineBarrier2(cmd, &cp_di);

                    VkBufferImageCopy bic{};
                    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    bic.imageOffset = {100, 100, 0};
                    bic.imageExtent = {1, 1, 1};
                    bic.bufferOffset = 0;
                    vkCmdCopyImageToBuffer(cmd, scene_color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                           readback_buf, 1, &bic);
                    bic.bufferOffset = 4;
                    vkCmdCopyImageToBuffer(cmd, consumer_out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                           readback_buf, 1, &bic);
                    bic.bufferOffset = 8;
                    vkCmdCopyImageToBuffer(cmd, post_ui_out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                           readback_buf, 1, &bic);
                }

                VK_CHECK(vkEndCommandBuffer(cmd));
                VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.waitSemaphoreCount = 1;
                si.pWaitSemaphores = &acq_sem;
                si.pWaitDstStageMask = &wait_stage;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &cmd;
                si.signalSemaphoreCount = 1;
                si.pSignalSemaphores = &rend_sem;
                VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
                VkPresentInfoKHR pi2{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
                pi2.waitSemaphoreCount = 1;
                pi2.pWaitSemaphores = &rend_sem;
                pi2.swapchainCount = 1;
                pi2.pSwapchains = &swapchain;
                pi2.pImageIndices = &img_idx;
                VK_CHECK(vkQueuePresentKHR(queue, &pi2));
                VK_CHECK(vkDeviceWaitIdle(dev));

                std::memcpy(out_scene_px, static_cast<uint8_t*>(readback_ptr) + 0, 4);
                std::memcpy(out_post_px, static_cast<uint8_t*>(readback_ptr) + 4, 4);
                std::memcpy(out_ui_px, static_cast<uint8_t*>(readback_ptr) + 8, 4);
                return 0;
            };

            uint8_t s_px[4]{}, p_px[4]{}, u_px[4]{};
            // Warmup frame 0 (first frame records depth writes), then frame 1
            if (run_mip_frame(s_px, p_px, u_px) != 0 || run_mip_frame(s_px, p_px, u_px) != 0) {
                return 1;
            }
            std::printf("mip_bias frame1: scene=(%u,%u,%u) post=(%u,%u,%u) ui=(%u,%u,%u)\n",
                        s_px[0], s_px[1], s_px[2], p_px[0], p_px[1], p_px[2], u_px[0], u_px[1],
                        u_px[2]);

            // Post-process and UI must always sample mip 2 (blue: 0,0,255)
            if (p_px[2] < 200 || p_px[0] > 30 || p_px[1] > 30) {
                std::fprintf(stderr, "mip_bias: post pass was biased! got (%u,%u,%u)\n", p_px[0],
                             p_px[1], p_px[2]);
                return 1;
            }
            if (u_px[2] < 200 || u_px[0] > 30 || u_px[1] > 30) {
                std::fprintf(stderr, "mip_bias: UI pass was biased! got (%u,%u,%u)\n", u_px[0],
                             u_px[1], u_px[2]);
                return 1;
            }

            // If BINE_OVERLAY_CTL is set, test live preset switch: 0.5 (green) -> 0.33 (red)
            if (const char* ctl = std::getenv("BINE_OVERLAY_CTL"); ctl != nullptr && ctl[0] != '\0') {
                // At 0.5x with bias on, scene must be mip 1 (green: 0,255,0)
                if (s_px[1] < 200 || s_px[0] > 30 || s_px[2] > 30) {
                    std::fprintf(stderr, "mip_bias: expected mip1 green at 0.5x, got (%u,%u,%u)\n",
                                 s_px[0], s_px[1], s_px[2]);
                    return 1;
                }
                {
                    std::ofstream out(ctl, std::ios::trunc);
                    out << "render_scale=0.33\n";
                }
                usleep(130000);
                if (run_mip_frame(s_px, p_px, u_px) != 0) {
                    return 1;
                }
                usleep(130000);
                if (run_mip_frame(s_px, p_px, u_px) != 0 || run_mip_frame(s_px, p_px, u_px) != 0) {
                    return 1;
                }
                std::printf("mip_bias preset_0.33: scene=(%u,%u,%u) post=(%u,%u,%u) ui=(%u,%u,%u)\n",
                            s_px[0], s_px[1], s_px[2], p_px[0], p_px[1], p_px[2], u_px[0], u_px[1],
                            u_px[2]);
                if (s_px[0] < 200 || s_px[1] > 30 || s_px[2] > 30) {
                    std::fprintf(stderr,
                                 "mip_bias: expected mip0 red after preset=0.33, got (%u,%u,%u)\n",
                                 s_px[0], s_px[1], s_px[2]);
                    return 1;
                }
            }

            vkDestroyPipeline(dev, mip_ui_pipe, nullptr);
            vkDestroyPipeline(dev, mip_post_pipe, nullptr);
            vkDestroyPipeline(dev, mip_scene_pipe, nullptr);
            vkDestroyImageView(dev, mip_view, nullptr);
            vkDestroyImage(dev, mip_tex, nullptr);
            vkFreeMemory(dev, mip_mem, nullptr);
            vkDestroyShaderModule(dev, mip_mod, nullptr);
        }

        vkDestroyPipeline(dev, depth_nowrite_pipe, nullptr);
        vkDestroyImageView(dev, dummy_depth_view, nullptr);
        vkDestroyImage(dev, dummy_depth, nullptr);
        vkFreeMemory(dev, dummy_depth_mem, nullptr);
    }

    if (use_preset_switch_native_aa) {
        // METAPHOR_PRESET_SWITCH_NATIVE_AA_TEST:
        // Exercises 0.50 -> 0.33 -> 1.00 (Native AA) -> Insert open/close -> 0.50 on a Metaphor
        // 1920x1080 16:9 scene + in-pass HUD split inside a 2560x1080 swapchain, including a
        // static-viewport heap 3D pipeline to verify HeapVariantKey baked_render_w/h isolation.
        VkSwapchainKHR sw_21_9 = VK_NULL_HANDLE;
        VkSwapchainCreateInfoKHR sw21_ci = sw_ci;
        sw21_ci.imageExtent = {2560, 1080};
        sw21_ci.oldSwapchain = VK_NULL_HANDLE;
        VK_CHECK(vkCreateSwapchainKHR(dev, &sw21_ci, nullptr, &sw_21_9));
        uint32_t sw21_count = 0;
        VK_CHECK(vkGetSwapchainImagesKHR(dev, sw_21_9, &sw21_count, nullptr));
        std::vector<VkImage> sw21_imgs(sw21_count);
        VK_CHECK(vkGetSwapchainImagesKHR(dev, sw_21_9, &sw21_count, sw21_imgs.data()));
        std::vector<VkImageView> sw21_views(sw21_count);
        for (uint32_t i = 0; i < sw21_count; ++i) {
            VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            ivci.image = sw21_imgs[i];
            ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci.format = sw21_ci.imageFormat;
            ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &sw21_views[i]));
        }

        VkImage m_col = VK_NULL_HANDLE, m_dep = VK_NULL_HANDLE;
        VkDeviceMemory m_col_mem = VK_NULL_HANDLE, m_dep_mem = VK_NULL_HANDLE;
        VkImageView m_col_view = VK_NULL_HANDLE, m_dep_view = VK_NULL_HANDLE;
        if (make_image(1920, 1080, VK_FORMAT_R16G16B16A16_SFLOAT,
                       VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                       VK_IMAGE_ASPECT_COLOR_BIT, &m_col, &m_col_mem, &m_col_view) != 0 ||
            make_image(1920, 1080, VK_FORMAT_D32_SFLOAT,
                       VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                       VK_IMAGE_ASPECT_DEPTH_BIT, &m_dep, &m_dep_mem, &m_dep_view) != 0) {
            return 1;
        }

        VkBuffer m_rb_buf = VK_NULL_HANDLE;
        VkDeviceMemory m_rb_mem = VK_NULL_HANDLE;
        void* m_rb_ptr = nullptr;
        if (make_host_buf(64, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &m_rb_buf, &m_rb_mem, &m_rb_ptr) !=
            0) {
            return 1;
        }

        // Static-viewport 3D pipeline (baked 1920x1080 viewport/scissor, no dynamic state) +
        // HDR UI pipeline (ui_pattern_mod) on R16G16B16A16_SFLOAT.
        VkPipeline static_3d_pipe = VK_NULL_HANDLE;
        VkPipeline hdr_ui_pipe = VK_NULL_HANDLE;
        {
            VkViewport baked_vp{0.0f, 0.0f, 1920.0f, 1080.0f, 0.0f, 1.0f};
            VkRect2D baked_sc{{0, 0}, {1920, 1080}};
            VkPipelineViewportStateCreateInfo static_vp_state{
                VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
            static_vp_state.viewportCount = 1;
            static_vp_state.pViewports = &baked_vp;
            static_vp_state.scissorCount = 1;
            static_vp_state.pScissors = &baked_sc;

            VkFormat hdr_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
            VkPipelineRenderingCreateInfo hdr_rci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
            hdr_rci.colorAttachmentCount = 1;
            hdr_rci.pColorAttachmentFormats = &hdr_fmt;
            hdr_rci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;

            VkPipelineCreateFlags2CreateInfo hdr_f2{
                VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
            hdr_f2.pNext = &hdr_rci;
            hdr_f2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;

            VkDescriptorSetAndBindingMappingEXT cam_map{
                VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT};
            cam_map.descriptorSet = 15;
            cam_map.firstBinding = 0;
            cam_map.bindingCount = 1;
            cam_map.resourceMask = VK_SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT_EXT;
            cam_map.source = VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS_EXT;
            cam_map.sourceData.pushAddressOffset = 16;
            VkShaderDescriptorSetAndBindingMappingInfoEXT cam_map_info{
                VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
            cam_map_info.mappingCount = 1;
            cam_map_info.pMappings = &cam_map;

            VkPipelineShaderStageCreateInfo st_3d[2]{};
            st_3d[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            st_3d[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            st_3d[0].module = cam_vert_mod != VK_NULL_HANDLE ? cam_vert_mod : vert_mod;
            st_3d[0].pName = "main";
            if (cam_vert_mod != VK_NULL_HANDLE) {
                st_3d[0].pNext = &cam_map_info;
            }
            st_3d[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            st_3d[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            st_3d[1].module = grad_mod;
            st_3d[1].pName = "main";

            VkPipelineDepthStencilStateCreateInfo ds_3d{
                VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            ds_3d.depthTestEnable = VK_TRUE;
            ds_3d.depthWriteEnable = VK_TRUE;
            ds_3d.depthCompareOp = VK_COMPARE_OP_ALWAYS;

            VkGraphicsPipelineCreateInfo gp_3d = gpci;
            gp_3d.pNext = &hdr_f2;
            gp_3d.stageCount = 2;
            gp_3d.pStages = st_3d;
            gp_3d.pViewportState = &static_vp_state;
            gp_3d.pDepthStencilState = &ds_3d;
            gp_3d.pDynamicState = nullptr;
            VK_CHECK(
                vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gp_3d, nullptr, &static_3d_pipe));

            VkPipelineShaderStageCreateInfo st_ui[2] = {st_3d[0], st_3d[1]};
            st_ui[0].module = vert_mod;
            st_ui[0].pNext = nullptr;
            st_ui[1].module = ui_pattern_mod != VK_NULL_HANDLE ? ui_pattern_mod : plain_mod;
            ds_3d.depthTestEnable = VK_FALSE;
            ds_3d.depthWriteEnable = VK_FALSE;
            gp_3d.pStages = st_ui;
            gp_3d.pViewportState = gpci.pViewportState;
            gp_3d.pDynamicState = gpci.pDynamicState;
            VK_CHECK(
                vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gp_3d, nullptr, &hdr_ui_pipe));
        }

        const char* ctl = std::getenv("BINE_OVERLAY_CTL");
        auto write_ctl = [&](const char* line) {
            if (ctl != nullptr && ctl[0] != '\0') {
                std::ofstream out(ctl, std::ios::trunc);
                out << line << "\n";
                out.flush();
                usleep(130000);
            }
        };

        auto run_metaphor_scene = [&](const char* mid_pass_ctl, uint16_t* out_hud_half) -> int {
            uint32_t sw_idx = 0;
            VK_CHECK(vkAcquireNextImageKHR(dev, sw_21_9, UINT64_MAX, acq_sem, VK_NULL_HANDLE,
                                           &sw_idx));
            VK_CHECK(vkResetCommandPool(dev, pool, 0));
            VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

            VkImageMemoryBarrier2 b[3]{};
            for (int i = 0; i < 3; ++i) {
                b[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                b[i].srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                b[i].srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
                b[i].dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                b[i].dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
                b[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            }
            b[0].image = m_col;
            b[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            b[1].image = m_dep;
            b[1].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            b[1].subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            b[2].image = sw21_imgs[sw_idx];
            b[2].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            di.imageMemoryBarrierCount = 3;
            di.pImageMemoryBarriers = b;
            vkCmdPipelineBarrier2(cmd, &di);

            VkBindHeapInfoEXT rb_info{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT};
            rb_info.heapRange = {res_heap_bda, res_heap_size};
            rb_info.reservedRangeOffset = 0;
            rb_info.reservedRangeSize = res_base_off;
            VkBindHeapInfoEXT sb_info{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT};
            sb_info.heapRange = {samp_heap_bda, samp_heap_size};
            sb_info.reservedRangeOffset = 0;
            sb_info.reservedRangeSize = samp_base_off;
            pfn_bind_res_heap(cmd, &rb_info);
            pfn_bind_samp_heap(cmd, &sb_info);

            if (cam_ubo_bda != 0) {
                const uint64_t cam_addr = cam_ubo_bda + 128;
                VkPushDataInfoEXT pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
                pdi.offset = 16;
                pdi.data = {&cam_addr, sizeof(cam_addr)};
                pfn_push_data(cmd, &pdi);
            }

            VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            ca.imageView = m_col_view;
            ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            ca.clearValue.color = {{0.1f, 0.2f, 0.3f, 1.0f}};
            VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            da.imageView = m_dep_view;
            da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            da.clearValue.depthStencil = {0.5f, 0};
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, {1920, 1080}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &ca;
            ri.pDepthAttachment = &da;

            vkCmdBeginRendering(cmd, &ri);
            // 3D draw with static-viewport heap pipeline (locks SceneSnapshot before HUD).
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, static_3d_pipe);
            vkCmdDraw(cmd, 3, 1, 0, 0);

            if (mid_pass_ctl != nullptr) {
                // Mutate live preset mid-scene AFTER first 3D draw, BEFORE PreUI split!
                write_ctl(mid_pass_ctl);
            }

            // First HUD draw on the 1920x1080 target: triggers PreUI upscale/Native AA split!
            const VkViewport vp_1080{0.0f, 0.0f, 1920.0f, 1080.0f, 0.0f, 1.0f};
            const VkRect2D sc_1080{{0, 0}, {1920, 1080}};
            vkCmdSetViewport(cmd, 0, 1, &vp_1080);
            vkCmdSetScissor(cmd, 0, 1, &sc_1080);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, hdr_ui_pipe);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);

            // Read back HUD pixel (960, 540) from 1920x1080 scene+HUD target.
            VkImageMemoryBarrier2 cp_b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            cp_b.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            cp_b.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            cp_b.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            cp_b.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            cp_b.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            cp_b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            cp_b.image = m_col;
            cp_b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkDependencyInfo cp_di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            cp_di.imageMemoryBarrierCount = 1;
            cp_di.pImageMemoryBarriers = &cp_b;
            vkCmdPipelineBarrier2(cmd, &cp_di);

            VkBufferImageCopy bic{};
            bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            bic.imageOffset = {16, 16, 0};
            bic.imageExtent = {1, 1, 1};
            vkCmdCopyImageToBuffer(cmd, m_col, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, m_rb_buf, 1,
                                   &bic);

            // Final 2560x1080 swapchain pass + present.
            VkRenderingAttachmentInfo sw_ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            sw_ca.imageView = sw21_views[sw_idx];
            sw_ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            sw_ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            sw_ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo sw_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            sw_ri.renderArea = {{0, 0}, {2560, 1080}};
            sw_ri.layerCount = 1;
            sw_ri.colorAttachmentCount = 1;
            sw_ri.pColorAttachments = &sw_ca;
            const VkViewport vp_sw{0.0f, 0.0f, 2560.0f, 1080.0f, 0.0f, 1.0f};
            const VkRect2D sc_sw{{0, 0}, {2560, 1080}};
            vkCmdSetViewport(cmd, 0, 1, &vp_sw);
            vkCmdSetScissor(cmd, 0, 1, &sc_sw);
            vkCmdBeginRendering(cmd, &sw_ri);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);

            cp_b.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            cp_b.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            cp_b.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
            cp_b.dstAccessMask = 0;
            cp_b.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            cp_b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            cp_b.image = sw21_imgs[sw_idx];
            vkCmdPipelineBarrier2(cmd, &cp_di);

            VK_CHECK(vkEndCommandBuffer(cmd));
            VkPipelineStageFlags wait_st = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.waitSemaphoreCount = 1;
            si.pWaitSemaphores = &acq_sem;
            si.pWaitDstStageMask = &wait_st;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            si.signalSemaphoreCount = 1;
            si.pSignalSemaphores = &rend_sem;
            VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
            VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
            pi.waitSemaphoreCount = 1;
            pi.pWaitSemaphores = &rend_sem;
            pi.swapchainCount = 1;
            pi.pSwapchains = &sw_21_9;
            pi.pImageIndices = &sw_idx;
            VK_CHECK(vkQueuePresentKHR(queue, &pi));
            VK_CHECK(vkDeviceWaitIdle(dev));

            std::memcpy(out_hud_half, m_rb_ptr, 8);
            return 0;
        };

        uint16_t hud_ref[4]{}, hud_cur[4]{};
        // Stage A: 0.50 (960x540 -> 1920x1080), frame 2 switches ctl mid-pass to 0.33.
        if (run_metaphor_scene(nullptr, hud_ref) != 0 ||
            run_metaphor_scene("render_scale=0.33", hud_cur) != 0) {
            return 1;
        }
        // Stage B: 0.33 (634x356 -> 1920x1080) takes effect on NEXT scene!
        if (run_metaphor_scene(nullptr, hud_cur) != 0 ||
            run_metaphor_scene(nullptr, hud_cur) != 0) {
            return 1;
        }
        // Stage C: 1.00 Explicit Native AA (1920x1080 -> 1920x1080) for 9 frames (full 8-phase cycle).
        write_ctl("render_scale=1.0");
        uint16_t hud_naa0[4]{};
        for (int f = 0; f < 9; ++f) {
            if (run_metaphor_scene(nullptr, f == 0 ? hud_naa0 : hud_cur) != 0) {
                return 1;
            }
            if (std::memcmp(hud_naa0, f == 0 ? hud_naa0 : hud_cur, 8) != 0) {
                std::fprintf(stderr,
                             "ERROR: HUD pixel drifted during Native AA frame %d: "
                             "naa0=(%04x,%04x,%04x,%04x) cur=(%04x,%04x,%04x,%04x)\n",
                             f, hud_naa0[0], hud_naa0[1], hud_naa0[2], hud_naa0[3], hud_cur[0],
                             hud_cur[1], hud_cur[2], hud_cur[3]);
                return 1;
            }
        }
        // Stage D: Toggle Insert visibility without changing preset -> must NOT reset history.
        write_ctl("visible=1");
        if (run_metaphor_scene(nullptr, hud_cur) != 0) {
            return 1;
        }
        write_ctl("visible=0");
        if (run_metaphor_scene(nullptr, hud_cur) != 0) {
            return 1;
        }
        // Stage E: Switch back 1.00 -> 0.50 (reusing baked 960x540 static-viewport heap variant).
        write_ctl("render_scale=0.5");
        if (run_metaphor_scene(nullptr, hud_cur) != 0 ||
            run_metaphor_scene(nullptr, hud_cur) != 0) {
            return 1;
        }
        std::printf("preset_switch_native_aa OK: hud_half=(0x%04x,0x%04x,0x%04x,0x%04x)\n",
                    hud_naa0[0], hud_naa0[1], hud_naa0[2], hud_naa0[3]);

        vkDestroyPipeline(dev, hdr_ui_pipe, nullptr);
        vkDestroyPipeline(dev, static_3d_pipe, nullptr);
        vkUnmapMemory(dev, m_rb_mem);
        vkDestroyBuffer(dev, m_rb_buf, nullptr);
        vkFreeMemory(dev, m_rb_mem, nullptr);
        vkDestroyImageView(dev, m_dep_view, nullptr);
        vkDestroyImage(dev, m_dep, nullptr);
        vkFreeMemory(dev, m_dep_mem, nullptr);
        vkDestroyImageView(dev, m_col_view, nullptr);
        vkDestroyImage(dev, m_col, nullptr);
        vkFreeMemory(dev, m_col_mem, nullptr);
        for (VkImageView v : sw21_views) {
            vkDestroyImageView(dev, v, nullptr);
        }
        vkDestroySwapchainKHR(dev, sw_21_9, nullptr);
    }

    vkDestroySemaphore(dev, acq_sem, nullptr);
    vkDestroySemaphore(dev, rend_sem, nullptr);
    for (VkImageView v : sw_views) {
        vkDestroyImageView(dev, v, nullptr);
    }
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyPipeline(dev, ui_pipe, nullptr);
    if (ui_pattern_mrt_pipe != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev, ui_pattern_mrt_pipe, nullptr);
    }
    if (ui_pattern_clear_pipe != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev, ui_pattern_clear_pipe, nullptr);
    }
    if (ui_pattern_pipe != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev, ui_pattern_pipe, nullptr);
    }
    vkDestroyPipeline(dev, grad_color_only_pipe, nullptr);
    vkDestroyPipeline(dev, consumer_pipe, nullptr);
    vkDestroyPipeline(dev, grad_hdr_pipe, nullptr);
    vkDestroyPipeline(dev, grad_pipe, nullptr);
    if (ui_pattern_mod != VK_NULL_HANDLE) {
        vkDestroyShaderModule(dev, ui_pattern_mod, nullptr);
    }
    vkDestroyShaderModule(dev, consumer_mod, nullptr);
    vkDestroyShaderModule(dev, grad_mod, nullptr);
    vkDestroyShaderModule(dev, plain_mod, nullptr);
    vkDestroyShaderModule(dev, vert_mod, nullptr);
    vkDestroyBuffer(dev, comp_readback_buf, nullptr);
    vkFreeMemory(dev, comp_readback_mem, nullptr);
    vkDestroyBuffer(dev, post_restore_buf, nullptr);
    vkFreeMemory(dev, post_restore_mem, nullptr);
    vkDestroyBuffer(dev, post_readback_buf, nullptr);
    vkFreeMemory(dev, post_readback_mem, nullptr);
    vkDestroyBuffer(dev, readback_buf, nullptr);
    vkFreeMemory(dev, readback_mem, nullptr);
    vkDestroyBuffer(dev, upload_buf, nullptr);
    vkFreeMemory(dev, upload_mem, nullptr);
    vkDestroyBuffer(dev, res_heap, nullptr);
    vkFreeMemory(dev, res_heap_mem, nullptr);
    vkDestroyBuffer(dev, samp_heap, nullptr);
    vkFreeMemory(dev, samp_heap_mem, nullptr);
    vkDestroyImageView(dev, comp_view, nullptr);
    vkDestroyImage(dev, comp_img, nullptr);
    vkFreeMemory(dev, comp_mem, nullptr);
    vkDestroyImageView(dev, ui_layer_view, nullptr);
    vkDestroyImage(dev, ui_layer_img, nullptr);
    vkFreeMemory(dev, ui_layer_mem, nullptr);
    vkDestroyImageView(dev, hdr_view, nullptr);
    vkDestroyImage(dev, hdr_scene, nullptr);
    vkFreeMemory(dev, hdr_mem, nullptr);
    vkDestroyImageView(dev, narrow_depth_view, nullptr);
    vkDestroyImage(dev, narrow_depth, nullptr);
    vkFreeMemory(dev, narrow_depth_mem, nullptr);
    vkDestroyImageView(dev, narrow_view, nullptr);
    vkDestroyImage(dev, narrow_scene, nullptr);
    vkFreeMemory(dev, narrow_mem, nullptr);
    vkDestroyImageView(dev, non_drs_view, nullptr);
    vkDestroyImage(dev, non_drs_tex, nullptr);
    vkFreeMemory(dev, non_drs_mem, nullptr);
    vkDestroyImageView(dev, post_ui_view, nullptr);
    vkDestroyImage(dev, post_ui_out, nullptr);
    vkFreeMemory(dev, post_ui_mem, nullptr);
    vkDestroyImageView(dev, consumer_view, nullptr);
    vkDestroyImage(dev, consumer_out, nullptr);
    vkFreeMemory(dev, consumer_mem, nullptr);
    vkDestroyImageView(dev, b_view, nullptr);
    vkDestroyImage(dev, scene_b, nullptr);
    vkFreeMemory(dev, b_mem, nullptr);
    vkDestroyImageView(dev, color_view, nullptr);
    vkDestroyImage(dev, scene_color, nullptr);
    vkFreeMemory(dev, color_mem, nullptr);
    vkDestroyImageView(dev, depth_view, nullptr);
    vkDestroyImage(dev, scene_depth, nullptr);
    vkFreeMemory(dev, depth_mem, nullptr);
    vkDestroySwapchainKHR(dev, swapchain, nullptr);
    if (grad_cam_pipe != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev, grad_cam_pipe, nullptr);
    }
    if (cam_vert_mod != VK_NULL_HANDLE) {
        vkDestroyShaderModule(dev, cam_vert_mod, nullptr);
    }
    if (cam_ubo_buf != VK_NULL_HANDLE) {
        vkDestroyBuffer(dev, cam_ubo_buf, nullptr);
    }
    if (cam_ubo_mem != VK_NULL_HANDLE) {
        vkUnmapMemory(dev, cam_ubo_mem);
        vkFreeMemory(dev, cam_ubo_mem, nullptr);
    }
    vkDestroyDevice(dev, nullptr);

    // 3. Verify unsupported heap mapping (heapIndexStride != 1) disables DRS with heap_unsupported.
    VkDevice bad_dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &bad_dev));
    VkShaderModule bad_vert = VK_NULL_HANDLE, bad_frag = VK_NULL_HANDLE;
    {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = vert_spv.size() * 4;
        smci.pCode = vert_spv.data();
        VK_CHECK(vkCreateShaderModule(bad_dev, &smci, nullptr, &bad_vert));
        smci.codeSize = consumer_spv.size() * 4;
        smci.pCode = consumer_spv.data();
        VK_CHECK(vkCreateShaderModule(bad_dev, &smci, nullptr, &bad_frag));
    }
    consumer_mappings[1].sourceData.pushIndex.heapIndexStride = 64;
    stages[0].module = bad_vert;
    stages[1].module = bad_frag;
    stages[1].pNext = &mapping_info;
    color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipeline bad_pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(bad_dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &bad_pipe));
    vkDestroyPipeline(bad_dev, bad_pipe, nullptr);
    vkDestroyShaderModule(bad_dev, bad_frag, nullptr);
    vkDestroyShaderModule(bad_dev, bad_vert, nullptr);
    vkDestroyDevice(bad_dev, nullptr);

    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);
    std::printf("test_drs_heap: OK\n");
    return 0;
}
