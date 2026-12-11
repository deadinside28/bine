// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// End-to-end test for stage 6b projection-matrix jitter (`jitter_mode=projection`) in
// VK_EXT_descriptor_heap mode:
//   - Scene pass with per-draw row-major MVP (s2:b0) via HEAP_WITH_PUSH_INDEX
//   - Full-screen DRS pass reconstructing view-space X/Y using shared row-major P (s2:b3)
//   - Verifies (a) geometry shift matches jitter_mode=viewport, (b) full-screen reconstruction
//     stays consistent, (c) each UBO slice is patched once per frame (and V/invP untouched),
//     (d) runtime jitter_off leaves memory untouched, and (e) --bench measures 1600-draw CPU cost.

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define VK_CHECK(call)                                                                     \
    do {                                                                                   \
        VkResult r_ = (call);                                                              \
        if (r_ != VK_SUCCESS) {                                                            \
            std::fprintf(stderr, "VK_CHECK failed at %s:%d: %d\n", __FILE__, __LINE__, r_); \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

namespace {

std::vector<uint32_t> ReadSpv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "failed to open %s\n", path);
        std::exit(1);
    }
    const size_t sz = static_cast<size_t>(f.tellg());
    std::vector<uint32_t> words(sz / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(sz));
    return words;
}

uint32_t FindMemType(const VkPhysicalDeviceMemoryProperties& props, uint32_t type_bits,
                     VkMemoryPropertyFlags req, VkMemoryPropertyFlags pref = 0) {
    if (pref != 0) {
        for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) != 0 &&
                (props.memoryTypes[i].propertyFlags & (req | pref)) == (req | pref)) {
                return i;
            }
        }
    }
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0 &&
            (props.memoryTypes[i].propertyFlags & req) == req) {
            return i;
        }
    }
    std::fprintf(stderr, "no matching memory type\n");
    std::exit(1);
}

struct alignas(16) SharedCamUbo {
    float screen_vec[4]; // +0x0000
    float v0[16];        // +0x0010 row V
    float v1[16];        // +0x0050 row V
    float p[16];         // +0x0090 row P
    float inv_p[16];     // +0x00d0 row invP
    float pad[4];        // +0x0110 (total 288 bytes)
};
static_assert(sizeof(SharedCamUbo) == 288);

struct alignas(16) ObjectUbo {
    float v[16];       // +0x0000 row V
    float curr_vp[16]; // +0x0040 row VP
    float prev_vp[16]; // +0x0080 row VP
    float pad[16];     // +0x00c0 (total 256 bytes)
};
static_assert(sizeof(ObjectUbo) == 256);

void FillIdentity(float m[16]) {
    std::memset(m, 0, 64);
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

// Orthonormal rotation + translation (row-major).
void FillTestView(float m[16], float tx) {
    FillIdentity(m);
    const float c = 0.8f;
    const float s = 0.6f;
    m[0] = c;
    m[2] = -s;
    m[8] = s;
    m[10] = c;
    m[12] = tx;
    m[13] = 0.5f;
    m[14] = 2.0f;
}

// Row-major perspective projection: clip = pos * P.
// row2 = (0, 0, 0, 1), row3 = (0, 0, 0.1, 0) -> clip.w = view.z.
void FillTestProj(float p[16], float inv_p[16]) {
    std::memset(p, 0, 64);
    p[0 * 4 + 0] = 1.5f;
    p[1 * 4 + 1] = 2.0f;
    p[2 * 4 + 3] = 1.0f;
    p[3 * 4 + 2] = 0.1f;

    std::memset(inv_p, 0, 64);
    inv_p[0 * 4 + 0] = 1.0f / 1.5f;
    inv_p[1 * 4 + 1] = 1.0f / 2.0f;
    inv_p[2 * 4 + 3] = 10.0f;
    inv_p[3 * 4 + 2] = 1.0f;
}

// Row-major MVP: clip = pos * MVP (identity world * VP).
// Set col 3 = (0, 0, 1, 2) so clip.w = z + 2, and upper-left = diag(1.5, 2.0, 0.0).
void FillTestVp(float vp[16]) {
    std::memset(vp, 0, 64);
    vp[0 * 4 + 0] = 1.5f;
    vp[1 * 4 + 1] = 2.0f;
    vp[2 * 4 + 3] = 1.0f;
    vp[3 * 4 + 2] = 0.1f;
    vp[3 * 4 + 3] = 2.0f;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr,
                     "usage: %s scene.vert.spv scene.frag.spv fs_recon.vert.spv fs_recon.frag.spv "
                     "[--bench] [--skip-mem-check] [--frames N]\n",
                     argv[0]);
        return 1;
    }
    const std::vector<uint32_t> scene_vs_code = ReadSpv(argv[1]);
    const std::vector<uint32_t> scene_fs_code = ReadSpv(argv[2]);
    const std::vector<uint32_t> fs_vs_code = ReadSpv(argv[3]);
    const std::vector<uint32_t> fs_fs_code = ReadSpv(argv[4]);

    bool bench_mode = false;
    bool skip_mem_check = false;
    bool vary_obj = false;
    bool transposed_pinvp = false;
    bool split_cb_cam = false;
    bool y_flip_transitions = false;
    bool scene_only = false;
    bool fs_depth_test = false;
    bool fs_depth_att_matrix = false;
    uint32_t frame_count = 3;
    for (int i = 5; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            bench_mode = true;
            frame_count = 130;
        } else if (std::strcmp(argv[i], "--skip-mem-check") == 0) {
            skip_mem_check = true;
        } else if (std::strcmp(argv[i], "--scene-only") == 0) {
            scene_only = true;
        } else if (std::strcmp(argv[i], "--fs-depth-test") == 0) {
            fs_depth_test = true;
        } else if (std::strcmp(argv[i], "--fs-depth-att-matrix") == 0) {
            fs_depth_att_matrix = true;
        } else if (std::strcmp(argv[i], "--vary-obj") == 0) {
            vary_obj = true;
        } else if (std::strcmp(argv[i], "--transposed-pinvp") == 0) {
            transposed_pinvp = true;
        } else if (std::strcmp(argv[i], "--split-cb-cam") == 0) {
            split_cb_cam = true;
        } else if (std::strcmp(argv[i], "--y-flip-transitions") == 0) {
            y_flip_transitions = true;
        } else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            frame_count = static_cast<uint32_t>(std::atoi(argv[++i]));
        }
    }

    VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app_info.pApplicationName = "test_drs_proj_jitter";
    app_info.apiVersion = VK_API_VERSION_1_3;

    const char* inst_exts[] = {VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,
                               VK_KHR_SURFACE_EXTENSION_NAME,
                               VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app_info;
    ici.enabledExtensionCount = 3;
    ici.ppEnabledExtensionNames = inst_exts;

    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

    auto pfn_create_headless = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(
        vkGetInstanceProcAddr(inst, "vkCreateHeadlessSurfaceEXT"));
    VkHeadlessSurfaceCreateInfoEXT surf_ci{VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT};
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VK_CHECK(pfn_create_headless(inst, &surf_ci, nullptr, &surface));

    uint32_t phys_count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &phys_count, nullptr));
    std::vector<VkPhysicalDevice> phys_list(phys_count);
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &phys_count, phys_list.data()));

    VkPhysicalDevice phys = VK_NULL_HANDLE;
    uint32_t qf_idx = 0;
    for (VkPhysicalDevice p : phys_list) {
        uint32_t ext_count = 0;
        vkEnumerateDeviceExtensionProperties(p, nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> exts(ext_count);
        vkEnumerateDeviceExtensionProperties(p, nullptr, &ext_count, exts.data());
        bool has_heap = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME) == 0) {
                has_heap = true;
                break;
            }
        }
        if (!has_heap) {
            continue;
        }
        uint32_t q_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(p, &q_count, nullptr);
        std::vector<VkQueueFamilyProperties> qprops(q_count);
        vkGetPhysicalDeviceQueueFamilyProperties(p, &q_count, qprops.data());
        for (uint32_t q = 0; q < q_count; ++q) {
            if ((qprops[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0) {
                phys = p;
                qf_idx = q;
                break;
            }
        }
        if (phys != VK_NULL_HANDLE) {
            break;
        }
    }
    if (phys == VK_NULL_HANDLE) {
        std::fprintf(stderr, "No VK_EXT_descriptor_heap graphics device\n");
        vkDestroyInstance(inst, nullptr);
        return 77;
    }

    VkPhysicalDeviceDescriptorHeapPropertiesEXT heap_props{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &heap_props;
    vkGetPhysicalDeviceProperties2(phys, &props2);

    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

    const float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf_idx;
    qci.queueCount = 1;
    qci.pQueuePriorities = &q_prio;

    VkPhysicalDeviceDescriptorHeapFeaturesEXT heap_feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT};
    heap_feat.descriptorHeap = VK_TRUE;

    VkPhysicalDeviceBufferDeviceAddressFeatures bda_feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
    bda_feat.pNext = &heap_feat;
    bda_feat.bufferDeviceAddress = VK_TRUE;

    VkPhysicalDeviceDynamicRenderingFeatures dyn_feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES};
    dyn_feat.pNext = &bda_feat;
    dyn_feat.dynamicRendering = VK_TRUE;

    VkPhysicalDeviceSynchronization2Features sync2_feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES};
    sync2_feat.pNext = &dyn_feat;
    sync2_feat.synchronization2 = VK_TRUE;

    VkPhysicalDeviceFeatures enabled_feats{};
    enabled_feats.shaderInt64 = VK_TRUE;

    const char* dev_exts[] = {VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME,
                            VK_KHR_MAINTENANCE_5_EXTENSION_NAME,
                            VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &sync2_feat;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.pEnabledFeatures = &enabled_feats;
    dci.enabledExtensionCount = 3;
    dci.ppEnabledExtensionNames = dev_exts;

    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qf_idx, 0, &queue);

    VkSurfaceCapabilitiesKHR surf_caps{};
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surface, &surf_caps));
    VkSwapchainCreateInfoKHR sw_ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sw_ci.surface = surface;
    sw_ci.minImageCount = std::max(2u, surf_caps.minImageCount);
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
    uint32_t sw_count = 0;
    VK_CHECK(vkGetSwapchainImagesKHR(dev, swapchain, &sw_count, nullptr));
    std::vector<VkImage> sw_imgs(sw_count);
    VK_CHECK(vkGetSwapchainImagesKHR(dev, swapchain, &sw_count, sw_imgs.data()));
    std::vector<VkImageView> sw_views(sw_count);
    for (uint32_t i = 0; i < sw_count; ++i) {
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = sw_imgs[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = VK_FORMAT_B8G8R8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &sw_views[i]));
    }

    auto pfn_get_desc_size = reinterpret_cast<PFN_vkGetPhysicalDeviceDescriptorSizeEXT>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceDescriptorSizeEXT"));
    auto pfn_write_res = reinterpret_cast<PFN_vkWriteResourceDescriptorsEXT>(
        vkGetDeviceProcAddr(dev, "vkWriteResourceDescriptorsEXT"));
    auto pfn_bind_res_heap = reinterpret_cast<PFN_vkCmdBindResourceHeapEXT>(
        vkGetDeviceProcAddr(dev, "vkCmdBindResourceHeapEXT"));
    auto pfn_push_data = reinterpret_cast<PFN_vkCmdPushDataEXT>(
        vkGetDeviceProcAddr(dev, "vkCmdPushDataEXT"));

    const VkDeviceSize ubo_desc_size =
        pfn_get_desc_size(phys, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    const VkDeviceSize img_desc_size =
        pfn_get_desc_size(phys, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
    const VkDeviceSize smp_desc_size = pfn_get_desc_size(phys, VK_DESCRIPTOR_TYPE_SAMPLER);
    (void)smp_desc_size;

    const uint32_t draws_per_frame = bench_mode ? 1600u : 2u;
    const uint32_t total_obj_slices = draws_per_frame;
    const VkDeviceSize ubo_stride = 256;
    const VkDeviceSize cam_stride = 512;
    const VkDeviceSize ubo_buf_size = total_obj_slices * ubo_stride + cam_stride;

    VkBuffer ubo_buf = VK_NULL_HANDLE;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = ubo_buf_size;
    bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &ubo_buf));
    VkMemoryRequirements ubo_req{};
    vkGetBufferMemoryRequirements(dev, ubo_buf, &ubo_req);
    VkMemoryAllocateFlagsInfo alloc_flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    alloc_flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.pNext = &alloc_flags;
    mai.allocationSize = ubo_req.size;
    mai.memoryTypeIndex = FindMemType(
        mem_props, ubo_req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    VkDeviceMemory ubo_mem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &ubo_mem));
    VK_CHECK(vkBindBufferMemory(dev, ubo_buf, ubo_mem, 0));
    void* ubo_ptr = nullptr;
    VK_CHECK(vkMapMemory(dev, ubo_mem, 0, VK_WHOLE_SIZE, 0, &ubo_ptr));
    VkBufferDeviceAddressInfo bda_info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bda_info.buffer = ubo_buf;
    const VkDeviceAddress ubo_bda = vkGetBufferDeviceAddress(dev, &bda_info);

    // Resource heap buffer: reserved + descriptors for 1600 obj UBOs + 1 cam UBO + 1 sampled image.
    const VkDeviceSize heap_align =
        std::max<VkDeviceSize>(64, heap_props.resourceHeapAlignment);
    const VkDeviceSize res_base_off =
        ((heap_props.minResourceHeapReservedRange + heap_align - 1) / heap_align) * heap_align;
    const VkDeviceSize desc_stride =
        std::max<VkDeviceSize>(ubo_desc_size, img_desc_size);
    const uint32_t total_descs = total_obj_slices + 4;
    const VkDeviceSize heap_size = res_base_off + total_descs * desc_stride + 4096;

    VkBuffer heap_buf = VK_NULL_HANDLE;
    bci.size = heap_size;
    bci.usage = VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &heap_buf));
    VkMemoryRequirements heap_req{};
    vkGetBufferMemoryRequirements(dev, heap_buf, &heap_req);
    mai.allocationSize = heap_req.size;
    mai.memoryTypeIndex = FindMemType(
        mem_props, heap_req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    VkDeviceMemory heap_mem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &heap_mem));
    VK_CHECK(vkBindBufferMemory(dev, heap_buf, heap_mem, 0));
    void* heap_ptr = nullptr;
    VK_CHECK(vkMapMemory(dev, heap_mem, 0, VK_WHOLE_SIZE, 0, &heap_ptr));
    bda_info.buffer = heap_buf;
    const VkDeviceAddress heap_bda = vkGetBufferDeviceAddress(dev, &bda_info);

    // Write UBO descriptors via vkWriteResourceDescriptorsEXT and copy into heap.
    for (uint32_t i = 0; i < total_obj_slices; ++i) {
        std::vector<uint8_t> staging(ubo_desc_size, 0);
        VkDeviceAddressRangeEXT ar{ubo_bda + i * ubo_stride, sizeof(ObjectUbo)};
        VkResourceDescriptorInfoEXT rdi{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
        rdi.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        rdi.data.pAddressRange = &ar;
        VkHostAddressRangeEXT har{staging.data(), staging.size()};
        VK_CHECK(pfn_write_res(dev, 1, &rdi, &har));
        std::memcpy(static_cast<uint8_t*>(heap_ptr) + res_base_off + i * desc_stride,
                    staging.data(), staging.size());
    }
    const uint32_t cam_desc_idx = total_obj_slices;
    {
        std::vector<uint8_t> staging(ubo_desc_size, 0);
        VkDeviceAddressRangeEXT ar{ubo_bda + total_obj_slices * ubo_stride, sizeof(SharedCamUbo)};
        VkResourceDescriptorInfoEXT rdi{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
        rdi.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        rdi.data.pAddressRange = &ar;
        VkHostAddressRangeEXT har{staging.data(), staging.size()};
        VK_CHECK(pfn_write_res(dev, 1, &rdi, &har));
        std::memcpy(static_cast<uint8_t*>(heap_ptr) + res_base_off + cam_desc_idx * desc_stride,
                    staging.data(), staging.size());
    }

    // Create scene color, scene depth, recon color, and swapchain-like UI target (1280x720).
    const uint32_t W = 1280, H = 720;
    auto make_img = [&](VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect,
                        VkImage& img, VkDeviceMemory& mem, VkImageView& view) {
        VkImageCreateInfo ici_img{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici_img.imageType = VK_IMAGE_TYPE_2D;
        ici_img.format = fmt;
        ici_img.extent = {W, H, 1};
        ici_img.mipLevels = 1;
        ici_img.arrayLayers = 1;
        ici_img.samples = VK_SAMPLE_COUNT_1_BIT;
        ici_img.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici_img.usage = usage;
        VK_CHECK(vkCreateImage(dev, &ici_img, nullptr, &img));
        VkMemoryRequirements ir{};
        vkGetImageMemoryRequirements(dev, img, &ir);
        VkMemoryAllocateInfo imai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        imai.allocationSize = ir.size;
        imai.memoryTypeIndex = FindMemType(mem_props, ir.memoryTypeBits,
                                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(dev, &imai, nullptr, &mem));
        VK_CHECK(vkBindImageMemory(dev, img, mem, 0));
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = img;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = fmt;
        ivci.subresourceRange = {aspect, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &view));
        return 0;
    };

    VkImage scene_col = VK_NULL_HANDLE, scene_dep = VK_NULL_HANDLE, recon_col = VK_NULL_HANDLE;
    VkDeviceMemory scene_col_mem = VK_NULL_HANDLE, scene_dep_mem = VK_NULL_HANDLE,
                   recon_col_mem = VK_NULL_HANDLE;
    VkImageView scene_col_view = VK_NULL_HANDLE, scene_dep_view = VK_NULL_HANDLE,
                recon_col_view = VK_NULL_HANDLE;
    if (make_img(VK_FORMAT_R16G16B16A16_SFLOAT,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 VK_IMAGE_ASPECT_COLOR_BIT, scene_col, scene_col_mem, scene_col_view) != 0 ||
        make_img(VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                 VK_IMAGE_ASPECT_DEPTH_BIT, scene_dep, scene_dep_mem, scene_dep_view) != 0 ||
        make_img(VK_FORMAT_R16G16B16A16_SFLOAT,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 VK_IMAGE_ASPECT_COLOR_BIT, recon_col, recon_col_mem, recon_col_view) != 0) {
        return 1;
    }

    // Readback buffer for scene_col + recon_col (W * H * 8 bytes each).
    const VkDeviceSize rb_plane = static_cast<VkDeviceSize>(W) * H * 8;
    VkBuffer rb_buf = VK_NULL_HANDLE;
    bci.size = rb_plane * 2;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &rb_buf));
    VkMemoryRequirements rb_req{};
    vkGetBufferMemoryRequirements(dev, rb_buf, &rb_req);
    mai.pNext = nullptr;
    mai.allocationSize = rb_req.size;
    mai.memoryTypeIndex = FindMemType(
        mem_props, rb_req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &rb_mem));
    VK_CHECK(vkBindBufferMemory(dev, rb_buf, rb_mem, 0));
    void* rb_ptr = nullptr;
    VK_CHECK(vkMapMemory(dev, rb_mem, 0, VK_WHOLE_SIZE, 0, &rb_ptr));

    auto make_mod = [&](const std::vector<uint32_t>& code) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = code.size() * 4;
        smci.pCode = code.data();
        VkShaderModule m = VK_NULL_HANDLE;
        vkCreateShaderModule(dev, &smci, nullptr, &m);
        return m;
    };
    VkShaderModule scene_vs = make_mod(scene_vs_code);
    VkShaderModule scene_fs = make_mod(scene_fs_code);
    VkShaderModule fs_vs = make_mod(fs_vs_code);
    VkShaderModule fs_fs = make_mod(fs_fs_code);

    // Mappings: s2:b0 at pushOffset=0, s2:b3 at pushOffset=4.
    VkDescriptorSetAndBindingMappingEXT mappings[2]{};
    mappings[0].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
    mappings[0].descriptorSet = 2;
    mappings[0].firstBinding = 0;
    mappings[0].bindingCount = 1;
    mappings[0].resourceMask = VK_SPIRV_RESOURCE_TYPE_ALL_EXT;
    mappings[0].source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT;
    mappings[0].sourceData.pushIndex.heapOffset = 0;
    mappings[0].sourceData.pushIndex.pushOffset = 0;
    mappings[0].sourceData.pushIndex.heapIndexStride = 1;
    mappings[0].sourceData.pushIndex.heapArrayStride = static_cast<uint32_t>(desc_stride);

    mappings[1].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
    mappings[1].descriptorSet = 2;
    mappings[1].firstBinding = 3;
    mappings[1].bindingCount = 1;
    mappings[1].resourceMask = VK_SPIRV_RESOURCE_TYPE_ALL_EXT;
    mappings[1].source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT;
    mappings[1].sourceData.pushIndex.heapOffset = 0;
    mappings[1].sourceData.pushIndex.pushOffset = 4;
    mappings[1].sourceData.pushIndex.heapIndexStride = 1;
    mappings[1].sourceData.pushIndex.heapArrayStride = static_cast<uint32_t>(desc_stride);

    VkShaderDescriptorSetAndBindingMappingInfoEXT map_info{
        VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
    map_info.mappingCount = 2;
    map_info.pMappings = mappings;

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pipe_layout));

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].pNext = &map_info;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = scene_vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].pNext = &map_info;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = scene_fs;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp_state{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp_state.viewportCount = 1;
    vp_state.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds_state{
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds_state.depthTestEnable = VK_TRUE;
    ds_state.depthWriteEnable = VK_TRUE;
    ds_state.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    VkPipelineColorBlendAttachmentState cb_att{};
    cb_att.colorWriteMask = 0xFu;
    VkPipelineColorBlendStateCreateInfo cb{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cb_att;
    VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dyn_states;

    VkFormat col_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    VkPipelineRenderingCreateInfo prci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    prci.colorAttachmentCount = 1;
    prci.pColorAttachmentFormats = &col_fmt;
    prci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;

    VkPipelineCreateFlags2CreateInfo flags2{
        VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
    flags2.pNext = &prci;
    flags2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;

    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gpci.pNext = &flags2;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp_state;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pDepthStencilState = &ds_state;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = VK_NULL_HANDLE;

    VkPipeline scene_pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &scene_pipe));

    // Full-screen reconstruction pipeline (depthTestEnable = VK_FALSE, or VK_TRUE with ALWAYS for
    // --fs-depth-test regression).
    stages[0].module = fs_vs;
    stages[1].module = fs_fs;
    ds_state.depthTestEnable = (fs_depth_test || fs_depth_att_matrix) ? VK_TRUE : VK_FALSE;
    ds_state.depthWriteEnable = VK_FALSE;
    ds_state.depthCompareOp =
        fs_depth_att_matrix ? VK_COMPARE_OP_NOT_EQUAL : VK_COMPARE_OP_ALWAYS;
    prci.depthAttachmentFormat =
        fs_depth_att_matrix ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_UNDEFINED;
    VkPipeline fs_pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &fs_pipe));

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = qf_idx;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &pool));
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBuffer cmd2 = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd2));

    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence));
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore img_avail = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSemaphore(dev, &sci, nullptr, &img_avail));
    std::vector<VkSemaphore> render_done(sw_count, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < sw_count; ++i) {
        VK_CHECK(vkCreateSemaphore(dev, &sci, nullptr, &render_done[i]));
    }

    auto t_start = std::chrono::steady_clock::now();
    for (uint32_t frame = 0; frame < frame_count; ++frame) {
        uint32_t img_idx = 0;
        VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, img_avail, VK_NULL_HANDLE,
                                       &img_idx));
        // Populate UBOs fresh every frame (unpatched).
        for (uint32_t i = 0; i < total_obj_slices; ++i) {
            auto* obj = reinterpret_cast<ObjectUbo*>(static_cast<uint8_t*>(ubo_ptr) +
                                                     i * ubo_stride);
            std::memset(obj, 0, sizeof(*obj));
            const float frame_shift = vary_obj ? static_cast<float>(frame + 1) * 5.0f : 0.0f;
            FillTestView(obj->v, 10.0f + static_cast<float>(i) + frame_shift);
            FillTestVp(obj->curr_vp);
            obj->curr_vp[12] += frame_shift;
            FillTestVp(obj->prev_vp);
        }
        auto* cam = reinterpret_cast<SharedCamUbo*>(static_cast<uint8_t*>(ubo_ptr) +
                                                    total_obj_slices * ubo_stride);
        std::memset(cam, 0, sizeof(*cam));
        cam->screen_vec[0] = static_cast<float>(W);
        cam->screen_vec[1] = static_cast<float>(H);
        cam->screen_vec[2] = 1.0f / static_cast<float>(W);
        cam->screen_vec[3] = 1.0f / static_cast<float>(H);
        FillTestView(cam->v0, split_cb_cam ? (1.0f + static_cast<float>(frame) * 5.0f) : 1.0f);
        FillTestView(cam->v1, -1.0f);
        if (transposed_pinvp) {
            std::memset(cam->p, 0, 64);
            cam->p[0] = 1.5f;
            cam->p[5] = 2.0f;
            cam->p[10] = -1.00005f;
            cam->p[11] = -20.0005f;
            cam->p[14] = -1.0f;

            std::memset(cam->inv_p, 0, 64);
            cam->inv_p[0] = 1.0f / 1.5f;
            cam->inv_p[5] = 0.5f;
            cam->inv_p[11] = -1.0f;
            cam->inv_p[14] = -1.0f / 20.0005f;
            cam->inv_p[15] = 1.00005f / 20.0005f;
        } else {
            FillTestProj(cam->p, cam->inv_p);
        }

        VK_CHECK(vkResetCommandBuffer(cmd, 0));
        if (split_cb_cam) {
            VK_CHECK(vkResetCommandBuffer(cmd2, 0));
        }
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

        VkBindHeapInfoEXT bind_heap{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT};
        bind_heap.heapRange = {heap_bda, heap_size};
        bind_heap.reservedRangeOffset = 0;
        bind_heap.reservedRangeSize = res_base_off;
        pfn_bind_res_heap(cmd, &bind_heap);

        auto transition_cb = [&](VkCommandBuffer cb, VkImage img, VkImageLayout old_l,
                                 VkImageLayout new_l, VkImageAspectFlags aspect) {
            VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
            b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
            b.oldLayout = old_l;
            b.newLayout = new_l;
            b.image = img;
            b.subresourceRange = {aspect, 0, 1, 0, 1};
            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            di.imageMemoryBarrierCount = 1;
            di.pImageMemoryBarriers = &b;
            vkCmdPipelineBarrier2(cb, &di);
        };
        auto transition = [&](VkImage img, VkImageLayout old_l, VkImageLayout new_l,
                              VkImageAspectFlags aspect) {
            transition_cb(cmd, img, old_l, new_l, aspect);
        };

        transition(scene_col, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                   VK_IMAGE_ASPECT_COLOR_BIT);
        transition(scene_dep, VK_IMAGE_LAYOUT_UNDEFINED,
                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);
        transition(recon_col, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                   VK_IMAGE_ASPECT_COLOR_BIT);

        const uint32_t cam_push =
            static_cast<uint32_t>(res_base_off + cam_desc_idx * desc_stride);
        VkPushDataInfoEXT cam_pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
        cam_pdi.offset = 4;
        cam_pdi.data = {&cam_push, sizeof(cam_push)};
        pfn_push_data(cmd, &cam_pdi);

        // Pass 1: DRS 3D scene pass.
        VkRenderingAttachmentInfo col_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        col_att.imageView = scene_col_view;
        col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        col_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingAttachmentInfo dep_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        dep_att.imageView = scene_dep_view;
        dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {W, H}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &col_att;
        ri.pDepthAttachment = &dep_att;

        vkCmdBeginRendering(cmd, &ri);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pipe);
        VkViewport vp{0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {W, H}};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        for (uint32_t d = 0; d < draws_per_frame; ++d) {
            const uint32_t obj_push = static_cast<uint32_t>(res_base_off + d * desc_stride);
            VkPushDataInfoEXT obj_pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
            obj_pdi.offset = 0;
            obj_pdi.data = {&obj_push, sizeof(obj_push)};
            pfn_push_data(cmd, &obj_pdi);
            vkCmdDraw(cmd, 3, 1, 0, 0);
        }
        // Extra draw reusing slice 0 to verify dedupe (never patched twice).
        if (!bench_mode) {
            const uint32_t obj_push = static_cast<uint32_t>(res_base_off);
            VkPushDataInfoEXT obj_pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
            obj_pdi.offset = 0;
            obj_pdi.data = {&obj_push, sizeof(obj_push)};
            pfn_push_data(cmd, &obj_pdi);
            vkCmdDraw(cmd, 3, 1, 0, 0);
        }
        vkCmdEndRendering(cmd);

        // Pass 2: Full-screen DRS pass (depth_test_off) reconstructing using shared cam P.
        if (!scene_only) {
            col_att.imageView = recon_col_view;
            if (fs_depth_att_matrix) {
                dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                dep_att.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
                ri.pDepthAttachment = &dep_att;
            } else {
                ri.pDepthAttachment = nullptr;
            }
            vkCmdBeginRendering(cmd, &ri);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, fs_pipe);
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
        }

        if (frame + 1 == frame_count && !bench_mode) {
            transition(scene_col, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
            transition(recon_col, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
            VkBufferImageCopy reg{};
            reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            reg.imageExtent = {W / 2, H / 2, 1};
            vkCmdCopyImageToBuffer(cmd, scene_col, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1,
                                   &reg);
            reg.bufferOffset = rb_plane;
            vkCmdCopyImageToBuffer(cmd, recon_col, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1,
                                   &reg);
        }

        // Pass 3: Swapchain/UI boundary (triggers pre-UI upscaler & OnPresent frame cycle).
        VkCommandBuffer ui_cmd = cmd;
        if (split_cb_cam) {
            VK_CHECK(vkEndCommandBuffer(cmd));
            VK_CHECK(vkBeginCommandBuffer(cmd2, &bi));
            ui_cmd = cmd2;
        }
        transition_cb(ui_cmd, sw_imgs[img_idx], VK_IMAGE_LAYOUT_UNDEFINED,
                      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
        col_att.imageView = sw_views[img_idx];
        vkCmdBeginRendering(ui_cmd, &ri);
        vkCmdEndRendering(ui_cmd);
        transition_cb(ui_cmd, sw_imgs[img_idx], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                      VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_ASPECT_COLOR_BIT);

        VK_CHECK(vkEndCommandBuffer(ui_cmd));
        const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkCommandBuffer submit_cbs[2] = {cmd, cmd2};
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &img_avail;
        si.pWaitDstStageMask = &wait_stage;
        si.commandBufferCount = split_cb_cam ? 2u : 1u;
        si.pCommandBuffers = submit_cbs;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &render_done[img_idx];
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &render_done[img_idx];
        pi.swapchainCount = 1;
        pi.pSwapchains = &swapchain;
        pi.pImageIndices = &img_idx;
        VK_CHECK(vkQueuePresentKHR(queue, &pi));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(dev, 1, &fence));

        if (!bench_mode && !skip_mem_check) {
            // Check memory values on the last frame (or every frame):
            // Expected jitter from layer: check that P[2][0] and P[2][1] are patched once,
            // while V0, V1, and inv_p remain untouched.
            if (frame + 1 == frame_count) {
                const auto* obj0 = reinterpret_cast<const ObjectUbo*>(ubo_ptr);
                const auto* obj1 = reinterpret_cast<const ObjectUbo*>(
                    static_cast<const uint8_t*>(ubo_ptr) + ubo_stride);
                std::printf("mem cam_p_20=%.6f cam_p_21=%.6f cam_invp_20=%.6f cam_v0_00=%.6f "
                            "obj0_curr_20=%.6f obj0_prev_20=%.6f obj0_curr_30=%.6f "
                            "obj1_curr_20=%.6f obj1_curr_30=%.6f\n",
                            cam->p[2 * 4 + 0], cam->p[2 * 4 + 1], cam->inv_p[2 * 4 + 0],
                            cam->v0[0], obj0->curr_vp[2 * 4 + 0], obj0->prev_vp[2 * 4 + 0],
                            obj0->curr_vp[3 * 4 + 0], obj1->curr_vp[2 * 4 + 0],
                            obj1->curr_vp[3 * 4 + 0]);
                if (transposed_pinvp) {
                    // P is stored row-major (m[14]=-1, m[11]=-20.0005); verify both P and invP were
                    // patched and Transpose(P_patched) * Transpose(invP_patched) == I.
                    if (std::fabs(cam->p[2]) < 1e-6f) {
                        std::fprintf(stderr, "ERROR: transposed P was not patched (p[2]=%.6f)\n",
                                     cam->p[2]);
                        return 1;
                    }
                    float p_cm[16]{}, invp_cm[16]{};
                    for (int r = 0; r < 4; ++r) {
                        for (int c = 0; c < 4; ++c) {
                            p_cm[c * 4 + r] = cam->p[r * 4 + c];
                            invp_cm[c * 4 + r] = cam->inv_p[r * 4 + c];
                        }
                    }
                    for (int c = 0; c < 4; ++c) {
                        for (int r = 0; r < 4; ++r) {
                            float s = 0.0f;
                            for (int k = 0; k < 4; ++k) {
                                s += p_cm[k * 4 + r] * invp_cm[c * 4 + k];
                            }
                            const float expected = (c == r) ? 1.0f : 0.0f;
                            if (std::fabs(s - expected) > 1e-5f) {
                                std::fprintf(stderr,
                                             "ERROR: P_patched * invP_patched != I at (%d,%d): "
                                             "%.6f vs %.6f\n",
                                             r, c, s, expected);
                                return 1;
                            }
                        }
                    }
                    std::printf("transposed_pinvp OK: p[2]=%.6f max_id_err<1e-5\n", cam->p[2]);
                } else {
                    // Verify V0 and V1 are untouched (inv_p is patched consistently with P).
                    float exp_v0[16], exp_v1[16];
                    FillTestView(exp_v0, split_cb_cam ? (1.0f + static_cast<float>(frame) * 5.0f) : 1.0f);
                    FillTestView(exp_v1, -1.0f);
                    for (int k = 0; k < 16; ++k) {
                        if (std::fabs(cam->v0[k] - exp_v0[k]) > 1e-6f ||
                            std::fabs(cam->v1[k] - exp_v1[k]) > 1e-6f) {
                            std::fprintf(stderr, "ERROR: V was modified at index %d (v0=%.6f/%.6f v1=%.6f/%.6f)!\n",
                                         k, cam->v0[k], exp_v0[k], cam->v1[k], exp_v1[k]);
                            return 1;
                        }
                    }
                }
            }
        }
    }
    if (y_flip_transitions) {
        // METAPHOR_Y_FLIP_TRANSITIONS_TEST: verify non-sticky viewport height sign transitions
        // (<0 -> >0 and >0 -> <0) on the same command buffer for both vkCmdSetViewport and
        // vkCmdSetViewportWithCount (0 VUID).
        auto pfn_set_vp_count = reinterpret_cast<PFN_vkCmdSetViewportWithCount>(
            vkGetDeviceProcAddr(dev, "vkCmdSetViewportWithCount"));
        if (pfn_set_vp_count == nullptr) {
            pfn_set_vp_count = reinterpret_cast<PFN_vkCmdSetViewportWithCount>(
                vkGetDeviceProcAddr(dev, "vkCmdSetViewportWithCountEXT"));
        }
        if (pfn_set_vp_count == nullptr) {
            std::fprintf(stderr, "ERROR: vkCmdSetViewportWithCount unavailable\n");
            return 1;
        }

        // VVL-clean pipeline with VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT (viewportCount = 0).
        VkPipeline scene_pipe_vp_count = VK_NULL_HANDLE;
        {
            VkPipelineShaderStageCreateInfo st_cnt[2]{};
            st_cnt[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            st_cnt[0].pNext = &map_info;
            st_cnt[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            st_cnt[0].module = scene_vs;
            st_cnt[0].pName = "main";
            st_cnt[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            st_cnt[1].pNext = &map_info;
            st_cnt[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            st_cnt[1].module = scene_fs;
            st_cnt[1].pName = "main";

            VkPipelineViewportStateCreateInfo vp_cnt_state{
                VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
            vp_cnt_state.viewportCount = 0;
            vp_cnt_state.scissorCount = 1;

            VkPipelineDepthStencilStateCreateInfo ds_cnt = ds_state;
            ds_cnt.depthTestEnable = VK_TRUE;
            ds_cnt.depthWriteEnable = VK_TRUE;
            ds_cnt.depthCompareOp = VK_COMPARE_OP_ALWAYS;

            VkDynamicState dyn_cnt_states[2] = {VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
                                                VK_DYNAMIC_STATE_SCISSOR};
            VkPipelineDynamicStateCreateInfo dyn_cnt{
                VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
            dyn_cnt.dynamicStateCount = 2;
            dyn_cnt.pDynamicStates = dyn_cnt_states;

            VkFormat col_fmt_cnt = VK_FORMAT_R16G16B16A16_SFLOAT;
            VkPipelineRenderingCreateInfo prci_cnt{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
            prci_cnt.colorAttachmentCount = 1;
            prci_cnt.pColorAttachmentFormats = &col_fmt_cnt;
            prci_cnt.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;

            VkPipelineCreateFlags2CreateInfo flags2_cnt{
                VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
            flags2_cnt.pNext = &prci_cnt;
            flags2_cnt.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;

            VkGraphicsPipelineCreateInfo gpci_cnt = gpci;
            gpci_cnt.pNext = &flags2_cnt;
            gpci_cnt.pStages = st_cnt;
            gpci_cnt.pViewportState = &vp_cnt_state;
            gpci_cnt.pDepthStencilState = &ds_cnt;
            gpci_cnt.pDynamicState = &dyn_cnt;
            VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci_cnt, nullptr,
                                               &scene_pipe_vp_count));
        }

        auto h2f = [](uint16_t h) -> float {
            const uint32_t s = (static_cast<uint32_t>(h & 0x8000u)) << 16;
            const uint32_t e = (h >> 10) & 0x1Fu;
            const uint32_t m = h & 0x3FFu;
            uint32_t f = (e == 0) ? (m == 0 ? s : (s | ((127 - 14) << 23) | (m << 13)))
                                  : (e == 31 ? (s | 0x7F800000u | (m << 13))
                                             : (s | ((e + 127 - 15) << 23) | (m << 13)));
            float out = 0.0f;
            std::memcpy(&out, &f, 4);
            return out;
        };

        auto run_vp_case = [&](bool use_with_count, bool do_transition, bool end_neg_h,
                               float* out_ndc_y) -> int {
            uint32_t img_idx = 0;
            VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, img_avail, VK_NULL_HANDLE,
                                           &img_idx));
            VK_CHECK(vkResetCommandBuffer(cmd, 0));
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

            VkBindHeapInfoEXT bind_heap{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT};
            bind_heap.heapRange = {heap_bda, heap_size};
            bind_heap.reservedRangeOffset = 0;
            bind_heap.reservedRangeSize = res_base_off;
            pfn_bind_res_heap(cmd, &bind_heap);

            auto tr = [&](VkImage img, VkImageLayout old_l, VkImageLayout new_l,
                          VkImageAspectFlags aspect) {
                VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
                b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                b.dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
                b.oldLayout = old_l;
                b.newLayout = new_l;
                b.image = img;
                b.subresourceRange = {aspect, 0, 1, 0, 1};
                VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                di.imageMemoryBarrierCount = 1;
                di.pImageMemoryBarriers = &b;
                vkCmdPipelineBarrier2(cmd, &di);
            };
            tr(scene_col, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               VK_IMAGE_ASPECT_COLOR_BIT);
            tr(scene_dep, VK_IMAGE_LAYOUT_UNDEFINED,
               VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);

            const uint32_t cam_push =
                static_cast<uint32_t>(res_base_off + cam_desc_idx * desc_stride);
            VkPushDataInfoEXT cam_pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
            cam_pdi.offset = 4;
            cam_pdi.data = {&cam_push, sizeof(cam_push)};
            pfn_push_data(cmd, &cam_pdi);
            const uint32_t obj_push = static_cast<uint32_t>(res_base_off);
            VkPushDataInfoEXT obj_pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
            obj_pdi.offset = 0;
            obj_pdi.data = {&obj_push, sizeof(obj_push)};
            pfn_push_data(cmd, &obj_pdi);

            VkRenderingAttachmentInfo col_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            col_att.imageView = scene_col_view;
            col_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            col_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            col_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingAttachmentInfo dep_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            dep_att.imageView = scene_dep_view;
            dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, {W, H}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &col_att;
            ri.pDepthAttachment = &dep_att;

            const VkViewport vp_pos{0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H),
                                    0.0f, 1.0f};
            const VkViewport vp_neg{0.0f, static_cast<float>(H), static_cast<float>(W),
                                    -static_cast<float>(H), 0.0f, 1.0f};
            const VkRect2D sc{{0, 0}, {W, H}};

            vkCmdBeginRendering(cmd, &ri);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              use_with_count ? scene_pipe_vp_count : scene_pipe);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            auto set_vp = [&](const VkViewport& v) {
                if (use_with_count) {
                    pfn_set_vp_count(cmd, 1, &v);
                } else {
                    vkCmdSetViewport(cmd, 0, 1, &v);
                }
            };
            if (do_transition) {
                set_vp(end_neg_h ? vp_pos : vp_neg);
                vkCmdDraw(cmd, 3, 1, 0, 0);
            }
            set_vp(end_neg_h ? vp_neg : vp_pos);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);

            tr(scene_col, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
            VkBufferImageCopy reg{};
            reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            reg.imageExtent = {W / 2, H / 2, 1};
            vkCmdCopyImageToBuffer(cmd, scene_col, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1,
                                   &reg);

            tr(sw_imgs[img_idx], VK_IMAGE_LAYOUT_UNDEFINED,
               VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
            col_att.imageView = sw_views[img_idx];
            ri.pDepthAttachment = nullptr;
            vkCmdBeginRendering(cmd, &ri);
            vkCmdEndRendering(cmd);
            tr(sw_imgs[img_idx], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_ASPECT_COLOR_BIT);

            VK_CHECK(vkEndCommandBuffer(cmd));
            const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.waitSemaphoreCount = 1;
            si.pWaitSemaphores = &img_avail;
            si.pWaitDstStageMask = &wait_stage;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            si.signalSemaphoreCount = 1;
            si.pSignalSemaphores = &render_done[img_idx];
            VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
            VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
            pi.waitSemaphoreCount = 1;
            pi.pWaitSemaphores = &render_done[img_idx];
            pi.swapchainCount = 1;
            pi.pSwapchains = &swapchain;
            pi.pImageIndices = &img_idx;
            VK_CHECK(vkQueuePresentKHR(queue, &pi));
            VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
            VK_CHECK(vkResetFences(dev, 1, &fence));

            const uint32_t rw = W / 2;
            const uint16_t* px =
                reinterpret_cast<const uint16_t*>(rb_ptr) + (180u * rw + 320u) * 4u;
            *out_ndc_y = h2f(px[1]);
            return 0;
        };

        float ref_pos_y = 0.0f, ref_neg_y = 0.0f;
        float vp_neg_to_pos_y = 0.0f, vp_pos_to_neg_y = 0.0f;
        float cnt_neg_to_pos_y = 0.0f, cnt_pos_to_neg_y = 0.0f;
        if (run_vp_case(false, false, false, &ref_pos_y) != 0 ||
            run_vp_case(false, false, true, &ref_neg_y) != 0 ||
            run_vp_case(false, true, false, &vp_neg_to_pos_y) != 0 ||
            run_vp_case(false, true, true, &vp_pos_to_neg_y) != 0 ||
            run_vp_case(true, true, false, &cnt_neg_to_pos_y) != 0 ||
            run_vp_case(true, true, true, &cnt_pos_to_neg_y) != 0) {
            vkDestroyPipeline(dev, scene_pipe_vp_count, nullptr);
            return 1;
        }
        vkDestroyPipeline(dev, scene_pipe_vp_count, nullptr);

        // Unjittered NDC.y at (320, 180) on 640x360 is +1/360 = +0.002778 (pos) and -0.002778 (neg).
        if (std::fabs(ref_pos_y - (1.0f / 360.0f)) < 5e-4f) {
            std::fprintf(stderr, "ERROR: ref_pos_y=%.6f was not shifted by Y jitter\n", ref_pos_y);
            return 1;
        }
        if (std::fabs(vp_neg_to_pos_y - ref_pos_y) > 2e-5f ||
            std::fabs(vp_pos_to_neg_y - ref_neg_y) > 2e-5f ||
            std::fabs(cnt_neg_to_pos_y - ref_pos_y) > 2e-5f ||
            std::fabs(cnt_pos_to_neg_y - ref_neg_y) > 2e-5f) {
            std::fprintf(stderr,
                         "ERROR: sticky Y-flip on viewport height sign transition! "
                         "ref_pos=%.6f ref_neg=%.6f vp=(%.6f,%.6f) cnt=(%.6f,%.6f)\n",
                         ref_pos_y, ref_neg_y, vp_neg_to_pos_y, vp_pos_to_neg_y,
                         cnt_neg_to_pos_y, cnt_pos_to_neg_y);
            return 1;
        }
        std::printf("y_flip_transitions OK: ref_pos=%.6f ref_neg=%.6f vp=(%.6f,%.6f) cnt=(%.6f,%.6f)\n",
                    ref_pos_y, ref_neg_y, vp_neg_to_pos_y, vp_pos_to_neg_y, cnt_neg_to_pos_y,
                    cnt_pos_to_neg_y);
    }

    const auto t_end = std::chrono::steady_clock::now();
    const double total_ms =
        std::chrono::duration<double, std::milli>(t_end - t_start).count();
    if (bench_mode) {
        std::printf("bench frames=%u draws_per_frame=%u total_ms=%.2f ms_per_frame=%.3f\n",
                    frame_count, draws_per_frame, total_ms, total_ms / frame_count);
    } else {
        // Sample center pixel (320, 180) of the 640x360 render target from scene_col and recon_col.
        auto half_to_float = [](uint16_t h) -> float {
            const uint32_t s = (static_cast<uint32_t>(h & 0x8000u)) << 16;
            const uint32_t e = (h >> 10) & 0x1Fu;
            const uint32_t m = h & 0x3FFu;
            uint32_t f = 0;
            if (e == 0) {
                if (m != 0) {
                    uint32_t mm = m << 13;
                    uint32_t ee = 127 - 14;
                    while ((mm & 0x00800000u) == 0) {
                        mm <<= 1;
                        --ee;
                    }
                    mm &= 0x007FFFFFu;
                    f = s | (ee << 23) | mm;
                } else {
                    f = s;
                }
            } else if (e == 31) {
                f = s | 0x7F800000u | (m << 13);
            } else {
                f = s | ((e + 127 - 15) << 23) | (m << 13);
            }
            float out = 0.0f;
            std::memcpy(&out, &f, 4);
            return out;
        };
        const uint32_t rw = W / 2;
        const uint32_t sx = 320, sy = 180;
        const uint16_t* scene_h =
            reinterpret_cast<const uint16_t*>(rb_ptr) + (sy * rw + sx) * 4;
        const uint16_t* recon_h =
            reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(rb_ptr) + rb_plane) +
            (sy * rw + sx) * 4;
        const uint16_t* recon_corner =
            reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(rb_ptr) + rb_plane);
        std::printf("readback scene_px=(%.6f,%.6f,%.6f,%.6f) recon_px=(%.6f,%.6f,%.6f,%.6f) "
                    "recon_corner=(%.6f,%.6f,%.6f,%.6f)\n",
                    half_to_float(scene_h[0]), half_to_float(scene_h[1]), half_to_float(scene_h[2]),
                    half_to_float(scene_h[3]), half_to_float(recon_h[0]), half_to_float(recon_h[1]),
                    half_to_float(recon_h[2]), half_to_float(recon_h[3]),
                    half_to_float(recon_corner[0]), half_to_float(recon_corner[1]),
                    half_to_float(recon_corner[2]), half_to_float(recon_corner[3]));
    }

    VK_CHECK(vkDeviceWaitIdle(dev));
    for (VkSemaphore s : render_done) {
        vkDestroySemaphore(dev, s, nullptr);
    }
    vkDestroySemaphore(dev, img_avail, nullptr);
    vkDestroyFence(dev, fence, nullptr);
    for (VkImageView v : sw_views) {
        vkDestroyImageView(dev, v, nullptr);
    }
    vkDestroySwapchainKHR(dev, swapchain, nullptr);
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyPipeline(dev, fs_pipe, nullptr);
    vkDestroyPipeline(dev, scene_pipe, nullptr);
    vkDestroyPipelineLayout(dev, pipe_layout, nullptr);
    vkDestroyShaderModule(dev, fs_fs, nullptr);
    vkDestroyShaderModule(dev, fs_vs, nullptr);
    vkDestroyShaderModule(dev, scene_fs, nullptr);
    vkDestroyShaderModule(dev, scene_vs, nullptr);
    vkUnmapMemory(dev, rb_mem);
    vkFreeMemory(dev, rb_mem, nullptr);
    vkDestroyBuffer(dev, rb_buf, nullptr);
    vkDestroyImageView(dev, recon_col_view, nullptr);
    vkDestroyImage(dev, recon_col, nullptr);
    vkFreeMemory(dev, recon_col_mem, nullptr);
    vkDestroyImageView(dev, scene_dep_view, nullptr);
    vkDestroyImage(dev, scene_dep, nullptr);
    vkFreeMemory(dev, scene_dep_mem, nullptr);
    vkDestroyImageView(dev, scene_col_view, nullptr);
    vkDestroyImage(dev, scene_col, nullptr);
    vkFreeMemory(dev, scene_col_mem, nullptr);
    vkUnmapMemory(dev, heap_mem);
    vkFreeMemory(dev, heap_mem, nullptr);
    vkDestroyBuffer(dev, heap_buf, nullptr);
    vkUnmapMemory(dev, ubo_mem);
    vkFreeMemory(dev, ubo_mem, nullptr);
    vkDestroyBuffer(dev, ubo_buf, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroySurfaceKHR(inst, surface, nullptr);
    vkDestroyInstance(inst, nullptr);
    return 0;
}
