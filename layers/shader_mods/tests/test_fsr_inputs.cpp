// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// End-to-end test for stage 7c FSR inputs in VK_EXT_descriptor_heap mode:
//   - MRT G-buffer pass (R16G16B16A16_SFLOAT color + R16G16_SFLOAT velocity @1) + reversed-Z depth
//   - Static background + moving bright box over a moving camera
//   - Alpha-blended (blend0_on, depth_write_off) draw in DRS scene pass -> transparent mask FS patch
//   - Compares FSR 3.1 trail error behind the moving box with auto object MVs vs camera-only MVs

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
    float v[16];     // +0x0000 row V
    float p[16];     // +0x0040 row P (reversed-Z infinite)
    float inv_p[16]; // +0x0080 row invP
    float vp[16];    // +0x00c0 row VP
};

struct alignas(16) ObjectUbo {
    float v[16];       // +0x0000 row V
    float curr_vp[16]; // +0x0040 row VP
    float prev_vp[16]; // +0x0080 row VP
    float pad[16];     // +0x00c0 color & scale
};

void FillReversedZProj(float p[16], float inv_p[16]) {
    // Row-major perspective reversed-Z infinite (near = 0.5, fov_y = 90 deg -> P[1][1] = 1).
    std::memset(p, 0, 64);
    const float aspect = 16.0f / 9.0f;
    const float fx = 1.0f / aspect;
    const float fy = 1.0f;
    const float n = 0.5f;
    p[0] = fx;
    p[5] = fy;
    p[11] = 1.0f;
    p[14] = n;

    std::memset(inv_p, 0, 64);
    inv_p[0] = 1.0f / fx;
    inv_p[5] = 1.0f / fy;
    inv_p[11] = 1.0f / n;
    inv_p[14] = 1.0f;
}

void FillCameraView(float v[16], float cam_x) {
    std::memset(v, 0, 64);
    v[0] = 1.0f;
    v[5] = 1.0f;
    v[10] = 1.0f;
    v[12] = -cam_x;
    v[15] = 1.0f;
}

void MulRowMajor(const float a[16], const float b[16], float out[16]) {
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) {
                s += a[r * 4 + k] * b[k * 4 + c];
            }
            out[r * 4 + c] = s;
        }
    }
}

float HalfToFloat(uint16_t h) {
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
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s mrt.vert.spv mrt.frag.spv trans.frag.spv\n", argv[0]);
        return 1;
    }
    const std::vector<uint32_t> vs_code = ReadSpv(argv[1]);
    std::vector<uint32_t> fs_code = ReadSpv(argv[2]);
    const std::vector<uint32_t> trans_fs_code = ReadSpv(argv[3]);
    bool preclear_depth = false;
    bool clear_attach_and_image = false;
    bool menu_clear_only = false;
    bool reactive_probe = false;
    bool reactive_alpha = false;
    const char* skin_vs_path = nullptr;
    bool obj_mv_ring = false;
    const char* camera_mv_spv_path = nullptr;
    for (int i = 4; i < argc; ++i) {
        if (std::strcmp(argv[i], "--preclear-depth") == 0) {
            preclear_depth = true;
        } else if (std::strcmp(argv[i], "--clear-attach-and-image") == 0) {
            clear_attach_and_image = true;
        } else if (std::strcmp(argv[i], "--menu-clear-only") == 0) {
            menu_clear_only = true;
        } else if (std::strcmp(argv[i], "--reactive-probe") == 0) {
            reactive_probe = true;
        } else if (std::strcmp(argv[i], "--reactive-alpha-probe") == 0) {
            reactive_probe = true;
            reactive_alpha = true;
        } else if (std::strcmp(argv[i], "--reactive-skinning-probe") == 0 && i + 2 < argc) {
            reactive_probe = true;
            reactive_alpha = true;
            skin_vs_path = argv[++i];
            fs_code = ReadSpv(argv[++i]);
        } else if (std::strcmp(argv[i], "--obj-mv-ring") == 0) {
            obj_mv_ring = true;
        } else if (std::strcmp(argv[i], "--camera-mv-sign") == 0 && i + 1 < argc) {
            camera_mv_spv_path = argv[++i];
        }
    }

    VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app_info.pApplicationName = "test_fsr_inputs";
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

    VkPhysicalDeviceFeatures2 feat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    feat2.pNext = &sync2_feat;
    feat2.features.fragmentStoresAndAtomics = VK_TRUE;
    feat2.features.shaderInt64 = VK_TRUE;

    const char* dev_exts[] = {VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME,
                            VK_KHR_MAINTENANCE_5_EXTENSION_NAME,
                            VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &feat2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 3;
    dci.ppEnabledExtensionNames = dev_exts;

    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qf_idx, 0, &queue);

    auto pfn_bind_res_heap = reinterpret_cast<PFN_vkCmdBindResourceHeapEXT>(
        vkGetDeviceProcAddr(dev, "vkCmdBindResourceHeapEXT"));
    auto pfn_push_data =
        reinterpret_cast<PFN_vkCmdPushDataEXT>(vkGetDeviceProcAddr(dev, "vkCmdPushDataEXT"));
    auto pfn_write_res = reinterpret_cast<PFN_vkWriteResourceDescriptorsEXT>(
        vkGetDeviceProcAddr(dev, "vkWriteResourceDescriptorsEXT"));

    VkSurfaceCapabilitiesKHR surf_caps{};
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surface, &surf_caps));

    const uint32_t W = 640, H = 360;
    VkSwapchainCreateInfoKHR swci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    swci.surface = surface;
    swci.minImageCount = std::max(2u, surf_caps.minImageCount);
    swci.imageFormat = VK_FORMAT_R8G8B8A8_UNORM;
    swci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    swci.imageExtent = {W, H};
    swci.imageArrayLayers = 1;
    swci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    swci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    swci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    swci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    swci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    swci.clipped = VK_TRUE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSwapchainKHR(dev, &swci, nullptr, &swapchain));

    uint32_t sw_count = 0;
    VK_CHECK(vkGetSwapchainImagesKHR(dev, swapchain, &sw_count, nullptr));
    std::vector<VkImage> sw_imgs(sw_count);
    VK_CHECK(vkGetSwapchainImagesKHR(dev, swapchain, &sw_count, sw_imgs.data()));
    std::vector<VkImageView> sw_views(sw_count);
    for (uint32_t i = 0; i < sw_count; ++i) {
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = sw_imgs[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &sw_views[i]));
    }

    // 3 object UBOs (0: background, 1: moving box, 2: transparent quad) + 1 shared cam UBO.
    const VkDeviceSize ubo_stride = 256;
    const uint32_t total_obj_slices = 3;
    const VkDeviceSize ubo_size = total_obj_slices * ubo_stride + sizeof(SharedCamUbo);
    VkBuffer ubo_buf = VK_NULL_HANDLE;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = ubo_size;
    bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (skin_vs_path != nullptr) {
        bci.usage |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    }
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &ubo_buf));
    VkMemoryRequirements ubo_req{};
    vkGetBufferMemoryRequirements(dev, ubo_buf, &ubo_req);
    VkMemoryAllocateFlagsInfo mafi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.pNext = &mafi;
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
    VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bdai.buffer = ubo_buf;
    const VkDeviceAddress ubo_bda = vkGetBufferDeviceAddress(dev, &bdai);

    const VkDeviceSize desc_stride = std::max<VkDeviceSize>(heap_props.bufferDescriptorSize, 64);
    const VkDeviceSize res_base_off = std::max<VkDeviceSize>(heap_props.minResourceHeapReservedRange, 256);
    const VkDeviceSize heap_size = res_base_off + 16 * desc_stride;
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
    bdai.buffer = heap_buf;
    const VkDeviceAddress heap_bda = vkGetBufferDeviceAddress(dev, &bdai);

    for (uint32_t i = 0; i < 4; ++i) {
        std::vector<uint8_t> staging(heap_props.bufferDescriptorSize, 0);
        VkDeviceSize off = i < 3 ? i * ubo_stride : total_obj_slices * ubo_stride;
        VkDeviceSize sz = i < 3 ? sizeof(ObjectUbo) : sizeof(SharedCamUbo);
        VkDeviceAddressRangeEXT ar{ubo_bda + off, sz};
        VkResourceDescriptorInfoEXT rdi{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
        rdi.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        rdi.data.pAddressRange = &ar;
        VkHostAddressRangeEXT har{staging.data(), staging.size()};
        VK_CHECK(pfn_write_res(dev, 1, &rdi, &har));
        std::memcpy(static_cast<uint8_t*>(heap_ptr) + res_base_off + i * desc_stride,
                    staging.data(), staging.size());
    }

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

    VkImage scene_col = VK_NULL_HANDLE, scene_mv = VK_NULL_HANDLE, scene_dep = VK_NULL_HANDLE;
    VkDeviceMemory scene_col_mem = VK_NULL_HANDLE, scene_mv_mem = VK_NULL_HANDLE,
                   scene_dep_mem = VK_NULL_HANDLE;
    VkImageView scene_col_view = VK_NULL_HANDLE, scene_mv_view = VK_NULL_HANDLE,
                scene_dep_view = VK_NULL_HANDLE;
    if (make_img(VK_FORMAT_R16G16B16A16_SFLOAT,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                 VK_IMAGE_ASPECT_COLOR_BIT, scene_col, scene_col_mem, scene_col_view) != 0 ||
        make_img(VK_FORMAT_R16G16_SFLOAT,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 VK_IMAGE_ASPECT_COLOR_BIT, scene_mv, scene_mv_mem, scene_mv_view) != 0 ||
        make_img(VK_FORMAT_D32_SFLOAT,
                 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                 VK_IMAGE_ASPECT_DEPTH_BIT, scene_dep, scene_dep_mem, scene_dep_view) != 0) {
        return 1;
    }

    const VkDeviceSize rb_size = static_cast<VkDeviceSize>(W) * H * 8;
    VkBuffer rb_buf = VK_NULL_HANDLE;
    bci.size = rb_size;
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
    VkShaderModule vs_mod = make_mod(vs_code);
    VkShaderModule fs_mod = make_mod(fs_code);
    VkShaderModule trans_fs_mod = make_mod(trans_fs_code);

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

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].pNext = &map_info;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs_mod;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].pNext = &map_info;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs_mod;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp_state{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp_state.viewportCount = 1;
    vp_state.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds_state{
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds_state.depthTestEnable = VK_TRUE;
    ds_state.depthWriteEnable = VK_TRUE;
    ds_state.depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL;

    VkPipelineColorBlendAttachmentState cba[2]{};
    cba[0].colorWriteMask = 0xf;
    cba[1].colorWriteMask = 0xf;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 2;
    cb.pAttachments = cba;

    VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dyn_states;

    VkFormat mrt_fmts[2] = {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16_SFLOAT};
    VkPipelineRenderingCreateInfo prci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    prci.colorAttachmentCount = 2;
    prci.pColorAttachmentFormats = mrt_fmts;
    prci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;

    VkPipelineCreateFlags2CreateInfo flags2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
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

    VkPipeline mrt_pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &mrt_pipe));

    VkPipeline skin_pipe = VK_NULL_HANDLE;
    if (skin_vs_path != nullptr) {
        const VkShaderModule skin_vs = make_mod(ReadSpv(skin_vs_path));
        const VkVertexInputBindingDescription skin_binding{0, 0, VK_VERTEX_INPUT_RATE_VERTEX};
        const VkVertexInputAttributeDescription skin_attribute{0, 0, VK_FORMAT_R32_UINT, 0};
        VkPipelineVertexInputStateCreateInfo skin_vi = vi;
        skin_vi.vertexBindingDescriptionCount = 1;
        skin_vi.pVertexBindingDescriptions = &skin_binding;
        skin_vi.vertexAttributeDescriptionCount = 1;
        skin_vi.pVertexAttributeDescriptions = &skin_attribute;
        gpci.pVertexInputState = &skin_vi;
        stages[0].module = skin_vs;
        VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &skin_pipe));
        vkDestroyShaderModule(dev, skin_vs, nullptr);
        stages[0].module = vs_mod;
        gpci.pVertexInputState = &vi;
    }

    // Single-target transparent pipeline (blend0_on, depth_write_off).
    prci.colorAttachmentCount = 1;
    cb.attachmentCount = 1;
    cba[0].blendEnable = VK_TRUE;
    cba[0].srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cba[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba[0].colorBlendOp = VK_BLEND_OP_ADD;
    cba[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    cba[0].alphaBlendOp = VK_BLEND_OP_ADD;
    ds_state.depthWriteEnable = VK_FALSE;
    stages[1].module = trans_fs_mod;
    VkPipeline trans_pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &trans_pipe));

    // Additive variant (ONE/ONE) for the generated reactive mask: the value is the added
    // luminance contribution, so a non-zero mask may only appear on this quad.
    VkPipeline add_pipe = VK_NULL_HANDLE;
    if (reactive_probe && !reactive_alpha) {
        cba[0].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cba[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &add_pipe));
    }

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = qf_idx;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &pool));
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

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

    const uint32_t frame_count =
        menu_clear_only ? 101u
                        : ((preclear_depth || clear_attach_and_image || reactive_probe) ? 4u : 16u);
    // METAPHOR_OBJ_MV_RING_TEST: auxiliary non-scene 3D target with distinct stride (512) & Y-flip
    // recorded in the SAME command buffer after the main 320x180 DRS scene pass.
    VkImage aux_col = VK_NULL_HANDLE, aux_mv = VK_NULL_HANDLE, aux_dep = VK_NULL_HANDLE;
    VkDeviceMemory aux_col_m = VK_NULL_HANDLE, aux_mv_m = VK_NULL_HANDLE, aux_dep_m = VK_NULL_HANDLE;
    VkImageView aux_col_v = VK_NULL_HANDLE, aux_mv_v = VK_NULL_HANDLE, aux_dep_v = VK_NULL_HANDLE;
    if (obj_mv_ring) {
        auto mk_aux = [&](VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect,
                          VkImage* oi, VkDeviceMemory* om, VkImageView* ov) {
            VkImageCreateInfo ici2{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ici2.imageType = VK_IMAGE_TYPE_2D;
            ici2.format = fmt;
            ici2.extent = {512, 384, 1};
            ici2.mipLevels = 1;
            ici2.arrayLayers = 1;
            ici2.samples = VK_SAMPLE_COUNT_1_BIT;
            ici2.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici2.usage = usage;
            VK_CHECK(vkCreateImage(dev, &ici2, nullptr, oi));
            VkMemoryRequirements mr{};
            vkGetImageMemoryRequirements(dev, *oi, &mr);
            VkMemoryAllocateInfo mai2{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai2.allocationSize = mr.size;
            mai2.memoryTypeIndex =
                FindMemType(mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VK_CHECK(vkAllocateMemory(dev, &mai2, nullptr, om));
            VK_CHECK(vkBindImageMemory(dev, *oi, *om, 0));
            VkImageViewCreateInfo ivci2{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            ivci2.image = *oi;
            ivci2.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci2.format = fmt;
            ivci2.subresourceRange = {aspect, 0, 1, 0, 1};
            VK_CHECK(vkCreateImageView(dev, &ivci2, nullptr, ov));
            return 0;
        };
        if (mk_aux(VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &aux_col, &aux_col_m, &aux_col_v) != 0 ||
            mk_aux(VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &aux_mv, &aux_mv_m, &aux_mv_v) != 0 ||
            mk_aux(VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                   VK_IMAGE_ASPECT_DEPTH_BIT, &aux_dep, &aux_dep_m, &aux_dep_v) != 0) {
            return 1;
        }
    }

    for (uint32_t frame = 0; frame < frame_count; ++frame) {
        uint32_t img_idx = 0;
        VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, img_avail, VK_NULL_HANDLE,
                                       &img_idx));

        const float cam_x = static_cast<float>(frame) * 0.04f;
        const float prev_cam_x = frame > 0 ? static_cast<float>(frame - 1) * 0.04f : cam_x;
        const float box_world_x = -0.6f + static_cast<float>(frame) * 0.12f;
        const float prev_box_world_x =
            frame > 0 ? -0.6f + static_cast<float>(frame - 1) * 0.12f : box_world_x;

        auto* cam = reinterpret_cast<SharedCamUbo*>(static_cast<uint8_t*>(ubo_ptr) +
                                                    total_obj_slices * ubo_stride);
        FillCameraView(cam->v, cam_x);
        FillReversedZProj(cam->p, cam->inv_p);
        MulRowMajor(cam->v, cam->p, cam->vp);

        auto fill_obj = [&](uint32_t idx, float cur_tx, float prev_tx, float sx, float sy,
                            float z_ndc, float r, float g, float b, float a, float pat) {
            auto* obj = reinterpret_cast<ObjectUbo*>(static_cast<uint8_t*>(ubo_ptr) +
                                                     idx * ubo_stride);
            std::memset(obj, 0, sizeof(*obj));
            FillCameraView(obj->v, cam_x);
            float cur_m[16]{}, prev_m[16]{};
            FillCameraView(cur_m, -cur_tx);
            FillCameraView(prev_m, -prev_tx);
            float cur_v[16]{}, prev_v[16]{};
            FillCameraView(cur_v, cam_x);
            FillCameraView(prev_v, prev_cam_x);
            float cur_mv[16]{}, prev_mv[16]{};
            MulRowMajor(cur_m, cur_v, cur_mv);
            MulRowMajor(prev_m, prev_v, prev_mv);
            MulRowMajor(cur_mv, cam->p, obj->curr_vp);
            MulRowMajor(prev_mv, cam->p, obj->prev_vp);
            obj->pad[0] = r;
            obj->pad[1] = g;
            obj->pad[2] = b;
            obj->pad[3] = a;
            obj->pad[4] = sx;
            obj->pad[5] = sy;
            obj->pad[6] = z_ndc;
            obj->pad[7] = pat;
        };
        // 0: static background at z=10 (depth ~0.05 in reversed-Z), 1: moving striped box at z=2 (depth ~0.25)
        fill_obj(0, 0.0f, 0.0f, 30.0f, 30.0f, 10.0f, 0.05f, 0.05f, 0.08f, 1.0f, 0.0f);
        fill_obj(1, box_world_x, prev_box_world_x, 0.6f, 0.3f, 2.0f, 1.0f, 0.9f, 0.2f, 1.0f, 1.0f);
        fill_obj(2, cam_x - 1.2f, prev_cam_x - 1.2f, 0.2f, 0.2f, 2.0f, 0.2f, 0.8f, 0.9f, 0.5f, 0.0f);

        VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

        VkBindHeapInfoEXT bind_heap{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT};
        bind_heap.heapRange = {heap_bda, heap_size};
        bind_heap.reservedRangeOffset = 0;
        bind_heap.reservedRangeSize = res_base_off;
        pfn_bind_res_heap(cmd, &bind_heap);

        auto transition = [&](VkImage img, VkImageLayout old_l, VkImageLayout new_l,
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

        transition(scene_col, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                   VK_IMAGE_ASPECT_COLOR_BIT);
        transition(scene_mv, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                   VK_IMAGE_ASPECT_COLOR_BIT);
        transition(scene_dep, VK_IMAGE_LAYOUT_UNDEFINED,
                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);

        VkViewport vp{0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {W, H}};

        // Pass 1: MRT G-buffer (color + velocity)
        VkRenderingAttachmentInfo mrt_atts[2]{};
        mrt_atts[0].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        mrt_atts[0].imageView = scene_col_view;
        mrt_atts[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        mrt_atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        mrt_atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        mrt_atts[1].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        mrt_atts[1].imageView = scene_mv_view;
        mrt_atts[1].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        mrt_atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        mrt_atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingAttachmentInfo dep_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        dep_att.imageView = scene_dep_view;
        dep_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        dep_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {W, H}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 2;
        ri.pColorAttachments = mrt_atts;
        ri.pDepthAttachment = &dep_att;
        const bool is_menu_frame = menu_clear_only && frame > 0;
        if (is_menu_frame) {
            mrt_atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            dep_att.clearValue.depthStencil = {1.0f, 0};
            ri.colorAttachmentCount = 1;
            vkCmdBeginRendering(cmd, &ri);
            vkCmdEndRendering(cmd);
        } else {
            vkCmdBeginRendering(cmd, &ri);
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mrt_pipe);
            uint32_t push_idx[2] = {static_cast<uint32_t>(res_base_off),
                                    static_cast<uint32_t>(res_base_off + 3 * desc_stride)};
            VkPushDataInfoEXT pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
            pdi.data.size = sizeof(push_idx);
            pdi.data.address = push_idx;
            pfn_push_data(cmd, &pdi);
            vkCmdDraw(cmd, 6, 1, 0, 0);
            if (skin_pipe != VK_NULL_HANDLE) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, skin_pipe);
                // v[1] of the shared camera slice contains all-zero bits: every vertex uses bone 0.
                const VkDeviceSize bone_index_offset = total_obj_slices * ubo_stride + sizeof(float);
                vkCmdBindVertexBuffers(cmd, 0, 1, &ubo_buf, &bone_index_offset);
            }
            push_idx[0] = static_cast<uint32_t>(res_base_off + 1 * desc_stride);
            pfn_push_data(cmd, &pdi);
            vkCmdDraw(cmd, 6, 1, 0, 0);
            vkCmdEndRendering(cmd);

            // Pass 2: Either clear depth with 0 draws (P0.1 preclear or clear-attach/image test)
            // or transparent draw.
            mrt_atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            if (preclear_depth) {
                dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                dep_att.clearValue.depthStencil = {1.0f, 0};
                ri.colorAttachmentCount = 1;
                vkCmdBeginRendering(cmd, &ri);
                vkCmdEndRendering(cmd);
            } else if (clear_attach_and_image) {
                dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                ri.colorAttachmentCount = 1;
                vkCmdBeginRendering(cmd, &ri);
                VkClearAttachment clr_att{};
                clr_att.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
                clr_att.clearValue.depthStencil = {1.0f, 0};
                VkClearRect clr_rect{{{0, 0}, {W, H}}, 0, 1};
                vkCmdClearAttachments(cmd, 1, &clr_att, 1, &clr_rect);
                vkCmdEndRendering(cmd);

                transition(scene_dep, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);
                VkClearDepthStencilValue ds_clear{1.0f, 0};
                VkImageSubresourceRange ds_range{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
                vkCmdClearDepthStencilImage(cmd, scene_dep, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                            &ds_clear, 1, &ds_range);
                transition(scene_dep, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                           VK_IMAGE_ASPECT_DEPTH_BIT);
            } else {
                dep_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                ri.colorAttachmentCount = 1;
                vkCmdBeginRendering(cmd, &ri);
                vkCmdSetViewport(cmd, 0, 1, &vp);
                vkCmdSetScissor(cmd, 0, 1, &sc);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  add_pipe != VK_NULL_HANDLE ? add_pipe : trans_pipe);
                push_idx[0] = static_cast<uint32_t>(res_base_off + 2 * desc_stride);
                pfn_push_data(cmd, &pdi);
                vkCmdDraw(cmd, 6, 1, 0, 0);
                vkCmdEndRendering(cmd);
            }
        }

        transition(scene_col, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
        transition(scene_dep, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);

        // Pass 3: Swapchain UI boundary -> runs FSR 3.1 into scene_col!
        if (obj_mv_ring) {
            // Record a subsequent 3D pass with 512x384 extent and negative viewport height BEFORE
            // vkQueueSubmit / PreUI so any shared CPU-mapped SceneObjectMvInfo header overwrite
            // would clobber Pass 1's stride=320 / render_h=180 / y_flipped=false.
            transition(aux_col, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
            transition(aux_mv, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
            transition(aux_dep, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);
            VkRenderingAttachmentInfo aux_ca[2]{};
            aux_ca[0].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            aux_ca[0].imageView = aux_col_v;
            aux_ca[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            aux_ca[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            aux_ca[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            aux_ca[1].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            aux_ca[1].imageView = aux_mv_v;
            aux_ca[1].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            aux_ca[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            aux_ca[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingAttachmentInfo aux_da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            aux_da.imageView = aux_dep_v;
            aux_da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            aux_da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            aux_da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo aux_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            aux_ri.renderArea = {{0, 0}, {512, 384}};
            aux_ri.layerCount = 1;
            aux_ri.colorAttachmentCount = 2;
            aux_ri.pColorAttachments = aux_ca;
            aux_ri.pDepthAttachment = &aux_da;
            vkCmdBeginRendering(cmd, &aux_ri);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mrt_pipe);
            const VkViewport vp_aux_neg{0.0f, 384.0f, 512.0f, -384.0f, 0.0f, 1.0f};
            const VkRect2D sc_aux{{0, 0}, {512, 384}};
            vkCmdSetViewport(cmd, 0, 1, &vp_aux_neg);
            vkCmdSetScissor(cmd, 0, 1, &sc_aux);
            vkCmdDraw(cmd, 6, 1, 0, 0);
            vkCmdEndRendering(cmd);
        }
        transition(sw_imgs[img_idx], VK_IMAGE_LAYOUT_UNDEFINED,
                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
        VkRenderingAttachmentInfo sw_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        sw_att.imageView = sw_views[img_idx];
        sw_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        sw_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        sw_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &sw_att;
        ri.pDepthAttachment = nullptr;
        vkCmdBeginRendering(cmd, &ri);
        vkCmdEndRendering(cmd);
        transition(sw_imgs[img_idx], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                   VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_ASPECT_COLOR_BIT);

        if (frame + 1 == frame_count) {
            transition(scene_col, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
            VkBufferImageCopy reg{};
            reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            reg.imageExtent = {W, H, 1};
            vkCmdCopyImageToBuffer(cmd, scene_col, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1,
                                   &reg);
        }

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
    }

    if (camera_mv_spv_path != nullptr) {
        // Numeric GPU test of camera_mv.comp jitter sign (-cur_jitter) and FSR MV sign (-1.0f).
        const std::vector<uint32_t> cmv_code = ReadSpv(camera_mv_spv_path);
        const uint32_t cw = 320, ch = 180;
        const uint32_t px_x = 100, px_y = 80;
        const float z_val = 0.5f;
        const float vs_jx = 0.375f, vs_jy = -0.25f;
        const float cur_jx = vs_jx, cur_jy = vs_jy;

        // Column-major perspective P: clip = P * view_pt; view_z > 0 -> clip.w = view_z, ndc_z = 1 - 0.5/view_z.
        float P[16]{};
        P[0] = 1.0f;
        P[5] = 1.0f;
        P[10] = 1.0f;
        P[11] = 1.0f;
        P[14] = -0.5f;
        float invP[16]{};
        invP[0] = 1.0f;
        invP[5] = 1.0f;
        invP[11] = -2.0f;
        invP[14] = 1.0f;
        invP[15] = 2.0f;

        // V_cur = I, V_prev = translate(tx, ty, 0) in column-major.
        const float tx = 0.15f, ty = -0.08f;
        float prev_vp[16]{};
        std::memcpy(prev_vp, P, 64);
        prev_vp[12] = P[0] * tx + P[12];
        prev_vp[13] = P[5] * ty + P[13];

        struct alignas(16) CmvUbo {
            float inv_view_proj[16];
            float prev_view_proj[16];
            float params[4];
            float jitter[4];
        } ubo_data{};
        std::memcpy(ubo_data.inv_view_proj, invP, 64);
        std::memcpy(ubo_data.prev_view_proj, prev_vp, 64);
        ubo_data.params[0] = static_cast<float>(cw);
        ubo_data.params[1] = static_cast<float>(ch);
        ubo_data.jitter[0] = cur_jx;
        ubo_data.jitter[1] = cur_jy;

        // Create depth image (R32_SFLOAT), motion image (R16G16_SFLOAT), UBO, staging buffers.
        auto mk_img = [&](VkFormat fmt, VkImageUsageFlags usage, VkImage* out_i, VkDeviceMemory* out_m,
                          VkImageView* out_v) {
            VkImageCreateInfo ici2{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ici2.imageType = VK_IMAGE_TYPE_2D;
            ici2.format = fmt;
            ici2.extent = {cw, ch, 1};
            ici2.mipLevels = 1;
            ici2.arrayLayers = 1;
            ici2.samples = VK_SAMPLE_COUNT_1_BIT;
            ici2.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici2.usage = usage;
            VK_CHECK(vkCreateImage(dev, &ici2, nullptr, out_i));
            VkMemoryRequirements mr{};
            vkGetImageMemoryRequirements(dev, *out_i, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.allocationSize = mr.size;
            mai.memoryTypeIndex = FindMemType(mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, out_m));
            VK_CHECK(vkBindImageMemory(dev, *out_i, *out_m, 0));
            VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            ivci.image = *out_i;
            ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci.format = fmt;
            ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, out_v));
            return 0;
        };
        VkImage d_img = VK_NULL_HANDLE, m_img = VK_NULL_HANDLE;
        VkDeviceMemory d_mem = VK_NULL_HANDLE, m_mem = VK_NULL_HANDLE;
        VkImageView d_view = VK_NULL_HANDLE, m_view = VK_NULL_HANDLE;
        if (mk_img(VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   &d_img, &d_mem, &d_view) != 0) return 1;
        if (mk_img(VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                   &m_img, &m_mem, &m_view) != 0) return 1;

        auto mk_buf = [&](VkDeviceSize sz, VkBufferUsageFlags usage, VkBuffer* out_b, VkDeviceMemory* out_m,
                          void** out_ptr) {
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bci.size = sz;
            bci.usage = usage;
            VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, out_b));
            VkMemoryRequirements mr{};
            vkGetBufferMemoryRequirements(dev, *out_b, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.allocationSize = mr.size;
            mai.memoryTypeIndex = FindMemType(mem_props, mr.memoryTypeBits,
                                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, out_m));
            VK_CHECK(vkBindBufferMemory(dev, *out_b, *out_m, 0));
            VK_CHECK(vkMapMemory(dev, *out_m, 0, sz, 0, out_ptr));
            return 0;
        };
        VkBuffer cmv_ubo = VK_NULL_HANDLE, d_stg = VK_NULL_HANDLE, m_stg = VK_NULL_HANDLE;
        VkDeviceMemory cmv_ubo_m = VK_NULL_HANDLE, d_stg_m = VK_NULL_HANDLE, m_stg_m = VK_NULL_HANDLE;
        void *cmv_ubo_p = nullptr, *d_stg_p = nullptr, *m_stg_p = nullptr;
        if (mk_buf(sizeof(CmvUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &cmv_ubo, &cmv_ubo_m, &cmv_ubo_p) != 0) return 1;
        if (mk_buf(cw * ch * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &d_stg, &d_stg_m, &d_stg_p) != 0) return 1;
        if (mk_buf(cw * ch * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &m_stg, &m_stg_m, &m_stg_p) != 0) return 1;
        std::memcpy(cmv_ubo_p, &ubo_data, sizeof(ubo_data));
        std::fill_n(static_cast<float*>(d_stg_p), cw * ch, z_val);

        VkSamplerCreateInfo sci2{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        VkSampler samp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateSampler(dev, &sci2, nullptr, &samp));

        VkDescriptorSetLayoutBinding bindings[4]{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = 4;
        dslci.pBindings = bindings;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

        VkShaderModule cmv_mod = VK_NULL_HANDLE;
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = cmv_code.size() * 4;
        smci.pCode = cmv_code.data();
        VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &cmv_mod));
        VkComputePipelineCreateInfo cpci2{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci2.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                       VK_SHADER_STAGE_COMPUTE_BIT, cmv_mod, "main", nullptr};
        cpci2.layout = pl;
        VkPipeline cmv_pipe = VK_NULL_HANDLE;
        VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci2, nullptr, &cmv_pipe));

        VkDescriptorPoolSize psizes[3] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2},
                                          {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
                                          {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}};
        VkDescriptorPool dp = VK_NULL_HANDLE;
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1;
        dpci.poolSizeCount = 3;
        dpci.pPoolSizes = psizes;
        VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dp));
        VkDescriptorSet ds_set = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dp;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds_set));

        VkDescriptorImageInfo di0{samp, d_view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo db1{cmv_ubo, 0, sizeof(CmvUbo)};
        VkDescriptorImageInfo di2{VK_NULL_HANDLE, m_view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di3{samp, d_view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet wds[4]{};
        wds[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_set, 0, 0, 1,
                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &di0, nullptr, nullptr};
        wds[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_set, 1, 0, 1,
                  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &db1, nullptr};
        wds[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_set, 2, 0, 1,
                  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &di2, nullptr, nullptr};
        wds[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_set, 3, 0, 1,
                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &di3, nullptr, nullptr};
        vkUpdateDescriptorSets(dev, 4, wds, 0, nullptr);

        VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        auto tr2 = [&](VkImage img, VkImageLayout o, VkImageLayout n) {
            VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
            b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
            b.oldLayout = o;
            b.newLayout = n;
            b.image = img;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            di.imageMemoryBarrierCount = 1;
            di.pImageMemoryBarriers = &b;
            vkCmdPipelineBarrier2(cmd, &di);
        };
        tr2(d_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {cw, ch, 1};
        vkCmdCopyBufferToImage(cmd, d_stg, d_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
        tr2(d_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
        tr2(m_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cmv_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds_set, 0, nullptr);
        vkCmdDispatch(cmd, (cw + 7) / 8, (ch + 7) / 8, 1);
        tr2(m_img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        vkCmdCopyImageToBuffer(cmd, m_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, m_stg, 1, &bic);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si2{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si2.commandBufferCount = 1;
        si2.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si2, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(dev, 1, &fence));

        const uint16_t* mv_h = static_cast<const uint16_t*>(m_stg_p) + (px_y * cw + px_x) * 2;
        const float mv_x = HalfToFloat(mv_h[0]);
        const float mv_y = HalfToFloat(mv_h[1]);
        // fsr3_backend applies mv_sign = -1.0f so mv_for_fsr = (-mv_x, -mv_y).
        const float mv_fsr_x = -mv_x;
        const float mv_fsr_y = -mv_y;

        const float cur_px_x = static_cast<float>(px_x) + 0.5f - vs_jx;
        const float cur_px_y = static_cast<float>(px_y) + 0.5f - vs_jy;
        const float ndc_x = (cur_px_x / static_cast<float>(cw)) * 2.0f - 1.0f;
        const float ndc_y = (cur_px_y / static_cast<float>(ch)) * 2.0f - 1.0f;
        const float wx = invP[0] * ndc_x;
        const float wy = invP[5] * ndc_y;
        const float wz = invP[14];
        const float ww = invP[11] * z_val + invP[15];
        const float vx_w = wx / ww, vy_w = wy / ww, vz_w = wz / ww;
        const float pc_x = prev_vp[0] * vx_w + prev_vp[12];
        const float pc_y = prev_vp[5] * vy_w + prev_vp[13];
        const float pc_w = prev_vp[11] * vz_w;
        const float prev_px_x = ((pc_x / pc_w) * 0.5f + 0.5f) * static_cast<float>(cw);
        const float prev_px_y = ((pc_y / pc_w) * 0.5f + 0.5f) * static_cast<float>(ch);
        const float err_x = std::fabs((cur_px_x + mv_fsr_x) - prev_px_x);
        const float err_y = std::fabs((cur_px_y + mv_fsr_y) - prev_px_y);
        std::printf("camera_mv_gpu_test: mv=(%.5f,%.5f) mv_fsr=(%.5f,%.5f) err=(%.5f,%.5f)\n",
                    mv_x, mv_y, mv_fsr_x, mv_fsr_y, err_x, err_y);
        if (err_x > 0.01f || err_y > 0.01f) {
            std::fprintf(stderr, "FAIL: camera_mv.comp numeric GPU test err=(%.5f,%.5f)\n", err_x, err_y);
            return 1;
        }

        vkDestroyDescriptorPool(dev, dp, nullptr);
        vkDestroyPipeline(dev, cmv_pipe, nullptr);
        vkDestroyShaderModule(dev, cmv_mod, nullptr);
        vkDestroyPipelineLayout(dev, pl, nullptr);
        vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        vkDestroySampler(dev, samp, nullptr);
        vkUnmapMemory(dev, cmv_ubo_m); vkFreeMemory(dev, cmv_ubo_m, nullptr); vkDestroyBuffer(dev, cmv_ubo, nullptr);
        vkUnmapMemory(dev, d_stg_m); vkFreeMemory(dev, d_stg_m, nullptr); vkDestroyBuffer(dev, d_stg, nullptr);
        vkUnmapMemory(dev, m_stg_m); vkFreeMemory(dev, m_stg_m, nullptr); vkDestroyBuffer(dev, m_stg, nullptr);
        vkDestroyImageView(dev, d_view, nullptr); vkDestroyImage(dev, d_img, nullptr); vkFreeMemory(dev, d_mem, nullptr);
        vkDestroyImageView(dev, m_view, nullptr); vkDestroyImage(dev, m_img, nullptr); vkFreeMemory(dev, m_mem, nullptr);
    } else if (clear_attach_and_image) {
        // Measure GPU cost of a 960x540 D32_SFLOAT_S8_UINT vkCmdCopyImage.
        VkPhysicalDeviceProperties pd_props{};
        vkGetPhysicalDeviceProperties(phys, &pd_props);
        auto mk_d32s8 = [&](VkImageUsageFlags usage, VkImage* out_i, VkDeviceMemory* out_m) -> int {
            VkImageCreateInfo ici2{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ici2.imageType = VK_IMAGE_TYPE_2D;
            ici2.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
            ici2.extent = {1920, 1080, 1};
            ici2.mipLevels = 1;
            ici2.arrayLayers = 1;
            ici2.samples = VK_SAMPLE_COUNT_1_BIT;
            ici2.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici2.usage = usage;
            VK_CHECK(vkCreateImage(dev, &ici2, nullptr, out_i));
            VkMemoryRequirements mr{};
            vkGetImageMemoryRequirements(dev, *out_i, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.allocationSize = mr.size;
            mai.memoryTypeIndex =
                FindMemType(mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, out_m));
            VK_CHECK(vkBindImageMemory(dev, *out_i, *out_m, 0));
            return 0;
        };
        VkImage d_src = VK_NULL_HANDLE, d_dst = VK_NULL_HANDLE;
        VkDeviceMemory d_src_m = VK_NULL_HANDLE, d_dst_m = VK_NULL_HANDLE;
        if (mk_d32s8(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                     &d_src, &d_src_m) != 0 ||
            mk_d32s8(VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, &d_dst,
                     &d_dst_m) != 0) {
            return 1;
        }
        VkQueryPool qp = VK_NULL_HANDLE;
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 2;
        VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qp));

        auto run_copy_bench = [&](bool timed, double* out_us) -> int {
            VK_CHECK(vkResetCommandBuffer(cmd, 0));
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            if (timed) {
                vkCmdResetQueryPool(cmd, qp, 0, 2);
            }
            VkImageMemoryBarrier2 b[2]{};
            for (int i = 0; i < 2; ++i) {
                b[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                b[i].srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                b[i].srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
                b[i].dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                b[i].dstAccessMask =
                    i == 0 ? VK_ACCESS_2_TRANSFER_READ_BIT : VK_ACCESS_2_TRANSFER_WRITE_BIT;
                b[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b[i].newLayout = i == 0 ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                                        : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b[i].image = i == 0 ? d_src : d_dst;
                b[i].subresourceRange = {
                    VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
            }
            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            di.imageMemoryBarrierCount = 2;
            di.pImageMemoryBarriers = b;
            vkCmdPipelineBarrier2(cmd, &di);
            if (timed) {
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, qp, 0);
            }
            VkImageCopy reg{};
            reg.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, 1};
            reg.dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, 1};
            reg.extent = {960, 540, 1};
            constexpr uint32_t kIters = 20;
            for (uint32_t it = 0; it < (timed ? kIters : 2u); ++it) {
                vkCmdCopyImage(cmd, d_src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, d_dst,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
            }
            if (timed) {
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, qp, 1);
            }
            VK_CHECK(vkEndCommandBuffer(cmd));
            VkSubmitInfo si2{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si2.commandBufferCount = 1;
            si2.pCommandBuffers = &cmd;
            VK_CHECK(vkQueueSubmit(queue, 1, &si2, fence));
            VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
            VK_CHECK(vkResetFences(dev, 1, &fence));
            if (timed) {
                uint64_t ts[2]{};
                VK_CHECK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
                const double ns =
                    static_cast<double>(ts[1] - ts[0]) * pd_props.limits.timestampPeriod;
                *out_us = (ns / 1000.0) / static_cast<double>(kIters);
            }
            return 0;
        };
        double copy_us = 0.0;
        if (run_copy_bench(false, &copy_us) != 0 || run_copy_bench(true, &copy_us) != 0) {
            return 1;
        }
        std::printf("depth_copy_960x540_d32s8_us=%.3f\n", copy_us);
        vkDestroyQueryPool(dev, qp, nullptr);
        vkDestroyImage(dev, d_dst, nullptr);
        vkFreeMemory(dev, d_dst_m, nullptr);
        vkDestroyImage(dev, d_src, nullptr);
        vkFreeMemory(dev, d_src_m, nullptr);
    } else if (!preclear_depth && !menu_clear_only) {
        // Check memory values on moving striped box interior at frame 15:
    // Box center at frame 15: view_x = 0.6 -> display x = 374, box spans x=[347..401].
    // With object MVs, stripes remain sharp (high contrast between bright=1.0 and dark=0.1);
    // with camera-only MVs, wrong reprojection smears the stripes and collapses contrast.
    const uint16_t* px = reinterpret_cast<const uint16_t*>(rb_ptr);
    float max_trail_err = 0.0f;
    double sum_trail_err = 0.0;
    uint32_t trail_count = 0;
    float min_luma = 10.0f;
    float max_luma = 0.0f;
    for (uint32_t y = 175; y < 185; ++y) {
        for (uint32_t x = 335; x < 413; ++x) {
            const uint16_t* p = px + (y * W + x) * 4;
            const float r = HalfToFloat(p[0]);
            min_luma = std::min(min_luma, r);
            max_luma = std::max(max_luma, r);
            // Expected local_x in [-1, 1]: (x - 374) / 54.0
            const float lx = (static_cast<float>(x) + 0.5f - 374.0f) / 54.0f;
            const float expected = 0.55f + 0.45f * std::sin(lx * 9.0f);
            const float err = std::fabs(r - expected);
            max_trail_err = std::max(max_trail_err, err);
            sum_trail_err += err;
            ++trail_count;
        }
    }
        std::printf("fsr_inputs trail_max_err=%.6f trail_mean_err=%.6f contrast=%.6f\n",
                    max_trail_err, sum_trail_err / std::max(1u, trail_count), max_luma - min_luma);
    }

    VK_CHECK(vkDeviceWaitIdle(dev));
    if (obj_mv_ring) {
        vkDestroyImageView(dev, aux_dep_v, nullptr);
        vkDestroyImage(dev, aux_dep, nullptr);
        vkFreeMemory(dev, aux_dep_m, nullptr);
        vkDestroyImageView(dev, aux_mv_v, nullptr);
        vkDestroyImage(dev, aux_mv, nullptr);
        vkFreeMemory(dev, aux_mv_m, nullptr);
        vkDestroyImageView(dev, aux_col_v, nullptr);
        vkDestroyImage(dev, aux_col, nullptr);
        vkFreeMemory(dev, aux_col_m, nullptr);
    }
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
    vkDestroyPipeline(dev, trans_pipe, nullptr);
    if (add_pipe != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev, add_pipe, nullptr);
    }
    if (skin_pipe != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev, skin_pipe, nullptr);
    }
    vkDestroyPipeline(dev, mrt_pipe, nullptr);
    vkDestroyShaderModule(dev, trans_fs_mod, nullptr);
    vkDestroyShaderModule(dev, fs_mod, nullptr);
    vkDestroyShaderModule(dev, vs_mod, nullptr);
    vkUnmapMemory(dev, rb_mem);
    vkFreeMemory(dev, rb_mem, nullptr);
    vkDestroyBuffer(dev, rb_buf, nullptr);
    vkDestroyImageView(dev, scene_dep_view, nullptr);
    vkDestroyImage(dev, scene_dep, nullptr);
    vkFreeMemory(dev, scene_dep_mem, nullptr);
    vkDestroyImageView(dev, scene_mv_view, nullptr);
    vkDestroyImage(dev, scene_mv, nullptr);
    vkFreeMemory(dev, scene_mv_mem, nullptr);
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
