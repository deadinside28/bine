// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
#include "drs_spirv.h"

#include <vulkan/vulkan.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define VK_CHECK(x)                                                                          \
    do {                                                                                     \
        VkResult err = (x);                                                                  \
        if (err != VK_SUCCESS) {                                                             \
            fprintf(stderr, "VK_CHECK failed at %s:%d: err=%d\n", __FILE__, __LINE__,        \
                    (int)err);                                                               \
            exit(1);                                                                         \
        }                                                                                    \
    } while (0)

struct TableEntry {
    uint64_t hash;
    float scale_x;
    float scale_y;
};

struct TableBufData {
    uint32_t count;
    uint32_t generation;
    uint32_t pad0;
    uint32_t pad1;
    TableEntry entries[64];
};

struct PushDataLayout {
    uint32_t set_heap_offset;
    float inv_w;
    float inv_h;
};

static uint32_t fnv1a_words(const uint32_t* words, uint32_t n) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < n; ++i) {
        h ^= words[i];
        h *= 16777619u;
    }
    return h;
}

static uint64_t fnv1a_words64(const uint32_t* words, uint32_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint32_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(words[i]);
        h *= 0x100000001b3ull;
    }
    return h;
}

static std::vector<uint32_t> read_spv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        fprintf(stderr, "Failed to open SPIR-V: %s\n", path);
        exit(1);
    }
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<uint32_t> buf(sz / 4);
    f.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

static void write_spv(const char* path, const std::vector<uint32_t>& words) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        fprintf(stderr, "Failed to write SPIR-V: %s\n", path);
        exit(1);
    }
    f.write(reinterpret_cast<const char*>(words.data()), words.size() * 4);
}

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t typeBits,
                              VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) {
            return i;
        }
    }
    fprintf(stderr, "No matching memory type for req=0x%x\n", req);
    exit(1);
}

struct BufferAlloc {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceAddress bda = 0;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

static BufferAlloc create_buffer(VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp,
                                 VkDeviceSize size, VkBufferUsageFlags usage,
                                 VkMemoryPropertyFlags memProps, bool mapIt) {
    BufferAlloc out;
    out.size = size;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &out.buf));

    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, out.buf, &mr);

    VkMemoryAllocateFlagsInfo mafi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    mafi.flags = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)
                     ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT
                     : 0;

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.pNext = mafi.flags ? &mafi : nullptr;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, memProps);
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &out.mem));
    VK_CHECK(vkBindBufferMemory(dev, out.buf, out.mem, 0));

    if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) {
        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bdai.buffer = out.buf;
        out.bda = vkGetBufferDeviceAddress(dev, &bdai);
    }
    if (mapIt) {
        VK_CHECK(vkMapMemory(dev, out.mem, 0, size, 0, &out.mapped));
    }
    return out;
}

struct ImageAlloc {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
};

static ImageAlloc create_image(VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp,
                               uint32_t w, uint32_t h, VkImageUsageFlags usage, bool makeView) {
    ImageAlloc out;
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(dev, &ici, nullptr, &out.img));

    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(dev, out.img, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex =
        find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &out.mem));
    VK_CHECK(vkBindImageMemory(dev, out.img, out.mem, 0));

    out.viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    out.viewInfo.image = out.img;
    out.viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    out.viewInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
    out.viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (makeView) {
        VK_CHECK(vkCreateImageView(dev, &out.viewInfo, nullptr, &out.view));
    }
    return out;
}

static VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) {
    if (a <= 1) return v;
    return (v + a - 1) & ~(a - 1);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <tri.vert.spv> <gradient.frag.spv> <patched_out.spv>\n",
                argv[0]);
        return 2;
    }

    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = "heap_spirv";
    appInfo.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &appInfo;
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t gpuCount = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &gpuCount, nullptr));
    std::vector<VkPhysicalDevice> gpus(gpuCount);
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &gpuCount, gpus.data()));
    VkPhysicalDevice phys = gpus[0];

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);
    printf("Device: %s (driverVersion=0x%x, timestampPeriod=%.3f ns)\n", props.deviceName,
           props.driverVersion, props.limits.timestampPeriod);

    VkPhysicalDeviceDescriptorHeapPropertiesEXT heapProps{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &heapProps;
    vkGetPhysicalDeviceProperties2(phys, &props2);

    uint32_t qfCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfCount);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, qfs.data());
    uint32_t gfxQf = 0;
    for (uint32_t i = 0; i < qfCount; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            gfxQf = i;
            break;
        }
    }

    float qPrio = 1.0f;
    VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    dqci.queueFamilyIndex = gfxQf;
    dqci.queueCount = 1;
    dqci.pQueuePriorities = &qPrio;

    VkPhysicalDeviceDescriptorHeapFeaturesEXT heapFeat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT};
    heapFeat.descriptorHeap = VK_TRUE;

    VkPhysicalDeviceMaintenance5FeaturesKHR m5Feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR};
    m5Feat.maintenance5 = VK_TRUE;
    m5Feat.pNext = &heapFeat;

    VkPhysicalDeviceVulkan13Features v13Feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    v13Feat.dynamicRendering = VK_TRUE;
    v13Feat.synchronization2 = VK_TRUE;
    v13Feat.pNext = &m5Feat;

    VkPhysicalDeviceVulkan12Features v12Feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    v12Feat.bufferDeviceAddress = VK_TRUE;
    v12Feat.pNext = &v13Feat;

    VkPhysicalDeviceFeatures2 feats2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    feats2.features.shaderInt64 = VK_TRUE;
    feats2.pNext = &v12Feat;

    const char* exts[] = {
        VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME,
        VK_KHR_MAINTENANCE_5_EXTENSION_NAME,
    };

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &feats2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &dqci;
    dci.enabledExtensionCount = 2;
    dci.ppEnabledExtensionNames = exts;
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, gfxQf, 0, &queue);

    auto pfnGetPhysicalDeviceDescriptorSizeEXT =
        reinterpret_cast<PFN_vkGetPhysicalDeviceDescriptorSizeEXT>(
            vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceDescriptorSizeEXT"));
    auto pfnWriteSamplerDescriptorsEXT = reinterpret_cast<PFN_vkWriteSamplerDescriptorsEXT>(
        vkGetDeviceProcAddr(dev, "vkWriteSamplerDescriptorsEXT"));
    auto pfnWriteResourceDescriptorsEXT = reinterpret_cast<PFN_vkWriteResourceDescriptorsEXT>(
        vkGetDeviceProcAddr(dev, "vkWriteResourceDescriptorsEXT"));
    auto pfnCmdBindSamplerHeapEXT = reinterpret_cast<PFN_vkCmdBindSamplerHeapEXT>(
        vkGetDeviceProcAddr(dev, "vkCmdBindSamplerHeapEXT"));
    auto pfnCmdBindResourceHeapEXT = reinterpret_cast<PFN_vkCmdBindResourceHeapEXT>(
        vkGetDeviceProcAddr(dev, "vkCmdBindResourceHeapEXT"));
    auto pfnCmdPushDataEXT =
        reinterpret_cast<PFN_vkCmdPushDataEXT>(vkGetDeviceProcAddr(dev, "vkCmdPushDataEXT"));

    const VkDeviceSize samplerSize =
        pfnGetPhysicalDeviceDescriptorSizeEXT(phys, VK_DESCRIPTOR_TYPE_SAMPLER);
    const VkDeviceSize sampledImgSize =
        pfnGetPhysicalDeviceDescriptorSizeEXT(phys, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
    const uint32_t imgDwords = static_cast<uint32_t>(sampledImgSize / 4);
    printf("samplerSize=%llu, sampledImgSize=%llu (%u dwords)\n",
           (unsigned long long)samplerSize, (unsigned long long)sampledImgSize, imgDwords);

    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);

    // Create TableBuf (N=64 capacity)
    BufferAlloc tableBuf = create_buffer(
        dev, mp, sizeof(TableBufData),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    auto* tbl = reinterpret_cast<TableBufData*>(tableBuf.mapped);
    memset(tbl, 0, sizeof(*tbl));

    // Rewrite gradient.frag using DrsSpirv::RewriteHeapTable!
    std::vector<uint32_t> vertSpv = read_spv(argv[1]);
    std::vector<uint32_t> fragSpv = read_spv(argv[2]);
    std::vector<uint64_t> eligible = {(1ull << 32) | 0u};
    BineShaderMods::DrsSpirv::HeapRewriteResult rw =
        BineShaderMods::DrsSpirv::RewriteHeapTable(fragSpv.data(), fragSpv.size() * 4,
                                                   tableBuf.bda, imgDwords, 2u, 0u, &eligible,
                                                   false /* frag_coord_is_render_space */, false);
    if (!rw.modified || rw.patched_bindings.size() != 1 || rw.patched_samples != 1) {
        fprintf(stderr, "RewriteHeapTable failed: modified=%d bindings=%zu samples=%u\n",
                rw.modified ? 1 : 0, rw.patched_bindings.size(), rw.patched_samples);
        return 1;
    }
    write_spv(argv[3], rw.words);
    printf("RewriteHeapTable OK: %zu -> %zu words, patched_bindings=%zu, patched_samples=%u\n",
           fragSpv.size(), rw.words.size(), rw.patched_bindings.size(), rw.patched_samples);

    BineShaderMods::DrsSpirv::HeapRewriteResult rwScalar =
        BineShaderMods::DrsSpirv::RewriteHeapTable(fragSpv.data(), fragSpv.size() * 4,
                                                   tableBuf.bda, imgDwords, 2u, 0u, &eligible,
                                                   false /* frag_coord_is_render_space */, true);
    if (!rwScalar.modified || rwScalar.patched_bindings.size() != 1) {
        fprintf(stderr, "RewriteHeapTable(scalarize) failed\n");
        return 1;
    }
    if (argc >= 5) {
        write_spv(argv[4], rwScalar.words);
    }

    BineShaderMods::DrsSpirv::HeapRewriteResult rw32 =
        BineShaderMods::DrsSpirv::RewriteHeapTable(fragSpv.data(), fragSpv.size() * 4,
                                                   tableBuf.bda, imgDwords, 2u, 0u, &eligible,
                                                   false /* frag_coord_is_render_space */, false,
                                                   false /* use_hash64 */);
    if (!rw32.modified || rw32.patched_bindings.size() != 1) {
        fprintf(stderr, "RewriteHeapTable(32-bit fallback) failed\n");
        return 1;
    }
    printf("Instruction count delta (64-bit vs 32-bit): %zu -> %zu words (%+zd words)\n",
           rw32.words.size(), rw.words.size(),
           static_cast<ssize_t>(rw.words.size()) - static_cast<ssize_t>(rw32.words.size()));

    // Create two 64x64 gradient images (R = x/64, G = y/64, B = 0, A = 1)
    const uint32_t texW = 64, texH = 64;
    ImageAlloc imgA = create_image(
        dev, mp, texW, texH, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, false);
    ImageAlloc imgB = create_image(
        dev, mp, texW, texH, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, false);
    ImageAlloc fbColor = create_image(
        dev, mp, texW, texH,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, true);
    ImageAlloc benchColor = create_image(
        dev, mp, 1920, 1080, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, true);

    const VkDeviceSize gradBytes = texW * texH * 4;
    BufferAlloc staging = create_buffer(
        dev, mp, gradBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    auto* pix = reinterpret_cast<uint8_t*>(staging.mapped);
    for (uint32_t y = 0; y < texH; ++y) {
        for (uint32_t x = 0; x < texW; ++x) {
            const size_t idx = (y * texW + x) * 4;
            pix[idx + 0] = static_cast<uint8_t>((x * 255u) / (texW - 1));
            pix[idx + 1] = static_cast<uint8_t>((y * 255u) / (texH - 1));
            pix[idx + 2] = 0u;
            pix[idx + 3] = 255u;
        }
    }
    BufferAlloc readback = create_buffer(
        dev, mp, gradBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);

    // Heaps
    const VkDeviceSize samplerHeapSize =
        align_up(heapProps.minSamplerHeapReservedRange + samplerSize * 4, 256);
    const VkDeviceSize resourceHeapSize =
        align_up(heapProps.minResourceHeapReservedRange + 4096, 256);

    BufferAlloc samplerHeap = create_buffer(
        dev, mp, samplerHeapSize,
        VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        true);
    BufferAlloc resourceHeap = create_buffer(
        dev, mp, resourceHeapSize,
        VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        true);

    VkSamplerCreateInfo sampInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampInfo.magFilter = VK_FILTER_NEAREST;
    sampInfo.minFilter = VK_FILTER_NEAREST;
    sampInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkHostAddressRangeEXT sampRange{
        reinterpret_cast<uint8_t*>(samplerHeap.mapped) + heapProps.minSamplerHeapReservedRange,
        static_cast<size_t>(samplerSize)};
    VK_CHECK(pfnWriteSamplerDescriptorsEXT(dev, 1, &sampInfo, &sampRange));

    const uint32_t bindingHeapOffset = 64;
    const uint32_t setOffsetA = static_cast<uint32_t>(
        align_up(heapProps.minResourceHeapReservedRange + 256,
                 std::max<VkDeviceSize>(heapProps.resourceHeapAlignment, 64)));
    const uint32_t setOffsetB = static_cast<uint32_t>(
        align_up(setOffsetA + 256, std::max<VkDeviceSize>(heapProps.resourceHeapAlignment, 64)));

    std::vector<uint32_t> descWordsA(imgDwords, 0);
    std::vector<uint32_t> descWordsB(imgDwords, 0);
    VkImageDescriptorInfoEXT imgDescA{VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT};
    imgDescA.pView = &imgA.viewInfo;
    imgDescA.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkResourceDescriptorInfoEXT resInfoA{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
    resInfoA.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    resInfoA.data.pImage = &imgDescA;
    VkHostAddressRangeEXT resRangeA{descWordsA.data(), static_cast<size_t>(sampledImgSize)};
    VK_CHECK(pfnWriteResourceDescriptorsEXT(dev, 1, &resInfoA, &resRangeA));

    VkImageDescriptorInfoEXT imgDescB{VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT};
    imgDescB.pView = &imgB.viewInfo;
    imgDescB.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkResourceDescriptorInfoEXT resInfoB{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
    resInfoB.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    resInfoB.data.pImage = &imgDescB;
    VkHostAddressRangeEXT resRangeB{descWordsB.data(), static_cast<size_t>(sampledImgSize)};
    VK_CHECK(pfnWriteResourceDescriptorsEXT(dev, 1, &resInfoB, &resRangeB));

    memcpy(reinterpret_cast<uint8_t*>(resourceHeap.mapped) + setOffsetA + bindingHeapOffset,
           descWordsA.data(), sampledImgSize);
    memcpy(reinterpret_cast<uint8_t*>(resourceHeap.mapped) + setOffsetB + bindingHeapOffset,
           descWordsB.data(), sampledImgSize);

    const uint64_t hashA = fnv1a_words64(descWordsA.data(), imgDwords);
    const uint64_t hashB = fnv1a_words64(descWordsB.data(), imgDwords);
    const uint32_t hashA32 = fnv1a_words(descWordsA.data(), imgDwords);

    // Construct a descriptor whose 32-bit FNV-1a hash collides with descWordsA,
    // while its 64-bit FNV-1a hash differs.
    std::vector<uint32_t> colliderWords = descWordsA;
    if (imgDwords >= 2) {
        const uint32_t h0 = fnv1a_words(colliderWords.data(), imgDwords - 2);
        const uint32_t h1_orig = (h0 ^ descWordsA[imgDwords - 2]) * 16777619u;
        colliderWords[imgDwords - 2] ^= 1u;
        const uint32_t h1_coll = (h0 ^ colliderWords[imgDwords - 2]) * 16777619u;
        colliderWords[imgDwords - 1] = (h1_orig ^ descWordsA[imgDwords - 1]) ^ h1_coll;
    }
    const uint32_t collider32 = fnv1a_words(colliderWords.data(), imgDwords);
    const uint64_t collider64 = fnv1a_words64(colliderWords.data(), imgDwords);
    if (collider32 != hashA32 || collider64 == hashA) {
        fprintf(stderr, "32-bit collision construction failed: 32=(0x%08x vs 0x%08x) 64=(0x%016llx vs 0x%016llx)\n",
                collider32, hashA32, (unsigned long long)collider64, (unsigned long long)hashA);
        return 1;
    }
    printf("hashA=0x%016llx, hashB=0x%016llx, collider64=0x%016llx (32-bit=0x%08x)\n",
           (unsigned long long)hashA, (unsigned long long)hashB,
           (unsigned long long)collider64, hashA32);

    // First verify 32-bit collision is distinguished: table has collider64 -> (0.25, 0.25).
    // Draw A must NOT match collider64 (must sample at scale 1.0 -> ~128,128).
    tbl->count = 1;
    tbl->entries[0] = TableEntry{collider64, 0.25f, 0.25f};

    auto make_shader = [&](const std::vector<uint32_t>& code) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = code.size() * 4;
        smci.pCode = code.data();
        VkShaderModule mod = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &mod));
        return mod;
    };

    VkShaderModule vsMod = make_shader(vertSpv);
    VkShaderModule fsPlainMod = make_shader(fragSpv);
    VkShaderModule fsPatchedMod = make_shader(rw.words);
    VkShaderModule fsScalarMod = make_shader(rwScalar.words);

    // Original mappings + extended mappings (mimicking BuildHeapExtendedStagePnext)
    std::vector<VkDescriptorSetAndBindingMappingEXT> baseMaps(2);
    baseMaps[0].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
    baseMaps[0].descriptorSet = 0;
    baseMaps[0].firstBinding = 0;
    baseMaps[0].bindingCount = 1;
    baseMaps[0].resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLER_BIT_EXT;
    baseMaps[0].source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT;
    baseMaps[0].sourceData.constantOffset.heapOffset =
        static_cast<uint32_t>(heapProps.minSamplerHeapReservedRange);
    baseMaps[0].sourceData.constantOffset.heapArrayStride = static_cast<uint32_t>(samplerSize);

    baseMaps[1].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
    baseMaps[1].descriptorSet = 1;
    baseMaps[1].firstBinding = 0;
    baseMaps[1].bindingCount = 1;
    baseMaps[1].resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT_EXT;
    baseMaps[1].source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT;
    baseMaps[1].sourceData.pushIndex.heapOffset = bindingHeapOffset;
    baseMaps[1].sourceData.pushIndex.pushOffset = 0;
    baseMaps[1].sourceData.pushIndex.heapIndexStride = 1;
    baseMaps[1].sourceData.pushIndex.heapArrayStride = static_cast<uint32_t>(sampledImgSize);

    std::vector<VkDescriptorSetAndBindingMappingEXT> extMaps = baseMaps;
    {
        const auto& pb = rw.patched_bindings[0];
        VkDescriptorSetAndBindingMappingEXT ext{};
        ext.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
        ext.descriptorSet = pb.synth_set;
        ext.firstBinding = pb.synth_binding;
        ext.bindingCount = 1;
        ext.resourceMask = VK_SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT_EXT;
        ext.source = VK_DESCRIPTOR_MAPPING_SOURCE_RESOURCE_HEAP_DATA_EXT;
        ext.sourceData.heapData.heapOffset = baseMaps[1].sourceData.pushIndex.heapOffset;
        ext.sourceData.heapData.pushOffset = baseMaps[1].sourceData.pushIndex.pushOffset;
        extMaps.push_back(ext);
    }

    VkShaderDescriptorSetAndBindingMappingInfoEXT mapBaseInfo{
        VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
    mapBaseInfo.mappingCount = static_cast<uint32_t>(baseMaps.size());
    mapBaseInfo.pMappings = baseMaps.data();

    VkShaderDescriptorSetAndBindingMappingInfoEXT mapExtInfo{
        VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
    mapExtInfo.mappingCount = static_cast<uint32_t>(extMaps.size());
    mapExtInfo.pMappings = extMaps.data();

    auto create_pipe = [&](VkShaderModule fsMod,
                           const VkShaderDescriptorSetAndBindingMappingInfoEXT* mapInfo) {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vsMod;
        stages[0].pName = "main";

        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].pNext = mapInfo;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fsMod;
        stages[1].pName = "main";

        VkPipelineVertexInputStateCreateInfo vi{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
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
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xf;
        VkPipelineColorBlendStateCreateInfo cb{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;
        VkDynamicState dynStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{
            VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dyn.dynamicStateCount = 2;
        dyn.pDynamicStates = dynStates;

        VkFormat colorFmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkPipelineRenderingCreateInfo rend{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        rend.colorAttachmentCount = 1;
        rend.pColorAttachmentFormats = &colorFmt;

        VkPipelineCreateFlags2CreateInfo flags2{
            VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
        flags2.pNext = &rend;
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
        gpci.pColorBlendState = &cb;
        gpci.pDynamicState = &dyn;
        gpci.layout = VK_NULL_HANDLE;

        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe));
        return pipe;
    };

    VkPipeline pipePlain = create_pipe(fsPlainMod, &mapBaseInfo);
    VkPipeline pipePatched = create_pipe(fsPatchedMod, &mapExtInfo);
    VkPipeline pipeScalar = create_pipe(fsScalarMod, &mapExtInfo);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = gfxQf;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cmdPool));

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VkQueryPool qp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qp));

    // Upload gradient to imgA and imgB
    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

    auto barrier_img = [&](VkImage img, VkImageLayout oldL, VkImageLayout newL,
                           VkPipelineStageFlags2 srcS, VkAccessFlags2 srcA,
                           VkPipelineStageFlags2 dstS, VkAccessFlags2 dstA) {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = srcS;
        b.srcAccessMask = srcA;
        b.dstStageMask = dstS;
        b.dstAccessMask = dstA;
        b.oldLayout = oldL;
        b.newLayout = newL;
        b.image = img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &di);
    };

    for (VkImage im : {imgA.img, imgB.img}) {
        barrier_img(im, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {texW, texH, 1};
        vkCmdCopyBufferToImage(cmd, staging.buf, im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                               &bic);
        barrier_img(im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }

    auto draw_and_readback = [&](uint32_t setOffset, uint8_t* outRgbaAtCenter) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

        barrier_img(fbColor.img, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        VkBindHeapInfoEXT bindSamp{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT};
        bindSamp.heapRange = {samplerHeap.bda, samplerHeap.size};
        bindSamp.reservedRangeOffset = 0;
        bindSamp.reservedRangeSize = heapProps.minSamplerHeapReservedRange;
        pfnCmdBindSamplerHeapEXT(cmd, &bindSamp);

        VkBindHeapInfoEXT bindRes{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT};
        bindRes.heapRange = {resourceHeap.bda, resourceHeap.size};
        bindRes.reservedRangeOffset = 0;
        bindRes.reservedRangeSize = heapProps.minResourceHeapReservedRange;
        pfnCmdBindResourceHeapEXT(cmd, &bindRes);

        VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        att.imageView = fbColor.view;
        att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.clearValue.color = {{0.f, 0.f, 0.f, 0.f}};

        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {texW, texH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &att;

        vkCmdBeginRendering(cmd, &ri);
        VkViewport vp{0.f, 0.f, static_cast<float>(texW), static_cast<float>(texH), 0.f, 1.f};
        VkRect2D sc{{0, 0}, {texW, texH}};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipePatched);

        PushDataLayout pc{setOffset, 1.0f / texW, 1.0f / texH};
        VkPushDataInfoEXT pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
        pdi.offset = 0;
        pdi.data.address = &pc;
        pdi.data.size = sizeof(pc);
        pfnCmdPushDataEXT(cmd, &pdi);

        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);

        barrier_img(fbColor.img, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT);

        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {texW, texH, 1};
        vkCmdCopyImageToBuffer(cmd, fbColor.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               readback.buf, 1, &bic);

        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));

        const uint8_t* rb = reinterpret_cast<const uint8_t*>(readback.mapped);
        const size_t center = (32u * texW + 32u) * 4;
        memcpy(outRgbaAtCenter, rb + center, 4);
    };

    VK_CHECK(vkEndCommandBuffer(cmd));
    {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
    }

    uint8_t rgbaColl[4]{};
    draw_and_readback(setOffsetA, rgbaColl);
    printf("Draw A vs 32-bit collider (must NOT match, scale 1.0) center=(%u,%u,%u,%u) [expected ~128,128,0,255]\n",
           rgbaColl[0], rgbaColl[1], rgbaColl[2], rgbaColl[3]);
    if (std::abs(static_cast<int>(rgbaColl[0]) - 129) > 6 ||
        std::abs(static_cast<int>(rgbaColl[1]) - 129) > 6) {
        fprintf(stderr, "32-bit collision distinction FAILED\n");
        return 1;
    }

    // Now populate TableBuf with hashA -> (0.5, 0.5) alongside collider64 -> (0.25, 0.25).
    tbl->count = 2;
    tbl->entries[1] = TableEntry{hashA, 0.5f, 0.5f};

    uint8_t rgbaA[4]{}, rgbaB[4]{};
    draw_and_readback(setOffsetA, rgbaA);
    draw_and_readback(setOffsetB, rgbaB);
    printf("Draw A (in table, scale 0.5) center=(%u,%u,%u,%u) [expected ~64,64,0,255]\n",
           rgbaA[0], rgbaA[1], rgbaA[2], rgbaA[3]);
    printf("Draw B (not in table, scale 1.0) center=(%u,%u,%u,%u) [expected ~128,128,0,255]\n",
           rgbaB[0], rgbaB[1], rgbaB[2], rgbaB[3]);

    const bool okA = (std::abs(static_cast<int>(rgbaA[0]) - 64) <= 6 &&
                      std::abs(static_cast<int>(rgbaA[1]) - 64) <= 6);
    const bool okB = (std::abs(static_cast<int>(rgbaB[0]) - 129) <= 6 &&
                      std::abs(static_cast<int>(rgbaB[1]) - 129) <= 6);
    if (!okA || !okB) {
        fprintf(stderr, "UV scaling verification FAILED (okA=%d okB=%d)\n", okA, okB);
        return 1;
    }
    printf("UV scaling verification: PASS\n");

    // GPU cost benchmark at 1920x1080
    auto run_bench = [&](VkPipeline pipe, uint32_t setOffset, const char* label) {
        const uint32_t nWarmup = 10;
        const uint32_t nPasses = 200;
        VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

        barrier_img(benchColor.img, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        VkBindHeapInfoEXT bindSamp{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT};
        bindSamp.heapRange = {samplerHeap.bda, samplerHeap.size};
        bindSamp.reservedRangeOffset = 0;
        bindSamp.reservedRangeSize = heapProps.minSamplerHeapReservedRange;
        pfnCmdBindSamplerHeapEXT(cmd, &bindSamp);

        VkBindHeapInfoEXT bindRes{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT};
        bindRes.heapRange = {resourceHeap.bda, resourceHeap.size};
        bindRes.reservedRangeOffset = 0;
        bindRes.reservedRangeSize = heapProps.minResourceHeapReservedRange;
        pfnCmdBindResourceHeapEXT(cmd, &bindRes);

        vkCmdResetQueryPool(cmd, qp, 0, 2);
        VkViewport vp{0.f, 0.f, 1920.f, 1080.f, 0.f, 1.f};
        VkRect2D sc{{0, 0}, {1920, 1080}};

        auto record_pass = [&]() {
            VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            att.imageView = benchColor.view;
            att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, {1920, 1080}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &att;
            vkCmdBeginRendering(cmd, &ri);
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            PushDataLayout pc{setOffset, 1.0f / 1920.0f, 1.0f / 1080.0f};
            VkPushDataInfoEXT pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
            pdi.offset = 0;
            pdi.data.address = &pc;
            pdi.data.size = sizeof(pc);
            pfnCmdPushDataEXT(cmd, &pdi);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
        };

        for (uint32_t i = 0; i < nWarmup; ++i) {
            record_pass();
        }
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 0);
        for (uint32_t i = 0; i < nPasses; ++i) {
            record_pass();
        }
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);

        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));

        uint64_t ts[2]{};
        VK_CHECK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        const double ns = static_cast<double>(ts[1] - ts[0]) * props.limits.timestampPeriod;
        const double usPerPass = (ns / 1000.0) / nPasses;
        printf("Bench %-28s: %.2f us/pass\n", label, usPerPass);
        return usPerPass;
    };

    const double plainUs = run_bench(pipePlain, setOffsetA, "plain (1920x1080)");

    // N=8: hit at index 4, miss
    tbl->count = 8;
    for (uint32_t i = 0; i < 8; ++i) {
        tbl->entries[i] = TableEntry{0xdead000000000000ull + i, 0.5f, 0.5f};
    }
    tbl->entries[4] = TableEntry{hashA, 0.5f, 0.5f};
    const double n8Hit = run_bench(pipePatched, setOffsetA, "base N=8 hit (idx=4)");
    const double n8Miss = run_bench(pipePatched, setOffsetB, "base N=8 miss");
    const double s8Hit = run_bench(pipeScalar, setOffsetA, "scalar N=8 hit (idx=4)");
    const double s8Miss = run_bench(pipeScalar, setOffsetB, "scalar N=8 miss");

    // N=32: hit at index 16, miss
    tbl->count = 32;
    for (uint32_t i = 0; i < 32; ++i) {
        tbl->entries[i] = TableEntry{0xdead000000000000ull + i, 0.5f, 0.5f};
    }
    tbl->entries[16] = TableEntry{hashA, 0.5f, 0.5f};
    const double n32Hit = run_bench(pipePatched, setOffsetA, "base N=32 hit (idx=16)");
    const double n32Miss = run_bench(pipePatched, setOffsetB, "base N=32 miss");
    const double s32Hit = run_bench(pipeScalar, setOffsetA, "scalar N=32 hit (idx=16)");
    const double s32Miss = run_bench(pipeScalar, setOffsetB, "scalar N=32 miss");

    printf("Base   deltas vs plain (%.2f us): N=8 hit +%.2f, N=8 miss +%.2f, N=32 hit +%.2f, N=32 miss +%.2f us/pass\n",
           plainUs, n8Hit - plainUs, n8Miss - plainUs, n32Hit - plainUs, n32Miss - plainUs);
    printf("Scalar deltas vs plain (%.2f us): N=8 hit +%.2f, N=8 miss +%.2f, N=32 hit +%.2f, N=32 miss +%.2f us/pass\n",
           plainUs, s8Hit - plainUs, s8Miss - plainUs, s32Hit - plainUs, s32Miss - plainUs);

    vkDeviceWaitIdle(dev);
    vkDestroyQueryPool(dev, qp, nullptr);
    vkDestroyCommandPool(dev, cmdPool, nullptr);
    vkDestroyPipeline(dev, pipePlain, nullptr);
    vkDestroyPipeline(dev, pipePatched, nullptr);
    vkDestroyPipeline(dev, pipeScalar, nullptr);
    vkDestroyShaderModule(dev, vsMod, nullptr);
    vkDestroyShaderModule(dev, fsPlainMod, nullptr);
    vkDestroyShaderModule(dev, fsPatchedMod, nullptr);
    vkDestroyShaderModule(dev, fsScalarMod, nullptr);
    for (auto* im : {&imgA, &imgB, &fbColor, &benchColor}) {
        if (im->view) vkDestroyImageView(dev, im->view, nullptr);
        vkDestroyImage(dev, im->img, nullptr);
        vkFreeMemory(dev, im->mem, nullptr);
    }
    for (auto* b : {&tableBuf, &staging, &readback, &samplerHeap, &resourceHeap}) {
        if (b->mapped) vkUnmapMemory(dev, b->mem);
        vkDestroyBuffer(dev, b->buf, nullptr);
        vkFreeMemory(dev, b->mem, nullptr);
    }
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return 0;
}
