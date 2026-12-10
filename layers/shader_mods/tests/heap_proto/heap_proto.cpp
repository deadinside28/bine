// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <fstream>
#include <algorithm>
#include <cstdint>

#define VK_CHECK(x) do { \
    VkResult err = (x); \
    if (err != VK_SUCCESS) { \
        fprintf(stderr, "VK_CHECK failed at %s:%d: err=%d\n", __FILE__, __LINE__, (int)err); \
        exit(1); \
    } \
} while (0)

struct TableEntry {
    uint32_t hash;
    float scale_x;
    float scale_y;
    uint32_t pad;
};

struct TableBufData {
    uint32_t count;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    TableEntry entries[32];
};

struct OutBufData {
    float scale_x;
    float scale_y;
    uint32_t computed_hash;
    uint32_t sampled_rgba_u32;
    uint32_t desc_words[16];
};

struct PushDataLayout {
    uint32_t set_heap_offset;
    uint32_t desc_dword_count;
    uint32_t write_out;
    uint32_t pad;
    uint64_t table_bda;
    uint64_t out_bda;
};

static uint32_t fnv1a_words(const uint32_t* words, uint32_t n) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < n; ++i) {
        h ^= words[i];
        h *= 16777619u;
    }
    return h;
}

static std::vector<uint32_t> read_spv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        fprintf(stderr, "Failed to open SPIR-V: %s\n", path);
        exit(1);
    }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint32_t> buf(sz / 4);
    f.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t typeBits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req)
            return i;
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
    mafi.flags = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0;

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
    mai.memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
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
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <tri.vert.spv> <lookup.frag.spv> <plain.frag.spv> <bench_lookup.frag.spv> [unaligned_offset]\n", argv[0]);
        return 2;
    }
    bool testUnaligned = (argc >= 6 && strcmp(argv[5], "--unaligned") == 0);

    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = "heap_proto";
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
    printf("Device: %s (driverVersion=0x%x, timestampPeriod=%.3f ns)\n",
           props.deviceName, props.driverVersion, props.limits.timestampPeriod);

    VkPhysicalDeviceDescriptorHeapPropertiesEXT heapProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &heapProps;
    vkGetPhysicalDeviceProperties2(phys, &props2);

    auto pfnGetDescSize = (PFN_vkGetPhysicalDeviceDescriptorSizeEXT)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceDescriptorSizeEXT");
    if (!pfnGetDescSize) {
        fprintf(stderr, "vkGetPhysicalDeviceDescriptorSizeEXT not found!\n");
        return 1;
    }

    VkDeviceSize sampledImgDescSize = pfnGetDescSize(phys, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
    printf("HeapProps: samplerHeapAlign=%llu resourceHeapAlign=%llu minSamplerReserved=%llu minResourceReserved=%llu\n",
           (unsigned long long)heapProps.samplerHeapAlignment,
           (unsigned long long)heapProps.resourceHeapAlignment,
           (unsigned long long)heapProps.minSamplerHeapReservedRange,
           (unsigned long long)heapProps.minResourceHeapReservedRange);
    printf("DescSizes: sampler=%llu(align=%llu) image=%llu(align=%llu) buffer=%llu(align=%llu) sampledImgSize=%llu maxPushData=%llu\n",
           (unsigned long long)heapProps.samplerDescriptorSize,
           (unsigned long long)heapProps.samplerDescriptorAlignment,
           (unsigned long long)heapProps.imageDescriptorSize,
           (unsigned long long)heapProps.imageDescriptorAlignment,
           (unsigned long long)heapProps.bufferDescriptorSize,
           (unsigned long long)heapProps.bufferDescriptorAlignment,
           (unsigned long long)sampledImgDescSize,
           (unsigned long long)heapProps.maxPushDataSize);

    VkPhysicalDeviceDescriptorHeapFeaturesEXT heapFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT};
    VkPhysicalDeviceVulkan13Features vk13Feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features vk12Feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 feat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    feat2.pNext = &vk12Feat;
    vk12Feat.pNext = &vk13Feat;
    vk13Feat.pNext = &heapFeat;
    vkGetPhysicalDeviceFeatures2(phys, &feat2);
    printf("Features: descriptorHeap=%u bufferDeviceAddress=%u dynamicRendering=%u shaderInt64=%u\n",
           heapFeat.descriptorHeap, vk12Feat.bufferDeviceAddress,
           vk13Feat.dynamicRendering, feat2.features.shaderInt64);
    if (!heapFeat.descriptorHeap) {
        fprintf(stderr, "VK_EXT_descriptor_heap not supported!\n");
        return 1;
    }

    uint32_t qfCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfCount);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, qfs.data());
    uint32_t qf = 0;
    for (uint32_t i = 0; i < qfCount; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { qf = i; break; }
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    const char* devExts[] = {
        VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME,
        VK_KHR_MAINTENANCE_5_EXTENSION_NAME
    };
    VkPhysicalDeviceFeatures enabledCore{};
    enabledCore.shaderInt64 = VK_TRUE;
    VkPhysicalDeviceVulkan12Features enabled12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    enabled12.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceVulkan13Features enabled13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    enabled13.dynamicRendering = VK_TRUE;
    enabled13.synchronization2 = VK_TRUE;
    VkPhysicalDeviceMaintenance5FeaturesKHR enabledM5{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR};
    enabledM5.maintenance5 = VK_TRUE;
    VkPhysicalDeviceDescriptorHeapFeaturesEXT enabledHeap{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT};
    enabledHeap.descriptorHeap = VK_TRUE;
    enabled12.pNext = &enabled13;
    enabled13.pNext = &enabledM5;
    enabledM5.pNext = &enabledHeap;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &enabled12;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2;
    dci.ppEnabledExtensionNames = devExts;
    dci.pEnabledFeatures = &enabledCore;

    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));

    auto pfnWriteSampler = (PFN_vkWriteSamplerDescriptorsEXT)vkGetDeviceProcAddr(dev, "vkWriteSamplerDescriptorsEXT");
    auto pfnWriteResource = (PFN_vkWriteResourceDescriptorsEXT)vkGetDeviceProcAddr(dev, "vkWriteResourceDescriptorsEXT");
    auto pfnBindSamplerHeap = (PFN_vkCmdBindSamplerHeapEXT)vkGetDeviceProcAddr(dev, "vkCmdBindSamplerHeapEXT");
    auto pfnBindResourceHeap = (PFN_vkCmdBindResourceHeapEXT)vkGetDeviceProcAddr(dev, "vkCmdBindResourceHeapEXT");
    auto pfnPushData = (PFN_vkCmdPushDataEXT)vkGetDeviceProcAddr(dev, "vkCmdPushDataEXT");

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qf, 0, &queue);

    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);

    // 1. Create heaps
    VkDeviceSize samplerHeapSize = align_up(heapProps.minSamplerHeapReservedRange + 4096, heapProps.samplerHeapAlignment);
    VkDeviceSize resourceHeapSize = align_up(heapProps.minResourceHeapReservedRange + 65536, heapProps.resourceHeapAlignment);

    BufferAlloc samplerHeap = create_buffer(dev, mp, samplerHeapSize,
        VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        true);
    BufferAlloc resourceHeap = create_buffer(dev, mp, resourceHeapSize,
        VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        true);
    memset(samplerHeap.mapped, 0, samplerHeapSize);
    memset(resourceHeap.mapped, 0, resourceHeapSize);

    // Write sampler descriptor at reservedRange
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkHostAddressRangeEXT sampRange{(uint8_t*)samplerHeap.mapped + heapProps.minSamplerHeapReservedRange,
                                    (size_t)heapProps.samplerDescriptorSize};
    VK_CHECK(pfnWriteSampler(dev, 1, &sci, &sampRange));

    // 2. Create images A, B (64x64) and render target (1920x1080)
    ImageAlloc imgA = create_image(dev, mp, 64, 64, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, false);
    ImageAlloc imgB = create_image(dev, mp, 64, 64, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, false);
    ImageAlloc rtImg = create_image(dev, mp, 1920, 1080, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, true);

    BufferAlloc staging = create_buffer(dev, mp, 64 * 64 * 4 * 2,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    {
        uint32_t* p = (uint32_t*)staging.mapped;
        for (int i = 0; i < 64 * 64; ++i) p[i] = 0xFF0040FFu; // R=255, G=64, B=0, A=255
        for (int i = 0; i < 64 * 64; ++i) p[64 * 64 + i] = 0xFFFF8000u; // R=0, G=128, B=255, A=255
    }

    // Command pool + buffer for setup
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = qf;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &pool));

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    // Upload images A and B
    {
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

        VkImageMemoryBarrier2 b[2]{};
        for (int i = 0; i < 2; ++i) {
            b[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            b[i].srcStageMask = VK_PIPELINE_STAGE_2_NONE;
            b[i].dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            b[i].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            b[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b[i].image = (i == 0) ? imgA.img : imgB.img;
            b[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        }
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 2;
        dep.pImageMemoryBarriers = b;
        vkCmdPipelineBarrier2(cmd, &dep);

        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {64, 64, 1};
        vkCmdCopyBufferToImage(cmd, staging.buf, imgA.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
        bic.bufferOffset = 64 * 64 * 4;
        vkCmdCopyBufferToImage(cmd, staging.buf, imgB.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);

        for (int i = 0; i < 2; ++i) {
            b[i].srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            b[i].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            b[i].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            b[i].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            b[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        vkCmdPipelineBarrier2(cmd, &dep);
        VK_CHECK(vkEndCommandBuffer(cmd));

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
    }

    // 3. Write descriptors for A and B into resource heap at two set regions
    // Region A at reserved + 256, Region B at reserved + 1024; bindingOffset = 64 (or 36 if --unaligned)
    uint32_t setOffsetA = (uint32_t)align_up(heapProps.minResourceHeapReservedRange + 256, 256);
    uint32_t setOffsetB = setOffsetA + 1024;
    uint32_t bindingHeapOffset = testUnaligned ? 36u : (uint32_t)align_up(64, std::max<VkDeviceSize>(heapProps.imageDescriptorAlignment, 16));
    printf("Testing bindingHeapOffset=%u (unaligned=%d)\n", bindingHeapOffset, (int)testUnaligned);

    std::vector<uint8_t> cpuDescA(sampledImgDescSize), cpuDescB(sampledImgDescSize);

    VkImageDescriptorInfoEXT imgDescInfoA{VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT};
    imgDescInfoA.pView = &imgA.viewInfo;
    imgDescInfoA.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkResourceDescriptorInfoEXT resDescInfoA{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
    resDescInfoA.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    resDescInfoA.data.pImage = &imgDescInfoA;
    VkHostAddressRangeEXT dstA{(uint8_t*)resourceHeap.mapped + setOffsetA + bindingHeapOffset, (size_t)sampledImgDescSize};
    VK_CHECK(pfnWriteResource(dev, 1, &resDescInfoA, &dstA));
    memcpy(cpuDescA.data(), dstA.address, (size_t)sampledImgDescSize);

    VkImageDescriptorInfoEXT imgDescInfoB{VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT};
    imgDescInfoB.pView = &imgB.viewInfo;
    imgDescInfoB.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkResourceDescriptorInfoEXT resDescInfoB{VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT};
    resDescInfoB.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    resDescInfoB.data.pImage = &imgDescInfoB;
    VkHostAddressRangeEXT dstB{(uint8_t*)resourceHeap.mapped + setOffsetB + bindingHeapOffset, (size_t)sampledImgDescSize};
    VK_CHECK(pfnWriteResource(dev, 1, &resDescInfoB, &dstB));
    memcpy(cpuDescB.data(), dstB.address, (size_t)sampledImgDescSize);

    uint32_t dwords = (uint32_t)(sampledImgDescSize / 4);
    uint32_t hashA = fnv1a_words((const uint32_t*)cpuDescA.data(), dwords);
    uint32_t hashB = fnv1a_words((const uint32_t*)cpuDescB.data(), dwords);

    printf("CPU Desc A (%u dwords): ", dwords);
    for (uint32_t i = 0; i < dwords; ++i) printf("%08x ", ((const uint32_t*)cpuDescA.data())[i]);
    printf("| FNV1a=0x%08x\n", hashA);
    printf("CPU Desc B (%u dwords): ", dwords);
    for (uint32_t i = 0; i < dwords; ++i) printf("%08x ", ((const uint32_t*)cpuDescB.data())[i]);
    printf("| FNV1a=0x%08x\n", hashB);

    // 4. Table buffer (N=32) & output buffers
    BufferAlloc tableBuf = create_buffer(dev, mp, sizeof(TableBufData),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    auto* tbl = (TableBufData*)tableBuf.mapped;
    tbl->count = 32;
    tbl->entries[0] = {hashA, 0.5f, 0.5f, 0};
    for (uint32_t i = 1; i < 32; ++i) tbl->entries[i] = {0xDEAD0000u + i, 0.25f, 0.25f, 0};

    // Worst-case table (no match) for benchmark
    BufferAlloc tableBufBench = create_buffer(dev, mp, sizeof(TableBufData),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    auto* tblBench = (TableBufData*)tableBufBench.mapped;
    tblBench->count = 32;
    for (uint32_t i = 0; i < 32; ++i) tblBench->entries[i] = {0xDEAD0000u + i, 0.25f, 0.25f, 0};

    BufferAlloc outBufA = create_buffer(dev, mp, sizeof(OutBufData),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    BufferAlloc outBufB = create_buffer(dev, mp, sizeof(OutBufData),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    memset(outBufA.mapped, 0, sizeof(OutBufData));
    memset(outBufB.mapped, 0, sizeof(OutBufData));

    // 5. Shaders & descriptor-heap mappings
    auto vertSpv = read_spv(argv[1]);
    auto lookupSpv = read_spv(argv[2]);
    auto plainSpv = read_spv(argv[3]);
    auto benchLookupSpv = read_spv(argv[4]);

    VkShaderModuleCreateInfo smVertCI{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smVertCI.codeSize = vertSpv.size() * 4;
    smVertCI.pCode = vertSpv.data();
    VkShaderModule vertMod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smVertCI, nullptr, &vertMod));

    VkShaderModuleCreateInfo smLookupCI{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smLookupCI.codeSize = lookupSpv.size() * 4;
    smLookupCI.pCode = lookupSpv.data();
    VkShaderModule lookupMod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smLookupCI, nullptr, &lookupMod));

    VkShaderModuleCreateInfo smPlainCI{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smPlainCI.codeSize = plainSpv.size() * 4;
    smPlainCI.pCode = plainSpv.data();
    VkShaderModule plainMod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smPlainCI, nullptr, &plainMod));

    VkShaderModuleCreateInfo smBenchCI{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smBenchCI.codeSize = benchLookupSpv.size() * 4;
    smBenchCI.pCode = benchLookupSpv.data();
    VkShaderModule benchMod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smBenchCI, nullptr, &benchMod));

    VkDescriptorSetAndBindingMappingEXT mappings[3]{};
    // (0,0) sampler
    mappings[0].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
    mappings[0].descriptorSet = 0;
    mappings[0].firstBinding = 0;
    mappings[0].bindingCount = 1;
    mappings[0].resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLER_BIT_EXT;
    mappings[0].source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT;
    mappings[0].sourceData.constantOffset.heapOffset = (uint32_t)heapProps.minSamplerHeapReservedRange;
    mappings[0].sourceData.constantOffset.heapArrayStride = (uint32_t)heapProps.samplerDescriptorSize;

    // (1,0) sampled image via HEAP_WITH_PUSH_INDEX_EXT (DXVK 3.1.1 style)
    mappings[1].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
    mappings[1].descriptorSet = 1;
    mappings[1].firstBinding = 0;
    mappings[1].bindingCount = 1;
    mappings[1].resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT_EXT;
    mappings[1].source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT;
    mappings[1].sourceData.pushIndex.heapOffset = bindingHeapOffset;
    mappings[1].sourceData.pushIndex.pushOffset = 0;
    mappings[1].sourceData.pushIndex.heapIndexStride = 1;
    mappings[1].sourceData.pushIndex.heapArrayStride = (uint32_t)sampledImgDescSize;

    // (2,0) synthetic UBO via RESOURCE_HEAP_DATA_EXT with same pushOffset & heapOffset!
    mappings[2].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT;
    mappings[2].descriptorSet = 2;
    mappings[2].firstBinding = 0;
    mappings[2].bindingCount = 1;
    mappings[2].resourceMask = VK_SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT_EXT;
    mappings[2].source = VK_DESCRIPTOR_MAPPING_SOURCE_RESOURCE_HEAP_DATA_EXT;
    mappings[2].sourceData.heapData.heapOffset = bindingHeapOffset;
    mappings[2].sourceData.heapData.pushOffset = 0;

    VkShaderDescriptorSetAndBindingMappingInfoEXT mapLookupInfo{VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
    mapLookupInfo.mappingCount = 3;
    mapLookupInfo.pMappings = mappings;

    VkShaderDescriptorSetAndBindingMappingInfoEXT mapPlainInfo{VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
    mapPlainInfo.mappingCount = 2;
    mapPlainInfo.pMappings = mappings;

    auto create_pipe = [&](VkShaderModule fsMod, const VkShaderDescriptorSetAndBindingMappingInfoEXT* mapInfo) {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vertMod;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].pNext = mapInfo;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fsMod;
        stages[1].pName = "main";

        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = 1;
        vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;
        VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dyn.dynamicStateCount = 2;
        dyn.pDynamicStates = dynStates;

        VkFormat colorFmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkPipelineRenderingCreateInfo rend{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        rend.colorAttachmentCount = 1;
        rend.pColorAttachmentFormats = &colorFmt;

        VkPipelineCreateFlags2CreateInfo flags2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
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

    VkPipeline pipeLookup = create_pipe(lookupMod, &mapLookupInfo);
    VkPipeline pipePlain = create_pipe(plainMod, &mapPlainInfo);
    VkPipeline pipeBenchLookup = create_pipe(benchMod, &mapLookupInfo);

    // Query pool for timestamps
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 4;
    VkQueryPool qpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qpool));

    // 6. Execute correctness test + benchmark
    {
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

        VkImageMemoryBarrier2 rtBar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        rtBar.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        rtBar.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        rtBar.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        rtBar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        rtBar.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        rtBar.image = rtImg.img;
        rtBar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &rtBar;
        vkCmdPipelineBarrier2(cmd, &dep);

        VkBindHeapInfoEXT sampBind{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT};
        sampBind.heapRange = {samplerHeap.bda, samplerHeapSize};
        sampBind.reservedRangeOffset = 0;
        sampBind.reservedRangeSize = heapProps.minSamplerHeapReservedRange;
        pfnBindSamplerHeap(cmd, &sampBind);

        VkBindHeapInfoEXT resBind{VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT};
        resBind.heapRange = {resourceHeap.bda, resourceHeapSize};
        resBind.reservedRangeOffset = 0;
        resBind.reservedRangeSize = heapProps.minResourceHeapReservedRange;
        pfnBindResourceHeap(cmd, &resBind);

        VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        att.imageView = rtImg.view;
        att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {1920, 1080}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &att;

        VkViewport viewport{0, 0, 1920, 1080, 0, 1};
        VkRect2D scissor{{0, 0}, {1920, 1080}};

        vkCmdResetQueryPool(cmd, qpool, 0, 4);

        // Correctness draws
        vkCmdBeginRendering(cmd, &ri);
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLookup);

        PushDataLayout pdA{setOffsetA, dwords, 1, 0, tableBuf.bda, outBufA.bda};
        VkPushDataInfoEXT pdi{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
        pdi.offset = 0;
        pdi.data = {&pdA, sizeof(pdA)};
        pfnPushData(cmd, &pdi);
        vkCmdDraw(cmd, 3, 1, 0, 0);

        PushDataLayout pdB{setOffsetB, dwords, 1, 0, tableBuf.bda, outBufB.bda};
        pdi.data = {&pdB, sizeof(pdB)};
        pfnPushData(cmd, &pdi);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);

        // Benchmark: 200x plain vs 200x lookup (worst-case 32 entries)
        const int N = 200;
        // Warmup
        vkCmdBeginRendering(cmd, &ri);
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipePlain);
        PushDataLayout pdBench{setOffsetB, dwords, 0, 0, tableBufBench.bda, outBufB.bda};
        pdi.data = {&pdBench, sizeof(pdBench)};
        pfnPushData(cmd, &pdi);
        for (int i = 0; i < 10; ++i) vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);

        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 0);
        vkCmdBeginRendering(cmd, &ri);
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipePlain);
        for (int i = 0; i < N; ++i) vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);

        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 2);
        vkCmdBeginRendering(cmd, &ri);
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeBenchLookup);
        uint8_t benchPush[256]{};
        memcpy(benchPush + 0, &setOffsetB, sizeof(setOffsetB));
        memcpy(benchPush + 248, &tableBufBench.bda, sizeof(tableBufBench.bda));
        VkPushDataInfoEXT pdiBench{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
        pdiBench.offset = 0;
        pdiBench.data = {benchPush, sizeof(benchPush)};
        pfnPushData(cmd, &pdiBench);
        for (int i = 0; i < N; ++i) vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 3);

        VK_CHECK(vkEndCommandBuffer(cmd));

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
    }

    auto* resA = (const OutBufData*)outBufA.mapped;
    auto* resB = (const OutBufData*)outBufB.mapped;

    printf("\n=== Correctness Results ===\n");
    printf("Draw A: scale=(%.2f, %.2f) gpu_hash=0x%08x cpu_hash=0x%08x sampled=0x%08x\n",
           resA->scale_x, resA->scale_y, resA->computed_hash, hashA, resA->sampled_rgba_u32);
    printf("GPU Desc A: ");
    for (uint32_t i = 0; i < dwords; ++i) printf("%08x ", resA->desc_words[i]);
    printf("\n");
    bool matchA = (memcmp(resA->desc_words, cpuDescA.data(), (size_t)sampledImgDescSize) == 0) &&
                  (resA->computed_hash == hashA) && (resA->scale_x == 0.5f);

    printf("Draw B: scale=(%.2f, %.2f) gpu_hash=0x%08x cpu_hash=0x%08x sampled=0x%08x\n",
           resB->scale_x, resB->scale_y, resB->computed_hash, hashB, resB->sampled_rgba_u32);
    printf("GPU Desc B: ");
    for (uint32_t i = 0; i < dwords; ++i) printf("%08x ", resB->desc_words[i]);
    printf("\n");
    bool matchB = (memcmp(resB->desc_words, cpuDescB.data(), (size_t)sampledImgDescSize) == 0) &&
                  (resB->computed_hash == hashB) && (resB->scale_x == 1.0f);

    uint64_t ts[4]{};
    VK_CHECK(vkGetQueryPoolResults(dev, qpool, 0, 4, sizeof(ts), ts, sizeof(uint64_t),
                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    double plainUs = (double)(ts[1] - ts[0]) * props.limits.timestampPeriod / 1000.0 / 200.0;
    double lookupUs = (double)(ts[3] - ts[2]) * props.limits.timestampPeriod / 1000.0 / 200.0;
    printf("\n=== Benchmark (1920x1080, avg over 200 passes, N=32 worst-case miss) ===\n");
    printf("Plain sampling: %.2f us/pass\n", plainUs);
    printf("Lookup + hash : %.2f us/pass (delta = %+.2f us/pass)\n", lookupUs, lookupUs - plainUs);

    printf("\nPASS_A=%s PASS_B=%s\n", matchA ? "OK" : "FAIL", matchB ? "OK" : "FAIL");

    // Cleanup
    vkDestroyQueryPool(dev, qpool, nullptr);
    vkDestroyPipeline(dev, pipeLookup, nullptr);
    vkDestroyPipeline(dev, pipePlain, nullptr);
    vkDestroyPipeline(dev, pipeBenchLookup, nullptr);
    vkDestroyShaderModule(dev, vertMod, nullptr);
    vkDestroyShaderModule(dev, lookupMod, nullptr);
    vkDestroyShaderModule(dev, plainMod, nullptr);
    vkDestroyShaderModule(dev, benchMod, nullptr);
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyImageView(dev, rtImg.view, nullptr);
    vkDestroyImage(dev, imgA.img, nullptr); vkFreeMemory(dev, imgA.mem, nullptr);
    vkDestroyImage(dev, imgB.img, nullptr); vkFreeMemory(dev, imgB.mem, nullptr);
    vkDestroyImage(dev, rtImg.img, nullptr); vkFreeMemory(dev, rtImg.mem, nullptr);
    auto destroy_buf = [&](BufferAlloc& b) {
        if (b.mapped) vkUnmapMemory(dev, b.mem);
        vkDestroyBuffer(dev, b.buf, nullptr);
        vkFreeMemory(dev, b.mem, nullptr);
    };
    destroy_buf(staging);
    destroy_buf(tableBuf);
    destroy_buf(tableBufBench);
    destroy_buf(outBufA);
    destroy_buf(outBufB);
    destroy_buf(samplerHeap);
    destroy_buf(resourceHeap);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return (matchA && matchB) ? 0 : 1;
}
