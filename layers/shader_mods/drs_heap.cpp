// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT

#include "drs_heap.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

#include "layer_state.h"

namespace BineShaderMods::DrsHeap {
namespace {

constexpr size_t kMaxDescriptorHashes = 16384;

bool HeapLogEnabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("BINE_DRS_HEAP_LOG");
        return env != nullptr && std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

uint32_t FindMemoryType(PFN_vkGetInstanceProcAddr next_gipa, VkInstance instance,
                        VkPhysicalDevice physical, uint32_t type_bits,
                        VkMemoryPropertyFlags properties) {
    if (next_gipa == nullptr || instance == VK_NULL_HANDLE || physical == VK_NULL_HANDLE) {
        return UINT32_MAX;
    }
    const auto get_mem = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        next_gipa(instance, "vkGetPhysicalDeviceMemoryProperties"));
    if (get_mem == nullptr) {
        return UINT32_MAX;
    }
    VkPhysicalDeviceMemoryProperties mem_props{};
    get_mem(physical, &mem_props);
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0 &&
            (mem_props.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    return UINT32_MAX;
}

struct DeviceHeapState {
    std::mutex mutex;
    VkDevice device = VK_NULL_HANDLE;
    VkBuffer table_buffer = VK_NULL_HANDLE;
    VkDeviceMemory table_memory = VK_NULL_HANDLE;
    TableBuffer* mapped = nullptr;
    uint64_t table_address = 0;
    uint32_t sampled_image_words = 0;
    uint32_t storage_image_words = 0;
    uint32_t input_attachment_words = 0;

    PFN_vkDestroyBuffer destroy_buffer = nullptr;
    PFN_vkFreeMemory free_memory = nullptr;
    PFN_vkUnmapMemory unmap_memory = nullptr;

    // Bounded descriptor hash -> VkImage map, plus reverse map for vkDestroyImage cleanup.
    std::unordered_map<uint32_t, VkImage> hash_to_image;
    std::unordered_map<VkImage, std::vector<uint32_t>> image_to_hashes;

    // Cached table state so SyncTable only writes on change.
    std::unordered_set<VkImage> last_drs_images;
    float last_scale_x = 1.0f;
    float last_scale_y = 1.0f;
    bool last_active = false;
    uint32_t generation = 0;
};

struct GlobalHeapState {
    std::shared_mutex mutex;
    std::unordered_map<VkDevice, std::unique_ptr<DeviceHeapState>> devices;
};

GlobalHeapState& State() {
    static GlobalHeapState state;
    return state;
}

uint32_t DescriptorWordsLocked(const DeviceHeapState& dev, VkDescriptorType type) {
    switch (type) {
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        return dev.sampled_image_words;
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        return dev.storage_image_words;
    case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
        return dev.input_attachment_words;
    default:
        return 0;
    }
}

void RebuildTableLocked(DeviceHeapState& dev, const std::unordered_set<VkImage>& drs_images,
                        float scale_x, float scale_y, bool active) {
    if (dev.mapped == nullptr) {
        return;
    }
    uint32_t count = 0;
    if (active && (scale_x < 1.0f || scale_y < 1.0f)) {
        for (VkImage img : drs_images) {
            const auto it = dev.image_to_hashes.find(img);
            if (it == dev.image_to_hashes.end()) {
                continue;
            }
            for (const uint32_t h : it->second) {
                if (count >= kMaxTableEntries) {
                    break;
                }
                bool duplicate = false;
                for (uint32_t j = 0; j < count; ++j) {
                    if (dev.mapped->entries[j].hash == h) {
                        duplicate = true;
                        break;
                    }
                }
                if (duplicate) {
                    continue;
                }
                dev.mapped->entries[count++] = TableEntry{h, scale_x, scale_y, 0u};
            }
            if (count >= kMaxTableEntries) {
                break;
            }
        }
    }
    dev.mapped->header.count = count;
    dev.mapped->header.pad0 = 0;
    dev.mapped->header.pad1 = 0;
    std::atomic_thread_fence(std::memory_order_release);
    dev.mapped->header.generation = ++dev.generation;

    if (HeapLogEnabled()) {
        Log("bine-shader-mods: drs-heap table update dev=%p count=%u gen=%u scale=(%.4f,%.4f)\n",
            static_cast<void*>(dev.device), count, dev.generation,
            static_cast<double>(scale_x), static_cast<double>(scale_y));
        for (uint32_t i = 0; i < count; ++i) {
            Log("bine-shader-mods: drs-heap table[%u] hash=0x%08x\n", i,
                dev.mapped->entries[i].hash);
        }
    }
}

} // namespace

uint32_t HashDescriptorWords(const uint32_t* words, uint32_t word_count) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < word_count; ++i) {
        h ^= words[i];
        h *= 16777619u;
    }
    return h;
}

uint64_t TableAddress(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return 0;
    }
    GlobalHeapState& gs = State();
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    return it != gs.devices.end() ? it->second->table_address : 0;
}

uint32_t DescriptorWords(VkDevice device, VkDescriptorType type) {
    if (device == VK_NULL_HANDLE) {
        return 0;
    }
    GlobalHeapState& gs = State();
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return 0;
    }
    return DescriptorWordsLocked(*it->second, type);
}

bool HeapMode(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return false;
    }
    GlobalHeapState& gs = State();
    std::shared_lock guard{gs.mutex};
    return gs.devices.find(device) != gs.devices.end();
}

void NoteDevice(VkDevice device, VkPhysicalDevice physical, VkInstance instance,
                PFN_vkGetInstanceProcAddr next_gipa,
                PFN_vkCreateBuffer create_buffer, PFN_vkDestroyBuffer destroy_buffer,
                PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements,
                PFN_vkAllocateMemory allocate_memory, PFN_vkFreeMemory free_memory,
                PFN_vkBindBufferMemory bind_buffer_memory,
                PFN_vkMapMemory map_memory, PFN_vkUnmapMemory unmap_memory,
                PFN_vkGetBufferDeviceAddress get_buffer_device_address) {
    if (device == VK_NULL_HANDLE || physical == VK_NULL_HANDLE || instance == VK_NULL_HANDLE ||
        next_gipa == nullptr || create_buffer == nullptr ||
        get_buffer_memory_requirements == nullptr || allocate_memory == nullptr ||
        bind_buffer_memory == nullptr || map_memory == nullptr ||
        get_buffer_device_address == nullptr) {
        return;
    }

    const auto get_desc_size = reinterpret_cast<PFN_vkGetPhysicalDeviceDescriptorSizeEXT>(
        next_gipa(instance, "vkGetPhysicalDeviceDescriptorSizeEXT"));
    if (get_desc_size == nullptr) {
        Log("bine-shader-mods: drs-heap: vkGetPhysicalDeviceDescriptorSizeEXT missing\n");
        return;
    }

    auto state = std::make_unique<DeviceHeapState>();
    state->device = device;
    state->destroy_buffer = destroy_buffer;
    state->free_memory = free_memory;
    state->unmap_memory = unmap_memory;
    state->sampled_image_words =
        static_cast<uint32_t>(get_desc_size(physical, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) / 4);
    state->storage_image_words =
        static_cast<uint32_t>(get_desc_size(physical, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) / 4);
    state->input_attachment_words =
        static_cast<uint32_t>(get_desc_size(physical, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) / 4);

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = sizeof(TableBuffer);
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (create_buffer(device, &bci, nullptr, &state->table_buffer) != VK_SUCCESS) {
        Log("bine-shader-mods: drs-heap: vkCreateBuffer failed\n");
        return;
    }

    VkMemoryRequirements mr{};
    get_buffer_memory_requirements(device, state->table_buffer, &mr);
    const uint32_t mem_type = FindMemoryType(
        next_gipa, instance, physical, mr.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mem_type == UINT32_MAX) {
        Log("bine-shader-mods: drs-heap: no HOST_VISIBLE|HOST_COHERENT memory type\n");
        if (destroy_buffer != nullptr) {
            destroy_buffer(device, state->table_buffer, nullptr);
        }
        return;
    }

    VkMemoryAllocateFlagsInfo mafi{};
    mafi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &mafi;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mem_type;
    if (allocate_memory(device, &mai, nullptr, &state->table_memory) != VK_SUCCESS ||
        bind_buffer_memory(device, state->table_buffer, state->table_memory, 0) != VK_SUCCESS) {
        Log("bine-shader-mods: drs-heap: table memory allocation/bind failed\n");
        if (destroy_buffer != nullptr) {
            destroy_buffer(device, state->table_buffer, nullptr);
        }
        if (state->table_memory != VK_NULL_HANDLE && free_memory != nullptr) {
            free_memory(device, state->table_memory, nullptr);
        }
        return;
    }

    void* mapped = nullptr;
    if (map_memory(device, state->table_memory, 0, sizeof(TableBuffer), 0, &mapped) != VK_SUCCESS ||
        mapped == nullptr) {
        Log("bine-shader-mods: drs-heap: vkMapMemory failed\n");
        if (destroy_buffer != nullptr) {
            destroy_buffer(device, state->table_buffer, nullptr);
        }
        if (free_memory != nullptr) {
            free_memory(device, state->table_memory, nullptr);
        }
        return;
    }
    state->mapped = static_cast<TableBuffer*>(mapped);
    std::memset(state->mapped, 0, sizeof(TableBuffer));

    VkBufferDeviceAddressInfo bdai{};
    bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer = state->table_buffer;
    state->table_address = get_buffer_device_address(device, &bdai);

    if (HeapLogEnabled()) {
        Log("bine-shader-mods: drs-heap: device=%p enabled (sampled_words=%u storage_words=%u "
            "table_bda=0x%llx)\n",
            static_cast<void*>(device), state->sampled_image_words, state->storage_image_words,
            static_cast<unsigned long long>(state->table_address));
    }

    GlobalHeapState& gs = State();
    std::unique_lock guard{gs.mutex};
    gs.devices[device] = std::move(state);
}

void ForgetDevice(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    std::unique_ptr<DeviceHeapState> state;
    {
        GlobalHeapState& gs = State();
        std::unique_lock guard{gs.mutex};
        const auto it = gs.devices.find(device);
        if (it == gs.devices.end()) {
            return;
        }
        state = std::move(it->second);
        gs.devices.erase(it);
    }
    if (state->mapped != nullptr && state->unmap_memory != nullptr &&
        state->table_memory != VK_NULL_HANDLE) {
        state->unmap_memory(device, state->table_memory);
        state->mapped = nullptr;
    }
    if (state->table_buffer != VK_NULL_HANDLE && state->destroy_buffer != nullptr) {
        state->destroy_buffer(device, state->table_buffer, nullptr);
        state->table_buffer = VK_NULL_HANDLE;
    }
    if (state->table_memory != VK_NULL_HANDLE && state->free_memory != nullptr) {
        state->free_memory(device, state->table_memory, nullptr);
        state->table_memory = VK_NULL_HANDLE;
    }
}

void NoteWrittenResourceDescriptors(VkDevice device, uint32_t resource_count,
                                    const VkResourceDescriptorInfoEXT* resources,
                                    const VkHostAddressRangeEXT* descriptors) {
    if (device == VK_NULL_HANDLE || resource_count == 0 || resources == nullptr ||
        descriptors == nullptr) {
        return;
    }
    DeviceHeapState* dev = nullptr;
    {
        GlobalHeapState& gs = State();
        std::shared_lock guard{gs.mutex};
        const auto it = gs.devices.find(device);
        if (it == gs.devices.end()) {
            return;
        }
        dev = it->second.get();
    }

    std::scoped_lock dev_guard{dev->mutex};
    bool table_dirty = false;
    for (uint32_t i = 0; i < resource_count; ++i) {
        const VkDescriptorType type = resources[i].type;
        if (type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
            type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
            type != VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
            continue;
        }
        const VkImageDescriptorInfoEXT* img_info = resources[i].data.pImage;
        if (img_info == nullptr || img_info->pView == nullptr ||
            img_info->pView->image == VK_NULL_HANDLE) {
            continue;
        }
        const uint32_t words = DescriptorWordsLocked(*dev, type);
        if (words == 0 || descriptors[i].address == nullptr ||
            descriptors[i].size < static_cast<size_t>(words) * 4u) {
            continue;
        }
        // Copy into aligned stack buffer to avoid unaligned uint32_t reads.
        uint32_t aligned_words[32]{};
        if (words > 32) {
            continue;
        }
        std::memcpy(aligned_words, descriptors[i].address, static_cast<size_t>(words) * 4u);
        const uint32_t hash = HashDescriptorWords(aligned_words, words);
        const VkImage image = img_info->pView->image;

        if (dev->hash_to_image.size() >= kMaxDescriptorHashes &&
            dev->hash_to_image.find(hash) == dev->hash_to_image.end()) {
            dev->hash_to_image.clear();
            dev->image_to_hashes.clear();
        }
        dev->hash_to_image[hash] = image;
        auto& hashes = dev->image_to_hashes[image];
        if (std::find(hashes.begin(), hashes.end(), hash) == hashes.end()) {
            hashes.push_back(hash);
            if (dev->last_active && dev->last_drs_images.count(image) != 0) {
                table_dirty = true;
            }
        }
        if (HeapLogEnabled()) {
            Log("bine-shader-mods: drs-heap write hash=0x%08x image=0x%llx type=%d\n", hash,
                (unsigned long long)(image), static_cast<int>(type));
        }
    }
    if (table_dirty) {
        RebuildTableLocked(*dev, dev->last_drs_images, dev->last_scale_x, dev->last_scale_y,
                           dev->last_active);
    }
}

void ForgetImage(VkDevice device, VkImage image) {
    if (device == VK_NULL_HANDLE || image == VK_NULL_HANDLE) {
        return;
    }
    DeviceHeapState* dev = nullptr;
    {
        GlobalHeapState& gs = State();
        std::shared_lock guard{gs.mutex};
        const auto it = gs.devices.find(device);
        if (it == gs.devices.end()) {
            return;
        }
        dev = it->second.get();
    }
    std::scoped_lock dev_guard{dev->mutex};
    const auto it = dev->image_to_hashes.find(image);
    if (it != dev->image_to_hashes.end()) {
        for (const uint32_t h : it->second) {
            const auto hit = dev->hash_to_image.find(h);
            if (hit != dev->hash_to_image.end() && hit->second == image) {
                dev->hash_to_image.erase(hit);
            }
        }
        dev->image_to_hashes.erase(it);
    }
    if (dev->last_drs_images.erase(image) > 0 && dev->last_active) {
        RebuildTableLocked(*dev, dev->last_drs_images, dev->last_scale_x, dev->last_scale_y,
                           dev->last_active);
    }
}

void SyncTable(VkDevice device, const std::unordered_set<VkImage>& drs_images,
               float scale_x, float scale_y, bool active) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    DeviceHeapState* dev = nullptr;
    {
        GlobalHeapState& gs = State();
        std::shared_lock guard{gs.mutex};
        const auto it = gs.devices.find(device);
        if (it == gs.devices.end()) {
            return;
        }
        dev = it->second.get();
    }
    std::scoped_lock dev_guard{dev->mutex};
    if (!active) {
        if (!dev->last_active && dev->mapped != nullptr && dev->mapped->header.count == 0) {
            return;
        }
        dev->last_active = false;
        dev->last_drs_images.clear();
        dev->last_scale_x = 1.0f;
        dev->last_scale_y = 1.0f;
        RebuildTableLocked(*dev, dev->last_drs_images, 1.0f, 1.0f, false);
        return;
    }

    if (dev->last_active && dev->last_scale_x == scale_x && dev->last_scale_y == scale_y &&
        dev->last_drs_images == drs_images) {
        return;
    }

    dev->last_active = true;
    dev->last_scale_x = scale_x;
    dev->last_scale_y = scale_y;
    dev->last_drs_images = drs_images;
    RebuildTableLocked(*dev, dev->last_drs_images, scale_x, scale_y, true);
}

} // namespace BineShaderMods::DrsHeap
