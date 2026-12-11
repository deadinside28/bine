// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT

#include "drs_heap.h"

#include <algorithm>
#include <cmath>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "drs_perf_flags.h"
#include "drs_viewport.h"
#include "layer_state.h"

namespace BineShaderMods::DrsHeap {
namespace {

constexpr size_t kMaxDescriptorHashes = 16384;
constexpr size_t kDescriptorWriteBatch = 32;
// Direct-mapped image classification for the descriptor-hash prefilter. 4096 64-bit atomics are
// 32 KiB per device; a collision only evicts a classification and makes the next write hash.
constexpr size_t kImageFilterSlots = 4096;

std::atomic<uint8_t> g_heap_env_flags{0}; // bit7=init, bit0=log, bit1=filter

[[gnu::noinline]] uint8_t InitHeapEnvFlagsSlow() {
    uint8_t m = 0x80u;
    if (const char* env = std::getenv("BINE_DRS_HEAP_LOG");
        env != nullptr && std::strcmp(env, "0") != 0) {
        m |= 1u;
    }
    if (const char* fenv = std::getenv("BINE_DRS_HASH_FILTER");
        fenv == nullptr || std::strcmp(fenv, "0") != 0) {
        m |= 2u;
    }
    g_heap_env_flags.store(m, std::memory_order_release);
    return m;
}

inline uint8_t HeapEnvFlags() {
    const uint8_t m = g_heap_env_flags.load(std::memory_order_relaxed);
    return (m & 0x80u) != 0 ? m : InitHeapEnvFlagsSlow();
}

inline bool HeapLogEnabled() { return (HeapEnvFlags() & 1u) != 0; }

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
    DeviceHeapState() {
        for (auto& slot : image_never_target) {
            slot.store(0, std::memory_order_relaxed);
        }
    }

    std::mutex mutex;
    VkDevice device = VK_NULL_HANDLE;
    VkBuffer table_buffer = VK_NULL_HANDLE;
    VkDeviceMemory table_memory = VK_NULL_HANDLE;
    // Single buffer holding:
    //   [0] = canonical PRE mirror, [1] = canonical POST mirror,
    //   [2 .. 2 + kTableRingSlots*2 - 1] = per-frame ring of (PRE, POST) snapshots,
    //   trailing 16-byte slot for dynamic float mip_lod_bias.
    TableBuffer* mapped = nullptr;
    uint64_t table_address = 0;
    uint64_t post_table_address = 0;
    uint64_t ring_base_address = 0;
    uint64_t mip_bias_address = 0;
    KinematicHistoryBuffer* kinematic_mapped = nullptr;
    uint64_t kinematic_table_address = 0;
    uint64_t kinematic_ring_base_address = 0;
    uint32_t kinematic_generation = 0;
    SceneObjectMvInfoSlot* scene_info_mapped = nullptr;
    uint64_t scene_info_address = 0;
    VkDeviceSize scene_info_offset = 0;
    uint32_t scene_info_generation = 0;
    uint32_t active_ring_slot = 0;
    bool gpu_sync_active = false;
    uint32_t cached_header_pad0 = 0;
    uint32_t cached_header_pad1 = 0;
    float max_sampler_lod_bias = 16.0f;
    float last_mip_lod_bias = 0.0f;
    VkBuffer transparent_mask_buffer = VK_NULL_HANDLE;
    VkDeviceMemory transparent_mask_memory = VK_NULL_HANDLE;
    uint64_t transparent_mask_address = 0;
    VkDeviceSize transparent_mask_size = 0;
    bool transparent_mask_attempted = false;
    VkBuffer object_mv_buffer = VK_NULL_HANDLE;
    VkDeviceMemory object_mv_memory = VK_NULL_HANDLE;
    uint64_t object_mv_address = 0;
    VkDeviceSize object_mv_size = 0;
    bool object_mv_attempted = false;
    VkBuffer reactive_buffer = VK_NULL_HANDLE;
    VkDeviceMemory reactive_memory = VK_NULL_HANDLE;
    uint64_t reactive_address = 0;
    VkDeviceSize reactive_size = 0;
    bool reactive_attempted = false;
    uint32_t sampled_image_words = 0;
    uint32_t storage_image_words = 0;
    uint32_t input_attachment_words = 0;
    uint32_t uniform_buffer_words = 0;
    uint32_t max_push_data_size = 0;
    bool use_hash64 = true;

    PFN_vkDestroyBuffer destroy_buffer = nullptr;
    PFN_vkFreeMemory free_memory = nullptr;
    PFN_vkUnmapMemory unmap_memory = nullptr;

    // Bounded descriptor hash -> VkImage map, plus reverse map for vkDestroyImage cleanup.
    std::unordered_map<uint64_t, VkImage> hash_to_image;
    std::unordered_map<VkImage, std::vector<uint64_t>> image_to_hashes;

    // "This image can never be a DRS target" filter, read on every image descriptor write without
    // a lock. 0 = unknown or target-capable: hash as before. Otherwise the slot holds a 63-bit
    // mixed handle tag (low bit forced to 1) written by NoteImage at vkCreateImage. A tag
    // collision with another handle in the same slot could in theory skip a target-capable image;
    // it needs two 64-bit avalanche mixes that differ only in the reserved low bit, while slot
    // evictions only cost hashing work. ForgetImage clears the slot for recycled handles.
    std::array<std::atomic<uint64_t>, kImageFilterSlots> image_never_target;

    // Bounded UBO descriptor hash -> (device address, size) map for HEAP_WITH_PUSH_INDEX CBVs.
    struct UboDescriptorRange {
        VkDeviceAddress address = 0;
        VkDeviceSize size = 0;
    };
    static constexpr size_t kFlatUboSets = 8192;
    static constexpr size_t kFlatUboWays = 4;
    struct FlatUboWay {
        std::atomic<uint64_t> hash{0};
        std::atomic<uint64_t> address{0};
        std::atomic<uint64_t> size{0};
        std::atomic<uint8_t> valid{0};
    };
    struct alignas(64) FlatUboSet {
        std::atomic<uint32_t> seq{0};
        std::atomic<uint8_t> overflow{0};
        FlatUboWay ways[kFlatUboWays];
    };
    std::unique_ptr<FlatUboSet[]> flat_ubo_table;
    mutable std::shared_mutex ubo_mutex;
    std::unordered_map<uint64_t, UboDescriptorRange> hash_to_ubo_range;

    // Stable device-level sets of DRS render targets and pre-UI upscale sources; entries are
    // removed only on ForgetImage or when the pass scale changes.
    std::unordered_set<VkImage> drs_targets;
    std::unordered_set<VkImage> upscaled_sources;
    float last_scale_x = 1.0f;
    float last_scale_y = 1.0f;
    bool last_active = false;
    uint32_t generation = 0;

    // Buffer device address interval map & buffer->memory->map tracking for heap UBO resolution.
    struct BdaBufferInfo {
        VkDeviceSize size = 0;
        VkDeviceAddress address = 0;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceSize memory_offset = 0;
    };
    struct BdaRangeEntry {
        VkDeviceSize size = 0;
        VkBuffer buffer = VK_NULL_HANDLE;
    };
    struct MemoryMapInfo {
        uint8_t* pointer = nullptr;
        VkDeviceSize offset = 0;
        VkDeviceSize size = 0;
    };
    struct FlatBdaEntry {
        VkDeviceAddress start = 0;
        VkDeviceSize size = 0;
        VkBuffer buffer = VK_NULL_HANDLE;
        uint8_t* mapped_ptr = nullptr;
        VkDeviceSize mapped_avail = 0;
        bool is_host_cached = false;
    };
    std::shared_mutex bda_mutex;
    std::unordered_map<VkBuffer, BdaBufferInfo> bda_buffers;
    std::map<VkDeviceAddress, BdaRangeEntry> bda_ranges;
    std::unordered_map<VkDeviceMemory, MemoryMapInfo> mapped_memories;
    std::unordered_map<VkPhysicalDevice, VkPhysicalDeviceMemoryProperties> phys_mem_props;
    std::unordered_map<VkDeviceMemory, bool> memory_host_cached;
    std::vector<FlatBdaEntry> flat_bda;
    std::atomic<bool> flat_bda_dirty{true};
};

struct CommandHeapState : InlineHeapCmdState {
#ifdef VK_EXT_descriptor_heap
    VkBindHeapInfoEXT resource_heap{};
    bool has_sampler_heap = false;
    VkBindHeapInfoEXT sampler_heap{};
#endif
    std::vector<uint8_t> push_data;
    uint32_t bound_scene_info_slot = 0;
    uint32_t synced_table_gen = 0;
    uint64_t synced_rebuild_seq = 0;

    void ClearKeepCapacity() {
        resource_heap_address = 0;
        resource_heap_size = 0;
        has_resource_heap = false;
#ifdef VK_EXT_descriptor_heap
        resource_heap = {};
        has_sampler_heap = false;
        sampler_heap = {};
#endif
        has_push_data = false;
        using_heap_vec = false;
        push_min = UINT32_MAX;
        push_max = 0;
        push_size = 0;
        push_data.clear();
        layer_jitter_pushed = false;
        layer_jitter_active = false;
        layer_jitter_ndc[0] = 0.0f;
        layer_jitter_ndc[1] = 0.0f;
        bound_scene_info_slot = 0;
        synced_table_gen = 0;
        synced_rebuild_seq = 0;
        push_seq = 1;
    }

    uint8_t* EnsurePushCapacity(uint32_t end, bool use_inline) {
        if (!use_inline) {
            if (push_data.size() < end) {
                push_data.resize(end, 0);
            }
            using_heap_vec = !push_data.empty();
            push_size = static_cast<uint32_t>(push_data.size());
            return push_data.data();
        }
        if (end <= kInlinePushBytes && push_data.empty()) {
            using_heap_vec = false;
            if (end > push_size) {
                std::memset(push_inline.data() + push_size, 0, end - push_size);
                push_size = end;
            }
            return push_inline.data();
        }
        if (push_data.empty() && push_size > 0) {
            push_data.assign(push_inline.data(), push_inline.data() + push_size);
        }
        if (push_data.size() < end) {
            push_data.resize(end, 0);
        }
        using_heap_vec = !push_data.empty();
        push_size = static_cast<uint32_t>(push_data.size());
        return push_data.data();
    }

    const uint8_t* PushBytes(bool use_inline) const {
        if (!use_inline || !push_data.empty()) {
            return push_data.data();
        }
        return push_inline.data();
    }

    size_t PushByteSize(bool use_inline) const {
        if (!use_inline || !push_data.empty()) {
            return push_data.size();
        }
        return push_size;
    }
};

constexpr size_t kHeapCmdShardCount = 64;

struct alignas(64) HeapCmdShard {
    std::mutex mutex;
    std::unordered_map<VkCommandBuffer, std::unique_ptr<CommandHeapState>> commands;
};

struct GlobalHeapState {
    std::shared_mutex mutex;
    std::unordered_map<VkDevice, std::unique_ptr<DeviceHeapState>> devices;
    std::atomic<bool> any_device{false};
    std::atomic<uint64_t> cmd_erase_epoch{1};
    std::atomic<uint64_t> table_mut_epoch{1};
    std::array<HeapCmdShard, kHeapCmdShardCount> cmd_shards;
    std::mutex pool_mutex;
    std::unordered_map<VkCommandPool, std::unordered_set<VkCommandBuffer>> command_pool_buffers;
};

HeapCmdShard& CmdShardFor(GlobalHeapState& gs, VkCommandBuffer cmd) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(cmd);
    const size_t idx = ((addr >> 4) ^ (addr >> 11)) & (kHeapCmdShardCount - 1);
    return gs.cmd_shards[idx];
}

struct HeapCmdTlsSlot {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    CommandHeapState* ptr = nullptr;
    uint32_t max_push_data_size = 0;
    uint64_t epoch = 0;
};

struct HeapCmdTlsCache {
    HeapCmdTlsSlot slots[2];
    uint32_t next = 0;
};
thread_local HeapCmdTlsCache tls_heap_cmd;

CommandHeapState* LookupOrCreateCmdHeapLocked(HeapCmdShard& shard, VkCommandBuffer cmd) {
    auto& ptr = shard.commands[cmd];
    if (!ptr) {
        ptr = std::make_unique<CommandHeapState>();
    }
    return ptr.get();
}

void EraseCmdHeapState(GlobalHeapState& gs, VkCommandBuffer cmd) {
    if (cmd == VK_NULL_HANDLE) {
        return;
    }
    HeapCmdShard& shard = CmdShardFor(gs, cmd);
    std::scoped_lock guard{shard.mutex};
    if (shard.commands.erase(cmd) > 0) {
        gs.cmd_erase_epoch.fetch_add(1, std::memory_order_acq_rel);
        DrsPerf::InvalidateInlineFastGuard();
    }
}

inline GlobalHeapState& State() {
    static auto& s = *new GlobalHeapState();
    return s;
}

struct DeviceFactsTlsCache {
    VkDevice device = VK_NULL_HANDLE;
    DeviceHeapState* dev_ptr = nullptr;
    uint32_t max_push_data_size = 0;
    bool present = false;
    uint64_t epoch = 0;
};
thread_local DeviceFactsTlsCache tls_device_facts;
std::atomic<uint64_t> device_state_epoch{1};

} // namespace

namespace detail {
std::atomic<uint64_t> g_table_rebuild_seq{1};
} // namespace detail

namespace {
using detail::g_table_rebuild_seq;

struct DeviceHeapFacts {
    bool present = false;
    uint32_t max_push_data_size = 0;
    DeviceHeapState* dev_ptr = nullptr;
};

DeviceHeapFacts DeviceFactsFast(GlobalHeapState& gs, VkDevice device) {
    const uint64_t epoch = device_state_epoch.load(std::memory_order_acquire);
    if (tls_device_facts.epoch == epoch && tls_device_facts.device == device) {
        return DeviceHeapFacts{tls_device_facts.present, tls_device_facts.max_push_data_size,
                               tls_device_facts.dev_ptr};
    }
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    const bool present = it != gs.devices.end();
    DeviceHeapState* ptr = present ? it->second.get() : nullptr;
    const uint32_t max_push = present ? ptr->max_push_data_size : 0;
    tls_device_facts = DeviceFactsTlsCache{device, ptr, max_push, present, epoch};
    return DeviceHeapFacts{present, max_push, ptr};
}

CommandHeapState* RecordingHeapCmdFast(GlobalHeapState& gs, VkCommandBuffer cmd,
                                       bool create_if_missing = false,
                                       VkDevice known_device = VK_NULL_HANDLE,
                                       uint32_t* out_max_push = nullptr) {
    if (cmd == VK_NULL_HANDLE) {
        return nullptr;
    }
    const uint64_t epoch = gs.cmd_erase_epoch.load(std::memory_order_acquire);
    for (uint32_t i = 0; i < 2; ++i) {
        const HeapCmdTlsSlot& s = tls_heap_cmd.slots[i];
        if (s.epoch == epoch && s.cmd == cmd && s.ptr != nullptr) {
            if (out_max_push != nullptr) {
                *out_max_push = s.max_push_data_size;
            }
            return s.ptr;
        }
    }
    uint32_t max_push = 0;
    if (known_device != VK_NULL_HANDLE) {
        const DeviceHeapFacts facts = DeviceFactsFast(gs, known_device);
        if (!facts.present) {
            return nullptr;
        }
        max_push = facts.max_push_data_size;
    }
    HeapCmdShard& shard = CmdShardFor(gs, cmd);
    std::scoped_lock guard{shard.mutex};
    CommandHeapState* ptr = nullptr;
    const auto it = shard.commands.find(cmd);
    if (it != shard.commands.end() && it->second != nullptr) {
        ptr = it->second.get();
    } else if (create_if_missing) {
        ptr = LookupOrCreateCmdHeapLocked(shard, cmd);
    }
    if (ptr != nullptr) {
        if (known_device == VK_NULL_HANDLE && out_max_push != nullptr) {
            const DeviceHeapFacts facts = DeviceFactsFast(gs, Device(cmd).device);
            max_push = facts.max_push_data_size;
        }
        if (max_push > 0) {
            ptr->max_push_data_size = max_push;
        }
        const uint64_t cur_ep = gs.cmd_erase_epoch.load(std::memory_order_acquire);
        const uint32_t slot = tls_heap_cmd.next & 1u;
        tls_heap_cmd.next = slot ^ 1u;
        tls_heap_cmd.slots[slot] = HeapCmdTlsSlot{cmd, ptr, max_push, cur_ep};
        if (out_max_push != nullptr) {
            *out_max_push = max_push;
        }
    }
    return ptr;
}

void ResetCmdHeapStateInPlace(GlobalHeapState& gs, VkCommandBuffer cmd) {
    if (CommandHeapState* chs = RecordingHeapCmdFast(gs, cmd, /*create_if_missing=*/false)) {
        chs->ClearKeepCapacity();
    }
}

inline void SpinPause(uint32_t spins) {
    if ((spins & 63u) == 0u) {
        std::this_thread::yield();
        return;
    }
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

size_t FlatUboBaseSet(uint64_t hash) {
    return static_cast<size_t>(hash ^ (hash >> 17) ^ (hash >> 33)) &
           (DeviceHeapState::kFlatUboSets - 1);
}

void FlatUboUpsert(DeviceHeapState& dev, uint64_t hash, VkDeviceAddress addr, VkDeviceSize size) {
    if (!dev.flat_ubo_table) {
        return;
    }
    auto& set = dev.flat_ubo_table[FlatUboBaseSet(hash)];
    uint32_t s = set.seq.load(std::memory_order_relaxed);
    uint32_t spins = 0;
    for (;;) {
        if ((s & 1u) != 0) {
            SpinPause(++spins);
            s = set.seq.load(std::memory_order_relaxed);
            continue;
        }
        if (set.seq.compare_exchange_weak(s, s + 1u, std::memory_order_acquire,
                                           std::memory_order_relaxed)) {
            break;
        }
    }
    size_t first_empty = SIZE_MAX;
    bool updated_in_set = false;
    for (size_t w = 0; w < DeviceHeapState::kFlatUboWays; ++w) {
        auto& way = set.ways[w];
        if (way.valid.load(std::memory_order_relaxed) == 0) {
            if (first_empty == SIZE_MAX) {
                first_empty = w;
            }
            continue;
        }
        if (way.hash.load(std::memory_order_relaxed) == hash) {
            way.address.store(addr, std::memory_order_relaxed);
            way.size.store(size, std::memory_order_relaxed);
            updated_in_set = true;
            break;
        }
    }
    if (!updated_in_set && first_empty != SIZE_MAX) {
        auto& way = set.ways[first_empty];
        way.hash.store(hash, std::memory_order_relaxed);
        way.address.store(addr, std::memory_order_relaxed);
        way.size.store(size, std::memory_order_relaxed);
        way.valid.store(1, std::memory_order_relaxed);
        updated_in_set = true;
    }
    const bool overflowed = !updated_in_set;
    if (overflowed) {
        set.overflow.store(1, std::memory_order_relaxed);
    }
    uint32_t next_even = s + 2u;
    if (next_even == 0u) {
        next_even = 2u;
    }
    set.seq.store(next_even, std::memory_order_release);
    if (overflowed) {
        std::unique_lock ubo_guard{dev.ubo_mutex};
        if (dev.hash_to_ubo_range.size() >= kMaxDescriptorHashes &&
            dev.hash_to_ubo_range.find(hash) == dev.hash_to_ubo_range.end()) {
            dev.hash_to_ubo_range.clear();
        }
        dev.hash_to_ubo_range[hash] = DeviceHeapState::UboDescriptorRange{addr, size};
    }
}

bool FlatUboLookup(const DeviceHeapState& dev, uint64_t hash,
                   DeviceHeapState::UboDescriptorRange* out) {
    if (!dev.flat_ubo_table) {
        return false;
    }
    const auto& set = dev.flat_ubo_table[FlatUboBaseSet(hash)];
    uint32_t spins = 0;
    for (;;) {
        const uint32_t s1 = set.seq.load(std::memory_order_acquire);
        if (s1 == 0) {
            return false;
        }
        if ((s1 & 1u) != 0) {
            SpinPause(++spins);
            continue;
        }
        bool found = false;
        VkDeviceAddress found_addr = 0;
        VkDeviceSize found_size = 0;
        for (size_t w = 0; w < DeviceHeapState::kFlatUboWays; ++w) {
            const auto& way = set.ways[w];
            if (way.valid.load(std::memory_order_relaxed) != 0 &&
                way.hash.load(std::memory_order_relaxed) == hash) {
                found = true;
                found_addr = way.address.load(std::memory_order_relaxed);
                found_size = way.size.load(std::memory_order_relaxed);
                break;
            }
        }
        const uint8_t ov = set.overflow.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint32_t s2 = set.seq.load(std::memory_order_relaxed);
        if (s1 != s2) {
            continue;
        }
        if (found) {
            *out = DeviceHeapState::UboDescriptorRange{found_addr, found_size};
            return true;
        }
        if (ov == 0) {
            return false;
        }
        break;
    }
    std::shared_lock ubo_guard{dev.ubo_mutex};
    const auto uit = dev.hash_to_ubo_range.find(hash);
    if (uit != dev.hash_to_ubo_range.end()) {
        *out = uit->second;
        return true;
    }
    return false;
}

void EnsureFlatBdaReady(DeviceHeapState& dhs, std::shared_lock<std::shared_mutex>* guard) {
    while (dhs.flat_bda_dirty.load(std::memory_order_acquire)) {
        guard->unlock();
        {
            std::unique_lock uguard{dhs.bda_mutex};
            if (dhs.flat_bda_dirty.load(std::memory_order_relaxed)) {
                dhs.flat_bda.clear();
                dhs.flat_bda.reserve(dhs.bda_ranges.size());
                for (const auto& [start, entry] : dhs.bda_ranges) {
                    DeviceHeapState::FlatBdaEntry fe{};
                    fe.start = start;
                    fe.size = entry.size;
                    fe.buffer = entry.buffer;
                    const auto bit = dhs.bda_buffers.find(entry.buffer);
                    if (bit != dhs.bda_buffers.end() && bit->second.memory != VK_NULL_HANDLE) {
                        const auto mit = dhs.mapped_memories.find(bit->second.memory);
                        if (mit != dhs.mapped_memories.end() && mit->second.pointer != nullptr &&
                            bit->second.memory_offset >= mit->second.offset) {
                            const VkDeviceSize map_rel =
                                bit->second.memory_offset - mit->second.offset;
                            VkDeviceSize avail = entry.size;
                            bool ok = true;
                            if (mit->second.size != VK_WHOLE_SIZE) {
                                if (map_rel >= mit->second.size) {
                                    ok = false;
                                } else {
                                    avail = std::min<VkDeviceSize>(avail, mit->second.size - map_rel);
                                }
                            }
                            if (ok) {
                                fe.mapped_ptr = mit->second.pointer + map_rel;
                                fe.mapped_avail = avail;
                                const auto hcit = dhs.memory_host_cached.find(bit->second.memory);
                                fe.is_host_cached =
                                    (hcit != dhs.memory_host_cached.end()) && hcit->second;
                            }
                        }
                    }
                    dhs.flat_bda.push_back(fe);
                }
                dhs.flat_bda_dirty.store(false, std::memory_order_release);
            }
        }
        *guard = std::shared_lock<std::shared_mutex>{dhs.bda_mutex};
    }
}

const DeviceHeapState::FlatBdaEntry* FindFlatBda(const DeviceHeapState& dhs,
                                                 VkDeviceAddress addr) {
    if (addr == 0 || dhs.flat_bda.empty()) {
        return nullptr;
    }
    auto it = std::upper_bound(
        dhs.flat_bda.begin(), dhs.flat_bda.end(), addr,
        [](VkDeviceAddress a, const DeviceHeapState::FlatBdaEntry& e) { return a < e.start; });
    if (it == dhs.flat_bda.begin()) {
        return nullptr;
    }
    --it;
    const VkDeviceSize off = addr - it->start;
    if (it->size == 0 || off >= it->size) {
        return nullptr;
    }
    return &(*it);
}

uint32_t DescriptorWordsLocked(const DeviceHeapState& dev, VkDescriptorType type) {
    switch (type) {
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        return dev.sampled_image_words;
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        return dev.storage_image_words;
    case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
        return dev.input_attachment_words;
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        return dev.uniform_buffer_words;
    default:
        return 0;
    }
}

void WriteSingleTableLocked(DeviceHeapState& dev, TableBuffer* dst,
                            const std::unordered_set<VkImage>& drs_images,
                            const std::unordered_set<VkImage>* exclude_images, float scale_x,
                            float scale_y, bool active, uint32_t gen, const char* tag) {
    if (dst == nullptr) {
        return;
    }
    uint32_t count = 0;
    if (active && (scale_x < 1.0f || scale_y < 1.0f)) {
        for (VkImage img : drs_images) {
            if (exclude_images != nullptr && exclude_images->count(img) != 0) {
                continue;
            }
            const auto it = dev.image_to_hashes.find(img);
            if (it == dev.image_to_hashes.end()) {
                continue;
            }
            for (const uint64_t h : it->second) {
                if (count >= kMaxTableEntries) {
                    break;
                }
                bool duplicate = false;
                for (uint32_t j = 0; j < count; ++j) {
                    uint64_t existing = 0;
                    if (dev.use_hash64) {
                        existing = dst->entries[j].hash;
                    } else {
                        TableEntry32 e32{};
                        std::memcpy(&e32, &dst->entries[j], sizeof(e32));
                        existing = static_cast<uint64_t>(e32.hash);
                    }
                    if (existing == h) {
                        duplicate = true;
                        break;
                    }
                }
                if (duplicate) {
                    continue;
                }
                if (dev.use_hash64) {
                    dst->entries[count++] = TableEntry{h, scale_x, scale_y};
                } else {
                    const TableEntry32 e32{static_cast<uint32_t>(h), scale_x, scale_y, 0u};
                    std::memcpy(&dst->entries[count++], &e32, sizeof(e32));
                }
            }
            if (count >= kMaxTableEntries) {
                break;
            }
        }
    }
    dst->header.count = count;
    dst->header.pad0 = dev.cached_header_pad0;
    dst->header.pad1 = dev.cached_header_pad1;
    std::atomic_thread_fence(std::memory_order_release);
    dst->header.generation = gen;

    if (HeapLogEnabled()) {
        Log("bine-shader-mods: drs-heap %s table update dev=%p count=%u gen=%u scale=(%.4f,%.4f)\n",
            tag, static_cast<void*>(dev.device), count, gen, static_cast<double>(scale_x),
            static_cast<double>(scale_y));
        for (uint32_t i = 0; i < count; ++i) {
            if (dev.use_hash64) {
                Log("bine-shader-mods: drs-heap %s table[%u] hash=0x%016llx\n", tag, i,
                    static_cast<unsigned long long>(dst->entries[i].hash));
            } else {
                TableEntry32 e32{};
                std::memcpy(&e32, &dst->entries[i], sizeof(e32));
                Log("bine-shader-mods: drs-heap %s table[%u] hash=0x%08x\n", tag, i, e32.hash);
            }
        }
    }
}

void RebuildTablesLocked(DeviceHeapState& dev, float scale_x, float scale_y, bool active) {
    if (dev.mapped == nullptr) {
        return;
    }
    const uint32_t gen = ++dev.generation;
    g_table_rebuild_seq.fetch_add(1, std::memory_order_release);
    const uint32_t rslot = dev.active_ring_slot % kTableRingSlots;
    TableBuffer* ring_pre = &dev.mapped[2u + rslot * 2u];
    TableBuffer* ring_post = &dev.mapped[2u + rslot * 2u + 1u];
    WriteSingleTableLocked(dev, ring_pre, dev.drs_targets, nullptr, scale_x, scale_y, active,
                           gen, "pre");
    WriteSingleTableLocked(dev, ring_post, dev.drs_targets, &dev.upscaled_sources, scale_x,
                           scale_y, active, gen, "post");
    ring_post->header.pad0 = static_cast<uint32_t>((2u + rslot * 2u) * sizeof(TableBuffer));
    if (!dev.gpu_sync_active) {
        // Mirror active ring snapshot into [0]/[1] only before GPU-ordered vkCmdUpdateBuffer sync
        // is active (e.g. unit tests without command buffers).
        dev.mapped[0] = *ring_pre;
        dev.mapped[1] = *ring_post;
    }
}

uint64_t HashDescriptorForDevice(bool use_hash64, const uint32_t* words, uint32_t word_count) {
    return use_hash64 ? HashDescriptorWords64(words, word_count)
                      : static_cast<uint64_t>(HashDescriptorWords(words, word_count));
}

uint64_t HashDescriptorBytesForDevice(bool use_hash64, const void* addr, uint32_t word_count) {
    if (word_count == 0 || word_count > 32) {
        return 0;
    }
    uint32_t aligned_words[32];
    std::memcpy(aligned_words, addr, static_cast<size_t>(word_count) * 4u);
    return HashDescriptorForDevice(use_hash64, aligned_words, word_count);
}

// The descriptor prefilter is on by default; BINE_DRS_HASH_FILTER=0 restores hashing every
// written descriptor (A/B measurement and an escape hatch if a target-capable image is missed).
inline bool HashFilterEnabled() { return (HeapEnvFlags() & 2u) != 0; }

// 64-bit avalanche of a non-dispatchable handle: the slot index and the stored tag come from the
// same mix, so a recycled handle never inherits another image's classification.
template <typename T>
uint64_t ImageHandleBitsImpl(T image) {
    if constexpr (std::is_pointer_v<T>) {
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(image));
    } else {
        return static_cast<uint64_t>(image);
    }
}

uint64_t ImageHandleBits(VkImage image) { return ImageHandleBitsImpl(image); }

uint64_t MixImageHandle(VkImage image) {
    uint64_t value = ImageHandleBits(image);
    value ^= value >> 33;
    value *= 0xff51afd7ed558ccdull;
    value ^= value >> 33;
    value *= 0xc4ceb9fe1a85ec53ull;
    value ^= value >> 33;
    return value;
}

size_t ImageFilterSlotFromMix(uint64_t mix) {
    return static_cast<size_t>(mix >> 40) & (kImageFilterSlots - 1);
}

bool ImageIsNeverTarget(const DeviceHeapState& dev, uint64_t mix) {
    return dev.image_never_target[ImageFilterSlotFromMix(mix)].load(std::memory_order_acquire) ==
           (mix | 1ull);
}

struct PendingImageDescriptorWrite {
    uint64_t hash;
    VkImage image;
    VkDescriptorType type;
};

struct PendingUboDescriptorWrite {
    uint64_t hash;
    VkDeviceAddress address;
    VkDeviceSize size;
};

// Applies hashed image descriptor writes under one device lock. Called with at most
// kDescriptorWriteBatch entries so a large bindless write does not hold the lock for the whole call.
// Table rebuilds are left to the caller: one rebuild per call, as before, instead of one per batch.
void FlushImageDescriptorWrites(DeviceHeapState& dev, const PendingImageDescriptorWrite* writes,
                                size_t count, bool* table_dirty) {
    if (count == 0) {
        return;
    }
    std::scoped_lock dev_guard{dev.mutex};
    for (size_t i = 0; i < count; ++i) {
        const uint64_t hash = writes[i].hash;
        const VkImage image = writes[i].image;
        if (dev.hash_to_image.size() >= kMaxDescriptorHashes &&
            dev.hash_to_image.find(hash) == dev.hash_to_image.end()) {
            dev.hash_to_image.clear();
            dev.image_to_hashes.clear();
        }
        dev.hash_to_image[hash] = image;
        auto& hashes = dev.image_to_hashes[image];
        if (std::find(hashes.begin(), hashes.end(), hash) == hashes.end()) {
            hashes.push_back(hash);
            if (dev.last_active && dev.drs_targets.count(image) != 0) {
                *table_dirty = true;
            }
        }
        if (HeapLogEnabled()) {
            if (dev.use_hash64) {
                Log("bine-shader-mods: drs-heap write hash=0x%016llx image=0x%llx type=%d\n",
                    static_cast<unsigned long long>(hash), (unsigned long long)(image),
                    static_cast<int>(writes[i].type));
            } else {
                Log("bine-shader-mods: drs-heap write hash=0x%08x image=0x%llx type=%d\n",
                    static_cast<uint32_t>(hash), (unsigned long long)(image),
                    static_cast<int>(writes[i].type));
            }
        }
    }
}

void FlushUboDescriptorWrites(DeviceHeapState& dev, const PendingUboDescriptorWrite* writes,
                              size_t count) {
    if (count == 0) {
        return;
    }
    const bool log_on = HeapLogEnabled();
    if (DrsPerf::HeapFast() && dev.flat_ubo_table) {
        for (size_t i = 0; i < count; ++i) {
            FlatUboUpsert(dev, writes[i].hash, writes[i].address, writes[i].size);
            if (log_on) {
                if (dev.use_hash64) {
                    Log("bine-shader-mods: drs-heap write ubo hash=0x%016llx addr=0x%llx size=%llu\n",
                        static_cast<unsigned long long>(writes[i].hash),
                        static_cast<unsigned long long>(writes[i].address),
                        static_cast<unsigned long long>(writes[i].size));
                } else {
                    Log("bine-shader-mods: drs-heap write ubo hash=0x%08x addr=0x%llx size=%llu\n",
                        static_cast<uint32_t>(writes[i].hash),
                        static_cast<unsigned long long>(writes[i].address),
                        static_cast<unsigned long long>(writes[i].size));
                }
            }
        }
        return;
    }
    std::unique_lock ubo_guard{dev.ubo_mutex};
    for (size_t i = 0; i < count; ++i) {
        const uint64_t hash = writes[i].hash;
        if (dev.hash_to_ubo_range.size() >= kMaxDescriptorHashes &&
            dev.hash_to_ubo_range.find(hash) == dev.hash_to_ubo_range.end()) {
            dev.hash_to_ubo_range.clear();
        }
        dev.hash_to_ubo_range[hash] =
            DeviceHeapState::UboDescriptorRange{writes[i].address, writes[i].size};
        if (log_on) {
            if (dev.use_hash64) {
                Log("bine-shader-mods: drs-heap write ubo hash=0x%016llx addr=0x%llx size=%llu\n",
                    static_cast<unsigned long long>(hash),
                    static_cast<unsigned long long>(writes[i].address),
                    static_cast<unsigned long long>(writes[i].size));
            } else {
                Log("bine-shader-mods: drs-heap write ubo hash=0x%08x addr=0x%llx size=%llu\n",
                    static_cast<uint32_t>(hash),
                    static_cast<unsigned long long>(writes[i].address),
                    static_cast<unsigned long long>(writes[i].size));
            }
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

uint64_t HashDescriptorWords64(const uint32_t* words, uint32_t word_count) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint32_t i = 0; i < word_count; ++i) {
        h ^= static_cast<uint64_t>(words[i]);
        h *= 0x100000001b3ull;
    }
    return h;
}

uint64_t TableAddress(VkDevice device, bool post_upscale) {
    if (device == VK_NULL_HANDLE) {
        return 0;
    }
    GlobalHeapState& gs = State();
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return 0;
    }
    return post_upscale ? it->second->post_table_address : it->second->table_address;
}

uint64_t TableRingAddress(VkDevice device, uint32_t ring_index, bool post_upscale) {
    if (device == VK_NULL_HANDLE) {
        return 0;
    }
    GlobalHeapState& gs = State();
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end() || it->second->ring_base_address == 0) {
        return 0;
    }
    const uint32_t slot = ring_index % kTableRingSlots;
    return it->second->ring_base_address +
           static_cast<uint64_t>(slot * 2u + (post_upscale ? 1u : 0u)) * sizeof(TableBuffer);
}

uint32_t AdvanceTableRingSlot(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return 0;
    }
    DeviceHeapState* dev = nullptr;
    {
        GlobalHeapState& gs = State();
        std::shared_lock guard{gs.mutex};
        const auto it = gs.devices.find(device);
        if (it == gs.devices.end()) {
            return 0;
        }
        dev = it->second.get();
    }
    std::scoped_lock dev_guard{dev->mutex};
    const uint32_t prev_slot = dev->active_ring_slot % kTableRingSlots;
    dev->active_ring_slot = (dev->active_ring_slot + 1u) % kTableRingSlots;
    const uint32_t new_slot = dev->active_ring_slot;
    if (dev->mapped != nullptr) {
        // Carry forward steady-state snapshot into the new frame's ring slot without touching
        // earlier in-flight ring slots.
        dev->mapped[2u + new_slot * 2u] = dev->mapped[2u + prev_slot * 2u];
        dev->mapped[2u + new_slot * 2u + 1u] = dev->mapped[2u + prev_slot * 2u + 1u];
        dev->mapped[2u + new_slot * 2u + 1u].header.pad0 =
            static_cast<uint32_t>((2u + new_slot * 2u) * sizeof(TableBuffer));
        if (!dev->gpu_sync_active) {
            dev->mapped[1].header.pad0 =
                static_cast<uint32_t>((2u + new_slot * 2u) * sizeof(TableBuffer));
        }
    }
    if (dev->kinematic_mapped != nullptr) {
        KinematicHistoryBuffer& dst_kin = dev->kinematic_mapped[1u + new_slot];
        dst_kin.header.count = 0;
        dst_kin.header.generation = ++dev->kinematic_generation;
        dev->kinematic_mapped[0].header.count = 0;
        dev->kinematic_mapped[0].header.generation = dev->kinematic_generation;
    }
    return new_slot;
}

uint64_t MipBiasAddress(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return 0;
    }
    GlobalHeapState& gs = State();
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return 0;
    }
    return it->second->mip_bias_address;
}

void SetMipLodBias(VkDevice device, float bias) {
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
    if (dev->mapped == nullptr) {
        return;
    }
    float clamped = std::isfinite(bias) ? bias : 0.0f;
    const float limit = dev->max_sampler_lod_bias;
    if (clamped < -limit) {
        clamped = -limit;
    } else if (clamped > limit) {
        clamped = limit;
    }
    if (clamped == dev->last_mip_lod_bias) {
        return;
    }
    dev->last_mip_lod_bias = clamped;
    constexpr size_t kTotalTables = 2u + kTableRingSlots * 2u;
    auto* slot = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(dev->mapped) +
                                          sizeof(TableBuffer) * kTotalTables);
    std::memcpy(slot, &clamped, sizeof(clamped));
}

uint64_t KinematicTableAddress(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return 0;
    }
    GlobalHeapState& gs = State();
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return 0;
    }
    return it->second->kinematic_table_address;
}

uint64_t KinematicRingAddress(VkDevice device, uint32_t ring_index) {
    if (device == VK_NULL_HANDLE) {
        return 0;
    }
    GlobalHeapState& gs = State();
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end() || it->second->kinematic_ring_base_address == 0) {
        return 0;
    }
    const uint32_t slot = ring_index % kTableRingSlots;
    return it->second->kinematic_ring_base_address +
           static_cast<uint64_t>(slot) * sizeof(KinematicHistoryBuffer);
}

void WriteKinematicHistory(VkDevice device, const KinematicHistoryEntry* entries,
                           uint32_t entry_count, const float* bone_vec4_data,
                           uint32_t bone_vec4_count) {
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
    if (dev->kinematic_mapped == nullptr) {
        return;
    }
    const uint32_t clamped_entries =
        entries != nullptr ? std::min(entry_count, kMaxKinematicEntries) : 0u;
    const uint32_t clamped_bones =
        bone_vec4_data != nullptr ? std::min(bone_vec4_count, kMaxKinematicBoneVec4s) : 0u;
    const uint32_t gen = ++dev->kinematic_generation;
    const uint32_t rslot = dev->active_ring_slot % kTableRingSlots;

    auto write_slot = [&](KinematicHistoryBuffer* dst) {
        if (clamped_entries > 0) {
            std::memcpy(dst->entries, entries, clamped_entries * sizeof(KinematicHistoryEntry));
        }
        if (clamped_bones > 0) {
            std::memcpy(dst->prev_bones_vec4, bone_vec4_data, clamped_bones * 4u * sizeof(float));
        }
        dst->header.pad0 = clamped_bones;
        dst->header.pad1 = rslot;
        std::atomic_thread_fence(std::memory_order_release);
        dst->header.count = clamped_entries;
        dst->header.generation = gen;
    };

    write_slot(&dev->kinematic_mapped[1u + rslot]);
    write_slot(&dev->kinematic_mapped[0]);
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
    if (!gs.any_device.load(std::memory_order_acquire)) {
        return false;
    }
    return DeviceFactsFast(gs, device).present;
}

bool UseHash64(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return true;
    }
    GlobalHeapState& gs = State();
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    return it != gs.devices.end() ? it->second->use_hash64 : true;
}

void NoteDevice(VkDevice device, VkPhysicalDevice physical, VkInstance instance,
                PFN_vkGetInstanceProcAddr next_gipa,
                PFN_vkCreateBuffer create_buffer, PFN_vkDestroyBuffer destroy_buffer,
                PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements,
                PFN_vkAllocateMemory allocate_memory, PFN_vkFreeMemory free_memory,
                PFN_vkBindBufferMemory bind_buffer_memory,
                PFN_vkMapMemory map_memory, PFN_vkUnmapMemory unmap_memory,
                PFN_vkGetBufferDeviceAddress get_buffer_device_address,
                bool shader_int64) {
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
    if (DrsPerf::HeapFast()) {
        state->flat_ubo_table =
            std::make_unique<DeviceHeapState::FlatUboSet[]>(DeviceHeapState::kFlatUboSets);
    }
    state->use_hash64 = shader_int64;
    state->destroy_buffer = destroy_buffer;
    state->free_memory = free_memory;
    state->unmap_memory = unmap_memory;
    state->sampled_image_words =
        static_cast<uint32_t>(get_desc_size(physical, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) / 4);
    state->storage_image_words =
        static_cast<uint32_t>(get_desc_size(physical, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) / 4);
    state->input_attachment_words =
        static_cast<uint32_t>(get_desc_size(physical, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) / 4);
    state->uniform_buffer_words =
        static_cast<uint32_t>(get_desc_size(physical, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) / 4);

#ifdef VK_EXT_descriptor_heap
    if (const auto get_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            next_gipa(instance, "vkGetPhysicalDeviceProperties2"));
        get_props2 != nullptr) {
        VkPhysicalDeviceDescriptorHeapPropertiesEXT heap_props{};
        heap_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &heap_props;
        get_props2(physical, &props2);
        if (heap_props.maxPushDataSize > 0 && heap_props.maxPushDataSize <= UINT32_MAX) {
            state->max_push_data_size = static_cast<uint32_t>(heap_props.maxPushDataSize);
        }
        if (props2.properties.limits.maxSamplerLodBias >= 0.0f &&
            std::isfinite(props2.properties.limits.maxSamplerLodBias)) {
            state->max_sampler_lod_bias = props2.properties.limits.maxSamplerLodBias;
        }
    }
#endif

    constexpr size_t kTotalTables = 2u + kTableRingSlots * 2u;
    constexpr size_t kTotalKinematicSlots = 1u + kTableRingSlots;
    constexpr size_t kTotalSceneInfoSlots = 1u + kSceneInfoRingSlots;
    constexpr VkDeviceSize kMipSlotOffset = sizeof(TableBuffer) * kTotalTables;
    constexpr VkDeviceSize kKinematicOffset = kMipSlotOffset + 16;
    constexpr VkDeviceSize kSceneInfoOffset =
        kKinematicOffset + sizeof(KinematicHistoryBuffer) * kTotalKinematicSlots;
    constexpr VkDeviceSize kTableBufBytes =
        kSceneInfoOffset + sizeof(SceneObjectMvInfoSlot) * kTotalSceneInfoSlots;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = kTableBufBytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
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
    if (map_memory(device, state->table_memory, 0, kTableBufBytes, 0, &mapped) !=
            VK_SUCCESS ||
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
    std::memset(state->mapped, 0, kTableBufBytes);

    VkBufferDeviceAddressInfo bdai{};
    bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer = state->table_buffer;
    state->table_address = get_buffer_device_address(device, &bdai);
    state->post_table_address =
        state->table_address != 0 ? state->table_address + sizeof(TableBuffer) : 0;
    state->ring_base_address =
        state->table_address != 0 ? state->table_address + sizeof(TableBuffer) * 2 : 0;
    state->mip_bias_address =
        state->table_address != 0 ? state->table_address + kMipSlotOffset : 0;
    state->kinematic_mapped = reinterpret_cast<KinematicHistoryBuffer*>(
        reinterpret_cast<uint8_t*>(mapped) + kKinematicOffset);
    state->kinematic_table_address =
        state->table_address != 0 ? state->table_address + kKinematicOffset : 0;
    state->kinematic_ring_base_address =
        state->kinematic_table_address != 0
            ? state->kinematic_table_address + sizeof(KinematicHistoryBuffer)
            : 0;
    state->scene_info_mapped = reinterpret_cast<SceneObjectMvInfoSlot*>(
        reinterpret_cast<uint8_t*>(mapped) + kSceneInfoOffset);
    state->scene_info_address =
        state->table_address != 0 ? state->table_address + kSceneInfoOffset : 0;
    state->scene_info_offset = kSceneInfoOffset;

    if (HeapLogEnabled()) {
        Log("bine-shader-mods: drs-heap: device=%p enabled (sampled_words=%u storage_words=%u "
            "hash64=%d pre_bda=0x%llx post_bda=0x%llx)\n",
            static_cast<void*>(device), state->sampled_image_words, state->storage_image_words,
            state->use_hash64 ? 1 : 0, static_cast<unsigned long long>(state->table_address),
            static_cast<unsigned long long>(state->post_table_address));
    }

    GlobalHeapState& gs = State();
    std::unique_lock guard{gs.mutex};
    gs.devices[device] = std::move(state);
    gs.any_device.store(true, std::memory_order_release);
    device_state_epoch.fetch_add(1, std::memory_order_release);
    gs.cmd_erase_epoch.fetch_add(1, std::memory_order_acq_rel);
    gs.table_mut_epoch.fetch_add(1, std::memory_order_acq_rel);
    g_table_rebuild_seq.fetch_add(1, std::memory_order_release);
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
        gs.any_device.store(!gs.devices.empty(), std::memory_order_release);
        device_state_epoch.fetch_add(1, std::memory_order_release);
        gs.cmd_erase_epoch.fetch_add(1, std::memory_order_acq_rel);
        gs.table_mut_epoch.fetch_add(1, std::memory_order_acq_rel);
        g_table_rebuild_seq.fetch_add(1, std::memory_order_release);
    }
    if (state->mapped != nullptr && state->unmap_memory != nullptr &&
        state->table_memory != VK_NULL_HANDLE) {
        state->unmap_memory(device, state->table_memory);
        state->mapped = nullptr;
        state->kinematic_mapped = nullptr;
    }
    if (state->table_buffer != VK_NULL_HANDLE && state->destroy_buffer != nullptr) {
        state->destroy_buffer(device, state->table_buffer, nullptr);
        state->table_buffer = VK_NULL_HANDLE;
    }
    if (state->table_memory != VK_NULL_HANDLE && state->free_memory != nullptr) {
        state->free_memory(device, state->table_memory, nullptr);
        state->table_memory = VK_NULL_HANDLE;
    }
    if (state->transparent_mask_buffer != VK_NULL_HANDLE && state->destroy_buffer != nullptr) {
        state->destroy_buffer(device, state->transparent_mask_buffer, nullptr);
        state->transparent_mask_buffer = VK_NULL_HANDLE;
    }
    if (state->transparent_mask_memory != VK_NULL_HANDLE && state->free_memory != nullptr) {
        state->free_memory(device, state->transparent_mask_memory, nullptr);
        state->transparent_mask_memory = VK_NULL_HANDLE;
    }
    if (state->object_mv_buffer != VK_NULL_HANDLE && state->destroy_buffer != nullptr) {
        state->destroy_buffer(device, state->object_mv_buffer, nullptr);
        state->object_mv_buffer = VK_NULL_HANDLE;
    }
    if (state->object_mv_memory != VK_NULL_HANDLE && state->free_memory != nullptr) {
        state->free_memory(device, state->object_mv_memory, nullptr);
        state->object_mv_memory = VK_NULL_HANDLE;
    }
    if (state->reactive_buffer != VK_NULL_HANDLE && state->destroy_buffer != nullptr) {
        state->destroy_buffer(device, state->reactive_buffer, nullptr);
        state->reactive_buffer = VK_NULL_HANDLE;
    }
    if (state->reactive_memory != VK_NULL_HANDLE && state->free_memory != nullptr) {
        state->free_memory(device, state->reactive_memory, nullptr);
        state->reactive_memory = VK_NULL_HANDLE;
    }
}

void NoteWrittenResourceDescriptors(VkDevice device, uint32_t resource_count,
                                    const VkResourceDescriptorInfoEXT* resources,
                                    const VkHostAddressRangeEXT* descriptors) {
    if (device == VK_NULL_HANDLE || resource_count == 0 || resources == nullptr ||
        descriptors == nullptr) {
        return;
    }
    const bool heap_fast = DrsPerf::HeapFast();
    DeviceHeapState* dev = nullptr;
    if (heap_fast) {
        GlobalHeapState& gs = State();
        if (!gs.any_device.load(std::memory_order_relaxed)) {
            return;
        }
        dev = DeviceFactsFast(gs, device).dev_ptr;
        if (dev == nullptr) {
            return;
        }
    } else {
        GlobalHeapState& gs = State();
        std::shared_lock guard{gs.mutex};
        const auto it = gs.devices.find(device);
        if (it == gs.devices.end()) {
            return;
        }
        dev = it->second.get();
    }

    const bool filter = HashFilterEnabled();
    const uint32_t ubo_words = dev->uniform_buffer_words;
    const bool want_ubo = ubo_words > 0 && ubo_words <= 32;
    const size_t ubo_bytes = want_ubo ? static_cast<size_t>(ubo_words) * 4u : 0;

    // Fast path for single-descriptor UBO writes (the common DXVK dynamic UBO path).
    if (heap_fast && resource_count == 1 &&
        resources[0].type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && dev->flat_ubo_table &&
        !HeapLogEnabled()) {
        if (!want_ubo) {
            return;
        }
        const VkDeviceAddressRangeEXT* addr_range = resources[0].data.pAddressRange;
        if (addr_range == nullptr || addr_range->address == 0 || addr_range->size == 0 ||
            (filter && addr_range->size < 64) || descriptors[0].address == nullptr ||
            descriptors[0].size < ubo_bytes) {
            return;
        }
        const uint64_t h =
            HashDescriptorBytesForDevice(dev->use_hash64, descriptors[0].address, ubo_words);
        FlatUboUpsert(*dev, h, addr_range->address, addr_range->size);
        return;
    }
    std::array<PendingImageDescriptorWrite, kDescriptorWriteBatch> image_writes;
    std::array<PendingUboDescriptorWrite, kDescriptorWriteBatch> ubo_writes;
    size_t image_count = 0;
    size_t ubo_count = 0;
    bool table_dirty = false;

    for (uint32_t i = 0; i < resource_count; ++i) {
        const VkDescriptorType type = resources[i].type;
        if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
            if (!want_ubo) {
                continue;
            }
            const VkDeviceAddressRangeEXT* addr_range = resources[i].data.pAddressRange;
            if (addr_range == nullptr || addr_range->address == 0 || addr_range->size == 0) {
                continue;
            }
            if (filter && addr_range->size < 64) {
                continue;
            }
            if (descriptors[i].address == nullptr || descriptors[i].size < ubo_bytes) {
                continue;
            }
            ubo_writes[ubo_count++] = PendingUboDescriptorWrite{
                HashDescriptorBytesForDevice(dev->use_hash64, descriptors[i].address, ubo_words),
                addr_range->address, addr_range->size};
            if (ubo_count == ubo_writes.size()) {
                FlushUboDescriptorWrites(*dev, ubo_writes.data(), ubo_count);
                ubo_count = 0;
            }
            continue;
        }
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
        const VkImage image = img_info->pView->image;
        const uint64_t image_mix = MixImageHandle(image);
        if (filter && ImageIsNeverTarget(*dev, image_mix)) {
            continue;
        }
        const uint32_t words = DescriptorWordsLocked(*dev, type);
        if (words == 0 || words > 32 || descriptors[i].address == nullptr ||
            descriptors[i].size < static_cast<size_t>(words) * 4u) {
            continue;
        }
        image_writes[image_count++] = PendingImageDescriptorWrite{
            HashDescriptorBytesForDevice(dev->use_hash64, descriptors[i].address, words), image,
            type};
        if (image_count == image_writes.size()) {
            FlushImageDescriptorWrites(*dev, image_writes.data(), image_count, &table_dirty);
            image_count = 0;
        }
    }
    if (ubo_count != 0) {
        FlushUboDescriptorWrites(*dev, ubo_writes.data(), ubo_count);
    }
    if (image_count != 0) {
        FlushImageDescriptorWrites(*dev, image_writes.data(), image_count, &table_dirty);
    }
    if (table_dirty) {
        std::scoped_lock dev_guard{dev->mutex};
        RebuildTablesLocked(*dev, dev->last_scale_x, dev->last_scale_y, dev->last_active);
    }
}

void NoteImage(VkDevice device, VkImage image, bool can_be_drs_target) {
    if (device == VK_NULL_HANDLE || image == VK_NULL_HANDLE || !HashFilterEnabled()) {
        return;
    }
    GlobalHeapState& gs = State();
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return;
    }
    DeviceHeapState& dev = *it->second;
    const uint64_t mix = MixImageHandle(image);
    dev.image_never_target[ImageFilterSlotFromMix(mix)].store(
        can_be_drs_target ? 0 : (mix | 1ull), std::memory_order_release);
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
    // A recycled VkImage handle must not inherit the destroyed image's classification. Clearing
    // the slot unconditionally is safe: a missing entry only means the next write is hashed.
    dev->image_never_target[ImageFilterSlotFromMix(MixImageHandle(image))].store(
        0, std::memory_order_release);
    const auto it = dev->image_to_hashes.find(image);
    if (it != dev->image_to_hashes.end()) {
        for (const uint64_t h : it->second) {
            const auto hit = dev->hash_to_image.find(h);
            if (hit != dev->hash_to_image.end() && hit->second == image) {
                dev->hash_to_image.erase(hit);
            }
        }
        dev->image_to_hashes.erase(it);
    }
    const bool erased_drs = dev->drs_targets.erase(image) > 0;
    const bool erased_ups = dev->upscaled_sources.erase(image) > 0;
    if (erased_drs || erased_ups) {
        State().table_mut_epoch.fetch_add(1, std::memory_order_acq_rel);
        if (dev->last_active) {
            RebuildTablesLocked(*dev, dev->last_scale_x, dev->last_scale_y, dev->last_active);
        }
    }
}

void NoteDrsRenderTargets(VkDevice device, const std::unordered_set<VkImage>& images,
                          float scale_x, float scale_y) {
    if (device == VK_NULL_HANDLE || images.empty() || (scale_x >= 1.0f && scale_y >= 1.0f)) {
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
    // A minor change in the resolved scene scale can be just extent rounding (e.g. a game
    // moving from a startup scene to the final resolution). Refresh shader values even then,
    // while retaining image membership for readers of earlier passes.
    constexpr float kScaleEpsilon = 0.01f;
    const bool scale_changed =
        !dev->last_active || dev->last_scale_x != scale_x || dev->last_scale_y != scale_y;
    const bool reset_targets =
        dev->last_active && (std::fabs(dev->last_scale_x - scale_x) > kScaleEpsilon ||
                             std::fabs(dev->last_scale_y - scale_y) > kScaleEpsilon);
    if (reset_targets) {
        dev->drs_targets.clear();
        dev->upscaled_sources.clear();
    }
    bool changed = false;
    for (VkImage img : images) {
        if (img == VK_NULL_HANDLE) {
            continue;
        }
        if (dev->drs_targets.insert(img).second) {
            changed = true;
        }
        // Do NOT drop img from upscaled_sources here: the table is one frame-wide buffer read when
        // the GPU executes, and the next frame's first DRS write to the scene target is recorded
        // while the GPU may still run this frame's post-upscale passes (POST table). An image that
        // is upscaled every frame stays an upscaled source; PRE readers see it via the PRE table.
        // Full-size (non-DRS) writes still remove it (NoteNonDrsImageWrites).
    }
    if (scale_changed || changed) {
        dev->last_active = true;
        dev->last_scale_x = scale_x;
        dev->last_scale_y = scale_y;
        RebuildTablesLocked(*dev, scale_x, scale_y, true);
    }
}

void NoteNonDrsImageWrites(VkDevice device, const VkImage* images, size_t count) {
    if (device == VK_NULL_HANDLE || images == nullptr || count == 0) {
        return;
    }
    DeviceHeapState* dev = nullptr;
    {
        GlobalHeapState& gs = State();
        if (DrsPerf::BindPassFastR4()) {
            dev = DeviceFactsFast(gs, device).dev_ptr;
            if (dev == nullptr) {
                return;
            }
        } else {
            std::shared_lock guard{gs.mutex};
            const auto it = gs.devices.find(device);
            if (it == gs.devices.end()) {
                return;
            }
            dev = it->second.get();
        }
    }
    std::scoped_lock dev_guard{dev->mutex};
    if (DrsPerf::BindPassFastR4() && dev->drs_targets.empty() && dev->upscaled_sources.empty()) {
        return;
    }
    bool erased = false;
    for (size_t i = 0; i < count; ++i) {
        const VkImage img = images[i];
        if (img == VK_NULL_HANDLE) {
            continue;
        }
        if (!dev->drs_targets.empty() && dev->drs_targets.erase(img) > 0) {
            erased = true;
        }
        if (!dev->upscaled_sources.empty() && dev->upscaled_sources.erase(img) > 0) {
            erased = true;
        }
    }
    if (erased) {
        State().table_mut_epoch.fetch_add(1, std::memory_order_acq_rel);
        if (dev->last_active) {
            RebuildTablesLocked(*dev, dev->last_scale_x, dev->last_scale_y, true);
        }
    }
}

void NoteNonDrsImageWrites(VkDevice device, const std::vector<VkImage>& images) {
    if (!images.empty()) {
        NoteNonDrsImageWrites(device, images.data(), images.size());
    }
}

void NoteUpscaledSource(VkDevice device, VkImage image) {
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
    if (dev->upscaled_sources.insert(image).second) {
        State().table_mut_epoch.fetch_add(1, std::memory_order_acq_rel);
        if (dev->last_active) {
            RebuildTablesLocked(*dev, dev->last_scale_x, dev->last_scale_y, true);
        }
    }
}

uint64_t TableMutationEpoch() {
    return State().table_mut_epoch.load(std::memory_order_acquire);
}

#ifdef VK_EXT_descriptor_heap
void NoteBindResourceHeapFast(VkDevice dev, VkCommandBuffer cmd,
                              const VkBindHeapInfoEXT* bind_info) {
    GlobalHeapState& gs = State();
    if (cmd == VK_NULL_HANDLE || bind_info == nullptr ||
        !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    if (DrsPerf::HeapFast()) {
        CommandHeapState* chs =
            RecordingHeapCmdFast(gs, cmd, /*create_if_missing=*/true, dev);
        if (chs == nullptr) {
            return;
        }
        chs->resource_heap = *bind_info;
        chs->resource_heap.pNext = nullptr;
        chs->resource_heap_address = bind_info->heapRange.address;
        chs->resource_heap_size = bind_info->heapRange.size;
        chs->has_resource_heap = true;
        ++chs->push_seq;
        return;
    }
    if (!HeapMode(dev)) {
        return;
    }
    CommandHeapState* chs_ptr = RecordingHeapCmdFast(gs, cmd, /*create_if_missing=*/true);
    if (chs_ptr == nullptr) return;
    CommandHeapState& chs = *chs_ptr;
    chs.resource_heap = *bind_info;
    chs.resource_heap.pNext = nullptr;
    chs.resource_heap_address = bind_info->heapRange.address;
    chs.resource_heap_size = bind_info->heapRange.size;
    chs.has_resource_heap = true;
    ++chs.push_seq;
}

void NoteBindResourceHeap(VkCommandBuffer cmd, const VkBindHeapInfoEXT* bind_info) {
    if (cmd == VK_NULL_HANDLE) {
        return;
    }
    NoteBindResourceHeapFast(Device(cmd).device, cmd, bind_info);
}

void NoteBindSamplerHeapFast(VkDevice dev, VkCommandBuffer cmd,
                             const VkBindHeapInfoEXT* bind_info) {
    GlobalHeapState& gs = State();
    if (cmd == VK_NULL_HANDLE || bind_info == nullptr ||
        !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    if (DrsPerf::HeapFast()) {
        CommandHeapState* chs =
            RecordingHeapCmdFast(gs, cmd, /*create_if_missing=*/true, dev);
        if (chs == nullptr) {
            return;
        }
        chs->sampler_heap = *bind_info;
        chs->sampler_heap.pNext = nullptr;
        chs->has_sampler_heap = true;
        return;
    }
    if (!HeapMode(dev)) {
        return;
    }
    CommandHeapState* chs_ptr = RecordingHeapCmdFast(gs, cmd, /*create_if_missing=*/true);
    if (chs_ptr == nullptr) return;
    CommandHeapState& chs = *chs_ptr;
    chs.sampler_heap = *bind_info;
    chs.sampler_heap.pNext = nullptr;
    chs.has_sampler_heap = true;
}

void NoteBindSamplerHeap(VkCommandBuffer cmd, const VkBindHeapInfoEXT* bind_info) {
    if (cmd == VK_NULL_HANDLE) {
        return;
    }
    NoteBindSamplerHeapFast(Device(cmd).device, cmd, bind_info);
}

void NotePushDataFast(VkDevice dev, PFN_vkCmdPushDataEXT next_push, VkCommandBuffer cmd,
                      const VkPushDataInfoEXT* push_data_info) {
    GlobalHeapState& gs = State();
    if (cmd == VK_NULL_HANDLE || push_data_info == nullptr ||
        push_data_info->data.address == nullptr || push_data_info->data.size == 0 ||
        !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    if (push_data_info->data.size > UINT32_MAX - push_data_info->offset) {
        return;
    }
    if (DrsPerf::HeapFast()) {
        uint32_t max_push = 0;
        CommandHeapState* chs =
            RecordingHeapCmdFast(gs, cmd, /*create_if_missing=*/true, dev, &max_push);
        if (chs == nullptr) {
            return;
        }
        uint32_t end = push_data_info->offset + static_cast<uint32_t>(push_data_info->data.size);
        if (max_push > 0) {
            if (push_data_info->offset >= max_push) {
                return;
            }
            end = std::min(end, max_push);
        }
        const size_t copy_bytes = end - push_data_info->offset;
        uint8_t* dst = chs->EnsurePushCapacity(end, /*use_inline=*/true);
        std::memcpy(dst + push_data_info->offset, push_data_info->data.address, copy_bytes);
        chs->has_push_data = true;
        ++chs->push_seq;
        chs->push_min = std::min(chs->push_min, push_data_info->offset);
        chs->push_max = std::max(chs->push_max, end);
        if (chs->layer_jitter_pushed &&
            push_data_info->offset < kLayerJitterPushOffset + 8u &&
            end > kLayerJitterPushOffset) {
            const float repush_ndc[2] = {chs->layer_jitter_ndc[0], chs->layer_jitter_ndc[1]};
            const PFN_vkCmdPushDataEXT push_fn =
                next_push != nullptr ? next_push : Device(cmd).cmd_push_data_ext;
            if (push_fn != nullptr) {
                VkPushDataInfoEXT pdi{};
                pdi.sType = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT;
                pdi.offset = kLayerJitterPushOffset;
                pdi.data.address = repush_ndc;
                pdi.data.size = sizeof(repush_ndc);
                push_fn(cmd, &pdi);
            }
        }
        return;
    }
    const DeviceHeapFacts facts = DeviceFactsFast(gs, dev);
    if (!facts.present) {
        return;
    }
    const uint32_t max_push = facts.max_push_data_size;
    uint32_t end = push_data_info->offset + static_cast<uint32_t>(push_data_info->data.size);
    if (max_push > 0) {
        if (push_data_info->offset >= max_push) {
            return;
        }
        end = std::min(end, max_push);
    }
    const size_t copy_bytes = end - push_data_info->offset;
    bool repush_layer_jitter = false;
    float repush_ndc[2] = {0.0f, 0.0f};
    {
        CommandHeapState* chs_ptr = RecordingHeapCmdFast(gs, cmd, /*create_if_missing=*/true);
        if (chs_ptr == nullptr) return;
        CommandHeapState& chs = *chs_ptr;
        uint8_t* dst = chs.EnsurePushCapacity(end, /*use_inline=*/false);
        std::memcpy(dst + push_data_info->offset, push_data_info->data.address, copy_bytes);
        chs.has_push_data = true;
        ++chs.push_seq;
        chs.push_min = std::min(chs.push_min, push_data_info->offset);
        chs.push_max = std::max(chs.push_max, end);
        if (chs.layer_jitter_pushed &&
            push_data_info->offset < kLayerJitterPushOffset + 8u &&
            end > kLayerJitterPushOffset) {
            repush_layer_jitter = true;
            repush_ndc[0] = chs.layer_jitter_ndc[0];
            repush_ndc[1] = chs.layer_jitter_ndc[1];
        }
    }
    if (repush_layer_jitter) {
        const PFN_vkCmdPushDataEXT push_fn =
            next_push != nullptr ? next_push : Device(cmd).cmd_push_data_ext;
        if (push_fn != nullptr) {
            VkPushDataInfoEXT pdi{};
            pdi.sType = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT;
            pdi.offset = kLayerJitterPushOffset;
            pdi.data.address = repush_ndc;
            pdi.data.size = sizeof(repush_ndc);
            push_fn(cmd, &pdi);
        }
    }
}

void NotePushData(VkCommandBuffer cmd, const VkPushDataInfoEXT* push_data_info) {
    if (cmd == VK_NULL_HANDLE) {
        return;
    }
    const DeviceData& d = Device(cmd);
    NotePushDataFast(d.device, d.cmd_push_data_ext, cmd, push_data_info);
}
#endif

void BeginCommandBuffer(VkCommandBuffer cmd) {
    GlobalHeapState& gs = State();
    if (!gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    ResetCmdHeapStateInPlace(gs, cmd);
}

void ResetCommandBuffer(VkCommandBuffer cmd) {
    GlobalHeapState& gs = State();
    if (!gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    ResetCmdHeapStateInPlace(gs, cmd);
}

void NoteCommandBuffers(VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers) {
    GlobalHeapState& gs = State();
    if (buffers == nullptr || count == 0 || !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    std::scoped_lock pool_guard{gs.pool_mutex};
    std::unordered_set<VkCommandBuffer>& children = gs.command_pool_buffers[pool];
    for (uint32_t i = 0; i < count; ++i) {
        children.insert(buffers[i]);
        EraseCmdHeapState(gs, buffers[i]);
    }
}

void ReleaseCommandBuffers(VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers) {
    GlobalHeapState& gs = State();
    if (buffers == nullptr || count == 0 || !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    std::scoped_lock pool_guard{gs.pool_mutex};
    const auto it = gs.command_pool_buffers.find(pool);
    for (uint32_t i = 0; i < count; ++i) {
        EraseCmdHeapState(gs, buffers[i]);
        if (it != gs.command_pool_buffers.end()) {
            it->second.erase(buffers[i]);
        }
    }
    if (it != gs.command_pool_buffers.end() && it->second.empty()) {
        gs.command_pool_buffers.erase(it);
    }
}

void ResetCommandPool(VkCommandPool pool) {
    GlobalHeapState& gs = State();
    if (!gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    std::scoped_lock pool_guard{gs.pool_mutex};
    const auto it = gs.command_pool_buffers.find(pool);
    if (it == gs.command_pool_buffers.end()) {
        return;
    }
    for (VkCommandBuffer cmd : it->second) {
        HeapCmdShard& shard = CmdShardFor(gs, cmd);
        std::scoped_lock sguard{shard.mutex};
        auto cit = shard.commands.find(cmd);
        if (cit != shard.commands.end() && cit->second != nullptr) {
            cit->second->ClearKeepCapacity();
        }
    }
}

void ForgetCommandPool(VkCommandPool pool) {
    GlobalHeapState& gs = State();
    if (!gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    std::scoped_lock pool_guard{gs.pool_mutex};
    const auto it = gs.command_pool_buffers.find(pool);
    if (it == gs.command_pool_buffers.end()) {
        return;
    }
    for (VkCommandBuffer cmd : it->second) {
        EraseCmdHeapState(gs, cmd);
    }
    gs.command_pool_buffers.erase(it);
}

void RestoreAppHeapState(VkCommandBuffer cmd) {
    if (cmd == VK_NULL_HANDLE) {
        return;
    }
    GlobalHeapState& gs = State();
    if (!gs.any_device.load(std::memory_order_acquire)) {
        DrsViewport::RestoreAppPipelinesAndViewport(cmd);
        return;
    }
    const DeviceData& d = Device(cmd);
    if (!HeapMode(d.device)) {
        DrsViewport::RestoreAppPipelinesAndViewport(cmd);
        return;
    }

#ifdef VK_EXT_descriptor_heap
    bool has_res = false;
    VkBindHeapInfoEXT res_heap{};
    bool has_samp = false;
    VkBindHeapInfoEXT samp_heap{};
    bool has_push = false;
    uint32_t push_min = 0;
    uint32_t push_max = 0;
    uint8_t stack_push[512];
    std::vector<uint8_t> heap_push;
    const uint8_t* push_ptr = nullptr;
    bool has_layer_jitter = false;
    float layer_jitter_ndc[2] = {0.0f, 0.0f};
    const bool use_inline = DrsPerf::HeapFast();

    {
        HeapCmdShard& shard = CmdShardFor(gs, cmd);
        std::scoped_lock guard{shard.mutex};
        const auto it = shard.commands.find(cmd);
        if (it != shard.commands.end() && it->second != nullptr) {
            const CommandHeapState& chs = *it->second;
            has_res = chs.has_resource_heap;
            res_heap = chs.resource_heap;
            has_samp = chs.has_sampler_heap;
            samp_heap = chs.sampler_heap;
            has_layer_jitter = chs.layer_jitter_pushed;
            layer_jitter_ndc[0] = chs.layer_jitter_ndc[0];
            layer_jitter_ndc[1] = chs.layer_jitter_ndc[1];
            const size_t total_push_sz = chs.PushByteSize(use_inline);
            const uint8_t* total_push_ptr = chs.PushBytes(use_inline);
            if (chs.has_push_data && chs.push_max > chs.push_min &&
                chs.push_max <= total_push_sz) {
                has_push = true;
                push_min = chs.push_min;
                push_max = chs.push_max;
                const size_t bytes = push_max - push_min;
                if (bytes <= sizeof(stack_push)) {
                    std::memcpy(stack_push, total_push_ptr + push_min, bytes);
                    push_ptr = stack_push;
                } else {
                    heap_push.assign(total_push_ptr + push_min, total_push_ptr + push_max);
                    push_ptr = heap_push.data();
                }
            }
        }
    }

    if (has_res && d.cmd_bind_resource_heap_ext != nullptr) {
        d.cmd_bind_resource_heap_ext(cmd, &res_heap);
    }
    if (has_samp && d.cmd_bind_sampler_heap_ext != nullptr) {
        d.cmd_bind_sampler_heap_ext(cmd, &samp_heap);
    }
    if (has_push && push_ptr != nullptr && d.cmd_push_data_ext != nullptr) {
        VkPushDataInfoEXT pdi{};
        pdi.sType = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT;
        pdi.offset = push_min;
        pdi.data.address = push_ptr;
        pdi.data.size = push_max - push_min;
        d.cmd_push_data_ext(cmd, &pdi);
    }
    if (has_layer_jitter && d.cmd_push_data_ext != nullptr) {
        VkPushDataInfoEXT pdi{};
        pdi.sType = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT;
        pdi.offset = kLayerJitterPushOffset;
        pdi.data.address = layer_jitter_ndc;
        pdi.data.size = sizeof(layer_jitter_ndc);
        d.cmd_push_data_ext(cmd, &pdi);
    }
#endif

    DrsViewport::RestoreAppPipelinesAndViewport(cmd);
}

bool SupportsLayerJitterPush(VkDevice device) {
    GlobalHeapState& gs = State();
    if (device == VK_NULL_HANDLE || !gs.any_device.load(std::memory_order_acquire)) {
        return false;
    }
    const DeviceHeapFacts facts = DeviceFactsFast(gs, device);
    return facts.present && facts.max_push_data_size >= kLayerJitterPushOffset + 8u;
}

void SetLayerJitterPush(VkCommandBuffer cmd, bool active, float jx_ndc, float jy_ndc,
                        bool ensure_valid) {
    GlobalHeapState& gs = State();
    if (cmd == VK_NULL_HANDLE || !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    const DeviceData& d = Device(cmd);
    if (!SupportsLayerJitterPush(d.device) || d.cmd_push_data_ext == nullptr) {
        return;
    }
#ifdef VK_EXT_descriptor_heap
    const float target[2] = {active ? jx_ndc : 0.0f, active ? jy_ndc : 0.0f};
    {
        CommandHeapState* chs_ptr = RecordingHeapCmdFast(gs, cmd, /*create_if_missing=*/true);
        if (chs_ptr == nullptr) return;
        CommandHeapState& chs = *chs_ptr;
        if (!chs.layer_jitter_pushed && !active && !ensure_valid) {
            return;
        }
        if (chs.layer_jitter_pushed && chs.layer_jitter_ndc[0] == target[0] &&
            chs.layer_jitter_ndc[1] == target[1]) {
            return;
        }
        chs.layer_jitter_pushed = true;
        chs.layer_jitter_active = active;
        chs.layer_jitter_ndc[0] = target[0];
        chs.layer_jitter_ndc[1] = target[1];
    }
    VkPushDataInfoEXT pdi{};
    pdi.sType = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT;
    pdi.offset = kLayerJitterPushOffset;
    pdi.data.address = target;
    pdi.data.size = sizeof(target);
    d.cmd_push_data_ext(cmd, &pdi);
#else
    (void)active;
    (void)jx_ndc;
    (void)jy_ndc;
    (void)ensure_valid;
#endif
}

bool GetCommandLayerJitterPush(VkCommandBuffer cmd, bool* out_active, float* out_jx_ndc,
                               float* out_jy_ndc) {
    if (out_active != nullptr) {
        *out_active = false;
    }
    if (out_jx_ndc != nullptr) {
        *out_jx_ndc = 0.0f;
    }
    if (out_jy_ndc != nullptr) {
        *out_jy_ndc = 0.0f;
    }
    GlobalHeapState& gs = State();
    if (cmd == VK_NULL_HANDLE || !gs.any_device.load(std::memory_order_acquire)) {
        return false;
    }
    const CommandHeapState* chs = RecordingHeapCmdFast(gs, cmd, /*create_if_missing=*/false);
    if (chs == nullptr || !chs->layer_jitter_pushed) {
        return false;
    }
    if (out_active != nullptr) {
        *out_active = chs->layer_jitter_active;
    }
    if (out_jx_ndc != nullptr) {
        *out_jx_ndc = chs->layer_jitter_ndc[0];
    }
    if (out_jy_ndc != nullptr) {
        *out_jy_ndc = chs->layer_jitter_ndc[1];
    }
    return true;
}

} // namespace BineShaderMods::DrsHeap

namespace BineShaderMods::DrsHeap {

bool IsUpscaledSource(VkDevice device, VkImage image) {
    if (device == VK_NULL_HANDLE || image == VK_NULL_HANDLE) {
        return false;
    }
    DeviceHeapState* dev = nullptr;
    {
        GlobalHeapState& gs = State();
        std::shared_lock guard{gs.mutex};
        const auto it = gs.devices.find(device);
        if (it == gs.devices.end()) {
            return false;
        }
        dev = it->second.get();
    }
    std::scoped_lock dev_guard{dev->mutex};
    return dev->upscaled_sources.count(image) > 0 && dev->drs_targets.count(image) > 0;
}

void NoteBuffer(VkDevice device, VkBuffer buffer, VkDeviceSize size) {
    GlobalHeapState& gs = State();
    if (device == VK_NULL_HANDLE || buffer == VK_NULL_HANDLE || size == 0 ||
        !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    std::shared_lock gs_guard{gs.mutex};
    const auto dit = gs.devices.find(device);
    if (dit == gs.devices.end()) {
        return;
    }
    DeviceHeapState& dhs = *dit->second;
    std::unique_lock bda_guard{dhs.bda_mutex};
    dhs.bda_buffers[buffer].size = size;
    dhs.flat_bda_dirty.store(true, std::memory_order_release);
}

void ForgetBuffer(VkDevice device, VkBuffer buffer) {
    GlobalHeapState& gs = State();
    if (device == VK_NULL_HANDLE || buffer == VK_NULL_HANDLE ||
        !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    std::shared_lock gs_guard{gs.mutex};
    const auto dit = gs.devices.find(device);
    if (dit == gs.devices.end()) {
        return;
    }
    DeviceHeapState& dhs = *dit->second;
    std::unique_lock bda_guard{dhs.bda_mutex};
    const auto it = dhs.bda_buffers.find(buffer);
    if (it != dhs.bda_buffers.end()) {
        if (it->second.address != 0) {
            const auto rit = dhs.bda_ranges.find(it->second.address);
            if (rit != dhs.bda_ranges.end() && rit->second.buffer == buffer) {
                dhs.bda_ranges.erase(rit);
            }
        }
        dhs.bda_buffers.erase(it);
        dhs.flat_bda_dirty.store(true, std::memory_order_release);
    }
}

void NoteBufferAddress(VkDevice device, VkBuffer buffer, VkDeviceAddress address) {
    GlobalHeapState& gs = State();
    if (device == VK_NULL_HANDLE || buffer == VK_NULL_HANDLE || address == 0 ||
        !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    std::shared_lock gs_guard{gs.mutex};
    const auto dit = gs.devices.find(device);
    if (dit == gs.devices.end()) {
        return;
    }
    DeviceHeapState& dhs = *dit->second;
    std::unique_lock bda_guard{dhs.bda_mutex};
    const auto it = dhs.bda_buffers.find(buffer);
    if (it == dhs.bda_buffers.end() || it->second.size == 0) {
        return;
    }
    if (it->second.address == address) {
        return;
    }
    if (it->second.address != 0) {
        const auto rit = dhs.bda_ranges.find(it->second.address);
        if (rit != dhs.bda_ranges.end() && rit->second.buffer == buffer) {
            dhs.bda_ranges.erase(rit);
        }
    }
    it->second.address = address;
    dhs.bda_ranges[address] = DeviceHeapState::BdaRangeEntry{it->second.size, buffer};
    dhs.flat_bda_dirty.store(true, std::memory_order_release);
}

void ResolveBufferAddresses(VkDevice device, const uint64_t* addresses, size_t count,
                            ResolvedBufferAddress* out) {
    if (out == nullptr || count == 0) {
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        out[i] = ResolvedBufferAddress{};
    }
    GlobalHeapState& gs = State();
    if (device == VK_NULL_HANDLE || addresses == nullptr ||
        !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    std::shared_lock gs_guard{gs.mutex};
    const auto dit = gs.devices.find(device);
    if (dit == gs.devices.end()) {
        return;
    }
    DeviceHeapState& dhs = *dit->second;
    std::shared_lock bda_guard{dhs.bda_mutex};
    if (DrsPerf::HeapFast()) {
        EnsureFlatBdaReady(dhs, &bda_guard);
        for (size_t i = 0; i < count; ++i) {
            if (const auto* fe = FindFlatBda(dhs, addresses[i]); fe != nullptr) {
                out[i] = ResolvedBufferAddress{fe->buffer, addresses[i] - fe->start, fe->size};
            }
        }
        return;
    }
    if (dhs.bda_ranges.empty()) {
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        const uint64_t addr = addresses[i];
        if (addr == 0) {
            continue;
        }
        auto it = dhs.bda_ranges.upper_bound(addr);
        if (it == dhs.bda_ranges.begin()) {
            continue;
        }
        --it;
        const VkDeviceSize offset = addr - it->first;
        if (it->second.size == 0 || offset >= it->second.size) {
            continue;
        }
        out[i] = ResolvedBufferAddress{it->second.buffer, offset, it->second.size};
    }
}

InlineHeapCmdState* TryBindInlineHeapCmd(VkDevice device, VkCommandBuffer cmd) noexcept {
    if (!DrsPerf::DrawFastR5() || device == VK_NULL_HANDLE || cmd == VK_NULL_HANDLE) {
        return nullptr;
    }
    GlobalHeapState& gs = State();
    if (!gs.any_device.load(std::memory_order_acquire)) {
        return nullptr;
    }
    uint32_t max_push = 0;
    CommandHeapState* chs =
        RecordingHeapCmdFast(gs, cmd, /*create_if_missing=*/true, device, &max_push);
    if (chs == nullptr) {
        return nullptr;
    }
    if (max_push > 0) {
        chs->max_push_data_size = max_push;
    }
    return static_cast<InlineHeapCmdState*>(chs);
}

void ReadPushAddressesKnown(const InlineHeapCmdState* known_chs, VkCommandBuffer cmd,
                            const uint32_t* push_offsets, size_t count,
                            uint64_t* out_addresses) noexcept {
    if (known_chs == nullptr || known_chs->using_heap_vec || !DrsPerf::DrawFastR5()) {
        ReadPushAddresses(cmd, push_offsets, count, out_addresses);
        return;
    }
    if (out_addresses == nullptr || count == 0) {
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        out_addresses[i] = 0;
    }
    if (push_offsets == nullptr || !known_chs->has_push_data) {
        return;
    }
    const uint8_t* ptr = known_chs->push_inline.data();
    const size_t sz = known_chs->push_size;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t off = push_offsets[i];
        if (off <= sz && sz - off >= sizeof(uint64_t)) {
            std::memcpy(&out_addresses[i], ptr + off, sizeof(uint64_t));
        }
    }
}

void ReadPushAddresses(VkCommandBuffer cmd, const uint32_t* push_offsets, size_t count,
                       uint64_t* out_addresses) {
    if (out_addresses == nullptr || count == 0) {
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        out_addresses[i] = 0;
    }
    GlobalHeapState& gs = State();
    if (cmd == VK_NULL_HANDLE || push_offsets == nullptr ||
        !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    const CommandHeapState* chs = RecordingHeapCmdFast(gs, cmd, /*create_if_missing=*/false);
    if (chs == nullptr || !chs->has_push_data) {
        return;
    }
    const bool use_inline = DrsPerf::HeapFast();
    const uint8_t* ptr = chs->PushBytes(use_inline);
    const size_t sz = chs->PushByteSize(use_inline);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t off = push_offsets[i];
        if (off <= sz && sz - off >= sizeof(uint64_t)) {
            std::memcpy(&out_addresses[i], ptr + off, sizeof(uint64_t));
        }
    }
}

uint32_t GetCommandPushSeq(VkCommandBuffer cmd) {
    GlobalHeapState& gs = State();
    if (cmd == VK_NULL_HANDLE || !gs.any_device.load(std::memory_order_acquire)) {
        return 0;
    }
    const CommandHeapState* chs = RecordingHeapCmdFast(gs, cmd, /*create_if_missing=*/false);
    return chs != nullptr ? chs->push_seq : 0;
}

void NoteBufferMemory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory,
                      VkDeviceSize memory_offset) {
    GlobalHeapState& gs = State();
    if (device == VK_NULL_HANDLE || buffer == VK_NULL_HANDLE || memory == VK_NULL_HANDLE ||
        !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    std::shared_lock gs_guard{gs.mutex};
    const auto dit = gs.devices.find(device);
    if (dit == gs.devices.end()) {
        return;
    }
    DeviceHeapState& dhs = *dit->second;
    std::unique_lock bda_guard{dhs.bda_mutex};
    auto& info = dhs.bda_buffers[buffer];
    info.memory = memory;
    info.memory_offset = memory_offset;
    dhs.flat_bda_dirty.store(true, std::memory_order_release);
}

void NoteMemoryAllocation(VkDevice device, VkDeviceMemory memory, uint32_t memory_type_index,
                          VkPhysicalDevice physical, VkInstance instance,
                          PFN_vkGetInstanceProcAddr next_gipa) {
    GlobalHeapState& gs = State();
    if (device == VK_NULL_HANDLE || memory == VK_NULL_HANDLE ||
        !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    std::shared_lock gs_guard{gs.mutex};
    const auto dit = gs.devices.find(device);
    if (dit == gs.devices.end()) {
        return;
    }
    DeviceHeapState& dhs = *dit->second;
    std::unique_lock bda_guard{dhs.bda_mutex};
    bool host_cached = false;
    if (physical != VK_NULL_HANDLE) {
        auto prop_it = dhs.phys_mem_props.find(physical);
        if (prop_it == dhs.phys_mem_props.end() && instance != VK_NULL_HANDLE &&
            next_gipa != nullptr) {
            const auto get_mem = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
                next_gipa(instance, "vkGetPhysicalDeviceMemoryProperties"));
            if (get_mem != nullptr) {
                VkPhysicalDeviceMemoryProperties props{};
                get_mem(physical, &props);
                prop_it = dhs.phys_mem_props.emplace(physical, props).first;
            }
        }
        if (prop_it != dhs.phys_mem_props.end() &&
            memory_type_index < prop_it->second.memoryTypeCount) {
            host_cached = (prop_it->second.memoryTypes[memory_type_index].propertyFlags &
                           VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
        }
    }
    dhs.memory_host_cached[memory] = host_cached;
    dhs.flat_bda_dirty.store(true, std::memory_order_release);
}

void ForgetMemoryAllocation(VkDevice device, VkDeviceMemory memory) {
    GlobalHeapState& gs = State();
    if (device == VK_NULL_HANDLE || memory == VK_NULL_HANDLE ||
        !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    std::shared_lock gs_guard{gs.mutex};
    const auto dit = gs.devices.find(device);
    if (dit == gs.devices.end()) {
        return;
    }
    DeviceHeapState& dhs = *dit->second;
    std::unique_lock bda_guard{dhs.bda_mutex};
    dhs.memory_host_cached.erase(memory);
    dhs.mapped_memories.erase(memory);
    dhs.flat_bda_dirty.store(true, std::memory_order_release);
}

void NoteMemoryMap(VkDevice device, VkDeviceMemory memory, void* pointer, VkDeviceSize offset,
                   VkDeviceSize size) {
    GlobalHeapState& gs = State();
    if (device == VK_NULL_HANDLE || memory == VK_NULL_HANDLE || pointer == nullptr ||
        !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    std::shared_lock gs_guard{gs.mutex};
    const auto dit = gs.devices.find(device);
    if (dit == gs.devices.end()) {
        return;
    }
    DeviceHeapState& dhs = *dit->second;
    std::unique_lock bda_guard{dhs.bda_mutex};
    dhs.mapped_memories[memory] = DeviceHeapState::MemoryMapInfo{
        static_cast<uint8_t*>(pointer), offset, size};
    dhs.flat_bda_dirty.store(true, std::memory_order_release);
}

void ForgetMemoryMap(VkDevice device, VkDeviceMemory memory) {
    GlobalHeapState& gs = State();
    if (device == VK_NULL_HANDLE || memory == VK_NULL_HANDLE ||
        !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    std::shared_lock gs_guard{gs.mutex};
    const auto dit = gs.devices.find(device);
    if (dit == gs.devices.end()) {
        return;
    }
    DeviceHeapState& dhs = *dit->second;
    std::unique_lock bda_guard{dhs.bda_mutex};
    dhs.mapped_memories.erase(memory);
    dhs.flat_bda_dirty.store(true, std::memory_order_release);
}

void ReadHeapPushOffsetsKnown(const InlineHeapCmdState* known_chs, VkCommandBuffer cmd,
                              const uint32_t* push_offsets, size_t count,
                              uint64_t* out_heap_base, uint64_t* out_heap_size,
                              uint32_t* out_push_indices) noexcept {
    if (known_chs == nullptr || known_chs->using_heap_vec || !DrsPerf::DrawFastR5()) {
        ReadHeapPushOffsets(cmd, push_offsets, count, out_heap_base, out_heap_size,
                            out_push_indices);
        return;
    }
    if (out_heap_base != nullptr) {
        *out_heap_base = known_chs->has_resource_heap ? known_chs->resource_heap_address : 0;
    }
    if (out_heap_size != nullptr) {
        *out_heap_size = known_chs->has_resource_heap ? known_chs->resource_heap_size : 0;
    }
    if (out_push_indices != nullptr) {
        for (size_t i = 0; i < count; ++i) {
            out_push_indices[i] = 0;
        }
        if (push_offsets != nullptr && known_chs->has_push_data) {
            const uint8_t* ptr = known_chs->push_inline.data();
            const size_t sz = known_chs->push_size;
            for (size_t i = 0; i < count; ++i) {
                const uint32_t off = push_offsets[i];
                if (off <= sz && sz - off >= sizeof(uint32_t)) {
                    std::memcpy(&out_push_indices[i], ptr + off, sizeof(uint32_t));
                }
            }
        }
    }
}

void ReadHeapPushOffsets(VkCommandBuffer cmd, const uint32_t* push_offsets, size_t count,
                         uint64_t* out_heap_base, uint64_t* out_heap_size,
                         uint32_t* out_push_indices) {
    if (out_heap_base != nullptr) {
        *out_heap_base = 0;
    }
    if (out_heap_size != nullptr) {
        *out_heap_size = 0;
    }
    if (out_push_indices != nullptr) {
        for (size_t i = 0; i < count; ++i) {
            out_push_indices[i] = 0;
        }
    }
    GlobalHeapState& gs = State();
    if (cmd == VK_NULL_HANDLE || !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    const CommandHeapState* chs_ptr = RecordingHeapCmdFast(gs, cmd, /*create_if_missing=*/false);
    if (chs_ptr == nullptr) {
        return;
    }
    const CommandHeapState& chs = *chs_ptr;
#ifdef VK_EXT_descriptor_heap
    if (chs.has_resource_heap) {
        if (out_heap_base != nullptr) {
            *out_heap_base = chs.resource_heap.heapRange.address;
        }
        if (out_heap_size != nullptr) {
            *out_heap_size = chs.resource_heap.heapRange.size;
        }
    }
#endif
    if (out_push_indices != nullptr && push_offsets != nullptr && chs.has_push_data) {
        const bool use_inline = DrsPerf::HeapFast();
        const uint8_t* ptr = chs.PushBytes(use_inline);
        const size_t sz = chs.PushByteSize(use_inline);
        for (size_t i = 0; i < count; ++i) {
            const uint32_t off = push_offsets[i];
            if (off <= sz && sz - off >= sizeof(uint32_t)) {
                std::memcpy(&out_push_indices[i], ptr + off, sizeof(uint32_t));
            }
        }
    }
}

void ResolveHeapUboDescriptors(VkDevice device, const HeapUboDescriptorQuery* queries,
                               size_t count, ResolvedHeapUbo* out) {
    if (out == nullptr || count == 0) {
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        out[i] = ResolvedHeapUbo{};
    }
    GlobalHeapState& gs = State();
    if (device == VK_NULL_HANDLE || queries == nullptr ||
        !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    std::shared_lock gs_guard{gs.mutex};
    const auto dit = gs.devices.find(device);
    if (dit == gs.devices.end()) {
        return;
    }
    DeviceHeapState& dhs = *dit->second;
    const uint32_t words = dhs.uniform_buffer_words;
    if (words == 0 || words > 32) {
        return;
    }
    const size_t desc_bytes = static_cast<size_t>(words) * 4u;
    constexpr size_t kMaxBatch = 32;
    const size_t n = std::min(count, kMaxBatch);
    std::array<uint64_t, kMaxBatch> hashes{};
    std::array<bool, kMaxBatch> has_hash{};

    {
        std::shared_lock bda_guard{dhs.bda_mutex};
        if (dhs.bda_ranges.empty() || dhs.mapped_memories.empty()) {
            return;
        }
        uint64_t cached_base = 0;
        const uint8_t* cached_ptr = nullptr;
        VkDeviceSize cached_avail = 0;
        for (size_t i = 0; i < n; ++i) {
            const uint64_t base = queries[i].heap_base;
            if (base == 0) {
                continue;
            }
            if (base != cached_base) {
                cached_base = base;
                cached_ptr = nullptr;
                cached_avail = 0;
                auto rit = dhs.bda_ranges.upper_bound(base);
                if (rit != dhs.bda_ranges.begin()) {
                    --rit;
                    const VkDeviceSize buf_off = base - rit->first;
                    if (rit->second.size > buf_off) {
                        const auto bit = dhs.bda_buffers.find(rit->second.buffer);
                        if (bit != dhs.bda_buffers.end() && bit->second.memory != VK_NULL_HANDLE) {
                            const auto mit = dhs.mapped_memories.find(bit->second.memory);
                            if (mit != dhs.mapped_memories.end() &&
                                mit->second.pointer != nullptr) {
                                const VkDeviceSize mem_base =
                                    bit->second.memory_offset + buf_off;
                                if (mem_base >= mit->second.offset) {
                                    const VkDeviceSize map_rel = mem_base - mit->second.offset;
                                    const VkDeviceSize map_avail =
                                        mit->second.size == VK_WHOLE_SIZE
                                            ? (rit->second.size - buf_off)
                                            : (mit->second.size > map_rel
                                                   ? mit->second.size - map_rel
                                                   : 0);
                                    cached_ptr = mit->second.pointer + map_rel;
                                    cached_avail = std::min(rit->second.size - buf_off, map_avail);
                                }
                            }
                        }
                    }
                }
            }
            if (cached_ptr == nullptr || queries[i].heap_byte_offset > cached_avail ||
                cached_avail - queries[i].heap_byte_offset < desc_bytes) {
                continue;
            }
            hashes[i] = HashDescriptorBytesForDevice(
                dhs.use_hash64, cached_ptr + queries[i].heap_byte_offset, words);
            has_hash[i] = true;
        }
    }
    if (HeapLogEnabled()) {
        if (dhs.use_hash64) {
            Log("bine-shader-mods: drs-heap resolve ubo count=%zu words=%u has0=%d hash0=0x%016llx\n",
                n, words, has_hash[0] ? 1 : 0, static_cast<unsigned long long>(hashes[0]));
        } else {
            Log("bine-shader-mods: drs-heap resolve ubo count=%zu words=%u has0=%d hash0=0x%08x\n",
                n, words, has_hash[0] ? 1 : 0, static_cast<uint32_t>(hashes[0]));
        }
    }

    std::array<DeviceHeapState::UboDescriptorRange, kMaxBatch> ranges{};
    if (DrsPerf::HeapFast() && dhs.flat_ubo_table) {
        for (size_t i = 0; i < n; ++i) {
            if (has_hash[i]) {
                FlatUboLookup(dhs, hashes[i], &ranges[i]);
            }
        }
    } else {
        std::shared_lock ubo_guard{dhs.ubo_mutex};
        for (size_t i = 0; i < n; ++i) {
            if (!has_hash[i]) {
                continue;
            }
            const auto uit = dhs.hash_to_ubo_range.find(hashes[i]);
            if (uit != dhs.hash_to_ubo_range.end()) {
                ranges[i] = uit->second;
            }
        }
    }

    {
        std::shared_lock bda_guard{dhs.bda_mutex};
        for (size_t i = 0; i < n; ++i) {
            const VkDeviceAddress addr = ranges[i].address;
            if (addr == 0 || ranges[i].size == 0) {
                continue;
            }
            auto rit = dhs.bda_ranges.upper_bound(addr);
            if (rit == dhs.bda_ranges.begin()) {
                continue;
            }
            --rit;
            const VkDeviceSize offset = addr - rit->first;
            if (rit->second.size == 0 || offset >= rit->second.size) {
                continue;
            }
            const VkDeviceSize remaining = rit->second.size - offset;
            const VkDeviceSize range =
                std::min<VkDeviceSize>(std::min<VkDeviceSize>(ranges[i].size, remaining), 65536ull);
            out[i] = ResolvedHeapUbo{rit->second.buffer, offset, range};
        }
    }
}

void ResolveAndMapHeapUboDescriptors(VkDevice device, const HeapUboDescriptorQuery* queries,
                                     size_t count, ResolvedWritableHeapUbo* out) {
    if (out == nullptr || count == 0) {
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        out[i] = ResolvedWritableHeapUbo{};
    }
    GlobalHeapState& gs = State();
    if (device == VK_NULL_HANDLE || queries == nullptr ||
        !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    std::shared_lock gs_guard{gs.mutex};
    const auto dit = gs.devices.find(device);
    if (dit == gs.devices.end()) {
        return;
    }
    DeviceHeapState& dhs = *dit->second;
    const uint32_t words = dhs.uniform_buffer_words;
    if (words == 0 || words > 32) {
        return;
    }
    const size_t desc_bytes = static_cast<size_t>(words) * 4u;
    if (DrsPerf::HeapFast() && dhs.flat_ubo_table) {
        std::shared_lock bda_guard{dhs.bda_mutex};
        EnsureFlatBdaReady(dhs, &bda_guard);
        if (dhs.flat_bda.empty()) {
            return;
        }
        uint64_t cached_base = 0;
        const uint8_t* cached_ptr = nullptr;
        VkDeviceSize cached_avail = 0;
        for (size_t i = 0; i < count; ++i) {
            const uint64_t base = queries[i].heap_base;
            if (base == 0) {
                continue;
            }
            if (base != cached_base) {
                cached_base = base;
                cached_ptr = nullptr;
                cached_avail = 0;
                if (const auto* fe = FindFlatBda(dhs, base);
                    fe != nullptr && fe->mapped_ptr != nullptr) {
                    const VkDeviceSize buf_off = base - fe->start;
                    if (fe->mapped_avail > buf_off) {
                        cached_ptr = fe->mapped_ptr + buf_off;
                        cached_avail = fe->mapped_avail - buf_off;
                    }
                }
            }
            if (cached_ptr == nullptr || queries[i].heap_byte_offset > cached_avail ||
                cached_avail - queries[i].heap_byte_offset < desc_bytes) {
                continue;
            }
            const uint64_t h = HashDescriptorBytesForDevice(
                dhs.use_hash64, cached_ptr + queries[i].heap_byte_offset, words);
            DeviceHeapState::UboDescriptorRange ur{};
            if (!FlatUboLookup(dhs, h, &ur) || ur.address == 0 || ur.size == 0) {
                continue;
            }
            const auto* bfe = FindFlatBda(dhs, ur.address);
            if (bfe == nullptr || bfe->mapped_ptr == nullptr) {
                continue;
            }
            const VkDeviceSize off = ur.address - bfe->start;
            if (off >= bfe->mapped_avail) {
                continue;
            }
            const VkDeviceSize writable = std::min<VkDeviceSize>(ur.size, bfe->mapped_avail - off);
            if (writable == 0) {
                continue;
            }
            const VkDeviceSize range = std::min<VkDeviceSize>(writable, 65536ull);
            out[i] = ResolvedWritableHeapUbo{bfe->buffer, off, range, bfe->mapped_ptr + off,
                                             writable, bfe->is_host_cached};
        }
        return;
    }
    constexpr size_t kStackBatch = 64;
    std::array<uint64_t, kStackBatch> hashes_stack{};
    std::array<uint8_t, kStackBatch> has_hash_stack{};
    std::vector<uint64_t> hashes_vec;
    std::vector<uint8_t> has_hash_vec;
    uint64_t* hashes = hashes_stack.data();
    uint8_t* has_hash = has_hash_stack.data();
    if (count > kStackBatch) {
        hashes_vec.assign(count, 0);
        has_hash_vec.assign(count, 0);
        hashes = hashes_vec.data();
        has_hash = has_hash_vec.data();
    }

    {
        std::shared_lock bda_guard{dhs.bda_mutex};
        if (dhs.bda_ranges.empty() || dhs.mapped_memories.empty()) {
            return;
        }
        uint64_t cached_base = 0;
        const uint8_t* cached_ptr = nullptr;
        VkDeviceSize cached_avail = 0;
        for (size_t i = 0; i < count; ++i) {
            const uint64_t base = queries[i].heap_base;
            if (base == 0) {
                continue;
            }
            if (base != cached_base) {
                cached_base = base;
                cached_ptr = nullptr;
                cached_avail = 0;
                auto rit = dhs.bda_ranges.upper_bound(base);
                if (rit != dhs.bda_ranges.begin()) {
                    --rit;
                    const VkDeviceSize buf_off = base - rit->first;
                    if (rit->second.size > buf_off) {
                        const auto bit = dhs.bda_buffers.find(rit->second.buffer);
                        if (bit != dhs.bda_buffers.end() && bit->second.memory != VK_NULL_HANDLE) {
                            const auto mit = dhs.mapped_memories.find(bit->second.memory);
                            if (mit != dhs.mapped_memories.end() &&
                                mit->second.pointer != nullptr) {
                                const VkDeviceSize mem_base =
                                    bit->second.memory_offset + buf_off;
                                if (mem_base >= mit->second.offset) {
                                    const VkDeviceSize map_rel = mem_base - mit->second.offset;
                                    const VkDeviceSize map_avail =
                                        mit->second.size == VK_WHOLE_SIZE
                                            ? (rit->second.size - buf_off)
                                            : (mit->second.size > map_rel
                                                   ? mit->second.size - map_rel
                                                   : 0);
                                    cached_ptr = mit->second.pointer + map_rel;
                                    cached_avail = std::min(rit->second.size - buf_off, map_avail);
                                }
                            }
                        }
                    }
                }
            }
            if (cached_ptr == nullptr || queries[i].heap_byte_offset > cached_avail ||
                cached_avail - queries[i].heap_byte_offset < desc_bytes) {
                continue;
            }
            uint32_t aligned_words[32]{};
            std::memcpy(aligned_words, cached_ptr + queries[i].heap_byte_offset, desc_bytes);
            hashes[i] = HashDescriptorForDevice(dhs.use_hash64, aligned_words, words);
            has_hash[i] = 1;
        }
    }

    std::array<DeviceHeapState::UboDescriptorRange, kStackBatch> ranges_stack{};
    std::vector<DeviceHeapState::UboDescriptorRange> ranges_vec;
    DeviceHeapState::UboDescriptorRange* ranges = ranges_stack.data();
    if (count > kStackBatch) {
        ranges_vec.resize(count);
        ranges = ranges_vec.data();
    }
    {
        std::shared_lock ubo_guard{dhs.ubo_mutex};
        for (size_t i = 0; i < count; ++i) {
            if (has_hash[i] == 0) {
                continue;
            }
            const auto uit = dhs.hash_to_ubo_range.find(hashes[i]);
            if (uit != dhs.hash_to_ubo_range.end()) {
                ranges[i] = uit->second;
            }
        }
    }

    {
        std::shared_lock bda_guard{dhs.bda_mutex};
        VkDeviceAddress cached_range_start = 0;
        VkDeviceAddress cached_range_end = 0;
        VkBuffer cached_buf = VK_NULL_HANDLE;
        uint8_t* cached_buf_ptr = nullptr;
        VkDeviceSize cached_buf_avail = 0;
        bool cached_host_cached = false;
        for (size_t i = 0; i < count; ++i) {
            const VkDeviceAddress addr = ranges[i].address;
            if (addr == 0 || ranges[i].size == 0) {
                continue;
            }
            if (addr < cached_range_start || addr >= cached_range_end) {
                cached_range_start = 0;
                cached_range_end = 0;
                cached_buf = VK_NULL_HANDLE;
                cached_buf_ptr = nullptr;
                cached_buf_avail = 0;
                cached_host_cached = false;
                auto rit = dhs.bda_ranges.upper_bound(addr);
                if (rit == dhs.bda_ranges.begin()) {
                    continue;
                }
                --rit;
                const VkDeviceSize off_check = addr - rit->first;
                if (rit->second.size == 0 || off_check >= rit->second.size) {
                    continue;
                }
                const VkBuffer buffer = rit->second.buffer;
                const auto bit = dhs.bda_buffers.find(buffer);
                if (bit == dhs.bda_buffers.end() || bit->second.memory == VK_NULL_HANDLE) {
                    continue;
                }
                const auto mit = dhs.mapped_memories.find(bit->second.memory);
                if (mit == dhs.mapped_memories.end() || mit->second.pointer == nullptr) {
                    continue;
                }
                if (bit->second.memory_offset < mit->second.offset) {
                    continue;
                }
                const VkDeviceSize map_rel_base = bit->second.memory_offset - mit->second.offset;
                VkDeviceSize buf_avail = rit->second.size;
                if (mit->second.size != VK_WHOLE_SIZE) {
                    if (map_rel_base >= mit->second.size) {
                        continue;
                    }
                    buf_avail = std::min<VkDeviceSize>(buf_avail, mit->second.size - map_rel_base);
                }
                const auto hcit = dhs.memory_host_cached.find(bit->second.memory);
                cached_host_cached = (hcit != dhs.memory_host_cached.end()) && hcit->second;
                cached_range_start = rit->first;
                cached_range_end = rit->first + rit->second.size;
                cached_buf = buffer;
                cached_buf_ptr = mit->second.pointer + map_rel_base;
                cached_buf_avail = buf_avail;
            }
            const VkDeviceSize offset = addr - cached_range_start;
            if (offset >= cached_buf_avail) {
                continue;
            }
            const VkDeviceSize writable =
                std::min<VkDeviceSize>(ranges[i].size, cached_buf_avail - offset);
            if (writable == 0) {
                continue;
            }
            const VkDeviceSize range = std::min<VkDeviceSize>(writable, 65536ull);
            out[i] = ResolvedWritableHeapUbo{cached_buf, offset, range,
                                             cached_buf_ptr + offset, writable,
                                             cached_host_cached};
        }
    }
}

void ResolveAndMapBufferAddresses(VkDevice device, const uint64_t* addresses, size_t count,
                                  ResolvedWritableHeapUbo* out) {
    if (out == nullptr || count == 0) {
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        out[i] = ResolvedWritableHeapUbo{};
    }
    GlobalHeapState& gs = State();
    if (device == VK_NULL_HANDLE || addresses == nullptr ||
        !gs.any_device.load(std::memory_order_acquire)) {
        return;
    }
    std::shared_lock gs_guard{gs.mutex};
    const auto dit = gs.devices.find(device);
    if (dit == gs.devices.end()) {
        return;
    }
    DeviceHeapState& dhs = *dit->second;
    std::shared_lock bda_guard{dhs.bda_mutex};
    if (DrsPerf::HeapFast()) {
        EnsureFlatBdaReady(dhs, &bda_guard);
        for (size_t i = 0; i < count; ++i) {
            const VkDeviceAddress addr = addresses[i];
            const auto* fe = FindFlatBda(dhs, addr);
            if (fe == nullptr || fe->mapped_ptr == nullptr) {
                continue;
            }
            const VkDeviceSize off = addr - fe->start;
            if (off >= fe->mapped_avail) {
                continue;
            }
            const VkDeviceSize writable = fe->mapped_avail - off;
            const VkDeviceSize range = std::min<VkDeviceSize>(writable, 65536ull);
            out[i] = ResolvedWritableHeapUbo{fe->buffer, off, range, fe->mapped_ptr + off,
                                             writable, fe->is_host_cached};
        }
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        const VkDeviceAddress addr = addresses[i];
        if (addr == 0) {
            continue;
        }
        auto rit = dhs.bda_ranges.upper_bound(addr);
        if (rit == dhs.bda_ranges.begin()) {
            continue;
        }
        --rit;
        const VkDeviceSize offset = addr - rit->first;
        if (rit->second.size == 0 || offset >= rit->second.size) {
            continue;
        }
        const VkBuffer buffer = rit->second.buffer;
        const auto bit = dhs.bda_buffers.find(buffer);
        if (bit == dhs.bda_buffers.end() || bit->second.memory == VK_NULL_HANDLE) {
            continue;
        }
        const auto mit = dhs.mapped_memories.find(bit->second.memory);
        if (mit == dhs.mapped_memories.end() || mit->second.pointer == nullptr) {
            continue;
        }
        const VkDeviceSize mem_base = bit->second.memory_offset + offset;
        if (mem_base < mit->second.offset) {
            continue;
        }
        const VkDeviceSize map_rel = mem_base - mit->second.offset;
        VkDeviceSize writable = rit->second.size - offset;
        if (mit->second.size != VK_WHOLE_SIZE) {
            if (map_rel >= mit->second.size) {
                continue;
            }
            writable = std::min<VkDeviceSize>(writable, mit->second.size - map_rel);
        }
        if (writable == 0) {
            continue;
        }
        const auto hcit = dhs.memory_host_cached.find(bit->second.memory);
        const bool host_cached = (hcit != dhs.memory_host_cached.end()) && hcit->second;
        const VkDeviceSize range = std::min<VkDeviceSize>(writable, 65536ull);
        out[i] = ResolvedWritableHeapUbo{buffer, offset, range, mit->second.pointer + map_rel,
                                         writable, host_cached};
    }
}

bool ReadMappedBufferBytes(VkDevice device, VkBuffer buffer, VkDeviceSize offset,
                           VkDeviceSize max_bytes, std::vector<uint8_t>* out) {
    if (out == nullptr) {
        return false;
    }
    out->clear();
    GlobalHeapState& gs = State();
    if (device == VK_NULL_HANDLE || buffer == VK_NULL_HANDLE || max_bytes == 0 ||
        !gs.any_device.load(std::memory_order_acquire)) {
        return false;
    }
    std::shared_lock gs_guard{gs.mutex};
    const auto dit = gs.devices.find(device);
    if (dit == gs.devices.end()) {
        return false;
    }
    DeviceHeapState& dhs = *dit->second;
    std::shared_lock bda_guard{dhs.bda_mutex};
    const auto bit = dhs.bda_buffers.find(buffer);
    if (bit == dhs.bda_buffers.end() || bit->second.memory == VK_NULL_HANDLE) {
        return false;
    }
    if (bit->second.size != 0 && offset >= bit->second.size) {
        return false;
    }
    const auto mit = dhs.mapped_memories.find(bit->second.memory);
    if (mit == dhs.mapped_memories.end() || mit->second.pointer == nullptr) {
        return false;
    }
    const VkDeviceSize mem_base = bit->second.memory_offset + offset;
    if (mem_base < mit->second.offset) {
        return false;
    }
    const VkDeviceSize map_rel = mem_base - mit->second.offset;
    VkDeviceSize avail = max_bytes;
    if (bit->second.size != 0) {
        avail = std::min<VkDeviceSize>(avail, bit->second.size - offset);
    }
    if (mit->second.size != VK_WHOLE_SIZE) {
        if (map_rel >= mit->second.size) {
            return false;
        }
        avail = std::min<VkDeviceSize>(avail, mit->second.size - map_rel);
    }
    if (avail == 0) {
        return false;
    }
    out->resize(static_cast<size_t>(avail));
    std::memcpy(out->data(), mit->second.pointer + map_rel, static_cast<size_t>(avail));
    return true;
}

namespace {

constexpr VkDeviceSize kTransparentMaskBytes = 1024ull * 1024ull;
constexpr VkDeviceSize kObjectMvBytes =
    static_cast<VkDeviceSize>(kObjectMvMaxPixels) * sizeof(uint32_t);
constexpr VkDeviceSize kReactiveMaskBytes =
    static_cast<VkDeviceSize>(kReactiveMaxPixels) * sizeof(uint32_t);

void AllocateDeviceBdaBufferLocked(DeviceHeapState& state, VkDevice device, VkDeviceSize bytes,
                                   VkBufferUsageFlags usage, VkBuffer* out_buf,
                                   VkDeviceMemory* out_mem, uint64_t* out_addr,
                                   VkDeviceSize* out_size) {
    const DeviceData& d = Device(device);
    if (d.create_buffer == nullptr || d.get_buffer_memory_requirements == nullptr ||
        d.allocate_memory == nullptr || d.bind_buffer_memory == nullptr ||
        d.get_buffer_device_address == nullptr) {
        return;
    }
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = bytes;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    if (d.create_buffer(device, &bci, nullptr, &buf) != VK_SUCCESS || buf == VK_NULL_HANDLE) {
        return;
    }
    VkMemoryRequirements mr{};
    d.get_buffer_memory_requirements(device, buf, &mr);
    uint32_t mem_type = FindMemoryType(d.next_gipa, d.instance, d.physical, mr.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_type == UINT32_MAX) {
        mem_type = FindMemoryType(d.next_gipa, d.instance, d.physical, mr.memoryTypeBits,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    }
    if (mem_type == UINT32_MAX) {
        if (state.destroy_buffer != nullptr) {
            state.destroy_buffer(device, buf, nullptr);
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
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (d.allocate_memory(device, &mai, nullptr, &mem) != VK_SUCCESS ||
        d.bind_buffer_memory(device, buf, mem, 0) != VK_SUCCESS) {
        if (state.destroy_buffer != nullptr) {
            state.destroy_buffer(device, buf, nullptr);
        }
        if (mem != VK_NULL_HANDLE && state.free_memory != nullptr) {
            state.free_memory(device, mem, nullptr);
        }
        return;
    }
    VkBufferDeviceAddressInfo bdai{};
    bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer = buf;
    const uint64_t addr = d.get_buffer_device_address(device, &bdai);
    if (addr == 0) {
        if (state.destroy_buffer != nullptr) {
            state.destroy_buffer(device, buf, nullptr);
        }
        if (state.free_memory != nullptr) {
            state.free_memory(device, mem, nullptr);
        }
        return;
    }
    *out_buf = buf;
    *out_mem = mem;
    *out_addr = addr;
    *out_size = bytes;
}

void EnsureTransparentMaskLocked(DeviceHeapState& state, VkDevice device) {
    if (state.transparent_mask_attempted) {
        return;
    }
    state.transparent_mask_attempted = true;
    AllocateDeviceBdaBufferLocked(
        state, device, kTransparentMaskBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        &state.transparent_mask_buffer, &state.transparent_mask_memory,
        &state.transparent_mask_address, &state.transparent_mask_size);
}

void EnsureObjectMvLocked(DeviceHeapState& state, VkDevice device) {
    if (state.object_mv_attempted) {
        return;
    }
    state.object_mv_attempted = true;
    AllocateDeviceBdaBufferLocked(
        state, device, kObjectMvBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        &state.object_mv_buffer, &state.object_mv_memory, &state.object_mv_address,
        &state.object_mv_size);
}

void EnsureReactiveMaskLocked(DeviceHeapState& state, VkDevice device) {
    if (state.reactive_attempted) {
        return;
    }
    state.reactive_attempted = true;
    AllocateDeviceBdaBufferLocked(
        state, device, kReactiveMaskBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        &state.reactive_buffer, &state.reactive_memory, &state.reactive_address,
        &state.reactive_size);
}

} // namespace

uint64_t TransparentMaskAddress(VkDevice device) {
    GlobalHeapState& gs = State();
    if (!HeapMode(device)) {
        return 0;
    }
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return 0;
    }
    std::scoped_lock dev_guard{it->second->mutex};
    EnsureTransparentMaskLocked(*it->second, device);
    return it->second->transparent_mask_address;
}

VkBuffer TransparentMaskBuffer(VkDevice device) {
    GlobalHeapState& gs = State();
    if (!HeapMode(device)) {
        return VK_NULL_HANDLE;
    }
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return VK_NULL_HANDLE;
    }
    std::scoped_lock dev_guard{it->second->mutex};
    return it->second->transparent_mask_buffer;
}

VkDeviceSize TransparentMaskSize(VkDevice device) {
    GlobalHeapState& gs = State();
    if (!HeapMode(device)) {
        return 0;
    }
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return 0;
    }
    std::scoped_lock dev_guard{it->second->mutex};
    return it->second->transparent_mask_size;
}

void SetTransparentMaskStride(VkDevice device, uint32_t stride_px) {
    GlobalHeapState& gs = State();
    if (!HeapMode(device)) {
        return;
    }
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return;
    }
    std::scoped_lock dev_guard{it->second->mutex};
    it->second->cached_header_pad0 = stride_px;
    if (it->second->mapped != nullptr) {
        it->second->mapped[0].header.pad0 = stride_px;
        const uint32_t rslot = it->second->active_ring_slot % kTableRingSlots;
        it->second->mapped[2u + rslot * 2u].header.pad0 = stride_px;
    }
}

uint64_t ObjectMvAddress(VkDevice device) {
    GlobalHeapState& gs = State();
    if (!HeapMode(device)) {
        return 0;
    }
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return 0;
    }
    std::scoped_lock dev_guard{it->second->mutex};
    EnsureObjectMvLocked(*it->second, device);
    return it->second->object_mv_address;
}

VkBuffer ObjectMvBuffer(VkDevice device) {
    GlobalHeapState& gs = State();
    if (!HeapMode(device)) {
        return VK_NULL_HANDLE;
    }
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return VK_NULL_HANDLE;
    }
    std::scoped_lock dev_guard{it->second->mutex};
    return it->second->object_mv_buffer;
}

VkDeviceSize ObjectMvSize(VkDevice device) {
    GlobalHeapState& gs = State();
    if (!HeapMode(device)) {
        return 0;
    }
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return 0;
    }
    std::scoped_lock dev_guard{it->second->mutex};
    return it->second->object_mv_size;
}

uint64_t ObjectMvInfoAddress(VkDevice device) {
    GlobalHeapState& gs = State();
    if (!HeapMode(device)) {
        return 0;
    }
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return 0;
    }
    return it->second->scene_info_address;
}

void SetObjectMvInfo(VkDevice device, uint32_t render_w, uint32_t render_h, bool y_flipped) {
    GlobalHeapState& gs = State();
    if (!HeapMode(device)) {
        return;
    }
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return;
    }
    std::scoped_lock dev_guard{it->second->mutex};
    const uint32_t packed_h = (render_h & 0x7FFFu) | (y_flipped ? 0x80000000u : 0u);
    if (it->second->scene_info_mapped != nullptr) {
        SceneObjectMvInfoSlot& slot0 = it->second->scene_info_mapped[0];
        slot0.stride = render_w;
        slot0.packed_h = packed_h;
        slot0.active_byte_offset = 0u;
        std::atomic_thread_fence(std::memory_order_release);
        slot0.generation = ++it->second->scene_info_generation;
    }
}

void WriteSceneObjectMvInfo(VkDevice device, uint64_t scene_id, uint32_t render_w,
                            uint32_t render_h, bool y_flipped) {
    GlobalHeapState& gs = State();
    if (!HeapMode(device)) {
        return;
    }
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return;
    }
    std::scoped_lock dev_guard{it->second->mutex};
    if (it->second->scene_info_mapped == nullptr) {
        return;
    }
    const uint32_t slot = static_cast<uint32_t>((scene_id % kSceneInfoRingSlots) + 1u);
    const uint32_t packed_h = (render_h & 0x7FFFu) | (y_flipped ? 0x80000000u : 0u);
    SceneObjectMvInfoSlot& dst = it->second->scene_info_mapped[slot];
    dst.active_byte_offset = slot * static_cast<uint32_t>(sizeof(SceneObjectMvInfoSlot));
    dst.stride = render_w;
    dst.packed_h = packed_h;
    std::atomic_thread_fence(std::memory_order_release);
    dst.generation = ++it->second->scene_info_generation;
}

void BindSceneObjectMvInfoCmd(VkCommandBuffer cmd, VkDevice device, uint64_t scene_id,
                              PFN_vkCmdUpdateBuffer cmd_update_buffer,
                              PFN_vkCmdPipelineBarrier cmd_pipeline_barrier) {
    GlobalHeapState& gs = State();
    if (!HeapMode(device)) {
        return;
    }
    const uint32_t slot = static_cast<uint32_t>((scene_id % kSceneInfoRingSlots) + 1u);
    const uint32_t byte_off = slot * static_cast<uint32_t>(sizeof(SceneObjectMvInfoSlot));
    if (cmd != VK_NULL_HANDLE) {
        CommandHeapState* chs = RecordingHeapCmdFast(gs, cmd, /*create_if_missing=*/true);
        if (chs != nullptr) {
            if (chs->bound_scene_info_slot == slot) {
                return;
            }
            chs->bound_scene_info_slot = slot;
        }
    }
    VkBuffer table_buf = VK_NULL_HANDLE;
    VkDeviceSize active_off = 0;
    {
        std::shared_lock guard{gs.mutex};
        const auto it = gs.devices.find(device);
        if (it == gs.devices.end()) {
            return;
        }
        std::scoped_lock dev_guard{it->second->mutex};
        table_buf = it->second->table_buffer;
        active_off = it->second->scene_info_offset +
                     offsetof(SceneObjectMvInfoSlot, active_byte_offset);
        if ((cmd == VK_NULL_HANDLE || cmd_update_buffer == nullptr) &&
            it->second->scene_info_mapped != nullptr) {
            it->second->scene_info_mapped[0].active_byte_offset = byte_off;
            std::atomic_thread_fence(std::memory_order_release);
            return;
        }
    }
    if (cmd != VK_NULL_HANDLE && table_buf != VK_NULL_HANDLE && cmd_update_buffer != nullptr) {
        cmd_update_buffer(cmd, table_buf, active_off, sizeof(byte_off), &byte_off);
        if (cmd_pipeline_barrier != nullptr) {
            VkBufferMemoryBarrier bmb{};
            bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            bmb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            bmb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bmb.buffer = table_buf;
            bmb.offset = active_off;
            bmb.size = sizeof(byte_off);
            cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 1, &bmb,
                                 0, nullptr);
        }
    }
}

bool ReadSceneObjectMvInfo(VkDevice device, uint64_t scene_id, uint32_t* out_stride,
                           uint32_t* out_render_h, bool* out_y_flipped) {
    GlobalHeapState& gs = State();
    if (!HeapMode(device)) {
        return false;
    }
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return false;
    }
    std::scoped_lock dev_guard{it->second->mutex};
    if (it->second->scene_info_mapped == nullptr) {
        return false;
    }
    const uint32_t slot = static_cast<uint32_t>((scene_id % kSceneInfoRingSlots) + 1u);
    const SceneObjectMvInfoSlot& src = it->second->scene_info_mapped[slot];
    if (src.generation == 0) {
        return false;
    }
    if (out_stride != nullptr) {
        *out_stride = src.stride;
    }
    if (out_render_h != nullptr) {
        *out_render_h = src.packed_h & 0x7FFFu;
    }
    if (out_y_flipped != nullptr) {
        *out_y_flipped = (src.packed_h & 0x80000000u) != 0u;
    }
    return true;
}

uint64_t ReactiveMaskAddress(VkDevice device) {
    GlobalHeapState& gs = State();
    if (!HeapMode(device)) {
        return 0;
    }
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return 0;
    }
    std::scoped_lock dev_guard{it->second->mutex};
    EnsureReactiveMaskLocked(*it->second, device);
    return it->second->reactive_address;
}

VkBuffer ReactiveMaskBuffer(VkDevice device) {
    GlobalHeapState& gs = State();
    if (!HeapMode(device)) {
        return VK_NULL_HANDLE;
    }
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return VK_NULL_HANDLE;
    }
    std::scoped_lock dev_guard{it->second->mutex};
    return it->second->reactive_buffer;
}

VkDeviceSize ReactiveMaskSize(VkDevice device) {
    GlobalHeapState& gs = State();
    if (!HeapMode(device)) {
        return 0;
    }
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return 0;
    }
    std::scoped_lock dev_guard{it->second->mutex};
    return it->second->reactive_size;
}

void SyncTablesToCmd(VkCommandBuffer cmd, VkDevice device,
                     PFN_vkCmdUpdateBuffer cmd_update_buffer,
                     PFN_vkCmdPipelineBarrier cmd_pipeline_barrier) {
    if (cmd == VK_NULL_HANDLE || device == VK_NULL_HANDLE || cmd_update_buffer == nullptr) {
        return;
    }
    GlobalHeapState& gs = State();
    if (!HeapMode(device)) {
        return;
    }
    CommandHeapState* chs = RecordingHeapCmdFast(gs, cmd, /*create_if_missing=*/true);
    const uint32_t already_gen = chs != nullptr ? chs->synced_table_gen : 0;
    const uint64_t cur_rebuild_seq = g_table_rebuild_seq.load(std::memory_order_acquire);
    if (already_gen != 0 && chs->synced_rebuild_seq == cur_rebuild_seq) {
        return;
    }
    VkBuffer table_buf = VK_NULL_HANDLE;
    uint32_t dev_gen = 0;
    TableBuffer snapshot[2]{};
    {
        std::shared_lock guard{gs.mutex};
        const auto it = gs.devices.find(device);
        if (it == gs.devices.end()) {
            return;
        }
        DeviceHeapState& dev = *it->second;
        std::scoped_lock dev_guard{dev.mutex};
        if (dev.table_buffer == VK_NULL_HANDLE || dev.mapped == nullptr || dev.generation == 0) {
            return;
        }
        dev.gpu_sync_active = true;
        dev_gen = dev.generation;
        if (already_gen != 0 && already_gen == dev_gen) {
            if (chs != nullptr) {
                chs->synced_rebuild_seq = cur_rebuild_seq;
            }
            return;
        }
        table_buf = dev.table_buffer;
        const uint32_t rslot = dev.active_ring_slot % kTableRingSlots;
        snapshot[0] = dev.mapped[2u + rslot * 2u];
        snapshot[1] = dev.mapped[2u + rslot * 2u + 1u];
        snapshot[1].header.pad0 = static_cast<uint32_t>((2u + rslot * 2u) * sizeof(TableBuffer));
    }
    if (chs != nullptr) {
        chs->synced_table_gen = dev_gen;
        chs->synced_rebuild_seq = cur_rebuild_seq;
    }
    if (cmd_pipeline_barrier != nullptr) {
        VkBufferMemoryBarrier pre_bmb{};
        pre_bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        pre_bmb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        pre_bmb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        pre_bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_bmb.buffer = table_buf;
        pre_bmb.offset = 0;
        pre_bmb.size = sizeof(TableBuffer) * 2;
        cmd_pipeline_barrier(
            cmd, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &pre_bmb, 0, nullptr);
    }
    cmd_update_buffer(cmd, table_buf, 0, sizeof(TableBuffer) * 2, snapshot);
    if (cmd_pipeline_barrier != nullptr) {
        VkBufferMemoryBarrier post_bmb{};
        post_bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        post_bmb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        post_bmb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        post_bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post_bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post_bmb.buffer = table_buf;
        post_bmb.offset = 0;
        post_bmb.size = sizeof(TableBuffer) * 2;
        cmd_pipeline_barrier(
            cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
            nullptr, 1, &post_bmb, 0, nullptr);
    }
}

void QueryPostTableDiag(VkDevice device, VkImage image, uint64_t* out_hash, float* out_scale_x,
                        float* out_scale_y) {
    if (out_hash != nullptr) {
        *out_hash = 0;
    }
    if (out_scale_x != nullptr) {
        *out_scale_x = 1.0f;
    }
    if (out_scale_y != nullptr) {
        *out_scale_y = 1.0f;
    }
    if (device == VK_NULL_HANDLE || image == VK_NULL_HANDLE || !HeapMode(device)) {
        return;
    }
    GlobalHeapState& gs = State();
    std::shared_lock guard{gs.mutex};
    const auto it = gs.devices.find(device);
    if (it == gs.devices.end()) {
        return;
    }
    DeviceHeapState& dev = *it->second;
    std::scoped_lock dev_guard{dev.mutex};
    const auto hit = dev.image_to_hashes.find(image);
    uint64_t first_hash = 0;
    if (hit != dev.image_to_hashes.end() && !hit->second.empty()) {
        first_hash = hit->second.front();
        if (out_hash != nullptr) {
            *out_hash = first_hash;
        }
    }
    if (dev.mapped != nullptr && first_hash != 0) {
        const uint32_t rslot = dev.active_ring_slot % kTableRingSlots;
        const TableBuffer& post = dev.mapped[2u + rslot * 2u + 1u];
        const uint32_t count = std::min(post.header.count, kMaxTableEntries);
        for (uint32_t i = 0; i < count; ++i) {
            uint64_t h = 0;
            float sx = 1.0f;
            float sy = 1.0f;
            if (dev.use_hash64) {
                h = post.entries[i].hash;
                sx = post.entries[i].scale_x;
                sy = post.entries[i].scale_y;
            } else {
                TableEntry32 e32{};
                std::memcpy(&e32, &post.entries[i], sizeof(e32));
                h = e32.hash;
                sx = e32.scale_x;
                sy = e32.scale_y;
            }
            if (h == first_hash) {
                if (out_scale_x != nullptr) {
                    *out_scale_x = sx;
                }
                if (out_scale_y != nullptr) {
                    *out_scale_y = sy;
                }
                break;
            }
        }
    }
}

} // namespace BineShaderMods::DrsHeap
