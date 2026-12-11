// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: descriptor update templates and VK_EXT_descriptor_buffer bookkeeping
// (descriptor_buffer_tracker.h).

#include "descriptor_buffer_tracker.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <memory>
#include <atomic>
#include <deque>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

#include <xxhash.h>

#include "drs_perf_flags.h"
#include "layer_state.h"

namespace BineShaderMods::Descriptors {

namespace {

constexpr size_t kMaxDescriptorCache = 8192;
constexpr size_t kMaxPerBinding = 128;
constexpr size_t kMaxImages = 256;
// Vulkan's guaranteed minimum maxPushConstantsSize; a larger device block is still truncated to
// the bytes a bindless root-constant block (heap index + offsets) realistically occupies.
constexpr uint32_t kMaxPushBytes = 256;

struct BufferInfo {
    VkDevice device = VK_NULL_HANDLE;
    VkBufferUsageFlags usage = 0;
    VkDeviceSize size = 0;
    VkDeviceAddress address = 0;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize memory_offset = 0;
};

struct MemoryMap {
    void* pointer = nullptr;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
};

struct SetLayoutInfo {
    VkDevice device = VK_NULL_HANDLE;
    std::vector<LayoutBinding> bindings;
    VkDeviceSize size = 0;
};

struct PipelineLayoutInfo {
    VkDevice device = VK_NULL_HANDLE;
    std::vector<VkDescriptorSetLayout> sets;
};

struct TemplateInfo {
    VkDevice device = VK_NULL_HANDLE;
    VkPipelineBindPoint bind_point = VK_PIPELINE_BIND_POINT_MAX_ENUM;
    std::shared_ptr<const std::vector<UpdateTemplateEntry>> entries;
};

struct DescriptorRef {
    VkImageView view = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    size_t size = 0;
    bool storage = false;
};

struct BoundBuffer {
    VkDeviceAddress address = 0;
    VkBufferUsageFlags usage = 0;
};

struct SetOffset {
    uint32_t set = 0;
    uint32_t buffer_index = 0;
    VkDeviceSize offset = 0;
};

struct BindPointState {
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::vector<SetOffset> sets;
};

struct CommandState {
    std::vector<BoundBuffer> buffers;
    BindPointState graphics;
    BindPointState compute;
    BindPointState ray;
    // Last vkCmdPushConstants contents. A DX12 bindless heap passes its element indices through
    // root constants, so these dwords are probe candidates for every descriptor-buffer binding.
    std::array<uint8_t, kMaxPushBytes> push_bytes{};
    uint32_t push_valid_bytes = 0;
};

// BINE_DESC_BUFFER_STATS=1: what the tracker observed. The counters answer why a draw/dispatch
// resolved no descriptors, so they count calls, not Vulkan objects.
struct PushSample {
    uint32_t dwords[4] = {0, 0, 0, 0};
};

struct MutableSample {
    uint32_t set = 0;
    uint32_t binding = 0;
    uint32_t mask = 0;
    size_t stride = 0;
};

struct Stats {
    uint64_t get_desc_calls = 0;
    uint64_t get_desc_tracked = 0;
    uint64_t map_mem_calls = 0;
    uint64_t unmap_mem_calls = 0;
    uint64_t note_buf_calls = 0;
    uint64_t note_buf_mem_calls = 0;
    uint64_t note_bda_calls = 0;
    uint64_t bind_buf_calls = 0;
    uint64_t set_offsets_calls = 0;
    uint64_t set_offsets2_calls = 0;
    uint64_t push_const_calls = 0;
    uint64_t compute_queries = 0;
    uint64_t graphics_queries = 0;
    uint64_t resolved_views = 0;
    uint64_t miss_no_cmd_state = 0;
    uint64_t miss_no_bindings = 0;
    uint64_t miss_no_offsets = 0;
    uint64_t miss_no_layout = 0;
    uint64_t miss_no_host_ptr = 0;
    uint64_t miss_no_hash_match = 0;
    PushSample push_samples[4]{};
    size_t push_sample_count = 0;
    MutableSample mutable_samples[4]{};
    size_t mutable_sample_count = 0;
};

/// Why DescriptorBufferImages() resolved none of the bound sets (diagnostics only).
enum class QueryMiss {
    kNone,
    kNoCmdState,
    kNoBindings,
    kNoOffsets,
    kNoLayout,
    kNoHostPtr,
    kNoHashMatch,
};

Stats stats;
bool stats_printed = false;

bool StatsEnabledImpl() {
    static const bool enabled = [] {
        const char* value = std::getenv("BINE_DESC_BUFFER_STATS");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

/// The first four distinct 16-byte push-constant blocks seen on a compute miss: a bindless heap
/// index the resolver never turned into a view is in these dwords.
void NotePushSampleLocked(const CommandState& command) {
    if (command.push_valid_bytes < sizeof(uint32_t)) {
        return;
    }
    PushSample sample;
    const size_t bytes = std::min<size_t>(sizeof(sample.dwords), command.push_valid_bytes);
    std::memcpy(sample.dwords, command.push_bytes.data(), bytes);
    for (size_t i = 0; i < stats.push_sample_count; ++i) {
        if (std::memcmp(stats.push_samples[i].dwords, sample.dwords,
                        sizeof(sample.dwords)) == 0) {
            return;
        }
    }
    if (stats.push_sample_count < std::size(stats.push_samples)) {
        stats.push_samples[stats.push_sample_count++] = sample;
    }
}

void NoteMutableSampleLocked(uint32_t set, const LayoutBinding& binding) {
    for (size_t i = 0; i < stats.mutable_sample_count; ++i) {
        const MutableSample& sample = stats.mutable_samples[i];
        if (sample.set == set && sample.binding == binding.binding) {
            return;
        }
    }
    if (stats.mutable_sample_count < std::size(stats.mutable_samples)) {
        stats.mutable_samples[stats.mutable_sample_count++] =
            MutableSample{set, binding.binding, binding.mutable_image_mask,
                          binding.mutable_stride};
    }
}

std::mutex mutex;
std::unordered_map<VkDevice, Dispatch> dispatches;
std::unordered_map<VkDescriptorUpdateTemplate, TemplateInfo> templates;
std::unordered_map<VkDeviceMemory, MemoryMap> maps;
std::unordered_map<VkBuffer, BufferInfo> buffers;
// Ordered: a descriptor buffer may be a heap sub-allocation, so a bound VkDeviceAddress is not
// necessarily the address vkGetBufferDeviceAddress returned. The entry at upper_bound(address) - 1
// is the closest buffer whose address is <= address; it owns the address when it is in its range.
std::map<VkDeviceAddress, VkBuffer> address_buffers;
std::unordered_map<VkDescriptorSetLayout, SetLayoutInfo> set_layouts;
std::unordered_map<VkPipelineLayout, PipelineLayoutInfo> pipeline_layouts;
std::atomic<bool> g_any_desc_buffer_active{false};

inline bool DbTrackingInactive() {
    return DrsPerf::FramesSkipUnused() &&
           !g_any_desc_buffer_active.load(std::memory_order_relaxed);
}
constexpr size_t kDescCmdShards = 64;
struct alignas(64) DescCmdShard {
    std::mutex mutex;
    std::unordered_map<VkCommandBuffer, std::unique_ptr<CommandState>> map;
};
DescCmdShard g_cmd_shards[kDescCmdShards];
std::atomic<uint64_t> g_desc_cmd_epoch{1};

struct DescCmdTls {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    CommandState* ptr = nullptr;
    uint64_t epoch = 0;
};
thread_local DescCmdTls g_desc_cmd_tls;

size_t DescCmdShardIdx(VkCommandBuffer cmd) noexcept {
    return ((reinterpret_cast<uintptr_t>(cmd) >> 4) * 0x9e3779b97f4a7c15ull) >> 58;
}

CommandState* LookupDescCmdFast(VkCommandBuffer cmd, bool create_if_missing) {
    if (cmd == VK_NULL_HANDLE) {
        return nullptr;
    }
    const uint64_t ep = g_desc_cmd_epoch.load(std::memory_order_acquire);
    DescCmdTls& tls = g_desc_cmd_tls;
    if (tls.epoch == ep && tls.cmd == cmd && tls.ptr != nullptr) {
        return tls.ptr;
    }
    DescCmdShard& sh = g_cmd_shards[DescCmdShardIdx(cmd)];
    std::scoped_lock lk{sh.mutex};
    auto it = sh.map.find(cmd);
    if (it == sh.map.end()) {
        if (!create_if_missing) {
            return nullptr;
        }
        it = sh.map.emplace(cmd, std::make_unique<CommandState>()).first;
    }
    CommandState* ptr = it->second.get();
    tls = DescCmdTls{cmd, ptr, g_desc_cmd_epoch.load(std::memory_order_relaxed)};
    return ptr;
}

void ClearAllDescCmdShards() {
    bool any = false;
    for (size_t i = 0; i < kDescCmdShards; ++i) {
        std::scoped_lock lk{g_cmd_shards[i].mutex};
        if (!g_cmd_shards[i].map.empty()) {
            g_cmd_shards[i].map.clear();
            any = true;
        }
    }
    if (any) {
        g_desc_cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
}
std::unordered_map<uint64_t, DescriptorRef> descriptor_cache;
std::unordered_map<VkImageView, std::vector<uint64_t>> view_descriptor_hashes;
struct UniformDescriptorRef {
    VkDeviceAddress address = 0;
    VkDeviceSize range = 0;
    size_t size = 0;
};
std::unordered_map<uint64_t, UniformDescriptorRef> uniform_descriptor_cache;
std::unordered_map<uint32_t, size_t> descriptor_sizes;

bool ImageDescriptor(VkDescriptorType type, bool* storage) {
    switch (type) {
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
    case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
        *storage = false;
        return true;
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        *storage = true;
        return true;
    default:
        return false;
    }
}

uint32_t MutableImageBitOf(VkDescriptorType type) {
    switch (type) {
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        return kMutableSampledImage;
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        return kMutableStorageImage;
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        return kMutableCombinedImageSampler;
    case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
        return kMutableInputAttachment;
    default:
        return 0;
    }
}

bool MutableAllowsImage(uint32_t mask, bool storage) {
    const uint32_t want = storage ? kMutableStorageImage
                                  : kMutableSampledImage | kMutableCombinedImageSampler |
                                        kMutableInputAttachment;
    return (mask & want) != 0;
}

/// VkMutableDescriptorTypeCreateInfoEXT in a set-layout create-info pNext chain.
const VkMutableDescriptorTypeCreateInfoEXT* MutableInfo(const void* pnext) {
    for (const auto* node = static_cast<const VkBaseInStructure*>(pnext); node != nullptr;
         node = node->pNext) {
        if (node->sType == VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT) {
            return reinterpret_cast<const VkMutableDescriptorTypeCreateInfoEXT*>(node);
        }
    }
    return nullptr;
}

/// A mutable descriptor binds any type of its list; the image types among them are what the
/// tracker can resolve. A layout without a usable list (the extension's lists are optional for
/// non-mutable bindings and a partial list is invalid) conservatively allows sampled and storage
/// images. `mutable_stride` is the largest descriptor size of the list because the driver spaces
/// mutable array elements by that instead of by one image type's size.
void NoteMutableBinding(const VkMutableDescriptorTypeCreateInfoEXT* info, uint32_t index,
                        LayoutBinding* binding) {
    const VkMutableDescriptorTypeListEXT* list = nullptr;
    if (info != nullptr && info->pMutableDescriptorTypeLists != nullptr &&
        index < info->mutableDescriptorTypeListCount) {
        list = &info->pMutableDescriptorTypeLists[index];
    }
    binding->is_mutable = true;
    uint32_t mask = 0;
    size_t stride = 0;
    if (list != nullptr && list->descriptorTypeCount != 0 && list->pDescriptorTypes != nullptr) {
        for (uint32_t i = 0; i < list->descriptorTypeCount; ++i) {
            const VkDescriptorType type = list->pDescriptorTypes[i];
            mask |= MutableImageBitOf(type);
            stride = std::max(stride, DescriptorSize(type));
        }
    } else {
        mask = kMutableSampledImage | kMutableStorageImage;
    }
    if (stride == 0) {
        // No usable list (or no size reported for its types): fall back to the image sizes the
        // caller can probe, as if the list were the conservative sampled+storage pair.
        stride = std::max(DescriptorSize(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
                          DescriptorSize(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE));
    }
    binding->mutable_image_mask = mask;
    binding->mutable_stride = stride;
}

VkDeviceAddress BoundBufferAddressLocked(uint32_t index, const CommandState& state) {
    return index < state.buffers.size() ? state.buffers[index].address : 0;
}

uint64_t HashBytes(const void* bytes, size_t size) {
    return XXH3_64bits(bytes, size);
}

/// The host pointer range of a buffer (null when the buffer is not host visible or not mapped).
bool HostRangeLocked(const BufferInfo& buffer, const void** pointer, VkDeviceSize* size) {
    const auto map_it = maps.find(buffer.memory);
    if (buffer.memory == VK_NULL_HANDLE || map_it == maps.end() ||
        map_it->second.pointer == nullptr || map_it->second.offset > buffer.memory_offset) {
        return false;
    }
    const VkDeviceSize begin = buffer.memory_offset - map_it->second.offset;
    if (begin > map_it->second.size || buffer.size > map_it->second.size - begin) {
        return false;
    }
    *pointer = static_cast<const unsigned char*>(map_it->second.pointer) + begin;
    *size = buffer.size;
    return true;
}

/// Resolves a bound descriptor-buffer address to the buffer that contains it. A buffer created by
/// vkd3d-proton is one heap; the address the command buffer binds may point into a sub-allocation.
const BufferInfo* AddressBufferLocked(VkDeviceAddress address, VkBuffer* out_buffer = nullptr) {
    auto it = address_buffers.upper_bound(address);
    if (it == address_buffers.begin()) {
        return nullptr;
    }
    --it;
    const auto info_it = buffers.find(it->second);
    if (info_it == buffers.end() || address < info_it->second.address ||
        address - info_it->second.address >= info_it->second.size) {
        return nullptr;
    }
    if (out_buffer != nullptr) {
        *out_buffer = it->second;
    }
    return &info_it->second;
}

/// `*value += addend` with a uint64_t overflow check (a hostile/incorrect set offset must not wrap
/// past the host range check into an out-of-bounds read).
bool AddChecked(VkDeviceSize* value, VkDeviceSize addend) {
    if (*value > UINT64_MAX - addend) {
        return false;
    }
    *value += addend;
    return true;
}

} // namespace

void SetDispatch(VkDevice device, const Dispatch& dispatch) {
    std::scoped_lock guard{mutex};
    dispatches[device] = dispatch;
}

void NoteDescriptorSizes(const VkPhysicalDeviceDescriptorBufferPropertiesEXT& properties) {
    g_any_desc_buffer_active.store(true, std::memory_order_release);
    std::scoped_lock guard{mutex};
    const auto set = [&](VkDescriptorType type, size_t size) {
        descriptor_sizes[static_cast<uint32_t>(type)] = size;
    };
    set(VK_DESCRIPTOR_TYPE_SAMPLER, properties.samplerDescriptorSize);
    set(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, properties.combinedImageSamplerDescriptorSize);
    set(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, properties.sampledImageDescriptorSize);
    set(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, properties.storageImageDescriptorSize);
    set(VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, properties.uniformTexelBufferDescriptorSize);
    set(VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, properties.storageTexelBufferDescriptorSize);
    set(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, properties.uniformBufferDescriptorSize);
    set(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, properties.storageBufferDescriptorSize);
    set(VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, properties.inputAttachmentDescriptorSize);
    set(VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
        properties.accelerationStructureDescriptorSize);
}

size_t DescriptorSize(VkDescriptorType type) {
    std::scoped_lock guard{mutex};
    const auto it = descriptor_sizes.find(static_cast<uint32_t>(type));
    return it != descriptor_sizes.end() ? it->second : 0;
}

bool StatsEnabled() { return StatsEnabledImpl(); }

void NoteGetDescriptor(VkDescriptorType type) {
    if (!StatsEnabledImpl()) {
        return;
    }
    bool storage = false;
    const bool image = ImageDescriptor(type, &storage);
    std::scoped_lock guard{mutex};
    ++stats.get_desc_calls;
    if (image) {
        ++stats.get_desc_tracked;
    }
}

void PrintStats() {
    if (!StatsEnabledImpl()) {
        return;
    }
    Stats snapshot;
    {
        std::scoped_lock guard{mutex};
        if (stats_printed) {
            return;
        }
        stats_printed = true;
        snapshot = stats;
    }
    const auto count = [](uint64_t value) { return static_cast<unsigned long long>(value); };
    Log("bine-shader-mods: desc_buffer stats: get_desc=%llu tracked=%llu map=%llu unmap=%llu "
        "note_buf=%llu note_buf_mem=%llu note_bda=%llu bind_buf=%llu offsets=%llu offsets2=%llu "
        "push=%llu queries compute=%llu graphics=%llu views=%llu misses cmd_state=%llu "
        "bindings=%llu offsets=%llu layout=%llu host_ptr=%llu hash=%llu\n",
        count(snapshot.get_desc_calls), count(snapshot.get_desc_tracked),
        count(snapshot.map_mem_calls), count(snapshot.unmap_mem_calls),
        count(snapshot.note_buf_calls), count(snapshot.note_buf_mem_calls),
        count(snapshot.note_bda_calls), count(snapshot.bind_buf_calls),
        count(snapshot.set_offsets_calls), count(snapshot.set_offsets2_calls),
        count(snapshot.push_const_calls), count(snapshot.compute_queries),
        count(snapshot.graphics_queries), count(snapshot.resolved_views),
        count(snapshot.miss_no_cmd_state), count(snapshot.miss_no_bindings),
        count(snapshot.miss_no_offsets), count(snapshot.miss_no_layout),
        count(snapshot.miss_no_host_ptr), count(snapshot.miss_no_hash_match));
    for (size_t i = 0; i < snapshot.push_sample_count; ++i) {
        const PushSample& sample = snapshot.push_samples[i];
        Log("bine-shader-mods: desc_buffer stats: compute miss push[0..3]="
            "%08x %08x %08x %08x\n",
            sample.dwords[0], sample.dwords[1], sample.dwords[2], sample.dwords[3]);
    }
    for (size_t i = 0; i < snapshot.mutable_sample_count; ++i) {
        const MutableSample& sample = snapshot.mutable_samples[i];
        Log("bine-shader-mods: desc_buffer stats: mutable set=%u binding=%u mask=0x%x stride=%zu\n",
            sample.set, sample.binding, sample.mask, sample.stride);
    }
}

namespace {

std::shared_mutex g_fast_tmpl_mutex;
std::atomic<uint64_t> g_fast_tmpl_epoch{1};
std::unordered_map<VkDescriptorUpdateTemplate, std::shared_ptr<const TemplateFastInfo>>
    g_fast_templates;
std::deque<std::shared_ptr<const TemplateFastInfo>> g_retired_fast_templates;

struct TmplTlsSlot {
    VkDescriptorUpdateTemplate handle = VK_NULL_HANDLE;
    const TemplateFastInfo* info = nullptr;
};
struct TmplTlsCache {
    uint64_t epoch = 0;
    uint32_t next_slot = 0;
    TmplTlsSlot slots[2]{};
};
thread_local TmplTlsCache g_tmpl_tls;

bool IsTemplateImageType(VkDescriptorType type) noexcept {
    return type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
           type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
           type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
           type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
}

bool IsTemplateUniformType(VkDescriptorType type) noexcept {
    return type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
           type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
}

void RetireFastTemplateLocked(std::shared_ptr<const TemplateFastInfo> ptr) {
    if (!ptr) {
        return;
    }
    g_retired_fast_templates.push_back(std::move(ptr));
    while (g_retired_fast_templates.size() > 256) {
        g_retired_fast_templates.pop_front();
    }
}

void ForgetDeviceFastTemplates(VkDevice device) {
    std::unique_lock guard{g_fast_tmpl_mutex};
    bool erased = false;
    for (auto it = g_fast_templates.begin(); it != g_fast_templates.end();) {
        if (it->second->device == device) {
            RetireFastTemplateLocked(std::move(it->second));
            it = g_fast_templates.erase(it);
            erased = true;
        } else {
            ++it;
        }
    }
    if (erased) {
        g_fast_tmpl_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
}

void ResetFastTemplates() {
    std::unique_lock guard{g_fast_tmpl_mutex};
    g_fast_templates.clear();
    g_retired_fast_templates.clear();
    g_fast_tmpl_epoch.fetch_add(1, std::memory_order_acq_rel);
}

} // namespace

void NoteUpdateTemplate(VkDevice device, VkDescriptorUpdateTemplate descriptor_template,
                        const VkDescriptorUpdateTemplateCreateInfo* info) {
    if (info == nullptr) {
        return;
    }
    if (info->templateType != VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET &&
        info->templateType != VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS) {
        return;
    }
    auto entries = std::make_shared<std::vector<UpdateTemplateEntry>>();
    auto fast = std::make_shared<TemplateFastInfo>();
    fast->device = device;
    fast->bind_point = info->pipelineBindPoint;
    entries->reserve(info->descriptorUpdateEntryCount);
    fast->entries.reserve(info->descriptorUpdateEntryCount);
    for (uint32_t i = 0; i < info->descriptorUpdateEntryCount; ++i) {
        if (info->pDescriptorUpdateEntries == nullptr) {
            break;
        }
        const VkDescriptorUpdateTemplateEntry& entry = info->pDescriptorUpdateEntries[i];
        if (entry.descriptorCount == 0) {
            continue;
        }
        const UpdateTemplateEntry rec{entry.dstBinding, entry.descriptorCount,
                                      entry.dstArrayElement, entry.descriptorType, entry.offset,
                                      entry.stride};
        if (IsTemplateImageType(entry.descriptorType)) {
            fast->has_image_entries = true;
        } else if (IsTemplateUniformType(entry.descriptorType)) {
            fast->has_uniform_entries = true;
        }
        entries->push_back(rec);
        fast->entries.push_back(rec);
    }
    {
        std::unique_lock guard{g_fast_tmpl_mutex};
        auto prev = g_fast_templates.find(descriptor_template);
        if (prev != g_fast_templates.end()) {
            RetireFastTemplateLocked(std::move(prev->second));
            g_fast_tmpl_epoch.fetch_add(1, std::memory_order_acq_rel);
        }
        g_fast_templates[descriptor_template] = std::move(fast);
    }
    TemplateInfo template_info;
    template_info.device = device;
    template_info.bind_point = info->pipelineBindPoint;
    template_info.entries = std::move(entries);
    std::scoped_lock guard{mutex};
    templates[descriptor_template] = std::move(template_info);
}

void ForgetUpdateTemplate(VkDescriptorUpdateTemplate descriptor_template) {
    {
        std::unique_lock guard{g_fast_tmpl_mutex};
        auto it = g_fast_templates.find(descriptor_template);
        if (it != g_fast_templates.end()) {
            RetireFastTemplateLocked(std::move(it->second));
            g_fast_templates.erase(it);
            g_fast_tmpl_epoch.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    std::scoped_lock guard{mutex};
    templates.erase(descriptor_template);
}

const TemplateFastInfo* LookupTemplateFast(VkDescriptorUpdateTemplate descriptor_template) {
    if (descriptor_template == VK_NULL_HANDLE) {
        return nullptr;
    }
    const uint64_t epoch = g_fast_tmpl_epoch.load(std::memory_order_acquire);
    TmplTlsCache& tls = g_tmpl_tls;
    if (tls.epoch == epoch) {
        if (tls.slots[0].handle == descriptor_template) {
            return tls.slots[0].info;
        }
        if (tls.slots[1].handle == descriptor_template) {
            return tls.slots[1].info;
        }
    } else {
        tls.epoch = epoch;
        tls.slots[0] = {};
        tls.slots[1] = {};
    }
    std::shared_lock guard{g_fast_tmpl_mutex};
    const auto it = g_fast_templates.find(descriptor_template);
    const TemplateFastInfo* ptr = it != g_fast_templates.end() ? it->second.get() : nullptr;
    if (ptr != nullptr && tls.epoch == g_fast_tmpl_epoch.load(std::memory_order_relaxed)) {
        const uint32_t slot = tls.next_slot++ & 1u;
        tls.slots[slot] = {descriptor_template, ptr};
    }
    return ptr;
}

std::shared_ptr<const std::vector<UpdateTemplateEntry>> UpdateTemplate(
    VkDescriptorUpdateTemplate descriptor_template) {
    std::scoped_lock guard{mutex};
    const auto it = templates.find(descriptor_template);
    return it != templates.end() ? it->second.entries : nullptr;
}

VkPipelineBindPoint UpdateTemplateBindPoint(VkDescriptorUpdateTemplate descriptor_template) {
    if (const TemplateFastInfo* fast = LookupTemplateFast(descriptor_template); fast != nullptr) {
        return fast->bind_point;
    }
    return VK_PIPELINE_BIND_POINT_MAX_ENUM;
}

void NoteBuffer(VkDevice device, VkBuffer buffer, const VkBufferCreateInfo* info) {
    if (info == nullptr) {
        return;
    }
    const VkBufferUsageFlags tracked_usage =
        VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
        VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT |
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if ((info->usage & tracked_usage) == 0) {
        return;
    }
    if ((info->usage & (VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                        VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT)) != 0) {
        g_any_desc_buffer_active.store(true, std::memory_order_release);
    } else if (DbTrackingInactive()) {
        return;
    }
    BufferInfo entry;
    entry.device = device;
    entry.usage = info->usage;
    entry.size = info->size;
    std::scoped_lock guard{mutex};
    if (StatsEnabledImpl()) {
        ++stats.note_buf_calls;
    }
    buffers[buffer] = entry;
}

void ForgetBuffer(VkBuffer buffer) {
    if (DbTrackingInactive()) {
        return;
    }
    std::scoped_lock guard{mutex};
    const auto it = buffers.find(buffer);
    if (it != buffers.end()) {
        if (it->second.address != 0) {
            address_buffers.erase(it->second.address);
        }
        buffers.erase(it);
    }
}

void NoteBufferMemory(VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset) {
    if (DbTrackingInactive()) {
        return;
    }
    std::scoped_lock guard{mutex};
    if (StatsEnabledImpl()) {
        ++stats.note_buf_mem_calls;
    }
    const auto it = buffers.find(buffer);
    if (it != buffers.end()) {
        it->second.memory = memory;
        it->second.memory_offset = offset;
    }
}

void NoteBufferAddress(VkBuffer buffer, VkDeviceAddress address) {
    if (DbTrackingInactive()) {
        return;
    }
    std::scoped_lock guard{mutex};
    if (StatsEnabledImpl()) {
        ++stats.note_bda_calls;
    }
    const auto it = buffers.find(buffer);
    if (it == buffers.end() || address == 0) {
        return;
    }
    if (it->second.address != 0) {
        address_buffers.erase(it->second.address);
    }
    it->second.address = address;
    address_buffers[address] = buffer;
}

void NoteMemoryMap(VkDeviceMemory memory, void* pointer, VkDeviceSize offset, VkDeviceSize size) {
    if (DbTrackingInactive()) {
        return;
    }
    std::scoped_lock guard{mutex};
    if (StatsEnabledImpl()) {
        ++stats.map_mem_calls;
    }
    maps[memory] = MemoryMap{pointer, offset, size};
}

void ForgetMemoryMap(VkDeviceMemory memory) {
    if (DbTrackingInactive()) {
        return;
    }
    std::scoped_lock guard{mutex};
    if (StatsEnabledImpl()) {
        ++stats.unmap_mem_calls;
    }
    maps.erase(memory);
}

void NoteDescriptorSetLayout(VkDevice device, VkDescriptorSetLayout set_layout,
                             const VkDescriptorSetLayoutCreateInfo* info) {
    if (info == nullptr ||
        (info->flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT) == 0) {
        return;
    }
    g_any_desc_buffer_active.store(true, std::memory_order_release);
    Dispatch dispatch;
    {
        std::scoped_lock guard{mutex};
        if (auto dispatch_it = dispatches.find(device); dispatch_it != dispatches.end()) {
            dispatch = dispatch_it->second;
        }
    }
    const VkMutableDescriptorTypeCreateInfoEXT* mutable_info = MutableInfo(info->pNext);
    SetLayoutInfo layout;
    layout.device = device;
    layout.bindings.reserve(info->bindingCount);
    for (uint32_t i = 0; i < info->bindingCount; ++i) {
        const VkDescriptorSetLayoutBinding& binding = info->pBindings[i];
        LayoutBinding entry;
        entry.binding = binding.binding;
        entry.type = binding.descriptorType;
        entry.count = binding.descriptorCount;
        if (binding.descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
            NoteMutableBinding(mutable_info, i, &entry);
        }
        // The device dispatch is installed in vkCreateDevice, before the application can create a
        // layout, so the offsets are normally known here. An unknown offset stays 0 (the offset of
        // binding 0); a descriptor that is not at 0 then simply misses the hash cache.
        if (dispatch.get_binding_offset != nullptr) {
            VkDeviceSize offset = 0;
            dispatch.get_binding_offset(device, set_layout, binding.binding, &offset);
            entry.offset = offset;
            entry.offset_known = true;
        }
        layout.bindings.push_back(entry);
    }
    // Sorted by binding: the resolver walks bindings in order, and the layout's pBindings order is
    // the application's, not necessarily ascending.
    std::sort(layout.bindings.begin(), layout.bindings.end(),
              [](const LayoutBinding& left, const LayoutBinding& right) {
                  return left.binding < right.binding;
              });
    std::scoped_lock guard{mutex};
    set_layouts[set_layout] = std::move(layout);
}

void ForgetDescriptorSetLayout(VkDescriptorSetLayout set_layout) {
    if (DbTrackingInactive()) {
        return;
    }
    std::scoped_lock guard{mutex};
    set_layouts.erase(set_layout);
}

void NoteSetLayoutBindingOffset(VkDescriptorSetLayout set_layout, uint32_t binding,
                                VkDeviceSize offset) {
    if (DbTrackingInactive()) {
        return;
    }
    std::scoped_lock guard{mutex};
    const auto layout_it = set_layouts.find(set_layout);
    if (layout_it == set_layouts.end()) {
        return;
    }
    for (LayoutBinding& entry : layout_it->second.bindings) {
        if (entry.binding == binding) {
            entry.offset = offset;
            entry.offset_known = true;
        }
    }
}

void NoteSetLayoutSize(VkDescriptorSetLayout set_layout, VkDeviceSize size) {
    if (DbTrackingInactive()) {
        return;
    }
    std::scoped_lock guard{mutex};
    const auto it = set_layouts.find(set_layout);
    if (it != set_layouts.end()) {
        it->second.size = size;
    }
}

void NotePipelineLayout(VkDevice device, VkPipelineLayout pipeline_layout,
                        const VkPipelineLayoutCreateInfo* info) {
    if (DbTrackingInactive() || info == nullptr) {
        return;
    }
    PipelineLayoutInfo layout;
    layout.device = device;
    layout.sets.assign(info->pSetLayouts, info->pSetLayouts + info->setLayoutCount);
    std::scoped_lock guard{mutex};
    pipeline_layouts[pipeline_layout] = std::move(layout);
}

void ForgetPipelineLayout(VkPipelineLayout pipeline_layout) {
    if (DbTrackingInactive()) {
        return;
    }
    std::scoped_lock guard{mutex};
    pipeline_layouts.erase(pipeline_layout);
}

void NoteDescriptor(VkDescriptorType type, const void* bytes, size_t size, VkImageView view,
                    VkImageLayout layout) {
    g_any_desc_buffer_active.store(true, std::memory_order_release);
    bool storage = false;
    if (bytes == nullptr || size == 0 || view == VK_NULL_HANDLE || !ImageDescriptor(type, &storage)) {
        return;
    }
    // VkDescriptorGetInfoEXT::dataSize is a buffer capacity and may exceed the descriptor size the
    // driver writes (VkPhysicalDeviceDescriptorBufferPropertiesEXT::*DescriptorSize). The resolver
    // hashes exactly that descriptor size, so the cache key must use the canonical size too; the
    // trailing capacity bytes are uninitialised and differ between two calls for the same view.
    const size_t canonical = DescriptorSize(type);
    const size_t hash_size = canonical > 0 && canonical <= size ? canonical : size;
    const uint64_t hash = HashBytes(bytes, hash_size);
    std::scoped_lock guard{mutex};
    if (descriptor_cache.size() >= kMaxDescriptorCache) {
        // A bounded cache: a long session with rotating bindless pools must not grow forever. The
        // next vkGetDescriptorEXT for a still-used descriptor repopulates it.
        descriptor_cache.clear();
        view_descriptor_hashes.clear();
    }
    descriptor_cache[hash] = DescriptorRef{view, layout, hash_size, storage};
    view_descriptor_hashes[view].push_back(hash);
}

void NoteUniformDescriptor(VkDescriptorType type, const void* bytes, size_t size,
                           VkDeviceAddress address, VkDeviceSize range) {
    g_any_desc_buffer_active.store(true, std::memory_order_release);
    if (bytes == nullptr || size == 0 || address == 0 ||
        (type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
         type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC)) {
        return;
    }
    const size_t canonical = DescriptorSize(type);
    const size_t hash_size = canonical > 0 && canonical <= size ? canonical : size;
    const uint64_t hash = HashBytes(bytes, hash_size);
    std::scoped_lock guard{mutex};
    if (uniform_descriptor_cache.size() >= kMaxDescriptorCache) {
        uniform_descriptor_cache.clear();
    }
    uniform_descriptor_cache[hash] = UniformDescriptorRef{address, range, hash_size};
}

void ForgetImageView(VkDevice /*device*/, VkImageView view) {
    if (DbTrackingInactive() || view == VK_NULL_HANDLE) {
        return;
    }
    std::scoped_lock guard{mutex};
    const auto it = view_descriptor_hashes.find(view);
    if (it == view_descriptor_hashes.end()) {
        return;
    }
    for (const uint64_t hash : it->second) {
        const auto cached = descriptor_cache.find(hash);
        if (cached != descriptor_cache.end() && cached->second.view == view) {
            descriptor_cache.erase(cached);
        }
    }
    view_descriptor_hashes.erase(it);
}

bool ResolveDescriptor(const void* bytes, size_t size, VkImageView* view, VkImageLayout* layout) {
    if (bytes == nullptr || size == 0 || view == nullptr || layout == nullptr) {
        return false;
    }
    const uint64_t hash = HashBytes(bytes, size);
    std::scoped_lock guard{mutex};
    const auto it = descriptor_cache.find(hash);
    if (it == descriptor_cache.end() || it->second.size != size ||
        it->second.view == VK_NULL_HANDLE) {
        return false;
    }
    *view = it->second.view;
    *layout = it->second.layout;
    return true;
}

void BeginCommandBuffer(VkCommandBuffer command_buffer) {
    if (command_buffer == VK_NULL_HANDLE ||
        (!g_any_desc_buffer_active.load(std::memory_order_acquire) && !StatsEnabledImpl())) {
        return;
    }
    if (CommandState* st = LookupDescCmdFast(command_buffer, /*create_if_missing=*/false)) {
        st->buffers.clear();
        st->graphics.layout = VK_NULL_HANDLE;
        st->graphics.sets.clear();
        st->compute.layout = VK_NULL_HANDLE;
        st->compute.sets.clear();
        st->ray.layout = VK_NULL_HANDLE;
        st->ray.sets.clear();
        st->push_valid_bytes = 0;
    }
}

void ForgetCommandBuffer(VkCommandBuffer command_buffer) {
    if (DbTrackingInactive() || command_buffer == VK_NULL_HANDLE) {
        return;
    }
    DescCmdShard& sh = g_cmd_shards[DescCmdShardIdx(command_buffer)];
    std::scoped_lock lk{sh.mutex};
    if (sh.map.erase(command_buffer) > 0) {
        g_desc_cmd_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
}

void NotePushConstants(VkCommandBuffer command_buffer, uint32_t offset, uint32_t size,
                       const void* values) {
    if (command_buffer == VK_NULL_HANDLE || values == nullptr || size == 0 ||
        offset >= kMaxPushBytes) {
        return;
    }
    const bool stats_on = StatsEnabledImpl();
    if (!g_any_desc_buffer_active.load(std::memory_order_acquire) && !stats_on) {
        return;
    }
    const uint32_t copied = std::min(size, kMaxPushBytes - offset);
    if (stats_on) {
        std::scoped_lock guard{mutex};
        ++stats.push_const_calls;
    }
    if (CommandState* state = LookupDescCmdFast(command_buffer, /*create_if_missing=*/true)) {
        std::memcpy(state->push_bytes.data() + offset, values, copied);
        state->push_valid_bytes = std::max(state->push_valid_bytes, offset + copied);
    }
}

void BindDescriptorBuffers(VkCommandBuffer command_buffer, uint32_t count,
                           const VkDescriptorBufferBindingInfoEXT* bindings) {
    if (command_buffer == VK_NULL_HANDLE || count == 0 || bindings == nullptr) {
        return;
    }
    g_any_desc_buffer_active.store(true, std::memory_order_release);
    if (StatsEnabledImpl()) {
        std::scoped_lock guard{mutex};
        ++stats.bind_buf_calls;
    }
    if (CommandState* state = LookupDescCmdFast(command_buffer, /*create_if_missing=*/true)) {
        state->buffers.clear();
        state->buffers.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            state->buffers.push_back(BoundBuffer{bindings[i].address, bindings[i].usage});
        }
    }
}

static void SetDescriptorBufferOffsetsImpl(VkCommandBuffer command_buffer,
                                           VkPipelineBindPoint bind_point,
                                           VkPipelineLayout layout, uint32_t first_set,
                                           uint32_t set_count, const uint32_t* buffer_indices,
                                           const VkDeviceSize* offsets, bool extended) {
    if (command_buffer == VK_NULL_HANDLE || set_count == 0 || buffer_indices == nullptr ||
        offsets == nullptr) {
        return;
    }
    BindPointState* state = nullptr;
    {
        g_any_desc_buffer_active.store(true, std::memory_order_release);
        if (StatsEnabledImpl()) {
            std::scoped_lock guard{mutex};
            if (extended) {
                ++stats.set_offsets2_calls;
            } else {
                ++stats.set_offsets_calls;
            }
        }
        CommandState* command = LookupDescCmdFast(command_buffer, /*create_if_missing=*/true);
        if (command == nullptr) {
            return;
        }
        if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
            state = &command->graphics;
        } else if (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
            state = &command->compute;
        } else if (bind_point == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
            state = &command->ray;
        } else {
            return;
        }
        if (layout != VK_NULL_HANDLE) {
            // With GPL (VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT), different library
            // layouts are compatible across disjoint sets; only overwrite first_set..first_set+count-1.
            state->layout = layout;
        }
        for (uint32_t i = 0; i < set_count; ++i) {
            const uint32_t set = first_set + i;
            // A later call at the same set index replaces the earlier binding.
            auto existing = std::find_if(state->sets.begin(), state->sets.end(),
                                         [set](const SetOffset& entry) {
                                             return entry.set == set;
                                         });
            if (existing != state->sets.end()) {
                existing->buffer_index = buffer_indices[i];
                existing->offset = offsets[i];
            } else {
                state->sets.push_back(SetOffset{set, buffer_indices[i], offsets[i]});
            }
        }
        std::sort(state->sets.begin(), state->sets.end(),
                  [](const SetOffset& left, const SetOffset& right) {
                      return left.set < right.set;
                  });
    }
}

void SetDescriptorBufferOffsets(VkCommandBuffer command_buffer, VkPipelineBindPoint bind_point,
                                VkPipelineLayout layout, uint32_t first_set, uint32_t set_count,
                                const uint32_t* buffer_indices, const VkDeviceSize* offsets) {
    SetDescriptorBufferOffsetsImpl(command_buffer, bind_point, layout, first_set, set_count,
                                   buffer_indices, offsets, false);
}

void SetDescriptorBufferOffsets2(VkCommandBuffer command_buffer, VkPipelineBindPoint bind_point,
                                 VkPipelineLayout layout, uint32_t first_set, uint32_t set_count,
                                 const uint32_t* buffer_indices, const VkDeviceSize* offsets) {
    SetDescriptorBufferOffsetsImpl(command_buffer, bind_point, layout, first_set, set_count,
                                   buffer_indices, offsets, true);
}

void DescriptorBufferImages(VkCommandBuffer command_buffer, VkPipelineBindPoint bind_point,
                            VkPipelineLayout layout, std::vector<BoundImage>* images) {
    if (images == nullptr || command_buffer == VK_NULL_HANDLE) {
        return;
    }
    const bool stats_on = StatsEnabledImpl();
    const size_t resolved_before = images->size();
    bool layout_missing = false;
    bool host_missing = false;
    bool image_binding_seen = false;
    // The caller holds `mutex` while the tracker walks its own state; the stats fields live under
    // the same lock. A query that resolved at least one view is not a miss.
    const auto finish = [&](QueryMiss reason, const CommandState* command) {
        if (!stats_on) {
            return;
        }
        if (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
            ++stats.compute_queries;
        } else if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
            ++stats.graphics_queries;
        }
        const size_t resolved = images->size() - resolved_before;
        stats.resolved_views += resolved;
        if (resolved != 0) {
            return;
        }
        switch (reason) {
        case QueryMiss::kNoCmdState:
            ++stats.miss_no_cmd_state;
            break;
        case QueryMiss::kNoBindings:
            ++stats.miss_no_bindings;
            break;
        case QueryMiss::kNoOffsets:
            ++stats.miss_no_offsets;
            break;
        case QueryMiss::kNoLayout:
            ++stats.miss_no_layout;
            break;
        case QueryMiss::kNoHostPtr:
            ++stats.miss_no_host_ptr;
            break;
        case QueryMiss::kNoHashMatch:
            ++stats.miss_no_hash_match;
            break;
        default:
            break;
        }
        if (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE && command != nullptr) {
            NotePushSampleLocked(*command);
        }
    };
    if (!g_any_desc_buffer_active.load(std::memory_order_acquire) && !StatsEnabledImpl()) {
        return;
    }
    const CommandState* cmd_ptr = LookupDescCmdFast(command_buffer, /*create_if_missing=*/false);
    std::scoped_lock guard{mutex};
    if (cmd_ptr == nullptr) {
        finish(QueryMiss::kNoCmdState, nullptr);
        return;
    }
    const BindPointState* state = bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS
                                      ? &cmd_ptr->graphics
                                      : bind_point == VK_PIPELINE_BIND_POINT_COMPUTE
                                            ? &cmd_ptr->compute
                                            : bind_point == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR
                                                  ? &cmd_ptr->ray
                                                  : nullptr;
    if (state == nullptr) {
        finish(QueryMiss::kNoBindings, cmd_ptr);
        return;
    }
    if (state->sets.empty()) {
        finish(cmd_ptr->buffers.empty() ? QueryMiss::kNoBindings
                                                  : QueryMiss::kNoOffsets,
               cmd_ptr);
        return;
    }
    if (cmd_ptr->buffers.empty()) {
        // Offsets without a vkCmdBindDescriptorBuffersEXT cannot resolve an address.
        finish(QueryMiss::kNoBindings, cmd_ptr);
        return;
    }
    const VkPipelineLayout pipeline_layout =
        layout != VK_NULL_HANDLE ? layout : state->layout;
    const auto pipeline_it = pipeline_layouts.find(pipeline_layout);
    if (pipeline_it == pipeline_layouts.end()) {
        finish(QueryMiss::kNoLayout, cmd_ptr);
        return;
    }
    for (const SetOffset& set : state->sets) {
        if (set.set >= pipeline_it->second.sets.size()) {
            layout_missing = true;
            continue;
        }
        const VkDescriptorSetLayout set_layout = pipeline_it->second.sets[set.set];
        const auto layout_it = set_layouts.find(set_layout);
        if (layout_it == set_layouts.end()) {
            layout_missing = true;
            continue;
        }
        const VkDeviceAddress address = BoundBufferAddressLocked(set.buffer_index, *cmd_ptr);
        if (address == 0) {
            host_missing = true;
            continue;
        }
        // A heap sub-allocation: the bound address may point inside the buffer, so the exact
        // address_buffers lookup would miss it.
        const BufferInfo* buffer = AddressBufferLocked(address);
        if (buffer == nullptr) {
            host_missing = true;
            continue;
        }
        const void* host = nullptr;
        VkDeviceSize host_size = 0;
        if (!HostRangeLocked(*buffer, &host, &host_size)) {
            host_missing = true;
            continue;
        }
        const VkDeviceSize base = address - buffer->address;
        for (const LayoutBinding& binding : layout_it->second.bindings) {
            if (binding.count == 0) {
                continue;
            }
            if (stats_on && binding.is_mutable) {
                NoteMutableSampleLocked(set.set, binding);
            }
            bool storage = false;
            size_t element_stride = 0;
            size_t probe_sizes[4] = {0, 0, 0, 0};
            size_t probe_size_count = 0;
            if (binding.is_mutable) {
                if (binding.mutable_image_mask != 0) {
                    image_binding_seen = true;
                }
                if (binding.mutable_image_mask == 0 || binding.mutable_stride == 0) {
                    continue;
                }
                element_stride = binding.mutable_stride;
                // Mutable array elements have one stride (the largest allowed descriptor); the
                // actual type at a slot is known only from the bytes, so try every image
                // descriptor size the list allows.
                const VkDescriptorType image_types[] = {
                    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
                };
                for (const VkDescriptorType type : image_types) {
                    if ((binding.mutable_image_mask & MutableImageBitOf(type)) == 0) {
                        continue;
                    }
                    const auto size_it = descriptor_sizes.find(static_cast<uint32_t>(type));
                    if (size_it == descriptor_sizes.end() || size_it->second == 0) {
                        continue;
                    }
                    const bool seen =
                        std::any_of(probe_sizes, probe_sizes + probe_size_count,
                                    [&](size_t size) { return size == size_it->second; });
                    if (!seen) {
                        probe_sizes[probe_size_count++] = size_it->second;
                    }
                }
                if (probe_size_count == 0) {
                    continue;
                }
            } else {
                if (!ImageDescriptor(binding.type, &storage)) {
                    continue;
                }
                image_binding_seen = true;
                const auto size_it = descriptor_sizes.find(static_cast<uint32_t>(binding.type));
                if (size_it == descriptor_sizes.end() || size_it->second == 0) {
                    continue;
                }
                element_stride = size_it->second;
                probe_sizes[0] = size_it->second;
                probe_size_count = 1;
            }
            // Only offsets precomputed by NoteDescriptorSetLayout() are used here: the caller holds
            // `mutex`, and calling vkGetDescriptorSetLayoutBindingOffsetEXT down the layer chain
            // under it could re-enter this module and deadlock.
            const VkDeviceSize binding_offset = binding.offset;
            // The shader reaches a bindless element through a root constant, so the pushed dwords
            // are the strongest candidates; a bounded head and evenly spaced samples (with the
            // last element) cover per-pass arrays that are pushed nowhere.
            std::vector<uint32_t> probes;
            probes.reserve(kMaxPerBinding);
            const auto add_probe = [&](uint64_t element) {
                if (element >= binding.count || probes.size() >= kMaxPerBinding) {
                    return;
                }
                const auto index = static_cast<uint32_t>(element);
                if (std::find(probes.begin(), probes.end(), index) != probes.end()) {
                    return;
                }
                probes.push_back(index);
            };
            for (uint32_t byte = 0;
                 byte + sizeof(uint32_t) <= cmd_ptr->push_valid_bytes; byte += 4) {
                uint32_t index = 0;
                std::memcpy(&index, cmd_ptr->push_bytes.data() + byte, sizeof(index));
                add_probe(index);
            }
            const size_t head = std::min<size_t>(binding.count, 32);
            for (size_t element = 0; element < head; ++element) {
                add_probe(element);
            }
            if (binding.count > 0) {
                add_probe(static_cast<uint64_t>(binding.count) - 1);
            }
            const size_t remaining =
                kMaxPerBinding > probes.size() ? kMaxPerBinding - probes.size() : 0;
            for (size_t slot = 1; slot <= remaining; ++slot) {
                add_probe((slot * (static_cast<uint64_t>(binding.count) - 1)) / (remaining + 1));
            }
            for (const uint32_t element : probes) {
                if (images->size() >= kMaxImages) {
                    break;
                }
                VkDeviceSize offset = base;
                if (!AddChecked(&offset, set.offset) || !AddChecked(&offset, binding_offset) ||
                    !AddChecked(&offset,
                                static_cast<VkDeviceSize>(element) * element_stride)) {
                    // A wrapped sum would pass the host_size comparison and read out of bounds.
                    continue;
                }
                if (offset > host_size) {
                    continue;
                }
                const auto* slot_bytes = static_cast<const unsigned char*>(host) + offset;
                for (size_t probe = 0; probe < probe_size_count; ++probe) {
                    const size_t descriptor_size = probe_sizes[probe];
                    if (descriptor_size > host_size - offset) {
                        continue;
                    }
                    // The caller holds `mutex` here, so the public ResolveDescriptor() (which takes
                    // the same non-recursive lock) must not be called: look the hash up directly.
                    const auto cached =
                        descriptor_cache.find(HashBytes(slot_bytes, descriptor_size));
                    if (cached == descriptor_cache.end() ||
                        cached->second.size != descriptor_size ||
                        cached->second.view == VK_NULL_HANDLE) {
                        continue;
                    }
                    const bool image_storage =
                        binding.is_mutable ? cached->second.storage : storage;
                    if (binding.is_mutable &&
                        !MutableAllowsImage(binding.mutable_image_mask, image_storage)) {
                        continue;
                    }
                    const VkImageView view = cached->second.view;
                    const bool duplicate = std::any_of(
                        images->begin(), images->end(), [&](const BoundImage& image) {
                            // The same view may be bound at several (set, binding) pairs; the
                            // per-binding DRS mask needs each pair, not only the first one.
                            return image.view == view && image.set == set.set &&
                                   image.binding == binding.binding;
                        });
                    if (!duplicate) {
                        images->push_back(
                            BoundImage{view, cached->second.layout, image_storage, set.set,
                                       binding.binding});
                    }
                    // One descriptor per slot: a larger probe that happened to share the prefix is
                    // not a second image.
                    break;
                }
            }
        }
    }
    QueryMiss reason = QueryMiss::kNone;
    if (layout_missing) {
        reason = QueryMiss::kNoLayout;
    } else if (host_missing) {
        reason = QueryMiss::kNoHostPtr;
    } else if (image_binding_seen) {
        reason = QueryMiss::kNoHashMatch;
    }
    finish(reason, cmd_ptr);
}

void DescriptorBufferUniforms(VkCommandBuffer command_buffer, VkPipelineBindPoint bind_point,
                              VkPipelineLayout layout, std::vector<BoundUniform>* uniforms) {
    if (uniforms == nullptr || command_buffer == VK_NULL_HANDLE) {
        return;
    }
    if (!g_any_desc_buffer_active.load(std::memory_order_acquire)) {
        return;
    }
    const CommandState* cmd_ptr = LookupDescCmdFast(command_buffer, /*create_if_missing=*/false);
    if (cmd_ptr == nullptr || cmd_ptr->buffers.empty()) {
        return;
    }
    std::scoped_lock guard{mutex};
    if (uniform_descriptor_cache.empty()) {
        return;
    }
    const BindPointState* state = bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS
                                      ? &cmd_ptr->graphics
                                      : bind_point == VK_PIPELINE_BIND_POINT_COMPUTE
                                            ? &cmd_ptr->compute
                                            : bind_point == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR
                                                  ? &cmd_ptr->ray
                                                  : nullptr;
    if (state == nullptr || state->sets.empty()) {
        return;
    }
    const VkPipelineLayout pipeline_layout = layout != VK_NULL_HANDLE ? layout : state->layout;
    const auto pipeline_it = pipeline_layouts.find(pipeline_layout);
    if (pipeline_it == pipeline_layouts.end()) {
        return;
    }
    for (const SetOffset& set : state->sets) {
        if (set.set >= pipeline_it->second.sets.size()) {
            continue;
        }
        const VkDescriptorSetLayout set_layout = pipeline_it->second.sets[set.set];
        const auto layout_it = set_layouts.find(set_layout);
        if (layout_it == set_layouts.end()) {
            continue;
        }
        const VkDeviceAddress address = BoundBufferAddressLocked(set.buffer_index, *cmd_ptr);
        if (address == 0) {
            continue;
        }
        const BufferInfo* desc_buffer = AddressBufferLocked(address);
        if (desc_buffer == nullptr) {
            continue;
        }
        const void* host = nullptr;
        VkDeviceSize host_size = 0;
        if (!HostRangeLocked(*desc_buffer, &host, &host_size)) {
            continue;
        }
        const VkDeviceSize base = address - desc_buffer->address;
        for (const LayoutBinding& binding : layout_it->second.bindings) {
            if (binding.count == 0 ||
                (binding.type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
                 binding.type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC)) {
                continue;
            }
            const auto size_it = descriptor_sizes.find(static_cast<uint32_t>(binding.type));
            if (size_it == descriptor_sizes.end() || size_it->second == 0) {
                continue;
            }
            const size_t descriptor_size = size_it->second;
            const uint32_t probe_count = std::min<uint32_t>(binding.count, 32u);
            for (uint32_t element = 0; element < probe_count; ++element) {
                VkDeviceSize offset = base;
                if (!AddChecked(&offset, set.offset) || !AddChecked(&offset, binding.offset) ||
                    !AddChecked(&offset, static_cast<VkDeviceSize>(element) * descriptor_size)) {
                    continue;
                }
                if (offset > host_size || descriptor_size > host_size - offset) {
                    continue;
                }
                const auto* slot_bytes = static_cast<const unsigned char*>(host) + offset;
                const auto cached =
                    uniform_descriptor_cache.find(HashBytes(slot_bytes, descriptor_size));
                if (cached == uniform_descriptor_cache.end() ||
                    cached->second.size != descriptor_size || cached->second.address == 0) {
                    continue;
                }
                VkBuffer ubo_buffer = VK_NULL_HANDLE;
                const BufferInfo* ubo_info =
                    AddressBufferLocked(cached->second.address, &ubo_buffer);
                if (ubo_info == nullptr || ubo_buffer == VK_NULL_HANDLE) {
                    continue;
                }
                const VkDeviceSize ubo_offset = cached->second.address - ubo_info->address;
                const VkDeviceSize ubo_range = cached->second.range;
                const bool duplicate = std::any_of(
                    uniforms->begin(), uniforms->end(), [&](const BoundUniform& u) {
                        return u.buffer == ubo_buffer && u.offset == ubo_offset &&
                               u.set == set.set && u.binding == binding.binding;
                    });
                if (!duplicate) {
                    uniforms->push_back(BoundUniform{ubo_buffer, ubo_offset, ubo_range, set.set,
                                                     binding.binding});
                }
            }
        }
    }
}

void ForgetDevice(VkDevice device) {
    ForgetDeviceFastTemplates(device);
    std::scoped_lock guard{mutex};
    dispatches.erase(device);
    for (auto it = templates.begin(); it != templates.end();) {
        it = it->second.device == device ? templates.erase(it) : std::next(it);
    }
    for (auto it = set_layouts.begin(); it != set_layouts.end();) {
        it = it->second.device == device ? set_layouts.erase(it) : std::next(it);
    }
    for (auto it = pipeline_layouts.begin(); it != pipeline_layouts.end();) {
        it = it->second.device == device ? pipeline_layouts.erase(it) : std::next(it);
    }
    for (auto it = buffers.begin(); it != buffers.end();) {
        if (it->second.device == device) {
            if (it->second.address != 0) {
                address_buffers.erase(it->second.address);
            }
            it = buffers.erase(it);
        } else {
            ++it;
        }
    }
    if (dispatches.empty()) {
        // The last device is gone: views, maps and command-buffer records are stale.
        maps.clear();
        ClearAllDescCmdShards();
        g_any_desc_buffer_active.store(false, std::memory_order_release);
        descriptor_cache.clear();
        view_descriptor_hashes.clear();
        uniform_descriptor_cache.clear();
        descriptor_sizes.clear();
    }
}

void Reset() {
    ResetFastTemplates();
    std::scoped_lock guard{mutex};
    dispatches.clear();
    templates.clear();
    maps.clear();
    buffers.clear();
    address_buffers.clear();
    set_layouts.clear();
    pipeline_layouts.clear();
    ClearAllDescCmdShards();
    g_any_desc_buffer_active.store(false, std::memory_order_release);
    descriptor_cache.clear();
    view_descriptor_hashes.clear();
    uniform_descriptor_cache.clear();
    descriptor_sizes.clear();
    stats = Stats{};
}

} // namespace BineShaderMods::Descriptors
