// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "buffers/buffer.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

#ifndef _WIN32
#include <pthread.h>
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <vk_mem_alloc.h>

#include "common/alignment.h"
#include "vulkan/platform.h"

namespace BineCore::Buffers {

namespace {

constexpr vk::BufferUsageFlags kDefaultReadFlags =
    vk::BufferUsageFlagBits::eIndexBuffer | vk::BufferUsageFlagBits::eVertexBuffer |
    vk::BufferUsageFlagBits::eUniformBuffer | vk::BufferUsageFlagBits::eTransferSrc |
    vk::BufferUsageFlagBits::eIndirectBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress;

constexpr vk::BufferUsageFlags kDefaultAllFlags =
    vk::BufferUsageFlagBits::eStorageBuffer | kDefaultReadFlags |
    vk::BufferUsageFlagBits::eTransferDst;

[[nodiscard]] const char* MemoryTypeLabel(uint32_t kind) noexcept {
    switch (kind) {
    case BINE_GPU_MEM_DEVICE_LOCAL:
        return "DeviceLocal";
    case BINE_GPU_MEM_HOST_UNCACHED:
        return "HostUncached";
    case BINE_GPU_MEM_HOST_CACHED:
        return "HostCached";
    case BINE_GPU_MEM_STREAM:
        return "Stream";
    case BINE_GPU_MEM_SPARSE:
        return "Sparse";
    default:
        return "Invalid";
    }
}

[[nodiscard]] uint64_t AlignValue(uint64_t value, uint64_t align) noexcept {
    if (align <= 1ull) {
        return value;
    }
    return ((align & (align - 1ull)) == 0ull) ? Common::AlignUpPow2(value, align)
                                              : Common::AlignUp(value, align);
}

[[nodiscard]] VmaAllocationCreateInfo BuildVmaBufferAllocCI(const BineGpuBufferConfig& cfg,
                                                            bool has_bda) noexcept {
    VmaAllocationCreateInfo ci{};
    ci.flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
    if (cfg.memory_type != BINE_GPU_MEM_DEVICE_LOCAL) {
        ci.preferredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    }
    if (has_bda && cfg.bda_dedicated_threshold != 0ull &&
        cfg.size_bytes >= cfg.bda_dedicated_threshold) {
        ci.flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    }
    switch (cfg.memory_type) {
    case BINE_GPU_MEM_DEVICE_LOCAL:
        ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (cfg.vram_only != 0u) {
            ci.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        }
        break;
    case BINE_GPU_MEM_STREAM:
        ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        ci.flags |= VMA_ALLOCATION_CREATE_MAPPED_BIT |
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        break;
    case BINE_GPU_MEM_HOST_UNCACHED:
        ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        ci.flags |= VMA_ALLOCATION_CREATE_MAPPED_BIT |
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        break;
    case BINE_GPU_MEM_HOST_CACHED:
        ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        ci.flags |=
            VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
        break;
    default:
        ci.usage = VMA_MEMORY_USAGE_UNKNOWN;
        break;
    }
    return ci;
}

[[nodiscard]] uint64_t QueryBdaIfSupported(const Vulkan::Instance& inst, vk::Buffer buf,
                                           bool requested) {
    if (!requested || !inst.SupportsBufferDeviceAddress() || !buf) {
        return 0ull;
    }
    vk::BufferDeviceAddressInfo bda_ci{};
    bda_ci.buffer = buf;
    return inst.GetDevice().getBufferAddress(bda_ci);
}

/* Heap-backed pthread TSD stack for pending StreamBuffer maps (zero ELF PT_TLS footprint). */
struct PendingStreamMap {
    const CoreStreamBuffer* owner;
    uint64_t offset;
    uint64_t length;
};

using PendingMapStack = std::vector<PendingStreamMap>;

#ifndef _WIN32
pthread_key_t g_stream_map_key{};
pthread_once_t g_stream_map_once = PTHREAD_ONCE_INIT;

void DestroyPendingMapStack(void* raw) {
    delete static_cast<PendingMapStack*>(raw);
}

void InitStreamMapKey() {
    pthread_key_create(&g_stream_map_key, &DestroyPendingMapStack);
}

PendingMapStack* GetPendingMapStack() noexcept {
    pthread_once(&g_stream_map_once, &InitStreamMapKey);
    auto* vec = static_cast<PendingMapStack*>(pthread_getspecific(g_stream_map_key));
    if (vec == nullptr) {
        vec = new (std::nothrow) PendingMapStack{};
        if (vec != nullptr) {
            vec->reserve(4);
            pthread_setspecific(g_stream_map_key, vec);
        }
    }
    return vec;
}
#else
std::mutex g_win_pending_mutex;
PendingMapStack g_win_pending_stack;
#endif

} // namespace

void DrainHostWriteCombine() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_sfence();
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

/* --- CoreBuffer ------------------------------------------------------------------------------- */

CoreBuffer::CoreBuffer(vk::Device device, VmaAllocator allocator) noexcept
    : device_{device}, allocator_{allocator} {
    bine_gpu_buffer_state_init(&state_);
}

CoreBuffer::~CoreBuffer() {
    const VkBuffer raw_buf = static_cast<VkBuffer>(state_.vk_buffer);
    if (allocator_ != nullptr && allocation_ != nullptr) {
        vmaDestroyBuffer(allocator_, raw_buf, allocation_);
    } else if (device_ && raw_buf != VK_NULL_HANDLE) {
        device_.destroyBuffer(vk::Buffer{raw_buf});
    }
    allocation_ = nullptr;
    state_.vk_buffer = nullptr;
    state_.valid = 0u;
}

std::unique_ptr<CoreBuffer> CoreBuffer::Create(const Vulkan::Instance& instance,
                                               const BineGpuBufferConfig& config) {
    const vk::Device dev = instance.GetDevice();
    const VmaAllocator alloc = instance.GetAllocator();
    auto out = std::unique_ptr<CoreBuffer>(new CoreBuffer(dev, alloc));
    out->state_.cpu_addr = config.cpu_addr;
    out->state_.size_bytes = config.size_bytes;
    out->state_.alloc_bytes = config.size_bytes;
    out->state_.memory_type = config.memory_type;

    if (!dev || config.size_bytes == 0ull) {
        return out;
    }

    vk::BufferUsageFlags usage = config.usage_flags != 0u
                                     ? vk::BufferUsageFlags{config.usage_flags}
                                     : kDefaultAllFlags;
    if (!instance.SupportsBufferDeviceAddress()) {
        usage &= ~vk::BufferUsageFlagBits::eShaderDeviceAddress;
    }
    const bool needs_bda =
        (usage & vk::BufferUsageFlagBits::eShaderDeviceAddress) != vk::BufferUsageFlags{};

    vk::BufferCreateInfo buf_ci{};
    buf_ci.size = config.size_bytes;
    buf_ci.usage = usage;

    const std::array<uint32_t, 2> families = {instance.GetGraphicsQueueFamilyIndex(),
                                              instance.GetReadbackQueueFamilyIndex()};
    if (config.memory_type == BINE_GPU_MEM_SPARSE) {
        if (instance.GetReadbackQueue() && families[0] != families[1] &&
            families[1] != Vulkan::Instance::NoFamily) {
            buf_ci.sharingMode = vk::SharingMode::eConcurrent;
            buf_ci.queueFamilyIndexCount = static_cast<uint32_t>(families.size());
            buf_ci.pQueueFamilyIndices = families.data();
        } else {
            buf_ci.sharingMode = vk::SharingMode::eExclusive;
        }
        buf_ci.flags |=
            vk::BufferCreateFlagBits::eSparseResidency | vk::BufferCreateFlagBits::eSparseBinding;
        vk::ExternalMemoryBufferCreateInfo ext_ci{};
        if (config.external_handle_types != 0u) {
            ext_ci.handleTypes =
                vk::ExternalMemoryHandleTypeFlags{config.external_handle_types};
            buf_ci.pNext = &ext_ci;
        }
        const auto [res, created] = dev.createBuffer(buf_ci);
        if (res != vk::Result::eSuccess) {
            return out;
        }
        if (alloc != nullptr) {
            const vk::MemoryRequirements req = dev.getBufferMemoryRequirements(created);
            const VkPhysicalDeviceMemoryProperties* props = nullptr;
            vmaGetMemoryProperties(alloc, &props);
            bool has_vram = false;
            if (props != nullptr) {
                for (uint32_t i = 0; i < props->memoryTypeCount; ++i) {
                    if (((req.memoryTypeBits >> i) & 1u) != 0u &&
                        (props->memoryTypes[i].propertyFlags &
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u) {
                        has_vram = true;
                        break;
                    }
                }
            }
            if (!has_vram) {
                dev.destroyBuffer(created);
                return out;
            }
        }
        out->state_.vk_buffer = static_cast<BineGpuVkBuffer>(static_cast<VkBuffer>(created));
        out->state_.device_address = QueryBdaIfSupported(instance, created, needs_bda);
        out->state_.is_device_local = 1u;
        out->state_.valid = 1u;
    } else {
        buf_ci.sharingMode = vk::SharingMode::eExclusive;
        if (alloc == nullptr) {
            return out;
        }
        const VmaAllocationCreateInfo vma_ci = BuildVmaBufferAllocCI(config, needs_bda);
        const VkBufferCreateInfo raw_ci = static_cast<VkBufferCreateInfo>(buf_ci);
        VkBuffer raw_buf = VK_NULL_HANDLE;
        VmaAllocationInfo alloc_info{};
        const VkResult status = vmaCreateBuffer(alloc, &raw_ci, &vma_ci, &raw_buf,
                                                &out->allocation_, &alloc_info);
        if (status != VK_SUCCESS) {
            out->allocation_ = nullptr;
            return out;
        }
        out->state_.vk_buffer = static_cast<BineGpuVkBuffer>(raw_buf);
        out->state_.alloc_bytes = std::max<uint64_t>(config.size_bytes, alloc_info.size);
        out->state_.mapped_data = static_cast<uint8_t*>(alloc_info.pMappedData);
        out->state_.device_address =
            QueryBdaIfSupported(instance, vk::Buffer{raw_buf}, needs_bda);

        VkMemoryPropertyFlags mem_flags = 0u;
        vmaGetAllocationMemoryProperties(alloc, out->allocation_, &mem_flags);
        out->state_.is_coherent = (mem_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? 1u : 0u;
        out->state_.is_host_cached = (mem_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? 1u : 0u;
        out->state_.is_device_local = (mem_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? 1u : 0u;
        out->state_.valid = 1u;
    }

    if (out->Valid()) {
        const std::string label =
            (config.debug_name != nullptr && config.debug_name[0] != '\0')
                ? std::string{config.debug_name}
                : fmt::format("Buffer {:#x}:{:#x}", config.cpu_addr, config.size_bytes);
        (void)Vulkan::SetObjectNameRaw(
            dev, vk::ObjectType::eBuffer,
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(out->state_.vk_buffer)),
            label.c_str());
    }
    return out;
}

std::unique_ptr<CoreBuffer> CoreBuffer::CreateExternal(const Vulkan::Instance& instance,
                                                       const BineGpuExternalBufferConfig& config) {
    const vk::Device dev = instance.GetDevice();
    auto out = std::unique_ptr<CoreBuffer>(new CoreBuffer(dev, instance.GetAllocator()));
    out->state_.size_bytes = config.size_bytes;
    out->state_.alloc_bytes = config.size_bytes;
    out->state_.memory_type = BINE_GPU_MEM_HOST_CACHED;

    if (!dev || config.size_bytes == 0ull || config.memory == 0) {
        return out;
    }

    vk::ExternalMemoryBufferCreateInfo ext_ci{};
    ext_ci.handleTypes = vk::ExternalMemoryHandleTypeFlags{config.external_handle_types};

    vk::BufferUsageFlags usage =
        vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst |
        vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eUniformBuffer |
        vk::BufferUsageFlagBits::eUniformTexelBuffer |
        vk::BufferUsageFlagBits::eStorageTexelBuffer;
    const bool want_bda =
        config.enable_bda_and_geometry_usages != 0u && instance.SupportsBufferDeviceAddress();
    if (config.enable_bda_and_geometry_usages != 0u) {
        usage |= vk::BufferUsageFlagBits::eVertexBuffer | vk::BufferUsageFlagBits::eIndexBuffer |
                 vk::BufferUsageFlagBits::eIndirectBuffer;
        if (want_bda) {
            usage |= vk::BufferUsageFlagBits::eShaderDeviceAddress;
        }
    }

    vk::BufferCreateInfo buf_ci{};
    buf_ci.sharingMode = vk::SharingMode::eExclusive;
    buf_ci.size = config.size_bytes;
    buf_ci.usage = usage;
    if (config.external_handle_types != 0u) {
        buf_ci.pNext = &ext_ci;
    }

    const auto [res, created] = dev.createBuffer(buf_ci);
    if (res != vk::Result::eSuccess) {
        return out;
    }
    const vk::DeviceMemory vk_mem{static_cast<VkDeviceMemory>(config.memory)};
    if (dev.bindBufferMemory(created, vk_mem, 0ull) != vk::Result::eSuccess) {
        dev.destroyBuffer(created);
        return out;
    }

    out->state_.vk_buffer = static_cast<BineGpuVkBuffer>(static_cast<VkBuffer>(created));
    out->state_.device_address = QueryBdaIfSupported(instance, created, want_bda);
    out->state_.is_coherent = 1u;
    out->state_.is_host_cached = 1u;
    out->state_.valid = 1u;

    if (config.debug_name != nullptr && config.debug_name[0] != '\0') {
        (void)Vulkan::SetObjectNameRaw(
            dev, vk::ObjectType::eBuffer,
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(out->state_.vk_buffer)),
            config.debug_name);
    }
    return out;
}

void CoreBuffer::Flush(uint64_t offset, uint64_t size) noexcept {
    if (state_.mapped_data == nullptr) {
        return;
    }
    if (state_.is_coherent == 0u) {
        if (allocator_ != nullptr && allocation_ != nullptr) {
            vmaFlushAllocation(allocator_, allocation_, offset, size);
        }
    } else if (NeedsWriteCombineDrain(true, true, state_.is_host_cached != 0u)) {
        DrainHostWriteCombine();
    }
}

void CoreBuffer::Invalidate(uint64_t offset, uint64_t size) noexcept {
    if (state_.mapped_data != nullptr && state_.is_coherent == 0u && allocator_ != nullptr &&
        allocation_ != nullptr) {
        vmaInvalidateAllocation(allocator_, allocation_, offset, size);
    }
}

/* --- CoreStreamBuffer ------------------------------------------------------------------------- */

CoreStreamBuffer::CoreStreamBuffer(std::unique_ptr<CoreBuffer> backing, uint64_t atom_size,
                                   const BineGpuTickOps& tick_ops) noexcept
    : backing_{std::move(backing)},
      tick_ops_{tick_ops},
      atom_size_{std::max<uint64_t>(atom_size, 1ull)} {
    const uint64_t total = backing_->State().size_bytes;
    section_bytes_ = std::max<uint64_t>((total + kSections - 1ull) / kSections, 1ull);
    section_shift_ = std::has_single_bit(section_bytes_)
                         ? static_cast<uint8_t>(std::countr_zero(section_bytes_))
                         : static_cast<uint8_t>(0xFFu);
}

CoreStreamBuffer::~CoreStreamBuffer() = default;

std::unique_ptr<CoreStreamBuffer> CoreStreamBuffer::Create(const Vulkan::Instance& instance,
                                                           const BineGpuStreamBufferConfig& cfg) {
    BineGpuBufferConfig buf_cfg{};
    bine_gpu_buffer_config_init(&buf_cfg);
    buf_cfg.size_bytes = cfg.size_bytes;
    buf_cfg.memory_type = cfg.memory_type;
    const std::string label =
        fmt::format("StreamBuffer({}):{:#x}", MemoryTypeLabel(cfg.memory_type), cfg.size_bytes);
    buf_cfg.debug_name = label.c_str();

    auto backing = CoreBuffer::Create(instance, buf_cfg);
    if (!backing || !backing->Valid()) {
        return nullptr;
    }
    return std::unique_ptr<CoreStreamBuffer>(
        new CoreStreamBuffer(std::move(backing), instance.NonCoherentAtomSize(), cfg.tick_ops));
}

bool CoreStreamBuffer::PrepareLocked(uint64_t size, uint64_t alignment, bool allow_wait,
                                     uint64_t& out_wait_ns, uint32_t& out_waited,
                                     uint32_t& out_wrapped) {
    out_wait_ns = 0ull;
    out_waited = 0u;
    out_wrapped = 0u;

    const auto& st = backing_->State();
    if (st.is_coherent == 0u && st.mapped_data != nullptr) {
        alignment = (alignment != 0ull) ? std::lcm(atom_size_, alignment) : atom_size_;
        size = AlignValue(size, atom_size_);
    }
    if (size > st.size_bytes) {
        return false;
    }

    uint64_t start = AlignValue(cursor_, alignment);
    const bool need_wrap = (start + size) > st.size_bytes;
    if (need_wrap) {
        start = 0ull;
        out_wrapped = 1u;
    }

    const uint32_t win_lo = need_wrap ? 0u : claimed_;
    uint32_t win_hi = 0u;
    bool touched_sections = false;
    if (size != 0ull && win_lo < kSections &&
        (start + size) > (static_cast<uint64_t>(win_lo) * section_bytes_)) {
        touched_sections = true;
        win_hi = SectionOf(start + size - 1ull);
        for (uint32_t s = win_lo; s <= win_hi && s < kSections; ++s) {
            const uint64_t tick = section_ticks_[s];
            if (tick == 0ull ||
                (tick_ops_.is_completed != nullptr &&
                 tick_ops_.is_completed(tick_ops_.user_data, tick) != 0)) {
                continue;
            }
            if (!allow_wait) {
                return false;
            }
            if (tick_ops_.wait_tick != nullptr) {
                const auto t0 = std::chrono::steady_clock::now();
                tick_ops_.wait_tick(tick_ops_.user_data, tick);
                const auto t1 = std::chrono::steady_clock::now();
                out_wait_ns += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
                ++out_waited;
            }
        }
    }

    if (need_wrap) {
        claimed_ = 0u;
        ++lap_;
    }
    if (touched_sections) {
        claimed_ = std::max<uint32_t>(claimed_, std::min<uint32_t>(win_hi + 1u, kSections));
    }
    pending_offset_ = start;
    pending_size_ = size;
    return true;
}

void CoreStreamBuffer::AdvanceLocked() {
    const uint64_t now_tick =
        (tick_ops_.current_tick != nullptr) ? tick_ops_.current_tick(tick_ops_.user_data) : 1ull;
    last_tick_ = now_tick;
    if (pending_size_ != 0ull) {
        const uint32_t lo = SectionOf(pending_offset_);
        const uint32_t hi = SectionOf(pending_offset_ + pending_size_ - 1ull);
        for (uint32_t s = lo; s <= hi && s < kSections; ++s) {
            section_ticks_[s] = now_tick;
        }
    }
    cursor_ = pending_offset_ + pending_size_;
}

bool CoreStreamBuffer::Map(uint64_t size, uint64_t alignment, bool allow_wait,
                           BineGpuStreamMapResult& out_map) {
    uint64_t slot_off = 0ull;
    uint64_t slot_len = 0ull;
    uint64_t cur_lap = 0ull;
    uint64_t cur_tick = 0ull;
    uint64_t wait_ns = 0ull;
    uint32_t waited = 0u;
    uint32_t wrapped = 0u;
    {
        std::scoped_lock lk{mutex_};
        if (!PrepareLocked(size, alignment, allow_wait, wait_ns, waited, wrapped)) {
            return false;
        }
        slot_off = pending_offset_;
        slot_len = pending_size_;
        cur_lap = lap_;
        AdvanceLocked();
        cur_tick = last_tick_;
    }

#ifndef _WIN32
    if (PendingMapStack* stack = GetPendingMapStack()) {
        stack->push_back(PendingStreamMap{this, slot_off, slot_len});
    }
#else
    {
        std::scoped_lock lk{g_win_pending_mutex};
        g_win_pending_stack.push_back(PendingStreamMap{this, slot_off, slot_len});
    }
#endif

    uint8_t* base_ptr = backing_->State().mapped_data;
    out_map.mapped = (base_ptr != nullptr) ? (base_ptr + slot_off) : nullptr;
    out_map.offset = slot_off;
    out_map.lap = cur_lap;
    out_map.wait_ns = wait_ns;
    out_map.waited = waited;
    out_map.wrapped = wrapped;
    out_map.last_tick = cur_tick;
    return true;
}

void CoreStreamBuffer::Commit() noexcept {
#ifndef _WIN32
    PendingMapStack* stack = GetPendingMapStack();
    if (stack == nullptr) {
        return;
    }
    for (auto it = stack->rbegin(); it != stack->rend(); ++it) {
        if (it->owner != this) {
            continue;
        }
        const uint64_t off = it->offset;
        const uint64_t len = it->length;
        stack->erase(std::next(it).base());
        if (backing_->State().memory_type == BINE_GPU_MEM_HOST_CACHED) {
            backing_->Invalidate(off, len);
        } else {
            backing_->Flush(off, len);
        }
        return;
    }
#else
    uint64_t off = 0ull, len = 0ull;
    bool found = false;
    {
        std::scoped_lock lk{g_win_pending_mutex};
        for (auto it = g_win_pending_stack.rbegin(); it != g_win_pending_stack.rend(); ++it) {
            if (it->owner != this) {
                continue;
            }
            off = it->offset;
            len = it->length;
            g_win_pending_stack.erase(std::next(it).base());
            found = true;
            break;
        }
    }
    if (found) {
        if (backing_->State().memory_type == BINE_GPU_MEM_HOST_CACHED) {
            backing_->Invalidate(off, len);
        } else {
            backing_->Flush(off, len);
        }
    }
#endif
}

bool CoreStreamBuffer::Reserve(uint64_t size, uint64_t alignment, bool allow_wait,
                               BineGpuStreamMapResult& out_map) {
    std::scoped_lock lk{mutex_};
    uint64_t wait_ns = 0ull;
    uint32_t waited = 0u;
    uint32_t wrapped = 0u;
    if (!PrepareLocked(size, alignment, allow_wait, wait_ns, waited, wrapped)) {
        return false;
    }
    const uint64_t slot_off = pending_offset_;
    const uint64_t cur_lap = lap_;
    AdvanceLocked();

    uint8_t* base_ptr = backing_->State().mapped_data;
    out_map.mapped = (base_ptr != nullptr) ? (base_ptr + slot_off) : nullptr;
    out_map.offset = slot_off;
    out_map.lap = cur_lap;
    out_map.wait_ns = wait_ns;
    out_map.waited = waited;
    out_map.wrapped = wrapped;
    out_map.last_tick = last_tick_;
    return true;
}

bool CoreStreamBuffer::Touch(uint64_t offset, uint64_t size, uint64_t expected_lap,
                             uint64_t tick) noexcept {
    std::scoped_lock lk{mutex_};
    if (expected_lap != lap_ || size == 0ull || (offset + size) > cursor_) {
        return false;
    }
    const uint32_t lo = SectionOf(offset);
    const uint32_t hi = SectionOf(offset + size - 1ull);
    for (uint32_t s = lo; s <= hi && s < kSections; ++s) {
        section_ticks_[s] = std::max(section_ticks_[s], tick);
    }
    last_tick_ = std::max(last_tick_, tick);
    return true;
}

void CoreStreamBuffer::GetCursors(uint64_t* out_last_tick, uint64_t* out_lap) const noexcept {
    std::scoped_lock lk{mutex_};
    if (out_last_tick != nullptr) {
        *out_last_tick = last_tick_;
    }
    if (out_lap != nullptr) {
        *out_lap = lap_;
    }
}

void CoreStreamBuffer::Flush(uint64_t offset, uint64_t size) noexcept {
    if (backing_) {
        backing_->Flush(offset, size);
    }
}

void CoreStreamBuffer::Invalidate(uint64_t offset, uint64_t size) noexcept {
    if (backing_) {
        backing_->Invalidate(offset, size);
    }
}

} // namespace BineCore::Buffers
