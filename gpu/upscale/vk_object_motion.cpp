// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "upscale/vk_object_motion.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <tuple>

#include "shim/bb_env.h"
#include "upscale/upscale_vk_helpers.h"

namespace BineCore::Upscale {

namespace {

bool CreateVmaBdaBuffer(const Vulkan::Instance& instance, vk::DeviceSize size, bool host,
                        vk::Buffer& buffer, VmaAllocation& allocation, void** mapped,
                        u64& address) {
    const VkBufferCreateInfo buffer_ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    const VmaAllocationCreateInfo alloc_ci = [&] {
        VmaAllocationCreateInfo ci{};
        if (host) {
            ci.usage = VMA_MEMORY_USAGE_AUTO;
            ci.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            ci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                       VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        } else {
            ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        }
        return ci;
    }();
    VkBuffer raw{};
    VmaAllocationInfo info{};
    if (vmaCreateBuffer(instance.GetAllocator(), &buffer_ci, &alloc_ci, &raw, &allocation, &info) !=
        VK_SUCCESS) {
        return false;
    }
    buffer = raw;
    if (mapped) {
        *mapped = info.pMappedData;
    }
    vk::BufferDeviceAddressInfo bda_info{};
    bda_info.buffer = buffer;
    address = instance.GetDevice().getBufferAddress(bda_info);
    return address != 0;
}

struct ReplayAddresses {
    u32 magic = 0x524d4242; // "BBMR"
    u32 vendor = 0, device = 0, driver = 0;
    std::array<u8, VK_UUID_SIZE> cache_uuid{};
    u64 params_size = 0, positions_size = 0;
    u64 buffer[2]{}, memory[2]{};
};

ReplayAddresses ReplayIdentity(const Vulkan::Instance& instance, u64 params_size,
                               u64 positions_size) {
    const auto& p = instance.GetProperties();
    ReplayAddresses r{};
    r.vendor = p.vendorID;
    r.device = p.deviceID;
    r.driver = p.driverVersion;
    std::memcpy(r.cache_uuid.data(), p.pipelineCacheUUID.data(), VK_UUID_SIZE);
    r.params_size = params_size;
    r.positions_size = positions_size;
    return r;
}

u32 SelectMemoryType(const Vulkan::Instance& instance, u32 type_bits,
                     VkMemoryPropertyFlags required) {
    const auto& props = instance.GetMemoryProperties();
    for (u32 i = 0; i < props.memoryTypeCount; ++i) {
        const auto flags = static_cast<VkMemoryPropertyFlags>(props.memoryTypes[i].propertyFlags);
        if ((type_bits & (1u << i)) != 0u && (flags & required) == required) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool CreateReplayBuffer(const Vulkan::Instance& instance, vk::DeviceSize size, bool host,
                        vk::Buffer& buffer, VkDeviceMemory& memory, void** mapped, u64& address,
                        u64& buffer_address, u64& memory_address) {
    const VkDevice device = instance.GetDevice();
    const auto& vk_fn = VULKAN_HPP_DEFAULT_DISPATCHER;
    const VkMemoryPropertyFlags want =
        host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
             : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    for (int attempt = 0; attempt < 2; ++attempt) {
        const bool replay = attempt == 0 && buffer_address != 0 && memory_address != 0;
        if (attempt == 1) {
            if (!buffer_address || !memory_address) {
                break;
            }
            buffer_address = 0;
            memory_address = 0;
        }

        const VkBufferOpaqueCaptureAddressCreateInfo buf_replay{
            .sType = VK_STRUCTURE_TYPE_BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO,
            .pNext = nullptr,
            .opaqueCaptureAddress = buffer_address,
        };
        const VkBufferCreateInfo buf_ci{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = replay ? &buf_replay : nullptr,
            .flags = VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT,
            .size = size,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        };

        VkBuffer raw{};
        if (vk_fn.vkCreateBuffer(device, &buf_ci, nullptr, &raw) != VK_SUCCESS) {
            continue;
        }
        VkMemoryRequirements req{};
        vk_fn.vkGetBufferMemoryRequirements(device, raw, &req);
        const u32 type_idx = SelectMemoryType(instance, req.memoryTypeBits, want);
        if (type_idx == UINT32_MAX) {
            vk_fn.vkDestroyBuffer(device, raw, nullptr);
            return false;
        }

        const VkMemoryOpaqueCaptureAddressAllocateInfo mem_replay{
            .sType = VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO,
            .pNext = nullptr,
            .opaqueCaptureAddress = memory_address,
        };
        const VkMemoryAllocateFlagsInfo flags_info{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            .pNext = replay ? &mem_replay : nullptr,
            .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT |
                     VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT,
            .deviceMask = 0,
        };
        const VkMemoryAllocateInfo alloc_info{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &flags_info,
            .allocationSize = req.size,
            .memoryTypeIndex = type_idx,
        };

        VkDeviceMemory mem{};
        if (vk_fn.vkAllocateMemory(device, &alloc_info, nullptr, &mem) != VK_SUCCESS) {
            vk_fn.vkDestroyBuffer(device, raw, nullptr);
            continue;
        }
        void* ptr = nullptr;
        const bool mapped_ok =
            vk_fn.vkBindBufferMemory(device, raw, mem, 0) == VK_SUCCESS &&
            (!host || vk_fn.vkMapMemory(device, mem, 0, VK_WHOLE_SIZE, 0, &ptr) == VK_SUCCESS);
        if (!mapped_ok) {
            vk_fn.vkDestroyBuffer(device, raw, nullptr);
            vk_fn.vkFreeMemory(device, mem, nullptr);
            continue;
        }
        const VkBufferDeviceAddressInfo bda{
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .pNext = nullptr,
            .buffer = raw,
        };
        const VkDeviceMemoryOpaqueCaptureAddressInfo mem_addr_ci{
            .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO,
            .pNext = nullptr,
            .memory = mem,
        };

        buffer = raw;
        memory = mem;
        if (mapped) {
            *mapped = ptr;
        }
        address = vk_fn.vkGetBufferDeviceAddress(device, &bda);
        buffer_address = vk_fn.vkGetBufferOpaqueCaptureAddress(device, &bda);
        memory_address = vk_fn.vkGetDeviceMemoryOpaqueCaptureAddress(device, &mem_addr_ci);
        return address != 0;
    }
    return false;
}

Motion::Draw ToHistoryDraw(const BineObjectMotionDrawDesc& d) {
    Motion::Draw out{};
    out.shader = d.vs_hash;
    out.geometry = d.vertex_binding_hash;
    out.indices = d.index_address;
    out.topology = d.index_hash ^ (u64(d.index_type) << 56) ^ (u64(u32(d.vertex_offset)) << 24);
    out.instance_data = d.transform_hash ^ d.bone_hash;
    out.index_count = d.num_indices;
    out.instances = std::max(1u, d.num_instances);
    out.first_instance = d.first_instance;
    if (d.max_index >= d.min_index) {
        const s64 first = s64(d.min_index) + s64(d.vertex_offset);
        if (first >= 0) {
            out.vertices = {u32(first), d.max_index - d.min_index + 1u};
        }
    }
    return out;
}

Motion::Anchor ToAnchor(const BineObjectMotionDrawDesc& d) {
    if ((d.flags & BINE_OBJ_MOTION_DRAW_HAS_ANCHOR) == 0u) {
        return {};
    }
    return Motion::Anchor{d.anchor_x, d.anchor_y, d.anchor_z, true};
}

} // namespace

bool ObjectMotion::CreateBuffers(vk::DeviceSize params_size, vk::DeviceSize positions_size,
                                 void*& mapped, u64& params_address, u64& positions_address) {
    if (!instance.HasBufferAddressReplay() || replay_cache_path.empty()) {
        return CreateVmaBdaBuffer(instance, params_size, true, params_buffer, params_allocation,
                                  &mapped, params_address) &&
               CreateVmaBdaBuffer(instance, positions_size, false, positions_buffer,
                                  positions_allocation, nullptr, positions_address);
    }
    const ReplayAddresses identity = ReplayIdentity(instance, params_size, positions_size);
    ReplayAddresses saved{};
    if (std::FILE* file = std::fopen(replay_cache_path.c_str(), "rb")) {
        if (std::fread(&saved, sizeof(saved), 1, file) != 1) {
            saved = {};
        }
        std::fclose(file);
    }
    const bool usable = std::memcmp(&saved, &identity, offsetof(ReplayAddresses, buffer)) == 0;
    ReplayAddresses now = identity;
    if (usable) {
        std::memcpy(now.buffer, saved.buffer, sizeof(now.buffer));
        std::memcpy(now.memory, saved.memory, sizeof(now.memory));
    }
    if (!CreateReplayBuffer(instance, params_size, true, params_buffer, params_memory, &mapped,
                            params_address, now.buffer[0], now.memory[0]) ||
        !CreateReplayBuffer(instance, positions_size, false, positions_buffer, positions_memory,
                            nullptr, positions_address, now.buffer[1], now.memory[1])) {
        return false;
    }
    const bool same = usable && std::memcmp(now.buffer, saved.buffer, sizeof(now.buffer)) == 0 &&
                      std::memcmp(now.memory, saved.memory, sizeof(now.memory)) == 0;
    if (!same) {
        std::error_code ec;
        std::filesystem::create_directories(
            std::filesystem::path{replay_cache_path}.parent_path(), ec);
        if (std::FILE* file = std::fopen(replay_cache_path.c_str(), "wb")) {
            std::fwrite(&now, sizeof(now), 1, file);
            std::fclose(file);
        }
    }
    std::printf("Object motion: buffer addresses %s\n",
                same ? "as in the last session (motion shaders cached)"
                     : "new (motion shaders compiled this session, cached from the next)");
    return true;
}

ObjectMotion::ObjectMotion(const Vulkan::Instance& instance_, const SyncBridge& sync_,
                           const BineObjectMotionConfig& cfg, u64& out_params_bda,
                           u64& out_positions_bda)
    : instance{instance_},
      sync{sync_},
      frame_slots{std::max(1u, cfg.frame_slots)},
      params_per_frame{std::max(64u, cfg.params_per_frame)},
      table_entries_per_frame{std::max(256u, cfg.table_entries_per_frame)},
      positions_per_frame{[&] {
          if (cfg.vertices_per_frame != 0u) {
              return cfg.vertices_per_frame;
          }
          if (const char* env = bb_env("BB_MOTION_VERTICES_MI")) {
              return u32(std::clamp(std::strtoul(env, nullptr, 10), 1ul, 8ul)) << 20;
          }
          if (bine_env_int(instance_.GetEnvOps(), "BB_VRAM_TRIM", 1ll) != 0) {
              return instance_.GetTotalMemoryBudget() <= (u64{4} << 30) ? 1u << 20 : 2u << 20;
          }
          return instance_.GetTotalMemoryBudget() <= (u64{4} << 30) ? 1u << 20 : 4u << 20;
      }()},
      table_offset{u64(1u + frame_slots * params_per_frame) * 32ull},
      replay_cache_path{cfg.replay_cache_path ? cfg.replay_cache_path : ""},
      history{positions_per_frame},
      params_ticks(frame_slots, 0u) {
    out_params_bda = 0;
    out_positions_bda = 0;
    if (cfg.enabled == 0) {
        return;
    }
    const auto& features = instance.GetPhysicalDevice().getFeatures();
    if (!features.vertexPipelineStoresAndAtomics) {
        std::printf("Object motion: vertexPipelineStoresAndAtomics unsupported, off\n");
        return;
    }
    void* mapped = nullptr;
    u64 params_address = 0, positions_address = 0;
    if (!CreateBuffers(vk::DeviceSize(table_offset) +
                           vk::DeviceSize(frame_slots) * table_entries_per_frame * 4,
                       vk::DeviceSize(1 + 2 * positions_per_frame) * 16, mapped, params_address,
                       positions_address)) {
        std::printf("Object motion: buffer creation failed, off\n");
        return;
    }
    params_mapped = static_cast<u32*>(mapped);
    std::memset(params_mapped, 0, 32);
    out_params_bda = params_address;
    out_positions_bda = positions_address;
    enabled = true;
    std::printf("Object motion: on (%u vertices per frame)\n", positions_per_frame);
}

ObjectMotion::~ObjectMotion() {
    sync.Finish();
    const auto allocator = instance.GetAllocator();
    const VkDevice device = instance.GetDevice();
    for (const auto [buffer, allocation, memory] :
         {std::tuple{params_buffer, params_allocation, params_memory},
          std::tuple{positions_buffer, positions_allocation, positions_memory}}) {
        if (memory) {
            VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyBuffer(device, buffer, nullptr);
            VULKAN_HPP_DEFAULT_DISPATCHER.vkFreeMemory(device, memory, nullptr);
        } else if (buffer) {
            vmaDestroyBuffer(allocator, buffer, allocation);
        }
    }
}

void ObjectMotion::OnFrameStart(bool active, bool stats_enabled) {
    std::scoped_lock lock{mutex};
    if (!enabled || !active) {
        return;
    }
    if (stats_enabled && (frame % 600) == 0 && history.stats.draws) {
        const auto& s = history.stats;
        std::printf(
            "Object motion: %llu draws, %llu stored, %llu with history, %llu unmatched, "
            "%llu capacity skips, %llu invalid, %llu still, %llu jumped, instances by hash %llu "
            "known %llu new (600 frames); last frame %u/%u vertices\n",
            (unsigned long long)s.draws, (unsigned long long)s.stored, (unsigned long long)s.loaded,
            (unsigned long long)s.unmatched, (unsigned long long)s.exhausted,
            (unsigned long long)s.invalid, (unsigned long long)s.still,
            (unsigned long long)s.jumped, (unsigned long long)s.instances_known,
            (unsigned long long)s.instances_new, history.Used(), positions_per_frame);
        index_ranges.stats = {};
        history.stats = {};
    }
    history.NextFrame();
    ++frame;
    {
        static const char* trace = bb_env("BB_MOTION_TRACE");
        tracing = trace && std::remove(trace) == 0;
        if (tracing) {
            std::printf("Motion trace: frame %llu\n", (unsigned long long)frame);
        }
    }
    if (frame % Motion::IndexRangeCache::Unused == 0) {
        index_ranges.Trim(frame);
    }
    const u32 slot = u32(frame % frame_slots);
    if (params_ticks[slot]) {
        sync.Wait(params_ticks[slot]);
        params_ticks[slot] = 0;
    }
    params_used = 0;
    table_used = 0;
    for (auto& target : targets) {
        target.written = false;
    }
    sync.EndRendering();
    sync.Record([](vk::CommandBuffer cmd) {
        const vk::MemoryBarrier2 barrier{
            .srcStageMask = vk::PipelineStageFlagBits2::eVertexShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eVertexShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
        };
        cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
    });
}

void ObjectMotion::InvalidateHistory() {
    std::scoped_lock lock{mutex};
    history.NextFrame();
    history.NextFrame();
}

u32 ObjectMotion::PrepareDraw(const BineObjectMotionDrawDesc& draw, bool disabled_toggle) {
    std::scoped_lock lock{mutex};
    if (!enabled || disabled_toggle || params_used >= params_per_frame) {
        return 0;
    }
    const auto allocation = history.Prepare(ToHistoryDraw(draw), ToAnchor(draw));
    if (tracing) {
        std::printf("Motion trace:   -> store %u load %u vertices %u+%u\n", allocation.store,
                    allocation.load, allocation.first_vertex, allocation.vertices);
    }
    const u32 flags =
        (allocation.store ? kFlagStore : 0u) | (allocation.load ? kFlagLoad : 0u);
    if (!flags) {
        return 0;
    }
    const u32 slot = u32(frame % frame_slots);
    const u32 index = 1 + slot * params_per_frame + params_used++;
    u32* param = params_mapped + index * 8;
    param[0] = allocation.store;
    param[1] = allocation.load;
    param[2] = allocation.vertices;
    param[3] = flags;
    param[4] = allocation.first_vertex;
    param[5] = allocation.first_instance;
    param[6] = allocation.instances;
    param[7] = 0;
    params_ticks[slot] = sync.CurrentTick();
    return index;
}

u32 ObjectMotion::PrepareInstancedDraw(const BineObjectMotionDrawDesc& draw,
                                       std::span<const u64> hashes, bool static_world,
                                       bool disabled_toggle) {
    std::scoped_lock lock{mutex};
    if (!enabled || disabled_toggle || params_used >= params_per_frame ||
        hashes.size() > table_entries_per_frame - table_used) {
        return 0;
    }
    const auto allocation =
        history.PrepareInstanced(ToHistoryDraw(draw), hashes, static_world, instance_table);
    if (tracing) {
        std::printf(
            "Motion trace:   -> instanced store %u load %u vertices %u+%u instances %u (%s)\n",
            allocation.store, allocation.load, allocation.first_vertex, allocation.vertices,
            allocation.instances, static_world ? "static world" : "per-instance history");
    }
    const u32 flags =
        (allocation.store ? kFlagStore : 0u) | (allocation.load ? kFlagLoad : 0u);
    if (!flags) {
        return 0;
    }
    const u32 slot = u32(frame % frame_slots);
    const u32 table_base = slot * table_entries_per_frame + table_used;
    u32* table = params_mapped + table_offset / 4 + table_base;
    std::memcpy(table, instance_table.data(), instance_table.size() * sizeof(u32));
    table_used += u32(instance_table.size());
    const u32 index = 1 + slot * params_per_frame + params_used++;
    u32* param = params_mapped + index * 8;
    param[0] = allocation.store;
    param[1] = allocation.load;
    param[2] = allocation.vertices;
    param[3] = flags | kFlagInstanceTable;
    param[4] = allocation.first_vertex;
    param[5] = allocation.first_instance;
    param[6] = allocation.instances;
    param[7] = table_base;
    params_ticks[slot] = sync.CurrentTick();
    return index;
}

bool ObjectMotion::Moving(u64 vs_hash, u64 vertex_binding_hash, u32 num_indices, u32 first_instance,
                          u64 palette_hash, bool has_anchor, const float anchor_3[3]) {
    std::scoped_lock lock{mutex};
    if (!enabled) {
        return false;
    }
    Motion::History::GateKey key{
        .shader = vs_hash,
        .geometry = vertex_binding_hash,
        .indices = 0,
        .index_count = num_indices,
        .instances = 1,
        .first_instance = first_instance,
        .occurrence = 0,
    };
    Motion::Anchor anchor{};
    if (has_anchor && anchor_3 != nullptr) {
        anchor = {anchor_3[0], anchor_3[1], anchor_3[2], true};
    }
    return history.Moving(key, palette_hash, anchor);
}

const ObjectMotion::Target* ObjectMotion::Find(u32 width, u32 height) const noexcept {
    for (const auto& target : targets) {
        if (target.image && target.width == width && target.height == height) {
            return &target;
        }
    }
    return nullptr;
}

ObjectMotion::Target& ObjectMotion::GetTarget(u32 width, u32 height) {
    for (auto& target : targets) {
        if (target.image && target.width == width && target.height == height) {
            target.used_frame = frame;
            return target;
        }
    }
    Target* slot = nullptr;
    for (auto& target : targets) {
        if (!target.image) {
            slot = &target;
            break;
        }
        if (&target != read_target && (!slot || target.used_frame < slot->used_frame)) {
            slot = &target;
        }
    }
    if (slot->image) {
        struct OldTarget {
            OwnedVmaImage image;
            vk::UniqueImageView view;
        };
        auto old = std::make_shared<OldTarget>(
            OldTarget{std::move(slot->image), std::move(slot->view)});
        sync.DeferOperation([old = std::move(old)]() mutable { old.reset(); });
    }
    const auto device = instance.GetDevice();
    slot->image = UpscaleVk::MakeOwnedImage2D(
        device, instance.GetAllocator(), vk::Format::eR32G32Uint, width, height,
        vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled |
            vk::ImageUsageFlagBits::eTransferSrc);
    slot->view =
        UpscaleVk::CreateUniqueView2D(device, vk::Image(slot->image), vk::Format::eR32G32Uint);
    slot->width = width;
    slot->height = height;
    slot->written = false;
    slot->layout = vk::ImageLayout::eUndefined;
    slot->used_frame = frame;
    return *slot;
}

bool ObjectMotion::AcquireAttachment(u32 width, u32 height, BineObjectMotionTargetOut& out_target) {
    std::scoped_lock lock{mutex};
    if (!enabled || width == 0 || height == 0) {
        return false;
    }
    Target& target = GetTarget(width, height);
    bool is_clear = false;
    if (!target.written || target.layout != vk::ImageLayout::eColorAttachmentOptimal) {
        sync.EndRendering();
        sync.Record([img = vk::Image(target.image), prev = target.layout](vk::CommandBuffer cmd) {
            constexpr auto dst_stage = vk::PipelineStageFlagBits2::eColorAttachmentOutput;
            constexpr auto dst_access = vk::AccessFlagBits2::eColorAttachmentWrite |
                                        vk::AccessFlagBits2::eColorAttachmentRead;
            UpscaleVk::TransitColorFromAny(cmd, img, prev, vk::ImageLayout::eColorAttachmentOptimal,
                                           dst_stage, dst_access);
        });
        is_clear = !target.written;
        target.written = true;
        target.layout = vk::ImageLayout::eColorAttachmentOptimal;
    }
    bine_object_motion_target_out_init(&out_target);
    out_target.image =
        reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(vk::Image(target.image)));
    out_target.view = reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(*target.view));
    out_target.layout = static_cast<int32_t>(target.layout);
    out_target.is_clear = is_clear ? 1 : 0;
    out_target.width = target.width;
    out_target.height = target.height;
    return true;
}

void ObjectMotion::RestoreClear(u32 width, u32 height) {
    std::scoped_lock lock{mutex};
    if (Target* target = const_cast<Target*>(Find(width, height)); target != nullptr) {
        target->written = false;
    }
}

vk::ImageView ObjectMotion::PrepareRead(u32 width, u32 height, bool& out_valid) {
    std::scoped_lock lock{mutex};
    Target* target = const_cast<Target*>(Find(width, height));
    if (!target) {
        for (auto& candidate : targets) {
            if (candidate.image && (!target || candidate.used_frame > target->used_frame)) {
                target = &candidate;
            }
        }
    }
    if (!target) {
        target = &GetTarget(1, 1);
    }
    out_valid = target->written && width == target->width && height == target->height;
    sync.Record(
        [img = vk::Image(target->image), old_layout = target->layout](vk::CommandBuffer cmdbuf) {
            UpscaleVk::TransitColorFromAny(cmdbuf, img, old_layout, vk::ImageLayout::eGeneral,
                                           vk::PipelineStageFlagBits2::eComputeShader,
                                           vk::AccessFlagBits2::eShaderRead);
        });
    target->layout = vk::ImageLayout::eGeneral;
    read_target = target;
    return *target->view;
}

vk::Image ObjectMotion::Image(u32 width, u32 height) const noexcept {
    std::scoped_lock lock{mutex};
    const Target* t = Find(width, height);
    return (t && t->written) ? vk::Image(t->image) : vk::Image{};
}

} // namespace BineCore::Upscale
