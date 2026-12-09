// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "render/bindless.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <vector>

#include <tsl/robin_map.h>

#include "vulkan/instance.h"

namespace BineCore::Render::Bindless {

namespace {

constexpr u32 kBindlessSet = 1u;
constexpr u32 kBindlessSamplerBinding = 1u;
constexpr u32 kDefaultSamplerCapacity = 1024u;

constexpr std::array<u32, BINE_GPU_BINDLESS_IMAGE_KIND_COUNT> kImageBindings{
    0u,  2u,  3u,  4u,  5u,  6u,  7u,  8u,  9u,
    10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u,
};

constexpr std::array<u32, BINE_GPU_BINDLESS_IMAGE_KIND_COUNT> kDefaultImageCapacities{
    4096u, // Plain2D
    1024u, // Array2D
    512u,  // Depth2D
    256u,  // Depth2DArray
    1024u, // UInt2D
    512u,  // UInt2DArray
    1024u, // SInt2D
    512u,  // SInt2DArray
    256u,  // Float1D
    256u,  // Float1DArray
    256u,  // UInt1D
    128u,  // UInt1DArray
    256u,  // SInt1D
    128u,  // SInt1DArray
    512u,  // Float3D
    256u,  // UInt3D
    256u,  // SInt3D
};

BineGpuBindlessSharedState g_shared = {
    .struct_size = static_cast<uint32_t>(sizeof(BineGpuBindlessSharedState)),
    .abi_version = BINE_GPU_RENDER_ABI_VERSION,
    .available = 0u,
    .ready_tick_wanted = 1u,
    .layout = BineGpuVkDescriptorSetLayout{},
    .set = BineGpuVkDescriptorSet{},
    .release_epoch = 1ull,
    .table_reset_epoch = 1ull,
    .tick = 1ull,
    .gpu_tick = 0ull,
};

struct ViewSlots {
    std::array<std::vector<u64>, BINE_GPU_BINDLESS_IMAGE_KIND_COUNT> keys{};
};

struct State {
    const BineCore::Vulkan::Instance* instance = nullptr;
    vk::Device device{};
    vk::DescriptorSetLayout layout{};
    vk::DescriptorPool pool{};
    vk::DescriptorSet set{};
    vk::Sampler fallback_sampler{};
    BineGpuBindlessConfig config{};
    std::mutex mutex{};
    std::array<std::unique_ptr<IndexPool>, BINE_GPU_BINDLESS_IMAGE_KIND_COUNT> images{};
    std::unique_ptr<IndexPool> samplers{};
    tsl::robin_map<u64, ViewSlots> view_slots{};
    tsl::robin_map<u64, u32> external_view_ids{};
    u32 next_external_id = 0x80000000u;
    std::atomic<u64> recording_tick{0};
    u64 collected_gpu_tick = 0;
    bool ready = false;
};

std::shared_mutex g_state_mutex{};
std::unique_ptr<State> g_state{};

u64 HandleBits(vk::Sampler sampler) noexcept {
    u64 bits = 0;
    const VkSampler raw = static_cast<VkSampler>(sampler);
    std::memcpy(&bits, &raw, std::min(sizeof(bits), sizeof(raw)));
    return bits;
}

u64 HandleBits(vk::ImageView view) noexcept {
    u64 bits = 0;
    const VkImageView raw = static_cast<VkImageView>(view);
    std::memcpy(&bits, &raw, std::min(sizeof(bits), sizeof(raw)));
    return bits;
}

vk::ImageLayout NullImageLayout(u32 kind) noexcept {
    return (kind == BINE_GPU_BINDLESS_IMG_DEPTH_2D || kind == BINE_GPU_BINDLESS_IMG_DEPTH_2D_ARRAY)
               ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
               : vk::ImageLayout::eShaderReadOnlyOptimal;
}

void EmitStat(const State& s, BineGpuBindlessStatKind kind, u64 delta = 1ull) noexcept {
    if (s.config.on_stat_fn != nullptr) {
        try {
            s.config.on_stat_fn(s.config.user_data, static_cast<uint32_t>(kind), delta);
        } catch (...) {
        }
    }
}

void EmitMemoEpochBump(const State& s) noexcept {
    if (s.config.on_memo_epoch_bump_fn != nullptr) {
        try {
            s.config.on_memo_epoch_bump_fn(s.config.user_data);
        } catch (...) {
        }
    }
}

void BumpEpochs(const State& s, bool bump_table_reset) noexcept {
    std::atomic_ref<uint64_t>(g_shared.release_epoch).fetch_add(1ull, std::memory_order_release);
    if (bump_table_reset) {
        std::atomic_ref<uint64_t>(g_shared.table_reset_epoch)
            .fetch_add(1ull, std::memory_order_release);
    }
    EmitMemoEpochBump(s);
}

void NotePoolFull(const State& s, const char* what, u32 capacity) noexcept {
    EmitStat(s, BINE_GPU_BINDLESS_STAT_POOL_FULL, 1ull);
    static std::atomic<bool> told{false};
    if (!told.exchange(true, std::memory_order_relaxed)) {
        std::printf("V2 bindless: %s pool full (%u slots), the extra binds use slot 0\n", what,
                    capacity);
    }
}

void WriteImage(State& s, u32 kind, u32 index, vk::ImageView view, vk::ImageLayout layout) {
    vk::DescriptorImageInfo img_info{};
    img_info.imageView = view;
    img_info.imageLayout = layout;
    vk::WriteDescriptorSet desc_write{};
    desc_write.dstSet = s.set;
    desc_write.dstBinding = kImageBindings[kind];
    desc_write.dstArrayElement = index;
    desc_write.descriptorCount = 1;
    desc_write.descriptorType = vk::DescriptorType::eSampledImage;
    desc_write.pImageInfo = &img_info;
    s.device.updateDescriptorSets(desc_write, {});
}

void WriteSampler(State& s, u32 index, vk::Sampler sampler) {
    vk::DescriptorImageInfo img_info{};
    img_info.sampler = sampler;
    img_info.imageLayout = vk::ImageLayout::eUndefined;
    vk::WriteDescriptorSet desc_write{};
    desc_write.dstSet = s.set;
    desc_write.dstBinding = kBindlessSamplerBinding;
    desc_write.dstArrayElement = index;
    desc_write.descriptorCount = 1;
    desc_write.descriptorType = vk::DescriptorType::eSampler;
    desc_write.pImageInfo = &img_info;
    s.device.updateDescriptorSets(desc_write, {});
}

void Collect(State& s) {
    const u64 known =
        std::atomic_ref<const uint64_t>(g_shared.gpu_tick).load(std::memory_order_acquire);
    if (known == s.collected_gpu_tick) {
        return;
    }
    s.collected_gpu_tick = known;
    std::vector<u32> freed;
    for (u32 i = 0; i < BINE_GPU_BINDLESS_IMAGE_KIND_COUNT; ++i) {
        s.images[i]->Collect(known, &freed);
        for (const u32 index : freed) {
            WriteImage(s, i, index, VK_NULL_HANDLE, NullImageLayout(i));
        }
        freed.clear();
    }
    s.samplers->Collect(known, &freed);
    for (const u32 index : freed) {
        WriteSampler(s, index, s.fallback_sampler);
    }
}

u64 ImageKey(u64 view_id, vk::ImageLayout layout) noexcept {
    return (view_id << 32) | u64(static_cast<u32>(layout));
}

void NoteRetireCheck(const State& s, u64 tick, bool is_sampler) noexcept {
    const u64 gpu =
        std::atomic_ref<const uint64_t>(g_shared.gpu_tick).load(std::memory_order_relaxed);
    if (tick > gpu) {
        return;
    }
    EmitStat(s,
             is_sampler ? BINE_GPU_BINDLESS_STAT_STALE_RETIRE_SMP
                        : BINE_GPU_BINDLESS_STAT_STALE_RETIRE_IMG,
             1ull);
    const u64 recording = s.recording_tick.load(std::memory_order_relaxed);
    if (recording <= gpu) {
        return;
    }
    EmitStat(s, BINE_GPU_BINDLESS_STAT_STALE_RETIRE_LIVE, 1ull);
    static std::atomic<u32> told{0};
    if (told.fetch_add(1u, std::memory_order_relaxed) < 8u) {
        std::printf("Bindless tick check: %s slot retired at tick %llu <= GPU %llu while recording "
                    "%llu; it may be reused before the GPU passed the recording\n",
                    is_sampler ? "sampler" : "image", (unsigned long long)tick,
                    (unsigned long long)gpu, (unsigned long long)recording);
        std::fflush(stdout);
    }
}

u32 AcquireImageLocked(State& s, u32 kind, u64 view_id, vk::ImageView view, vk::ImageLayout layout,
                       bool* out_created) {
    Collect(s);
    bool new_slot = false;
    const u32 index = s.images[kind]->Acquire(ImageKey(view_id, layout), &new_slot);
    if (index == InvalidIndex) {
        NotePoolFull(s, "image", s.images[kind]->Capacity());
        return InvalidIndex;
    }
    if (!new_slot) {
        return index;
    }
    WriteImage(s, kind, index, view, layout);
    auto& keys = s.view_slots[view_id].keys[kind];
    if (out_created != nullptr) {
        *out_created = true;
        if (!keys.empty()) {
            EmitStat(s, BINE_GPU_BINDLESS_STAT_RELAYOUT, 1ull);
        }
    }
    keys.push_back(ImageKey(view_id, layout));
    return index;
}

bool ReleaseViewLocked(State& s, u64 view_id, bool clear_now) {
    const auto it = s.view_slots.find(view_id);
    if (it == s.view_slots.end()) {
        return false;
    }
    const u64 tick =
        std::atomic_ref<const uint64_t>(g_shared.tick).load(std::memory_order_relaxed);
    const bool check = s.config.tick_check_wanted != 0u;
    bool released = false;
    for (u32 i = 0; i < BINE_GPU_BINDLESS_IMAGE_KIND_COUNT; ++i) {
        for (const u64 key : it->second.keys[i]) {
            const u32 index = s.images[i]->ReleaseKey(key, tick);
            if (index != InvalidIndex) {
                released = true;
                if (check) {
                    NoteRetireCheck(s, tick, false);
                }
                if (clear_now) {
                    WriteImage(s, i, index, VK_NULL_HANDLE, NullImageLayout(i));
                }
            }
        }
    }
    s.view_slots.erase(it);
    return released;
}

} // namespace

bool Initialize(const BineCore::Vulkan::Instance& instance, const BineGpuBindlessConfig& cfg) {
    std::atomic_ref<uint32_t>(g_shared.ready_tick_wanted)
        .store(cfg.ready_tick_wanted != 0u ? 1u : 0u, std::memory_order_release);
    if (cfg.requested == 0u) {
        return false;
    }
    std::unique_lock state_lock{g_state_mutex};
    if (g_state != nullptr && g_state->ready) {
        return true;
    }
    if (!instance.SupportsBindless()) {
        std::printf("V2 bindless: the device lacks descriptor indexing or the array limits\n");
        return false;
    }
    auto created = std::make_unique<State>();
    created->instance = &instance;
    created->device = instance.GetDevice();
    created->config = cfg;
    created->config.struct_size = static_cast<uint32_t>(sizeof(created->config));
    created->config.abi_version = BINE_GPU_RENDER_ABI_VERSION;

    const vk::ShaderStageFlags stage_flags =
        cfg.shader_stage_flags != 0u
            ? vk::ShaderStageFlags{static_cast<VkShaderStageFlags>(cfg.shader_stage_flags)}
            : (vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment);

    std::array<u32, BINE_GPU_BINDLESS_IMAGE_KIND_COUNT> img_caps{};
    u32 img_cap_total = 0u;
    for (u32 i = 0; i < BINE_GPU_BINDLESS_IMAGE_KIND_COUNT; ++i) {
        img_caps[i] = cfg.image_capacities[i] != 0u ? cfg.image_capacities[i]
                                                    : kDefaultImageCapacities[i];
        img_cap_total += img_caps[i];
    }
    const u32 smp_cap =
        cfg.sampler_capacity != 0u ? cfg.sampler_capacity : kDefaultSamplerCapacity;

    std::array<vk::DescriptorSetLayoutBinding, BINE_GPU_BINDLESS_IMAGE_KIND_COUNT + 1> bindings{};
    std::array<vk::DescriptorBindingFlags, BINE_GPU_BINDLESS_IMAGE_KIND_COUNT + 1> binding_flags{};
    for (u32 i = 0; i < BINE_GPU_BINDLESS_IMAGE_KIND_COUNT; ++i) {
        bindings[i] = vk::DescriptorSetLayoutBinding{
            .binding = kImageBindings[i],
            .descriptorType = vk::DescriptorType::eSampledImage,
            .descriptorCount = img_caps[i],
            .stageFlags = stage_flags,
        };
        binding_flags[i] = vk::DescriptorBindingFlagBits::eUpdateAfterBind |
                           vk::DescriptorBindingFlagBits::ePartiallyBound;
    }
    bindings[BINE_GPU_BINDLESS_IMAGE_KIND_COUNT] = vk::DescriptorSetLayoutBinding{
        .binding = kBindlessSamplerBinding,
        .descriptorType = vk::DescriptorType::eSampler,
        .descriptorCount = smp_cap,
        .stageFlags = stage_flags,
    };
    binding_flags[BINE_GPU_BINDLESS_IMAGE_KIND_COUNT] =
        vk::DescriptorBindingFlagBits::eUpdateAfterBind |
        vk::DescriptorBindingFlagBits::ePartiallyBound;

    const vk::DescriptorSetLayoutBindingFlagsCreateInfo flags_ci{
        .bindingCount = static_cast<u32>(binding_flags.size()),
        .pBindingFlags = binding_flags.data(),
    };
    auto [layout_result, layout] = created->device.createDescriptorSetLayoutUnique({
        .pNext = &flags_ci,
        .flags = vk::DescriptorSetLayoutCreateFlagBits::eUpdateAfterBindPool,
        .bindingCount = static_cast<u32>(bindings.size()),
        .pBindings = bindings.data(),
    });
    if (layout_result != vk::Result::eSuccess) {
        std::printf("V2 bindless: set layout: %s\n", vk::to_string(layout_result).c_str());
        return false;
    }

    std::array<vk::DescriptorPoolSize, BINE_GPU_BINDLESS_IMAGE_KIND_COUNT + 1> sizes{};
    for (u32 i = 0; i < BINE_GPU_BINDLESS_IMAGE_KIND_COUNT; ++i) {
        sizes[i] = vk::DescriptorPoolSize{vk::DescriptorType::eSampledImage, img_caps[i]};
    }
    sizes[BINE_GPU_BINDLESS_IMAGE_KIND_COUNT] =
        vk::DescriptorPoolSize{vk::DescriptorType::eSampler, smp_cap};

    auto [pool_result, pool] = created->device.createDescriptorPoolUnique({
        .flags = vk::DescriptorPoolCreateFlagBits::eUpdateAfterBind,
        .maxSets = 1,
        .poolSizeCount = static_cast<u32>(sizes.size()),
        .pPoolSizes = sizes.data(),
    });
    if (pool_result != vk::Result::eSuccess) {
        std::printf("V2 bindless: pool: %s\n", vk::to_string(pool_result).c_str());
        return false;
    }

    const vk::DescriptorSetLayout set_layouts[1]{*layout};
    auto [set_result, sets] = created->device.allocateDescriptorSets({
        .descriptorPool = *pool,
        .descriptorSetCount = 1,
        .pSetLayouts = set_layouts,
    });
    if (set_result != vk::Result::eSuccess || sets.empty()) {
        std::printf("V2 bindless: set: %s\n", vk::to_string(set_result).c_str());
        return false;
    }

    vk::SamplerCreateInfo samp_info{};
    samp_info.magFilter = vk::Filter::eNearest;
    samp_info.minFilter = vk::Filter::eNearest;
    samp_info.mipmapMode = vk::SamplerMipmapMode::eNearest;
    samp_info.addressModeU = vk::SamplerAddressMode::eClampToEdge;
    samp_info.addressModeV = vk::SamplerAddressMode::eClampToEdge;
    samp_info.addressModeW = vk::SamplerAddressMode::eClampToEdge;
    samp_info.minLod = 0.0f;
    samp_info.maxLod = 0.0f;
    const auto [sampler_result, fallback] = created->device.createSampler(samp_info);
    if (sampler_result != vk::Result::eSuccess) {
        std::printf("V2 bindless: fallback sampler: %s\n", vk::to_string(sampler_result).c_str());
        return false;
    }

    created->layout = layout.release();
    created->pool = pool.release();
    created->set = sets.front();
    created->fallback_sampler = fallback;

    for (u32 i = 0; i < BINE_GPU_BINDLESS_IMAGE_KIND_COUNT; ++i) {
        created->images[i] = std::make_unique<IndexPool>(img_caps[i]);
        WriteImage(*created, i, 0, VK_NULL_HANDLE, NullImageLayout(i));
    }
    created->samplers = std::make_unique<IndexPool>(smp_cap);
    WriteSampler(*created, 0, fallback);
    created->ready = true;

    g_shared.layout =
        reinterpret_cast<BineGpuVkDescriptorSetLayout>(static_cast<VkDescriptorSetLayout>(created->layout));
    g_shared.set =
        reinterpret_cast<BineGpuVkDescriptorSet>(static_cast<VkDescriptorSet>(created->set));
    std::atomic_ref<uint64_t>(g_shared.tick).store(1ull, std::memory_order_relaxed);
    std::atomic_ref<uint64_t>(g_shared.gpu_tick).store(0ull, std::memory_order_relaxed);
    g_state = std::move(created);
    std::atomic_ref<uint32_t>(g_shared.available).store(1u, std::memory_order_release);

    std::printf("V2 bindless: images %u in %u arrays, samplers %u, set %u\n", img_cap_total,
                BINE_GPU_BINDLESS_IMAGE_KIND_COUNT, smp_cap, kBindlessSet);
    return true;
}

void Shutdown() noexcept {
    std::unique_lock state_lock{g_state_mutex};
    std::atomic_ref<uint32_t>(g_shared.available).store(0u, std::memory_order_release);
    g_shared.layout = BineGpuVkDescriptorSetLayout{};
    g_shared.set = BineGpuVkDescriptorSet{};
    if (!g_state) {
        return;
    }
    if (g_state->device) {
        if (g_state->fallback_sampler) {
            g_state->device.destroySampler(g_state->fallback_sampler);
        }
        if (g_state->pool) {
            g_state->device.destroyDescriptorPool(g_state->pool);
        }
        if (g_state->layout) {
            g_state->device.destroyDescriptorSetLayout(g_state->layout);
        }
    }
    g_state.reset();
}

const BineGpuBindlessSharedState* SharedState() noexcept {
    return &g_shared;
}

bool Available() noexcept {
    return std::atomic_ref<const uint32_t>(g_shared.available).load(std::memory_order_acquire) !=
           0u;
}

vk::DescriptorSetLayout Layout() noexcept {
    if (!Available()) {
        return vk::DescriptorSetLayout{};
    }
    return vk::DescriptorSetLayout{static_cast<VkDescriptorSetLayout>(g_shared.layout)};
}

vk::DescriptorSet Set() noexcept {
    if (!Available()) {
        return vk::DescriptorSet{};
    }
    return vk::DescriptorSet{static_cast<VkDescriptorSet>(g_shared.set)};
}

u32 AcquireImage(u32 kind, u64 view_id, vk::ImageView view, vk::ImageLayout layout,
                 bool* out_created) {
    if (out_created != nullptr) {
        *out_created = false;
    }
    if (kind >= BINE_GPU_BINDLESS_IMAGE_KIND_COUNT || !view || view_id == 0) {
        return InvalidIndex;
    }
    std::shared_lock state_lock{g_state_mutex};
    if (!Available() || !g_state) {
        return InvalidIndex;
    }
    State& s = *g_state;
    std::scoped_lock lock{s.mutex};
    return AcquireImageLocked(s, kind, view_id, view, layout, out_created);
}

u32 AcquireExternalImage(u32 kind, vk::ImageView view, vk::ImageLayout layout, bool* out_created) {
    if (out_created != nullptr) {
        *out_created = false;
    }
    if (kind >= BINE_GPU_BINDLESS_IMAGE_KIND_COUNT || !view) {
        return InvalidIndex;
    }
    std::shared_lock state_lock{g_state_mutex};
    if (!Available() || !g_state) {
        return InvalidIndex;
    }
    State& s = *g_state;
    std::scoped_lock lock{s.mutex};
    const u64 handle = HandleBits(view);
    auto [it, inserted] = s.external_view_ids.emplace(handle, 0u);
    if (inserted) {
        if (s.next_external_id < 0x80000000u) {
            s.next_external_id = 0x80000000u;
        }
        it.value() = s.next_external_id++;
    }
    return AcquireImageLocked(s, kind, it->second, view, layout, out_created);
}

u32 AcquireSampler(u64 key, vk::Sampler sampler) {
    if (!sampler || key == 0) {
        return InvalidIndex;
    }
    std::shared_lock state_lock{g_state_mutex};
    if (!Available() || !g_state) {
        return InvalidIndex;
    }
    State& s = *g_state;
    std::scoped_lock lock{s.mutex};
    Collect(s);
    bool created = false;
    const u32 index = s.samplers->Acquire(key, &created);
    if (index == InvalidIndex) {
        NotePoolFull(s, "sampler", s.samplers->Capacity());
        return InvalidIndex;
    }
    if (created) {
        WriteSampler(s, index, sampler);
    }
    return index;
}

bool ReleaseView(u64 view_id, bool v2_ready_cleared) {
    if (view_id == 0) {
        return false;
    }
    std::shared_lock state_lock{g_state_mutex};
    if (!Available() || !g_state) {
        return false;
    }
    State& s = *g_state;
    std::scoped_lock lock{s.mutex};
    const bool ready_tick_wanted = s.config.ready_tick_wanted != 0u;
    if (ReleaseViewLocked(s, view_id, !ready_tick_wanted)) {
        BumpEpochs(s, !v2_ready_cleared);
        return true;
    }
    return false;
}

bool ReleaseExternalView(vk::ImageView view) {
    if (!view) {
        return false;
    }
    std::shared_lock state_lock{g_state_mutex};
    if (!Available() || !g_state) {
        return false;
    }
    State& s = *g_state;
    std::scoped_lock lock{s.mutex};
    const auto it = s.external_view_ids.find(HandleBits(view));
    if (it == s.external_view_ids.end()) {
        return false;
    }
    const u32 view_id = it->second;
    s.external_view_ids.erase(it);
    const bool released = ReleaseViewLocked(s, view_id, true);
    if (released && s.config.ready_tick_wanted != 0u) {
        BumpEpochs(s, true);
    }
    return released;
}

bool ReleaseSampler(vk::Sampler sampler) {
    if (!sampler) {
        return false;
    }
    std::shared_lock state_lock{g_state_mutex};
    if (!Available() || !g_state) {
        return false;
    }
    State& s = *g_state;
    std::scoped_lock lock{s.mutex};
    const u64 tick =
        std::atomic_ref<const uint64_t>(g_shared.tick).load(std::memory_order_relaxed);
    const u32 index = s.samplers->ReleaseKey(HandleBits(sampler), tick);
    if (index != InvalidIndex) {
        if (s.config.tick_check_wanted != 0u) {
            NoteRetireCheck(s, tick, true);
        }
        BumpEpochs(s, true);
        WriteSampler(s, index, s.fallback_sampler);
        return true;
    }
    return false;
}

void NotifyTick(u64 tick) noexcept {
    auto ref = std::atomic_ref<uint64_t>(g_shared.tick);
    u64 known = ref.load(std::memory_order_relaxed);
    while (known < tick &&
           !ref.compare_exchange_weak(known, tick, std::memory_order_release,
                                      std::memory_order_relaxed)) {
    }
}

void NotifyGpuTick(u64 gpu_tick) noexcept {
    auto ref = std::atomic_ref<uint64_t>(g_shared.gpu_tick);
    u64 known = ref.load(std::memory_order_relaxed);
    while (known < gpu_tick &&
           !ref.compare_exchange_weak(known, gpu_tick, std::memory_order_release,
                                      std::memory_order_relaxed)) {
    }
}

void NoteRecordingTick(u64 recording_tick) noexcept {
    std::shared_lock state_lock{g_state_mutex};
    if (Available() && g_state != nullptr) {
        g_state->recording_tick.store(recording_tick, std::memory_order_relaxed);
    }
}

} // namespace BineCore::Render::Bindless
