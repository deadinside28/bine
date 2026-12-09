// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "textures/host_image.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>

#include <vk_mem_alloc.h>

#include "common/thread.h"
#include "memory/coherence.h"

namespace BineCore::Textures {

namespace {

std::mutex g_policy_mutex;
BineGpuImagePolicyConfig g_policy = [] {
    BineGpuImagePolicyConfig p{};
    bine_gpu_image_policy_config_init(&p);
    return p;
}();

/* --- Recycled VMA Image Pool ------------------------------------------------------------------ */

struct RecycledImageEntry {
    uint64_t bytes{0};
    vk::Image image{};
    VmaAllocation allocation{nullptr};
    VmaAllocator allocator{nullptr};
    uint32_t view_format_count{0};
    std::array<uint32_t, BINE_GPU_MAX_VIEW_FORMATS> view_formats{};
    vk::ImageCreateInfo create_info{};
    std::chrono::steady_clock::time_point retired_at{};
};

std::mutex g_recycle_mutex;
std::vector<RecycledImageEntry> g_recycled_pool;
uint64_t g_recycled_bytes = 0ull;

[[nodiscard]] bool CreateInfosMatch(const vk::ImageCreateInfo& a,
                                    std::span<const uint32_t> a_views,
                                    const vk::ImageCreateInfo& b,
                                    std::span<const uint32_t> b_views) noexcept {
    if (a.pNext != nullptr || b.pNext != nullptr || !std::ranges::equal(a_views, b_views)) {
        return false;
    }
    return std::tie(a.flags, a.imageType, a.format, a.extent, a.mipLevels, a.arrayLayers,
                    a.samples, a.tiling, a.usage, a.sharingMode) ==
           std::tie(b.flags, b.imageType, b.format, b.extent, b.mipLevels, b.arrayLayers,
                    b.samples, b.tiling, b.usage, b.sharingMode);
}

void EvictRecycledLocked(uint64_t keep_bytes, std::chrono::seconds max_age) {
    const auto now = std::chrono::steady_clock::now();
    std::size_t evict_count = 0u;
    uint64_t remaining = g_recycled_bytes;
    while (evict_count < g_recycled_pool.size() &&
           (remaining > keep_bytes || (now - g_recycled_pool[evict_count].retired_at) > max_age)) {
        remaining -= g_recycled_pool[evict_count].bytes;
        ++evict_count;
    }
    for (std::size_t i = 0u; i < evict_count; ++i) {
        vmaDestroyImage(g_recycled_pool[i].allocator,
                        static_cast<VkImage>(g_recycled_pool[i].image),
                        g_recycled_pool[i].allocation);
    }
    g_recycled_pool.erase(g_recycled_pool.begin(),
                          g_recycled_pool.begin() + static_cast<std::ptrdiff_t>(evict_count));
    g_recycled_bytes = remaining;
}

[[nodiscard]] VmaAllocationCreateFlags ComputeImageVmaFlags(vk::Device device,
                                                            const vk::ImageCreateInfo& ci,
                                                            uint64_t dedicated_cutoff) {
    VmaAllocationCreateFlags flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
    if (device && dedicated_cutoff != 0ull) {
        vk::DeviceImageMemoryRequirements req{};
        req.pCreateInfo = &ci;
        if (device.getImageMemoryRequirements(req).memoryRequirements.size >= dedicated_cutoff) {
            flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
        }
    }
    return flags;
}

/* --- Background ImageSpares Engine ------------------------------------------------------------ */

struct ImageShape {
    uint32_t flags, type, format, width, height, depth, mips, layers, samples, tiling, usage,
        layout;
    bool operator==(const ImageShape&) const noexcept = default;
};

struct ImageShapeHash {
    std::size_t operator()(const ImageShape& s) const noexcept {
        uint64_t h = 0xcbf29ce484222325ull;
        const auto* bytes = reinterpret_cast<const uint8_t*>(&s);
        for (std::size_t i = 0u; i < sizeof(s); ++i) {
            h = (h ^ bytes[i]) * 0x100000001b3ull;
        }
        return static_cast<std::size_t>(h);
    }
};

[[nodiscard]] bool ShapeFromCI(const vk::ImageCreateInfo& ci, ImageShape& out) noexcept {
    if (ci.pNext != nullptr || ci.sharingMode != vk::SharingMode::eExclusive ||
        ci.queueFamilyIndexCount != 0u) {
        return false;
    }
    out = ImageShape{
        static_cast<uint32_t>(static_cast<VkImageCreateFlags>(ci.flags)),
        static_cast<uint32_t>(ci.imageType),
        static_cast<uint32_t>(ci.format),
        ci.extent.width,
        ci.extent.height,
        ci.extent.depth,
        ci.mipLevels,
        ci.arrayLayers,
        static_cast<uint32_t>(ci.samples),
        static_cast<uint32_t>(ci.tiling),
        static_cast<uint32_t>(static_cast<VkImageUsageFlags>(ci.usage)),
        static_cast<uint32_t>(ci.initialLayout),
    };
    return true;
}

[[nodiscard]] vk::ImageCreateInfo ShapeToCI(const ImageShape& s) noexcept {
    vk::ImageCreateInfo ci{};
    ci.flags = vk::ImageCreateFlags{s.flags};
    ci.imageType = static_cast<vk::ImageType>(s.type);
    ci.format = static_cast<vk::Format>(s.format);
    ci.extent = vk::Extent3D{s.width, s.height, s.depth};
    ci.mipLevels = s.mips;
    ci.arrayLayers = s.layers;
    ci.samples = static_cast<vk::SampleCountFlagBits>(s.samples);
    ci.tiling = static_cast<vk::ImageTiling>(s.tiling);
    ci.usage = vk::ImageUsageFlags{s.usage};
    ci.sharingMode = vk::SharingMode::eExclusive;
    ci.initialLayout = static_cast<vk::ImageLayout>(s.layout);
    return ci;
}

struct SpareItem {
    vk::Image image{};
    VmaAllocation allocation{nullptr};
    uint64_t bytes{0};
};

struct SpareEntry {
    std::vector<SpareItem> items;
    uint64_t size{0};
    uint32_t made{0};
    uint32_t taken{0};
    uint32_t saved{0};
    std::chrono::steady_clock::time_point last_fail{};
};

[[nodiscard]] uint32_t WantedSpares(const SpareEntry& e) noexcept {
    const uint32_t demand = std::max(e.made + e.taken, e.saved / 2u);
    return demand >= 32u ? 4u : (demand >= 8u ? 2u : (demand >= 2u ? 1u : 0u));
}

struct SparesRuntime {
    std::mutex mutex;
    std::condition_variable cv;
    std::thread worker;
    bool stop{false};
    bool dirty{false};
    bool changed{false};
    vk::Device device{};
    VmaAllocator allocator{nullptr};
    uint64_t cap{0};
    uint64_t limit{0};
    uint64_t total_bytes{0};
    std::unordered_map<ImageShape, SpareEntry, ImageShapeHash> shapes;
    std::filesystem::path cache_file;
    std::chrono::steady_clock::time_point saved_at{};
};

std::mutex g_spares_lifecycle_mutex;
std::unique_ptr<SparesRuntime> g_spares;

void LoadShapeFile(SparesRuntime& rt, const std::filesystem::path& path, bool is_seed) {
    if (path.empty()) {
        return;
    }
    FILE* f = std::fopen(path.string().c_str(), "r");
    if (f == nullptr) {
        return;
    }
    ImageShape sh{};
    unsigned long long sz = 0ull;
    uint32_t demand = 0u;
    while (std::fscanf(f, "%u %u %u %u %u %u %u %u %u %u %u %u %llu %u", &sh.flags, &sh.type,
                       &sh.format, &sh.width, &sh.height, &sh.depth, &sh.mips, &sh.layers,
                       &sh.samples, &sh.tiling, &sh.usage, &sh.layout, &sz, &demand) == 14) {
        if (is_seed && rt.shapes.contains(sh)) {
            continue;
        }
        auto& entry = rt.shapes[sh];
        entry.size = sz;
        entry.saved = demand;
    }
    std::fclose(f);
}

void SaveShapeFileLocked(SparesRuntime& rt) {
    if (rt.cache_file.empty()) {
        return;
    }
    std::error_code ec;
    if (rt.cache_file.has_parent_path()) {
        std::filesystem::create_directories(rt.cache_file.parent_path(), ec);
    }
    const std::string tmp_path = rt.cache_file.string() + ".tmp";
    FILE* f = std::fopen(tmp_path.c_str(), "w");
    if (f == nullptr) {
        return;
    }
    for (const auto& [sh, e] : rt.shapes) {
        const uint32_t demand = std::min<uint32_t>(e.made + e.taken + e.saved / 2u, 1u << 20);
        if (demand >= 2u && e.size != 0ull) {
            std::fprintf(f, "%u %u %u %u %u %u %u %u %u %u %u %u %llu %u\n", sh.flags, sh.type,
                         sh.format, sh.width, sh.height, sh.depth, sh.mips, sh.layers, sh.samples,
                         sh.tiling, sh.usage, sh.layout, static_cast<unsigned long long>(e.size),
                         demand);
        }
    }
    std::fclose(f);
    std::filesystem::rename(tmp_path, rt.cache_file, ec);
    rt.changed = false;
    rt.saved_at = std::chrono::steady_clock::now();
}

const ImageShape* NextShapeLocked(SparesRuntime& rt) {
    const auto now = std::chrono::steady_clock::now();
    const ImageShape* best = nullptr;
    uint32_t best_gap = 0u;
    for (const auto& [sh, e] : rt.shapes) {
        const uint32_t want = WantedSpares(e);
        if (e.items.size() >= want || (now - e.last_fail) < std::chrono::seconds{5}) {
            continue;
        }
        if (e.size != 0ull && (rt.total_bytes + e.size > rt.limit || e.size > rt.cap / 4ull)) {
            continue;
        }
        const uint32_t gap = want - static_cast<uint32_t>(e.items.size());
        if (best == nullptr || gap > best_gap) {
            best = &sh;
            best_gap = gap;
        }
    }
    return best;
}

void SparesWorkerMain(SparesRuntime* rt) {
    Common::SetCurrentThreadName("BineImageSpares");
    Common::SetCurrentThreadPriority(Common::ThreadPriority::Low);
    std::unique_lock lk{rt->mutex};
    while (!rt->stop) {
        const ImageShape* next = NextShapeLocked(*rt);
        if (next == nullptr) {
            if (rt->changed &&
                (std::chrono::steady_clock::now() - rt->saved_at) > std::chrono::seconds{30}) {
                SaveShapeFileLocked(*rt);
            }
            rt->dirty = false;
            rt->cv.wait_for(lk, std::chrono::seconds{5},
                            [&] { return rt->stop || rt->dirty; });
            continue;
        }
        const ImageShape shape = *next;
        const vk::ImageCreateInfo ci = ShapeToCI(shape);
        const BineGpuImagePolicyConfig pol = GetImagePolicy();
        lk.unlock();

        SpareItem item{};
        VkImage raw_img = VK_NULL_HANDLE;
        bool ok =
            (static_cast<VkResult>(
                 rt->device.createImage(&ci, nullptr, reinterpret_cast<vk::Image*>(&raw_img))) ==
             VK_SUCCESS);
        VmaAllocationInfo vma_info{};
        if (ok) {
            VmaAllocationCreateInfo aci{};
            aci.flags = ComputeImageVmaFlags(rt->device, ci, pol.vma_dedicated_bytes);
            aci.usage = VMA_MEMORY_USAGE_GPU_ONLY;
            ok = (vmaAllocateMemoryForImage(rt->allocator, raw_img, &aci, &item.allocation,
                                            &vma_info) == VK_SUCCESS);
            if (!ok) {
                rt->device.destroyImage(vk::Image{raw_img});
            }
        }
        if (ok && vmaBindImageMemory(rt->allocator, item.allocation, raw_img) != VK_SUCCESS) {
            vmaDestroyImage(rt->allocator, raw_img, item.allocation);
            ok = false;
        }

        lk.lock();
        auto& entry = rt->shapes[shape];
        if (!ok) {
            entry.last_fail = std::chrono::steady_clock::now();
            continue;
        }
        item.image = vk::Image{raw_img};
        item.bytes = vma_info.size;
        entry.size = vma_info.size;
        if (rt->stop || (rt->total_bytes + item.bytes) > rt->limit) {
            vmaDestroyImage(rt->allocator, raw_img, item.allocation);
            continue;
        }
        rt->total_bytes += item.bytes;
        entry.items.push_back(item);
    }
}

bool TryTakeSpare(VmaAllocator allocator, const vk::ImageCreateInfo& ci, vk::Image& out_img,
                  VmaAllocation& out_alloc, uint64_t& out_bytes) {
    ImageShape sh{};
    if (!ShapeFromCI(ci, sh)) {
        return false;
    }
    std::scoped_lock life_lk{g_spares_lifecycle_mutex};
    if (!g_spares) {
        return false;
    }
    std::unique_lock lk{g_spares->mutex};
    if (g_spares->allocator != allocator) {
        return false;
    }
    const auto it = g_spares->shapes.find(sh);
    if (it == g_spares->shapes.end() || it->second.items.empty()) {
        return false;
    }
    const SpareItem taken = it->second.items.back();
    it->second.items.pop_back();
    ++it->second.taken;
    g_spares->total_bytes -= taken.bytes;
    g_spares->dirty = true;
    g_spares->changed = true;
    lk.unlock();
    g_spares->cv.notify_one();

    out_img = taken.image;
    out_alloc = taken.allocation;
    out_bytes = taken.bytes;
    return true;
}

void NoteSpareMade(const vk::ImageCreateInfo& ci, uint64_t bytes) {
    ImageShape sh{};
    if (!ShapeFromCI(ci, sh)) {
        return;
    }
    std::scoped_lock life_lk{g_spares_lifecycle_mutex};
    if (!g_spares) {
        return;
    }
    bool wake = false;
    {
        std::scoped_lock lk{g_spares->mutex};
        auto& entry = g_spares->shapes[sh];
        entry.size = bytes;
        ++entry.made;
        g_spares->changed = true;
        if (entry.items.size() < WantedSpares(entry)) {
            g_spares->dirty = true;
            wake = true;
        }
    }
    if (wake) {
        g_spares->cv.notify_one();
    }
}

} // namespace

/* --- Policy & Pool Entrypoints ---------------------------------------------------------------- */

void SetImagePolicy(const BineGpuImagePolicyConfig& policy) noexcept {
    std::scoped_lock lk{g_policy_mutex};
    g_policy = policy;
}

BineGpuImagePolicyConfig GetImagePolicy() noexcept {
    std::scoped_lock lk{g_policy_mutex};
    return g_policy;
}

void TrimRecycledImages(uint64_t keep_bytes) {
    const BineGpuImagePolicyConfig pol = GetImagePolicy();
    std::scoped_lock lk{g_recycle_mutex};
    EvictRecycledLocked(keep_bytes, std::chrono::seconds{pol.recycle_max_age_seconds});
}

int32_t StartImageSpares(vk::Device device, VmaAllocator allocator,
                         const BineGpuImageSparesConfig& config) {
    bool want_enable = false;
    if (config.enabled < 0) {
#ifdef _WIN32
        want_enable = true;
#else
        want_enable = false;
#endif
    } else {
        want_enable = (config.enabled != 0);
    }
    if (!want_enable) {
        return static_cast<int32_t>(VK_SUCCESS);
    }

    std::scoped_lock life_lk{g_spares_lifecycle_mutex};
    if (g_spares) {
        return static_cast<int32_t>(VK_SUCCESS);
    }

    const uint64_t cap = (config.spares_cap_bytes != 0ull)
                             ? config.spares_cap_bytes
                             : std::min<uint64_t>(config.budget_bytes / 32ull, 128ull << 20);
    if (cap == 0ull || !device || allocator == nullptr) {
        return static_cast<int32_t>(VK_SUCCESS);
    }

    auto rt = std::make_unique<SparesRuntime>();
    rt->device = device;
    rt->allocator = allocator;
    rt->cap = cap;
    rt->limit = cap;
    rt->saved_at = std::chrono::steady_clock::now();
    if (config.shapes_cache_file != nullptr && config.shapes_cache_file[0] != '\0') {
        rt->cache_file = config.shapes_cache_file;
        LoadShapeFile(*rt, rt->cache_file, false);
    }
    if (config.shapes_seed_file != nullptr && config.shapes_seed_file[0] != '\0') {
        LoadShapeFile(*rt, std::filesystem::path{config.shapes_seed_file}, true);
    }
    SparesRuntime* raw = rt.get();
    rt->worker = std::thread{&SparesWorkerMain, raw};
    g_spares = std::move(rt);
    return static_cast<int32_t>(VK_SUCCESS);
}

void StopImageSpares() {
    std::unique_ptr<SparesRuntime> rt;
    {
        std::scoped_lock life_lk{g_spares_lifecycle_mutex};
        rt = std::move(g_spares);
    }
    if (!rt) {
        return;
    }
    {
        std::scoped_lock lk{rt->mutex};
        rt->stop = true;
    }
    rt->cv.notify_all();
    if (rt->worker.joinable()) {
        rt->worker.join();
    }
    std::scoped_lock lk{rt->mutex};
    SaveShapeFileLocked(*rt);
    for (auto& [unused, entry] : rt->shapes) {
        for (const auto& item : entry.items) {
            vmaDestroyImage(rt->allocator, static_cast<VkImage>(item.image), item.allocation);
        }
        entry.items.clear();
    }
    rt->total_bytes = 0ull;
}

void TrimImageSpares(uint64_t keep_bytes) {
    std::scoped_lock life_lk{g_spares_lifecycle_mutex};
    if (!g_spares) {
        return;
    }
    std::scoped_lock lk{g_spares->mutex};
    g_spares->limit = std::min(g_spares->cap, keep_bytes);
    for (auto& [unused, entry] : g_spares->shapes) {
        while (!entry.items.empty() && g_spares->total_bytes > g_spares->limit) {
            const SpareItem victim = entry.items.back();
            entry.items.pop_back();
            vmaDestroyImage(g_spares->allocator, static_cast<VkImage>(victim.image),
                            victim.allocation);
            g_spares->total_bytes -= victim.bytes;
        }
    }
}

/* --- Image Setup Planner ---------------------------------------------------------------------- */

void ComputeImageSetup(const BineGpuImageSetupQuery& query,
                       BineGpuImageSetupResult& out_result) noexcept {
    bine_gpu_image_setup_result_init(&out_result);

    vk::ImageUsageFlags usage = vk::ImageUsageFlagBits::eTransferSrc |
                                vk::ImageUsageFlagBits::eTransferDst |
                                vk::ImageUsageFlagBits::eSampled;
    if (query.is_depth != 0u) {
        usage |= vk::ImageUsageFlagBits::eDepthStencilAttachment;
    } else if (query.is_block != 0u) {
        usage |= vk::ImageUsageFlagBits::eStorage;
    } else {
        usage |= vk::ImageUsageFlagBits::eColorAttachment;
        if (query.dcc_rt == 0u) {
            usage |= vk::ImageUsageFlagBits::eStorage;
            if (query.feedback_loop_supported != 0u) {
                usage |= vk::ImageUsageFlagBits::eAttachmentFeedbackLoopEXT;
            }
        }
    }
    out_result.usage_flags = static_cast<uint32_t>(static_cast<VkImageUsageFlags>(usage));

    vk::ImageCreateFlags cflags{};
    if (query.is_block != 0u && query.block_texel_view_supported != 0u) {
        cflags |= vk::ImageCreateFlagBits::eBlockTexelViewCompatible;
    }
    if (query.is_volume != 0u) {
        cflags |= vk::ImageCreateFlagBits::e2DArrayCompatible;
        if (query.view_2d_of_3d_supported != 0u) {
            cflags |= vk::ImageCreateFlagBits::e2DViewCompatibleEXT;
        }
    }
    if (query.is_depth != 0u || query.is_block != 0u || query.dcc_rt == 0u) {
        cflags |= vk::ImageCreateFlagBits::eExtendedUsage | vk::ImageCreateFlagBits::eMutableFormat;
        out_result.create_flags = static_cast<uint32_t>(static_cast<VkImageCreateFlags>(cflags));
        return;
    }

    const auto fmt = static_cast<vk::Format>(query.resolved_format);
    if (fmt == vk::Format::eR8G8B8A8Srgb || fmt == vk::Format::eR8G8B8A8Unorm) {
        cflags |= vk::ImageCreateFlagBits::eMutableFormat;
        out_result.view_format_count = 2u;
        out_result.view_formats[0] = static_cast<uint32_t>(vk::Format::eR8G8B8A8Unorm);
        out_result.view_formats[1] = static_cast<uint32_t>(vk::Format::eR8G8B8A8Srgb);
    } else if (fmt == vk::Format::eB8G8R8A8Srgb || fmt == vk::Format::eB8G8R8A8Unorm) {
        cflags |= vk::ImageCreateFlagBits::eMutableFormat;
        out_result.view_format_count = 2u;
        out_result.view_formats[0] = static_cast<uint32_t>(vk::Format::eB8G8R8A8Unorm);
        out_result.view_formats[1] = static_cast<uint32_t>(vk::Format::eB8G8R8A8Srgb);
    }
    out_result.create_flags = static_cast<uint32_t>(static_cast<VkImageCreateFlags>(cflags));
}

/* --- CoreHostImage ---------------------------------------------------------------------------- */

CoreHostImage::CoreHostImage(vk::Device device, VmaAllocator allocator) noexcept
    : device_{device}, allocator_{allocator} {
    bine_gpu_host_image_state_init(&state_);
}

CoreHostImage::~CoreHostImage() {
    const vk::Image img{static_cast<VkImage>(state_.vk_image)};
    if (!img) {
        return;
    }
    const BineGpuImagePolicyConfig pol = GetImagePolicy();
    if (recyclable_ && pol.recycle_limit_bytes != 0ull &&
        state_.size_bytes <= pol.recycle_limit_bytes && allocator_ != nullptr) {
        std::scoped_lock lk{g_recycle_mutex};
        RecycledImageEntry entry{};
        entry.bytes = state_.size_bytes;
        entry.image = img;
        entry.allocation = allocation_;
        entry.allocator = allocator_;
        entry.view_format_count = state_.view_format_count;
        for (uint32_t i = 0u; i < BINE_GPU_MAX_VIEW_FORMATS; ++i) {
            entry.view_formats[i] = state_.view_formats[i];
        }
        entry.create_info = create_info_;
        entry.retired_at = std::chrono::steady_clock::now();
        g_recycled_pool.push_back(entry);
        g_recycled_bytes += state_.size_bytes;
        EvictRecycledLocked(pol.recycle_limit_bytes,
                            std::chrono::seconds{pol.recycle_max_age_seconds});
        state_.vk_image = nullptr;
        allocation_ = nullptr;
        return;
    }
    if (allocator_ != nullptr) {
        vmaDestroyImage(allocator_, static_cast<VkImage>(img), allocation_);
    } else if (device_) {
        device_.destroyImage(img);
    }
    state_.vk_image = nullptr;
    allocation_ = nullptr;
}

std::unique_ptr<CoreHostImage> CoreHostImage::Create(const Vulkan::Instance* instance,
                                                     const BineGpuHostImageConfig& config) {
    const vk::Device dev = (instance != nullptr)
                               ? instance->GetDevice()
                               : vk::Device{static_cast<VkDevice>(config.explicit_device)};
    const VmaAllocator alloc = (instance != nullptr)
                                   ? instance->GetAllocator()
                                   : reinterpret_cast<VmaAllocator>(config.explicit_allocator);
    if (!dev || alloc == nullptr) {
        return nullptr;
    }

    auto out = std::unique_ptr<CoreHostImage>(new CoreHostImage(dev, alloc));
    out->recyclable_ = (config.recyclable != 0u);
    out->state_.format = config.format;
    out->state_.flags = config.flags;
    out->state_.usage = config.usage;
    out->state_.view_format_count =
        std::min<uint32_t>(config.view_format_count, BINE_GPU_MAX_VIEW_FORMATS);
    for (uint32_t i = 0u; i < out->state_.view_format_count; ++i) {
        out->state_.view_formats[i] = config.view_formats[i];
    }

    vk::ImageCreateInfo ci{};
    ci.flags = vk::ImageCreateFlags{config.flags};
    ci.imageType = static_cast<vk::ImageType>(config.image_type);
    ci.format = static_cast<vk::Format>(config.format);
    ci.extent = vk::Extent3D{config.width, config.height, config.depth};
    ci.mipLevels = config.mip_levels;
    ci.arrayLayers = config.array_layers;
    ci.samples = static_cast<vk::SampleCountFlagBits>(config.samples);
    ci.tiling = static_cast<vk::ImageTiling>(config.tiling);
    ci.usage = vk::ImageUsageFlags{config.usage};
    ci.sharingMode = vk::SharingMode::eExclusive;
    ci.initialLayout = static_cast<vk::ImageLayout>(config.initial_layout);
    out->create_info_ = ci;

    const BineGpuImagePolicyConfig pol = GetImagePolicy();
    const std::span<const uint32_t> wanted_views{out->state_.view_formats,
                                                 out->state_.view_format_count};

    if (out->recyclable_ && pol.recycle_limit_bytes != 0ull) {
        std::scoped_lock lk{g_recycle_mutex};
        for (std::size_t idx = g_recycled_pool.size(); idx-- > 0u;) {
            auto& entry = g_recycled_pool[idx];
            const std::span<const uint32_t> entry_views{entry.view_formats.data(),
                                                        entry.view_format_count};
            if (entry.allocator != alloc ||
                !CreateInfosMatch(entry.create_info, entry_views, ci, wanted_views)) {
                continue;
            }
            out->allocation_ = entry.allocation;
            out->state_.vk_image =
                static_cast<BineGpuVkImage>(static_cast<VkImage>(entry.image));
            out->state_.size_bytes = entry.bytes;
            out->state_.flags |= BINE_GPU_HOST_IMAGE_REUSED;
            g_recycled_bytes -= entry.bytes;
            g_recycled_pool.erase(g_recycled_pool.begin() + static_cast<std::ptrdiff_t>(idx));
            return out;
        }
    }

    vk::ImageCreateInfo local_ci = ci;
    std::array<vk::Format, BINE_GPU_MAX_VIEW_FORMATS> vk_views{};
    vk::ImageFormatListCreateInfo fmt_list{};
    if (out->state_.view_format_count > 0u) {
        for (uint32_t i = 0u; i < out->state_.view_format_count; ++i) {
            vk_views[i] = static_cast<vk::Format>(out->state_.view_formats[i]);
        }
        fmt_list.viewFormatCount = out->state_.view_format_count;
        fmt_list.pViewFormats = vk_views.data();
        local_ci.pNext = &fmt_list;
    }

    vk::Image spare_img{};
    uint64_t spare_bytes = 0ull;
    if (out->recyclable_ &&
        TryTakeSpare(alloc, local_ci, spare_img, out->allocation_, spare_bytes)) {
        out->state_.vk_image = static_cast<BineGpuVkImage>(static_cast<VkImage>(spare_img));
        out->state_.size_bytes = spare_bytes;
        out->state_.flags |= BINE_GPU_HOST_IMAGE_REUSED;
        return out;
    }

    const VmaAllocationCreateFlags vma_flags =
        ComputeImageVmaFlags(dev, local_ci, pol.vma_dedicated_bytes);
    const auto t1 = std::chrono::steady_clock::now();
    VkImage raw_img = VK_NULL_HANDLE;
    VkResult res = static_cast<VkResult>(
        dev.createImage(&local_ci, nullptr, reinterpret_cast<vk::Image*>(&raw_img)));
    VmaAllocationInfo vma_info{};
    if (res == VK_SUCCESS) {
        VmaAllocationCreateInfo split_ci{};
        split_ci.flags = vma_flags;
        split_ci.usage = VMA_MEMORY_USAGE_GPU_ONLY;
        res = vmaAllocateMemoryForImage(alloc, raw_img, &split_ci, &out->allocation_, &vma_info);
        if (res != VK_SUCCESS) {
            dev.destroyImage(vk::Image{raw_img});
        }
    }
    if (res == VK_SUCCESS) {
        res = vmaBindImageMemory(alloc, out->allocation_, raw_img);
        if (res != VK_SUCCESS) {
            vmaDestroyImage(alloc, raw_img, out->allocation_);
            out->allocation_ = nullptr;
        }
    }
    const auto t3 = std::chrono::steady_clock::now();

    if (res != VK_SUCCESS) {
        return nullptr;
    }

    if (pol.slow_bind_log_us != 0ull) {
        const uint64_t elapsed_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t1).count());
        if (elapsed_ns > pol.slow_bind_log_us * 1000ull) {
            std::printf("Slow image: %ux%ux%u %u levels %u layers format %u usage %#x, %llu KiB: "
                        "%.1f ms\n",
                        ci.extent.width, ci.extent.height, ci.extent.depth, ci.mipLevels,
                        ci.arrayLayers, config.format, config.usage,
                        static_cast<unsigned long long>(vma_info.size >> 10), elapsed_ns / 1e6);
        }
    }

    out->state_.vk_image = static_cast<BineGpuVkImage>(raw_img);
    out->state_.size_bytes = vma_info.size;
    if (out->recyclable_) {
        NoteSpareMade(local_ci, vma_info.size);
    }
    return out;
}

/* --- ImageLayoutTracker ----------------------------------------------------------------------- */

namespace {

[[nodiscard]] bool NeedsBarrierTransition(const ImageLayoutTracker::State& cur,
                                          vk::ImageLayout next_layout,
                                          vk::AccessFlags2 next_access,
                                          bool dcc_barrier_fix) noexcept {
    vk::AccessFlags2 write_bits = vk::AccessFlagBits2::eMemoryWrite |
                                  vk::AccessFlagBits2::eShaderWrite |
                                  vk::AccessFlagBits2::eTransferWrite;
    if (dcc_barrier_fix) {
        write_bits |= vk::AccessFlagBits2::eColorAttachmentWrite |
                      vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
    }
    const bool has_write = (cur.access & write_bits) != vk::AccessFlags2{};
    return has_write || cur.access != next_access || cur.layout != next_layout;
}

void AppendBarrier(BineGpuImageBarrier* out_barriers, uint32_t max_barriers, uint32_t& count,
                   vk::Image img, vk::ImageAspectFlags aspect,
                   const ImageLayoutTracker::State& from, const ImageLayoutTracker::State& to,
                   uint32_t base_mip, uint32_t mip_count, uint32_t base_layer,
                   uint32_t layer_count) noexcept {
    if (out_barriers != nullptr && count < max_barriers) {
        BineGpuImageBarrier& b = out_barriers[count];
        bine_gpu_image_barrier_init(&b);
        b.image = static_cast<BineGpuVkImage>(static_cast<VkImage>(img));
        b.src_stage_mask = static_cast<uint64_t>(static_cast<VkPipelineStageFlags2>(from.stage));
        b.src_access_mask = static_cast<uint64_t>(static_cast<VkAccessFlags2>(from.access));
        b.dst_stage_mask = static_cast<uint64_t>(static_cast<VkPipelineStageFlags2>(to.stage));
        b.dst_access_mask = static_cast<uint64_t>(static_cast<VkAccessFlags2>(to.access));
        b.old_layout = static_cast<int32_t>(from.layout);
        b.new_layout = static_cast<int32_t>(to.layout);
        b.aspect_mask = static_cast<uint32_t>(static_cast<VkImageAspectFlags>(aspect));
        b.base_mip_level = base_mip;
        b.level_count = mip_count;
        b.base_array_layer = base_layer;
        b.layer_count = layer_count;
    }
    ++count;
}

[[nodiscard]] constexpr bool SameRange(const BineGpuSubresourceRange& a,
                                       const BineGpuSubresourceRange& b) noexcept {
    return a.base_level == b.base_level && a.level_count == b.level_count &&
           a.base_layer == b.base_layer && a.layer_count == b.layer_count;
}

} // namespace

ImageLayoutTracker::ImageLayoutTracker(const BineGpuImageLayoutConfig& config)
    : mip_levels_{std::max<uint32_t>(config.mip_levels, 1u)},
      array_layers_{std::max<uint32_t>(config.array_layers, 1u)},
      aspect_mask_{vk::ImageAspectFlags{config.aspect_mask}},
      full_state_{static_cast<vk::ImageLayout>(config.initial_layout),
                  vk::PipelineStageFlags2{config.initial_stage_mask},
                  vk::AccessFlags2{config.initial_access_mask}} {}

bool ImageLayoutTracker::WholeInState(vk::ImageLayout layout, vk::AccessFlags2 access,
                                      vk::PipelineStageFlags2 stage) const noexcept {
    return sub_states_.empty() && full_state_.layout == layout && full_state_.access == access &&
           full_state_.stage == stage;
}

uint32_t ImageLayoutTracker::Transition(vk::Image vk_image, vk::ImageLayout dst_layout,
                                        vk::AccessFlags2 dst_access,
                                        vk::PipelineStageFlags2 dst_stage,
                                        const BineGpuSubresourceRange* optional_range,
                                        bool dcc_barrier_fix, BineGpuImageBarrier* out_barriers,
                                        uint32_t max_barriers) {
    uint32_t emitted = 0u;
    const State next_state{dst_layout, dst_stage, dst_access};
    const BineGpuSubresourceRange full_range{0u, mip_levels_, 0u, array_layers_};
    const bool partial_span =
        (optional_range != nullptr) && !SameRange(*optional_range, full_range);

    if (!partial_span && sub_states_.empty()) {
        settled_ = false;
        const bool need_barrier =
            NeedsBarrierTransition(full_state_, dst_layout, dst_access, dcc_barrier_fix);
        const bool state_changed = need_barrier || !(full_state_ == next_state);
        if (need_barrier) {
            AppendBarrier(out_barriers, max_barriers, emitted, vk_image, aspect_mask_, full_state_,
                          next_state, 0u, VK_REMAINING_MIP_LEVELS, 0u,
                          VK_REMAINING_ARRAY_LAYERS);
        }
        full_state_ = next_state;
        if (state_changed) {
            Memory::ChunkEpochCore::Instance().BumpImageStateEpoch();
        }
        return emitted;
    }

    const bool was_empty = sub_states_.empty();
    if (was_empty) {
        sub_states_.assign(static_cast<std::size_t>(mip_levels_) * array_layers_, full_state_);
    }

    BineGpuSubresourceRange span = partial_span ? *optional_range : full_range;
    span.base_level = std::min(span.base_level, mip_levels_ - 1u);
    span.level_count = std::min(span.level_count, mip_levels_ - span.base_level);
    span.base_layer = std::min(span.base_layer, array_layers_ - 1u);
    span.layer_count = std::min(span.layer_count, array_layers_ - span.base_layer);

    const bool matches_settled =
        settled_ && settled_state_ == next_state &&
        (settled_uniform_ || SameRange(settled_range_, span)) &&
        !NeedsBarrierTransition(next_state, dst_layout, dst_access, dcc_barrier_fix);
    if (matches_settled) {
        if (!(full_state_ == next_state)) {
            full_state_ = next_state;
            Memory::ChunkEpochCore::Instance().BumpImageStateEpoch();
        }
        return 0u;
    }

    const bool becomes_uniform =
        SameRange(span, full_range) || (was_empty && full_state_ == next_state) ||
        (settled_ && settled_uniform_ && settled_state_ == next_state);

    for (uint32_t mip = span.base_level; mip < span.base_level + span.level_count; ++mip) {
        const uint32_t layer_stop = span.base_layer + span.layer_count;
        for (uint32_t layer = span.base_layer; layer < layer_stop;) {
            const uint32_t cell0 = mip * array_layers_ + layer;
            const State prior = sub_states_[cell0];
            uint32_t run = 1u;
            while ((layer + run) < layer_stop && sub_states_[cell0 + run] == prior) {
                ++run;
            }
            if (NeedsBarrierTransition(prior, dst_layout, dst_access, dcc_barrier_fix)) {
                AppendBarrier(out_barriers, max_barriers, emitted, vk_image, aspect_mask_, prior,
                              next_state, mip, 1u, layer, run);
            }
            std::fill_n(sub_states_.begin() + static_cast<std::ptrdiff_t>(cell0), run, next_state);
            layer += run;
        }
    }

    if (!partial_span) {
        sub_states_.clear();
    }
    settled_ = partial_span;
    settled_range_ = span;
    settled_state_ = next_state;
    settled_uniform_ = partial_span && becomes_uniform;

    const bool full_changed = !(full_state_ == next_state);
    full_state_ = next_state;
    if (full_changed || emitted != 0u) {
        Memory::ChunkEpochCore::Instance().BumpImageStateEpoch();
    }
    return emitted;
}

} // namespace BineCore::Textures
