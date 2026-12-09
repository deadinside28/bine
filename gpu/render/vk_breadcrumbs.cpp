// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "render/vk_breadcrumbs.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#else
#include <io.h>
#endif

#include <vk_mem_alloc.h>

#include "render/vk_submit_sync.h"
#include "vulkan/instance.h"

namespace BineCore::Render::Breadcrumbs {

namespace {

constexpr u32 MaxStreams = 16;
constexpr u32 StreamStride = 64;
constexpr u64 RingSize = 1u << 15;
constexpr u32 PassRingSize = 4096;
constexpr u32 ArgSlots = 4096;
constexpr u64 ArgsOffset = MaxStreams * StreamStride;

struct Entry {
    u64 id = 0;
    BineGpuCrumb crumb{};
    char name_storage[64]{};
};

struct Stream {
    std::string name{};
    std::atomic<u64> next{1};
    std::unique_ptr<Entry[]> ring{};
};

struct PassEntry {
    u64 id = 0;
    BineGpuPassTrace pass{};
    std::atomic<u32> seq{0};
};

struct ArgsNote {
    u64 id = 0;
    u32 stream = 0;
    u64 hash = 0;
};

BineGpuBreadcrumbsSharedState g_shared = {
    .struct_size = static_cast<uint32_t>(sizeof(BineGpuBreadcrumbsSharedState)),
    .abi_version = BINE_GPU_RENDER_ABI_VERSION,
    .enabled = 0u,
    .draw_crumbs_enabled = 0u,
    .internal_crumbs_enabled = 0u,
    .reserved = {},
};

std::mutex g_cfg_mutex{};
BineGpuBreadcrumbsConfig g_cfg = [] {
    BineGpuBreadcrumbsConfig c{};
    bine_gpu_breadcrumbs_config_init(&c);
    return c;
}();

std::array<Stream, MaxStreams> g_streams{};
std::array<PassEntry, PassRingSize> g_pass_infos{};
std::atomic<u32> g_next_pass_info{1};
std::atomic<u32> g_num_streams{0};
std::once_flag g_init_once{};

vk::Buffer g_marker_buffer{};
VmaAllocation g_marker_allocation{};
volatile u32* g_markers = nullptr;
volatile u32* g_args = nullptr;
std::atomic<u32> g_next_args_slot{0};
std::array<ArgsNote, ArgSlots> g_args_notes{};
const BineCore::Vulkan::Instance* g_fault_instance = nullptr;
bool g_hw_marker_ready = false;

void RefreshSharedFlagsLocked() noexcept {
    const bool active = g_hw_marker_ready && (g_cfg.enabled != 0u);
    std::atomic_ref<uint32_t>(const_cast<uint32_t&>(g_shared.enabled))
        .store(active ? 1u : 0u, std::memory_order_release);
    std::atomic_ref<uint32_t>(const_cast<uint32_t&>(g_shared.draw_crumbs_enabled))
        .store((active && g_cfg.draw_crumbs_enabled != 0u) ? 1u : 0u, std::memory_order_release);
    std::atomic_ref<uint32_t>(const_cast<uint32_t&>(g_shared.internal_crumbs_enabled))
        .store((active && g_cfg.internal_crumbs_enabled != 0u) ? 1u : 0u,
               std::memory_order_release);
}

void InitHardware(const BineCore::Vulkan::Instance& instance) {
    if (instance.IsDeviceFaultSupported()) {
        g_fault_instance = &instance;
    }
    BineGpuBreadcrumbsConfig cfg_snap{};
    {
        std::scoped_lock lock{g_cfg_mutex};
        cfg_snap = g_cfg;
    }
    if (cfg_snap.enabled == 0u) {
        return;
    }
    if (!instance.IsBufferMarkerSupported()) {
        std::printf("GPU breadcrumbs: VK_AMD_buffer_marker unavailable, GPU hangs will not be "
                    "located\n");
        return;
    }
    if (instance.GetAllocator() == nullptr) {
        return;
    }
    const VkBufferCreateInfo buffer_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = ArgsOffset + ArgSlots * 16,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    const VmaAllocationCreateInfo alloc_ci = {
        .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        .requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    };
    VkBuffer buffer{};
    VmaAllocationInfo info{};
    if (vmaCreateBuffer(instance.GetAllocator(), &buffer_ci, &alloc_ci, &buffer,
                        &g_marker_allocation, &info) != VK_SUCCESS ||
        info.pMappedData == nullptr) {
        std::printf("GPU breadcrumbs: no host-visible buffer, GPU hangs will not be located\n");
        return;
    }
    g_marker_buffer = vk::Buffer{buffer};
    g_markers = static_cast<volatile u32*>(info.pMappedData);
    for (u32 i = 0; i < (ArgsOffset + ArgSlots * 16) / sizeof(u32); ++i) {
        g_markers[i] = 0;
    }
    g_args = g_markers + ArgsOffset / sizeof(u32);

    std::scoped_lock lock{g_cfg_mutex};
    g_hw_marker_ready = true;
    RefreshSharedFlagsLocked();
}

bool QueryVmaRange(u64 address, int32_t& out_prot, int32_t& out_type, u64& out_end) noexcept {
    BineGpuBreadcrumbsVmaInfoFn fn = nullptr;
    void* ud = nullptr;
    {
        std::scoped_lock lock{g_cfg_mutex};
        fn = g_cfg.vma_info_fn;
        ud = g_cfg.user_data;
    }
    if (fn == nullptr || address == 0) {
        return false;
    }
    try {
        return fn(ud, address, &out_prot, &out_type, &out_end) != 0 && out_end > address;
    } catch (...) {
        return false;
    }
}

bool QueryViewLookup(u64 view_handle, BineGpuBreadcrumbsViewLookup& out_lookup) noexcept {
    bine_gpu_breadcrumbs_view_lookup_init(&out_lookup);
    BineGpuBreadcrumbsLookupViewFn fn = nullptr;
    void* ud = nullptr;
    {
        std::scoped_lock lock{g_cfg_mutex};
        fn = g_cfg.lookup_view_fn;
        ud = g_cfg.user_data;
    }
    if (fn == nullptr || view_handle == 0) {
        return false;
    }
    try {
        return fn(ud, view_handle, &out_lookup) != 0;
    } catch (...) {
        return false;
    }
}

std::size_t ReadMappedMemory(u64 address, void* out, std::size_t size) noexcept {
    int32_t prot = 0;
    int32_t type = 0;
    u64 end = 0;
    if (!QueryVmaRange(address, prot, type, end)) {
        return 0;
    }
    size = std::min<std::size_t>(size, static_cast<std::size_t>(end - address));
    std::memcpy(out, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(address)), size);
    return size;
}

const char* KindName(u32 kind) noexcept {
    switch (kind) {
    case BINE_GPU_CRUMB_PASS:
        return "pass";
    case BINE_GPU_CRUMB_DRAW:
        return "draw";
    case BINE_GPU_CRUMB_DRAW_INDEXED:
        return "indexed draw";
    case BINE_GPU_CRUMB_DRAW_INDIRECT:
        return "indirect draw";
    case BINE_GPU_CRUMB_DISPATCH:
        return "dispatch";
    case BINE_GPU_CRUMB_DISPATCH_INDIRECT:
        return "indirect dispatch";
    case BINE_GPU_CRUMB_INTERNAL:
        return "internal";
    default:
        break;
    }
    return "?";
}

const char* LoadName(u32 op) noexcept {
    switch (static_cast<vk::AttachmentLoadOp>(op)) {
    case vk::AttachmentLoadOp::eLoad:
        return "load";
    case vk::AttachmentLoadOp::eClear:
        return "clear";
    case vk::AttachmentLoadOp::eDontCare:
        return "dontCare";
    case vk::AttachmentLoadOp::eNone:
        return "none";
    default:
        return "?";
    }
}

const char* StoreName(u32 op) noexcept {
    switch (static_cast<vk::AttachmentStoreOp>(op)) {
    case vk::AttachmentStoreOp::eStore:
        return "store";
    case vk::AttachmentStoreOp::eDontCare:
        return "dontCare";
    case vk::AttachmentStoreOp::eNone:
        return "none";
    default:
        return "?";
    }
}

void PrintPassAttachment(char slot, u32 index, const BineGpuPassAttachmentTrace& a,
                         u32 pass_tick) {
    if (a.view == 0) {
        return;
    }
    std::printf("\n        %c%u view %#llx", slot, index, (unsigned long long)a.view);
    if (a.known) {
        const u32 age = pass_tick > a.created_pass ? pass_tick - a.created_pass : 0;
        std::printf(" = image %llu %#llx+%#x %ux%ux%u %s, %u sample(s), usage %#x",
                    (unsigned long long)a.image_uid, (unsigned long long)a.address,
                    (unsigned)a.guest_size, (unsigned)a.width, (unsigned)a.height,
                    (unsigned)a.depth, vk::to_string(static_cast<vk::Format>(a.format)).c_str(),
                    (unsigned)a.samples, (unsigned)a.usage);
        if (a.htile) {
            std::printf(", htile %#llx", (unsigned long long)a.htile);
        }
        if (a.cmask) {
            std::printf(", cmask %#llx", (unsigned long long)a.cmask);
        }
        if (a.fmask) {
            std::printf(", fmask %#llx", (unsigned long long)a.fmask);
        }
        std::printf(", created %u pass(es) before", age);
    } else {
        std::printf(" (not registered)");
    }
    std::printf("; load %s, store %s, layout %s", LoadName(a.load), StoreName(a.store),
                vk::to_string(static_cast<vk::ImageLayout>(a.layout)).c_str());
    if (a.stencil_load) {
        std::printf(", stencil load %s", LoadName(a.stencil_load));
    }

    BineGpuBreadcrumbsViewLookup now{};
    if (!QueryViewLookup(a.view, now)) {
        return;
    }
    const bool recreated_after =
        (a.known != 0) && (now.known != 0) && (now.created_pass > a.created_pass);
    if (now.freed != 0 && !recreated_after) {
        std::printf("\n          -> FREED %u pass(es) ago, still named by the pass",
                    (unsigned)now.freed_age);
    } else if (recreated_after) {
        const u32 after = now.created_pass > pass_tick ? now.created_pass - pass_tick : 0;
        if (after != 0) {
            std::printf("\n          -> the handle was re-created %u pass(es) after this pass "
                        "was recorded",
                        (unsigned)after);
        } else {
            std::printf("\n          -> the handle was re-created in the same pass");
        }
        std::printf(" (image %llu %#llx now; image %llu %#llx in the pass): the record names a "
                    "reused handle",
                    (unsigned long long)now.image_uid, (unsigned long long)now.address,
                    (unsigned long long)a.image_uid, (unsigned long long)a.address);
        if (now.freed != 0) {
            std::printf("\n          -> and the new registration is FREED %u pass(es) ago",
                        (unsigned)now.freed_age);
        }
    } else if (now.known == 0 && a.known != 0) {
        std::printf("\n          -> no longer registered (freed long ago or the registry was "
                    "pruned), still named by the pass");
    }
}

void PrintPassTrace(u32 id) {
    const PassEntry& entry = g_pass_infos[id & (PassRingSize - 1)];
    BineGpuPassTrace pass{};
    bool consistent = false;
    for (u32 attempt = 0; attempt < 8 && !consistent; ++attempt) {
        const u32 before = entry.seq.load(std::memory_order_acquire);
        if ((before & 1u) != 0u) {
            continue;
        }
        if (entry.id != id) {
            break;
        }
        pass = entry.pass;
        std::atomic_thread_fence(std::memory_order_acquire);
        consistent = entry.seq.load(std::memory_order_acquire) == before;
    }
    if (!consistent) {
        std::printf("\n      pass description #%u no longer kept or being written", id);
        return;
    }
    std::printf("\n      pass #%u %ux%u x %u layer(s), %u colour(s)%s%s%s", id,
                (unsigned)pass.width, (unsigned)pass.height, (unsigned)pass.layers,
                (unsigned)pass.num_colors, pass.resumed ? ", resumed (loads)" : "",
                pass.mixed ? ", mixed contents" : "",
                pass.secondary_contents ? ", secondary contents" : "");
    const u32 count = std::min<u32>(pass.num_colors, BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS);
    for (u32 i = 0; i < count; ++i) {
        PrintPassAttachment('c', i, pass.colors[i], pass.pass_tick);
    }
    PrintPassAttachment('d', 0, pass.depth, pass.pass_tick);
    std::printf("\n");
}

void PrintEntry(const Stream& stream, u64 id, const char* label) {
    const Entry& entry = stream.ring[id & (RingSize - 1)];
    if (entry.id != id) {
        std::printf("    #%llu %s: no longer kept\n", (unsigned long long)id, label);
        return;
    }
    const BineGpuCrumb& c = entry.crumb;
    const char* name_str = entry.name_storage[0] != '\0' ? entry.name_storage : "?";
    std::printf("    #%llu %s: %s", (unsigned long long)id, label, KindName(c.kind));
    switch (c.kind) {
    case BINE_GPU_CRUMB_PASS:
        std::printf(" %s", name_str);
        if (c.pass_info != 0xFFFFFFFFu) {
            PrintPassTrace(c.pass_info);
        }
        break;
    case BINE_GPU_CRUMB_DRAW:
    case BINE_GPU_CRUMB_DRAW_INDEXED:
        std::printf(" vs %016llx ps %016llx, %u %s x %u instances", (unsigned long long)c.hash[0],
                    (unsigned long long)c.hash[1], c.count[0],
                    c.kind == BINE_GPU_CRUMB_DRAW ? "vertices" : "indices", c.count[1]);
        break;
    case BINE_GPU_CRUMB_DRAW_INDIRECT: {
        std::printf(" vs %016llx ps %016llx, up to %u draws, stride %u, arguments at %#llx",
                    (unsigned long long)c.hash[0], (unsigned long long)c.hash[1], c.count[0],
                    c.count[1], (unsigned long long)c.address);
        u32 now[5]{};
        if (ReadMappedMemory(c.address, now, sizeof(now)) == sizeof(now)) {
            std::printf(" (memory now %u %u %u %u %u)", now[0], now[1], now[2], now[3], now[4]);
        }
        break;
    }
    case BINE_GPU_CRUMB_DISPATCH:
        std::printf(" cs %016llx, %ux%ux%u groups", (unsigned long long)c.hash[0], c.count[0],
                    c.count[1], c.count[2]);
        break;
    case BINE_GPU_CRUMB_DISPATCH_INDIRECT: {
        std::printf(" cs %016llx, arguments at %#llx", (unsigned long long)c.hash[0],
                    (unsigned long long)c.address);
        if (c.args_slot < ArgSlots && g_args != nullptr) {
            const volatile u32* read = g_args + c.args_slot * 4;
            std::printf(" (the GPU read %ux%ux%u groups)", read[0], read[1], read[2]);
        }
        std::printf(c.count[0] ? ", in place" : ", a copy");
        u32 now[3]{};
        if (ReadMappedMemory(c.address, now, sizeof(now)) == sizeof(now)) {
            std::printf(" (memory now %ux%ux%u)", now[0], now[1], now[2]);
        }
        break;
    }
    case BINE_GPU_CRUMB_INTERNAL:
        std::printf(" %s", name_str);
        if (c.bytes != 0) {
            std::printf(", %llu bytes", (unsigned long long)c.bytes);
        }
        if (c.count[0] != 0) {
            std::printf(", %u groups", c.count[0]);
        }
        break;
    default:
        break;
    }
    for (u32 i = 0; i < 2; ++i) {
        if (c.program[i] != 0) {
            std::printf(", code %#llx", (unsigned long long)c.program[i]);
        }
    }
    std::printf("\n");
    if (std::strcmp(label, "STUCK") == 0 && c.reads[0] != 0) {
        std::printf("      reads:");
        for (u32 i = 0; i < BINE_GPU_CRUMB_MAX_READS && c.reads[i] != 0; ++i) {
            int32_t prot = 0;
            int32_t type = 0;
            u64 end = 0;
            const bool mapped = QueryVmaRange(c.reads[i], prot, type, end);
            std::printf(" %c %#llx", c.read_kinds[i] ? c.read_kinds[i] : '?',
                        (unsigned long long)c.reads[i]);
            if (c.read_sizes[i] != 0) {
                std::printf("+%#x", c.read_sizes[i]);
            }
            if (mapped) {
                std::printf(" (prot %d type %d%s)", prot, type,
                            c.read_sizes[i] != 0 && end < c.reads[i] + c.read_sizes[i]
                                ? ", mapping ends inside"
                                : "");
            } else {
                std::printf(" (not mapped)");
            }
            std::printf(";");
        }
        std::printf("\n");
    }
}

void DumpPrograms(const Stream& stream, u64 id) {
    const Entry& entry = stream.ring[id & (RingSize - 1)];
    if (entry.id != id) {
        return;
    }
#ifndef _WIN32
    const char* dir = ::access("out", W_OK) == 0 ? "out/" : "";
#else
    const char* dir = ::_access("out", 2) == 0 ? "out/" : "";
#endif
    for (u32 i = 0; i < 2; ++i) {
        const u64 program = entry.crumb.program[i];
        if (program == 0) {
            continue;
        }
        std::array<u8, 64 * 1024> code{};
        std::size_t size = 0;
        while (size < code.size()) {
            const std::size_t chunk =
                std::min<std::size_t>(4096 - ((program + size) & 4095), code.size() - size);
            const std::size_t read = ReadMappedMemory(program + size, code.data() + size, chunk);
            size += read;
            if (read != chunk) {
                break;
            }
        }
        if (size == 0) {
            continue;
        }
        char path[256]{};
        std::snprintf(path, sizeof(path), "%shang_shader_%016llx.bin", dir,
                      (unsigned long long)entry.crumb.hash[i]);
        if (FILE* file = std::fopen(path, "wb")) {
            std::fwrite(code.data(), 1, size, file);
            std::fclose(file);
            std::printf("    shader %016llx code (%zu bytes from %#llx) saved to %s\n",
                        (unsigned long long)entry.crumb.hash[i], size,
                        (unsigned long long)program, path);
        }
    }
}

void PrintDeviceFault() {
    if (g_fault_instance == nullptr) {
        return;
    }
    const VkDevice device = static_cast<VkDevice>(g_fault_instance->GetDevice());
    const PFN_vkGetDeviceProcAddr gdpa = g_fault_instance->GetDeviceProcAddr();
    const auto get = reinterpret_cast<PFN_vkGetDeviceFaultInfoEXT>(
        gdpa != nullptr ? gdpa(device, "vkGetDeviceFaultInfoEXT")
                        : VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr(
                              device, "vkGetDeviceFaultInfoEXT"));
    if (get == nullptr) {
        return;
    }
    VkDeviceFaultCountsEXT counts{.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
    const VkResult counted = get(device, &counts, nullptr);
    std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
    std::vector<VkDeviceFaultVendorInfoEXT> vendor(counts.vendorInfoCount);
    counts.vendorBinarySize = 0;
    VkDeviceFaultInfoEXT info{
        .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT,
        .pAddressInfos = addresses.data(),
        .pVendorInfos = vendor.data(),
    };
    const VkResult result = get(device, &counts, &info);
    std::printf("GPU fault info (%d/%d): %s\n", static_cast<int>(counted), static_cast<int>(result),
                info.description);
    static constexpr const char* kinds[] = {
        "none",
        "read invalid",
        "write invalid",
        "execute invalid",
        "instruction pointer unknown",
        "instruction pointer invalid",
        "instruction pointer fault",
    };
    for (u32 i = 0; i < counts.addressInfoCount; ++i) {
        const auto& a = addresses[i];
        const u32 kind = static_cast<u32>(a.addressType);
        std::printf("  address %s: 0x%llx (+-0x%llx)\n", kind < 7 ? kinds[kind] : "?",
                    (unsigned long long)a.reportedAddress, (unsigned long long)a.addressPrecision);
    }
    for (u32 i = 0; i < counts.vendorInfoCount; ++i) {
        const auto& v = vendor[i];
        std::printf("  vendor: %s (code 0x%llx, data 0x%llx)\n", v.description,
                    (unsigned long long)v.vendorFaultCode, (unsigned long long)v.vendorFaultData);
    }
    std::fflush(stdout);
}

bool AnyUnfinished() noexcept {
    if (!Enabled() || g_markers == nullptr) {
        return false;
    }
    const u32 count = std::min(g_num_streams.load(std::memory_order_acquire), MaxStreams);
    for (u32 s = 0; s < count; ++s) {
        const Stream& stream = g_streams[s];
        const u64 last = stream.next.load(std::memory_order_relaxed) - 1;
        if (last == 0) {
            continue;
        }
        const u32 marker = g_markers[s * StreamStride / sizeof(u32)];
        const u64 newest = last * 2 + 1;
        const u64 value = marker ? newest - u32(u32(newest) - marker) : 0;
        const u64 finished = value ? value / 2 - (value & 1 ? 0 : 1) : 0;
        if (finished < last) {
            return true;
        }
    }
    return false;
}

void PrintStreamReport(const char* title, const char* where) {
    if (g_markers == nullptr) {
        return;
    }
    const char* safe_where = where != nullptr ? where : "?";
    std::printf("GPU breadcrumbs %s (%s): what each command stream finished\n", title, safe_where);
    const u32 count = std::min(g_num_streams.load(std::memory_order_acquire), MaxStreams);
    for (u32 s = 0; s < count; ++s) {
        const Stream& stream = g_streams[s];
        const u64 last = stream.next.load(std::memory_order_relaxed) - 1;
        const u32 marker = g_markers[s * StreamStride / sizeof(u32)];
        std::printf("  stream %u (%s): %llu commands noted", s, stream.name.c_str(),
                    (unsigned long long)last);
        if (last == 0) {
            std::printf("\n");
            continue;
        }
        if (marker == 0) {
            std::printf(", the GPU finished none\n");
            continue;
        }
        const u64 newest = last * 2 + 1;
        const u64 value = newest - u32(u32(newest) - marker);
        const u64 id = value / 2;
        if (value & 1) {
            if (id == last) {
                std::printf(", the GPU finished all\n");
                continue;
            }
            std::printf(", the GPU finished #%llu but did not start #%llu: stuck in the work "
                        "recorded between them (copies, clears, barriers) or before it\n",
                        (unsigned long long)id, (unsigned long long)(id + 1));
            PrintEntry(stream, id, "finished");
            PrintEntry(stream, id + 1, "next");
        } else {
            std::printf(", the GPU started #%llu and did not finish it (%llu noted after it)\n",
                        (unsigned long long)id, (unsigned long long)(last - id));
            if (id > 1) {
                PrintEntry(stream, id - 1, "finished");
            }
            PrintEntry(stream, id, "STUCK");
            std::fflush(stdout);
            DumpPrograms(stream, id);
        }
        for (u64 next = id + 2; next <= std::min(last, id + 4); ++next) {
            PrintEntry(stream, next, "later");
        }
    }
    std::fflush(stdout);
}

} // namespace

void Configure(const BineGpuBreadcrumbsConfig& cfg) noexcept {
    std::scoped_lock lock{g_cfg_mutex};
    g_cfg = cfg;
    g_cfg.struct_size = static_cast<uint32_t>(sizeof(g_cfg));
    g_cfg.abi_version = BINE_GPU_RENDER_ABI_VERSION;
    RefreshSharedFlagsLocked();
}

const BineGpuBreadcrumbsSharedState* SharedState() noexcept {
    return &g_shared;
}

bool Enabled() noexcept {
    return std::atomic_ref<const uint32_t>(const_cast<const uint32_t&>(g_shared.enabled))
               .load(std::memory_order_acquire) != 0u;
}

bool DrawCrumbsEnabled() noexcept {
    return std::atomic_ref<const uint32_t>(
               const_cast<const uint32_t&>(g_shared.draw_crumbs_enabled))
               .load(std::memory_order_acquire) != 0u;
}

bool InternalCrumbsEnabled() noexcept {
    return std::atomic_ref<const uint32_t>(
               const_cast<const uint32_t&>(g_shared.internal_crumbs_enabled))
               .load(std::memory_order_acquire) != 0u;
}

u32 NewStream(const BineCore::Vulkan::Instance& instance, const char* name) {
    std::call_once(g_init_once, [&] { InitHardware(instance); });
    const u32 index = g_num_streams.fetch_add(1u, std::memory_order_acq_rel);
    if (index >= MaxStreams) {
        return MaxStreams;
    }
    g_streams[index].name = (name != nullptr && name[0] != '\0') ? std::string{name} : "?";
    g_streams[index].ring = std::make_unique<Entry[]>(RingSize);
    return index;
}

u32 Note(u32 stream_index, const BineGpuCrumb& crumb) noexcept {
    if (stream_index >= MaxStreams || !g_streams[stream_index].ring) {
        return 0;
    }
    Stream& stream = g_streams[stream_index];
    const u64 id = stream.next.fetch_add(1u, std::memory_order_relaxed);
    Entry& entry = stream.ring[id & (RingSize - 1)];
    entry.crumb = crumb;
    if (crumb.name != nullptr && crumb.name[0] != '\0') {
        std::strncpy(entry.name_storage, crumb.name, sizeof(entry.name_storage) - 1u);
        entry.name_storage[sizeof(entry.name_storage) - 1u] = '\0';
        entry.crumb.name = entry.name_storage;
    } else {
        entry.name_storage[0] = '\0';
        entry.crumb.name = nullptr;
    }
    entry.id = id;
    if (crumb.args_slot < ArgSlots) {
        g_args_notes[crumb.args_slot] = {id, stream_index, crumb.hash[0]};
    }
    return static_cast<u32>(id);
}

u32 NotePass(const BineGpuPassTrace& pass) noexcept {
    const u32 id = g_next_pass_info.fetch_add(1u, std::memory_order_relaxed);
    PassEntry& entry = g_pass_infos[id & (PassRingSize - 1)];
    const u32 seq = entry.seq.load(std::memory_order_relaxed);
    entry.seq.store(seq + 1u, std::memory_order_release);
    entry.pass = pass;
    entry.id = id;
    entry.seq.store(seq + 2u, std::memory_order_release);
    return id;
}

void Mark(vk::CommandBuffer cmdbuf, u32 stream, u32 id, bool after) noexcept {
    if (!Enabled() || !cmdbuf || stream >= MaxStreams || !g_marker_buffer) {
        return;
    }
    cmdbuf.writeBufferMarkerAMD(vk::PipelineStageFlagBits::eBottomOfPipe, g_marker_buffer,
                                stream * StreamStride, id * 2u + (after ? 1u : 0u));
}

u32 ArgsSlot() noexcept {
    return Enabled() ? (g_next_args_slot.fetch_add(1u, std::memory_order_relaxed) % ArgSlots)
                     : 0xFFFFFFFFu;
}

void CopyArgs(vk::CommandBuffer cmdbuf, vk::Buffer source, u64 offset, u32 slot) noexcept {
    if (!Enabled() || !cmdbuf || !source || slot >= ArgSlots || !g_marker_buffer) {
        return;
    }
    cmdbuf.copyBuffer(source, g_marker_buffer,
                      vk::BufferCopy{offset, ArgsOffset + u64(slot) * 16, 3 * sizeof(u32)});
}

void ReportDeviceLost(const char* where) {
    SubmitSync::Report("at device lost");
    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
    static std::atomic<bool> done{false};
    if (!Enabled() && g_fault_instance == nullptr) {
        return;
    }
    if (!reported.test_and_set()) {
        PrintDeviceFault();
        if (Enabled()) {
            PrintStreamReport("at device lost", where);
        }
        done.store(true, std::memory_order_release);
        return;
    }
    for (int i = 0; i < 300 && !done.load(std::memory_order_acquire); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

void ReportStuck(const char* where) {
    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
    if (Enabled() && !reported.test_and_set()) {
        PrintStreamReport("while the GPU makes no progress", where);
    }
}

void ReportUnfinished(const char* where) {
    static std::atomic<u32> reports{0};
    if (!Enabled() || !AnyUnfinished() ||
        reports.fetch_add(1u, std::memory_order_relaxed) >= 16u) {
        return;
    }
    PrintStreamReport("while the GPU has not finished recorded work", where);
}

void PrintProgress() {
    if (!Enabled() || g_markers == nullptr) {
        return;
    }
    std::printf("GPU breadcrumbs:");
    const u32 count = std::min(g_num_streams.load(std::memory_order_acquire), MaxStreams);
    std::array<u64, MaxStreams> finished{};
    for (u32 s = 0; s < count; ++s) {
        const u64 last = g_streams[s].next.load(std::memory_order_relaxed) - 1;
        if (last == 0) {
            continue;
        }
        const u32 marker = g_markers[s * StreamStride / sizeof(u32)];
        const u64 newest = last * 2 + 1;
        const u64 value = marker ? newest - u32(u32(newest) - marker) : 0;
        finished[s] = value ? value / 2 - (value & 1 ? 0 : 1) : 0;
        std::printf(" stream %u (%s) %llu noted, %llu unfinished;", s, g_streams[s].name.c_str(),
                    (unsigned long long)last, (unsigned long long)(last - finished[s]));
    }
    if (g_args != nullptr) {
        struct Largest {
            u64 hash = 0;
            u64 groups = 0;
            u32 dims[3]{};
        };
        std::array<Largest, 3> largest{};
        for (u32 slot = 0; slot < ArgSlots; ++slot) {
            const ArgsNote note = g_args_notes[slot];
            if (note.id == 0 || note.stream >= count || note.id > finished[note.stream]) {
                continue;
            }
            const u32 x = g_args[slot * 4];
            const u32 y = g_args[slot * 4 + 1];
            const u32 z = g_args[slot * 4 + 2];
            const u64 groups = u64(x) * y * z;
            auto it = std::find_if(largest.begin(), largest.end(),
                                   [&](const Largest& l) { return l.hash == note.hash; });
            if (it == largest.end()) {
                it = std::min_element(
                    largest.begin(), largest.end(),
                    [](const Largest& a, const Largest& b) { return a.groups < b.groups; });
                if (it->groups >= groups) {
                    continue;
                }
                *it = {note.hash, 0, {}};
            }
            if (groups >= it->groups) {
                *it = {note.hash, groups, {x, y, z}};
            }
        }
        std::sort(largest.begin(), largest.end(),
                  [](const Largest& a, const Largest& b) { return a.groups > b.groups; });
        std::printf(" largest indirect dispatches:");
        for (const auto& l : largest) {
            if (l.groups != 0) {
                std::printf(" cs %016llx %ux%ux%u;", (unsigned long long)l.hash, l.dims[0],
                            l.dims[1], l.dims[2]);
            }
        }
    }
    std::printf("\n");
}

} // namespace BineCore::Render::Breadcrumbs
