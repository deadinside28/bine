// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "memory/coherence.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#ifndef _WIN32
#include <pthread.h>
#include <sys/mman.h>
#endif

#include "shim/bine_host_bridge.h"

namespace BineCore::Memory {

namespace {

template <typename T>
T* ReserveZeroPages(std::size_t count) {
#ifdef _WIN32
    auto* ptr = static_cast<T*>(std::calloc(count, sizeof(T)));
    return ptr;
#else
    void* mem = mmap(nullptr, count * sizeof(T), PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (mem == MAP_FAILED) {
        return nullptr;
    }
    return static_cast<T*>(mem);
#endif
}

template <typename T>
void ReleaseZeroPages(T* ptr, std::size_t count) noexcept {
    if (ptr == nullptr) {
        return;
    }
#ifdef _WIN32
    (void)count;
    std::free(ptr);
#else
    munmap(ptr, count * sizeof(T));
#endif
}

constexpr uint8_t kReadWatcherBit = 0x80u;
constexpr uint8_t kWriteWatchersMask = 0x7Fu;

constexpr uint32_t ComputePagePerms(uint8_t watchers) noexcept {
    uint32_t perms = BINE_GPU_PAGE_PERM_NONE;
    if ((watchers & kReadWatcherBit) == 0u) {
        perms |= BINE_GPU_PAGE_PERM_READ;
    }
    if ((watchers & kWriteWatchersMask) == 0u) {
        perms |= BINE_GPU_PAGE_PERM_WRITE;
    }
    return perms;
}

class RangeLockSpan {
public:
    RangeLockSpan(PageLock* first, PageLock* last) noexcept : first_{first}, last_{last} {
        for (PageLock* it = first_; it < last_; ++it) {
            it->lock();
        }
    }
    ~RangeLockSpan() {
        for (PageLock* it = last_; it > first_;) {
            (--it)->unlock();
        }
    }
    RangeLockSpan(const RangeLockSpan&) = delete;
    RangeLockSpan& operator=(const RangeLockSpan&) = delete;

private:
    PageLock* first_;
    PageLock* last_;
};

/* Heap-backed pthread TSD filter for untrapped runtime bumps (zero ELF PT_TLS footprint). */
struct UntrappedThreadFilter {
    static constexpr std::size_t kSlots = 32u;
    struct Slot {
        uint32_t chunk{UINT32_MAX};
        uint32_t expected_val{0u};
        uint64_t obs_epoch{0ull};
        bool untrapped{false};
    };
    std::array<Slot, kSlots> slots{};
};

#ifndef _WIN32
pthread_key_t g_filter_key{};
pthread_once_t g_filter_key_once = PTHREAD_ONCE_INIT;

void DestroyUntrappedFilter(void* raw) {
    delete static_cast<UntrappedThreadFilter*>(raw);
}

void InitFilterKey() {
    pthread_key_create(&g_filter_key, &DestroyUntrappedFilter);
}

UntrappedThreadFilter* GetUntrappedFilter() noexcept {
    pthread_once(&g_filter_key_once, &InitFilterKey);
    auto* filter = static_cast<UntrappedThreadFilter*>(pthread_getspecific(g_filter_key));
    if (filter == nullptr) {
        filter = new (std::nothrow) UntrappedThreadFilter{};
        if (filter != nullptr) {
            pthread_setspecific(g_filter_key, filter);
        }
    }
    return filter;
}
#else
UntrappedThreadFilter* GetUntrappedFilter() noexcept {
    return nullptr;
}
#endif

inline std::atomic<uint64_t>& AtomicU64(uint64_t& slot) noexcept {
    static_assert(sizeof(std::atomic<uint64_t>) == sizeof(uint64_t));
    return *reinterpret_cast<std::atomic<uint64_t>*>(&slot);
}

inline std::atomic<uint32_t>& AtomicU32(uint32_t& slot) noexcept {
    static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t));
    return *reinterpret_cast<std::atomic<uint32_t>*>(&slot);
}

} // namespace

/* --- 1. ChunkEpochCore ------------------------------------------------------------------------ */

ChunkEpochCore::ChunkEpochCore() {
    bine_gpu_chunk_epoch_shared_state_init(&shared_);
    bine_gpu_chunk_epoch_config_init(&config_);
    bine_gpu_chunk_epoch_ops_init(&ops_);
}

ChunkEpochCore& ChunkEpochCore::Instance() noexcept {
    static ChunkEpochCore instance;
    return instance;
}

int32_t ChunkEpochCore::Init(const BineGpuChunkEpochConfig& config,
                             const BineGpuChunkEpochOps* ops) {
    std::scoped_lock lk{init_mutex_};
    config_ = config;
    if (ops != nullptr) {
        ops_ = *ops;
    }
    shared_.mode = config_.mode;
    shared_.gate_enabled = config_.gate_enabled;

    if (config_.mode == BINE_GPU_CHUNK_EPOCH_OFF) {
        initialized_ = true;
        return 0;
    }

    if (shared_.table == nullptr) {
        uint32_t* allocated = ReserveZeroPages<uint32_t>(kNumSlots);
        if (allocated == nullptr) {
            return -1;
        }
        shared_.table = allocated;
    }

    if (config_.register_host_hooks != 0u) {
        BineHost::SetChunkBumpHook([](uint64_t address, uint64_t size) {
            ChunkEpochCore::Instance().BumpFromUntrappedRuntime(address, size);
        });
    }
    initialized_ = true;
    return 0;
}

void ChunkEpochCore::Bump(uint64_t address, uint64_t size) noexcept {
    uint32_t* raw_table = shared_.table;
    if (raw_table == nullptr || size == 0ull || address >= kAddressLimit) {
        return;
    }
    auto* slots = reinterpret_cast<std::atomic<uint32_t>*>(raw_table);
    const uint64_t last =
        ((size > kAddressLimit - address) ? (kAddressLimit - 1ull) : (address + size - 1ull)) >>
        kChunkShift;
    for (uint64_t chunk = address >> kChunkShift; chunk <= last; ++chunk) {
        slots[chunk].fetch_add(1u, std::memory_order_acq_rel);
    }
}

void ChunkEpochCore::BumpFromUntrappedRuntime(uint64_t address, uint64_t size) noexcept {
    uint32_t* raw_table = shared_.table;
    if (raw_table == nullptr || size == 0ull || address >= kAddressLimit) {
        return;
    }
    if (shared_.gate_enabled == 0u || shared_.mode == BINE_GPU_CHUNK_EPOCH_SHADOW ||
        AtomicU32(shared_.trap_change_active).load(std::memory_order_acquire) != 0u) {
        Bump(address, size);
        return;
    }
    UntrappedThreadFilter* flt = GetUntrappedFilter();
    if (flt == nullptr) {
        Bump(address, size);
        return;
    }
    const bool cache_untrapped = (config_.untrapped_bump_cache != 0u);
    const uint32_t trap_ep =
        AtomicU32(shared_.trap_change_epoch).load(std::memory_order_acquire);
    const uint64_t submit_stamp =
        (ops_.guest_submit_stamp != nullptr)
            ? reinterpret_cast<const std::atomic<uint64_t>*>(ops_.guest_submit_stamp)
                  ->load(std::memory_order_relaxed)
            : 0ull;
    const uint64_t cpu_ep = AtomicU64(shared_.cpu_change_epoch).load(std::memory_order_relaxed);
    const uint64_t obs_epoch = (submit_stamp * 0x9E3779B97F4A7C15ull) ^
                               (cpu_ep * 0xBF58476D1CE4E5B9ull) ^
                               static_cast<uint64_t>(trap_ep) ^ 1ull;
    auto* slots = reinterpret_cast<std::atomic<uint32_t>*>(raw_table);
    const uint64_t last =
        ((size > kAddressLimit - address) ? (kAddressLimit - 1ull) : (address + size - 1ull)) >>
        kChunkShift;
    const std::size_t slot_mask = cache_untrapped ? (UntrappedThreadFilter::kSlots - 1u) : 7u;
    for (uint64_t chunk = address >> kChunkShift; chunk <= last; ++chunk) {
        auto& s = flt->slots[static_cast<std::size_t>(chunk & slot_mask)];
        if (s.chunk == static_cast<uint32_t>(chunk) && s.obs_epoch == obs_epoch &&
            slots[chunk].load(std::memory_order_relaxed) == s.expected_val) {
            if (cache_untrapped) {
                if (s.untrapped) {
                    continue;
                }
            } else if (!IsTrapped(chunk << kChunkShift, uint64_t{1} << kChunkShift)) {
                continue;
            }
        }
        const uint32_t next_val = slots[chunk].fetch_add(1u, std::memory_order_acq_rel) + 1u;
        const bool is_untrapped =
            cache_untrapped ? (!IsTrapped(chunk << kChunkShift, uint64_t{1} << kChunkShift))
                            : false;
        s = {static_cast<uint32_t>(chunk), next_val, obs_epoch, is_untrapped};
    }
}

bool ChunkEpochCore::IsTrapped(uint64_t address, uint64_t size) const noexcept {
    if (ops_.is_trapped != nullptr) {
        return ops_.is_trapped(ops_.user_data, address, size) != 0;
    }
    return BineHost::TrapCovered(address, size) != 0;
}

void ChunkEpochCore::BeginTrapChange() noexcept {
    if (shared_.gate_enabled == 0u) {
        return;
    }
    AtomicU32(shared_.trap_change_active).fetch_add(1u, std::memory_order_acq_rel);
    AtomicU32(shared_.trap_change_epoch).fetch_add(1u, std::memory_order_acq_rel);
}

void ChunkEpochCore::EndTrapChange() noexcept {
    if (shared_.gate_enabled == 0u) {
        return;
    }
    AtomicU32(shared_.trap_change_epoch).fetch_add(1u, std::memory_order_acq_rel);
    AtomicU32(shared_.trap_change_active).fetch_sub(1u, std::memory_order_acq_rel);
}

void ChunkEpochCore::BumpCpuChangeEpoch() noexcept {
    AtomicU64(shared_.cpu_change_epoch).fetch_add(1ull, std::memory_order_acq_rel);
}

void ChunkEpochCore::BumpGpuWriteEpoch() noexcept {
    AtomicU64(shared_.gpu_write_epoch).fetch_add(1ull, std::memory_order_release);
}

void ChunkEpochCore::BumpImageStateEpoch() noexcept {
    AtomicU64(shared_.image_state_epoch).fetch_add(1ull, std::memory_order_relaxed);
}

/* --- 2. PageWatchEngine ----------------------------------------------------------------------- */

PageWatchEngine::PageWatchEngine(const BineGpuPageWatchConfig& config,
                                 const BineGpuPageWatchOps& ops)
    : config_{config}, ops_{ops} {
    if (config_.image_traps_mode < 0) {
        image_traps_enabled_ = (config_.write_verify == 0u);
    } else {
        image_traps_enabled_ = (config_.image_traps_mode != 0) && (config_.write_verify == 0u);
    }
    watchers_ = ReserveZeroPages<uint8_t>(kNumPages);
    locks_ = ReserveZeroPages<PageLock>(kNumRegions);
}

PageWatchEngine::~PageWatchEngine() {
    ReleaseZeroPages(image_watchers_, kNumPages);
    ReleaseZeroPages(locks_, kNumRegions);
    ReleaseZeroPages(watchers_, kNumPages);
}

void PageWatchEngine::ApplyPermissionRun(uint64_t address, uint64_t size, uint32_t perm_flags) {
    if (ops_.on_write_watch != nullptr) {
        const uint32_t watch_writes = ((perm_flags & BINE_GPU_PAGE_PERM_WRITE) == 0u) ? 1u : 0u;
        ops_.on_write_watch(ops_.user_data, address, size, watch_writes);
    }
    if ((config_.write_verify != 0u || (perm_flags & BINE_GPU_PAGE_PERM_READ) == 0u) &&
        ops_.on_protect != nullptr) {
        ops_.on_protect(ops_.user_data, address, size, perm_flags);
    }
}

namespace {

class CoalescedPermRuns {
public:
    CoalescedPermRuns(uint32_t initial_perms,
                      void (*emit)(void*, uint64_t, uint64_t, uint32_t), void* ctx) noexcept
        : perms_{initial_perms}, emit_{emit}, ctx_{ctx} {}

    ~CoalescedPermRuns() {
        Flush();
    }

    void Step(std::size_t page, uint32_t now_perms, bool changed) {
        if (now_perms != perms_) {
            Flush();
            perms_ = now_perms;
        } else if (pages_ != 0u) {
            ++potential_;
        }
        if (changed) {
            if (pages_ == 0u) {
                begin_ = page;
                potential_ = 1u;
            }
            pages_ = potential_;
        }
    }

    void Flush() {
        if (pages_ != 0u) {
            emit_(ctx_, static_cast<uint64_t>(begin_) << kPageShift,
                  static_cast<uint64_t>(pages_) << kPageShift, perms_);
            pages_ = 0u;
            potential_ = 0u;
        }
    }

private:
    uint32_t perms_;
    void (*emit_)(void*, uint64_t, uint64_t, uint32_t);
    void* ctx_;
    std::size_t begin_{0};
    std::size_t pages_{0};
    std::size_t potential_{0};
};

uint8_t UpdateWatcherCount(uint8_t& slot, bool enable, bool for_reads, bool& toggled) noexcept {
    if (for_reads) {
        if (enable) {
            const bool was_set = (slot & kReadWatcherBit) != 0u;
            slot |= kReadWatcherBit;
            toggled = !was_set;
        } else {
            const bool was_set = (slot & kReadWatcherBit) != 0u;
            slot &= kWriteWatchersMask;
            toggled = was_set;
        }
    } else {
        const uint8_t prev = slot & kWriteWatchersMask;
        if (enable) {
            if (prev < kWriteWatchersMask) {
                ++slot;
            }
            toggled = (prev == 0u);
        } else {
            if (prev > 0u) {
                --slot;
            }
            toggled = (prev == 1u);
        }
    }
    return slot;
}

} // namespace

void PageWatchEngine::WatchWrites(uint64_t address, uint64_t size, bool enable) {
    if (watchers_ == nullptr || locks_ == nullptr || size == 0ull ||
        address >= (uint64_t{1} << kAddressBits)) {
        return;
    }
    const uint64_t max_addr = uint64_t{1} << kAddressBits;
    const uint64_t clamped_end =
        (size > max_addr - address) ? max_addr : (address + size);
    std::size_t page = static_cast<std::size_t>(address >> kPageShift);
    const std::size_t end =
        static_cast<std::size_t>((clamped_end + kPageSize - 1ull) >> kPageShift);
    if (page >= end) {
        return;
    }

    RangeLockSpan lock_guard{locks_ + (page / kPagesPerRegion),
                             locks_ + ((end + kPagesPerRegion - 1u) / kPagesPerRegion)};
    auto thunk = [](void* self, uint64_t a, uint64_t s, uint32_t p) {
        static_cast<PageWatchEngine*>(self)->ApplyPermissionRun(a, s, p);
    };
    CoalescedPermRuns runs{ComputePagePerms(watchers_[page]), thunk, this};
    for (; page != end; ++page) {
        bool toggled = false;
        const uint8_t updated = UpdateWatcherCount(watchers_[page], enable, false, toggled);
        runs.Step(page, ComputePagePerms(updated), toggled);
    }
}

void PageWatchEngine::WatchImageTraps(uint64_t address, uint64_t size, bool enable) {
    if (locks_ == nullptr || size == 0ull || address >= (uint64_t{1} << kAddressBits)) {
        return;
    }
    std::call_once(image_watchers_once_, [this] {
        image_watchers_ = ReserveZeroPages<uint16_t>(kNumPages);
    });
    if (image_watchers_ == nullptr) {
        return;
    }
    const uint64_t max_addr = uint64_t{1} << kAddressBits;
    const uint64_t clamped_end =
        (size > max_addr - address) ? max_addr : (address + size);
    std::size_t page = static_cast<std::size_t>(address >> kPageShift);
    const std::size_t end =
        static_cast<std::size_t>((clamped_end + kPageSize - 1ull) >> kPageShift);
    if (page >= end) {
        return;
    }

    ChunkEpochCore::Instance().BeginTrapChange();
    {
        RangeLockSpan lock_guard{locks_ + (page / kPagesPerRegion),
                                 locks_ + ((end + kPagesPerRegion - 1u) / kPagesPerRegion)};
        std::size_t run_begin = 0u;
        std::size_t run_pages = 0u;
        const auto flush = [&] {
            if (run_pages != 0u && ops_.on_image_trap != nullptr) {
                ops_.on_image_trap(ops_.user_data, static_cast<uint64_t>(run_begin) << kPageShift,
                                   static_cast<uint64_t>(run_pages) << kPageShift,
                                   enable ? 1u : 0u);
            }
            run_pages = 0u;
        };
        for (; page != end; ++page) {
            uint16_t& cnt = image_watchers_[page];
            if (enable) {
                if (cnt++ != 0u) {
                    continue;
                }
            } else {
                if (cnt == 0u || --cnt != 0u) {
                    continue;
                }
            }
            if (run_pages != 0u && run_begin + run_pages == page) {
                ++run_pages;
            } else {
                flush();
                run_begin = page;
                run_pages = 1u;
            }
        }
        flush();
    }
    ChunkEpochCore::Instance().EndTrapChange();
}

void PageWatchEngine::WatchImage(uint64_t address, uint64_t size, bool enable) {
    WatchWrites(address, size, enable);
    if (image_traps_enabled_) {
        WatchImageTraps(address, size, enable);
    }
}

void PageWatchEngine::WatchRegion(uint64_t region_base, const RegionPages& mask, bool enable,
                                  bool for_reads) {
    if (watchers_ == nullptr || locks_ == nullptr ||
        region_base >= (uint64_t{1} << kAddressBits)) {
        return;
    }
    const auto first = mask.FirstRange();
    const auto last = mask.LastRange();
    if (first.first >= first.second) {
        return;
    }
    if (first == last && !for_reads) {
        WatchWrites(region_base + (static_cast<uint64_t>(first.first) << kPageShift),
                    static_cast<uint64_t>(first.second - first.first) << kPageShift, enable);
        return;
    }
    const std::size_t base_page = static_cast<std::size_t>(region_base >> kPageShift);
    std::scoped_lock lk{locks_[base_page / kPagesPerRegion]};
    auto thunk = [](void* self, uint64_t a, uint64_t s, uint32_t p) {
        static_cast<PageWatchEngine*>(self)->ApplyPermissionRun(a, s, p);
    };
    CoalescedPermRuns runs{ComputePagePerms(watchers_[base_page + first.first]), thunk, this};
    for (std::size_t p = first.first; p < last.second; ++p) {
        uint8_t& slot = watchers_[base_page + p];
        if (!mask.Get(p)) {
            runs.Step(base_page + p, ComputePagePerms(slot), false);
            continue;
        }
        bool toggled = false;
        const uint8_t updated = UpdateWatcherCount(slot, enable, for_reads, toggled);
        runs.Step(base_page + p, ComputePagePerms(updated), toggled);
    }
}

uint32_t PageWatchEngine::QueryPageWatchers(uint64_t address) const noexcept {
    if (watchers_ == nullptr || address >= (uint64_t{1} << kAddressBits)) {
        return 0u;
    }
    return watchers_[address >> kPageShift];
}

/* --- 3. DirtyTrackerEngine -------------------------------------------------------------------- */

void DirtyTrackerEngine::Region::Reset(PageWatchEngine* w, uint64_t region_base) {
    watch = w;
    base = region_base;
    ChunkEpochCore::Instance().BumpCpuChangeEpoch();
    ChunkEpochCore::Instance().Bump(base, kRegionSize);
    cpu.Fill();
    gpu.Clear();
    writable.Fill();
    readable.Fill();
    write_faults.fill(0u);
    hot.Clear();
    num_hot = 0u;
}

bool DirtyTrackerEngine::Region::Pages(int64_t offset, int64_t size, std::size_t& first,
                                       std::size_t& last) noexcept {
    first = static_cast<std::size_t>(std::max<int64_t>(offset, 0)) / kPageSize;
    last = (static_cast<std::size_t>(std::max<int64_t>(offset + size, 0)) + kPageSize - 1u) /
           kPageSize;
    last = std::min(last, kPagesPerRegion);
    return first < last;
}

bool DirtyTrackerEngine::Region::Modified(bool gpu_side, uint64_t offset,
                                          uint64_t size) const noexcept {
    std::size_t first = 0, last = 0;
    return Pages(static_cast<int64_t>(offset), static_cast<int64_t>(size), first, last) &&
           (gpu_side ? gpu : cpu).AnyInRange(first, last);
}

bool DirtyTrackerEngine::Region::FullyModified(bool gpu_side, uint64_t offset,
                                               uint64_t size) const noexcept {
    std::size_t first = 0, last = 0;
    return !Pages(static_cast<int64_t>(offset), static_cast<int64_t>(size), first, last) ||
           (gpu_side ? gpu : cpu).AllInRange(first, last);
}

void DirtyTrackerEngine::Region::SyncWatch(bool enable, bool for_reads) {
    const RegionPages diff = for_reads ? ((~gpu) ^ readable) : (cpu ^ writable);
    if (diff.None()) {
        return;
    }
    if (for_reads) {
        readable = ~gpu;
    } else {
        writable = cpu;
    }
    if (watch != nullptr) {
        watch->WatchRegion(base, diff, enable, for_reads);
    }
}

void DirtyTrackerEngine::Region::CountWriteFaults(std::size_t first, std::size_t last,
                                                  const BineGpuDirtyTrackerConfig& cfg) {
    static constexpr uint8_t kHotFaultThreshold = 2u;
    for (std::size_t p = first; p < last; ++p) {
        if (writable.Get(p)) {
            continue;
        }
        if (cfg.tracker_faults_counter != nullptr) {
            AtomicU64(*cfg.tracker_faults_counter).fetch_add(1ull, std::memory_order_relaxed);
        }
        if (cfg.hot_pages_enabled == 0u) {
            continue;
        }
        if (write_faults[p] < kHotFaultThreshold) {
            ++write_faults[p];
            continue;
        }
        if (!hot.Get(p)) {
            if (num_hot == 0u) {
                hot_since = std::chrono::steady_clock::now();
            }
            hot.Set(p);
            ++num_hot;
            if (cfg.hot_pages_counter != nullptr) {
                AtomicU64(*cfg.hot_pages_counter).fetch_add(1ull, std::memory_order_relaxed);
            }
        }
    }
}

void DirtyTrackerEngine::Region::KeepHotPagesModified(std::size_t first, std::size_t last,
                                                      const BineGpuDirtyTrackerConfig& cfg) {
    if (num_hot == 0u) {
        return;
    }
    static constexpr auto kHotPeriod = std::chrono::seconds{20};
    if (cfg.hot_pages_enabled == 0u || (std::chrono::steady_clock::now() - hot_since) > kHotPeriod) {
        if (cfg.hot_pages_counter != nullptr) {
            AtomicU64(*cfg.hot_pages_counter).fetch_sub(num_hot, std::memory_order_relaxed);
        }
        hot.Clear();
        write_faults.fill(0u);
        num_hot = 0u;
        return;
    }
    ChunkEpochCore::Instance().BumpCpuChangeEpoch();
    ChunkEpochCore::Instance().Bump(base + first * kPageSize, (last - first) * kPageSize);
    cpu |= RegionPages{hot, first, last};
}

void DirtyTrackerEngine::Region::ApplyChange(uint64_t address, uint64_t size, bool gpu_side,
                                             bool set_modified,
                                             const BineGpuDirtyTrackerConfig& cfg) {
    std::size_t first = 0, last = 0;
    if (!Pages(static_cast<int64_t>(address - base), static_cast<int64_t>(size), first, last)) {
        return;
    }
    if (!gpu_side && set_modified) {
        ChunkEpochCore::Instance().BumpCpuChangeEpoch();
        ChunkEpochCore::Instance().Bump(base + first * kPageSize, (last - first) * kPageSize);
        CountWriteFaults(first, last, cfg);
    }
    RegionPages& bits = gpu_side ? gpu : cpu;
    if (set_modified) {
        bits.SetRange(first, last);
    } else {
        bits.UnsetRange(first, last);
    }
    if (!gpu_side) {
        SyncWatch(!set_modified, false);
    } else if (cfg.readbacks_mode == BINE_GPU_READBACKS_PRECISE) {
        SyncWatch(set_modified, true);
    }
}

void DirtyTrackerEngine::Region::ExtendFault(uint64_t window, uint64_t size) {
    std::size_t first = 0, last = 0;
    if (!Pages(static_cast<int64_t>(window - base), static_cast<int64_t>(size), first, last)) {
        return;
    }
    const RegionPages extra{~(gpu | writable), first, last};
    if (extra.None()) {
        return;
    }
    ChunkEpochCore::Instance().BumpCpuChangeEpoch();
    ChunkEpochCore::Instance().Bump(base + first * kPageSize, (last - first) * kPageSize);
    cpu |= extra;
    SyncWatch(false, false);
}

void DirtyTrackerEngine::Region::WalkModified(uint64_t address, int64_t size, bool gpu_side,
                                              bool clear_bits,
                                              const BineGpuDirtyTrackerConfig& cfg,
                                              BineGpuRangeVisitorFn fn, void* user_data) {
    std::size_t first = 0, last = 0;
    if (!Pages(static_cast<int64_t>(address - base), size, first, last)) {
        return;
    }
    RegionPages& bits = gpu_side ? gpu : cpu;
    if (!gpu_side && !bits.AnyInRange(first, last) && cfg.early_exit_enabled != 0u) {
        return;
    }
    const RegionPages snapshot{bits, first, last};
    if (clear_bits) {
        bits.UnsetRange(first, last);
        if (!gpu_side) {
            KeepHotPagesModified(first, last, cfg);
            SyncWatch(true, false);
        } else if (cfg.readbacks_mode != BINE_GPU_READBACKS_DISABLED) {
            SyncWatch(false, true);
        }
    }
    if (fn != nullptr) {
        for (const auto& [start, stop] : snapshot) {
            fn(user_data, base + start * kPageSize, (stop - start) * kPageSize);
        }
    }
}

DirtyTrackerEngine::DirtyTrackerEngine(PageWatchEngine* watch,
                                       const BineGpuDirtyTrackerConfig& config)
    : watch_{watch},
      regions_{std::make_unique<std::atomic<Region*>[]>(kNumRegions)} {
    config_.Store(config);
}

void DirtyTrackerEngine::UpdateConfig(const BineGpuDirtyTrackerConfig& config) noexcept {
    config_.Store(config);
}

DirtyTrackerEngine::Region* DirtyTrackerEngine::GetOrCreateRegion(std::size_t index) {
    std::scoped_lock lk{create_mutex_};
    if (Region* existing = regions_[index].load(std::memory_order_relaxed)) {
        return existing;
    }
    if (pool_used_ == kRegionsPerBlock || blocks_.empty()) {
        blocks_.emplace_back(std::make_unique<std::array<Region, kRegionsPerBlock>>());
        pool_used_ = 0u;
    }
    Region* slot = &(*blocks_.back())[pool_used_++];
    slot->Reset(watch_, static_cast<uint64_t>(index) << kRegionShift);
    regions_[index].store(slot, std::memory_order_release);
    return slot;
}

bool DirtyTrackerEngine::IsModified(uint64_t address, uint64_t size, bool gpu_side) {
    if (size == 0ull || address >= (uint64_t{1} << kAddressBits)) {
        return false;
    }
    std::size_t idx = static_cast<std::size_t>(address >> kRegionShift);
    uint64_t offset = address & (kRegionSize - 1ull);
    for (uint64_t rem = size; rem > 0ull && idx < kNumRegions; ++idx, offset = 0ull) {
        const uint64_t span = std::min(kRegionSize - offset, rem);
        rem -= span;
        Region* r = regions_[idx].load(std::memory_order_acquire);
        if (r == nullptr) {
            if (gpu_side) {
                continue;
            }
            r = GetOrCreateRegion(idx);
        }
        if (r->Modified(gpu_side, offset, span)) {
            return true;
        }
    }
    return false;
}

void DirtyTrackerEngine::Change(uint64_t address, uint64_t size, bool gpu_side, bool set_modified) {
    if (size == 0ull || address >= (uint64_t{1} << kAddressBits)) {
        return;
    }
    const BineGpuDirtyTrackerConfig cfg = config_.Snapshot();
    std::size_t idx = static_cast<std::size_t>(address >> kRegionShift);
    uint64_t offset = address & (kRegionSize - 1ull);
    for (uint64_t rem = size; rem > 0ull && idx < kNumRegions; ++idx, offset = 0ull) {
        const uint64_t span = std::min(kRegionSize - offset, rem);
        rem -= span;
        if (Region* r = regions_[idx].load(std::memory_order_acquire)) {
            std::scoped_lock lk{r->lock};
            r->ApplyChange(r->base + offset, span, gpu_side, set_modified, cfg);
        }
    }
}

void DirtyTrackerEngine::ExtendWriteFault(uint64_t window_addr, uint64_t size) {
    if (size == 0ull || window_addr >= (uint64_t{1} << kAddressBits)) {
        return;
    }
    std::size_t idx = static_cast<std::size_t>(window_addr >> kRegionShift);
    uint64_t offset = window_addr & (kRegionSize - 1ull);
    for (uint64_t rem = size; rem > 0ull && idx < kNumRegions; ++idx, offset = 0ull) {
        const uint64_t span = std::min(kRegionSize - offset, rem);
        rem -= span;
        if (Region* r = regions_[idx].load(std::memory_order_acquire)) {
            std::scoped_lock lk{r->lock};
            r->ExtendFault(r->base + offset, span);
        }
    }
}

void DirtyTrackerEngine::Invalidate(uint64_t address, uint64_t size, BineGpuActionFn on_flush,
                                    void* user_data) {
    if (size == 0ull || address >= (uint64_t{1} << kAddressBits)) {
        return;
    }
    const BineGpuDirtyTrackerConfig cfg = config_.Snapshot();
    std::size_t idx = static_cast<std::size_t>(address >> kRegionShift);
    uint64_t offset = address & (kRegionSize - 1ull);
    for (uint64_t rem = size; rem > 0ull && idx < kNumRegions; ++idx, offset = 0ull) {
        const uint64_t span = std::min(kRegionSize - offset, rem);
        rem -= span;
        Region* r = regions_[idx].load(std::memory_order_acquire);
        if (r == nullptr) {
            continue;
        }
        bool need_flush = false;
        {
            std::scoped_lock lk{r->lock};
            need_flush = (cfg.readbacks_mode != BINE_GPU_READBACKS_DISABLED) &&
                         r->Modified(true, offset, span);
            if (!need_flush) {
                r->ApplyChange(r->base + offset, span, false, true, cfg);
            }
        }
        if (need_flush && on_flush != nullptr) {
            on_flush(user_data);
        }
    }
}

void DirtyTrackerEngine::ForEachUpload(uint64_t address, uint64_t size, bool is_written,
                                       BineGpuRangeVisitorFn on_range, BineGpuActionFn on_upload,
                                       void* user_data) {
    if (size == 0ull || address >= (uint64_t{1} << kAddressBits)) {
        if (on_upload != nullptr) {
            on_upload(user_data);
        }
        return;
    }
    const BineGpuDirtyTrackerConfig cfg = config_.Snapshot();
    const bool lock_free = (cfg.lock_free_upload_check != 0u);
    if (is_written && lock_free) {
        bool unsettled = false;
        std::size_t idx = static_cast<std::size_t>(address >> kRegionShift);
        uint64_t offset = address & (kRegionSize - 1ull);
        for (uint64_t rem = size; rem > 0ull && idx < kNumRegions; ++idx, offset = 0ull) {
            const uint64_t span = std::min(kRegionSize - offset, rem);
            rem -= span;
            Region* r = regions_[idx].load(std::memory_order_acquire);
            if (r == nullptr) {
                r = GetOrCreateRegion(idx);
            }
            if (r->Modified(false, offset, span) || !r->FullyModified(true, offset, span)) {
                unsettled = true;
                break;
            }
        }
        if (!unsettled) {
            if (on_upload != nullptr) {
                on_upload(user_data);
            }
            return;
        }
    }

    struct SpinLockListGuard {
        std::vector<Region*> locked;
        ~SpinLockListGuard() {
            for (auto it = locked.rbegin(); it != locked.rend(); ++it) {
                (*it)->lock.unlock();
            }
        }
    } written_locks;

    {
        std::size_t idx = static_cast<std::size_t>(address >> kRegionShift);
        uint64_t offset = address & (kRegionSize - 1ull);
        for (uint64_t rem = size; rem > 0ull && idx < kNumRegions; ++idx, offset = 0ull) {
            const uint64_t span = std::min(kRegionSize - offset, rem);
            rem -= span;
            Region* r = regions_[idx].load(std::memory_order_acquire);
            if (r == nullptr) {
                r = GetOrCreateRegion(idx);
            }
            if (!is_written && lock_free && !r->Modified(false, offset, span)) {
                continue;
            }
            if (is_written) {
                r->lock.lock();
                written_locks.locked.push_back(r);
                r->WalkModified(r->base + offset, static_cast<int64_t>(span), false, true, cfg,
                                on_range, user_data);
            } else {
                std::scoped_lock lk{r->lock};
                r->WalkModified(r->base + offset, static_cast<int64_t>(span), false, true, cfg,
                                on_range, user_data);
            }
        }
    }

    if (on_upload != nullptr) {
        on_upload(user_data);
    }
    if (!is_written) {
        return;
    }
    ChunkEpochCore::Instance().BumpGpuWriteEpoch();
    std::size_t idx = static_cast<std::size_t>(address >> kRegionShift);
    uint64_t offset = address & (kRegionSize - 1ull);
    for (uint64_t rem = size; rem > 0ull && idx < kNumRegions; ++idx, offset = 0ull) {
        const uint64_t span = std::min(kRegionSize - offset, rem);
        rem -= span;
        if (Region* r = regions_[idx].load(std::memory_order_acquire)) {
            r->ApplyChange(r->base + offset, span, true, true, cfg);
        }
    }
}

void DirtyTrackerEngine::ForEachDownload(uint64_t address, uint64_t size, bool clear_modified,
                                         BineGpuRangeVisitorFn on_range, void* user_data) {
    if (size == 0ull || address >= (uint64_t{1} << kAddressBits)) {
        return;
    }
    const BineGpuDirtyTrackerConfig cfg = config_.Snapshot();
    std::size_t idx = static_cast<std::size_t>(address >> kRegionShift);
    uint64_t offset = address & (kRegionSize - 1ull);
    for (uint64_t rem = size; rem > 0ull && idx < kNumRegions; ++idx, offset = 0ull) {
        const uint64_t span = std::min(kRegionSize - offset, rem);
        rem -= span;
        if (Region* r = regions_[idx].load(std::memory_order_acquire)) {
            std::scoped_lock lk{r->lock};
            r->WalkModified(r->base + offset, static_cast<int64_t>(span), true, clear_modified,
                            cfg, on_range, user_data);
        }
    }
}

/* --- 4. WriteTicksEngine ---------------------------------------------------------------------- */

WriteTicksEngine::SparseTable::SparseTable(uint64_t page_shift)
    : shift{page_shift},
      leaves(static_cast<std::size_t>((uint64_t{1} << (kAddressBits - page_shift)) >> kLeafBits)) {}

WriteTicksEngine::SparseTable::~SparseTable() {
    for (auto& slot : leaves) {
        delete[] slot.load(std::memory_order_relaxed);
    }
}

WriteTicksEngine::WriteTicksEngine(bool precise_granules) : precise_{precise_granules} {
    if (precise_) {
        granules_ = std::vector<std::atomic<uint64_t>>(std::size_t{1} << kGranuleBits);
    }
}

WriteTicksEngine::~WriteTicksEngine() = default;

namespace {

constexpr uint64_t GranuleSlot(uint64_t granule, uint64_t bits) noexcept {
    return (granule * 0x9E3779B97F4A7C15ull) >> (64u - bits);
}

constexpr uint64_t HashNoteTuple(uint64_t address, uint64_t size, uint64_t tick) noexcept {
    uint64_t h = address ^ (size * 0x9E3779B97F4A7C15ull) ^ (tick * 0xBF58476D1CE4E5B9ull);
    return h == 0ull ? 1ull : h;
}

inline void AtomicMax(std::atomic<uint64_t>& slot, uint64_t tick) noexcept {
    uint64_t cur = slot.load(std::memory_order_relaxed);
    while (cur < tick &&
           !slot.compare_exchange_weak(cur, tick, std::memory_order_release,
                                       std::memory_order_relaxed)) {
    }
}

constexpr bool ValidAddressRange(uint64_t address, uint64_t size) noexcept {
    constexpr uint64_t kLimit = uint64_t{1} << kAddressBits;
    return size != 0ull && address < kLimit && size <= kLimit - address;
}

} // namespace

void WriteTicksEngine::NotePages(uint64_t address, uint64_t size, uint64_t tick) {
    if (!ValidAddressRange(address, size)) {
        return;
    }
    const uint64_t digest = HashNoteTuple(address, size, tick);
    if (last_note_digest_.load(std::memory_order_acquire) == digest) {
        return;
    }
    ChunkEpochCore::Instance().BumpGpuWriteEpoch();
    SparseTable& tbl = (size <= kFineLimit) ? fine_ : coarse_;
    const uint64_t last_page = (address + size - 1ull) >> tbl.shift;
    for (uint64_t page = address >> tbl.shift; page <= last_page; ++page) {
        std::atomic<uint64_t>* leaf = tbl.Leaf(page);
        if (leaf == nullptr) {
            std::scoped_lock lk{leaf_mutex_};
            leaf = tbl.Leaf(page);
            if (leaf == nullptr) {
                leaf = new std::atomic<uint64_t>[kLeafSize]{};
                tbl.leaves[page >> kLeafBits].store(leaf, std::memory_order_release);
            }
        }
        AtomicMax(leaf[page & kLeafMask], tick);
    }
    last_note_digest_.store(digest, std::memory_order_release);
}

uint64_t WriteTicksEngine::NewestPages(uint64_t address, uint64_t size) const noexcept {
    if (!ValidAddressRange(address, size)) {
        return 0ull;
    }
    uint64_t newest = 0ull;
    for (const SparseTable* tbl : {&fine_, &coarse_}) {
        const uint64_t last_page = (address + size - 1ull) >> tbl->shift;
        for (uint64_t page = address >> tbl->shift; page <= last_page; ++page) {
            if (const std::atomic<uint64_t>* leaf = tbl->Leaf(page)) {
                newest = std::max(newest, leaf[page & kLeafMask].load(std::memory_order_acquire));
            } else {
                page |= kLeafMask;
            }
        }
    }
    return newest;
}

void WriteTicksEngine::Note(uint64_t address, uint64_t size, uint64_t tick) {
    if (!ValidAddressRange(address, size)) {
        return;
    }
    if (precise_ && size <= kSmallLimit) {
        const uint64_t last_g = (address + size - 1ull) >> kGranuleShift;
        for (uint64_t g = address >> kGranuleShift; g <= last_g; ++g) {
            AtomicMax(granules_[static_cast<std::size_t>(GranuleSlot(g, kGranuleBits))], tick);
        }
    }
    NotePages(address, size, tick);
}

uint64_t WriteTicksEngine::Newest(uint64_t address, uint64_t size) const noexcept {
    if (!ValidAddressRange(address, size)) {
        return 0ull;
    }
    const uint64_t page_tick = NewestPages(address, size);
    if (!precise_ || page_tick == 0ull || size > kSmallLimit) {
        return page_tick;
    }
    uint64_t newest_g = 0ull;
    const uint64_t last_g = (address + size - 1ull) >> kGranuleShift;
    for (uint64_t g = address >> kGranuleShift; g <= last_g; ++g) {
        newest_g = std::max(
            newest_g,
            granules_[static_cast<std::size_t>(GranuleSlot(g, kGranuleBits))].load(
                std::memory_order_acquire));
    }
    return std::min(newest_g, page_tick);
}

} // namespace BineCore::Memory
