// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine memory: platform-neutral ChunkEpoch, PageWatch, DirtyTracker, and WriteTicks engines.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "bine/gpu_resources_abi.h"
#include "memory/page_bits.h"
#include "memory/page_lock.h"

namespace BineCore::Memory {

inline constexpr uint32_t kPageShift = 12u;
inline constexpr uint64_t kPageSize = uint64_t{1} << kPageShift;
inline constexpr uint32_t kRegionShift = 22u;
inline constexpr uint64_t kRegionSize = uint64_t{1} << kRegionShift;
inline constexpr std::size_t kPagesPerRegion = static_cast<std::size_t>(kRegionSize / kPageSize);
inline constexpr uint32_t kAddressBits = 40u;
inline constexpr std::size_t kNumPages = std::size_t{1} << (kAddressBits - kPageShift);
inline constexpr std::size_t kNumRegions = std::size_t{1} << (kAddressBits - kRegionShift);

using RegionPages = PageBits<kPagesPerRegion>;

/* --- 1. ChunkEpochCore (zero TLS, shared cacheline POD) --------------------------------------- */

class ChunkEpochCore {
public:
    static constexpr uint32_t kChunkShift = 16u;
    static constexpr uint64_t kAddressLimit = uint64_t{1} << 40;
    static constexpr uint64_t kNumSlots = kAddressLimit >> kChunkShift;

    static ChunkEpochCore& Instance() noexcept;

    int32_t Init(const BineGpuChunkEpochConfig& config, const BineGpuChunkEpochOps* ops);
    [[nodiscard]] BineGpuChunkEpochSharedState* SharedState() noexcept {
        return &shared_;
    }

    void Bump(uint64_t address, uint64_t size) noexcept;
    void BumpFromUntrappedRuntime(uint64_t address, uint64_t size) noexcept;
    [[nodiscard]] bool IsTrapped(uint64_t address, uint64_t size) const noexcept;
    void BeginTrapChange() noexcept;
    void EndTrapChange() noexcept;

    void BumpCpuChangeEpoch() noexcept;
    void BumpGpuWriteEpoch() noexcept;
    void BumpImageStateEpoch() noexcept;

private:
    ChunkEpochCore();

    alignas(64) BineGpuChunkEpochSharedState shared_{};
    std::mutex init_mutex_;
    BineGpuChunkEpochConfig config_{};
    BineGpuChunkEpochOps ops_{};
    bool initialized_{false};
};

/* --- 2. PageWatchEngine ----------------------------------------------------------------------- */

class PageWatchEngine {
public:
    PageWatchEngine(const BineGpuPageWatchConfig& config, const BineGpuPageWatchOps& ops);
    ~PageWatchEngine();

    PageWatchEngine(const PageWatchEngine&) = delete;
    PageWatchEngine& operator=(const PageWatchEngine&) = delete;

    void WatchImage(uint64_t address, uint64_t size, bool enable);
    void WatchRegion(uint64_t region_base, const RegionPages& mask, bool enable, bool for_reads);
    [[nodiscard]] uint32_t QueryPageWatchers(uint64_t address) const noexcept;

private:
    void WatchWrites(uint64_t address, uint64_t size, bool enable);
    void WatchImageTraps(uint64_t address, uint64_t size, bool enable);
    void ApplyPermissionRun(uint64_t address, uint64_t size, uint32_t perm_flags);

    BineGpuPageWatchConfig config_{};
    BineGpuPageWatchOps ops_{};
    bool image_traps_enabled_{false};
    uint8_t* watchers_{nullptr};
    PageLock* locks_{nullptr};
    uint16_t* image_watchers_{nullptr};
    std::once_flag image_watchers_once_;
};

/* --- 3. DirtyTrackerEngine -------------------------------------------------------------------- */

class DirtyTrackerEngine {
public:
    DirtyTrackerEngine(PageWatchEngine* watch, const BineGpuDirtyTrackerConfig& config);
    ~DirtyTrackerEngine() = default;

    DirtyTrackerEngine(const DirtyTrackerEngine&) = delete;
    DirtyTrackerEngine& operator=(const DirtyTrackerEngine&) = delete;

    void UpdateConfig(const BineGpuDirtyTrackerConfig& config) noexcept;
    [[nodiscard]] bool IsModified(uint64_t address, uint64_t size, bool gpu_side);
    void Change(uint64_t address, uint64_t size, bool gpu_side, bool set_modified);
    void ExtendWriteFault(uint64_t window_addr, uint64_t size);
    void Invalidate(uint64_t address, uint64_t size, BineGpuActionFn on_flush, void* user_data);
    void ForEachUpload(uint64_t address, uint64_t size, bool is_written,
                       BineGpuRangeVisitorFn on_range, BineGpuActionFn on_upload, void* user_data);
    void ForEachDownload(uint64_t address, uint64_t size, bool clear_modified,
                         BineGpuRangeVisitorFn on_range, void* user_data);

private:
    struct Region {
        PageLock lock;
        PageWatchEngine* watch{nullptr};
        uint64_t base{0};
        RegionPages cpu{};
        RegionPages gpu{};
        RegionPages writable{};
        RegionPages readable{};
        std::array<uint8_t, kPagesPerRegion> write_faults{};
        RegionPages hot{};
        uint32_t num_hot{0};
        std::chrono::steady_clock::time_point hot_since{};

        void Reset(PageWatchEngine* w, uint64_t region_base);
        static bool Pages(int64_t offset, int64_t size, std::size_t& first,
                          std::size_t& last) noexcept;
        [[nodiscard]] bool Modified(bool gpu_side, uint64_t offset, uint64_t size) const noexcept;
        [[nodiscard]] bool FullyModified(bool gpu_side, uint64_t offset,
                                         uint64_t size) const noexcept;
        void ApplyChange(uint64_t address, uint64_t size, bool gpu_side, bool set_modified,
                         const BineGpuDirtyTrackerConfig& cfg);
        void ExtendFault(uint64_t window, uint64_t size);
        void WalkModified(uint64_t address, int64_t size, bool gpu_side, bool clear_bits,
                          const BineGpuDirtyTrackerConfig& cfg, BineGpuRangeVisitorFn fn,
                          void* user_data);
        void SyncWatch(bool enable, bool for_reads);
        void CountWriteFaults(std::size_t first, std::size_t last,
                              const BineGpuDirtyTrackerConfig& cfg);
        void KeepHotPagesModified(std::size_t first, std::size_t last,
                                  const BineGpuDirtyTrackerConfig& cfg);
    };

    static constexpr std::size_t kRegionsPerBlock = 32;

    Region* GetOrCreateRegion(std::size_t index);

    struct AtomicConfig {
        std::atomic<uint32_t> readbacks_mode{BINE_GPU_READBACKS_DISABLED};
        std::atomic<uint32_t> hot_pages_enabled{0u};
        std::atomic<uint32_t> lock_free_upload_check{1u};
        std::atomic<uint32_t> early_exit_enabled{1u};
        std::atomic<uint64_t*> tracker_faults_counter{nullptr};
        std::atomic<uint64_t*> hot_pages_counter{nullptr};

        void Store(const BineGpuDirtyTrackerConfig& cfg) noexcept {
            readbacks_mode.store(cfg.readbacks_mode, std::memory_order_relaxed);
            hot_pages_enabled.store(cfg.hot_pages_enabled, std::memory_order_relaxed);
            lock_free_upload_check.store(cfg.lock_free_upload_check, std::memory_order_relaxed);
            early_exit_enabled.store(cfg.early_exit_enabled, std::memory_order_relaxed);
            tracker_faults_counter.store(cfg.tracker_faults_counter, std::memory_order_relaxed);
            hot_pages_counter.store(cfg.hot_pages_counter, std::memory_order_relaxed);
        }

        [[nodiscard]] BineGpuDirtyTrackerConfig Snapshot() const noexcept {
            BineGpuDirtyTrackerConfig cfg{};
            bine_gpu_dirty_tracker_config_init(&cfg);
            cfg.readbacks_mode = readbacks_mode.load(std::memory_order_relaxed);
            cfg.hot_pages_enabled = hot_pages_enabled.load(std::memory_order_relaxed);
            cfg.lock_free_upload_check = lock_free_upload_check.load(std::memory_order_relaxed);
            cfg.early_exit_enabled = early_exit_enabled.load(std::memory_order_relaxed);
            cfg.tracker_faults_counter = tracker_faults_counter.load(std::memory_order_relaxed);
            cfg.hot_pages_counter = hot_pages_counter.load(std::memory_order_relaxed);
            return cfg;
        }
    };

    PageWatchEngine* watch_{nullptr};
    AtomicConfig config_{};
    std::mutex create_mutex_;
    std::vector<std::unique_ptr<std::array<Region, kRegionsPerBlock>>> blocks_;
    std::size_t pool_used_{0};
    std::unique_ptr<std::atomic<Region*>[]> regions_;
};

/* --- 4. WriteTicksEngine (zero TLS) ----------------------------------------------------------- */

class WriteTicksEngine {
public:
    explicit WriteTicksEngine(bool precise_granules);
    ~WriteTicksEngine();

    WriteTicksEngine(const WriteTicksEngine&) = delete;
    WriteTicksEngine& operator=(const WriteTicksEngine&) = delete;

    void Note(uint64_t address, uint64_t size, uint64_t tick);
    [[nodiscard]] uint64_t Newest(uint64_t address, uint64_t size) const noexcept;

private:
    static constexpr uint64_t kFineShift = 16u;
    static constexpr uint64_t kCoarseShift = 20u;
    static constexpr uint64_t kFineLimit = 16ull << 20;
    static constexpr uint64_t kLeafBits = 12u;
    static constexpr uint64_t kLeafSize = uint64_t{1} << kLeafBits;
    static constexpr uint64_t kLeafMask = kLeafSize - 1ull;
    static constexpr uint64_t kGranuleShift = 8u;
    static constexpr uint64_t kGranuleBits = 20u;
    static constexpr uint64_t kSmallLimit = 16ull << 10;

    struct SparseTable {
        explicit SparseTable(uint64_t page_shift);
        ~SparseTable();
        uint64_t shift;
        std::vector<std::atomic<std::atomic<uint64_t>*>> leaves;
        [[nodiscard]] std::atomic<uint64_t>* Leaf(uint64_t page) const noexcept {
            return leaves[page >> kLeafBits].load(std::memory_order_acquire);
        }
    };

    void NotePages(uint64_t address, uint64_t size, uint64_t tick);
    [[nodiscard]] uint64_t NewestPages(uint64_t address, uint64_t size) const noexcept;

    bool precise_{false};
    SparseTable fine_{kFineShift};
    SparseTable coarse_{kCoarseShift};
    std::mutex leaf_mutex_;
    std::atomic<uint64_t> last_note_digest_{0ull};
    std::vector<std::atomic<uint64_t>> granules_;
};

} // namespace BineCore::Memory
