// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine textures: platform-neutral XXH3-64 content-key .dds / .png texture replacement & dump engine.
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "bine/gpu_resources_abi.h"
#include "vulkan/vk_common.h"

namespace BineCore::Textures {

struct LoadedReplacementTexture {
    vk::Format format{vk::Format::eUndefined};
    uint32_t width{0};
    uint32_t height{0};
    uint32_t levels{0};
    uint64_t total_bytes{0};
    bool from_png{false};
    std::string path;
    std::vector<std::vector<uint8_t>> mips;
    std::vector<BineGpuReplacedMipSlice> mip_slices;

    void RebuildSlices() {
        mip_slices.resize(mips.size());
        for (std::size_t i = 0; i < mips.size(); ++i) {
            mip_slices[i].data = mips[i].data();
            mip_slices[i].size = mips[i].size();
        }
    }
};

class TexReplaceEngine {
public:
    static TexReplaceEngine& Instance() noexcept;

    int32_t Configure(const BineGpuTexReplaceConfig& config);
    [[nodiscard]] bool IsEnabled() const noexcept {
        return enabled_.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool IsDumpEnabled() const noexcept {
        return dump_enabled_.load(std::memory_order_acquire);
    }
    [[nodiscard]] uint64_t Generation() const noexcept {
        return generation_.load(std::memory_order_acquire);
    }

    static void MakeKey(uint32_t format, uint32_t width, uint32_t height,
                        const uint8_t* level0_bytes, uint64_t level0_size,
                        BineGpuTexReplaceKey& out_key) noexcept;
    static std::string FormatStem(const BineGpuTexReplaceKey& key);

    bool Lookup(const BineGpuTexReplaceKey& key, BineGpuReplacedTextureView& out_view);
    bool LoadFile(const char* file_path, BineGpuReplacedTextureView& out_view);
    void ReleaseView(const void* view_handle) noexcept;

    void Poll(double now_seconds);
    bool ShouldDump(const char* stem);
    void NoteRejected(const BineGpuTexReplaceKey& key, const char* why);

    static bool IsDdsDumpable(vk::Format fmt, uint32_t width, uint32_t height,
                              uint32_t* out_level0_bytes) noexcept;
    static bool WriteDdsFile(const char* out_path, vk::Format fmt, uint32_t width, uint32_t height,
                             const uint8_t* pixels, uint32_t byte_len);

private:
    struct FileSig {
        int64_t mtime{0};
        uint64_t size{0};
        bool operator==(const FileSig&) const noexcept = default;
    };

    void ScanLocked(bool initial);
    const void* RetainViewLocked(std::shared_ptr<const LoadedReplacementTexture> tex,
                                 BineGpuReplacedTextureView& out_view);

    struct RetainedEntry {
        std::shared_ptr<const LoadedReplacementTexture> tex;
        uint32_t refs{0};
    };

    std::atomic<bool> enabled_{false};
    std::atomic<bool> apply_enabled_{false};
    std::atomic<bool> dump_enabled_{false};
    std::atomic<uint64_t> generation_{0ull};

    std::mutex mutex_;
    std::filesystem::path user_dir_{"user"};
    std::vector<std::filesystem::path> roots_;
    std::unordered_map<std::string, std::filesystem::path> files_;
    std::unordered_map<std::string, FileSig> signatures_;
    std::unordered_set<std::string> dirty_;
    std::unordered_map<std::string, std::shared_ptr<const LoadedReplacementTexture>> loaded_;
    std::unordered_set<std::string> dumped_;
    std::unordered_set<std::string> rejected_;
    std::unordered_map<const void*, RetainedEntry> retained_;
    double last_poll_{0.0};
};

} // namespace BineCore::Textures
