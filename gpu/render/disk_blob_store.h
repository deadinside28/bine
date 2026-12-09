// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine render: async atomic `.tmp` disk blob store (`bine:PipeCacheIO`).
#pragma once

#include <condition_variable>
#include <deque>
#include <filesystem>
#include <mutex>
#include <span>
#include <string_view>
#include <thread>
#include <vector>

#include "bine/gpu_render_abi.h"
#include "common/types.h"

namespace BineCore::Render {

class DiskBlobStore {
public:
    DiskBlobStore() = default;
    ~DiskBlobStore();

    DiskBlobStore(const DiskBlobStore&) = delete;
    DiskBlobStore& operator=(const DiskBlobStore&) = delete;

    bool Open(std::filesystem::path dir);
    void Close();
    [[nodiscard]] bool IsOpened() const noexcept {
        return opened_;
    }
    void Clear();

    bool Save(std::string_view ext, std::string_view key, std::span<const u8> bytes);
    bool Load(std::string_view ext, std::string_view key, BineGpuBlobVisitFn visit_fn,
              void* user_data) const;
    void ForEach(std::string_view ext, BineGpuBlobVisitFn visit_fn, void* user_data) const;

private:
    struct WriteEntry {
        std::vector<u8> bytes{};
        std::filesystem::path path{};
    };

    static void WriteFile(const WriteEntry& entry);
    [[nodiscard]] std::filesystem::path PathOf(std::string_view ext, std::string_view key) const;
    void WriterLoop(std::stop_token stop_tok);

    std::filesystem::path dir_{};
    bool opened_ = false;
    std::mutex mutex_{};
    std::condition_variable_any cv_{};
    std::deque<WriteEntry> queue_{};
    std::jthread writer_{};
};

} // namespace BineCore::Render
