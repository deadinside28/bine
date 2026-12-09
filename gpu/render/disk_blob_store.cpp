// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "render/disk_blob_store.h"

#include <string>
#include <system_error>

#include <fmt/format.h>

#include "common/io_file.h"
#include "common/logging/log.h"
#include "common/thread.h"

namespace BineCore::Render {

namespace {

std::string NormalizeExtension(std::string_view ext) {
    if (ext.empty()) {
        return ".blob";
    }
    if (ext.front() == '.') {
        return std::string{ext};
    }
    std::string out = ".";
    out.append(ext);
    return out;
}

} // namespace

DiskBlobStore::~DiskBlobStore() {
    Close();
}

bool DiskBlobStore::Open(std::filesystem::path dir) {
    if (opened_) {
        return true;
    }
    if (dir.empty()) {
        return false;
    }
    dir_ = std::move(dir);
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);
    if (ec) {
        return false;
    }
    writer_ = std::jthread([this](std::stop_token stop) { WriterLoop(stop); });
    opened_ = true;
    return true;
}

void DiskBlobStore::Close() {
    if (!opened_) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock{mutex_};
        writer_.request_stop();
        cv_.notify_all();
    }
    if (writer_.joinable()) {
        writer_.join();
    }
    opened_ = false;
    LOG_INFO(Render_Vulkan, "Pipeline cache written");
}

std::filesystem::path DiskBlobStore::PathOf(std::string_view ext, std::string_view key) const {
    std::string filename{key};
    filename += NormalizeExtension(ext);
    return dir_ / filename;
}

bool DiskBlobStore::Save(std::string_view ext, std::string_view key, std::span<const u8> bytes) {
    if (!opened_ || key.empty()) {
        return false;
    }
    WriteEntry entry{
        .bytes = std::vector<u8>(bytes.begin(), bytes.end()),
        .path = PathOf(ext, key),
    };
    {
        std::scoped_lock guard{mutex_};
        queue_.push_back(std::move(entry));
    }
    cv_.notify_one();
    return true;
}

void DiskBlobStore::WriterLoop(std::stop_token stop) {
    Common::SetCurrentThreadName("bine:PipeCacheIO");
    std::unique_lock guard{mutex_};
    while (true) {
        cv_.wait(guard, stop, [&] { return !queue_.empty(); });
        if (queue_.empty()) {
            return;
        }
        WriteEntry next = std::move(queue_.front());
        queue_.pop_front();
        guard.unlock();
        WriteFile(next);
        guard.lock();
    }
}

void DiskBlobStore::WriteFile(const WriteEntry& write) {
    auto tmp_path = write.path;
    tmp_path += ".tmp";
    bool ok = false;
    {
        const Common::FS::IOFile out{tmp_path, Common::FS::FileAccessMode::Create};
        ok = out.IsOpen() && out.Write(write.bytes) == write.bytes.size();
    }
    std::error_code ec;
    if (ok) {
        std::filesystem::rename(tmp_path, write.path, ec);
    }
    if (!ok || ec) {
        LOG_ERROR(Render_Vulkan, "Failed to write {}", write.path.string());
        std::filesystem::remove(tmp_path, ec);
    }
}

bool DiskBlobStore::Load(std::string_view ext, std::string_view key, BineGpuBlobVisitFn visit_fn,
                         void* user_data) const {
    if (!opened_ || key.empty()) {
        return false;
    }
    const Common::FS::IOFile in{PathOf(ext, key), Common::FS::FileAccessMode::Read};
    if (!in.IsOpen()) {
        return false;
    }
    std::vector<u8> buf(static_cast<std::size_t>(in.GetSize()));
    if (!buf.empty() && in.Read(buf) != buf.size()) {
        return false;
    }
    if (visit_fn != nullptr) {
        visit_fn(user_data, buf.data(), static_cast<uint64_t>(buf.size()));
    }
    return true;
}

void DiskBlobStore::ForEach(std::string_view ext, BineGpuBlobVisitFn visit_fn,
                            void* user_data) const {
    if (!opened_ || visit_fn == nullptr) {
        return;
    }
    const std::string target_ext = NormalizeExtension(ext);
    std::error_code ec;
    for (const auto& item : std::filesystem::directory_iterator{dir_, ec}) {
        if (item.path().extension() != target_ext) {
            continue;
        }
        const Common::FS::IOFile in{item.path(), Common::FS::FileAccessMode::Read};
        if (!in.IsOpen()) {
            continue;
        }
        std::vector<u8> buf(static_cast<std::size_t>(in.GetSize()));
        if (!buf.empty() && in.Read(buf) != buf.size()) {
            continue;
        }
        visit_fn(user_data, buf.data(), static_cast<uint64_t>(buf.size()));
    }
}

void DiskBlobStore::Clear() {
    if (!opened_) {
        return;
    }
    {
        std::unique_lock guard{mutex_};
        queue_.clear();
    }
    std::error_code ec;
    u64 removed = 0;
    u64 kept = 0;
    const auto previous = dir_ / "previous";
    std::filesystem::remove_all(previous, ec);
    std::filesystem::create_directories(previous, ec);
    for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
        const auto ext = entry.path().extension();
        if (ext == ".in" || ext == ".v2in") {
            continue;
        }
        if (!entry.is_regular_file(ec)) {
            continue;
        }
        if (ext == ".meta" || ext == ".key" || ext == ".v2") {
            std::filesystem::rename(entry.path(), previous / entry.path().filename(), ec);
            if (!ec) {
                ++kept;
                continue;
            }
        }
        if (std::filesystem::remove(entry.path(), ec)) {
            ++removed;
        }
    }
    if (kept == 0) {
        std::filesystem::remove_all(previous, ec);
    }
    std::filesystem::remove_all(dir_ / "import", ec);
    std::filesystem::remove_all(dir_ / "import.tmp", ec);
    LOG_WARNING(Render_Vulkan, "Pipeline cache cleared ({} files): it is rebuilt for this build{}",
                removed,
                kept ? fmt::format(" ({} metadata and pipeline files kept in previous/ for the "
                                   "shader recipe import)",
                                   kept)
                     : std::string{});
}

} // namespace BineCore::Render
