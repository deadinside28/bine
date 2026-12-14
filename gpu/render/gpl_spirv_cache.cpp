// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "render/gpl_spirv_cache.h"

#include <cstring>
#include <fstream>
#include <iterator>
#include <mutex>
#include <system_error>
#include <unordered_set>

#include <fmt/format.h>
#include <xxhash.h>

#include "common/io_file.h"
#include "common/logging/log.h"

#ifdef _WIN32
#include <process.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace BineCore::Render {

namespace {

constexpr u32 GplSpirvMagic = 0x56505347u; // "GSPV"
constexpr u32 GplSpirvFormatVersion = 1u;

#pragma pack(push, 1)
struct GplSpirvHeader {
    u32 magic = GplSpirvMagic;
    u32 version = GplSpirvFormatVersion;
    u32 v2_module_version = 0;
    u32 reserved = 0;
    u64 translator_hash = 0;
    u64 ready_flags = 0;
    u64 game_dir_stamp = 0;
    u32 entry_count = 0;
    u32 reserved2 = 0;
};

struct GplSpirvRecordHeader {
    u8 stage = 0;
    u8 sample_shading_enable = 0;
    u8 has_spec_constants = 0;
    u8 reserved = 0;
    u32 subgroup_size = 64;
    u64 pgm_hash = 0;
    u64 stage_state_hash = 0;
    u32 spirv_bytes = 0;
    u32 spec_count = 0;
};
#pragma pack(pop)
static_assert(sizeof(GplSpirvHeader) == 48);
static_assert(sizeof(GplSpirvRecordHeader) == 32);

bool HeaderMatches(const GplSpirvHeader& header, const BineGpuGplCacheKey& expected_key) noexcept {
    if (header.magic != GplSpirvMagic || header.version != GplSpirvFormatVersion) {
        return false;
    }
    if (header.v2_module_version != expected_key.v2_module_version ||
        header.translator_hash != expected_key.translator_hash ||
        header.ready_flags != expected_key.ready_flags) {
        return false;
    }
    if (expected_key.game_scan_fingerprint != 0 &&
        header.game_dir_stamp != expected_key.game_scan_fingerprint) {
        return false;
    }
    return true;
}

struct SpirvDedupKey {
    u64 pgm_hash = 0;
    u64 stage_state_hash = 0;
    u64 spec_hash = 0;
    u32 subgroup_size = 0;
    u8 stage = 0;
    u8 sample_shading_enable = 0;
    u8 has_spec_constants = 0;

    bool operator==(const SpirvDedupKey&) const noexcept = default;
};

struct SpirvDedupKeyHash {
    std::size_t operator()(const SpirvDedupKey& k) const noexcept {
        return static_cast<std::size_t>(XXH3_64bits(&k, sizeof(k)));
    }
};

SpirvDedupKey MakeSpirvDedupKey(u8 stage, bool sample_shading_enable, bool has_spec_constants,
                                u32 subgroup_size, u64 pgm_hash, u64 stage_state_hash,
                                const u32* spec_values) noexcept {
    u64 spec_hash = 0;
    if (has_spec_constants && spec_values != nullptr) {
        spec_hash = XXH3_64bits(spec_values, kGplMaxSpecConstants * sizeof(u32));
    }
    return SpirvDedupKey{
        .pgm_hash = pgm_hash,
        .stage_state_hash = stage_state_hash,
        .spec_hash = spec_hash,
        .subgroup_size = subgroup_size,
        .stage = stage,
        .sample_shading_enable = static_cast<u8>(sample_shading_enable ? 1 : 0),
        .has_spec_constants = static_cast<u8>(has_spec_constants ? 1 : 0),
    };
}

struct RuntimeSpirvKey {
    u64 pgm_hash = 0;
    u64 stage_state_hash = 0;
    u32 subgroup_size = 0;
    u8 stage = 0;

    bool operator==(const RuntimeSpirvKey&) const noexcept = default;
};

struct RuntimeSpirvKeyHash {
    std::size_t operator()(const RuntimeSpirvKey& k) const noexcept {
        u64 h = k.pgm_hash;
        h ^= k.stage_state_hash + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (u64(k.subgroup_size) << 8) | k.stage;
        return static_cast<std::size_t>(h);
    }
};

constexpr std::size_t MaxRuntimeSpirvEntries = 32768;

struct RuntimeSpirvStore {
    std::mutex mutex{};
    std::vector<GplSpirvOwnedEntry> entries{};
    std::unordered_set<RuntimeSpirvKey, RuntimeSpirvKeyHash> seen{};
    u64 generation = 0;
    bool dirty = false;
};

RuntimeSpirvStore& RuntimeSpirv() noexcept {
    static RuntimeSpirvStore store;
    return store;
}

bool WriteSerializedSpirvCache(const std::filesystem::path& path, const std::vector<u8>& buffer) {
    if (path.empty()) {
        return false;
    }
    std::error_code ec;
    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            LOG_WARNING(Render_Vulkan, "gpl_spirv_cache.bin: failed to create directory {}: {}",
                        parent.string(), ec.message());
            return false;
        }
    }

#ifdef _WIN32
    const int pid = _getpid();
#else
    const int pid = static_cast<int>(getpid());
#endif
    const std::filesystem::path tmp_path{fmt::format("{}.tmp.{}", path.string(), pid)};
    {
        Common::FS::IOFile file{tmp_path, Common::FS::FileAccessMode::Write};
        if (!file.IsOpen()) {
            LOG_WARNING(Render_Vulkan, "gpl_spirv_cache.bin: failed to open {} for write",
                        tmp_path.string());
            return false;
        }
        if (file.Write(buffer) != buffer.size()) {
            file.Close();
            std::filesystem::remove(tmp_path, ec);
            LOG_WARNING(Render_Vulkan, "gpl_spirv_cache.bin: write failed for {}", tmp_path.string());
            return false;
        }
        file.Close();
    }

    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        LOG_WARNING(Render_Vulkan, "gpl_spirv_cache.bin: atomic rename to {} failed: {}", path.string(),
                    ec.message());
        return false;
    }
    return true;
}

} // namespace

void GplSpirvCache::RecordRuntimeEntry(const BineGpuGplSpirvEntry& entry) {
    if (entry.spirv_words == nullptr || entry.spirv_word_count == 0u ||
        entry.stage_state_hash == 0u ||
        (entry.stage != GplSpirvOwnedEntry::StageFragment &&
         entry.stage != GplSpirvOwnedEntry::StageVertex &&
         entry.stage != GplSpirvOwnedEntry::StageCompute)) {
        return;
    }
    auto& store = RuntimeSpirv();
    const RuntimeSpirvKey key{entry.pgm_hash, entry.stage_state_hash, entry.subgroup_size,
                              entry.stage};
    std::lock_guard lock{store.mutex};
    if (store.entries.size() >= MaxRuntimeSpirvEntries || !store.seen.insert(key).second) {
        return;
    }
    GplSpirvOwnedEntry owned{};
    owned.stage = entry.stage;
    owned.sample_shading_enable = false;
    owned.has_spec_constants = false;
    owned.pgm_hash = entry.pgm_hash;
    owned.stage_state_hash = entry.stage_state_hash;
    owned.subgroup_size = entry.subgroup_size;
    owned.spirv.assign(entry.spirv_words, entry.spirv_words + entry.spirv_word_count);
    store.entries.push_back(std::move(owned));
    ++store.generation;
    store.dirty = true;
}

bool GplSpirvCache::RuntimeDirty() noexcept {
    auto& store = RuntimeSpirv();
    std::lock_guard lock{store.mutex};
    return store.dirty;
}

std::size_t GplSpirvCache::RuntimeCount() noexcept {
    auto& store = RuntimeSpirv();
    std::lock_guard lock{store.mutex};
    return store.entries.size();
}

bool GplSpirvCache::SaveRuntimeIfDirty(const std::filesystem::path& path,
                                       const BineGpuGplCacheKey& key) {
    std::vector<GplSpirvOwnedEntry> snapshot;
    u64 snapshot_generation = 0;
    {
        auto& store = RuntimeSpirv();
        std::lock_guard lock{store.mutex};
        if (!store.dirty) {
            return true;
        }
        snapshot = store.entries;
        snapshot_generation = store.generation;
    }
    std::vector<GplSpirvOwnedEntry> disk_entries;
    if (LoadOwned(path, key, disk_entries) && !disk_entries.empty()) {
        disk_entries.insert(disk_entries.end(), std::make_move_iterator(snapshot.begin()),
                            std::make_move_iterator(snapshot.end()));
        snapshot = std::move(disk_entries);
    }
    if (!SaveOwned(path, key, snapshot)) {
        return false;
    }
    {
        auto& store = RuntimeSpirv();
        std::lock_guard lock{store.mutex};
        if (store.generation == snapshot_generation) {
            store.dirty = false;
        }
    }
    return true;
}

bool GplSpirvCache::IsHeaderValid(const std::filesystem::path& path,
                                  const BineGpuGplCacheKey& expected_key) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return false;
    }
    const Common::FS::IOFile file{path, Common::FS::FileAccessMode::Read};
    if (!file.IsOpen() || file.GetSize() < sizeof(GplSpirvHeader)) {
        return false;
    }
    GplSpirvHeader header{};
    if (file.ReadRaw<GplSpirvHeader>(&header, 1) != 1) {
        return false;
    }
    return HeaderMatches(header, expected_key);
}

bool GplSpirvCache::LoadOwned(const std::filesystem::path& path,
                              const BineGpuGplCacheKey& expected_key,
                              std::vector<GplSpirvOwnedEntry>& out_entries) {
    out_entries.clear();
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return false;
    }
    const Common::FS::IOFile file{path, Common::FS::FileAccessMode::Read};
    if (!file.IsOpen()) {
        return false;
    }
    const u64 file_size = file.GetSize();
    if (file_size < sizeof(GplSpirvHeader) || file_size > (2048ull << 20)) {
        LOG_WARNING(Render_Vulkan, "gpl_spirv_cache.bin: invalid size {} bytes, invalidating", file_size);
        return false;
    }

    std::vector<u8> bytes(static_cast<std::size_t>(file_size));
    if (file.Read(bytes) != bytes.size()) {
        LOG_WARNING(Render_Vulkan, "gpl_spirv_cache.bin: short read, invalidating");
        return false;
    }

    GplSpirvHeader header{};
    std::memcpy(&header, bytes.data(), sizeof(header));
    if (!HeaderMatches(header, expected_key)) {
        LOG_INFO(Render_Vulkan, "gpl_spirv_cache.bin: header mismatch, invalidating");
        return false;
    }

    std::size_t offset = sizeof(GplSpirvHeader);
    out_entries.reserve(header.entry_count);
    for (u32 i = 0; i < header.entry_count; ++i) {
        if (offset + sizeof(GplSpirvRecordHeader) > bytes.size()) {
            LOG_WARNING(Render_Vulkan, "gpl_spirv_cache.bin: truncated record header, invalidating");
            out_entries.clear();
            return false;
        }
        GplSpirvRecordHeader rec{};
        std::memcpy(&rec, bytes.data() + offset, sizeof(rec));
        offset += sizeof(GplSpirvRecordHeader);

        if ((rec.stage != GplSpirvOwnedEntry::StageFragment &&
             rec.stage != GplSpirvOwnedEntry::StageVertex &&
             rec.stage != GplSpirvOwnedEntry::StageCompute) ||
            rec.spirv_bytes == 0 || (rec.spirv_bytes % sizeof(u32)) != 0 ||
            rec.spec_count > kGplMaxSpecConstants) {
            LOG_WARNING(Render_Vulkan, "gpl_spirv_cache.bin: invalid record metadata, invalidating");
            out_entries.clear();
            return false;
        }

        const std::size_t spec_bytes = static_cast<std::size_t>(rec.spec_count) * sizeof(u32);
        if (offset + spec_bytes + rec.spirv_bytes > bytes.size()) {
            LOG_WARNING(Render_Vulkan, "gpl_spirv_cache.bin: truncated record payload, invalidating");
            out_entries.clear();
            return false;
        }

        GplSpirvOwnedEntry entry{};
        entry.stage = rec.stage;
        entry.sample_shading_enable = rec.sample_shading_enable != 0;
        entry.has_spec_constants = rec.has_spec_constants != 0;
        entry.subgroup_size = rec.subgroup_size;
        entry.pgm_hash = rec.pgm_hash;
        entry.stage_state_hash = rec.stage_state_hash;
        if (rec.spec_count > 0) {
            std::memcpy(entry.spec_values.data(), bytes.data() + offset, spec_bytes);
            offset += spec_bytes;
        }
        entry.spirv.resize(rec.spirv_bytes / sizeof(u32));
        std::memcpy(entry.spirv.data(), bytes.data() + offset, rec.spirv_bytes);
        offset += rec.spirv_bytes;
        out_entries.push_back(std::move(entry));
    }
    return true;
}

GplSpirvMappedReader::~GplSpirvMappedReader() {
    Close();
}

GplSpirvMappedReader::GplSpirvMappedReader(GplSpirvMappedReader&& other) noexcept
    : open_{other.open_}, fd_{other.fd_}, path_{std::move(other.path_)},
      mapped_ptr_{other.mapped_ptr_}, mapped_size_{other.mapped_size_},
      records_{std::move(other.records_)}, index_{std::move(other.index_)} {
    other.open_ = false;
    other.fd_ = -1;
    other.mapped_ptr_ = nullptr;
    other.mapped_size_ = 0;
}

GplSpirvMappedReader& GplSpirvMappedReader::operator=(GplSpirvMappedReader&& other) noexcept {
    if (this != &other) {
        Close();
        open_ = other.open_;
        fd_ = other.fd_;
        path_ = std::move(other.path_);
        mapped_ptr_ = other.mapped_ptr_;
        mapped_size_ = other.mapped_size_;
        records_ = std::move(other.records_);
        index_ = std::move(other.index_);
        other.open_ = false;
        other.fd_ = -1;
        other.mapped_ptr_ = nullptr;
        other.mapped_size_ = 0;
    }
    return *this;
}

void GplSpirvMappedReader::Close() noexcept {
#ifndef _WIN32
    if (mapped_ptr_ != nullptr && mapped_size_ > 0) {
        ::munmap(const_cast<u8*>(mapped_ptr_), mapped_size_);
    }
    if (fd_ >= 0) {
        ::close(fd_);
    }
#endif
    mapped_ptr_ = nullptr;
    mapped_size_ = 0;
    fd_ = -1;
    open_ = false;
    path_.clear();
    records_.clear();
    index_.clear();
}

bool GplSpirvMappedReader::ReadBytesAt(u64 offset, void* dst, std::size_t size) const noexcept {
    if (size == 0) {
        return true;
    }
    if (mapped_ptr_ != nullptr) {
        if (offset + size > mapped_size_) {
            return false;
        }
        std::memcpy(dst, mapped_ptr_ + offset, size);
        return true;
    }
#ifndef _WIN32
    if (fd_ >= 0) {
        auto* out = static_cast<u8*>(dst);
        std::size_t remaining = size;
        u64 cur_off = offset;
        while (remaining > 0) {
            const ssize_t n = ::pread(fd_, out, remaining, static_cast<off_t>(cur_off));
            if (n <= 0) {
                return false;
            }
            out += n;
            cur_off += static_cast<u64>(n);
            remaining -= static_cast<std::size_t>(n);
        }
        return true;
    }
#endif
    std::ifstream in{path_, std::ios::binary};
    if (!in || !in.seekg(static_cast<std::streamoff>(offset))) {
        return false;
    }
    in.read(static_cast<char*>(dst), static_cast<std::streamsize>(size));
    return in.gcount() == static_cast<std::streamsize>(size);
}

bool GplSpirvMappedReader::Open(const std::filesystem::path& path,
                                const BineGpuGplCacheKey& expected_key, bool use_mmap) {
    Close();
    std::error_code ec;
    if (path.empty() || !std::filesystem::exists(path, ec)) {
        return false;
    }
    u64 file_size = 0;
#ifndef _WIN32
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(GplSpirvHeader))) {
        ::close(fd);
        return false;
    }
    file_size = static_cast<u64>(st.st_size);
    if (file_size > (2048ull << 20)) {
        ::close(fd);
        LOG_WARNING(Render_Vulkan, "gpl_spirv_cache.bin: invalid size {} bytes, invalidating",
                    file_size);
        return false;
    }
    fd_ = fd;
    if (use_mmap) {
        void* mapped = ::mmap(nullptr, static_cast<std::size_t>(file_size), PROT_READ, MAP_PRIVATE,
                              fd, 0);
        if (mapped != MAP_FAILED) {
            mapped_ptr_ = static_cast<const u8*>(mapped);
            mapped_size_ = static_cast<std::size_t>(file_size);
        }
    }
#else
    (void)use_mmap;
    const Common::FS::IOFile file{path, Common::FS::FileAccessMode::Read};
    if (!file.IsOpen()) {
        return false;
    }
    file_size = file.GetSize();
    if (file_size < sizeof(GplSpirvHeader) || file_size > (2048ull << 20)) {
        LOG_WARNING(Render_Vulkan, "gpl_spirv_cache.bin: invalid size {} bytes, invalidating",
                    file_size);
        return false;
    }
#endif
    path_ = path;

    GplSpirvHeader header{};
    if (!ReadBytesAt(0, &header, sizeof(header)) || !HeaderMatches(header, expected_key)) {
        Close();
        return false;
    }

    records_.reserve(header.entry_count);
    index_.reserve(header.entry_count);
    u64 offset = sizeof(GplSpirvHeader);
    for (u32 i = 0; i < header.entry_count; ++i) {
        if (offset + sizeof(GplSpirvRecordHeader) > file_size) {
            LOG_WARNING(Render_Vulkan, "gpl_spirv_cache.bin: truncated record header, invalidating");
            Close();
            return false;
        }
        GplSpirvRecordHeader rec{};
        if (!ReadBytesAt(offset, &rec, sizeof(rec))) {
            Close();
            return false;
        }
        offset += sizeof(GplSpirvRecordHeader);

        if ((rec.stage != GplSpirvOwnedEntry::StageFragment &&
             rec.stage != GplSpirvOwnedEntry::StageVertex &&
             rec.stage != GplSpirvOwnedEntry::StageCompute) ||
            rec.spirv_bytes == 0 || (rec.spirv_bytes % sizeof(u32)) != 0 ||
            rec.spec_count > kGplMaxSpecConstants) {
            LOG_WARNING(Render_Vulkan, "gpl_spirv_cache.bin: invalid record metadata, invalidating");
            Close();
            return false;
        }

        const u64 spec_bytes = static_cast<u64>(rec.spec_count) * sizeof(u32);
        if (offset + spec_bytes + rec.spirv_bytes > file_size) {
            LOG_WARNING(Render_Vulkan, "gpl_spirv_cache.bin: truncated record payload, invalidating");
            Close();
            return false;
        }

        IndexedRecord idx_rec{};
        idx_rec.pgm_hash = rec.pgm_hash;
        idx_rec.stage_state_hash = rec.stage_state_hash;
        idx_rec.subgroup_size = rec.subgroup_size;
        idx_rec.stage = rec.stage;
        idx_rec.sample_shading_enable = rec.sample_shading_enable;
        idx_rec.has_spec_constants = rec.has_spec_constants;
        idx_rec.spec_count = static_cast<u8>(rec.spec_count);
        if (rec.spec_count > 0) {
            if (!ReadBytesAt(offset, idx_rec.spec_values.data(),
                             static_cast<std::size_t>(spec_bytes))) {
                Close();
                return false;
            }
            offset += spec_bytes;
        }
        idx_rec.spirv_offset = offset;
        idx_rec.spirv_bytes = rec.spirv_bytes;
        offset += rec.spirv_bytes;

        const std::size_t rec_idx = records_.size();
        records_.push_back(idx_rec);
        index_.try_emplace(
            LookupKey{rec.pgm_hash, rec.stage_state_hash, rec.subgroup_size, rec.stage}, rec_idx);
    }

    open_ = true;
    return true;
}

bool GplSpirvMappedReader::ReadAt(std::size_t index, GplSpirvEntryView& out_view,
                                  std::vector<u32>& scratch_spirv) const {
    if (!open_ || index >= records_.size()) {
        return false;
    }
    const IndexedRecord& rec = records_[index];
    out_view.stage = rec.stage;
    out_view.sample_shading_enable = rec.sample_shading_enable != 0;
    out_view.has_spec_constants = rec.has_spec_constants != 0;
    out_view.pgm_hash = rec.pgm_hash;
    out_view.stage_state_hash = rec.stage_state_hash;
    out_view.subgroup_size = rec.subgroup_size;
    out_view.spec_values = rec.spec_values;

    const std::size_t word_count = rec.spirv_bytes / sizeof(u32);
    if (mapped_ptr_ != nullptr) {
        if (rec.spirv_offset + rec.spirv_bytes > mapped_size_) {
            return false;
        }
        out_view.spirv = std::span<const u32>{
            reinterpret_cast<const u32*>(mapped_ptr_ + rec.spirv_offset), word_count};
        return true;
    }
    scratch_spirv.resize(word_count);
    if (!ReadBytesAt(rec.spirv_offset, scratch_spirv.data(), rec.spirv_bytes)) {
        scratch_spirv.clear();
        return false;
    }
    out_view.spirv = std::span<const u32>{scratch_spirv.data(), word_count};
    return true;
}

bool GplSpirvMappedReader::Lookup(u8 stage, u64 pgm_hash, u64 stage_state_hash, u32 subgroup_size,
                                  GplSpirvEntryView& out_view,
                                  std::vector<u32>& scratch_spirv) const {
    if (!open_) {
        return false;
    }
    const auto it = index_.find(LookupKey{pgm_hash, stage_state_hash, subgroup_size, stage});
    if (it == index_.end()) {
        return false;
    }
    return ReadAt(it->second, out_view, scratch_spirv);
}

bool GplSpirvMappedReader::ForEach(BineGpuGplSpirvEntryVisitFn visit_fn, void* user_data) const {
    if (!open_) {
        return false;
    }
    if (visit_fn == nullptr) {
        return true;
    }
    std::vector<u32> scratch;
    GplSpirvEntryView view{};
    for (std::size_t i = 0; i < records_.size(); ++i) {
        if (!ReadAt(i, view, scratch)) {
            return false;
        }
        BineGpuGplSpirvEntry abi_entry{};
        bine_gpu_gpl_spirv_entry_init(&abi_entry);
        abi_entry.stage = view.stage;
        abi_entry.sample_shading_enable = view.sample_shading_enable ? 1u : 0u;
        abi_entry.has_spec_constants = view.has_spec_constants ? 1u : 0u;
        abi_entry.subgroup_size = view.subgroup_size;
        abi_entry.pgm_hash = view.pgm_hash;
        abi_entry.stage_state_hash = view.stage_state_hash;
        std::memcpy(abi_entry.spec_values, view.spec_values.data(), sizeof(abi_entry.spec_values));
        abi_entry.spirv_word_count = static_cast<uint32_t>(view.spirv.size());
        abi_entry.spirv_words = view.spirv.data();
        visit_fn(user_data, &abi_entry);
    }
    return true;
}

bool GplSpirvCache::Load(const std::filesystem::path& path, const BineGpuGplCacheKey& expected_key,
                         BineGpuGplSpirvEntryVisitFn visit_fn, void* user_data) {
    GplSpirvMappedReader reader;
    if (!reader.Open(path, expected_key, /*use_mmap=*/true)) {
        return false;
    }
    return reader.ForEach(visit_fn, user_data);
}

bool GplSpirvCache::Save(const std::filesystem::path& path, const BineGpuGplCacheKey& key,
                         std::span<const BineGpuGplSpirvEntry> entries) {
    std::vector<const BineGpuGplSpirvEntry*> unique;
    unique.reserve(entries.size());
    std::unordered_set<SpirvDedupKey, SpirvDedupKeyHash> seen;
    seen.reserve(entries.size());
    std::size_t total_payload_bytes = 0;

    for (const auto& e : entries) {
        if (e.spirv_words == nullptr || e.spirv_word_count == 0u) {
            continue;
        }
        const auto dk = MakeSpirvDedupKey(e.stage, e.sample_shading_enable != 0,
                                          e.has_spec_constants != 0, e.subgroup_size, e.pgm_hash,
                                          e.stage_state_hash, e.spec_values);
        if (seen.insert(dk).second) {
            unique.push_back(&e);
            const std::size_t spec_count =
                (e.has_spec_constants != 0) ? kGplMaxSpecConstants : 0u;
            total_payload_bytes += sizeof(GplSpirvRecordHeader) + spec_count * sizeof(u32) +
                                   static_cast<std::size_t>(e.spirv_word_count) * sizeof(u32);
        }
    }

    std::vector<u8> buffer(sizeof(GplSpirvHeader) + total_payload_bytes);
    GplSpirvHeader header{};
    header.magic = GplSpirvMagic;
    header.version = GplSpirvFormatVersion;
    header.v2_module_version = key.v2_module_version;
    header.translator_hash = key.translator_hash;
    header.ready_flags = key.ready_flags;
    header.game_dir_stamp = key.game_scan_fingerprint;
    header.entry_count = static_cast<u32>(unique.size());
    std::memcpy(buffer.data(), &header, sizeof(header));

    std::size_t offset = sizeof(GplSpirvHeader);
    for (const BineGpuGplSpirvEntry* e : unique) {
        const u32 spec_count = (e->has_spec_constants != 0) ? kGplMaxSpecConstants : 0u;
        const u32 spirv_bytes = static_cast<u32>(e->spirv_word_count * sizeof(u32));
        GplSpirvRecordHeader rec{};
        rec.stage = e->stage;
        rec.sample_shading_enable = e->sample_shading_enable != 0 ? 1u : 0u;
        rec.has_spec_constants = e->has_spec_constants != 0 ? 1u : 0u;
        rec.subgroup_size = e->subgroup_size;
        rec.pgm_hash = e->pgm_hash;
        rec.stage_state_hash = e->stage_state_hash;
        rec.spirv_bytes = spirv_bytes;
        rec.spec_count = spec_count;
        std::memcpy(buffer.data() + offset, &rec, sizeof(rec));
        offset += sizeof(rec);
        if (spec_count > 0) {
            const std::size_t spec_bytes = static_cast<std::size_t>(spec_count) * sizeof(u32);
            std::memcpy(buffer.data() + offset, e->spec_values, spec_bytes);
            offset += spec_bytes;
        }
        std::memcpy(buffer.data() + offset, e->spirv_words, spirv_bytes);
        offset += spirv_bytes;
    }

    return WriteSerializedSpirvCache(path, buffer);
}

bool GplSpirvCache::SaveOwned(const std::filesystem::path& path, const BineGpuGplCacheKey& key,
                              const std::vector<GplSpirvOwnedEntry>& entries) {
    std::vector<BineGpuGplSpirvEntry> abi_entries;
    abi_entries.reserve(entries.size());
    for (const auto& item : entries) {
        BineGpuGplSpirvEntry e{};
        bine_gpu_gpl_spirv_entry_init(&e);
        e.stage = item.stage;
        e.sample_shading_enable = item.sample_shading_enable ? 1u : 0u;
        e.has_spec_constants = item.has_spec_constants ? 1u : 0u;
        e.subgroup_size = item.subgroup_size;
        e.pgm_hash = item.pgm_hash;
        e.stage_state_hash = item.stage_state_hash;
        std::memcpy(e.spec_values, item.spec_values.data(), sizeof(e.spec_values));
        e.spirv_word_count = static_cast<uint32_t>(item.spirv.size());
        e.spirv_words = item.spirv.data();
        abi_entries.push_back(e);
    }
    return Save(path, key, abi_entries);
}

} // namespace BineCore::Render
