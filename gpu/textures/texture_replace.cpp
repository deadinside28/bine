// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "textures/texture_replace.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include <fmt/format.h>
#include <miniz.h>
#include <vulkan/vulkan_format_traits.hpp>
#include <xxhash.h>

#include "shim/bine_host_bridge.h"

namespace BineCore::Textures {

namespace {

[[nodiscard]] const char* FormatShortTag(vk::Format format) noexcept {
    switch (format) {
    case vk::Format::eBc1RgbaUnormBlock:
    case vk::Format::eBc1RgbaSrgbBlock:
        return "bc1";
    case vk::Format::eBc2UnormBlock:
    case vk::Format::eBc2SrgbBlock:
        return "bc2";
    case vk::Format::eBc3UnormBlock:
    case vk::Format::eBc3SrgbBlock:
        return "bc3";
    case vk::Format::eBc4UnormBlock:
    case vk::Format::eBc4SnormBlock:
        return "bc4";
    case vk::Format::eBc5UnormBlock:
    case vk::Format::eBc5SnormBlock:
        return "bc5";
    case vk::Format::eBc6HUfloatBlock:
    case vk::Format::eBc6HSfloatBlock:
        return "bc6h";
    case vk::Format::eBc7UnormBlock:
    case vk::Format::eBc7SrgbBlock:
        return "bc7";
    case vk::Format::eR8G8B8A8Unorm:
    case vk::Format::eR8G8B8A8Srgb:
        return "rgba8";
    case vk::Format::eB8G8R8A8Unorm:
    case vk::Format::eB8G8R8A8Srgb:
        return "bgra8";
    case vk::Format::eR8Unorm:
    case vk::Format::eR8Srgb:
        return "r8";
    default:
        return nullptr;
    }
}

[[nodiscard]] bool IsSrgbVkFormat(vk::Format format) noexcept {
    switch (format) {
    case vk::Format::eBc1RgbaSrgbBlock:
    case vk::Format::eBc2SrgbBlock:
    case vk::Format::eBc3SrgbBlock:
    case vk::Format::eBc7SrgbBlock:
    case vk::Format::eR8G8B8A8Srgb:
    case vk::Format::eB8G8R8A8Srgb:
    case vk::Format::eR8Srgb:
        return true;
    default:
        return false;
    }
}

[[nodiscard]] vk::Format MatchPngRgbaFormat(vk::Format target_fmt) noexcept {
    return IsSrgbVkFormat(target_fmt) ? vk::Format::eR8G8B8A8Srgb : vk::Format::eR8G8B8A8Unorm;
}

[[nodiscard]] bool ReadBinaryFile(const std::filesystem::path& path, std::vector<uint8_t>& out) {
    std::ifstream in{path, std::ios::binary | std::ios::ate};
    if (!in) {
        return false;
    }
    const std::streamoff sz = in.tellg();
    if (sz <= 0 || sz > (64ll << 20)) {
        return false;
    }
    out.resize(static_cast<std::size_t>(sz));
    in.seekg(0);
    return static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), sz));
}

[[nodiscard]] constexpr uint32_t ReadLe32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

[[nodiscard]] constexpr uint32_t ReadBe32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[3]) | (static_cast<uint32_t>(p[2]) << 8) |
           (static_cast<uint32_t>(p[1]) << 16) | (static_cast<uint32_t>(p[0]) << 24);
}

constexpr void StoreLe32(uint8_t* dst, uint32_t val) noexcept {
    dst[0] = static_cast<uint8_t>(val & 0xFFu);
    dst[1] = static_cast<uint8_t>((val >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((val >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((val >> 24) & 0xFFu);
}

struct DdsDesc {
    vk::Format format{vk::Format::eUndefined};
    uint32_t block_bytes{0};
    uint32_t texel_bytes{0};
    uint32_t fourcc{0};
    uint32_t dxgi{0};
    bool uses_dx10{false};
};

constexpr std::array<DdsDesc, 19> kDdsTable = {{
    {vk::Format::eBc1RgbaUnormBlock, 8u, 0u, 0x31545844u, 71u, false},
    {vk::Format::eBc1RgbaSrgbBlock, 8u, 0u, 0u, 72u, true},
    {vk::Format::eBc2UnormBlock, 16u, 0u, 0x33545844u, 74u, false},
    {vk::Format::eBc2SrgbBlock, 16u, 0u, 0u, 75u, true},
    {vk::Format::eBc3UnormBlock, 16u, 0u, 0x35545844u, 77u, false},
    {vk::Format::eBc3SrgbBlock, 16u, 0u, 0u, 78u, true},
    {vk::Format::eBc4UnormBlock, 8u, 0u, 0x31495441u, 80u, false},
    {vk::Format::eBc4SnormBlock, 8u, 0u, 0x53344342u, 81u, false},
    {vk::Format::eBc5UnormBlock, 16u, 0u, 0x32495441u, 83u, false},
    {vk::Format::eBc5SnormBlock, 16u, 0u, 0x53354342u, 84u, false},
    {vk::Format::eBc6HUfloatBlock, 16u, 0u, 0u, 95u, true},
    {vk::Format::eBc6HSfloatBlock, 16u, 0u, 0u, 96u, true},
    {vk::Format::eBc7UnormBlock, 16u, 0u, 0u, 98u, true},
    {vk::Format::eBc7SrgbBlock, 16u, 0u, 0u, 99u, true},
    {vk::Format::eR8G8B8A8Unorm, 0u, 4u, 0u, 28u, true},
    {vk::Format::eR8G8B8A8Srgb, 0u, 4u, 0u, 29u, true},
    {vk::Format::eB8G8R8A8Unorm, 0u, 4u, 0u, 87u, true},
    {vk::Format::eB8G8R8A8Srgb, 0u, 4u, 0u, 91u, true},
    {vk::Format::eR8Unorm, 0u, 1u, 0u, 61u, true},
}};

[[nodiscard]] DdsDesc LookupByDxgi(uint32_t dxgi) noexcept {
    for (const auto& d : kDdsTable) {
        if (d.dxgi == dxgi) {
            return d;
        }
    }
    return {};
}

[[nodiscard]] DdsDesc LookupByFourCC(uint32_t fourcc) noexcept {
    switch (fourcc) {
    case 0x31545844u:
        return {vk::Format::eBc1RgbaUnormBlock, 8u, 0u};
    case 0x33545844u:
        return {vk::Format::eBc2UnormBlock, 16u, 0u};
    case 0x35545844u:
        return {vk::Format::eBc3UnormBlock, 16u, 0u};
    case 0x31495441u:
    case 0x55344342u:
        return {vk::Format::eBc4UnormBlock, 8u, 0u};
    case 0x53344342u:
        return {vk::Format::eBc4SnormBlock, 8u, 0u};
    case 0x32495441u:
    case 0x55354342u:
        return {vk::Format::eBc5UnormBlock, 16u, 0u};
    case 0x53354342u:
        return {vk::Format::eBc5SnormBlock, 16u, 0u};
    default:
        return {};
    }
}

[[nodiscard]] DdsDesc LookupByVkFormat(vk::Format fmt) noexcept {
    for (const auto& d : kDdsTable) {
        if (d.format == fmt) {
            return d;
        }
    }
    return {};
}

[[nodiscard]] uint32_t ComputeMipBytes(uint32_t w, uint32_t h, const DdsDesc& desc) noexcept {
    if (desc.block_bytes != 0u) {
        const uint32_t bw = std::max(1u, (w + 3u) / 4u);
        const uint32_t bh = std::max(1u, (h + 3u) / 4u);
        return bw * bh * desc.block_bytes;
    }
    return std::max(1u, w) * std::max(1u, h) * desc.texel_bytes;
}

std::shared_ptr<LoadedReplacementTexture> ParseDdsBytes(const std::vector<uint8_t>& file,
                                                        const std::filesystem::path& path) {
    if (file.size() < 128u || std::memcmp(file.data(), "DDS ", 4u) != 0 ||
        ReadLe32(file.data() + 4) != 124u) {
        return nullptr;
    }
    const uint8_t* hdr = file.data() + 4;
    const uint32_t height = ReadLe32(hdr + 8);
    const uint32_t width = ReadLe32(hdr + 12);
    const uint32_t mips = std::max(1u, ReadLe32(hdr + 24));
    std::size_t off = 128u;
    const uint32_t pf_flags = ReadLe32(hdr + 76);
    const uint32_t fourcc = ReadLe32(hdr + 80);

    DdsDesc desc{};
    if (fourcc == 0x30315844u) {
        if (file.size() < off + 20u) {
            return nullptr;
        }
        desc = LookupByDxgi(ReadLe32(file.data() + off));
        off += 20u;
    } else if (fourcc != 0u) {
        desc = LookupByFourCC(fourcc);
    } else if ((pf_flags & 0x40u) != 0u && ReadLe32(hdr + 84) == 32u) {
        const uint32_t r = ReadLe32(hdr + 88), g = ReadLe32(hdr + 92);
        const uint32_t b = ReadLe32(hdr + 96), a = ReadLe32(hdr + 100);
        if (r == 0xFFu && g == 0xFF00u && b == 0xFF0000u && a == 0xFF000000u) {
            desc = {vk::Format::eR8G8B8A8Unorm, 0u, 4u};
        } else if (r == 0xFF0000u && g == 0xFF00u && b == 0xFFu && a == 0xFF000000u) {
            desc = {vk::Format::eB8G8R8A8Unorm, 0u, 4u};
        }
    } else if ((pf_flags & 0x40u) != 0u && ReadLe32(hdr + 84) == 8u) {
        desc = {vk::Format::eR8Unorm, 0u, 1u};
    }

    if (desc.format == vk::Format::eUndefined || width == 0u || height == 0u) {
        return nullptr;
    }

    auto out = std::make_shared<LoadedReplacementTexture>();
    out->format = desc.format;
    out->width = width;
    out->height = height;
    out->path = path.string();

    uint32_t w = width, h = height;
    for (uint32_t lvl = 0u; lvl < mips; ++lvl) {
        const uint32_t bytes = ComputeMipBytes(w, h, desc);
        if (off + bytes > file.size()) {
            break;
        }
        out->mips.emplace_back(file.begin() + static_cast<std::ptrdiff_t>(off),
                               file.begin() + static_cast<std::ptrdiff_t>(off + bytes));
        out->total_bytes += bytes;
        off += bytes;
        if (w == 1u && h == 1u) {
            break;
        }
        w = std::max(1u, w / 2u);
        h = std::max(1u, h / 2u);
    }
    if (out->mips.empty()) {
        return nullptr;
    }
    out->levels = static_cast<uint32_t>(out->mips.size());
    out->RebuildSlices();
    return out;
}

std::shared_ptr<LoadedReplacementTexture> ParsePngBytes(const std::vector<uint8_t>& file,
                                                        const std::filesystem::path& path) {
    static constexpr uint8_t kPngMagic[8] = {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
    if (file.size() < 8u || std::memcmp(file.data(), kPngMagic, 8u) != 0) {
        return nullptr;
    }
    uint32_t width = 0u, height = 0u;
    uint8_t channels = 0u;
    std::vector<uint8_t> idat;
    std::size_t off = 8u;
    while (off + 12u <= file.size()) {
        const uint32_t len = ReadBe32(file.data() + off);
        const char* chunk_type = reinterpret_cast<const char*>(file.data() + off + 4u);
        if (off + 12u + len > file.size()) {
            return nullptr;
        }
        const uint8_t* payload = file.data() + off + 8u;
        if (std::memcmp(chunk_type, "IHDR", 4u) == 0 && len == 13u) {
            width = ReadBe32(payload);
            height = ReadBe32(payload + 4);
            const uint8_t depth = payload[8], color = payload[9], comp = payload[10];
            const uint8_t filt = payload[11], interlace = payload[12];
            if (depth != 8u || (color != 2u && color != 6u) || comp != 0u || filt != 0u ||
                interlace != 0u) {
                return nullptr;
            }
            channels = (color == 6u) ? 4u : 3u;
        } else if (std::memcmp(chunk_type, "IDAT", 4u) == 0) {
            idat.insert(idat.end(), payload, payload + len);
        } else if (std::memcmp(chunk_type, "IEND", 4u) == 0) {
            break;
        }
        off += 12u + len;
    }

    if (width == 0u || height == 0u || channels == 0u || idat.empty() ||
        static_cast<uint64_t>(width) * height > ((64ull << 20) / 4ull)) {
        return nullptr;
    }

    const std::size_t stride = 1u + static_cast<std::size_t>(width) * channels;
    if (static_cast<uint64_t>(stride) * height > (256ull << 20)) {
        return nullptr;
    }
    std::vector<uint8_t> raw(stride * height);
    mz_ulong raw_len = static_cast<mz_ulong>(raw.size());
    if (mz_uncompress(raw.data(), &raw_len, idat.data(), static_cast<mz_ulong>(idat.size())) !=
            MZ_OK ||
        raw_len != raw.size()) {
        return nullptr;
    }

    std::vector<uint8_t> rgba(static_cast<std::size_t>(width) * height * 4u);
    for (uint32_t y = 0u; y < height; ++y) {
        const uint8_t* line = raw.data() + static_cast<std::size_t>(y) * stride;
        const uint8_t filter = line[0];
        const uint8_t* src = line + 1u;
        uint8_t* dst = rgba.data() + static_cast<std::size_t>(y) * width * 4u;
        for (uint32_t x = 0u; x < width * channels; ++x) {
            const uint32_t px = x / channels;
            const uint32_t ch = x % channels;
            const uint8_t left = (px >= 1u) ? dst[(px - 1u) * 4u + ch] : 0u;
            const uint8_t up =
                (y > 0u) ? rgba[(static_cast<std::size_t>(y - 1u) * width + px) * 4u + ch] : 0u;
            const uint8_t up_left =
                (y > 0u && px >= 1u)
                    ? rgba[(static_cast<std::size_t>(y - 1u) * width + px - 1u) * 4u + ch]
                    : 0u;
            uint8_t val = src[x];
            switch (filter) {
            case 0u:
                break;
            case 1u:
                val = static_cast<uint8_t>(val + left);
                break;
            case 2u:
                val = static_cast<uint8_t>(val + up);
                break;
            case 3u:
                val = static_cast<uint8_t>(val + ((static_cast<uint32_t>(left) + up) >> 1));
                break;
            case 4u: {
                const int p = static_cast<int>(left) + up - up_left;
                const int pa = std::abs(p - left);
                const int pb = std::abs(p - up);
                const int pc = std::abs(p - up_left);
                val = static_cast<uint8_t>(
                    val + (pa <= pb && pa <= pc ? left : (pb <= pc ? up : up_left)));
                break;
            }
            default:
                return nullptr;
            }
            dst[static_cast<std::size_t>(px) * 4u + ch] = val;
        }
        if (channels == 3u) {
            for (uint32_t x = 0u; x < width; ++x) {
                dst[x * 4u + 3u] = 255u;
            }
        }
    }

    auto out = std::make_shared<LoadedReplacementTexture>();
    out->format = vk::Format::eR8G8B8A8Unorm;
    out->width = width;
    out->height = height;
    out->path = path.string();
    out->from_png = true;

    std::vector<uint8_t> cur = std::move(rgba);
    uint32_t w = width, h = height;
    for (;;) {
        out->total_bytes += cur.size();
        out->mips.push_back(cur);
        if (w == 1u && h == 1u) {
            break;
        }
        const uint32_t nw = std::max(1u, w / 2u);
        const uint32_t nh = std::max(1u, h / 2u);
        std::vector<uint8_t> next(static_cast<std::size_t>(nw) * nh * 4u);
        for (uint32_t y = 0u; y < nh; ++y) {
            for (uint32_t x = 0u; x < nw; ++x) {
                for (uint32_t c = 0u; c < 4u; ++c) {
                    uint32_t sum = 0u;
                    for (uint32_t dy = 0u; dy < 2u; ++dy) {
                        for (uint32_t dx = 0u; dx < 2u; ++dx) {
                            const uint32_t sx = std::min(w - 1u, x * 2u + dx);
                            const uint32_t sy = std::min(h - 1u, y * 2u + dy);
                            sum += cur[(static_cast<std::size_t>(sy) * w + sx) * 4u + c];
                        }
                    }
                    next[(static_cast<std::size_t>(y) * nw + x) * 4u + c] =
                        static_cast<uint8_t>(sum / 4u);
                }
            }
        }
        cur = std::move(next);
        w = nw;
        h = nh;
    }
    out->levels = static_cast<uint32_t>(out->mips.size());
    out->RebuildSlices();
    return out;
}

[[nodiscard]] bool IsSupportedTexExt(const std::filesystem::path& p) {
    const std::string ext = p.extension().string();
    return ext == ".dds" || ext == ".DDS" || ext == ".png" || ext == ".PNG";
}

[[nodiscard]] bool ModFolderPermitted(const std::filesystem::path& mod_dir) {
    if (!BineHost::HasModHost()) {
        return true;
    }
    const std::string folder_name = mod_dir.filename().string();
    const int n = BineHost::ModsCount();
    for (int i = 0; i < n; ++i) {
        const char* mf = BineHost::ModsFolder(i);
        if (mf != nullptr && folder_name == mf) {
            return BineHost::ModsUsable(i) != 0 || BineHost::ModsLocked(i) != 0;
        }
    }
    return true;
}

} // namespace

TexReplaceEngine& TexReplaceEngine::Instance() noexcept {
    static TexReplaceEngine instance;
    return instance;
}

int32_t TexReplaceEngine::Configure(const BineGpuTexReplaceConfig& config) {
    std::scoped_lock lk{mutex_};
    user_dir_ = (config.user_dir != nullptr && config.user_dir[0] != '\0')
                    ? std::filesystem::path{config.user_dir}
                    : std::filesystem::path{"user"};

    roots_.clear();
    if (config.roots != nullptr) {
        for (uint32_t i = 0u; i < config.root_count; ++i) {
            if (config.roots[i] != nullptr && config.roots[i][0] != '\0') {
                roots_.emplace_back(config.roots[i]);
            }
        }
    } else if (config.override_dir != nullptr && config.override_dir[0] != '\0') {
        roots_.emplace_back(config.override_dir);
    } else {
        const std::filesystem::path mods_root = user_dir_ / "mods";
        std::error_code ec;
        std::vector<std::filesystem::path> mod_tex_dirs;
        for (std::filesystem::directory_iterator it{mods_root, ec}, end; !ec && it != end;
             it.increment(ec)) {
            if (it->is_directory(ec) &&
                std::filesystem::is_directory(it->path() / "textures", ec) &&
                ModFolderPermitted(it->path())) {
                mod_tex_dirs.push_back(it->path() / "textures");
            }
        }
        std::sort(mod_tex_dirs.begin(), mod_tex_dirs.end());
        roots_.insert(roots_.end(), mod_tex_dirs.begin(), mod_tex_dirs.end());
        if (std::filesystem::is_directory(mods_root / "textures", ec)) {
            roots_.push_back(mods_root / "textures");
        }
    }

    const bool dump = (config.dump_enabled != 0u);
    bool apply = false;
    if (config.replace_enabled > 0) {
        apply = true;
    } else if (config.replace_enabled < 0) {
        apply = !roots_.empty();
    } else {
        apply = false;
    }

    dump_enabled_.store(dump, std::memory_order_release);
    apply_enabled_.store(apply, std::memory_order_release);
    enabled_.store(dump || apply, std::memory_order_release);
    ScanLocked(true);
    return 0;
}

void TexReplaceEngine::ScanLocked(bool initial) {
    std::unordered_map<std::string, std::filesystem::path> next_files;
    std::unordered_map<std::string, FileSig> next_sigs;
    std::error_code ec;
    for (const auto& root : roots_) {
        for (std::filesystem::directory_iterator it{root, ec}, end; !ec && it != end;
             it.increment(ec)) {
            const auto& path = it->path();
            if (!it->is_regular_file(ec) || !IsSupportedTexExt(path)) {
                continue;
            }
            const std::string stem = path.stem().string();
            const std::string ext = path.extension().string();
            const bool is_dds = (ext == ".dds" || ext == ".DDS");
            const auto prev = next_files.find(stem);
            if (prev != next_files.end()) {
                const std::string prev_ext = prev->second.extension().string();
                const bool prev_dds = (prev_ext == ".dds" || prev_ext == ".DDS");
                if (prev_dds && !is_dds) {
                    continue;
                }
            }
            const auto mtime_tp = std::filesystem::last_write_time(path, ec);
            const int64_t mtime = ec ? 0 : static_cast<int64_t>(mtime_tp.time_since_epoch().count());
            const uint64_t fsize = std::filesystem::file_size(path, ec);
            next_files[stem] = path;
            next_sigs[stem] = FileSig{mtime, ec ? 0ull : fsize};
        }
    }
    if (!initial) {
        for (const auto& [stem, sig] : next_sigs) {
            const auto old = signatures_.find(stem);
            if (old == signatures_.end() || !(old->second == sig)) {
                dirty_.insert(stem);
                generation_.fetch_add(1ull, std::memory_order_release);
            }
        }
        for (const auto& [stem, unused] : files_) {
            (void)unused;
            if (!next_files.contains(stem)) {
                dirty_.insert(stem);
                generation_.fetch_add(1ull, std::memory_order_release);
            }
        }
    }
    files_ = std::move(next_files);
    signatures_ = std::move(next_sigs);
}

void TexReplaceEngine::MakeKey(uint32_t format, uint32_t width, uint32_t height,
                               const uint8_t* level0_bytes, uint64_t level0_size,
                               BineGpuTexReplaceKey& out_key) noexcept {
    bine_gpu_tex_replace_key_init(&out_key);
    out_key.format = format;
    out_key.width = width;
    out_key.height = height;
    if (level0_bytes != nullptr && level0_size != 0ull) {
        out_key.hash = XXH3_64bits(level0_bytes, static_cast<std::size_t>(level0_size));
    }
}

std::string TexReplaceEngine::FormatStem(const BineGpuTexReplaceKey& key) {
    if (const char* tag = FormatShortTag(static_cast<vk::Format>(key.format)); tag != nullptr) {
        return fmt::format("{:016x}_{}x{}_{}_f{}", key.hash, key.width, key.height, tag,
                           key.format);
    }
    return fmt::format("{:016x}_{}x{}_f{}", key.hash, key.width, key.height, key.format);
}

const void* TexReplaceEngine::RetainViewLocked(
    std::shared_ptr<const LoadedReplacementTexture> tex, BineGpuReplacedTextureView& out_view) {
    bine_gpu_replaced_texture_view_init(&out_view);
    if (!tex) {
        return nullptr;
    }
    const void* token = tex.get();
    auto& entry = retained_[token];
    if (!entry.tex) {
        entry.tex = tex;
    }
    ++entry.refs;
    out_view.handle = token;
    out_view.format = static_cast<uint32_t>(tex->format);
    out_view.width = tex->width;
    out_view.height = tex->height;
    out_view.levels = tex->levels;
    out_view.total_bytes = tex->total_bytes;
    out_view.from_png = tex->from_png ? 1u : 0u;
    out_view.path = tex->path.c_str();
    out_view.mips = tex->mip_slices.data();
    return token;
}

bool TexReplaceEngine::Lookup(const BineGpuTexReplaceKey& key,
                              BineGpuReplacedTextureView& out_view) {
    bine_gpu_replaced_texture_view_init(&out_view);
    if (!IsEnabled() || !apply_enabled_.load(std::memory_order_acquire)) {
        return false;
    }
    const std::string stem = FormatStem(key);
    std::scoped_lock lk{mutex_};
    if (dirty_.erase(stem) != 0u) {
        loaded_.erase(stem);
    }
    if (const auto it = loaded_.find(stem); it != loaded_.end()) {
        return RetainViewLocked(it->second, out_view) != nullptr;
    }
    const auto file_it = files_.find(stem);
    if (file_it == files_.end()) {
        return false;
    }
    std::vector<uint8_t> bytes;
    if (!ReadBinaryFile(file_it->second, bytes)) {
        rejected_.insert(stem);
        return false;
    }
    const std::string ext = file_it->second.extension().string();
    auto loaded = (ext == ".png" || ext == ".PNG") ? ParsePngBytes(bytes, file_it->second)
                                                   : ParseDdsBytes(bytes, file_it->second);
    if (!loaded) {
        rejected_.insert(stem);
        return false;
    }
    if (loaded->from_png) {
        loaded->format = MatchPngRgbaFormat(static_cast<vk::Format>(key.format));
    }
    loaded_[stem] = loaded;
    return RetainViewLocked(loaded, out_view) != nullptr;
}

bool TexReplaceEngine::LoadFile(const char* file_path, BineGpuReplacedTextureView& out_view) {
    bine_gpu_replaced_texture_view_init(&out_view);
    if (file_path == nullptr || file_path[0] == '\0') {
        return false;
    }
    const std::filesystem::path p{file_path};
    std::vector<uint8_t> bytes;
    if (!ReadBinaryFile(p, bytes)) {
        return false;
    }
    const std::string ext = p.extension().string();
    auto loaded =
        (ext == ".png" || ext == ".PNG") ? ParsePngBytes(bytes, p) : ParseDdsBytes(bytes, p);
    if (!loaded) {
        return false;
    }
    std::scoped_lock lk{mutex_};
    return RetainViewLocked(loaded, out_view) != nullptr;
}

void TexReplaceEngine::ReleaseView(const void* view_handle) noexcept {
    if (view_handle == nullptr) {
        return;
    }
    std::scoped_lock lk{mutex_};
    if (const auto it = retained_.find(view_handle); it != retained_.end()) {
        if (it->second.refs <= 1u) {
            retained_.erase(it);
        } else {
            --it->second.refs;
        }
    }
}

void TexReplaceEngine::Poll(double now_seconds) {
    if (!apply_enabled_.load(std::memory_order_acquire)) {
        return;
    }
    std::scoped_lock lk{mutex_};
    if (roots_.empty() || (now_seconds - last_poll_) < 0.5) {
        return;
    }
    last_poll_ = now_seconds;
    ScanLocked(false);
}

bool TexReplaceEngine::ShouldDump(const char* stem) {
    if (!IsDumpEnabled() || stem == nullptr || stem[0] == '\0') {
        return false;
    }
    std::scoped_lock lk{mutex_};
    return dumped_.insert(std::string{stem}).second;
}

void TexReplaceEngine::NoteRejected(const BineGpuTexReplaceKey& key, const char* why) {
    const std::string stem = FormatStem(key);
    std::scoped_lock lk{mutex_};
    if (rejected_.size() >= 64u || !rejected_.insert(stem).second) {
        return;
    }
    if (why != nullptr) {
        std::printf("Texture replace: rejected %s: %s\n", stem.c_str(), why);
    }
}

bool TexReplaceEngine::IsDdsDumpable(vk::Format fmt, uint32_t width, uint32_t height,
                                     uint32_t* out_level0_bytes) noexcept {
    const DdsDesc d = LookupByVkFormat(fmt);
    if ((d.block_bytes == 0u && d.texel_bytes == 0u) || width == 0u || height == 0u) {
        return false;
    }
    if (out_level0_bytes != nullptr) {
        const auto blk_ext = vk::blockExtent(fmt);
        const uint32_t blk_sz = vk::blockSize(fmt);
        if (blk_sz != 0u && (blk_ext[0] != 1u || blk_ext[1] != 1u)) {
            const uint32_t bx = std::max(1u, (width + blk_ext[0] - 1u) / blk_ext[0]);
            const uint32_t by = std::max(1u, (height + blk_ext[1] - 1u) / blk_ext[1]);
            *out_level0_bytes = bx * by * blk_sz;
        } else {
            *out_level0_bytes = width * height * std::max<uint32_t>(1u, blk_sz);
        }
    }
    return true;
}

bool TexReplaceEngine::WriteDdsFile(const char* out_path, vk::Format fmt, uint32_t width,
                                    uint32_t height, const uint8_t* pixels, uint32_t byte_len) {
    if (out_path == nullptr || out_path[0] == '\0' || pixels == nullptr || byte_len == 0u) {
        return false;
    }
    const DdsDesc d = LookupByVkFormat(fmt);
    if (d.block_bytes == 0u && d.texel_bytes == 0u) {
        return false;
    }
    const bool compressed = (d.block_bytes != 0u);
    const uint32_t pitch_or_linear = compressed ? byte_len : (width * d.texel_bytes);
    const std::size_t hdr_bytes = (compressed && !d.uses_dx10) ? 128u : 148u;
    std::vector<uint8_t> hdr(hdr_bytes, 0u);

    std::memcpy(hdr.data(), "DDS ", 4u);
    StoreLe32(hdr.data() + 4, 124u);
    StoreLe32(hdr.data() + 8, 0x1007u | (compressed ? 0x80000u : 0x8u));
    StoreLe32(hdr.data() + 12, height);
    StoreLe32(hdr.data() + 16, width);
    StoreLe32(hdr.data() + 20, pitch_or_linear);
    StoreLe32(hdr.data() + 28, 1u);
    StoreLe32(hdr.data() + 76, 32u);
    StoreLe32(hdr.data() + 80, 0x4u);
    StoreLe32(hdr.data() + 84, d.uses_dx10 ? 0x30315844u : d.fourcc);
    StoreLe32(hdr.data() + 108, 0x1000u);
    if (d.uses_dx10) {
        StoreLe32(hdr.data() + 128, d.dxgi);
        StoreLe32(hdr.data() + 132, 3u);
        StoreLe32(hdr.data() + 140, 1u);
    }

    const std::filesystem::path target{out_path};
    std::error_code ec;
    if (target.has_parent_path()) {
        std::filesystem::create_directories(target.parent_path(), ec);
    }
    std::ofstream out{target, std::ios::binary | std::ios::trunc};
    if (!out) {
        return false;
    }
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    out.write(reinterpret_cast<const char*>(pixels), static_cast<std::streamsize>(byte_len));
    return static_cast<bool>(out);
}

} // namespace BineCore::Textures
