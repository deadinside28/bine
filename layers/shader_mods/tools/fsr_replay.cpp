// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: MIT
//
// bine-fsr-replay: Headless Vulkan replay + sub-pixel phase-correlation rig for FSR captures.
// Loads ~/.cache/bine/captures/fsr_<frame>/ produced by libbine_upscaler.so, measures actual
// input colour sub-pixel shift vs logged jitter, and replays frames through libbine_upscaler.so
// with configurable jitter/MV overrides, writing PNGs and static-region sharpness/consistency.

#define BINE_FRAME_PLUGIN_INCLUDE_VULKAN
#include "bine/frame_plugin.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <vector>
#include <string>

namespace {

// --- Minimal JSON helpers (tailored to meta.json) -----------------------------------------------

bool ReadFileBytes(const std::string& path, std::vector<uint8_t>* out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz < 0) {
        std::fclose(f);
        return false;
    }
    out->resize(static_cast<size_t>(sz));
    const size_t rd = sz > 0 ? std::fread(out->data(), 1, static_cast<size_t>(sz), f) : 0;
    std::fclose(f);
    return rd == static_cast<size_t>(sz);
}

bool ReadFileText(const std::string& path, std::string* out) {
    std::vector<uint8_t> bytes;
    if (!ReadFileBytes(path, &bytes)) return false;
    out->assign(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    return true;
}

bool FindJsonKey(const std::string& json, const char* key, size_t* out_val_pos) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t pos = json.find(needle);
    while (pos != std::string::npos) {
        size_t colon = json.find(':', pos + needle.size());
        if (colon == std::string::npos) return false;
        size_t p = colon + 1;
        while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\n' ||
                                   json[p] == '\r')) {
            ++p;
        }
        *out_val_pos = p;
        return true;
    }
    return false;
}

bool JsonBool(const std::string& json, const char* key, bool fallback = false) {
    size_t p = 0;
    if (!FindJsonKey(json, key, &p)) return fallback;
    if (json.compare(p, 4, "true") == 0) return true;
    if (json.compare(p, 5, "false") == 0) return false;
    return fallback;
}

double JsonNum(const std::string& json, const char* key, double fallback = 0.0) {
    size_t p = 0;
    if (!FindJsonKey(json, key, &p)) return fallback;
    char* end = nullptr;
    const double v = std::strtod(json.c_str() + p, &end);
    return end != json.c_str() + p ? v : fallback;
}

[[maybe_unused]] std::string JsonStr(const std::string& json, const char* key,
                                     const std::string& fallback = "") {
    size_t p = 0;
    if (!FindJsonKey(json, key, &p) || p >= json.size() || json[p] != '"') return fallback;
    size_t q = json.find('"', p + 1);
    if (q == std::string::npos) return fallback;
    return json.substr(p + 1, q - (p + 1));
}

bool JsonFloatArray(const std::string& json, const char* key, float* out, size_t count) {
    size_t p = 0;
    if (!FindJsonKey(json, key, &p) || p >= json.size() || json[p] != '[') return false;
    ++p;
    for (size_t i = 0; i < count; ++i) {
        while (p < json.size() && (json[p] == ' ' || json[p] == ',' || json[p] == '\n' ||
                                   json[p] == '\r' || json[p] == '\t')) {
            ++p;
        }
        char* end = nullptr;
        const float v = std::strtof(json.c_str() + p, &end);
        if (end == json.c_str() + p) return false;
        out[i] = v;
        p = static_cast<size_t>(end - json.c_str());
    }
    return true;
}

int JsonPlaneVkFormat(const std::string& json, const char* plane_key, int fallback) {
    size_t p = 0;
    if (!FindJsonKey(json, plane_key, &p)) return fallback;
    size_t end = json.find('}', p);
    if (end == std::string::npos) return fallback;
    const std::string sub = json.substr(p, end - p + 1);
    return static_cast<int>(JsonNum(sub, "vk_format", fallback));
}

// --- Minimal uncompressed PNG writer (CRC32 + Adler32 + DEFLATE stored blocks) ------------------

uint32_t Crc32(const uint8_t* data, size_t len) {
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < len; ++i) {
        c ^= data[i];
        for (int k = 0; k < 8; ++k) {
            c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
        }
    }
    return c ^ 0xffffffffu;
}

uint32_t Adler32(const uint8_t* data, size_t len) {
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < len; ++i) {
        a = (a + data[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}

void PushBe32(std::vector<uint8_t>* out, uint32_t v) {
    out->push_back(static_cast<uint8_t>((v >> 24) & 0xffu));
    out->push_back(static_cast<uint8_t>((v >> 16) & 0xffu));
    out->push_back(static_cast<uint8_t>((v >> 8) & 0xffu));
    out->push_back(static_cast<uint8_t>(v & 0xffu));
}

void WritePngChunk(std::vector<uint8_t>* out, const char tag[4], const uint8_t* data,
                   uint32_t len) {
    PushBe32(out, len);
    const size_t tag_pos = out->size();
    out->insert(out->end(), tag, tag + 4);
    if (len > 0) {
        out->insert(out->end(), data, data + len);
    }
    const uint32_t crc = Crc32(out->data() + tag_pos, 4 + len);
    PushBe32(out, crc);
}

bool WriteRgbPng(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgba8) {
    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(h) * (1 + static_cast<size_t>(w) * 3));
    for (uint32_t y = 0; y < h; ++y) {
        raw.push_back(0); // filter type 0
        for (uint32_t x = 0; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 4;
            raw.push_back(rgba8[idx + 0]);
            raw.push_back(rgba8[idx + 1]);
            raw.push_back(rgba8[idx + 2]);
        }
    }
    std::vector<uint8_t> zlib;
    zlib.push_back(0x78);
    zlib.push_back(0x01);
    size_t off = 0;
    while (off < raw.size()) {
        const uint16_t blk = static_cast<uint16_t>(
            std::min<size_t>(65535u, raw.size() - off));
        const bool last = (off + blk == raw.size());
        zlib.push_back(last ? 0x01 : 0x00);
        zlib.push_back(static_cast<uint8_t>(blk & 0xffu));
        zlib.push_back(static_cast<uint8_t>((blk >> 8) & 0xffu));
        const uint16_t nlen = static_cast<uint16_t>(~blk);
        zlib.push_back(static_cast<uint8_t>(nlen & 0xffu));
        zlib.push_back(static_cast<uint8_t>((nlen >> 8) & 0xffu));
        zlib.insert(zlib.end(), raw.data() + off, raw.data() + off + blk);
        off += blk;
    }
    PushBe32(&zlib, Adler32(raw.data(), raw.size()));

    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
    std::vector<uint8_t> ihdr(13, 0);
    ihdr[0] = static_cast<uint8_t>((w >> 24) & 0xffu);
    ihdr[1] = static_cast<uint8_t>((w >> 16) & 0xffu);
    ihdr[2] = static_cast<uint8_t>((w >> 8) & 0xffu);
    ihdr[3] = static_cast<uint8_t>(w & 0xffu);
    ihdr[4] = static_cast<uint8_t>((h >> 24) & 0xffu);
    ihdr[5] = static_cast<uint8_t>((h >> 16) & 0xffu);
    ihdr[6] = static_cast<uint8_t>((h >> 8) & 0xffu);
    ihdr[7] = static_cast<uint8_t>(h & 0xffu);
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // RGB
    WritePngChunk(&png, "IHDR", ihdr.data(), static_cast<uint32_t>(ihdr.size()));
    WritePngChunk(&png, "IDAT", zlib.data(), static_cast<uint32_t>(zlib.size()));
    WritePngChunk(&png, "IEND", nullptr, 0);

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const size_t wr = std::fwrite(png.data(), 1, png.size(), f);
    std::fclose(f);
    return wr == png.size();
}

// --- Half-float & pixel format conversions -----------------------------------------------------

float HalfToFloat(uint16_t raw) {
    const bool neg = (raw & 0x8000u) != 0;
    const int exp = static_cast<int>((raw >> 10) & 0x1fu);
    const int frac = static_cast<int>(raw & 0x3ffu);
    float mag = 0.0f;
    if (exp == 0) {
        mag = std::ldexp(static_cast<float>(frac), -24);
    } else if (exp == 31) {
        return frac ? 0.0f : (neg ? -65504.0f : 65504.0f);
    } else {
        mag = std::ldexp(static_cast<float>(frac + 1024), exp - 25);
    }
    return neg ? -mag : mag;
}

float LinearToSrgb(float c) {
    c = std::clamp(c, 0.0f, 1.0f);
    return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

void DecodeColorPixel(const uint8_t* src, VkFormat fmt, float out_rgb[3]) {
    if (fmt == VK_FORMAT_R16G16B16A16_SFLOAT) {
        const auto* h = reinterpret_cast<const uint16_t*>(src);
        out_rgb[0] = HalfToFloat(h[0]);
        out_rgb[1] = HalfToFloat(h[1]);
        out_rgb[2] = HalfToFloat(h[2]);
    } else if (fmt == VK_FORMAT_R32G32B32A32_SFLOAT) {
        const auto* f = reinterpret_cast<const float*>(src);
        out_rgb[0] = f[0];
        out_rgb[1] = f[1];
        out_rgb[2] = f[2];
    } else if (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB) {
        out_rgb[0] = src[2] / 255.0f;
        out_rgb[1] = src[1] / 255.0f;
        out_rgb[2] = src[0] / 255.0f;
    } else {
        out_rgb[0] = src[0] / 255.0f;
        out_rgb[1] = src[1] / 255.0f;
        out_rgb[2] = src[2] / 255.0f;
    }
}

uint32_t FormatBpp(VkFormat fmt) {
    switch (fmt) {
    case VK_FORMAT_R8_UNORM:
        return 1;
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_SFLOAT:
        return 2;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R32G32_SFLOAT:
        return 8;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        return 16;
    default:
        return 4;
    }
}

void DecodeMotionPixel(const uint8_t* src, VkFormat fmt, float out_mv[2]) {
    if (fmt == VK_FORMAT_R16G16_SFLOAT) {
        const auto* h = reinterpret_cast<const uint16_t*>(src);
        out_mv[0] = HalfToFloat(h[0]);
        out_mv[1] = HalfToFloat(h[1]);
    } else if (fmt == VK_FORMAT_R32G32_SFLOAT) {
        const auto* f = reinterpret_cast<const float*>(src);
        out_mv[0] = f[0];
        out_mv[1] = f[1];
    } else if (fmt == VK_FORMAT_R16G16_SNORM) {
        const auto* s = reinterpret_cast<const int16_t*>(src);
        out_mv[0] = std::max(-1.0f, static_cast<float>(s[0]) / 32767.0f);
        out_mv[1] = std::max(-1.0f, static_cast<float>(s[1]) / 32767.0f);
    } else {
        out_mv[0] = 0.0f;
        out_mv[1] = 0.0f;
    }
}

// --- 2D FFT Phase Correlation -------------------------------------------------------------------

void Fft1D(std::vector<std::complex<double>>& a, bool inverse) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    const double pi = 3.14159265358979323846;
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = 2.0 * pi / static_cast<double>(len) * (inverse ? 1.0 : -1.0);
        const std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t j = 0; j < len / 2; ++j) {
                const std::complex<double> u = a[i + j];
                const std::complex<double> v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
    if (inverse) {
        const double inv_n = 1.0 / static_cast<double>(n);
        for (auto& x : a) x *= inv_n;
    }
}

void Fft2D(std::vector<std::complex<double>>& buf, size_t n, bool inverse) {
    std::vector<std::complex<double>> line(n);
    for (size_t y = 0; y < n; ++y) {
        std::copy_n(buf.data() + y * n, n, line.data());
        Fft1D(line, inverse);
        std::copy_n(line.data(), n, buf.data() + y * n);
    }
    for (size_t x = 0; x < n; ++x) {
        for (size_t y = 0; y < n; ++y) line[y] = buf[y * n + x];
        Fft1D(line, inverse);
        for (size_t y = 0; y < n; ++y) buf[y * n + x] = line[y];
    }
}

void PhaseCorrelateSubpixel(const std::vector<double>& a_in, const std::vector<double>& b_in,
                            size_t n, double* out_dx, double* out_dy) {
    const double pi = 3.14159265358979323846;
    auto prep = [&](const std::vector<double>& src, std::vector<std::complex<double>>& dst) {
        double mean = 0.0;
        for (double v : src) mean += v;
        mean /= static_cast<double>(n * n);
        dst.resize(n * n);
        for (size_t y = 0; y < n; ++y) {
            const double wy = 0.5 * (1.0 - std::cos(2.0 * pi * y / static_cast<double>(n - 1)));
            for (size_t x = 0; x < n; ++x) {
                const double wx =
                    0.5 * (1.0 - std::cos(2.0 * pi * x / static_cast<double>(n - 1)));
                dst[y * n + x] = std::complex<double>((src[y * n + x] - mean) * wx * wy, 0.0);
            }
        }
        Fft2D(dst, n, false);
    };

    std::vector<std::complex<double>> fa, fb;
    prep(a_in, fa);
    prep(b_in, fb);

    std::vector<std::complex<double>> R(n * n);
    for (size_t i = 0; i < n * n; ++i) {
        const std::complex<double> cross = fb[i] * std::conj(fa[i]);
        const double mag = std::abs(cross);
        R[i] = mag > 1e-12 ? (cross / mag) : std::complex<double>(0.0, 0.0);
    }
    Fft2D(R, n, true);

    size_t best_x = 0, best_y = 0;
    double best_val = -1e30;
    for (size_t y = 0; y < n; ++y) {
        for (size_t x = 0; x < n; ++x) {
            const double v = R[y * n + x].real();
            if (v > best_val) {
                best_val = v;
                best_x = x;
                best_y = y;
            }
        }
    }

    auto at = [&](size_t x, size_t y) -> double { return R[(y % n) * n + (x % n)].real(); };
    auto subpixel = [&](size_t p, bool is_x) -> double {
        const double rm = is_x ? at((p + n - 1) % n, best_y) : at(best_x, (p + n - 1) % n);
        const double r0 = at(best_x, best_y);
        const double rp = is_x ? at((p + 1) % n, best_y) : at(best_x, (p + 1) % n);
        const double denom = 2.0 * (rm - 2.0 * r0 + rp);
        double delta = 0.0;
        if (std::abs(denom) > 1e-12) {
            delta = std::clamp((rm - rp) / denom, -0.5, 0.5);
        }
        double signed_p = (p > n / 2) ? static_cast<double>(p) - static_cast<double>(n)
                                      : static_cast<double>(p);
        return signed_p + delta;
    };

    *out_dx = subpixel(best_x, true);
    *out_dy = subpixel(best_y, false);
}

// --- Capture Frame Representation ---------------------------------------------------------------

struct Region {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t w = 0;
    uint32_t h = 0;
};

struct CapturedFrame {
    std::string dir;
    uint64_t frame_index = 0;
    uint32_t rw = 0, rh = 0, dw = 0, dh = 0;
    VkFormat color_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    VkFormat depth_fmt = VK_FORMAT_D32_SFLOAT;
    VkFormat motion_fmt = VK_FORMAT_R16G16_SFLOAT;
    VkFormat reactive_fmt = VK_FORMAT_R8_UNORM;
    VkFormat trans_fmt = VK_FORMAT_R8_UNORM;
    VkFormat out_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    bool has_reactive = false;
    bool has_transparency = false;
    float vs_jitter_px[2]{};
    float contract_jitter_px[2]{};
    float contract_prev_jitter_px[2]{};
    float fsr_jitter_offset[2]{};
    float mv_scale[2]{1.0f, 1.0f};
    bool mv_is_pixel_space = true;
    bool use_game_motion = true;
    bool jitter_in_ndc = false;
    bool reversed_z = false;
    bool hdr = true;
    bool reset = false;
    float near_plane = 0.1f;
    float far_plane = 1000.0f;
    float frame_time_ms = 16.6667f;
    float pre_exposure = 1.0f;
    float sharpness = 0.0f;
    uint32_t camera_quality = 0;
    float camera_view[16]{};
    float camera_proj[16]{};
    float inv_view_proj[16]{};
    float prev_view_proj[16]{};
    std::vector<uint8_t> color;
    std::vector<uint8_t> depth;
    std::vector<uint8_t> motion;
    std::vector<uint8_t> reactive;
    std::vector<uint8_t> transparency;
};

bool LoadCapture(const std::string& root, std::vector<CapturedFrame>* out_frames) {
    DIR* d = ::opendir(root.c_str());
    if (!d) return false;
    std::vector<std::string> subdirs;
    while (const dirent* ent = ::readdir(d)) {
        if (std::strncmp(ent->d_name, "fsr_", 4) == 0) {
            subdirs.emplace_back(root + "/" + ent->d_name);
        }
    }
    ::closedir(d);
    std::sort(subdirs.begin(), subdirs.end());
    for (const std::string& dir : subdirs) {
        std::string json;
        if (!ReadFileText(dir + "/meta.json", &json)) continue;
        CapturedFrame f{};
        f.dir = dir;
        f.frame_index = static_cast<uint64_t>(JsonNum(json, "frame_index", 0));
        f.rw = static_cast<uint32_t>(JsonNum(json, "render_width", 0));
        f.rh = static_cast<uint32_t>(JsonNum(json, "render_height", 0));
        f.dw = static_cast<uint32_t>(JsonNum(json, "display_width", 0));
        f.dh = static_cast<uint32_t>(JsonNum(json, "display_height", 0));
        f.color_fmt = static_cast<VkFormat>(
            JsonPlaneVkFormat(json, "color_plane", VK_FORMAT_R16G16B16A16_SFLOAT));
        f.depth_fmt =
            static_cast<VkFormat>(JsonPlaneVkFormat(json, "depth_plane", VK_FORMAT_D32_SFLOAT));
        f.motion_fmt = static_cast<VkFormat>(
            JsonPlaneVkFormat(json, "motion_plane", VK_FORMAT_R16G16_SFLOAT));
        f.out_fmt = static_cast<VkFormat>(
            JsonPlaneVkFormat(json, "output_plane", VK_FORMAT_R16G16B16A16_SFLOAT));
        JsonFloatArray(json, "vs_jitter_px", f.vs_jitter_px, 2);
        JsonFloatArray(json, "contract_jitter_px", f.contract_jitter_px, 2);
        JsonFloatArray(json, "contract_prev_jitter_px", f.contract_prev_jitter_px, 2);
        JsonFloatArray(json, "fsr_jitter_offset", f.fsr_jitter_offset, 2);
        JsonFloatArray(json, "mv_scale", f.mv_scale, 2);
        f.mv_is_pixel_space = JsonBool(json, "mv_is_pixel_space", true);
        f.use_game_motion = JsonBool(json, "use_game_motion", true);
        f.jitter_in_ndc = JsonBool(json, "jitter_in_ndc", false);
        f.reversed_z = JsonBool(json, "reversed_z", false);
        f.hdr = JsonBool(json, "hdr", true);
        f.reset = JsonBool(json, "reset", false);
        f.near_plane = static_cast<float>(JsonNum(json, "camera_near", 0.1));
        f.far_plane = static_cast<float>(JsonNum(json, "camera_far", 1000.0));
        f.frame_time_ms = static_cast<float>(JsonNum(json, "frame_time_ms", 16.6667));
        f.pre_exposure = static_cast<float>(JsonNum(json, "pre_exposure", 1.0));
        f.sharpness = static_cast<float>(JsonNum(json, "sharpness", 0.0));
        f.camera_quality = static_cast<uint32_t>(JsonNum(json, "camera_quality", 0));
        JsonFloatArray(json, "camera_view", f.camera_view, 16);
        JsonFloatArray(json, "camera_proj", f.camera_proj, 16);
        JsonFloatArray(json, "inv_view_proj", f.inv_view_proj, 16);
        JsonFloatArray(json, "prev_view_proj", f.prev_view_proj, 16);

        if (!ReadFileBytes(dir + "/color.raw", &f.color) ||
            !ReadFileBytes(dir + "/depth.raw", &f.depth) ||
            !ReadFileBytes(dir + "/motion.raw", &f.motion)) {
            continue;
        }
        f.has_reactive = ReadFileBytes(dir + "/reactive.raw", &f.reactive) && !f.reactive.empty();
        if (f.has_reactive) {
            f.reactive_fmt = static_cast<VkFormat>(
                JsonPlaneVkFormat(json, "reactive_plane", VK_FORMAT_R8_UNORM));
        }
        f.has_transparency = ReadFileBytes(dir + "/transparency.raw", &f.transparency);
        out_frames->push_back(std::move(f));
    }
    std::sort(out_frames->begin(), out_frames->end(),
              [](const CapturedFrame& a, const CapturedFrame& b) {
                  return a.frame_index < b.frame_index;
              });
    return !out_frames->empty();
}

// --- Phase-correlation shift measurement --------------------------------------------------------

void RunShiftAnalysis(const std::vector<CapturedFrame>& frames, const Region* shift_region,
                      float mv_thresh, bool compensate_mv, float mv_comp_sign,
                      const std::string& jitter_source, int jitter_frame_offset, bool quiet) {
    if (frames.size() < 2) {
        std::printf("shift_analysis: need at least 2 frames (got %zu)\n", frames.size());
        return;
    }
    const uint32_t rw = frames[0].rw;
    const uint32_t rh = frames[0].rh;
    Region reg{0, 0, rw, rh};
    if (shift_region != nullptr && shift_region->w > 0 && shift_region->h > 0) {
        reg = *shift_region;
        reg.x = std::min(reg.x, rw - 1);
        reg.y = std::min(reg.y, rh - 1);
        reg.w = std::min(reg.w, rw - reg.x);
        reg.h = std::min(reg.h, rh - reg.y);
    }
    size_t patch_n = 1;
    const uint32_t min_dim = std::min(reg.w, reg.h);
    while (patch_n * 2 <= min_dim && patch_n * 2 <= 512) {
        patch_n *= 2;
    }
    if (patch_n < 16) {
        std::printf("shift_analysis: region too small (%ux%u)\n", reg.w, reg.h);
        return;
    }
    const uint32_t px0 = reg.x + (reg.w - static_cast<uint32_t>(patch_n)) / 2;
    const uint32_t py0 = reg.y + (reg.h - static_cast<uint32_t>(patch_n)) / 2;

    auto extract_luma = [&](const CapturedFrame& f) {
        std::vector<double> lum(static_cast<size_t>(f.rw) * f.rh, 0.0);
        const uint32_t bpp = FormatBpp(f.color_fmt);
        for (uint32_t y = 0; y < f.rh; ++y) {
            for (uint32_t x = 0; x < f.rw; ++x) {
                const size_t idx = (static_cast<size_t>(y) * f.rw + x) * bpp;
                float rgb[3]{};
                DecodeColorPixel(f.color.data() + idx, f.color_fmt, rgb);
                const double y_lin = std::max(
                    0.0, 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]);
                lum[static_cast<size_t>(y) * f.rw + x] = std::log(1.0 + y_lin);
            }
        }
        return lum;
    };

    auto get_jitter = [&](const CapturedFrame& f, float* out_x, float* out_y) {
        if (jitter_source == "vs") {
            *out_x = f.vs_jitter_px[0];
            *out_y = f.vs_jitter_px[1];
        } else {
            *out_x = f.contract_jitter_px[0];
            *out_y = f.contract_jitter_px[1];
        }
    };

    std::vector<double> prev_lum = extract_luma(frames[0]);
    double sum_dx_djx = 0.0, sum_djx2 = 0.0;
    double sum_dy_djy = 0.0, sum_djy2 = 0.0;
    double err_plus_x = 0.0, err_minus_x = 0.0, err_zero_x = 0.0;
    double err_plus_y = 0.0, err_minus_y = 0.0, err_zero_y = 0.0;
    size_t pairs = 0;

    for (size_t k = 1; k < frames.size(); ++k) {
        const CapturedFrame& curr = frames[k];
        const CapturedFrame& prev = frames[k - 1];
        if (curr.rw != rw || curr.rh != rh) break;
        std::vector<double> curr_lum = extract_luma(curr);

        std::vector<double> patch_prev(patch_n * patch_n, 0.0);
        std::vector<double> patch_curr(patch_n * patch_n, 0.0);
        const uint32_t mv_bpp = FormatBpp(curr.motion_fmt);

        for (size_t y = 0; y < patch_n; ++y) {
            const uint32_t gy = py0 + static_cast<uint32_t>(y);
            for (size_t x = 0; x < patch_n; ++x) {
                const uint32_t gx = px0 + static_cast<uint32_t>(x);
                const double cval = curr_lum[static_cast<size_t>(gy) * rw + gx];
                patch_curr[y * patch_n + x] = cval;

                double sx = static_cast<double>(gx);
                double sy = static_cast<double>(gy);
                bool masked = false;
                if (compensate_mv && !curr.motion.empty()) {
                    float mv[2]{};
                    DecodeMotionPixel(
                        curr.motion.data() + (static_cast<size_t>(gy) * rw + gx) * mv_bpp,
                        curr.motion_fmt, mv);
                    float mv_px_x = mv[0] * curr.mv_scale[0];
                    float mv_px_y = mv[1] * curr.mv_scale[1];
                    if (!curr.mv_is_pixel_space) {
                        mv_px_x *= static_cast<float>(rw);
                        mv_px_y *= static_cast<float>(rh);
                    }
                    const float mag = std::hypot(mv_px_x, mv_px_y);
                    if (mag > mv_thresh) {
                        masked = true;
                    } else if (mag > 0.02f) {
                        sx += static_cast<double>(mv_comp_sign * mv_px_x);
                        sy += static_cast<double>(mv_comp_sign * mv_px_y);
                    }
                }
                if (masked) {
                    patch_prev[y * patch_n + x] = cval;
                } else {
                    sx = std::clamp(sx, 0.0, static_cast<double>(rw - 1));
                    sy = std::clamp(sy, 0.0, static_cast<double>(rh - 1));
                    const uint32_t x0 = static_cast<uint32_t>(std::floor(sx));
                    const uint32_t y0 = static_cast<uint32_t>(std::floor(sy));
                    const uint32_t x1 = std::min(x0 + 1, rw - 1);
                    const uint32_t y1 = std::min(y0 + 1, rh - 1);
                    const double fx = sx - x0;
                    const double fy = sy - y0;
                    const double p00 = prev_lum[static_cast<size_t>(y0) * rw + x0];
                    const double p10 = prev_lum[static_cast<size_t>(y0) * rw + x1];
                    const double p01 = prev_lum[static_cast<size_t>(y1) * rw + x0];
                    const double p11 = prev_lum[static_cast<size_t>(y1) * rw + x1];
                    patch_prev[y * patch_n + x] =
                        (1.0 - fy) * ((1.0 - fx) * p00 + fx * p10) +
                        fy * ((1.0 - fx) * p01 + fx * p11);
                }
            }
        }

        double dx = 0.0, dy = 0.0;
        PhaseCorrelateSubpixel(patch_prev, patch_curr, patch_n, &dx, &dy);

        auto idx_off = [&](size_t idx) -> size_t {
            const long s = static_cast<long>(idx) + jitter_frame_offset;
            return static_cast<size_t>(std::clamp<long>(s, 0, static_cast<long>(frames.size() - 1)));
        };
        float j0x = 0.0f, j0y = 0.0f, j1x = 0.0f, j1y = 0.0f;
        get_jitter(frames[idx_off(k - 1)], &j0x, &j0y);
        get_jitter(frames[idx_off(k)], &j1x, &j1y);
        const double djx = static_cast<double>(j1x - j0x);
        const double djy = static_cast<double>(j1y - j0y);

        sum_dx_djx += dx * djx;
        sum_djx2 += djx * djx;
        sum_dy_djy += dy * djy;
        sum_djy2 += djy * djy;
        err_plus_x += std::abs(dx - djx);
        err_minus_x += std::abs(dx + djx);
        err_zero_x += std::abs(dx);
        err_plus_y += std::abs(dy - djy);
        err_minus_y += std::abs(dy + djy);
        err_zero_y += std::abs(dy);
        ++pairs;

        if (!quiet && pairs <= 8) {
            std::printf("  pair %2zu (f%llu->f%llu): measured=(%+.4f, %+.4f) d_jitter=(%+.4f, %+.4f)\n",
                        pairs, static_cast<unsigned long long>(prev.frame_index),
                        static_cast<unsigned long long>(curr.frame_index), dx, dy, djx, djy);
        }
        prev_lum = std::move(curr_lum);
    }

    if (pairs == 0) return;
    const double slope_x = sum_djx2 > 1e-6 ? sum_dx_djx / sum_djx2 : 0.0;
    const double slope_y = sum_djy2 > 1e-6 ? sum_dy_djy / sum_djy2 : 0.0;
    const double inv_p = 1.0 / static_cast<double>(pairs);

    auto classify = [](double slope) -> const char* {
        if (slope > 0.5) return "+j (recommend jitter_sign=+1)";
        if (slope < -0.5) return "-j (recommend jitter_sign=-1)";
        return "0 (no jitter motion detected)";
    };

    std::printf("shift_analysis: patch=%zux%zu pairs=%zu jitter_source=%s\n", patch_n, patch_n,
                pairs, jitter_source.c_str());
    std::printf("  axis_x: slope=%.4f err(+j)=%.4f err(-j)=%.4f err(0)=%.4f -> %s\n", slope_x,
                err_plus_x * inv_p, err_minus_x * inv_p, err_zero_x * inv_p, classify(slope_x));
    std::printf("  axis_y: slope=%.4f err(+j)=%.4f err(-j)=%.4f err(0)=%.4f -> %s\n", slope_y,
                err_plus_y * inv_p, err_minus_y * inv_p, err_zero_y * inv_p, classify(slope_y));
}

// --- Headless Vulkan Loader & Replay ------------------------------------------------------------

struct VkCtx {
    void* libvk = nullptr;
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t q_family = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;

    PFN_vkCreateInstance create_instance = nullptr;
    PFN_vkDestroyInstance destroy_instance = nullptr;
    PFN_vkEnumeratePhysicalDevices enumerate_physical_devices = nullptr;
    PFN_vkGetPhysicalDeviceProperties get_physical_props = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_queue_props = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props = nullptr;
    PFN_vkCreateDevice create_device = nullptr;
    PFN_vkDestroyDevice destroy_device = nullptr;
    PFN_vkGetDeviceQueue get_device_queue = nullptr;
    PFN_vkCreateCommandPool create_command_pool = nullptr;
    PFN_vkDestroyCommandPool destroy_command_pool = nullptr;
    PFN_vkAllocateCommandBuffers allocate_command_buffers = nullptr;
    PFN_vkBeginCommandBuffer begin_command_buffer = nullptr;
    PFN_vkEndCommandBuffer end_command_buffer = nullptr;
    PFN_vkResetCommandBuffer reset_command_buffer = nullptr;
    PFN_vkQueueSubmit queue_submit = nullptr;
    PFN_vkQueueWaitIdle queue_wait_idle = nullptr;
    PFN_vkDeviceWaitIdle device_wait_idle = nullptr;
    PFN_vkCreateImage create_image = nullptr;
    PFN_vkDestroyImage destroy_image = nullptr;
    PFN_vkGetImageMemoryRequirements get_img_mem_req = nullptr;
    PFN_vkBindImageMemory bind_image_memory = nullptr;
    PFN_vkCreateImageView create_image_view = nullptr;
    PFN_vkDestroyImageView destroy_image_view = nullptr;
    PFN_vkCreateBuffer create_buffer = nullptr;
    PFN_vkDestroyBuffer destroy_buffer = nullptr;
    PFN_vkGetBufferMemoryRequirements get_buf_mem_req = nullptr;
    PFN_vkBindBufferMemory bind_buffer_memory = nullptr;
    PFN_vkAllocateMemory allocate_memory = nullptr;
    PFN_vkFreeMemory free_memory = nullptr;
    PFN_vkMapMemory map_memory = nullptr;
    PFN_vkUnmapMemory unmap_memory = nullptr;
    PFN_vkCmdPipelineBarrier cmd_pipeline_barrier = nullptr;
    PFN_vkCmdCopyBufferToImage cmd_copy_buffer_to_image = nullptr;
    PFN_vkCmdCopyImageToBuffer cmd_copy_image_to_buffer = nullptr;
};

bool InitVulkan(VkCtx* vk) {
    vk->gipa = vkGetInstanceProcAddr;
    vk->create_instance = vkCreateInstance;

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "bine-fsr-replay";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (vk->create_instance(&ici, nullptr, &vk->instance) != VK_SUCCESS) return false;

    auto gi = [&](const char* n) { return vk->gipa(vk->instance, n); };
    vk->destroy_instance = reinterpret_cast<PFN_vkDestroyInstance>(gi("vkDestroyInstance"));
    vk->enumerate_physical_devices =
        reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(gi("vkEnumeratePhysicalDevices"));
    vk->get_physical_props =
        reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(gi("vkGetPhysicalDeviceProperties"));
    vk->get_queue_props = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
        gi("vkGetPhysicalDeviceQueueFamilyProperties"));
    vk->get_mem_props = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        gi("vkGetPhysicalDeviceMemoryProperties"));
    vk->create_device = reinterpret_cast<PFN_vkCreateDevice>(gi("vkCreateDevice"));
    vk->gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gi("vkGetDeviceProcAddr"));

    uint32_t dev_count = 0;
    vk->enumerate_physical_devices(vk->instance, &dev_count, nullptr);
    if (dev_count == 0) return false;
    std::vector<VkPhysicalDevice> devs(dev_count);
    vk->enumerate_physical_devices(vk->instance, &dev_count, devs.data());
    vk->physical = devs[0];
    for (VkPhysicalDevice d : devs) {
        VkPhysicalDeviceProperties props{};
        vk->get_physical_props(d, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            vk->physical = d;
            break;
        }
    }

    uint32_t qcount = 0;
    vk->get_queue_props(vk->physical, &qcount, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(qcount);
    vk->get_queue_props(vk->physical, &qcount, qprops.data());
    bool found_q = false;
    for (uint32_t i = 0; i < qcount; ++i) {
        if ((qprops[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) ==
            (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) {
            vk->q_family = i;
            found_q = true;
            break;
        }
    }
    if (!found_q) return false;

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = vk->q_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    f12.shaderFloat16 = VK_TRUE;
    f12.storageBuffer8BitAccess = VK_TRUE;

    VkPhysicalDeviceFeatures supported{};
    vkGetPhysicalDeviceFeatures(vk->physical, &supported);
    VkPhysicalDeviceFeatures features{};
    features.shaderStorageImageWriteWithoutFormat = supported.shaderStorageImageWriteWithoutFormat;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &f12;
    dci.pEnabledFeatures = &features;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (vk->create_device(vk->physical, &dci, nullptr, &vk->device) != VK_SUCCESS) {
        dci.pNext = nullptr;
        if (vk->create_device(vk->physical, &dci, nullptr, &vk->device) != VK_SUCCESS) {
            return false;
        }
    }

    auto gd = [&](const char* n) { return vk->gdpa(vk->device, n); };
    vk->destroy_device = reinterpret_cast<PFN_vkDestroyDevice>(gd("vkDestroyDevice"));
    vk->get_device_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(gd("vkGetDeviceQueue"));
    vk->create_command_pool = reinterpret_cast<PFN_vkCreateCommandPool>(gd("vkCreateCommandPool"));
    vk->destroy_command_pool =
        reinterpret_cast<PFN_vkDestroyCommandPool>(gd("vkDestroyCommandPool"));
    vk->allocate_command_buffers =
        reinterpret_cast<PFN_vkAllocateCommandBuffers>(gd("vkAllocateCommandBuffers"));
    vk->begin_command_buffer =
        reinterpret_cast<PFN_vkBeginCommandBuffer>(gd("vkBeginCommandBuffer"));
    vk->end_command_buffer = reinterpret_cast<PFN_vkEndCommandBuffer>(gd("vkEndCommandBuffer"));
    vk->reset_command_buffer =
        reinterpret_cast<PFN_vkResetCommandBuffer>(gd("vkResetCommandBuffer"));
    vk->queue_submit = reinterpret_cast<PFN_vkQueueSubmit>(gd("vkQueueSubmit"));
    vk->queue_wait_idle = reinterpret_cast<PFN_vkQueueWaitIdle>(gd("vkQueueWaitIdle"));
    vk->device_wait_idle = reinterpret_cast<PFN_vkDeviceWaitIdle>(gd("vkDeviceWaitIdle"));
    vk->create_image = reinterpret_cast<PFN_vkCreateImage>(gd("vkCreateImage"));
    vk->destroy_image = reinterpret_cast<PFN_vkDestroyImage>(gd("vkDestroyImage"));
    vk->get_img_mem_req =
        reinterpret_cast<PFN_vkGetImageMemoryRequirements>(gd("vkGetImageMemoryRequirements"));
    vk->bind_image_memory = reinterpret_cast<PFN_vkBindImageMemory>(gd("vkBindImageMemory"));
    vk->create_image_view = reinterpret_cast<PFN_vkCreateImageView>(gd("vkCreateImageView"));
    vk->destroy_image_view = reinterpret_cast<PFN_vkDestroyImageView>(gd("vkDestroyImageView"));
    vk->create_buffer = reinterpret_cast<PFN_vkCreateBuffer>(gd("vkCreateBuffer"));
    vk->destroy_buffer = reinterpret_cast<PFN_vkDestroyBuffer>(gd("vkDestroyBuffer"));
    vk->get_buf_mem_req =
        reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(gd("vkGetBufferMemoryRequirements"));
    vk->bind_buffer_memory = reinterpret_cast<PFN_vkBindBufferMemory>(gd("vkBindBufferMemory"));
    vk->allocate_memory = reinterpret_cast<PFN_vkAllocateMemory>(gd("vkAllocateMemory"));
    vk->free_memory = reinterpret_cast<PFN_vkFreeMemory>(gd("vkFreeMemory"));
    vk->map_memory = reinterpret_cast<PFN_vkMapMemory>(gd("vkMapMemory"));
    vk->unmap_memory = reinterpret_cast<PFN_vkUnmapMemory>(gd("vkUnmapMemory"));
    vk->cmd_pipeline_barrier =
        reinterpret_cast<PFN_vkCmdPipelineBarrier>(gd("vkCmdPipelineBarrier"));
    vk->cmd_copy_buffer_to_image =
        reinterpret_cast<PFN_vkCmdCopyBufferToImage>(gd("vkCmdCopyBufferToImage"));
    vk->cmd_copy_image_to_buffer =
        reinterpret_cast<PFN_vkCmdCopyImageToBuffer>(gd("vkCmdCopyImageToBuffer"));

    vk->get_device_queue(vk->device, vk->q_family, 0, &vk->queue);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = vk->q_family;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vk->create_command_pool(vk->device, &cpci, nullptr, &vk->pool) != VK_SUCCESS) return false;
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = vk->pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    return vk->allocate_command_buffers(vk->device, &cbai, &vk->cmd) == VK_SUCCESS;
}

uint32_t FindMemType(const VkCtx& vk, uint32_t bits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mp{};
    vk.get_mem_props(vk.physical, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0u && (mp.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    return UINT32_MAX;
}

struct GpuImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    uint32_t w = 0, h = 0;
};

struct GpuBuffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

GpuImage MakeImage(const VkCtx& vk, VkFormat fmt, uint32_t w, uint32_t h, VkImageUsageFlags usage,
                   VkImageAspectFlags aspect) {
    GpuImage img{};
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    if (vk.create_image(vk.device, &ici, nullptr, &img.image) != VK_SUCCESS) return {};
    VkMemoryRequirements req{};
    vk.get_img_mem_req(vk.device, img.image, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = FindMemType(vk, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (vk.allocate_memory(vk.device, &ai, nullptr, &img.mem) != VK_SUCCESS ||
        vk.bind_image_memory(vk.device, img.image, img.mem, 0) != VK_SUCCESS) {
        return {};
    }
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = img.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    if (vk.create_image_view(vk.device, &vi, nullptr, &img.view) != VK_SUCCESS) return {};
    img.fmt = fmt;
    img.w = w;
    img.h = h;
    return img;
}

void FreeImage(const VkCtx& vk, GpuImage* img) {
    if (img->view) vk.destroy_image_view(vk.device, img->view, nullptr);
    if (img->image) vk.destroy_image(vk.device, img->image, nullptr);
    if (img->mem) vk.free_memory(vk.device, img->mem, nullptr);
    *img = {};
}

GpuBuffer MakeBuffer(const VkCtx& vk, VkDeviceSize size, VkBufferUsageFlags usage) {
    GpuBuffer b{};
    VkBufferCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    ci.size = size;
    ci.usage = usage;
    if (vk.create_buffer(vk.device, &ci, nullptr, &b.buf) != VK_SUCCESS) return {};
    VkMemoryRequirements req{};
    vk.get_buf_mem_req(vk.device, b.buf, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex =
        FindMemType(vk, req.memoryTypeBits,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (vk.allocate_memory(vk.device, &ai, nullptr, &b.mem) != VK_SUCCESS ||
        vk.bind_buffer_memory(vk.device, b.buf, b.mem, 0) != VK_SUCCESS ||
        vk.map_memory(vk.device, b.mem, 0, VK_WHOLE_SIZE, 0, &b.mapped) != VK_SUCCESS) {
        return {};
    }
    b.size = size;
    return b;
}

void FreeBuffer(const VkCtx& vk, GpuBuffer* b) {
    if (b->mapped && b->mem) vk.unmap_memory(vk.device, b->mem);
    if (b->buf) vk.destroy_buffer(vk.device, b->buf, nullptr);
    if (b->mem) vk.free_memory(vk.device, b->mem, nullptr);
    *b = {};
}

BineFrameImage Slot(const GpuImage& img, uint32_t flags) {
    BineFrameImage s{};
    bine_frame_image_init(&s);
    s.image = img.image;
    s.view = img.view;
    s.format = static_cast<uint32_t>(img.fmt);
    s.width = img.w;
    s.height = img.h;
    s.layout_before = static_cast<uint32_t>(VK_IMAGE_LAYOUT_GENERAL);
    s.layout_after = static_cast<uint32_t>(VK_IMAGE_LAYOUT_GENERAL);
    s.quality = BINE_CHANNEL_QUALITY_EXACT;
    s.slot_flags = flags;
    return s;
}

void PluginLog(void* /*ud*/, int /*lvl*/, const char* msg) {
    std::fprintf(stderr, "[plugin] %s\n", msg ? msg : "");
}

void CreateDirP(const std::string& path) {
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' || i + 1 == path.size()) {
            if (cur != "/") ::mkdir(cur.c_str(), 0755);
        }
    }
}

void ComputeRegionMetrics(const std::vector<float>& curr_luma,
                          const std::vector<float>& prev_luma, bool has_prev, uint32_t w,
                          uint32_t h, const std::vector<Region>& regions, double* out_sharpness,
                          double* out_consistency) {
    double lap_sum = 0.0;
    uint64_t lap_cnt = 0;
    double diff_sum = 0.0;
    uint64_t diff_cnt = 0;

    std::vector<Region> regs = regions;
    if (regs.empty()) {
        const uint32_t pad = (w > 32 && h > 32) ? 16 : 2;
        regs.push_back(Region{pad, pad, w - 2 * pad, h - 2 * pad});
    }
    for (const Region& r : regs) {
        const uint32_t x0 = std::max<uint32_t>(1, r.x);
        const uint32_t y0 = std::max<uint32_t>(1, r.y);
        const uint32_t x1 = std::min<uint32_t>(w - 1, r.x + r.w);
        const uint32_t y1 = std::min<uint32_t>(h - 1, r.y + r.h);
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                const float c = curr_luma[static_cast<size_t>(y) * w + x];
                const float l = curr_luma[static_cast<size_t>(y) * w + (x - 1)];
                const float ri = curr_luma[static_cast<size_t>(y) * w + (x + 1)];
                const float u = curr_luma[static_cast<size_t>(y - 1) * w + x];
                const float d = curr_luma[static_cast<size_t>(y + 1) * w + x];
                const double lap = 4.0 * c - (l + ri + u + d);
                lap_sum += lap * lap;
                ++lap_cnt;
                if (has_prev) {
                    const double diff = c - prev_luma[static_cast<size_t>(y) * w + x];
                    diff_sum += diff * diff;
                    ++diff_cnt;
                }
            }
        }
    }
    *out_sharpness = lap_cnt > 0 ? lap_sum / static_cast<double>(lap_cnt) : 0.0;
    *out_consistency = diff_cnt > 0 ? std::sqrt(diff_sum / static_cast<double>(diff_cnt)) : 0.0;
}

} // namespace

int main(int argc, char** argv) {
    std::string capture_dir;
    std::string plugin_path;
    std::string out_dir;
    std::string mode = "all";
    std::string jitter_source = "contract";
    std::string write_pngs = "last";
    float jitter_sign_x = 1.0f;
    float jitter_sign_y = 1.0f;
    float jitter_scale = 1.0f;
    float mv_sign_x = 1.0f;
    float mv_sign_y = 1.0f;
    float mv_scale = 1.0f;
    float sharpness_override = -1.0f;
    float mv_thresh = 2.0f;
    float mv_comp_sign = -1.0f;
    bool compensate_mv = true;
    bool ignore_mv = false;
    bool use_captured_mv = false;
    bool no_reactive = false;
    bool no_transparency = false;
    bool no_hdr = false;
    int reversed_z_override = -1;
    float near_override = -1.0f;
    float far_override = -1.0f;
    float pre_exposure_override = -1.0f;
    bool reset_per_frame = false;
    bool quiet = false;
    int jitter_frame_offset = 0;
    bool has_shift_region = false;
    Region shift_region{};
    std::vector<Region> regions;

    auto parse_region = [](const char* s, Region* r) -> bool {
        return std::sscanf(s, "%u,%u,%u,%u", &r->x, &r->y, &r->w, &r->h) == 4;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--capture") capture_dir = next();
        else if (a == "--plugin") plugin_path = next();
        else if (a == "--out-dir") out_dir = next();
        else if (a == "--mode") mode = next();
        else if (a == "--jitter-source") jitter_source = next();
        else if (a == "--jitter-sign-x") jitter_sign_x = std::strtof(next(), nullptr) < 0 ? -1.0f : 1.0f;
        else if (a == "--jitter-sign-y") jitter_sign_y = std::strtof(next(), nullptr) < 0 ? -1.0f : 1.0f;
        else if (a == "--jitter-scale") jitter_scale = std::strtof(next(), nullptr);
        else if (a == "--mv-sign-x") mv_sign_x = std::strtof(next(), nullptr) < 0 ? -1.0f : 1.0f;
        else if (a == "--mv-sign-y") mv_sign_y = std::strtof(next(), nullptr) < 0 ? -1.0f : 1.0f;
        else if (a == "--mv-scale") mv_scale = std::strtof(next(), nullptr);
        else if (a == "--sharpness") sharpness_override = std::strtof(next(), nullptr);
        else if (a == "--mv-thresh") mv_thresh = std::strtof(next(), nullptr);
        else if (a == "--mv-comp-sign") mv_comp_sign = std::strtof(next(), nullptr) < 0 ? -1.0f : 1.0f;
        else if (a == "--no-compensate-mv") compensate_mv = false;
        else if (a == "--ignore-mv") ignore_mv = true;
        else if (a == "--use-captured-mv") use_captured_mv = true;
        else if (a == "--jitter-frame-offset") jitter_frame_offset = std::atoi(next());
        else if (a == "--no-reactive") no_reactive = true;
        else if (a == "--no-transparency") no_transparency = true;
        else if (a == "--no-hdr") no_hdr = true;
        else if (a == "--reversed-z") reversed_z_override = 1;
        else if (a == "--no-reversed-z") reversed_z_override = 0;
        else if (a == "--near") near_override = std::strtof(next(), nullptr);
        else if (a == "--far") far_override = std::strtof(next(), nullptr);
        else if (a == "--pre-exposure") pre_exposure_override = std::strtof(next(), nullptr);
        else if (a == "--reset-per-frame") reset_per_frame = true;
        else if (a == "--write-pngs") write_pngs = next();
        else if (a == "--quiet") quiet = true;
        else if (a == "--region") {
            Region r{};
            if (parse_region(next(), &r)) regions.push_back(r);
        } else if (a == "--shift-region") {
            has_shift_region = parse_region(next(), &shift_region);
        }
    }

    if (capture_dir.empty()) {
        std::fprintf(stderr,
                     "Usage: %s --capture <dir> [--plugin <libbine_upscaler.so>] [--out-dir <dir>]\n"
                     "  [--mode all|shift|replay] [--jitter-source contract|vs|zero]\n"
                     "  [--jitter-sign-x 1|-1] [--jitter-sign-y 1|-1] [--jitter-scale S]\n"
                     "  [--mv-sign-x 1|-1] [--mv-sign-y 1|-1] [--mv-scale S] [--ignore-mv]\n"
                     "  [--reset-per-frame] [--sharpness S] [--region x,y,w,h]\n"
                     "  [--shift-region x,y,w,h] [--mv-thresh T] [--no-compensate-mv]\n"
                     "  [--write-pngs all|last|none|stride:N]\n",
                     argv[0]);
        return 2;
    }

    std::vector<CapturedFrame> frames;
    if (!LoadCapture(capture_dir, &frames)) {
        std::fprintf(stderr, "Failed to load capture from %s\n", capture_dir.c_str());
        return 1;
    }
    if (!quiet) {
        std::printf("loaded %zu frames from %s (%ux%u -> %ux%u)\n", frames.size(),
                    capture_dir.c_str(), frames[0].rw, frames[0].rh, frames[0].dw, frames[0].dh);
    }

    if (mode == "shift" || mode == "all") {
        RunShiftAnalysis(frames, has_shift_region ? &shift_region : nullptr, mv_thresh,
                         compensate_mv, mv_comp_sign, jitter_source, jitter_frame_offset, quiet);
        if (mode == "shift") return 0;
    }

    if (plugin_path.empty()) {
        const std::string exe(argv[0]);
        const size_t slash = exe.find_last_of('/');
        plugin_path = (slash != std::string::npos ? exe.substr(0, slash + 1) : "") +
                      "libbine_upscaler.so";
    }
    if (out_dir.empty()) {
        out_dir = capture_dir + "/replay_out";
    }
    if (write_pngs != "none") {
        CreateDirP(out_dir);
    }

    void* lib = dlopen(plugin_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", plugin_path.c_str(), dlerror());
        return 1;
    }
    auto get_vtable = reinterpret_cast<BineFramePluginGetVtableFn>(
        dlsym(lib, BINE_FRAME_PLUGIN_ENTRY_POINT));
    if (!get_vtable) {
        std::fprintf(stderr, "Missing %s in %s\n", BINE_FRAME_PLUGIN_ENTRY_POINT,
                     plugin_path.c_str());
        return 1;
    }
    const BineFramePluginVtable* vtable = get_vtable();
    using ActivePathFn = const char* (*)(void*);
    auto active_path_fn =
        reinterpret_cast<ActivePathFn>(dlsym(lib, "BineUpscalerActivePath"));

    VkCtx vk{};
    if (!InitVulkan(&vk)) {
        std::fprintf(stderr, "Headless Vulkan initialization failed\n");
        return 1;
    }

    BineFrameHostInfo host{};
    host.struct_size = sizeof(host);
    host.abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
    host.instance = vk.instance;
    host.physical_device = vk.physical;
    host.device = vk.device;
    host.queue = vk.queue;
    host.queue_family_index = vk.q_family;
    host.get_instance_proc_addr = vk.gipa;
    host.get_device_proc_addr = vk.gdpa;
    host.log_fn = PluginLog;
    host.upscaler_backend = "fsr3";

    void* user_ctx = nullptr;
    if (vtable->init(&host, &user_ctx) != static_cast<int32_t>(VK_SUCCESS)) {
        std::fprintf(stderr, "Plugin init failed\n");
        return 1;
    }

    const uint32_t rw = frames[0].rw, rh = frames[0].rh;
    const uint32_t dw = frames[0].dw, dh = frames[0].dh;
    const VkFormat col_fmt = frames[0].color_fmt;
    const VkFormat dep_fmt = frames[0].depth_fmt;
    const VkFormat mv_fmt = frames[0].motion_fmt;
    const VkFormat react_fmt = frames[0].reactive_fmt;
    const VkFormat out_fmt = frames[0].out_fmt;

    GpuImage img_col = MakeImage(vk, col_fmt, rw, rh,
                                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                 VK_IMAGE_ASPECT_COLOR_BIT);
    GpuImage img_dep = MakeImage(vk, dep_fmt, rw, rh,
                                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                 VK_IMAGE_ASPECT_DEPTH_BIT);
    GpuImage img_mv = MakeImage(vk, mv_fmt, rw, rh,
                                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT);
    GpuImage img_react = MakeImage(vk, react_fmt, rw, rh,
                                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                   VK_IMAGE_ASPECT_COLOR_BIT);
    GpuImage img_trans = MakeImage(vk, VK_FORMAT_R8_UNORM, rw, rh,
                                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                   VK_IMAGE_ASPECT_COLOR_BIT);
    GpuImage img_out = MakeImage(
        vk, out_fmt, dw, dh,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);

    GpuBuffer stg_col = MakeBuffer(vk, static_cast<VkDeviceSize>(rw) * rh * FormatBpp(col_fmt),
                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    GpuBuffer stg_dep = MakeBuffer(vk, static_cast<VkDeviceSize>(rw) * rh * FormatBpp(dep_fmt),
                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    GpuBuffer stg_mv = MakeBuffer(vk, static_cast<VkDeviceSize>(rw) * rh * FormatBpp(mv_fmt),
                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    GpuBuffer stg_react = MakeBuffer(vk, static_cast<VkDeviceSize>(rw) * rh * FormatBpp(react_fmt),
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    GpuBuffer stg_trans = MakeBuffer(vk, static_cast<VkDeviceSize>(rw) * rh,
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    GpuBuffer stg_out = MakeBuffer(vk, static_cast<VkDeviceSize>(dw) * dh * FormatBpp(out_fmt),
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    uint32_t stride = 1;
    if (write_pngs.rfind("stride:", 0) == 0) {
        stride = std::max(1u, static_cast<uint32_t>(std::strtoul(write_pngs.c_str() + 7, nullptr, 10)));
    }

    std::vector<float> prev_out_luma;
    std::vector<float> prev_out_srgb;
    double sharp_sum = 0.0, srgb_sharp_sum = 0.0, cons_sum = 0.0;
    size_t sharp_cnt = 0, cons_cnt = 0;
    std::string last_active_path;

    for (size_t k = 0; k < frames.size(); ++k) {
        const CapturedFrame& f = frames[k];
        std::memcpy(stg_col.mapped, f.color.data(), std::min(f.color.size(), size_t(stg_col.size)));
        std::memcpy(stg_dep.mapped, f.depth.data(), std::min(f.depth.size(), size_t(stg_dep.size)));
        if (ignore_mv) {
            std::memset(stg_mv.mapped, 0, size_t(stg_mv.size));
        } else {
            std::memcpy(stg_mv.mapped, f.motion.data(),
                        std::min(f.motion.size(), size_t(stg_mv.size)));
        }
        if (!f.has_reactive || no_reactive) {
            std::memset(stg_react.mapped, 0, size_t(stg_react.size));
        } else {
            std::memcpy(stg_react.mapped, f.reactive.data(),
                        std::min(f.reactive.size(), size_t(stg_react.size)));
        }
        if (f.has_transparency) {
            std::memcpy(stg_trans.mapped, f.transparency.data(),
                        std::min(f.transparency.size(), size_t(stg_trans.size)));
        }

        vk.reset_command_buffer(vk.cmd, 0);
        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk.begin_command_buffer(vk.cmd, &cbi);

        auto barrier = [&](VkImage img, VkImageAspectFlags asp, VkImageLayout old_l,
                           VkImageLayout new_l, VkAccessFlags sa, VkAccessFlags da,
                           VkPipelineStageFlags ss, VkPipelineStageFlags ds) {
            VkImageMemoryBarrier b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.oldLayout = old_l;
            b.newLayout = new_l;
            b.srcAccessMask = sa;
            b.dstAccessMask = da;
            b.image = img;
            b.subresourceRange = {asp, 0, 1, 0, 1};
            vk.cmd_pipeline_barrier(vk.cmd, ss, ds, 0, 0, nullptr, 0, nullptr, 1, &b);
        };

        auto upload = [&](const GpuBuffer& buf, const GpuImage& img, VkImageAspectFlags asp) {
            barrier(img.image, asp, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkBufferImageCopy r{};
            r.imageSubresource = {asp, 0, 0, 1};
            r.imageExtent = {img.w, img.h, 1};
            vk.cmd_copy_buffer_to_image(vk.cmd, buf.buf, img.image,
                                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
            barrier(img.image, asp, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                    VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        };

        upload(stg_col, img_col, VK_IMAGE_ASPECT_COLOR_BIT);
        upload(stg_dep, img_dep, VK_IMAGE_ASPECT_DEPTH_BIT);
        upload(stg_mv, img_mv, VK_IMAGE_ASPECT_COLOR_BIT);
        upload(stg_react, img_react, VK_IMAGE_ASPECT_COLOR_BIT);
        if (f.has_transparency) upload(stg_trans, img_trans, VK_IMAGE_ASPECT_COLOR_BIT);
        barrier(img_out.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        BineUpscalerDispatchDesc desc;
        bine_upscaler_dispatch_desc_init(&desc);
        desc.command_buffer = vk.cmd;
        desc.tier = BINE_INPUT_TIER_SYNTHESIZED_DRS;
        desc.frame_index = f.frame_index;
        desc.dt_seconds = f.frame_time_ms / 1000.0f;
        desc.pre_exposure = pre_exposure_override > 0.0f ? pre_exposure_override : f.pre_exposure;
        desc.near_plane = near_override > 0.0f ? near_override : f.near_plane;
        desc.far_plane = far_override > 0.0f ? far_override : f.far_plane;
        desc.inputs.colour = Slot(img_col, BINE_FRAME_IMAGE_READ);
        desc.inputs.depth = Slot(img_dep, BINE_FRAME_IMAGE_READ | BINE_FRAME_IMAGE_DEPTH);
        if (f.use_game_motion || use_captured_mv || ignore_mv) {
            desc.inputs.motion_vectors = Slot(img_mv, BINE_FRAME_IMAGE_READ);
        }
        desc.inputs.reactive_mask = Slot(img_react, BINE_FRAME_IMAGE_READ);
        if (f.has_transparency && !no_transparency) {
            desc.transparency_compose_mask = Slot(img_trans, BINE_FRAME_IMAGE_READ);
        }
        auto pick_j = [&](const CapturedFrame& cf, float* x, float* y) {
            if (jitter_source == "zero") {
                *x = 0.0f;
                *y = 0.0f;
            } else if (jitter_source == "vs") {
                *x = cf.vs_jitter_px[0] * jitter_scale * jitter_sign_x;
                *y = cf.vs_jitter_px[1] * jitter_scale * jitter_sign_y;
            } else {
                *x = cf.contract_jitter_px[0] * jitter_scale * jitter_sign_x;
                *y = cf.contract_jitter_px[1] * jitter_scale * jitter_sign_y;
            }
        };
        auto idx_off = [&](long idx) -> size_t {
            const long s = idx + jitter_frame_offset;
            return static_cast<size_t>(std::clamp<long>(s, 0, static_cast<long>(frames.size() - 1)));
        };
        pick_j(frames[idx_off(static_cast<long>(k))], &desc.inputs.jitter_x, &desc.inputs.jitter_y);
        if (k > 0) {
            pick_j(frames[idx_off(static_cast<long>(k) - 1)], &desc.inputs.prev_jitter_x,
                   &desc.inputs.prev_jitter_y);
        } else {
            desc.inputs.prev_jitter_x = desc.inputs.jitter_x;
            desc.inputs.prev_jitter_y = desc.inputs.jitter_y;
        }
        desc.inputs.mv_scale_x = f.mv_scale[0] * mv_scale * mv_sign_x;
        desc.inputs.mv_scale_y = f.mv_scale[1] * mv_scale * mv_sign_y;
        desc.inputs.render_width = rw;
        desc.inputs.render_height = rh;
        desc.inputs.display_width = dw;
        desc.inputs.display_height = dh;
        desc.inputs.sharpness = sharpness_override >= 0.0f ? sharpness_override : f.sharpness;
        desc.inputs.reset = (reset_per_frame || k == 0 || f.reset) ? 1u : 0u;
        const bool use_rev_z = reversed_z_override >= 0 ? (reversed_z_override != 0) : f.reversed_z;
        const bool use_hdr = no_hdr ? false : f.hdr;
        desc.inputs.flags =
            (use_rev_z ? static_cast<uint32_t>(BINE_FRAME_DISPATCH_REVERSED_Z) : 0u) |
            (use_hdr ? static_cast<uint32_t>(BINE_FRAME_DISPATCH_HDR) : 0u) |
            (f.mv_is_pixel_space ? static_cast<uint32_t>(BINE_FRAME_DISPATCH_MV_PIXEL_SPACE) : 0u) |
            (desc.inputs.reset ? static_cast<uint32_t>(BINE_FRAME_DISPATCH_CAMERA_CUT) : 0u);
        desc.inputs.jitter_quality = BINE_CHANNEL_QUALITY_EXACT;
        desc.inputs.camera_quality =
            f.camera_quality ? f.camera_quality : static_cast<uint32_t>(BINE_CHANNEL_QUALITY_EXACT);
        std::memcpy(desc.inputs.camera_view, f.camera_view, sizeof(f.camera_view));
        if (near_override > 0.0f || far_override > 0.0f || reversed_z_override >= 0) {
            std::memset(desc.inputs.camera_proj, 0, sizeof(desc.inputs.camera_proj));
            desc.inputs.camera_proj[0] = 1.0f;
            desc.inputs.camera_proj[5] = 1.0f;
            desc.inputs.camera_proj[10] = 1.0f;
            desc.inputs.camera_proj[15] = 1.0f;
        } else {
            std::memcpy(desc.inputs.camera_proj, f.camera_proj, sizeof(f.camera_proj));
        }
        std::memcpy(desc.inputs.inv_view_proj, f.inv_view_proj, sizeof(f.inv_view_proj));
        std::memcpy(desc.inputs.prev_view_proj, f.prev_view_proj, sizeof(f.prev_view_proj));
        desc.output_colour = Slot(img_out, BINE_FRAME_IMAGE_WRITE);

        if (vtable->dispatch_upscaler(user_ctx, &desc) != BINE_FRAME_EVAL_EXECUTED) {
            std::fprintf(stderr, "dispatch_upscaler failed at frame %zu\n", k);
            return 1;
        }
        const char* active_path = active_path_fn ? active_path_fn(user_ctx) : nullptr;
        if (active_path == nullptr || std::strcmp(active_path, "FSR 3.1") != 0) {
            std::fprintf(stderr,
                         "ASSERT FAILED at frame %zu: active_path='%s' (expected 'FSR 3.1')\n",
                         k, active_path ? active_path : "(null)");
            return 1;
        }
        last_active_path = active_path;

        barrier(img_out.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy rcopy{};
        rcopy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        rcopy.imageExtent = {dw, dh, 1};
        vk.cmd_copy_image_to_buffer(vk.cmd, img_out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    stg_out.buf, 1, &rcopy);
        vk.end_command_buffer(vk.cmd);

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &vk.cmd;
        vk.queue_submit(vk.queue, 1, &si, VK_NULL_HANDLE);
        vk.queue_wait_idle(vk.queue);

        std::vector<float> curr_luma(static_cast<size_t>(dw) * dh, 0.0f);
        std::vector<float> curr_srgb(static_cast<size_t>(dw) * dh, 0.0f);
        std::vector<uint8_t> rgba8(static_cast<size_t>(dw) * dh * 4, 255);
        const uint32_t out_bpp = FormatBpp(out_fmt);
        const auto* out_ptr = static_cast<const uint8_t*>(stg_out.mapped);
        for (uint32_t y = 0; y < dh; ++y) {
            for (uint32_t x = 0; x < dw; ++x) {
                const size_t idx = static_cast<size_t>(y) * dw + x;
                float rgb[3]{};
                DecodeColorPixel(out_ptr + idx * out_bpp, out_fmt, rgb);
                curr_luma[idx] = std::max(0.0f, 0.2126f * rgb[0] + 0.7152f * rgb[1] + 0.0722f * rgb[2]);
                if (f.hdr || out_fmt == VK_FORMAT_R16G16B16A16_SFLOAT) {
                    for (int c = 0; c < 3; ++c) {
                        const float tm = std::max(0.0f, rgb[c]) / (1.0f + std::max(0.0f, rgb[c]));
                        rgba8[idx * 4 + c] =
                            static_cast<uint8_t>(std::round(LinearToSrgb(tm) * 255.0f));
                    }
                } else {
                    for (int c = 0; c < 3; ++c) {
                        rgba8[idx * 4 + c] =
                            static_cast<uint8_t>(std::round(std::clamp(rgb[c], 0.0f, 1.0f) * 255.0f));
                    }
                }
                curr_srgb[idx] = 0.2126f * rgba8[idx * 4 + 0] + 0.7152f * rgba8[idx * 4 + 1] +
                                 0.0722f * rgba8[idx * 4 + 2];
            }
        }

        double sharp = 0.0, srgb_sharp = 0.0, cons = 0.0, srgb_cons = 0.0;
        ComputeRegionMetrics(curr_luma, prev_out_luma, !prev_out_luma.empty(), dw, dh, regions,
                             &sharp, &cons);
        ComputeRegionMetrics(curr_srgb, prev_out_srgb, !prev_out_srgb.empty(), dw, dh, regions,
                             &srgb_sharp, &srgb_cons);
        if (!quiet) {
            std::printf("  frame[%02zu] f=%llu rst=%u path=\"%s\" jitter=(%+.5f,%+.5f) "
                        "sharp_lin=%.6f sharp_srgb=%.2f\n",
                        k, static_cast<unsigned long long>(f.frame_index), desc.inputs.reset,
                        active_path, desc.inputs.jitter_x, desc.inputs.jitter_y, sharp,
                        srgb_sharp);
        }
        if (k >= frames.size() / 2) {
            sharp_sum += sharp;
            srgb_sharp_sum += srgb_sharp;
            ++sharp_cnt;
            if (!prev_out_luma.empty()) {
                cons_sum += cons;
                ++cons_cnt;
            }
        }
        prev_out_luma = std::move(curr_luma);
        prev_out_srgb = std::move(curr_srgb);

        const bool should_write =
            (write_pngs == "all") ||
            (write_pngs == "last" && k + 1 == frames.size()) ||
            (write_pngs.rfind("stride:", 0) == 0 && (k % stride) == 0);
        if (should_write) {
            char pbuf[512];
            std::snprintf(pbuf, sizeof(pbuf), "%s/out_%06llu.png", out_dir.c_str(),
                          static_cast<unsigned long long>(f.frame_index));
            WriteRgbPng(pbuf, dw, dh, rgba8.data());
        }
    }

    std::printf("replay_metrics: frames=%zu settled_sharpness=%.6f settled_consistency_rmse=%.6f "
                "settled_srgb_sharpness=%.2f active_path=\"%s\" "
                "(jitter_src=%s jsign=(%.0f,%.0f) jscale=%.2f joff=%d mvsign=(%.0f,%.0f) "
                "ignore_mv=%d use_cap_mv=%d reset=%d)\n",
                frames.size(), sharp_cnt > 0 ? sharp_sum / sharp_cnt : 0.0,
                cons_cnt > 0 ? cons_sum / cons_cnt : 0.0,
                sharp_cnt > 0 ? srgb_sharp_sum / sharp_cnt : 0.0, last_active_path.c_str(),
                jitter_source.c_str(), jitter_sign_x, jitter_sign_y, jitter_scale,
                jitter_frame_offset, mv_sign_x, mv_sign_y, ignore_mv ? 1 : 0,
                use_captured_mv ? 1 : 0, reset_per_frame ? 1 : 0);

    vtable->shutdown(user_ctx);
    FreeImage(vk, &img_col);
    FreeImage(vk, &img_dep);
    FreeImage(vk, &img_mv);
    FreeImage(vk, &img_react);
    FreeImage(vk, &img_trans);
    FreeImage(vk, &img_out);
    FreeBuffer(vk, &stg_col);
    FreeBuffer(vk, &stg_dep);
    FreeBuffer(vk, &stg_mv);
    FreeBuffer(vk, &stg_react);
    FreeBuffer(vk, &stg_trans);
    FreeBuffer(vk, &stg_out);
    vk.destroy_command_pool(vk.device, vk.pool, nullptr);
    vk.destroy_device(vk.device, nullptr);
    vk.destroy_instance(vk.instance, nullptr);
    dlclose(lib);
    if (vk.libvk) dlclose(vk.libvk);
    return 0;
}
