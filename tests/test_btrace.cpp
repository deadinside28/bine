// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// The `.btrace` telemetry container, the image compare and the headless replay path: a
// roundtrip of every section, refusals on truncated/corrupted/oversized files, the pixel metrics
// on shifts/noise/inversion, PPM/PAM I/O, and the bine-replay CLI on a synthetic trace.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <xxhash.h>

#include "capture/binecap.h"
#include "capture/btrace.h"
#include "capture/image_diff.h"

#ifndef _WIN32
#include <sys/wait.h>
#endif

namespace {

namespace Cap = BineCap;
namespace Trace = BineTrace;
namespace Diff = ImageDiff;
namespace fs = std::filesystem;

int failures = 0;

void Expect(bool condition, std::string_view what) {
    if (!condition) {
        std::printf("FAIL: %s\n", std::string(what).c_str());
        ++failures;
    }
}

// --- raw GCN encoding (the same fixture shape as test_binecap.cpp) ------------------------

void Put64(std::vector<u32>& code, u64 value) {
    code.push_back(u32(value));
    code.push_back(u32(value >> 32));
}

u32 Vop1(u32 opcode, u32 src0, u32 vdst) {
    return (0x3Fu << 25) | (opcode << 9) | src0 | (vdst << 17);
}

u32 Vop2(u32 opcode, u32 src0, u32 src1, u32 vdst) {
    return (opcode << 25) | (256u + src0) | (src1 << 9) | (vdst << 17);
}

u64 BufferLoadX4(u32 data, u32 vaddr, u32 sharp, u32 offset) {
    const u64 word0 = (0x38ull << 26) | (14ull << 18) | (offset & 0xFFFu);
    const u64 word1 = u64(vaddr) | (u64(data) << 8) | (u64(sharp) << 16) | (0x7Full << 24);
    return word0 | (word1 << 32);
}

u64 Export(u32 target, u32 en, u32 compr, u32 done, u32 vm, u32 x, u32 y, u32 z, u32 w) {
    const u64 word0 = (0x3Eull << 26) | u64(en) | (u64(target) << 4) | (u64(compr) << 10) |
                      (u64(done) << 11) | (u64(vm) << 12);
    const u64 word1 = u64(x) | (u64(y) << 8) | (u64(z) << 16) | (u64(w) << 24);
    return word0 | (word1 << 32);
}

std::vector<u32> CameraVertex() {
    std::vector<u32> code;
    for (u32 row = 0; row < 4; ++row) {
        Put64(code, BufferLoadX4(8 + row * 4, 0, 0, row * 16));
    }
    for (u32 row = 0; row < 4; ++row) {
        const u32 out = 24 + row;
        code.push_back(Vop2(8, 8 + row * 4, 4, out));
        code.push_back(Vop2(31, 9 + row * 4, 5, out));
        code.push_back(Vop2(31, 10 + row * 4, 6, out));
        code.push_back(Vop2(3, out, 11 + row * 4, out));
    }
    Put64(code, Export(12, 0xF, 0, 1, 1, 24, 25, 26, 27));
    code.push_back(0xBF810000u);
    return code;
}

std::vector<u32> ConstantPixel() {
    std::vector<u32> code;
    for (u32 reg = 0; reg < 4; ++reg) {
        code.push_back(Vop1(1, 242, reg));
    }
    Put64(code, Export(0, 0xF, 0, 1, 0, 0, 1, 2, 3));
    code.push_back(0xBF810000u);
    return code;
}

Cap::Record MakeRecord(Cap::Stage stage, u64 hash, std::vector<u32> code) {
    Cap::Record record;
    record.stage = stage;
    record.hash = hash;
    record.code = std::move(code);
    record.user_data = {0x03020100u, 0x07060504u, 0x0b0a0908u, 0x0f0e0d0cu};
    record.user_data_mask = 0xFu;
    record.color_formats[0] = Cap::ColorFormat{4, 7, 0, 0};
    Cap::Descriptor descriptor;
    descriptor.kind = Cap::DescriptorKind::Buffer;
    descriptor.dword_count = 4;
    descriptor.reg = 0;
    descriptor.dwords = {0x01020304u, 0x11121314u, 0x21222324u, 0x31323334u};
    record.descriptors.push_back(descriptor);
    Cap::ConstantSlice slice;
    slice.bytes.resize(64);
    for (size_t i = 0; i < slice.bytes.size(); ++i) {
        slice.bytes[i] = u8(i * 3 + 1);
    }
    record.constants.push_back(std::move(slice));
    return record;
}

Cap::File ShaderFixture() {
    Cap::File file;
    file.records.push_back(MakeRecord(Cap::Stage::Vertex, 0x1122334455667788ull, CameraVertex()));
    file.records.push_back(MakeRecord(Cap::Stage::Pixel, 0x99aabbccddeeff00ull, ConstantPixel()));
    return file;
}

// --- images -------------------------------------------------------------------------------

Diff::Image Gradient(u32 width, u32 height) {
    Diff::Image image;
    image.width = width;
    image.height = height;
    image.rgba.resize(size_t(width) * height * 4);
    for (u32 y = 0; y < height; ++y) {
        for (u32 x = 0; x < width; ++x) {
            const size_t at = (size_t(y) * width + x) * 4;
            image.rgba[at + 0] = u8((x * 4 + y * 2) & 0xFF);
            image.rgba[at + 1] = u8((x * 2 + y * 5) & 0xFF);
            image.rgba[at + 2] = u8((x + y * 3) & 0xFF);
            image.rgba[at + 3] = 255;
        }
    }
    return image;
}

Diff::Image Stripes(u32 width, u32 height, u32 shift = 0) {
    Diff::Image image;
    image.width = width;
    image.height = height;
    image.rgba.resize(size_t(width) * height * 4);
    for (u32 y = 0; y < height; ++y) {
        for (u32 x = 0; x < width; ++x) {
            const u32 source_x = (x + shift) % width;
            const bool light = ((source_x / 2 + y / 2) & 1u) != 0;
            const u8 value = light ? 235 : 20;
            const size_t at = (size_t(y) * width + x) * 4;
            image.rgba[at + 0] = value;
            image.rgba[at + 1] = u8(light ? 225 : 30);
            image.rgba[at + 2] = value;
            image.rgba[at + 3] = 255;
        }
    }
    return image;
}

void Invert(Diff::Image& image) {
    for (size_t i = 0; i < image.rgba.size(); i += 4) {
        image.rgba[i + 0] = u8(255 - image.rgba[i + 0]);
        image.rgba[i + 1] = u8(255 - image.rgba[i + 1]);
        image.rgba[i + 2] = u8(255 - image.rgba[i + 2]);
    }
}

// --- fixtures -----------------------------------------------------------------------------

Trace::Environment EnvFixture() {
    Trace::Environment environment;
    environment.vendor_id = 0x1002;
    environment.device_id = 0x73BF;
    environment.driver_version = 0x02003000;
    environment.gpu_name = "AMD Radeon RX 6800 XT (RADV NAVI21)";
    environment.bine_version = "0.7-test";
    environment.git_hash = "417e163";
    environment.switches = {{"BB_SHADER_V2", "on"}, {"BB_FAST_DRAW_STATE", "1"}};
    return environment;
}

Trace::Frame FrameFixture() {
    Trace::Frame frame;
    frame.frame_number = 1716;
    frame.fps_x100 = 5975;
    frame.draws = 1716;
    frame.v2_draws = 1671;
    frame.stage_a_us_x100 = 123456;
    frame.stage_b_us_x100 = 98765;
    frame.vram_used_mb = 4096;
    frame.ring_submits = 42;
    frame.ring_waits = 3;
    frame.gpu_waits = 7;
    return frame;
}

Trace::ReferenceImage ImageFixture() {
    Trace::ReferenceImage image;
    image.name = "hud-corner";
    image.width = 32;
    image.height = 24;
    image.pixels.resize(size_t(image.width) * image.height * 4);
    // Half a flat run, half a gradient: pack-bits beats raw and the reader must agree.
    for (u32 y = 0; y < image.height; ++y) {
        for (u32 x = 0; x < image.width; ++x) {
            const size_t at = (size_t(y) * image.width + x) * 4;
            const bool flat = y < image.height / 2;
            image.pixels[at + 0] = flat ? 32 : u8(x * 8);
            image.pixels[at + 1] = flat ? 32 : u8(y * 10);
            image.pixels[at + 2] = flat ? 32 : u8(x + y);
            image.pixels[at + 3] = 255;
        }
    }
    image.pixel_hash = Trace::PixelHash(image.pixels);
    return image;
}

Trace::File TraceFixture() {
    Trace::File file;
    file.environment = EnvFixture();
    file.frame = FrameFixture();
    file.shaders = ShaderFixture();
    file.images.push_back(ImageFixture());
    return file;
}

void FixTraceChecksum(std::vector<u8>& bytes) {
    const u64 hash =
        XXH3_64bits(bytes.data() + Trace::HeaderSize, bytes.size() - Trace::HeaderSize);
    for (u32 byte = 0; byte < 8; ++byte) {
        bytes[32 + byte] = u8(hash >> (byte * 8));
    }
}

void TestTraceRoundtrip(const fs::path& dir) {
    const Trace::File file = TraceFixture();
    std::vector<u8> bytes;
    std::string error;
    Expect(Trace::Serialize(file, bytes, &error), "serialize a full trace");
    Expect(bytes.size() > Trace::HeaderSize, "serialized trace has a payload");
    Expect(std::equal(Trace::Magic.begin(), Trace::Magic.end(), bytes.begin()), "trace magic");
    Expect(bytes[8] == Trace::Version && bytes[9] == 0 && bytes[10] == 0 && bytes[11] == 0,
           "version 1 in the trace header");
    Expect(bytes[12] == Trace::HeaderSize && bytes[13] == 0, "48-byte header size");
    Expect(bytes[20] == 4 && bytes[21] == 0, "four sections in the header");

    std::vector<u8> again;
    Expect(Trace::Serialize(file, again, &error) && again == bytes,
           "serialization is byte-deterministic");

    Trace::Header header;
    Expect(Trace::ReadHeader(bytes, header, &error), "read the trace header");
    Expect(header.version == Trace::Version && header.section_count == 4,
           "header fields match");
    Expect(header.payload_size == bytes.size() - Trace::HeaderSize, "payload size matches");

    Trace::File decoded;
    Expect(Trace::Deserialize(bytes, decoded, &error), "deserialize the trace");
    Expect(decoded == file, "every section survives the roundtrip");
    Expect(decoded.environment.has_value() && decoded.environment->switches.size() == 2,
           "environment switches survive");
    Expect(decoded.frame.has_value() && decoded.frame->draws == 1716, "frame counters survive");
    Expect(decoded.images.size() == 1 &&
               decoded.images[0].pixel_hash == Trace::PixelHash(decoded.images[0].pixels),
           "reference image hash is verified on load");
    Expect(decoded.shaders.records.size() == 2, "nested shader capture survives");

    const fs::path path = dir / "fixture.btrace";
    Expect(Trace::Save(path, file, &error), "save the trace");
    Trace::File loaded;
    Expect(Trace::Load(path, loaded, &error), "load the trace");
    Expect(loaded == file, "saved and loaded trace equals the source");

    // XXH3 covers the payload: one flipped byte is caught before parsing.
    std::vector<u8> corrupt = bytes;
    corrupt[corrupt.size() - 1] ^= 0x5A;
    Trace::File scratch;
    Expect(!Trace::Deserialize(corrupt, scratch, &error), "checksum catches a corrupt payload");

    // Every prefix must be refused, never read past its end.
    for (const size_t cut : {size_t(0), size_t(4), size_t(8), size_t(16), size_t(40),
                             size_t(47), size_t(48), size_t(49), size_t(64), bytes.size() / 2,
                             bytes.size() - 1}) {
        if (cut >= bytes.size()) {
            continue;
        }
        Expect(!Trace::Deserialize(std::span<const u8>(bytes.data(), cut), scratch, &error),
               "truncated trace is refused");
    }

    // Header fields are validated before any payload allocation.
    corrupt = bytes;
    corrupt[8] = 2;
    Expect(!Trace::Deserialize(corrupt, scratch, &error), "unknown trace version is refused");
    corrupt = bytes;
    corrupt[12] = 0x28;
    Expect(!Trace::Deserialize(corrupt, scratch, &error), "unknown header size is refused");
    corrupt = bytes;
    corrupt[16] = 1;
    Expect(!Trace::Deserialize(corrupt, scratch, &error), "unknown header flags are refused");
    corrupt = bytes;
    corrupt[20] = 0xFF;
    Expect(!Trace::Deserialize(corrupt, scratch, &error), "section count is bounded");
    corrupt = bytes;
    corrupt[24] ^= 1;
    Expect(!Trace::Deserialize(corrupt, scratch, &error), "payload size is validated");
    corrupt = bytes;
    corrupt[32] ^= 1;
    Expect(!Trace::Deserialize(corrupt, scratch, &error), "payload hash is validated");
    corrupt = bytes;
    corrupt[40] = 1;
    Expect(!Trace::Deserialize(corrupt, scratch, &error), "header reserved field is validated");

    Trace::File empty;
    Expect(!Trace::Serialize(empty, bytes, &error), "an empty trace is refused");
}

void TestTraceHardLimits(const fs::path& dir) {
    // An image-only trace: the first section payload starts at HeaderSize + 16, its image count
    // at +0 and the first image's width at +4.
    Trace::File file;
    file.images.push_back(ImageFixture());
    std::vector<u8> bytes;
    std::string error;
    Expect(Trace::Serialize(file, bytes, &error), "serialize an image-only trace");
    const size_t images_payload = Trace::HeaderSize + 16;
    const size_t count_at = images_payload;
    const size_t width_at = images_payload + 4;
    const size_t height_at = images_payload + 8;

    std::vector<u8> corrupt = bytes;
    corrupt[count_at] = 17; // MaxReferenceImages + 1
    FixTraceChecksum(corrupt);
    Trace::File scratch;
    std::string limit_error;
    Expect(!Trace::Deserialize(corrupt, scratch, &limit_error),
           "more than 16 reference images is refused");
    Expect(limit_error.find("reference images") != std::string::npos,
           "the refusal names the image count");

    corrupt = bytes;
    corrupt[width_at] = 0x00;
    corrupt[width_at + 1] = 0x10; // 4096 wide.
    corrupt[height_at] = 0x00;
    corrupt[height_at + 1] = 0x10; // 4096 high: 64 MiB of RGBA.
    FixTraceChecksum(corrupt);
    limit_error.clear();
    Expect(!Trace::Deserialize(corrupt, scratch, &limit_error),
           "a reference image larger than 16 MiB is refused");
    Expect(limit_error.find("16 MiB") != std::string::npos,
           "the refusal names the 16 MiB limit");

    // A valid checksum is not enough: the image's own hash must match its pixels.
    corrupt = bytes;
    corrupt[corrupt.size() - 1] ^= 1;
    FixTraceChecksum(corrupt);
    limit_error.clear();
    Expect(!Trace::Deserialize(corrupt, scratch, &limit_error),
           "a reference image with a bad pixel hash is refused");
    Expect(limit_error.find("checksum") != std::string::npos,
           "the refusal names the image checksum");

    Trace::ReferenceImage too_wide;
    too_wide.width = Trace::MaxReferenceDimension + 1;
    too_wide.height = 1;
    too_wide.pixels.resize(4);
    Trace::File invalid;
    invalid.images.push_back(too_wide);
    Expect(!Trace::Serialize(invalid, bytes, &error),
           "serialize refuses an out-of-range image dimension");

    Trace::ReferenceImage mismatched;
    mismatched.width = 2;
    mismatched.height = 2;
    mismatched.pixels.resize(8);
    invalid.images.clear();
    invalid.images.push_back(mismatched);
    Expect(!Trace::Serialize(invalid, bytes, &error),
           "serialize refuses pixels that do not match the dimensions");

    // An unknown section must be skipped, not rejected: a newer writer stays readable.
    const Trace::File base = TraceFixture();
    Expect(Trace::Serialize(base, bytes, &error), "serialize the base trace");
    std::vector<u8> extended = bytes;
    const u32 old_sections = u32(extended[20] | (extended[21] << 8) | (extended[22] << 16) |
                                 (u32(extended[23]) << 24));
    const u64 old_payload = u64(extended.size() - Trace::HeaderSize);
    // Append tag=99, reserved=0, size=0.
    for (u32 byte = 0; byte < 4; ++byte) {
        extended.push_back(u8(99u >> (byte * 8)));
        extended.push_back(0);
    }
    for (u32 byte = 0; byte < 8; ++byte) {
        extended.push_back(0);
    }
    const u32 new_sections = old_sections + 1;
    for (u32 byte = 0; byte < 4; ++byte) {
        extended[20 + byte] = u8(new_sections >> (byte * 8));
    }
    const u64 new_payload = old_payload + 16;
    for (u32 byte = 0; byte < 8; ++byte) {
        extended[24 + byte] = u8(new_payload >> (byte * 8));
    }
    FixTraceChecksum(extended);
    Trace::File skipped;
    Expect(Trace::Deserialize(extended, skipped, &error) && skipped == base,
           "unknown sections are skipped");

    // Environment-only traces make duplicate/reserved/trailing section checks easy to build.
    Trace::File env_only;
    env_only.environment = EnvFixture();
    std::vector<u8> single;
    Expect(Trace::Serialize(env_only, single, &error), "serialize an environment-only trace");
    const u64 section_size = u64(single.size() - Trace::HeaderSize);
    const auto put_u32 = [](std::vector<u8>& bytes, size_t at, u32 value) {
        for (u32 byte = 0; byte < 4; ++byte) {
            bytes[at + byte] = u8(value >> (byte * 8));
        }
    };
    const auto put_u64 = [](std::vector<u8>& bytes, size_t at, u64 value) {
        for (u32 byte = 0; byte < 8; ++byte) {
            bytes[at + byte] = u8(value >> (byte * 8));
        }
    };

    std::vector<u8> duplicated = single;
    duplicated.insert(duplicated.end(), single.begin() + std::ptrdiff_t(Trace::HeaderSize),
                      single.end());
    put_u32(duplicated, 20, 2);
    put_u64(duplicated, 24, section_size * 2);
    FixTraceChecksum(duplicated);
    limit_error.clear();
    Expect(!Trace::Deserialize(duplicated, scratch, &limit_error),
           "a duplicate known section is refused");
    Expect(limit_error.find("duplicate") != std::string::npos,
           "the refusal names the duplicate section");

    std::vector<u8> reserved_section = single;
    reserved_section[Trace::HeaderSize + 4] = 1;
    FixTraceChecksum(reserved_section);
    limit_error.clear();
    Expect(!Trace::Deserialize(reserved_section, scratch, &limit_error),
           "a non-zero section reserved field is refused");
    Expect(limit_error.find("reserved") != std::string::npos,
           "the refusal names the reserved field");

    std::vector<u8> trailing = single;
    trailing.push_back(0);
    put_u64(trailing, 24, section_size + 1);
    FixTraceChecksum(trailing);
    limit_error.clear();
    Expect(!Trace::Deserialize(trailing, scratch, &limit_error),
           "trailing bytes after the last section are refused");
    Expect(limit_error.find("trailing") != std::string::npos,
           "the refusal names the trailing bytes");

    (void)dir;
}

void TestTraceImageCodecs() {
    Trace::File file;
    Trace::ReferenceImage long_run;
    long_run.name = "long-run";
    long_run.width = 300;
    long_run.height = 1;
    long_run.pixels.assign(300 * 4, 7); // 1200 identical bytes: several repeat runs

    Trace::ReferenceImage stripes;
    stripes.name = "stripes";
    stripes.width = 256;
    stripes.height = 1;
    stripes.pixels.resize(256 * 4);
    for (size_t pixel = 0; pixel < 256; ++pixel) {
        const u8 value = pixel % 2 == 0 ? 0 : 255;
        for (size_t channel = 0; channel < 4; ++channel) {
            stripes.pixels[pixel * 4 + channel] = value;
        }
    }

    Trace::ReferenceImage noise;
    noise.name = "noise";
    noise.width = 31;
    noise.height = 17;
    noise.pixels.resize(31 * 17 * 4);
    u32 state = 0x12345678u;
    for (u8& byte : noise.pixels) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        byte = u8(state);
    }

    file.images = {long_run, stripes, noise};
    std::vector<u8> bytes;
    std::string error;
    Expect(Trace::Serialize(file, bytes, &error), "serialize the image codec fixtures");
    Trace::File decoded;
    Expect(Trace::Deserialize(bytes, decoded, &error), "deserialize the image codec fixtures");
    Expect(decoded == file, "pack-bits and raw images both roundtrip");
    Expect(decoded.images.size() == 3, "all codec fixtures load");
    for (size_t i = 0; i < decoded.images.size() && i < file.images.size(); ++i) {
        Expect(decoded.images[i].pixel_hash == Trace::PixelHash(file.images[i].pixels),
               "each codec fixture keeps its pixel hash");
    }

    // Walk the image table: a long run must use pack-bits, incompressible noise must stay raw.
    size_t at = Trace::HeaderSize + 16 + 4;
    const u32 encodings[3] = {u32(Trace::Encoding::PackBits), u32(Trace::Encoding::PackBits),
                              u32(Trace::Encoding::Raw)};
    for (size_t i = 0; i < 3 && at + 40 <= bytes.size(); ++i) {
        u32 encoding = 0, name_size = 0;
        u64 data_size = 0;
        std::memcpy(&encoding, bytes.data() + at + 12, 4);
        std::memcpy(&name_size, bytes.data() + at + 16, 4);
        std::memcpy(&data_size, bytes.data() + at + 32, 8);
        Expect(encoding == encodings[i], "the serializer picks the expected image encoding");
        at += 40 + name_size + size_t(data_size);
    }
}

void TestImageDiff(const fs::path& dir) {
    const Diff::Image reference = Gradient(64, 48);

    Diff::Metrics metrics;
    std::string error;
    Expect(Diff::Compare(reference, reference, metrics, &error), "compare identical images");
    Expect(metrics.ssim == 1.0, "SSIM of identical images is exactly 1.0");
    Expect(metrics.delta_e == 0.0, "deltaE of identical images is exactly 0.0");
    Expect(std::isinf(metrics.psnr), "PSNR of identical images is infinite");
    Expect(metrics.max_abs_diff == 0 && metrics.differing_pixels == 0,
           "identical images have no differing pixels");

    // A 1-ULP halftone difference must stay far above the gate thresholds.
    Diff::Image halftone = reference;
    halftone.rgba[4 * 10 + 1] = u8(halftone.rgba[4 * 10 + 1] + 1);
    Expect(Diff::Compare(halftone, reference, metrics, &error), "compare a 1-ULP difference");
    Expect(metrics.max_abs_diff == 1 && metrics.differing_pixels == 1,
           "one changed channel is one differing pixel");
    Expect(metrics.ssim > 0.999 && metrics.delta_e < 0.001,
           "a 1-ULP difference is negligible for the gate");
    Expect(metrics.psnr > 60.0, "a single 1-LSB difference has a high PSNR");

    const Diff::Image shifted = Stripes(64, 48, 2);
    const Diff::Image unshifted = Stripes(64, 48, 0);
    Expect(Diff::Compare(shifted, unshifted, metrics, &error), "compare shifted stripes");
    Expect(metrics.ssim < 0.9, "a two-pixel shift drops SSIM");
    Expect(metrics.delta_e > 0.02, "a two-pixel shift raises the FLIP-like error");
    Expect(metrics.differing_fraction > 0.5, "the shift changes most pixels");

    Diff::Image noisy = reference;
    for (size_t i = 0; i < noisy.rgba.size(); i += 4) {
        noisy.rgba[i] = u8((noisy.rgba[i] + ((i / 4) % 17)) & 0xFF);
    }
    Expect(Diff::Compare(noisy, reference, metrics, &error), "compare noisy images");
    Expect(metrics.ssim < 1.0 && metrics.delta_e > 0.0, "noise lowers SSIM and raises deltaE");

    Diff::Image inverted = unshifted;
    Invert(inverted);
    Expect(Diff::Compare(inverted, unshifted, metrics, &error), "compare inverted images");
    Expect(metrics.ssim < 0.4, "inversion collapses SSIM");
    Expect(metrics.delta_e > 0.2, "inversion raises the perceptual error");
    Expect(metrics.max_abs_diff >= 200, "inversion reaches full contrast");

    // PPM loses alpha; this reference is fully opaque.
    const fs::path ppm = dir / "image.ppm";
    Expect(Diff::SavePpm(ppm, reference, &error), "save a PPM");
    Diff::Image ppm_loaded;
    Expect(Diff::LoadPpm(ppm, ppm_loaded, &error), "load a PPM");
    Expect(ppm_loaded == reference, "PPM roundtrip preserves RGB and opaque alpha");
    Diff::Image sniffed;
    Expect(Diff::Load(ppm, sniffed, &error) && sniffed == reference, "PPM magic is sniffed");

    Diff::Image alpha = reference;
    for (size_t i = 3; i < alpha.rgba.size(); i += 4) {
        alpha.rgba[i] = u8(i * 7);
    }
    const fs::path pam = dir / "image.pam";
    Expect(Diff::SavePam(pam, alpha, &error), "save a PAM");
    Diff::Image pam_loaded;
    Expect(Diff::LoadPam(pam, pam_loaded, &error), "load a PAM");
    Expect(pam_loaded == alpha, "PAM roundtrip preserves RGBA");
    Expect(Diff::Load(pam, sniffed, &error) && sniffed == alpha, "PAM magic is sniffed");

    const Diff::Image map = Diff::DiffMap(shifted, unshifted);
    Expect(map.Valid() && map.width == shifted.width && map.height == shifted.height,
           "the diff map has the input size");
    bool nonzero = false;
    for (size_t i = 0; i < map.rgba.size(); i += 4) {
        nonzero |= map.rgba[i] != 0 || map.rgba[i + 1] != 0 || map.rgba[i + 2] != 0;
    }
    Expect(nonzero, "the diff map marks changed pixels");
    const Diff::Image black = Diff::DiffMap(reference, reference);
    bool all_black = black.Valid();
    for (size_t i = 0; i < black.rgba.size() && all_black; i += 4) {
        all_black = black.rgba[i] == 0 && black.rgba[i + 1] == 0 && black.rgba[i + 2] == 0;
    }
    Expect(all_black, "the diff map of identical images is black");

    const Diff::Image small = Gradient(32, 24);
    Expect(!Diff::Compare(small, reference, metrics, &error),
           "images of different sizes are refused");

    // Truncated and malformed PPM/PAM headers must fail, not read past the buffer.
    const fs::path short_ppm = dir / "short.ppm";
    {
        std::ofstream stream(short_ppm, std::ios::binary | std::ios::trunc);
        const char header[] = "P6\n4 4\n255\n";
        stream.write(header, sizeof(header) - 1);
    }
    Expect(!Diff::LoadPpm(short_ppm, sniffed, &error), "truncated PPM pixels are refused");
    const fs::path bad_magic = dir / "bad.ppm";
    {
        std::ofstream stream(bad_magic, std::ios::binary | std::ios::trunc);
        const char header[] = "P3\n1 1\n255\n0 0 0\n";
        stream.write(header, sizeof(header) - 1);
    }
    Expect(!Diff::Load(bad_magic, sniffed, &error), "an unsupported image format is refused");
}

int Run(const fs::path& executable, const std::string& arguments, const fs::path& log) {
    const std::string command = "'" + executable.string() + "' " + arguments + " > '" +
                                log.string() + "' 2>&1";
    const int status = std::system(command.c_str());
#ifdef _WIN32
    return status;
#else
    if (status == -1 || !WIFEXITED(status)) {
        return -1;
    }
    return WEXITSTATUS(status);
#endif
}

std::string ReadLog(const fs::path& log) {
    std::ifstream stream(log, std::ios::binary | std::ios::ate);
    if (!stream) {
        return {};
    }
    const std::streamoff size = stream.tellg();
    if (size <= 0) {
        return {};
    }
    std::string text(size_t(size), '\0');
    stream.seekg(0);
    stream.read(text.data(), std::streamsize(text.size()));
    return text;
}

/// Write the files the headless gate consumes: a full trace plus reference/identical/shifted
/// PPM frames. Returns false on an I/O error.
bool EmitExample(const fs::path& dir) {
    std::error_code ignored;
    fs::create_directories(dir, ignored);
    Trace::File trace = TraceFixture();
    Trace::ReferenceImage frame;
    frame.name = "frame";
    frame.width = 64;
    frame.height = 48;
    frame.pixels = Stripes(64, 48, 0).rgba;
    trace.images.push_back(std::move(frame));
    std::string error;
    if (!Trace::Save((dir / "example.btrace").string(), trace, &error)) {
        std::printf("emit: %s\n", error.c_str());
        return false;
    }
    const Diff::Image reference = Gradient(64, 48);
    const Diff::Image shifted = Stripes(64, 48, 2);
    if (!Diff::SavePpm((dir / "reference.ppm").string(), reference, &error) ||
        !Diff::SavePpm((dir / "candidate.ppm").string(), reference, &error) ||
        !Diff::SavePpm((dir / "shifted.ppm").string(), shifted, &error)) {
        std::printf("emit: %s\n", error.c_str());
        return false;
    }
    return true;
}

void TestCli(int argc, char** argv, const fs::path& dir) {
    const fs::path executable =
        fs::absolute(fs::path(argc > 0 ? argv[0] : "out/gpu/btrace-test")).parent_path() /
        "bine-replay";
    if (!fs::exists(executable)) {
        std::printf("FAIL: CLI %s is not built\n", executable.string().c_str());
        ++failures;
        return;
    }
    const fs::path trace = dir / "fixture.btrace";
    const fs::path log = dir / "cli.log";

    Expect(Run(executable, "--inspect '" + trace.string() + "'", log) == 0,
           "CLI --inspect of a .btrace");
    std::string output = ReadLog(log);
    Expect(output.find("btrace") != std::string::npos &&
               output.find("integrity=xxh3-ok") != std::string::npos,
           "inspect reports the trace integrity");
    Expect(output.find("environment:") != std::string::npos &&
               output.find("AMD Radeon") != std::string::npos,
           "inspect prints the driver/GPU summary");
    Expect(output.find("switch BB_SHADER_V2=on") != std::string::npos,
           "inspect prints the active switches");
    Expect(output.find("frame: number=1716") != std::string::npos &&
               output.find("stage_a_us_x100=123456") != std::string::npos,
           "inspect prints the frame timings");
    Expect(output.find("references: 1") != std::string::npos,
           "inspect prints the reference images");
    const bool has_ps4_frontend =
        output.find("compile: skipped (built without PS4 GCN frontend)") == std::string::npos;
    if (has_ps4_frontend) {
        Expect(output.find("compile: ok") != std::string::npos &&
                   output.find("structural=ok") != std::string::npos,
               "inspect compiles and structurally validates the shaders");
        Expect(output.find("spirv-val=ok") != std::string::npos ||
                   output.find("spirv-val=not-linked") != std::string::npos,
               "inspect reports the SPIR-V validator state");

        Expect(Run(executable, "--compile '" + trace.string() + "'", log) == 0,
               "CLI --compile of a .btrace");
        output = ReadLog(log);
        Expect(output.find("compile: ok") != std::string::npos &&
                   output.find("motion: camera=viewproj4x4") != std::string::npos,
               "compile prints the motion plan");
    }

    // The image gate: identical frames pass, a shifted frame fails, and the diff map is written.
    const fs::path reference = dir / "reference.ppm";
    const fs::path candidate = dir / "candidate.ppm";
    const fs::path shifted = dir / "shifted.ppm";
    const fs::path diff_map = dir / "diff.ppm";
    {
        const Diff::Image frame = Gradient(64, 48);
        std::string image_error;
        Expect(Diff::SavePpm(reference, frame, &image_error) &&
                   Diff::SavePpm(candidate, frame, &image_error) &&
                   Diff::SavePpm(shifted, Stripes(64, 48, 2), &image_error),
               "write the CLI image fixtures");
    }
    Expect(Run(executable,
               "--compare-image '" + candidate.string() + "' '" + reference.string() +
                   "' --min-ssim 0.995 --max-flip 0.02 --diff-out '" + diff_map.string() + "'",
               log) == 0,
           "CLI --compare-image of identical frames");
    output = ReadLog(log);
    Expect(output.find("ssim=1.000000") != std::string::npos &&
               output.find("result=PASS") != std::string::npos,
           "identical frames pass the SSIM/FLIP gate");
    Diff::Image map;
    std::string error;
    Expect(Diff::LoadPpm(diff_map, map, &error) && map.Valid(),
           "the diff map is a readable PPM");

    Expect(Run(executable,
               "--compare-image '" + shifted.string() + "' '" + reference.string() +
                   "' --min-ssim 0.995 --max-flip 0.02",
               log) != 0,
           "CLI --compare-image of a shifted frame fails");
    output = ReadLog(log);
    Expect(output.find("result=FAIL") != std::string::npos,
           "the failed gate says result=FAIL");

    // A corrupted trace must be refused before any shader work.
    std::vector<u8> bytes;
    {
        std::ifstream stream(trace, std::ios::binary | std::ios::ate);
        const std::streamoff size = stream.tellg();
        bytes.resize(size_t(size));
        stream.seekg(0);
        stream.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size()));
    }
    if (!bytes.empty()) {
        bytes.back() ^= 0x5A;
        const fs::path corrupt = dir / "corrupt.btrace";
        std::ofstream stream(corrupt, std::ios::binary | std::ios::trunc);
        stream.write(reinterpret_cast<const char*>(bytes.data()),
                     std::streamsize(bytes.size()));
        stream.close();
        Expect(Run(executable, "--inspect '" + corrupt.string() + "'", log) != 0,
               "CLI --inspect refuses a corrupted .btrace");
        Expect(ReadLog(log).find("checksum") != std::string::npos,
               "the CLI reports the checksum mismatch");
    } else {
        Expect(false, "read back the fixture trace");
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--emit-example") {
        return EmitExample(fs::path(argv[2])) ? 0 : 1;
    }
    const fs::path dir =
        fs::temp_directory_path() /
        ("btrace-test-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ignored;
    fs::create_directories(dir, ignored);

    TestTraceRoundtrip(dir);
    TestTraceHardLimits(dir);
    TestTraceImageCodecs();
    TestImageDiff(dir);
    TestCli(argc, argv, dir);

    fs::remove_all(dir, ignored);
    if (failures != 0) {
        std::printf("btrace-test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("btrace-test: ok\n");
    return 0;
}
