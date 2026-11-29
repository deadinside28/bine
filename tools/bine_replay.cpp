// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine-replay: an offline reader for the compact captures (gpu/capture/binecap.h and
// gpu/capture/btrace.h). It translates the captured GCN programs with the v2 compiler and prints
// the resource/motion/upscale plan; a `.btrace` also gets its environment/frame summary and the
// pixel compare. No game, no guest image, no Vulkan device.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <xxhash.h>

#include "capture/binecap.h"
#include "capture/btrace.h"
#include "capture/image_diff.h"
#ifdef BINE_HAS_PS4_FRONTEND
#include "gcn/sharps.h"
#include "shader/v2/pipeline.h"
#endif

#ifdef BB_HAVE_SPIRV_TOOLS
#include <spirv-tools/libspirv.h>
#endif

namespace {

namespace Cap = BineCap;
namespace Trace = BineTrace;
#ifdef BINE_HAS_PS4_FRONTEND
using GcnV2::Ps4Abi::CameraLayout;
using GcnV2::Ps4Abi::MotionPlan;
using GcnV2::Ps4Abi::UpscaleHints;
#endif

int failures = 0;

void Fail(const std::string& message) {
    std::fprintf(stderr, "bine-replay: %s\n", message.c_str());
    ++failures;
}

bool ReadBytes(const std::string& path, u64 limit, std::vector<u8>& out, std::string& error) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        error = "cannot open " + path;
        return false;
    }
    const std::streamoff size = stream.tellg();
    if (size <= 0 || u64(size) > limit) {
        error = path + ": file size is out of range";
        return false;
    }
    out.resize(size_t(size));
    stream.seekg(0);
    stream.read(reinterpret_cast<char*>(out.data()), std::streamsize(out.size()));
    if (!stream) {
        error = path + ": failed to read";
        return false;
    }
    return true;
}

enum class Container { BineCap, BineTrace };

/// Read the container magic, not the extension: a trace may be named either way in a pipeline.
bool Sniff(const std::string& path, Container& out, std::string& error) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        error = "cannot open " + path;
        return false;
    }
    std::array<u8, 8> magic{};
    stream.read(reinterpret_cast<char*>(magic.data()), std::streamsize(magic.size()));
    if (stream.gcount() != std::streamsize(magic.size())) {
        error = path + ": file is shorter than its magic";
        return false;
    }
    if (std::equal(Cap::Magic.begin(), Cap::Magic.end(), magic.begin())) {
        out = Container::BineCap;
        return true;
    }
    if (std::equal(Trace::Magic.begin(), Trace::Magic.end(), magic.begin())) {
        out = Container::BineTrace;
        return true;
    }
    error = path + ": unknown container magic (expected BINECAP or BTRACE)";
    return false;
}

void PrintEnvironment(const Trace::Environment& environment) {
    std::printf("  environment: gpu=\"%s\" vendor=0x%04x device=0x%04x driver=0x%08x "
                "bine=%s git=%s switches=%zu\n",
                environment.gpu_name.c_str(), environment.vendor_id, environment.device_id,
                environment.driver_version, environment.bine_version.c_str(),
                environment.git_hash.c_str(), environment.switches.size());
    for (const Trace::Switch& entry : environment.switches) {
        std::printf("    switch %s=%s\n", entry.name.c_str(), entry.value.c_str());
    }
}

void PrintFrame(const Trace::Frame& frame) {
    std::printf("  frame: number=%llu fps_x100=%llu draws=%llu v2_draws=%llu "
                "stage_a_us_x100=%llu stage_b_us_x100=%llu vram_used_mb=%llu "
                "ring_submits=%llu ring_waits=%llu gpu_waits=%llu\n",
                (unsigned long long)frame.frame_number, (unsigned long long)frame.fps_x100,
                (unsigned long long)frame.draws, (unsigned long long)frame.v2_draws,
                (unsigned long long)frame.stage_a_us_x100,
                (unsigned long long)frame.stage_b_us_x100,
                (unsigned long long)frame.vram_used_mb,
                (unsigned long long)frame.ring_submits,
                (unsigned long long)frame.ring_waits, (unsigned long long)frame.gpu_waits);
}

void PrintImages(const std::vector<Trace::ReferenceImage>& images) {
    std::printf("  references: %zu\n", images.size());
    for (size_t i = 0; i < images.size(); ++i) {
        const Trace::ReferenceImage& image = images[i];
        std::printf("    [%zu] name=\"%s\" %ux%u format=RGBA8 pixels=%zu hash=%016llx\n", i,
                    image.name.c_str(), image.width, image.height, image.pixels.size(),
                    (unsigned long long)image.pixel_hash);
    }
}

#ifdef BINE_HAS_PS4_FRONTEND
GcnV2::Spirv::Stage V2Stage(Cap::Stage stage) {
    using Stage = GcnV2::Spirv::Stage;
    switch (stage) {
    case Cap::Stage::Vertex: return Stage::Vertex;
    case Cap::Stage::Pixel: return Stage::Fragment;
    case Cap::Stage::Compute: return Stage::Compute;
    case Cap::Stage::Geometry: return Stage::Geometry;
    case Cap::Stage::Hull: return Stage::Hull;
    case Cap::Stage::Domain: return Stage::Domain;
    }
    return Stage::Fragment;
}

u32 VertexModel(GcnV2::Spirv::Stage stage) {
    using Stage = GcnV2::Spirv::Stage;
    switch (stage) {
    case Stage::Vertex:
    case Stage::Export:
    case Stage::Local: return 0; // Vertex
    case Stage::Hull: return 1;  // TessellationControl
    case Stage::Domain: return 2; // TessellationEvaluation
    case Stage::Geometry: return 3;
    case Stage::Fragment: return 4;
    case Stage::Compute: return 5;
    }
    return 5;
}

bool ValidateSpirvStructure(std::span<const u32> words, GcnV2::Spirv::Stage stage,
                            std::string& error) {
    if (words.size() < 5) {
        error = "module is shorter than the SPIR-V header";
        return false;
    }
    if (words[0] != 0x07230203u) {
        error = "bad SPIR-V magic";
        return false;
    }
    if (((words[1] >> 16) & 0xffu) != 1u) {
        error = "unknown SPIR-V major version";
        return false;
    }
    if (words[3] == 0) {
        error = "zero SPIR-V id bound";
        return false;
    }
    if (words[4] != 0) {
        error = "SPIR-V schema word is not zero";
        return false;
    }
    bool entry = false;
    for (size_t at = 5; at < words.size();) {
        const u32 length = words[at] >> 16;
        const u32 opcode = words[at] & 0xffffu;
        if (length == 0 || at + length > words.size()) {
            error = "truncated or zero-length SPIR-V instruction";
            return false;
        }
        if (opcode == 15 && !entry) { // OpEntryPoint
            if (length < 3) {
                error = "short OpEntryPoint";
                return false;
            }
            entry = length >= 3 && words[at + 1] == VertexModel(stage);
        }
        at += length;
    }
    if (!entry) {
        error = "no OpEntryPoint for the captured stage";
        return false;
    }
    return true;
}

bool ValidateSpirv(const std::vector<u32>& words, GcnV2::Spirv::Stage stage,
                   std::string& details) {
    std::string error;
    if (!ValidateSpirvStructure(words, stage, error)) {
        details = "structural=FAIL(" + error + ")";
        return false;
    }
    details = "structural=ok";
#ifdef BB_HAVE_SPIRV_TOOLS
    spv_context context = spvContextCreate(SPV_ENV_VULKAN_1_1);
    if (context == nullptr) {
        details += ", spirv-val=FAIL(context)";
        return false;
    }
    spv_diagnostic diagnostic = nullptr;
    spv_const_binary_t binary{words.data(), words.size()};
    const spv_result_t result = spvValidate(context, &binary, &diagnostic);
    if (result != SPV_SUCCESS) {
        details += std::string(", spirv-val=FAIL(") +
                   (diagnostic != nullptr && diagnostic->error != nullptr ? diagnostic->error
                                                                         : "validation") +
                   ")";
    } else {
        details += ", spirv-val=ok";
    }
    if (diagnostic != nullptr) {
        spvDiagnosticDestroy(diagnostic);
    }
    spvContextDestroy(context);
    return result == SPV_SUCCESS;
#else
    details += ", spirv-val=not-linked";
    return true;
#endif
}

bool SameMotion(const MotionPlan& a, const MotionPlan& b) {
    return a.camera_layout == b.camera_layout && a.camera_slot == b.camera_slot &&
           a.camera_offset == b.camera_offset && a.projection_slot == b.projection_slot &&
           a.projection_offset == b.projection_offset && a.has_bone_palette == b.has_bone_palette &&
           a.bone_slot == b.bone_slot && a.bone_offset == b.bone_offset &&
           a.bone_stride == b.bone_stride && a.has_instance_matrix == b.has_instance_matrix &&
           a.instance_slot == b.instance_slot && a.instance_offset == b.instance_offset &&
           a.instance_stride == b.instance_stride && a.instance_4x4 == b.instance_4x4 &&
           a.has_procedural_vertex_offset == b.has_procedural_vertex_offset;
}

u32 MaskBits(const std::array<u64, 2>& mask) {
    u32 count = 0;
    for (const u64 word : mask) {
        count += u32(std::popcount(word));
    }
    return count;
}

struct Compiled {
    GcnV2::Translation translation;
    double micros = 0.0;
    std::string validation;
    bool valid = false;
};

Compiled Compile(const Cap::Record& record) {
    using namespace GcnV2;
    Compiled out;
    const Spirv::Stage stage = V2Stage(record.stage);
    Spirv::FragmentStageInfo fragment{};
    // The container keeps no COMPUTE_NUM_THREAD_*/TGID/LDS state and no GS draw state (topology,
    // output count, ring map), so those modules cannot be rebuilt honestly: v2 refuses them by
    // design instead of guessing execution modes.
    Plan::BufferFormatFetcher fetch;
    bool has_buffer_descriptor = false;
    for (const Cap::Descriptor& descriptor : record.descriptors) {
        has_buffer_descriptor |= descriptor.kind == Cap::DescriptorKind::Buffer;
    }
    if (has_buffer_descriptor) {
        fetch = [&record](const Plan::Resource& resource, Gcn::Buffer& sharp) {
            static_assert(sizeof(Gcn::Buffer) <= sizeof(Cap::Descriptor::dwords));
            for (const Cap::Descriptor& descriptor : record.descriptors) {
                if (descriptor.kind == Cap::DescriptorKind::Buffer &&
                    descriptor.reg == resource.root) {
                    std::memcpy(&sharp, descriptor.dwords.data(), sizeof(sharp));
                    return true;
                }
            }
            return false;
        };
    }
    const auto start = std::chrono::steady_clock::now();
    out.translation = Translate(record.code, stage, nullptr,
                                record.subgroup_size == 0 ? 64 : record.subgroup_size,
                                nullptr, 65535, has_buffer_descriptor ? &fetch : nullptr,
                                nullptr, nullptr,
                                stage == Spirv::Stage::Fragment ? &fragment : nullptr,
                                record.user_data_mask, record.user_data_vertex);
    out.micros = std::chrono::duration<double, std::micro>(
                     std::chrono::steady_clock::now() - start)
                     .count();
    if (out.translation.ok) {
        out.valid = ValidateSpirv(out.translation.spirv, stage, out.validation);
    }
    return out;
}
#endif // BINE_HAS_PS4_FRONTEND

void PrintRecord(const Cap::Record& record, size_t index) {
    u32 buffers = 0, images = 0, samplers = 0;
    for (const Cap::Descriptor& descriptor : record.descriptors) {
        buffers += descriptor.kind == Cap::DescriptorKind::Buffer;
        images += descriptor.kind == Cap::DescriptorKind::Image;
        samplers += descriptor.kind == Cap::DescriptorKind::Sampler;
    }
    size_t constant_bytes = 0;
    for (const Cap::ConstantSlice& slice : record.constants) {
        constant_bytes += slice.bytes.size();
    }
    std::printf("[%zu] stage=%s hash=%016llx gcn=%zu words (%zu B) user_data=%zu dwords",
                index, Cap::StageName(record.stage), (unsigned long long)record.hash,
                record.code.size(), record.code.size() * sizeof(u32), record.user_data.size());
    if (!record.user_data.empty()) {
        std::printf(" [");
        for (size_t i = 0; i < record.user_data.size(); ++i) {
            std::printf("%s%08x", i == 0 ? "" : " ", record.user_data[i]);
        }
        std::printf("]");
    }
    std::printf(" subgroup=%u ud_mask=%08x vertex_ud=%u\n", record.subgroup_size,
                record.user_data_mask, record.user_data_vertex ? 1u : 0u);
    u32 mrts = 0;
    for (const Cap::ColorFormat& format : record.color_formats) {
        mrts += format.data_format != 0 || format.num_format != 0;
    }
    std::printf("     descriptors: V#=%u T#=%u S#=%u constants=%zu (%zu B) mrt=%u\n", buffers,
                images, samplers, record.constants.size(), constant_bytes, mrts);
}

#ifdef BINE_HAS_PS4_FRONTEND
void PrintPlan(const Compiled& compiled) {
    const auto& plan = compiled.translation;
    std::printf("     motion: camera=%s valid=%d slot=%u offset=%u projection=%u+%u "
                "bones=%d(%u+%u/%u) instance=%d(%u+%u/%u/4x4=%d) procedural=%d\n",
                GcnV2::Ps4Abi::CameraLayoutName(plan.motion.camera_layout),
                plan.motion.Valid() ? 1 : 0, plan.motion.camera_slot, plan.motion.camera_offset,
                plan.motion.projection_slot, plan.motion.projection_offset,
                plan.motion.has_bone_palette ? 1 : 0, plan.motion.bone_slot,
                plan.motion.bone_offset, plan.motion.bone_stride,
                plan.motion.has_instance_matrix ? 1 : 0, plan.motion.instance_slot,
                plan.motion.instance_offset, plan.motion.instance_stride,
                plan.motion.instance_4x4 ? 1 : 0, plan.motion.has_procedural_vertex_offset ? 1 : 0);
    std::printf("     upscale: vs_role=%s ps_class=%s screen_sampling=%u surface_images=%u "
                "surface_samplers=%u\n",
                GcnV2::Ps4Abi::VsRoleName(plan.upscale.vs_role),
                GcnV2::Ps4Abi::PsMaterialClassName(plan.upscale.ps_class),
                plan.upscale.screen_sampling, MaskBits(plan.upscale.surface_uv_mask),
                MaskBits(plan.upscale.sampler_surface_mask));
}

void CompileAndPrint(const Cap::Record& record, size_t index) {
    const Compiled compiled = Compile(record);
    PrintRecord(record, index);
    if (!compiled.translation.ok) {
        std::printf("     compile: refused reason=%s detail=%s\n",
                    compiled.translation.reason.c_str(), compiled.translation.detail.c_str());
        ++failures;
        return;
    }
    std::printf("     compile: ok time_us=%.1f spirv=%zu words (%zu B) %s\n", compiled.micros,
                compiled.translation.spirv.size(),
                compiled.translation.spirv.size() * sizeof(u32), compiled.validation.c_str());
    if (!compiled.valid) {
        ++failures;
    }
    PrintPlan(compiled);
}

int CompileAll(const Cap::File& file, bool allow_without_frontend = false) {
    (void)allow_without_frontend;
    for (size_t i = 0; i < file.records.size(); ++i) {
        CompileAndPrint(file.records[i], i);
    }
    return failures == 0 ? 0 : 1;
}
#else
int CompileAll(const Cap::File& file, bool allow_without_frontend = false) {
    for (size_t i = 0; i < file.records.size(); ++i) {
        PrintRecord(file.records[i], i);
        std::printf("     compile: skipped (built without PS4 GCN frontend)\n");
    }
    return allow_without_frontend ? 0 : 1;
}
#endif

int Inspect(const std::string& path) {
    Container container;
    std::string error;
    if (!Sniff(path, container, error)) {
        Fail(error);
        return 1;
    }
    if (container == Container::BineCap) {
        Cap::File file;
        if (!Cap::Load(path, file, &error)) {
            Fail(error);
            return 1;
        }
        std::printf("binecap %s: records=%zu integrity=xxh3-ok\n", path.c_str(),
                    file.records.size());
        for (size_t i = 0; i < file.records.size(); ++i) {
            PrintRecord(file.records[i], i);
        }
        return 0;
    }
    std::vector<u8> data;
    if (!ReadBytes(path, Trace::MaxFileBytes, data, error)) {
        Fail(error);
        return 1;
    }
    Trace::Header header;
    if (!Trace::ReadHeader(data, header, &error)) {
        Fail(path + ": " + error);
        return 1;
    }
    Trace::File trace;
    if (!Trace::Deserialize(data, trace, &error)) {
        Fail(path + ": " + error);
        return 1;
    }
    std::printf("btrace %s: version=%u sections=%u integrity=xxh3-ok\n", path.c_str(),
                header.version, header.section_count);
    if (trace.environment.has_value()) {
        PrintEnvironment(*trace.environment);
    } else {
        std::printf("  environment: absent\n");
    }
    if (trace.frame.has_value()) {
        PrintFrame(*trace.frame);
    } else {
        std::printf("  frame: absent\n");
    }
    PrintImages(trace.images);
    std::printf("  shaders: records=%zu\n", trace.shaders.records.size());
    return CompileAll(trace.shaders, true);
}

int CompileFile(const std::string& path) {
    Container container;
    std::string error;
    if (!Sniff(path, container, error)) {
        Fail(error);
        return 1;
    }
    if (container == Container::BineCap) {
        Cap::File file;
        if (!Cap::Load(path, file, &error)) {
            Fail(error);
            return 1;
        }
        std::printf("binecap %s: records=%zu\n", path.c_str(), file.records.size());
        return CompileAll(file);
    }
    Trace::File trace;
    if (!Trace::Load(path, trace, &error)) {
        Fail(error);
        return 1;
    }
    std::printf("btrace %s: integrity=xxh3-ok\n", path.c_str());
    if (trace.environment.has_value()) {
        PrintEnvironment(*trace.environment);
    }
    if (trace.frame.has_value()) {
        PrintFrame(*trace.frame);
    }
    PrintImages(trace.images);
    std::printf("  shaders: records=%zu\n", trace.shaders.records.size());
    return CompileAll(trace.shaders, true);
}

bool SameRecord(const Cap::Record& a, const Cap::Record& b, std::string& what) {
    if (a == b) {
        return true;
    }
    if (a.stage != b.stage) {
        what = "stage";
    } else if (a.hash != b.hash) {
        what = "hash";
    } else if (a.code != b.code) {
        what = "GCN code";
    } else if (a.user_data != b.user_data) {
        what = "user data";
    } else if (a.subgroup_size != b.subgroup_size || a.user_data_mask != b.user_data_mask ||
               a.user_data_vertex != b.user_data_vertex ||
               a.color_formats != b.color_formats) {
        what = "specialization";
    } else if (a.descriptors != b.descriptors) {
        what = "descriptors";
    } else if (a.constants != b.constants) {
        what = "constant slices";
    } else {
        what = "payload";
    }
    return false;
}

int DiffShaders(const Cap::File& a, const Cap::File& b) {
    if (a.records.size() != b.records.size()) {
        std::printf("diff: record count %zu != %zu\n", a.records.size(), b.records.size());
        return 1;
    }
    for (size_t i = 0; i < a.records.size(); ++i) {
        std::string what;
        if (!SameRecord(a.records[i], b.records[i], what)) {
            std::printf("[%zu] capture differs: %s\n", i, what.c_str());
            ++failures;
            continue;
        }
#ifdef BINE_HAS_PS4_FRONTEND
        const Compiled left = Compile(a.records[i]);
        const Compiled right = Compile(b.records[i]);
        if (left.translation.ok != right.translation.ok ||
            left.translation.reason != right.translation.reason ||
            left.translation.detail != right.translation.detail) {
            std::printf("[%zu] semantic plan differs: %s/%s vs %s/%s\n", i,
                        left.translation.reason.c_str(), left.translation.detail.c_str(),
                        right.translation.reason.c_str(), right.translation.detail.c_str());
            ++failures;
        } else if (left.translation.ok) {
            if (left.valid != right.valid) {
                std::printf("[%zu] SPIR-V validation differs: %s vs %s\n", i,
                            left.valid ? "ok" : left.validation.c_str(),
                            right.valid ? "ok" : right.validation.c_str());
                ++failures;
            } else if (left.translation.spirv != right.translation.spirv) {
                std::printf("[%zu] SPIR-V differs (%zu vs %zu words)\n", i,
                            left.translation.spirv.size(), right.translation.spirv.size());
                ++failures;
            } else if (!SameMotion(left.translation.motion, right.translation.motion) ||
                       !(left.translation.upscale == right.translation.upscale)) {
                std::printf("[%zu] MotionPlan/UpscaleHints differ\n", i);
                ++failures;
            } else {
                std::printf("[%zu] identical (%zu SPIR-V words)\n", i,
                            left.translation.spirv.size());
            }
        } else {
            std::printf("[%zu] identical refusal (%s)\n", i, left.translation.reason.c_str());
        }
#else
        std::printf("[%zu] capture identical (GCN compile skipped without PS4 frontend)\n", i);
#endif
    }
    return failures == 0 ? 0 : 1;
}

int DiffTraces(const Trace::File& a, const Trace::File& b) {
    std::printf("environment: %s\n", a.environment == b.environment ? "identical" : "differs");
    std::printf("frame: %s\n", a.frame == b.frame ? "identical" : "differs");
    if (a.environment != b.environment || a.frame != b.frame) {
        ++failures;
    }
    if (a.images.size() != b.images.size()) {
        std::printf("references: count %zu != %zu\n", a.images.size(), b.images.size());
        ++failures;
    } else {
        for (size_t i = 0; i < a.images.size(); ++i) {
            if (!(a.images[i] == b.images[i])) {
                std::printf("references[%zu]: differs\n", i);
                ++failures;
            }
        }
    }
    return DiffShaders(a.shaders, b.shaders);
}

int Diff(const std::string& path_a, const std::string& path_b) {
    Container container_a = Container::BineCap, container_b = Container::BineCap;
    std::string error;
    if (!Sniff(path_a, container_a, error) || !Sniff(path_b, container_b, error)) {
        Fail(error);
        return 1;
    }
    if (container_a != container_b) {
        Fail("cannot diff a .binecap against a .btrace");
        return 1;
    }
    if (container_a == Container::BineCap) {
        Cap::File a, b;
        if (!Cap::Load(path_a, a, &error)) {
            Fail(path_a + ": " + error);
            return 1;
        }
        if (!Cap::Load(path_b, b, &error)) {
            Fail(path_b + ": " + error);
            return 1;
        }
        return DiffShaders(a, b);
    }
    Trace::File a, b;
    if (!Trace::Load(path_a, a, &error)) {
        Fail(path_a + ": " + error);
        return 1;
    }
    if (!Trace::Load(path_b, b, &error)) {
        Fail(path_b + ": " + error);
        return 1;
    }
    return DiffTraces(a, b);
}

int PackRaw(const std::string& stage_text, const std::string& input, const std::string& output) {
    Cap::Stage stage{};
    if (!Cap::ParseStage(stage_text, stage)) {
        Fail("unknown stage '" + stage_text + "' (vs/ps/cs/gs/hs/ds)");
        return 1;
    }
    std::ifstream stream(input, std::ios::binary | std::ios::ate);
    if (!stream) {
        Fail("cannot open " + input);
        return 1;
    }
    const std::streamoff size = stream.tellg();
    if (size <= 0 || u64(size) > u64(Cap::MaxCodeDwords) * sizeof(u32) ||
        size % std::streamoff(sizeof(u32)) != 0) {
        Fail("raw shader must be a non-empty multiple of 4 bytes");
        return 1;
    }
    std::vector<u8> bytes(static_cast<size_t>(size));
    stream.seekg(0);
    stream.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size()));
    if (!stream) {
        Fail("failed to read " + input);
        return 1;
    }
    Cap::Record record;
    record.stage = stage;
    record.hash = XXH3_64bits(bytes.data(), bytes.size());
    record.code.resize(bytes.size() / sizeof(u32));
    std::memcpy(record.code.data(), bytes.data(), bytes.size());
    Cap::File file;
    file.records.push_back(std::move(record));
    std::string error;
    if (!Cap::Save(output, file, &error)) {
        Fail(error);
        return 1;
    }
    std::printf("packed %s (%zu B, %s, hash=%016llx) -> %s\n", input.c_str(), bytes.size(),
                Cap::StageName(stage), (unsigned long long)file.records[0].hash, output.c_str());
    return 0;
}

bool ParseDouble(const char* text, double& out) {
    char* end = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !std::isfinite(value)) {
        return false;
    }
    out = value;
    return true;
}

int CompareImage(int argc, char** argv) {
    if (argc < 4) {
        Fail("--compare-image needs <candidate.ppm> and <reference.ppm>");
        return 2;
    }
    const std::string candidate_path = argv[2];
    const std::string reference_path = argv[3];
    double min_ssim = 0.995;
    double max_flip = 0.02;
    std::optional<std::string> diff_out;
    for (int i = 4; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag != "--min-ssim" && flag != "--max-flip" && flag != "--diff-out") {
            Fail("unknown --compare-image option '" + std::string(flag) + "'");
            return 2;
        }
        if (i + 1 >= argc) {
            Fail("option '" + std::string(flag) + "' needs a value");
            return 2;
        }
        if (flag == "--diff-out") {
            diff_out = argv[++i];
            continue;
        }
        double value = 0.0;
        if (!ParseDouble(argv[++i], value)) {
            Fail("option '" + std::string(flag) + "' needs a finite number");
            return 2;
        }
        if (flag == "--min-ssim") {
            min_ssim = value;
        } else {
            max_flip = value;
        }
    }

    ImageDiff::Image candidate, reference;
    std::string error;
    if (!ImageDiff::Load(candidate_path, candidate, &error)) {
        Fail(candidate_path + ": " + error);
        return 1;
    }
    if (!ImageDiff::Load(reference_path, reference, &error)) {
        Fail(reference_path + ": " + error);
        return 1;
    }
    ImageDiff::Metrics metrics;
    if (!ImageDiff::Compare(candidate, reference, metrics, &error)) {
        Fail(error);
        return 1;
    }
    char psnr[32] = {};
    if (std::isinf(metrics.psnr)) {
        std::snprintf(psnr, sizeof(psnr), "inf");
    } else {
        std::snprintf(psnr, sizeof(psnr), "%.4f", metrics.psnr);
    }
    std::printf("compare-image: size=%ux%u max_abs_diff=%u mean_abs_error=%.4f "
                "differing_pixels=%llu (%.4f%%) psnr=%s ssim=%.6f delta_e=%.6f\n",
                candidate.width, candidate.height, metrics.max_abs_diff,
                metrics.mean_abs_error, (unsigned long long)metrics.differing_pixels,
                metrics.differing_fraction * 100.0, psnr, metrics.ssim, metrics.delta_e);
    if (diff_out.has_value()) {
        const ImageDiff::Image map = ImageDiff::DiffMap(candidate, reference);
        if (!ImageDiff::SavePpm(*diff_out, map, &error)) {
            Fail(error);
            return 1;
        }
        std::printf("diff map: %s\n", diff_out->c_str());
    }
    const bool ssim_ok = metrics.ssim >= min_ssim;
    const bool flip_ok = metrics.delta_e <= max_flip;
    std::printf("thresholds: ssim>=%.6f (%s) delta_e<=%.6f (%s)\n", min_ssim,
                ssim_ok ? "ok" : "FAIL", max_flip, flip_ok ? "ok" : "FAIL");
    if (!ssim_ok || !flip_ok) {
        std::printf("result=FAIL\n");
        return 1;
    }
    std::printf("result=PASS\n");
    return 0;
}

void Usage() {
    std::fprintf(stderr,
                 "usage: bine-replay --inspect <file.binecap|file.btrace>\n"
                 "       bine-replay --compile <file.binecap|file.btrace>\n"
                 "       bine-replay --diff <a.binecap> <b.binecap>\n"
                 "       bine-replay --diff <a.btrace> <b.btrace>\n"
                 "       bine-replay --compare-image <candidate.ppm> <reference.ppm> "
                 "[--min-ssim 0.995] [--max-flip 0.02] [--diff-out <diff.ppm>]\n"
                 "       bine-replay --pack-raw <vs|ps|cs|gs|hs|ds> <shader.bin> -o "
                 "<out.binecap>\n");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        Usage();
        return 2;
    }
    const std::string_view command = argv[1];
    if (command == "--inspect" && argc == 3) {
        return Inspect(argv[2]);
    }
    if (command == "--compile" && argc == 3) {
        return CompileFile(argv[2]);
    }
    if (command == "--diff" && argc == 4) {
        return Diff(argv[2], argv[3]);
    }
    if (command == "--compare-image") {
        return CompareImage(argc, argv);
    }
    if (command == "--pack-raw" && argc == 6 && std::string_view(argv[4]) == "-o") {
        return PackRaw(argv[2], argv[3], argv[5]);
    }
    Usage();
    return 2;
}
