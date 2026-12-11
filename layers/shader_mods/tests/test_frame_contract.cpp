// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// FrameContractBuilder: the frame recorder hands it a pass shape and the images bound to it; the
// builder must fill the C ABI contract honestly. These checks pin the parts the frame plugin tests
// cannot see directly: IN_RENDER_PASS on draws, fragment denoisers writing denoised_output,
// COLOR_UNRESOLVED never replaced by a sampled texture, format widths (E5B9G9R9, SNORM), role bits
// and broken/missing translator metadata.
//
// Usage: test_frame_contract [none|broken|valid|hint]. The shell script sets
// BINE_FRAME_CAMERA_META / BINE_FRAME_SCENARIO_HINT for the modes; each mode runs in its own
// process because the layer resolves both once.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "bine/frame_pipeline_sdk.h"
#include "drs_reactive_policy.h"
#include "frame_contract.h"
#include "synthesized_upscale.h"

using namespace BineShaderMods;
using namespace BineShaderMods::FramePipeline;
using BineShaderMods::Frames::FrameImage;
using BineShaderMods::Frames::FrameInterceptInput;

namespace BineShaderMods::DrsProfile {
int32_t JitterDebug() { return -1; }
} // namespace BineShaderMods::DrsProfile

namespace {

int Fail(const char* what) {
    std::fprintf(stderr, "test_frame_contract: FAIL: %s\n", what);
    return 1;
}

VkImage Handle(uint32_t value) {
    return reinterpret_cast<VkImage>(static_cast<uintptr_t>(value) * 0x1000u);
}

VkImageView View(uint32_t value) {
    return reinterpret_cast<VkImageView>(static_cast<uintptr_t>(value) * 0x2000u);
}

FrameImage Image(uint32_t id, VkFormat format, uint32_t width = 960, uint32_t height = 540) {
    FrameImage image;
    image.image = Handle(id);
    image.view = View(id);
    image.format = format;
    image.width = width;
    image.height = height;
    image.layout = VK_IMAGE_LAYOUT_GENERAL;
    return image;
}

const bine_frame_image_slot_t* Slot(const BuiltContract& built, bine_frame_channel_t channel) {
    return bine_frame_contract_channel_const(&built.contract, channel);
}

bine_channel_quality_t Quality(const BuiltContract& built, bine_frame_channel_t channel) {
    return bine_frame_contract_quality(&built.contract, channel);
}

int CheckDrawDenoiser() {
    FrameInterceptInput input;
    input.valid = true;
    input.is_dispatch = false;
    input.frame = 7;
    input.pass = 2;
    input.passes = 4;
    input.width = 960;
    input.height = 540;
    input.swapchain_width = 1920;
    input.swapchain_height = 1080;
    const FrameImage denoised = Image(1, VK_FORMAT_R16G16B16A16_SFLOAT);
    input.colors = {denoised};
    input.sampled = {
        Image(2, VK_FORMAT_D32_SFLOAT),             // depth
        Image(3, VK_FORMAT_R16G16B16A16_SFLOAT),    // normals/roughness
        Image(4, VK_FORMAT_R16_SFLOAT),             // hit distance (single)
        Image(5, VK_FORMAT_R16_SFLOAT),             // hit distance (single)
        Image(6, VK_FORMAT_R16G16B16A16_SFLOAT),    // noisy diffuse
        Image(7, VK_FORMAT_R16G16B16A16_SFLOAT),    // noisy specular
        Image(8, VK_FORMAT_R16G16B16A16_SFLOAT),    // history
    };

    const BuiltContract built = Build(input, "denoiser", BINE_FRAME_SCENARIO_GAME_UPSCALER);
    const bine_frame_contract_t& contract = built.contract;
    if (contract.struct_size != sizeof(contract) ||
        contract.abi_version != BINE_FRAME_PIPELINE_SDK_VERSION) {
        return Fail("contract ABI fields are not filled");
    }
    if (contract.active_role != BINE_FRAME_ROLE_DENOISER) {
        return Fail("draw denoiser: active_role is not DENOISER");
    }
    if ((contract.flags & BINE_FRAME_CONTRACT_IN_RENDER_PASS) == 0u) {
        return Fail("draw inside a render pass: IN_RENDER_PASS is not set");
    }
    if (contract.frame_index != 7 || contract.render_width != 960 ||
        contract.render_height != 540 || contract.display_width != 1920 ||
        contract.display_height != 1080) {
        return Fail("frame metadata (index/extents) is wrong");
    }
    if (contract.dt_seconds <= 0.0f || contract.pre_exposure <= 0.0f) {
        return Fail("dt/pre_exposure defaults are not sane");
    }

    const bine_frame_image_slot_t* output = Slot(built, BINE_FRAME_CHANNEL_DENOISED_OUTPUT);
    if (output == nullptr || output->quality != BINE_CHANNEL_EXACT ||
        output->image != denoised.image || (output->slot_flags & BINE_FRAME_SLOT_WRITE) == 0u) {
        return Fail("fragment denoiser: denoised_output is not the colour attachment");
    }
    if (Quality(built, BINE_FRAME_CHANNEL_COLOR_UNRESOLVED) != BINE_CHANNEL_MISSING) {
        return Fail("denoiser: a sampled quad overwrote COLOR_UNRESOLVED");
    }
    if (Quality(built, BINE_FRAME_CHANNEL_DEPTH) != BINE_CHANNEL_EXACT ||
        Quality(built, BINE_FRAME_CHANNEL_NORMALS_ROUGHNESS) != BINE_CHANNEL_EXACT ||
        Quality(built, BINE_FRAME_CHANNEL_NOISY_DIFFUSE) != BINE_CHANNEL_EXACT ||
        Quality(built, BINE_FRAME_CHANNEL_NOISY_SPECULAR) != BINE_CHANNEL_EXACT ||
        Quality(built, BINE_FRAME_CHANNEL_HISTORY_COLOR) != BINE_CHANNEL_EXACT ||
        Quality(built, BINE_FRAME_CHANNEL_SPECULAR_HIT_DISTANCE) != BINE_CHANNEL_EXACT) {
        return Fail("denoiser: expected EXACT auxiliary channels are missing");
    }
    const bine_frame_image_slot_t* history = Slot(built, BINE_FRAME_CHANNEL_HISTORY_COLOR);
    if (history == nullptr || (history->slot_flags & BINE_FRAME_SLOT_HISTORY) == 0u ||
        (history->slot_flags & BINE_FRAME_SLOT_READ) == 0u) {
        return Fail("denoiser: history_color is not marked READ|HISTORY");
    }
    if (Quality(built, BINE_FRAME_CHANNEL_OUTPUT_COLOR) != BINE_CHANNEL_EXACT) {
        return Fail("denoiser: the written colour attachment is not output_color");
    }
    return 0;
}

int CheckComputeDenoiser() {
    FrameInterceptInput input;
    input.valid = true;
    input.is_dispatch = true;
    input.frame = 3;
    input.pass = 0;
    input.passes = 4;
    input.after_pass = 2;
    input.width = 1920;
    input.height = 1080;
    input.swapchain_width = 1920;
    input.swapchain_height = 1080;
    input.sampled = {
        Image(20, VK_FORMAT_D32_SFLOAT),
        Image(21, VK_FORMAT_R16G16B16A16_SFLOAT),
        Image(22, VK_FORMAT_R16_SFLOAT),
        Image(23, VK_FORMAT_R16_SFLOAT),
        Image(24, VK_FORMAT_R16G16B16A16_SFLOAT),
        Image(25, VK_FORMAT_R16G16B16A16_SFLOAT),
        Image(26, VK_FORMAT_R16G16B16A16_SFLOAT),
    };
    const FrameImage storage = Image(27, VK_FORMAT_R16G16B16A16_SFLOAT);
    input.storage = {storage};

    const BuiltContract built = Build(input, "denoiser", BINE_FRAME_SCENARIO_GAME_UPSCALER);
    if (built.contract.abi_version != BINE_FRAME_PIPELINE_SDK_VERSION) {
        return Fail("compute denoiser: contract ABI fields are not filled");
    }
    if ((built.contract.flags & BINE_FRAME_CONTRACT_IN_RENDER_PASS) != 0u) {
        return Fail("compute dispatch: IN_RENDER_PASS must not be set");
    }
    if (built.contract.target_pass_index != 2) {
        return Fail("compute dispatch: target_pass_index is not the completed pass count");
    }
    const bine_frame_image_slot_t* output = Slot(built, BINE_FRAME_CHANNEL_DENOISED_OUTPUT);
    if (output == nullptr || output->image != storage.image ||
        output->quality != BINE_CHANNEL_EXACT) {
        return Fail("compute denoiser: denoised_output is not the storage image");
    }
    if (Quality(built, BINE_FRAME_CHANNEL_COLOR_UNRESOLVED) != BINE_CHANNEL_MISSING) {
        return Fail("compute denoiser: COLOR_UNRESOLVED was synthesized");
    }
    return 0;
}

int CheckFormatsAndGbuffer() {
    // A sampled E5B9G9R9 image has four channels: for TAA it becomes COLOR_UNRESOLVED, and a
    // 16-bit SNORM pair becomes motion vectors, while R16_SNORM is a single-channel auxiliary.
    FrameInterceptInput input;
    input.valid = true;
    input.is_dispatch = true;
    input.frame = 4;
    input.passes = 3;
    input.after_pass = 1;
    input.width = 1920;
    input.height = 1080;
    input.swapchain_width = 1920;
    input.swapchain_height = 1080;
    const FrameImage e5b9g9r9 = Image(30, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32);
    const FrameImage snorm2 = Image(31, VK_FORMAT_R16G16_SNORM);
    const FrameImage snorm1 = Image(32, VK_FORMAT_R16_SNORM);
    input.sampled = {e5b9g9r9, snorm2, snorm1};

    BuiltContract built = Build(input, "taa", BINE_FRAME_SCENARIO_GAME_TAA);
    const bine_frame_image_slot_t* colour =
        Slot(built, BINE_FRAME_CHANNEL_COLOR_UNRESOLVED);
    const bine_frame_image_slot_t* motion = Slot(built, BINE_FRAME_CHANNEL_MOTION_VECTORS);
    if (colour == nullptr || colour->image != e5b9g9r9.image ||
        motion == nullptr || motion->image != snorm2.image) {
        return Fail("E5B9G9R9 / R16G16_SNORM inputs were not mapped as 4/2-channel images");
    }
    if (Quality(built, BINE_FRAME_CHANNEL_METADATA_CAMERA) != BINE_CHANNEL_ESTIMATED) {
        return Fail("without translator metadata the camera must be ESTIMATED");
    }

    // A G-buffer writes COLOR_UNRESOLVED; a sampled E5B9G9R9 texture must not replace it.
    FrameInterceptInput gbuffer_input = input;
    gbuffer_input.is_dispatch = false;
    gbuffer_input.pass = 1;
    const FrameImage target = Image(33, VK_FORMAT_R16G16B16A16_SFLOAT);
    gbuffer_input.colors = {target};
    built = Build(gbuffer_input, "gbuffer", BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER);
    colour = Slot(built, BINE_FRAME_CHANNEL_COLOR_UNRESOLVED);
    if (colour == nullptr || colour->image != target.image ||
        (colour->slot_flags & BINE_FRAME_SLOT_WRITE) == 0u) {
        return Fail("gbuffer: a sampled texture replaced the written COLOR_UNRESOLVED");
    }
    return 0;
}

int CheckRoleBits() {
    if (RoleBit("denoiser") != BINE_FRAME_ROLE_DENOISER ||
        RoleBit("taa") != BINE_FRAME_ROLE_TAA ||
        RoleBit("frame_gen") != BINE_FRAME_ROLE_FRAME_GEN ||
        RoleBit("compute_upscaler") != BINE_FRAME_ROLE_UPSCALER ||
        RoleBit("upscaler") != BINE_FRAME_ROLE_UPSCALER ||
        RoleBit("ui_2d") != BINE_FRAME_ROLE_NONE) {
        return Fail("RoleBit mapping is wrong");
    }
    if (std::strcmp(RoleName(BINE_FRAME_ROLE_FRAME_GEN), "frame_gen") != 0 ||
        std::strcmp(ScenarioName(BINE_FRAME_SCENARIO_TRANSLATOR_AUGMENTED),
                    "translator_augmented") != 0 ||
        std::strcmp(ChannelName(BINE_FRAME_CHANNEL_DENOISED_OUTPUT), "denoised_output") != 0) {
        return Fail("role/scenario/channel names are wrong");
    }
    return 0;
}

int CheckBrokenMetadata() {
    if (TranslatorMetadata()) {
        return Fail("a missing BINE_FRAME_CAMERA_META file was reported as present");
    }
    if (ScenarioFromEnv() != BINE_FRAME_SCENARIO_UNKNOWN) {
        return Fail("without a hint the scenario must be UNKNOWN");
    }
    FrameInterceptInput input;
    input.valid = true;
    input.is_dispatch = false;
    input.passes = 1;
    input.pass = 1;
    input.width = 100;
    input.height = 100;
    input.swapchain_width = 100;
    input.swapchain_height = 100;
    const BuiltContract built = Build(input, "postfx", BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER);
    if (built.camera != BINE_CHANNEL_ESTIMATED || built.jitter != BINE_CHANNEL_ESTIMATED) {
        return Fail("broken metadata raised camera/jitter above ESTIMATED");
    }
    if ((built.contract.flags &
         (BINE_FRAME_FLAG_REVERSED_Z | BINE_FRAME_FLAG_CAMERA_CUT |
          BINE_FRAME_FLAG_JITTER_IN_NDC)) != 0u) {
        return Fail("broken metadata leaked flags into the contract");
    }
    if (built.contract.near_plane != 0.1f || built.contract.far_plane != 1000.0f ||
        built.contract.pre_exposure != 1.0f) {
        return Fail("broken metadata changed scalar defaults");
    }
    if ((built.contract.flags & BINE_FRAME_CONTRACT_IN_RENDER_PASS) == 0u) {
        return Fail("broken metadata run lost IN_RENDER_PASS");
    }
    return 0;
}

int CheckValidMetadata() {
    if (!TranslatorMetadata()) {
        return Fail("BINE_FRAME_CAMERA_META was not parsed");
    }
    FrameInterceptInput input;
    input.valid = true;
    input.is_dispatch = true;
    input.after_pass = 1;
    input.passes = 2;
    input.width = 640;
    input.height = 360;
    input.swapchain_width = 1280;
    input.swapchain_height = 720;
    const BuiltContract built = Build(input, "taa", BINE_FRAME_SCENARIO_TRANSLATOR_AUGMENTED);
    if (built.camera != BINE_CHANNEL_EXACT || built.jitter != BINE_CHANNEL_EXACT) {
        return Fail("valid metadata did not raise camera/jitter to EXACT");
    }
    if ((built.contract.flags & BINE_FRAME_FLAG_REVERSED_Z) == 0u ||
        (built.contract.flags & BINE_FRAME_FLAG_JITTER_IN_NDC) == 0u) {
        return Fail("valid metadata flags are missing");
    }
    if (built.contract.near_plane != 0.05f || built.contract.far_plane != 250.0f ||
        built.contract.pre_exposure != 3.0f || built.contract.dt_seconds != 0.02f) {
        return Fail("valid metadata scalars were not applied");
    }
    if (built.contract.jitter_px[0] != 0.25f || built.contract.mv_scale[1] != -1.0f) {
        return Fail("valid metadata jitter/mv_scale were not applied");
    }
    if (built.contract.camera_view[0] != 2.0f || built.contract.camera_proj[15] != 1.0f) {
        return Fail("valid metadata matrices were not applied");
    }
    return 0;
}

int CheckEmptyMetadata() {
    if (TranslatorMetadata()) {
        return Fail("an empty BINE_FRAME_CAMERA_META file was reported as translator metadata");
    }
    if (ScenarioFromEnv() != BINE_FRAME_SCENARIO_UNKNOWN) {
        return Fail("empty metadata still forced a translator scenario");
    }
    return 0;
}

int CheckGarbageMetadata() {
    if (!TranslatorMetadata()) {
        return Fail("a file with at least one parsed field is not reported as metadata");
    }
    FrameInterceptInput input;
    input.valid = true;
    input.is_dispatch = true;
    input.after_pass = 1;
    input.passes = 2;
    input.width = 200;
    input.height = 100;
    input.swapchain_width = 200;
    input.swapchain_height = 100;
    const BuiltContract built = Build(input, "taa", BINE_FRAME_SCENARIO_TRANSLATOR_AUGMENTED);
    if (built.camera != BINE_CHANNEL_ESTIMATED || built.jitter != BINE_CHANNEL_ESTIMATED) {
        return Fail("partially parsed metadata raised camera/jitter above ESTIMATED");
    }
    if ((built.contract.flags & BINE_FRAME_FLAG_REVERSED_Z) == 0u ||
        (built.contract.flags & BINE_FRAME_FLAG_JITTER_IN_NDC) != 0u) {
        return Fail("garbage metadata flags were not filtered to the known bit");
    }
    if (built.contract.jitter_px[0] != 0.0f || built.contract.dt_seconds != (1.0f / 60.0f) ||
        built.contract.near_plane != 0.1f) {
        return Fail("a half-written metadata value leaked into the contract");
    }
    return 0;
}

int CheckHint() {
    if (ScenarioFromEnv() != BINE_FRAME_SCENARIO_TRANSLATOR_AUGMENTED) {
        return Fail("BINE_FRAME_SCENARIO_HINT=translator was not resolved");
    }
    return 0;
}

} // namespace

// Scenario 4 camera tracking hooks: a dynamic uniform buffer is read at its recorded dynamic
// offset, an unattributed dynamic range is skipped instead of reading a different UBO slice, and
// destroying one VkDevice keeps another device's camera records alive.
int CheckUniformHooks() {
    const VkDevice device_a = reinterpret_cast<VkDevice>(static_cast<uintptr_t>(0x1000));
    const VkDevice device_b = reinterpret_cast<VkDevice>(static_cast<uintptr_t>(0x2000));
    const VkDescriptorSet set_a = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(0x3000));
    const VkDescriptorSet set_b = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(0x4000));
    const VkDescriptorSet set_c = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(0x5000));
    const VkBuffer buffer = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(0x6000));
    const auto dynamic_write = [&](VkDescriptorSet set, uint32_t binding, VkDescriptorType type) {
        thread_local VkDescriptorBufferInfo info;
        info = VkDescriptorBufferInfo{buffer, 64, 256};
        VkWriteDescriptorSet write{};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.dstBinding = binding;
        write.descriptorCount = 1;
        write.descriptorType = type;
        write.pBufferInfo = &info;
        return write;
    };
    VkWriteDescriptorSet write_a =
        dynamic_write(set_a, 5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
    Synthesized::NoteDescriptorWrites(device_a, 1, &write_a);
    if (Synthesized::DynamicDescriptorCount(set_a) != 1) {
        return Fail("dynamic descriptor count");
    }
    std::vector<Frames::FrameUniform> uniforms;
    Synthesized::CollectUniforms(device_a, {set_a}, {{128u}}, &uniforms);
    if (uniforms.size() != 1 || uniforms[0].offset != 64u + 128u || !uniforms[0].dynamic) {
        return Fail("dynamic offset was not applied to the camera UBO");
    }
    uniforms.clear();
    Synthesized::CollectUniforms(device_a, {set_a}, {}, &uniforms);
    if (!uniforms.empty()) {
        return Fail("a dynamic range without a recorded offset must be skipped");
    }

    VkWriteDescriptorSet write_b =
        dynamic_write(set_b, 5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
    Synthesized::NoteDescriptorWrites(device_b, 1, &write_b);
    Synthesized::ForgetDevice(device_a);
    if (Synthesized::DynamicDescriptorCount(set_a) != 0) {
        return Fail("ForgetDevice kept the destroyed device's record");
    }
    uniforms.clear();
    Synthesized::CollectUniforms(device_b, {set_b}, {{16u}}, &uniforms);
    if (uniforms.size() != 1 || uniforms[0].offset != 64u + 16u) {
        return Fail("ForgetDevice wiped another live device's camera record");
    }

    // A dynamic storage buffer consumes a dynamic offset but must never be offered as a UBO.
    VkWriteDescriptorSet write_c =
        dynamic_write(set_c, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
    Synthesized::NoteDescriptorWrites(device_b, 1, &write_c);
    if (Synthesized::DynamicDescriptorCount(set_c) != 1) {
        return Fail("dynamic storage descriptor count");
    }
    uniforms.clear();
    Synthesized::CollectUniforms(device_b, {set_c}, {{32u}}, &uniforms);
    if (!uniforms.empty()) {
        return Fail("a dynamic storage buffer leaked into the camera uniforms");
    }
    return 0;
}

namespace {

VkDevice FakeDevice(uintptr_t value) {
    return reinterpret_cast<VkDevice>(value);
}
VkBuffer FakeBuffer(uintptr_t value) {
    return reinterpret_cast<VkBuffer>(value);
}
VkDeviceMemory FakeMemory(uintptr_t value) {
    return reinterpret_cast<VkDeviceMemory>(value);
}
VkDescriptorSet FakeSet(uintptr_t value) {
    return reinterpret_cast<VkDescriptorSet>(value);
}

/// view at float 0, projection at float 16 (column-major, translation in the last column).
void CameraBytes(float out[32], float view_x) {
    std::memset(out, 0, sizeof(float) * 32);
    out[0] = out[5] = out[10] = out[15] = 1.0f;
    out[12] = view_x;
    float* proj = out + 16;
    proj[0] = 0.97f;
    proj[5] = 1.73f;
    proj[10] = -1.001f;
    proj[11] = -1.0f;
    proj[14] = -0.1001f;
}

FrameInterceptInput CameraInput(VkDevice device, uint64_t frame, VkBuffer buffer,
                                VkDeviceSize offset, VkDeviceSize range) {
    FrameInterceptInput input;
    input.valid = true;
    input.frame = frame;
    input.device.device = device;
    Frames::FrameUniform uniform;
    uniform.buffer = buffer;
    uniform.offset = offset;
    uniform.range = range;
    input.uniforms.push_back(uniform);
    return input;
}

} // namespace

// Camera UBO reads: VK_WHOLE_SIZE on a UBO smaller than the 4 KiB read cap, view/projection
// written by separate vkCmdUpdateBuffer calls (newest range wins), a partial update shorter than
// the descriptor range, and offsets that wrap uint64_t must be rejected instead of read.
int CheckCameraReads() {
    const VkDevice device = FakeDevice(0x7000);
    uint64_t frame = 100;
    float camera[32];
    CameraBytes(camera, 0.0f);

    // 1. Mapped 256-byte UBO bound with VK_WHOLE_SIZE.
    alignas(16) unsigned char host[256] = {};
    std::memcpy(host, camera, sizeof(camera));
    const VkBuffer mapped = FakeBuffer(0x7100);
    Synthesized::NoteBuffer(device, mapped, 256);
    Synthesized::NoteBufferMemory(device, mapped, FakeMemory(0x7200), 0);
    Synthesized::NoteMemoryMap(device, FakeMemory(0x7200), host, 0, sizeof(host));
    if (!Synthesized::CameraFor(CameraInput(device, ++frame, mapped, 0, VK_WHOLE_SIZE)).valid) {
        return Fail("VK_WHOLE_SIZE on a 256-byte mapped UBO was rejected");
    }
    if (!Synthesized::CameraFor(CameraInput(device, ++frame, mapped, 0, 0)).valid) {
        return Fail("range 0 on a 256-byte mapped UBO was rejected");
    }

    // 1b. Larger 4096-byte UBO with only a 256-byte mapped sub-range bound with VK_WHOLE_SIZE.
    const VkBuffer sub_mapped = FakeBuffer(0x7180);
    Synthesized::NoteBuffer(device, sub_mapped, 4096);
    Synthesized::NoteBufferMemory(device, sub_mapped, FakeMemory(0x7280), 0);
    Synthesized::NoteMemoryMap(device, FakeMemory(0x7280), host, 0, sizeof(host));
    const Synthesized::Camera sub_cam =
        Synthesized::CameraFor(CameraInput(device, ++frame, sub_mapped, 0, VK_WHOLE_SIZE));
    if (!sub_cam.valid || sub_cam.view[12] != 0.0f) {
        return Fail("VK_WHOLE_SIZE on a 4096-byte UBO with 256-byte mapped sub-range was rejected");
    }

    // 2. view [0,64) and projection [64,128) as two vkCmdUpdateBuffer calls on a device-local
    // buffer whose descriptor range (256) is larger than what was written.
    const VkBuffer updated = FakeBuffer(0x7300);
    Synthesized::NoteBuffer(device, updated, 256);
    Synthesized::NoteCmdUpdateBuffer(device, updated, 64, camera + 16, 64);
    Synthesized::NoteCmdUpdateBuffer(device, updated, 0, camera, 64);
    Synthesized::Camera read =
        Synthesized::CameraFor(CameraInput(device, ++frame, updated, 0, 256));
    if (!read.valid || read.view[12] != 0.0f) {
        return Fail("separate view/projection vkCmdUpdateBuffer ranges were not assembled");
    }
    CameraBytes(camera, 0.25f);
    Synthesized::NoteCmdUpdateBuffer(device, updated, 0, camera, 64);
    read = Synthesized::CameraFor(CameraInput(device, ++frame, updated, 0, VK_WHOLE_SIZE));
    if (!read.valid || read.view[12] != 0.25f) {
        return Fail("a newer vkCmdUpdateBuffer range did not override the older bytes");
    }
    // A gap before the projection (only the view was ever written) is not a camera.
    const VkBuffer view_only = FakeBuffer(0x7400);
    Synthesized::NoteBuffer(device, view_only, 256);
    Synthesized::NoteCmdUpdateBuffer(device, view_only, 0, camera, 64);
    if (Synthesized::CameraFor(CameraInput(device, ++frame, view_only, 0, 256)).valid) {
        return Fail("a view-only update history produced a camera");
    }

    // 3. uint64_t wrap-around: none of these may read (the old code compared a wrapped sum).
    const VkBuffer wrap = FakeBuffer(0x7500);
    Synthesized::NoteBuffer(device, wrap, 0);
    Synthesized::NoteBufferMemory(device, wrap, FakeMemory(0x7600), 0);
    Synthesized::NoteMemoryMap(device, FakeMemory(0x7600), host, 0, sizeof(host));
    if (Synthesized::CameraFor(CameraInput(device, ++frame, wrap, UINT64_MAX - 63, 64)).valid ||
        Synthesized::CameraFor(CameraInput(device, ++frame, wrap, UINT64_MAX - 10, VK_WHOLE_SIZE))
            .valid ||
        Synthesized::CameraFor(CameraInput(device, ++frame, wrap, UINT64_MAX, 256)).valid) {
        return Fail("a wrapping uniform offset was read");
    }
    const VkBuffer wrap_update = FakeBuffer(0x7700);
    Synthesized::NoteBuffer(device, wrap_update, 0);
    Synthesized::NoteCmdUpdateBuffer(device, wrap_update, UINT64_MAX - 15, camera, 64);
    if (Synthesized::CameraFor(CameraInput(device, ++frame, wrap_update, 0, 128)).valid ||
        Synthesized::CameraFor(CameraInput(device, ++frame, wrap_update, UINT64_MAX - 15, 64))
            .valid) {
        return Fail("a wrapping vkCmdUpdateBuffer offset was read");
    }
    Synthesized::ForgetDevice(device);
    return 0;
}

// Combined ViewProj matrix (no separate View or Proj) must be accepted, while Proj-only
// (without View) must be rejected so camera_mv never gets zeroed rotation.
int CheckViewProjAndProjOnly() {
    const VkDevice device = FakeDevice(0x7800);
    uint64_t frame = 200;

    // Build View (rotation around Y by ~30 deg + translation) * Proj -> ViewProj.
    float view[16] = {0.0f};
    const float c = 0.8660254f;
    const float s = 0.5f;
    view[0] = c;
    view[2] = -s;
    view[5] = 1.0f;
    view[8] = s;
    view[10] = c;
    view[12] = 1.5f;
    view[13] = -2.0f;
    view[14] = -5.0f;
    view[15] = 1.0f;

    float proj[16] = {0.0f};
    proj[0] = 0.97f;
    proj[5] = 1.73f;
    proj[10] = -1.001f;
    proj[11] = -1.0f;
    proj[14] = -0.1001f;

    float vp[16] = {0.0f};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += proj[k * 4 + row] * view[col * 4 + k];
            }
            vp[col * 4 + row] = sum;
        }
    }

    alignas(16) unsigned char host[128] = {};
    std::memcpy(host, vp, sizeof(vp));
    const VkBuffer vp_buf = FakeBuffer(0x7810);
    Synthesized::NoteBuffer(device, vp_buf, sizeof(host));
    Synthesized::NoteBufferMemory(device, vp_buf, FakeMemory(0x7820), 0);
    Synthesized::NoteMemoryMap(device, FakeMemory(0x7820), host, 0, sizeof(host));
    const Synthesized::Camera vp_cam =
        Synthesized::CameraFor(CameraInput(device, ++frame, vp_buf, 0, sizeof(host)));
    if (!vp_cam.valid) {
        return Fail("combined ViewProj matrix was rejected by ScanMatrices");
    }

    // Proj-only UBO without View must be rejected.
    alignas(16) unsigned char proj_host[128] = {};
    std::memcpy(proj_host, proj, sizeof(proj));
    const VkBuffer proj_buf = FakeBuffer(0x7830);
    Synthesized::NoteBuffer(device, proj_buf, sizeof(proj_host));
    Synthesized::NoteBufferMemory(device, proj_buf, FakeMemory(0x7840), 0);
    Synthesized::NoteMemoryMap(device, FakeMemory(0x7840), proj_host, 0, sizeof(proj_host));
    if (Synthesized::CameraFor(CameraInput(device, ++frame, proj_buf, 0, sizeof(proj_host))).valid) {
        return Fail("proj-only UBO without view was accepted as a valid camera");
    }

    Synthesized::ForgetDevice(device);
    return 0;
}

int CheckD3DYFlipAndReversedZ() {
    const VkDevice device = FakeDevice(0x9000);
    // D3D11 reversed-Z projection (Proj[1][1] = +1.0 > 0, Proj[2][2] = 0, Proj[3][2] = +0.1,
    // Proj[2][3] = +1.0 -> w = +z_view, z_ndc = 0.1 / z_view).
    auto make_d3d_proj = [](float out[16]) {
        std::memset(out, 0, sizeof(float) * 16);
        out[0] = 1.0f;
        out[5] = 1.0f;
        out[10] = 0.0f;
        out[11] = 1.0f;
        out[14] = 0.1f;
    };
    auto make_view_translate = [](float tx, float ty, float tz, float out[16]) {
        std::memset(out, 0, sizeof(float) * 16);
        out[0] = out[5] = out[10] = out[15] = 1.0f;
        out[12] = tx;
        out[13] = ty;
        out[14] = tz;
    };
    auto mul4x4 = [](const float a[16], const float b[16], float out[16]) {
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) {
                float s = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    s += a[k * 4 + r] * b[c * 4 + k];
                }
                out[c * 4 + r] = s;
            }
        }
    };
    auto mul_mat_vec = [](const float m[16], const float v[4], float out[4]) {
        for (int r = 0; r < 4; ++r) {
            out[r] = m[0 * 4 + r] * v[0] + m[1 * 4 + r] * v[1] + m[2 * 4 + r] * v[2] +
                     m[3 * 4 + r] * v[3];
        }
    };

    float proj[16];
    make_d3d_proj(proj);

    // Frame 1: camera at origin (view = I), Frame 2: camera moves UP in world +Y by +1.0
    // (view_ty = -1.0), so a stationary world point P=(0.5, 2.0, 5.0) moves DOWN in screen uv.y!
    float view1[16];
    float view2[16];
    make_view_translate(0.0f, 0.0f, 0.0f, view1);
    make_view_translate(0.0f, -1.0f, 0.0f, view2);

    alignas(16) unsigned char host[256] = {};
    const VkBuffer buf = FakeBuffer(0x9010);
    const VkDeviceMemory mem = FakeMemory(0x9020);
    Synthesized::NoteBuffer(device, buf, sizeof(host));
    Synthesized::NoteBufferMemory(device, buf, mem, 0);
    Synthesized::NoteMemoryMap(device, mem, host, 0, sizeof(host));

    // Test 1a: Separate View + Proj with viewport_y_flipped = true.
    std::memcpy(host, view1, sizeof(view1));
    std::memcpy(host + 64, proj, sizeof(proj));
    FrameInterceptInput in1 = CameraInput(device, 1, buf, 0, sizeof(host));
    in1.viewport_y_flipped = true;
    const Synthesized::Camera c1 = Synthesized::CameraFor(in1);
    if (!c1.valid || !c1.reversed_z) {
        return Fail("D3D separate View+Proj was not recognized as valid reversed-Z");
    }

    std::memcpy(host, view2, sizeof(view2));
    std::memcpy(host + 64, proj, sizeof(proj));
    FrameInterceptInput in2 = CameraInput(device, 2, buf, 0, sizeof(host));
    in2.viewport_y_flipped = true;
    const Synthesized::Camera c2 = Synthesized::CameraFor(in2);
    if (!c2.valid || !c2.reversed_z) {
        return Fail("D3D frame 2 separate View+Proj failed");
    }

    // World point P = (0.5, 2.0, 5.0).
    // In frame 1 (D3D): clip1 = (0.5, +2.0, 0.1, 5.0) -> ndc_d3d.y = +0.4 -> Vulkan uv1.y = 0.5 - 0.5*0.4 = 0.3!
    // In frame 2 (D3D): P_view2 = (0.5, 1.0, 5.0) -> ndc_d3d.y = +0.2 -> Vulkan uv2.y = 0.5 - 0.5*0.2 = 0.4!
    // Reconstruct in frame 2 using camera_mv.comp math:
    //   ndc2_vk = (0.5/5.0, -0.2) = (0.1, -0.2), depth2 = 0.1 / 5.0 = 0.02
    const float ndc2_vk[4] = {0.1f, -0.2f, 0.02f, 1.0f};
    float world_rec[4];
    mul_mat_vec(c2.inv_view_proj, ndc2_vk, world_rec);
    const float w_pos[4] = {world_rec[0] / world_rec[3], world_rec[1] / world_rec[3],
                            world_rec[2] / world_rec[3], 1.0f};
    float prev_clip[4];
    mul_mat_vec(c2.prev_view_proj, w_pos, prev_clip);
    const float prev_uv_x = (prev_clip[0] / prev_clip[3]) * 0.5f + 0.5f;
    const float prev_uv_y = (prev_clip[1] / prev_clip[3]) * 0.5f + 0.5f;
    if (std::fabs(prev_uv_x - 0.55f) > 1e-3f || std::fabs(prev_uv_y - 0.30f) > 1e-3f) {
        return Fail("D3D Y-flip produced inverted or wrong previous_uv for separate View+Proj");
    }

    // Test 1b: Combined ViewProj with viewport_y_flipped = true must also flip & detect reversed-Z.
    Synthesized::ForgetDevice(device);
    float vp_view1[16];
    float vp_view2[16];
    make_view_translate(1.0f, 0.0f, 0.0f, vp_view1);
    make_view_translate(1.0f, -1.0f, 0.0f, vp_view2);
    float vp1[16];
    float vp2[16];
    mul4x4(proj, vp_view1, vp1);
    mul4x4(proj, vp_view2, vp2);
    std::memset(host, 0, sizeof(host));
    std::memcpy(host, vp1, sizeof(vp1));
    Synthesized::NoteBuffer(device, buf, sizeof(host));
    Synthesized::NoteBufferMemory(device, buf, mem, 0);
    Synthesized::NoteMemoryMap(device, mem, host, 0, sizeof(host));
    FrameInterceptInput in3 = CameraInput(device, 3, buf, 0, sizeof(host));
    in3.viewport_y_flipped = true;
    const Synthesized::Camera c3 = Synthesized::CameraFor(in3);
    if (!c3.valid || !c3.reversed_z) {
        return Fail("combined ViewProj did not detect reversed-Z");
    }
    std::memcpy(host, vp2, sizeof(vp2));
    FrameInterceptInput in4 = CameraInput(device, 4, buf, 0, sizeof(host));
    in4.viewport_y_flipped = true;
    const Synthesized::Camera c4 = Synthesized::CameraFor(in4);
    if (!c4.valid || !c4.reversed_z) {
        return Fail("combined ViewProj frame 4 failed");
    }
    mul_mat_vec(c4.inv_view_proj, ndc2_vk, world_rec);
    const float w_pos2[4] = {world_rec[0] / world_rec[3], world_rec[1] / world_rec[3],
                             world_rec[2] / world_rec[3], 1.0f};
    mul_mat_vec(c4.prev_view_proj, w_pos2, prev_clip);
    const float prev_uv_y2 = (prev_clip[1] / prev_clip[3]) * 0.5f + 0.5f;
    if (std::fabs(prev_uv_y2 - 0.30f) > 1e-3f) {
        return Fail("D3D Y-flip produced wrong previous_uv for combined ViewProj");
    }

    // Test 1c: Already-Vulkan Y-down Proj (proj[5] < 0) with viewport_y_flipped = true must NOT double-flip.
    Synthesized::ForgetDevice(device);
    float vk_proj[16];
    make_d3d_proj(vk_proj);
    vk_proj[5] = -1.0f;
    std::memset(host, 0, sizeof(host));
    std::memcpy(host, view1, sizeof(view1));
    std::memcpy(host + 64, vk_proj, sizeof(vk_proj));
    Synthesized::NoteBuffer(device, buf, sizeof(host));
    Synthesized::NoteBufferMemory(device, buf, mem, 0);
    Synthesized::NoteMemoryMap(device, mem, host, 0, sizeof(host));
    FrameInterceptInput in5 = CameraInput(device, 5, buf, 0, sizeof(host));
    in5.viewport_y_flipped = true;
    const Synthesized::Camera c5 = Synthesized::CameraFor(in5);
    if (!c5.valid) {
        return Fail("Vulkan Y-down Proj failed");
    }
    std::memcpy(host, view2, sizeof(view2));
    FrameInterceptInput in6 = CameraInput(device, 6, buf, 0, sizeof(host));
    in6.viewport_y_flipped = true;
    const Synthesized::Camera c6 = Synthesized::CameraFor(in6);
    // In Vulkan Y-down: ndc2.y = -0.2 (since view2.ty = -1, P_view2.y = +1, proj[5] = -1 -> y_clip = -1 -> ndc2.y = -0.2).
    mul_mat_vec(c6.inv_view_proj, ndc2_vk, world_rec);
    const float w_pos3[4] = {world_rec[0] / world_rec[3], world_rec[1] / world_rec[3],
                             world_rec[2] / world_rec[3], 1.0f};
    mul_mat_vec(c6.prev_view_proj, w_pos3, prev_clip);
    const float prev_uv_y3 = (prev_clip[1] / prev_clip[3]) * 0.5f + 0.5f;
    // In frame 1 (Vulkan Y-down): P_view1.y = +2, proj[5] = -1 -> ndc1.y = -0.4 -> uv1.y = 0.3!
    if (std::fabs(prev_uv_y3 - 0.30f) > 1e-3f) {
        return Fail("Vulkan Y-down Proj was double-flipped when viewport_y_flipped=true");
    }

    Synthesized::ForgetDevice(device);
    return 0;
}

int CheckCameraRankingAndSlotCache() {
    const VkDevice device = FakeDevice(0x9100);
    float proj[16] = {1.0f, 0, 0, 0, 0, -1.0f, 0, 0, 0, 0, 0.0f, 1.0f, 0, 0, 0.1f, 0};
    float sky_view[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    float obj_view[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 3.0f, 0, 0, 1};
    float cam_view[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 9.0f, 0, 0, 1};

    auto mul4x4 = [](const float a[16], const float b[16], float out[16]) {
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) {
                float s = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    s += a[k * 4 + r] * b[c * 4 + k];
                }
                out[c * 4 + r] = s;
            }
        }
    };
    float sky_vp[16];
    float obj_vp[16];
    mul4x4(proj, sky_view, sky_vp);
    mul4x4(proj, obj_view, obj_vp);

    alignas(16) unsigned char sky_host[64] = {};
    alignas(16) unsigned char obj_host[64] = {};
    alignas(16) unsigned char cam_host[256] = {};
    std::memcpy(sky_host, sky_vp, sizeof(sky_vp));
    std::memcpy(obj_host, obj_vp, sizeof(obj_vp));
    // Place separate View + Proj at offset 64 & 128 in cam_host.
    std::memcpy(cam_host + 64, cam_view, sizeof(cam_view));
    std::memcpy(cam_host + 128, proj, sizeof(proj));

    const VkBuffer sky_buf = FakeBuffer(0x9110);
    const VkBuffer obj_buf = FakeBuffer(0x9111);
    const VkBuffer cam_buf = FakeBuffer(0x9112);
    Synthesized::NoteBuffer(device, sky_buf, sizeof(sky_host));
    Synthesized::NoteBuffer(device, obj_buf, sizeof(obj_host));
    Synthesized::NoteBuffer(device, cam_buf, sizeof(cam_host));
    Synthesized::NoteBufferMemory(device, sky_buf, FakeMemory(0x9120), 0);
    Synthesized::NoteBufferMemory(device, obj_buf, FakeMemory(0x9121), 0);
    Synthesized::NoteBufferMemory(device, cam_buf, FakeMemory(0x9122), 0);
    Synthesized::NoteMemoryMap(device, FakeMemory(0x9120), sky_host, 0, sizeof(sky_host));
    Synthesized::NoteMemoryMap(device, FakeMemory(0x9121), obj_host, 0, sizeof(obj_host));
    Synthesized::NoteMemoryMap(device, FakeMemory(0x9122), cam_host, 0, sizeof(cam_host));

    FrameInterceptInput input = CameraInput(device, 1, sky_buf, 0, sizeof(sky_host));
    input.uniforms[0].binding = 0;
    Frames::FrameUniform u_obj{0, 1, obj_buf, 0, sizeof(obj_host), false};
    Frames::FrameUniform u_cam{0, 2, cam_buf, 0, sizeof(cam_host), false};
    input.uniforms.push_back(u_obj);
    input.uniforms.push_back(u_cam);

    const Synthesized::Camera c1 = Synthesized::CameraFor(input);
    if (!c1.valid || std::fabs(c1.view[12] - 9.0f) > 1e-4f) {
        return Fail("camera ranking did not prefer separate View+Proj over MVP and skybox");
    }

    // Frame 2: cached slot fast-path reads ONLY the cached (set=0, binding=2, offset=64/128).
    // Verify by removing sky_buf/obj_buf and updating cam_view[12] to 10.0f.
    cam_view[12] = 10.0f;
    std::memcpy(cam_host + 64, cam_view, sizeof(cam_view));
    input.frame = 2;
    const Synthesized::Camera c2 = Synthesized::CameraFor(input);
    if (!c2.valid || std::fabs(c2.view[12] - 10.0f) > 1e-4f) {
        return Fail("cached camera slot fast-path did not return updated camera");
    }

    // Frame 3: uncached ReBAR cap (512 bytes) rejects camera at offset 640, accepts at 128.
    Synthesized::ForgetDevice(device);
    alignas(16) unsigned char rebar_host[1024] = {};
    std::memcpy(rebar_host + 640, cam_view, sizeof(cam_view));
    std::memcpy(rebar_host + 704, proj, sizeof(proj));
    const VkBuffer rebar_buf = FakeBuffer(0x9130);
    const VkDeviceMemory rebar_mem = FakeMemory(0x9140);
    Synthesized::NoteBuffer(device, rebar_buf, sizeof(rebar_host));
    Synthesized::NoteBufferMemory(device, rebar_buf, rebar_mem, 0);
    Synthesized::NoteMemoryHostCached(rebar_mem, false);
    Synthesized::NoteMemoryMap(device, rebar_mem, rebar_host, 0, sizeof(rebar_host));
    if (Synthesized::CameraFor(CameraInput(device, 1, rebar_buf, 0, sizeof(rebar_host))).valid) {
        return Fail("uncached ReBAR mapping scanned past 512-byte cap");
    }
    std::memcpy(rebar_host + 128, cam_view, sizeof(cam_view));
    std::memcpy(rebar_host + 192, proj, sizeof(proj));
    if (!Synthesized::CameraFor(CameraInput(device, 2, rebar_buf, 0, sizeof(rebar_host))).valid) {
        return Fail("uncached ReBAR mapping failed to find camera within 512 bytes");
    }

    Synthesized::ForgetDevice(device);
    return 0;
}

// CopyUniformSets writes the copied entries under dstBinding (not srcBinding) and replaces the
// destination range; descriptors of another type written over a uniform drop it as well.
int CheckDescriptorCopies() {
    const VkDevice device = FakeDevice(0x8000);
    const VkDescriptorSet source = FakeSet(0x8100);
    const VkDescriptorSet target = FakeSet(0x8200);
    const VkDescriptorSet empty = FakeSet(0x8300);
    const VkBuffer buffer = FakeBuffer(0x8400);
    const auto write = [&](VkDescriptorSet set, uint32_t binding, uint32_t element,
                           VkDescriptorType type, VkDeviceSize offset) {
        thread_local VkDescriptorBufferInfo info;
        info = VkDescriptorBufferInfo{buffer, offset, 64};
        VkWriteDescriptorSet value{};
        value.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        value.dstSet = set;
        value.dstBinding = binding;
        value.dstArrayElement = element;
        value.descriptorCount = 1;
        value.descriptorType = type;
        value.pBufferInfo = &info;
        Synthesized::NoteDescriptorWrites(device, 1, &value);
    };
    const auto copy = [&](VkDescriptorSet from, uint32_t from_binding, uint32_t from_element,
                          VkDescriptorSet to, uint32_t to_binding, uint32_t to_element,
                          uint32_t count) {
        VkCopyDescriptorSet value{};
        value.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
        value.srcSet = from;
        value.srcBinding = from_binding;
        value.srcArrayElement = from_element;
        value.dstSet = to;
        value.dstBinding = to_binding;
        value.dstArrayElement = to_element;
        value.descriptorCount = count;
        Synthesized::CopyUniformSets(device, 1, &value);
    };
    const auto collect = [&](VkDescriptorSet set, std::vector<uint32_t>* bindings,
                             std::vector<VkDeviceSize>* offsets) {
        std::vector<Frames::FrameUniform> uniforms;
        Synthesized::CollectUniforms(device, {set}, {{0u, 0u, 0u, 0u}}, &uniforms);
        bindings->clear();
        offsets->clear();
        for (const Frames::FrameUniform& uniform : uniforms) {
            bindings->push_back(uniform.binding);
            offsets->push_back(uniform.offset);
        }
    };
    std::vector<uint32_t> bindings;
    std::vector<VkDeviceSize> offsets;

    write(source, 3, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 128);
    copy(source, 3, 0, target, 7, 0, 1);
    collect(target, &bindings, &offsets);
    if (bindings != std::vector<uint32_t>{7} || offsets != std::vector<VkDeviceSize>{128}) {
        return Fail("CopyUniformSets did not store the copy under dstBinding");
    }

    // A dynamic uniform at the destination is replaced by a copy of "nothing uniform".
    write(target, 9, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 0);
    if (Synthesized::DynamicDescriptorCount(target) != 1) {
        return Fail("dynamic descriptor was not recorded");
    }
    copy(empty, 1, 0, target, 9, 0, 1);
    if (Synthesized::DynamicDescriptorCount(target) != 0) {
        return Fail("copying a non-uniform descriptor left the stale dynamic uniform");
    }

    // Overlapping self-copy (element 0..1 -> 1..2) uses the source before it is overwritten.
    const VkDescriptorSet self = FakeSet(0x8500);
    write(self, 1, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 100);
    write(self, 1, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 200);
    copy(self, 1, 0, self, 1, 1, 2);
    collect(self, &bindings, &offsets);
    if (offsets != std::vector<VkDeviceSize>{100, 100, 200}) {
        return Fail("overlapping self-copy lost or reordered elements");
    }

    // Without mutable descriptors a binding keeps its layout type: image writes to other bindings
    // are skipped without touching the uniform registry and leave the uniform alone.
    const VkDescriptorSet fixed = FakeSet(0x8580);
    write(fixed, 2, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 0);
    write(fixed, 3, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 0);
    if (Synthesized::DynamicDescriptorCount(fixed) != 1) {
        return Fail("an image write to another binding dropped the dynamic uniform");
    }

    // With VK_EXT_mutable_descriptor_type a binding can change type: a different descriptor type
    // written / templated over a uniform drops the old entry.
    Synthesized::SetMutableDescriptorsPossible(true);
    const VkDescriptorSet over = FakeSet(0x8600);
    write(over, 2, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 0);
    write(over, 2, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 0);
    if (Synthesized::DynamicDescriptorCount(over) != 0) {
        return Fail("an image write left the stale dynamic uniform");
    }
    write(over, 4, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 0);
    Synthesized::NoteUniformTemplate(device, over, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                     nullptr, 0);
    collect(over, &bindings, &offsets);
    if (!bindings.empty()) {
        return Fail("a template update of another type left the stale uniform");
    }
    Synthesized::ForgetDevice(device);
    return 0;
}

namespace {

FrameInterceptInput InsertionInput(uint64_t frame, bool dispatch, const char* role) {
    FrameInterceptInput input;
    input.valid = true;
    input.frame = frame;
    input.is_dispatch = dispatch;
    input.width = 640;
    input.height = 360;
    input.sampled.push_back(Image(1, VK_FORMAT_R8G8B8A8_UNORM, 320, 180));
    if (dispatch) {
        input.storage.push_back(Image(2, VK_FORMAT_R16G16B16A16_SFLOAT, 640, 360));
    } else {
        input.colors.push_back(Image(2, VK_FORMAT_R8G8B8A8_UNORM, 640, 360));
    }
    if (role != nullptr) {
        input.roles.push_back(RoleVerdict{role, 0.9f, {}});
    }
    return input;
}

} // namespace

// IsInsertionPoint around the UI. `ui_bypass_off` runs with ui_bypass=0: the UI veto is lifted but
// a graphics ui_2d pass and a non-split shape are still not an insertion point, and a ui_2d pass
// seen earlier in the frame no longer blocks a later dispatch. The default mode keeps the veto.
int CheckInsertionPoint(bool ui_bypass_off) {
    if (!Synthesized::IsInsertionPoint(InsertionInput(1, true, nullptr))) {
        return Fail("a low-res -> display dispatch is not an insertion point");
    }
    FrameInterceptInput rt_unknown = InsertionInput(1, true, nullptr);
    rt_unknown.is_ray_tracing = true;
    if (Synthesized::IsInsertionPoint(rt_unknown)) {
        return Fail("a ray-tracing dispatch without roles was offered as an insertion point");
    }
    if (Synthesized::IsInsertionPoint(InsertionInput(2, false, nullptr))) {
        return Fail("a graphics pass was offered as an insertion point");
    }
    FrameInterceptInput ui_graphics = InsertionInput(3, false, "ui_2d");
    if (Synthesized::IsInsertionPoint(ui_graphics)) {
        return Fail("a graphics ui_2d pass was offered as an insertion point");
    }
    FrameInterceptInput flat = InsertionInput(4, true, "ui_2d");
    flat.sampled.clear();
    flat.sampled.push_back(Image(1, VK_FORMAT_R8G8B8A8_UNORM, 640, 360));
    if (Synthesized::IsInsertionPoint(flat)) {
        return Fail("a ui_2d pass without a resolution split was an insertion point");
    }
    const FrameInterceptInput ui_dispatch = InsertionInput(5, true, "ui_2d");
    const bool dispatch_allowed = Synthesized::IsInsertionPoint(ui_dispatch);
    if (dispatch_allowed != ui_bypass_off) {
        return Fail(ui_bypass_off ? "ui_bypass=0 rejected a split ui_2d dispatch"
                                  : "ui_bypass kept a ui_2d dispatch as an insertion point");
    }
    // A UI pass at display resolution earlier in the same frame.
    FrameInterceptInput display_ui = InsertionInput(6, false, "ui_2d");
    display_ui.swapchain_width = 640;
    display_ui.swapchain_height = 360;
    Synthesized::NotePass(display_ui);
    const bool after_ui = Synthesized::IsInsertionPoint(InsertionInput(6, true, nullptr));
    if (after_ui != ui_bypass_off) {
        return Fail(ui_bypass_off ? "ui_bypass=0 still blocked a pass after the UI"
                                  : "a pass after the UI was offered with ui_bypass on");
    }
    // The next frame starts clean.
    if (!Synthesized::IsInsertionPoint(InsertionInput(7, true, nullptr))) {
        return Fail("the UI-seen state leaked into the next frame");
    }
    return 0;
}

// Scenario 4 with a 16:9 scene inside a 21:9 frame: the composite is a graphics pass (no legal
// dispatch inside the render pass), samples the scene through a bindless descriptor the layer
// cannot resolve, and covers only the 1440x1080 viewport at x=560. The previous scene pass supplies
// the exact colour/depth, the contract carries the output region, and a HUD pass at render
// resolution before the composite must not veto the insertion.
int CheckSynthesizedPillarbox() {
    FrameInterceptInput ui;
    ui.valid = true;
    ui.frame = 40;
    ui.pass = 11;
    ui.passes = 15;
    ui.width = 1280;
    ui.height = 720;
    ui.swapchain_width = 2560;
    ui.swapchain_height = 1080;
    ui.roles.push_back(RoleVerdict{"ui_2d", 0.4f, {}});
    ui.colors.push_back(Image(30, VK_FORMAT_R8G8B8A8_UNORM, 1280, 720));
    Synthesized::NotePass(ui);

    FrameInterceptInput composite;
    composite.valid = true;
    composite.frame = 40;
    composite.pass = 14;
    composite.passes = 15;
    composite.width = 2560;
    composite.height = 1080;
    composite.swapchain_width = 2560;
    composite.swapchain_height = 1080;
    composite.final_pass = false;
    composite.draw_vertices = 3;
    composite.draw_instances = 1;
    composite.roles.push_back(RoleVerdict{"tonemap", 0.65f, {}});
    composite.roles.push_back(RoleVerdict{"ui_2d", 0.4f, {}});
    composite.colors.push_back(Image(31, VK_FORMAT_R8G8B8A8_UNORM, 2560, 1080));
    composite.has_scene_color = true;
    composite.scene_color = Image(32, VK_FORMAT_R16G16B16A16_SFLOAT, 1280, 720);
    composite.scene_color.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    composite.has_scene_depth = true;
    composite.scene_depth = Image(33, VK_FORMAT_D32_SFLOAT, 1280, 720);
    composite.scene_depth.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    // The real composite reads the scene through a bindless descriptor the layer cannot resolve;
    // the shader metadata still says the fragment stage samples a colour image.
    composite.fragment_reads_color = true;
    composite.viewport_known = true;
    composite.viewport_x = 560.0f;
    composite.viewport_y = 0.0f;
    composite.viewport_width = 1440.0f;
    composite.viewport_height = 1080.0f;
    composite.scissor_known = true;
    composite.scissor_x = 0;
    composite.scissor_y = 0;
    composite.scissor_width = 2560;
    composite.scissor_height = 1080;

    if (!Synthesized::GraphicsCompositeCandidate(composite)) {
        return Fail("a pillarboxed graphics composite was not a deferred candidate");
    }
    const Synthesized::Extents extents = Synthesized::ResolveExtents(composite);
    if (extents.render_width != 1280 || extents.render_height != 720 ||
        extents.display_width != 2560 || extents.display_height != 1080 || !extents.split) {
        return Fail("pillarbox extents were not resolved from the scene attachment");
    }
    const Synthesized::OutputRegion region =
        Synthesized::ResolveOutputRegion(composite, extents);
    if (!region.valid || region.x != 560 || region.y != 0 || region.width != 1440 ||
        region.height != 1080) {
        return Fail("the composite viewport did not become the output region");
    }
    // A full-frame viewport/scissor with a mismatched scene aspect: the bars are encoded by the
    // shader, not the viewport, and the layer must still centre the 16:9 image in the 21:9 frame.
    FrameInterceptInput full_state = composite;
    full_state.viewport_x = 0.0f;
    full_state.viewport_y = 0.0f;
    full_state.viewport_width = 2560.0f;
    full_state.viewport_height = 1080.0f;
    full_state.scissor_x = 0;
    full_state.scissor_y = 0;
    full_state.scissor_width = 2560;
    full_state.scissor_height = 1080;
    const Synthesized::OutputRegion fitted =
        Synthesized::ResolveOutputRegion(full_state, extents);
    if (!fitted.valid || fitted.x != 320 || fitted.y != 0 || fitted.width != 1920 ||
        fitted.height != 1080) {
        return Fail("a full-frame composite state did not fall back to the scene aspect");
    }

    FrameInterceptInput deferred = composite;
    deferred.deferred = true;
    const BuiltContract built =
        Build(deferred, "upscaler", BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER);
    const bine_frame_contract_t& contract = built.contract;
    if ((contract.flags & BINE_FRAME_CONTRACT_IN_RENDER_PASS) != 0u) {
        return Fail("a deferred composite contract still says IN_RENDER_PASS");
    }
    if ((contract.flags & BINE_FRAME_FLAG_OUTPUT_REGION) == 0u ||
        contract.output_region_x != 560 || contract.output_region_y != 0 ||
        contract.output_region_width != 1440 || contract.output_region_height != 1080) {
        return Fail("the contract did not carry the pillarbox output region");
    }
    if (contract.render_width != 1280 || contract.render_height != 720 ||
        contract.display_width != 2560 || contract.display_height != 1080) {
        return Fail("the contract did not carry the split extents");
    }
    if (Quality(built, BINE_FRAME_CHANNEL_COLOR_UNRESOLVED) != BINE_CHANNEL_EXACT ||
        Quality(built, BINE_FRAME_CHANNEL_DEPTH) != BINE_CHANNEL_EXACT ||
        Quality(built, BINE_FRAME_CHANNEL_OUTPUT_COLOR) != BINE_CHANNEL_EXACT) {
        return Fail("the scene fallback did not fill colour/depth/output channels");
    }

    // A ui_2d pass at the display resolution is native HUD and still vetoes the insertion.
    FrameInterceptInput native_ui = ui;
    native_ui.frame = 41;
    native_ui.width = 2560;
    native_ui.height = 1080;
    native_ui.colors = {Image(34, VK_FORMAT_R8G8B8A8_UNORM, 2560, 1080)};
    Synthesized::NotePass(native_ui);
    FrameInterceptInput after_native = composite;
    after_native.frame = 41;
    if (Synthesized::GraphicsCompositeCandidate(after_native)) {
        return Fail("a native display-resolution HUD pass did not veto the composite");
    }
    // The next frame starts clean.
    FrameInterceptInput next = composite;
    next.frame = 42;
    if (!Synthesized::GraphicsCompositeCandidate(next)) {
        return Fail("the UI-seen state leaked into the next frame");
    }

    // A compute insertion writes its own storage image and has no composite viewport: the
    // contract must not carry OUTPUT_REGION, or the plugin would leave the sides of a wider
    // storage target unwritten (or fall back when the storage is render-sized).
    FrameInterceptInput compute;
    compute.valid = true;
    compute.is_dispatch = true;
    compute.frame = 43;
    compute.after_pass = 14;
    compute.passes = 15;
    compute.width = 2560;
    compute.height = 1080;
    compute.swapchain_width = 2560;
    compute.swapchain_height = 1080;
    compute.sampled.push_back(Image(35, VK_FORMAT_R8G8B8A8_UNORM, 1920, 1080));
    compute.storage.push_back(Image(36, VK_FORMAT_R8G8B8A8_UNORM, 2560, 1080));
    const BuiltContract compute_built =
        Build(compute, "upscaler", BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER);
    const bine_frame_contract_t& compute_contract = compute_built.contract;
    if ((compute_contract.flags & BINE_FRAME_FLAG_OUTPUT_REGION) != 0u) {
        return Fail("a compute contract carried a graphics output region");
    }
    if (compute_contract.render_width != 1920 || compute_contract.render_height != 1080 ||
        compute_contract.display_width != 2560 || compute_contract.display_height != 1080) {
        return Fail("a compute contract did not carry its split extents");
    }
    return 0;
}

// Scenario 4 with a 21:9 scene inside a 16:9 frame: the composite covers 1920x810 at y=135 and the
// layer must keep the letterbox bars instead of stretching the scene. The path is the same as
// pillarbox (region from the composite state), so this pins the vertical axis.
int CheckSynthesizedLetterbox() {
    FrameInterceptInput composite;
    composite.valid = true;
    composite.frame = 50;
    composite.pass = 9;
    composite.passes = 10;
    composite.width = 1920;
    composite.height = 1080;
    composite.swapchain_width = 1920;
    composite.swapchain_height = 1080;
    composite.draw_vertices = 3;
    composite.draw_instances = 1;
    composite.roles.push_back(RoleVerdict{"tonemap", 0.65f, {}});
    composite.colors.push_back(Image(40, VK_FORMAT_R8G8B8A8_UNORM, 1920, 1080));
    composite.has_scene_color = true;
    composite.scene_color = Image(41, VK_FORMAT_R16G16B16A16_SFLOAT, 1280, 540);
    composite.scene_color.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    composite.has_scene_depth = true;
    composite.scene_depth = Image(42, VK_FORMAT_D32_SFLOAT, 1280, 540);
    composite.scene_depth.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    composite.fragment_reads_color = true;
    composite.viewport_known = true;
    composite.viewport_x = 0.0f;
    composite.viewport_y = 135.0f;
    composite.viewport_width = 1920.0f;
    composite.viewport_height = 810.0f;
    composite.scissor_known = true;
    composite.scissor_x = 0;
    composite.scissor_y = 0;
    composite.scissor_width = 1920;
    composite.scissor_height = 1080;

    if (!Synthesized::GraphicsCompositeCandidate(composite)) {
        return Fail("a letterboxed graphics composite was not a deferred candidate");
    }
    const Synthesized::Extents extents = Synthesized::ResolveExtents(composite);
    if (extents.render_width != 1280 || extents.render_height != 540 ||
        extents.display_width != 1920 || extents.display_height != 1080 || !extents.split) {
        return Fail("letterbox extents were not resolved from the scene attachment");
    }
    const Synthesized::OutputRegion region =
        Synthesized::ResolveOutputRegion(composite, extents);
    if (!region.valid || region.x != 0 || region.y != 135 || region.width != 1920 ||
        region.height != 810) {
        return Fail("the composite viewport did not become the letterbox output region");
    }
    // Without viewport/scissor state the layer fits the render aspect by height, still centred.
    FrameInterceptInput unknown = composite;
    unknown.viewport_known = false;
    unknown.scissor_known = false;
    const Synthesized::OutputRegion fitted =
        Synthesized::ResolveOutputRegion(unknown, extents);
    if (!fitted.valid || fitted.x != 0 || fitted.y != 135 || fitted.width != 1920 ||
        fitted.height != 810) {
        return Fail("the letterbox aspect fit was not centred by height");
    }
    FrameInterceptInput deferred = composite;
    deferred.deferred = true;
    const BuiltContract built =
        Build(deferred, "upscaler", BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER);
    const bine_frame_contract_t& contract = built.contract;
    if ((contract.flags & BINE_FRAME_CONTRACT_IN_RENDER_PASS) != 0u) {
        return Fail("a deferred letterbox contract still says IN_RENDER_PASS");
    }
    if ((contract.flags & BINE_FRAME_FLAG_OUTPUT_REGION) == 0u ||
        contract.output_region_x != 0 || contract.output_region_y != 135 ||
        contract.output_region_width != 1920 || contract.output_region_height != 810) {
        return Fail("the contract did not carry the letterbox output region");
    }
    // Two physical frames can be recorded before one present and share the frame number; the
    // one-upscale guard must be keyed by the command buffer as well.
    const VkCommandBuffer first = reinterpret_cast<VkCommandBuffer>(static_cast<uintptr_t>(1));
    const VkCommandBuffer second = reinterpret_cast<VkCommandBuffer>(static_cast<uintptr_t>(2));
    FrameInterceptInput recorded_a = composite;
    recorded_a.command_buffer = first;
    recorded_a.owner_command_buffer = first;
    FrameInterceptInput recorded_b = composite;
    recorded_b.command_buffer = second;
    recorded_b.owner_command_buffer = second;
    Synthesized::NoteUpscaleExecuted(50, first);
    if (Synthesized::GraphicsCompositeCandidate(recorded_a)) {
        return Fail("a second insertion in the same recorded frame was not blocked");
    }
    if (!Synthesized::GraphicsCompositeCandidate(recorded_b)) {
        return Fail("a record-ahead frame was blocked by another command buffer's upscale");
    }
    return 0;
}

using BineShaderMods::DrsViewport::HasSkinningMotion;
using BineShaderMods::DrsViewport::ReactiveSource;
using BineShaderMods::DrsViewport::SelectReactiveSource;

static_assert(SelectReactiveSource(true, false, false, false) == ReactiveSource::None);
static_assert(SelectReactiveSource(true, false, true, false) == ReactiveSource::None);
static_assert(SelectReactiveSource(true, false, false, true) == ReactiveSource::Skinning);
static_assert(SelectReactiveSource(true, false, true, true) == ReactiveSource::Skinning);
static_assert(SelectReactiveSource(true, true, true, false) == ReactiveSource::Blend);
static_assert(SelectReactiveSource(false, false, true, false) == ReactiveSource::Legacy);
static_assert(!HasSkinningMotion(false, true, false, 64));
static_assert(!HasSkinningMotion(true, false, false, 64));
static_assert(!HasSkinningMotion(true, true, true, 64));
static_assert(!HasSkinningMotion(true, true, false, 48));
static_assert(HasSkinningMotion(true, true, false, 64));

// === METAPHOR_JITTER_NATIVE_AA_CONTRACT_TESTS ===
int CheckHaltonPhaseLengths() {
    if (Synthesized::JitterPhases(1920, 1920) != 8u) {
        return Fail("Halton phase count for 1.00 Native AA (1920->1920) must be 8");
    }
    if (Synthesized::JitterPhases(960, 1920) != 32u) {
        return Fail("Halton phase count for 0.50 Performance (960->1920) must be 32");
    }
    if (Synthesized::JitterPhases(634, 1920) != 73u) {
        return Fail("Halton phase count for 0.33 Ultra Performance (634->1920) must be 73");
    }
    if (Synthesized::JitterPhases(2560, 1920) != 8u) {
        return Fail("Halton phase count when render >= display must clamp to >= 8");
    }
    return 0;
}

int CheckHonestJitterAndSceneSnapshot() {
    // 1. Suppressed / unapplied 3D jitter must report (0, 0) and BINE_CHANNEL_MISSING,
    //    never fabricating raw Halton coordinates in the contract.
    FrameInterceptInput suppressed{};
    suppressed.valid = true;
    suppressed.is_dispatch = false;
    suppressed.deferred = true;
    suppressed.frame = 12;
    suppressed.has_jitter_frame = true;
    suppressed.jitter_frame = 5;
    suppressed.pass = 2;
    suppressed.passes = 3;
    suppressed.width = 1920;
    suppressed.height = 1080;
    suppressed.swapchain_width = 2560;
    suppressed.swapchain_height = 1080;
    suppressed.has_scene_snapshot = true;
    suppressed.snapshot_render_width = 960;
    suppressed.snapshot_render_height = 540;
    suppressed.snapshot_display_width = 1920;
    suppressed.snapshot_display_height = 1080;
    suppressed.has_applied_jitter = true;
    suppressed.jitter_was_applied = false;
    suppressed.applied_jitter_px[0] = 0.0f;
    suppressed.applied_jitter_px[1] = 0.0f;
    suppressed.applied_prev_jitter_px[0] = 0.0f;
    suppressed.applied_prev_jitter_px[1] = 0.0f;
    suppressed.has_scene_color = true;
    suppressed.scene_color = Image(10, VK_FORMAT_R16G16B16A16_SFLOAT, 960, 540);
    suppressed.has_scene_depth = true;
    suppressed.scene_depth = Image(11, VK_FORMAT_D32_SFLOAT, 960, 540);
    suppressed.colors = {Image(12, VK_FORMAT_R16G16B16A16_SFLOAT, 1920, 1080)};

    const BuiltContract sup_built =
        Build(suppressed, "upscaler", BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER);
    if (sup_built.contract.jitter_px[0] != 0.0f || sup_built.contract.jitter_px[1] != 0.0f ||
        sup_built.contract.prev_jitter_px[0] != 0.0f ||
        sup_built.contract.prev_jitter_px[1] != 0.0f) {
        return Fail("suppressed jitter leaked non-zero jitter_px into contract");
    }
    if (sup_built.contract.jitter_quality != BINE_CHANNEL_MISSING ||
        sup_built.jitter != BINE_CHANNEL_MISSING) {
        return Fail("suppressed jitter must mark jitter_quality as BINE_CHANNEL_MISSING");
    }
    const std::string sup_json =
        ContractJson(sup_built, suppressed, "upscaler", "replace", "upscaler", "executed", true);
    if (sup_json.find("\"jitter_quality\":\"missing\"") == std::string::npos ||
        sup_json.find("\"jitter_px\":") != std::string::npos) {
        return Fail("ContractJson emitted jitter_px despite suppressed jitter");
    }

    // 2. Honest applied jitter + immutable SceneSnapshot extents + preset-switch history reset.
    FrameInterceptInput applied = suppressed;
    // Simulate a live attachment/pass extent mismatch (e.g. preset changed mid-frame to 0.33),
    // while SceneSnapshot stays locked to 960x540 -> 1920x1080.
    applied.width = 634;
    applied.height = 356;
    applied.scene_force_history_reset = true;
    applied.jitter_was_applied = true;
    applied.applied_jitter_px[0] = 0.3125f;
    applied.applied_jitter_px[1] = -0.4375f;
    applied.applied_prev_jitter_px[0] = -0.1875f;
    applied.applied_prev_jitter_px[1] = 0.25f;

    const BuiltContract app_built =
        Build(applied, "upscaler", BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER);
    if (app_built.contract.render_width != 960 || app_built.contract.render_height != 540 ||
        app_built.contract.display_width != 1920 || app_built.contract.display_height != 1080) {
        return Fail("SceneSnapshot extents did not override live mid-frame pass extents");
    }
    if ((app_built.contract.flags & BINE_FRAME_FLAG_CAMERA_CUT) == 0u) {
        return Fail("scene_force_history_reset did not set BINE_FRAME_FLAG_CAMERA_CUT");
    }
    if (std::fabs(app_built.contract.jitter_px[0] - 0.3125f) > 1e-6f ||
        std::fabs(app_built.contract.jitter_px[1] - (-0.4375f)) > 1e-6f ||
        std::fabs(app_built.contract.prev_jitter_px[0] - (-0.1875f)) > 1e-6f ||
        std::fabs(app_built.contract.prev_jitter_px[1] - 0.25f) > 1e-6f) {
        return Fail("honest applied jitter coordinates were altered by Build()");
    }
    if (app_built.contract.jitter_quality != BINE_CHANNEL_ESTIMATED ||
        (app_built.contract.flags & BINE_FRAME_FLAG_JITTER_IN_NDC) != 0u) {
        return Fail("honest applied jitter must be ESTIMATED in pixel space");
    }
    // Frame 32 distinguishes the scene phase periods from both swapchain-width periods.
    struct PillarboxPreset {
        uint32_t width;
        uint32_t height;
        uint32_t phases;
    };
    for (const PillarboxPreset preset : {PillarboxPreset{960, 540, 32},
                                         PillarboxPreset{1286, 724, 17}}) {
        FrameInterceptInput fallback = suppressed;
        fallback.has_applied_jitter = false;
        fallback.jitter_frame = 32;
        fallback.snapshot_render_width = preset.width;
        fallback.snapshot_render_height = preset.height;
        fallback.scene_color = Image(10, VK_FORMAT_R16G16B16A16_SFLOAT, preset.width, preset.height);
        fallback.scene_depth = Image(11, VK_FORMAT_D32_SFLOAT, preset.width, preset.height);
        const BuiltContract built =
            Build(fallback, "upscaler", BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER);
        const uint32_t phases = Synthesized::JitterPhases(preset.width, 1920);
        float cur[2], prev[2];
        Synthesized::JitterPixels(fallback.jitter_frame, phases, cur, prev);
        if (phases != preset.phases || built.contract.display_width != 1920 ||
            built.contract.render_width != preset.width ||
            (built.contract.flags & BINE_FRAME_FLAG_JITTER_IN_NDC) != 0u ||
            built.contract.jitter_px[0] != cur[0] || built.contract.jitter_px[1] != cur[1] ||
            built.contract.prev_jitter_px[0] != prev[0] || built.contract.prev_jitter_px[1] != prev[1]) {
            return Fail("pillarbox phase sequence in contract must use scene width");
        }
    }
    return 0;
}

int CheckExplicitNativeAaContract(bool expect_temporal) {
    if (Synthesized::TemporalBackendConfigured() != expect_temporal) {
        return Fail("TemporalBackendConfigured() mismatch with configured upscaler_backend");
    }
    FrameInterceptInput input{};
    input.valid = true;
    input.is_dispatch = false;
    input.deferred = true;
    input.frame = 20;
    input.pass = 1;
    input.passes = 2;
    input.width = 1920;
    input.height = 1080;
    input.swapchain_width = 2560;
    input.swapchain_height = 1080;
    input.has_scene_snapshot = true;
    input.scene_is_native_aa = expect_temporal;
    input.snapshot_render_width = 1920;
    input.snapshot_render_height = 1080;
    input.snapshot_display_width = 1920;
    input.snapshot_display_height = 1080;
    input.has_applied_jitter = true;
    input.jitter_was_applied = expect_temporal;
    input.applied_jitter_px[0] = expect_temporal ? 0.125f : 0.0f;
    input.applied_jitter_px[1] = expect_temporal ? -0.25f : 0.0f;
    input.applied_prev_jitter_px[0] = expect_temporal ? -0.375f : 0.0f;
    input.applied_prev_jitter_px[1] = expect_temporal ? 0.125f : 0.0f;
    input.has_scene_color = true;
    input.scene_color = Image(20, VK_FORMAT_R16G16B16A16_SFLOAT, 1920, 1080);
    input.has_scene_depth = true;
    input.scene_depth = Image(21, VK_FORMAT_D32_SFLOAT, 1920, 1080);
    input.colors = {Image(22, VK_FORMAT_R16G16B16A16_SFLOAT, 1920, 1080)};

    if (expect_temporal) {
        Synthesized::SetDrsPreUiInsertion(true);
        const bool is_ip = Synthesized::IsInsertionPoint(input);
        Synthesized::SetDrsPreUiInsertion(false);
        if (!is_ip) {
            return Fail("PreUI Native AA 1:1 was not accepted by IsInsertionPoint()");
        }
        const BuiltContract built =
            Build(input, "upscaler", BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER);
        if (built.contract.render_width != 1920 || built.contract.render_height != 1080 ||
            built.contract.display_width != 1920 || built.contract.display_height != 1080) {
            return Fail("Explicit Native AA 1:1 must preserve 1920x1080->1920x1080 scene extents");
        }
        if ((built.contract.flags & BINE_FRAME_FLAG_OUTPUT_REGION) != 0u) {
            return Fail("1920x1080->1920x1080 PreUI Native AA must not set partial OUTPUT_REGION");
        }
        if (built.contract.jitter_quality != BINE_CHANNEL_ESTIMATED ||
            std::fabs(built.contract.jitter_px[0] - 0.125f) > 1e-6f ||
            std::fabs(built.contract.jitter_px[1] - (-0.25f)) > 1e-6f) {
            return Fail("Explicit Native AA 1:1 did not record applied jitter");
        }
    } else {
        const BuiltContract built =
            Build(input, "upscaler", BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER);
        if (built.contract.jitter_quality != BINE_CHANNEL_MISSING) {
            return Fail("Spatial-only 1:1 must keep jitter_quality as BINE_CHANNEL_MISSING");
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "none";
    int result = 0;
    if (std::strcmp(mode, "broken") == 0) {
        result = CheckBrokenMetadata();
    } else if (std::strcmp(mode, "valid") == 0) {
        result = CheckValidMetadata();
    } else if (std::strcmp(mode, "empty") == 0) {
        result = CheckEmptyMetadata();
    } else if (std::strcmp(mode, "garbage") == 0) {
        result = CheckGarbageMetadata();
    } else if (std::strcmp(mode, "hint") == 0) {
        result = CheckHint();
    } else if (std::strcmp(mode, "hooks") == 0) {
        result = CheckUniformHooks();
        if (result == 0) {
            result = CheckCameraReads();
        }
        if (result == 0) {
            result = CheckDescriptorCopies();
        }
        if (result == 0) {
            result = CheckViewProjAndProjOnly();
        }
        if (result == 0) {
            result = CheckD3DYFlipAndReversedZ();
        }
        if (result == 0) {
            result = CheckCameraRankingAndSlotCache();
        }
    } else if (std::strcmp(mode, "pillarbox") == 0) {
        result = CheckSynthesizedPillarbox();
        if (result == 0) {
            result = CheckSynthesizedLetterbox();
        }
    } else if (std::strcmp(mode, "ui_off") == 0) {
        result = CheckInsertionPoint(true);
    } else if (std::strcmp(mode, "ui_on") == 0) {
        result = CheckInsertionPoint(false);
    } else if (std::strcmp(mode, "jitter_native_aa") == 0) {
        result = CheckHaltonPhaseLengths();
        if (result == 0) {
            result = CheckHonestJitterAndSceneSnapshot();
        }
        if (result == 0) {
            result = CheckExplicitNativeAaContract(true);
        }
    } else if (std::strcmp(mode, "native_aa_spatial") == 0) {
        result = CheckExplicitNativeAaContract(false);
    } else {
        result = CheckHaltonPhaseLengths();
        if (result == 0) {
            result = CheckDrawDenoiser();
        }
        if (result == 0) {
            result = CheckComputeDenoiser();
        }
        if (result == 0) {
            result = CheckFormatsAndGbuffer();
        }
        if (result == 0) {
            result = CheckRoleBits();
        }
        if (result == 0) {
            result = CheckBrokenMetadata();
        }
    }
    if (result != 0) {
        return result;
    }
    std::printf("test_frame_contract[%s]: OK\n", mode);
    return 0;
}
