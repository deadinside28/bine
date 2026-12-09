// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// C++20 + C99 live functional test suite for `bine_gpu_upscale_get_api()`.
#define BINE_GPU_UPSCALE_ABI_INCLUDE_VULKAN 1
#include <bine/sdk.h>

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" int test_gpu_upscale_abi_c99_check(void);

int main() {
    const int c99_rc = test_gpu_upscale_abi_c99_check();
    if (c99_rc != 0) {
        std::fprintf(stderr, "test_gpu_upscale_abi_c99_check failed with code %d\n", c99_rc);
        return 1;
    }

    const BineGpuUpscaleApi* api = bine_gpu_upscale_get_api();
    assert(api != nullptr);
    assert(api->struct_size == 1512u);
    assert(api->abi_version == BINE_GPU_UPSCALE_ABI_VERSION);

    // Verify frozen frontend.h Core ABI remains untouched at 232 bytes.
    static_assert(sizeof(BineCoreApi) == 232u, "BineCoreApi must remain frozen at 232 bytes");

    // 1. DLSS / RenderDoc / FfxShaders / FgProfile safe probe without GPU.
    assert(api->dlss_quality_for_scale(1.5f) >= 0);
    (void)api->dlss_is_loaded();
    (void)api->dlss_is_available();
    (void)api->dlss_get_problem();
    (void)api->renderdoc_is_available();
    assert(api->renderdoc_is_capturing() == 0);
    api->ffx_shaders_install();
    (void)api->fg_profile_enabled();

    // 2. V2Camera pose extraction & world camera state roundtrip.
    const float view_3x4[12] = {
        1.0f, 0.0f, 0.0f, -2.0f,
        0.0f, 1.0f, 0.0f, -3.0f,
        0.0f, 0.0f, 1.0f, -5.0f,
    };
    const float proj_4x4[16] = {
        1.2f, 0.0f, 0.0f,  0.0f,
        0.0f, 1.8f, 0.0f,  0.0f,
        0.0f, 0.0f, 0.0f,  0.1f,
        0.0f, 0.0f, 1.0f,  0.0f,
    };
    BineCameraPoseDesc pose{};
    pose.struct_size = sizeof(pose);
    pose.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    assert(api->v2_camera_from_view_and_proj(view_3x4, proj_4x4, &pose) == 1);
    assert(pose.valid == 1);
    assert(pose.translation_known == 1);
    assert(std::fabs(api->v2_camera_max_reprojection_error(&pose, &pose, &pose, &pose, 1920.0f,
                                                           1080.0f)) < 1e-4f);

    api->v2_camera_clear_world();
    float wpos[3]{}, wfwd[3]{};
    assert(api->v2_camera_get_world(wpos, wfwd) == 0);
    const float in_pos[3] = {10.0f, 20.0f, 30.0f};
    const float in_fwd[3] = {0.0f, 0.0f, -1.0f};
    api->v2_camera_set_world(in_pos, in_fwd);
    assert(api->v2_camera_get_world(wpos, wfwd) == 1);
    assert(wpos[0] == 10.0f && wpos[1] == 20.0f && wpos[2] == 30.0f);
    assert(wfwd[2] == -1.0f);

    // 3. BineCap serialize -> read_header -> deserialize roundtrip via C99 ABI.
    const uint32_t gcn_code[4] = {0xBEEB03FFu, 0xBF810000u, 0x7E000280u, 0xBF810000u};
    const uint32_t user_data[2] = {0x12345678u, 0x9ABCDEF0u};
    const uint8_t const_bytes[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    BineCapDescriptorDesc cap_desc{};
    cap_desc.kind = 0; // Buffer
    cap_desc.dword_count = 4;
    cap_desc.reg = 4;
    cap_desc.dwords[0] = 0x1111u;
    cap_desc.dwords[1] = 0x2222u;

    BineCapConstSliceDesc cap_slice{};
    cap_slice.slot = 1;
    cap_slice.offset = 32;
    cap_slice.bytes = const_bytes;
    cap_slice.byte_count = sizeof(const_bytes);

    BineCapRecordDesc rec{};
    rec.struct_size = sizeof(rec);
    rec.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    rec.hash = 0xCAFEBABE12345678ull;
    rec.stage = 2; // Compute
    rec.subgroup_size = 64;
    rec.user_data_mask = 0x3u;
    rec.code_dword_count = 4;
    rec.code_dwords = gcn_code;
    rec.user_data_count = 2;
    rec.user_data_dwords = user_data;
    rec.descriptor_count = 1;
    rec.descriptors = &cap_desc;
    rec.constant_slice_count = 1;
    rec.constant_slices = &cap_slice;

    uint8_t* cap_bytes = nullptr;
    uint64_t cap_size = 0;
    char err[256]{};
    assert(api->binecap_serialize(&rec, 1, &cap_bytes, &cap_size, err, sizeof(err)) == 1);
    assert(cap_bytes != nullptr && cap_size > 40);

    BineCapHeaderDesc cap_hdr{};
    cap_hdr.struct_size = sizeof(cap_hdr);
    cap_hdr.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    assert(api->binecap_read_header(cap_bytes, cap_size, &cap_hdr, err, sizeof(err)) == 1);
    assert(cap_hdr.record_count == 1u);

    BineCapDecodedHandle dec_cap =
        api->binecap_deserialize(cap_bytes, cap_size, err, sizeof(err));
    assert(dec_cap != nullptr);
    assert(api->binecap_decoded_count(dec_cap) == 1u);
    BineCapRecordDesc out_rec{};
    out_rec.struct_size = sizeof(out_rec);
    out_rec.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    assert(api->binecap_decoded_get_record(dec_cap, 0, &out_rec) == 1);
    assert(out_rec.hash == rec.hash);
    assert(out_rec.code_dword_count == 4u && out_rec.code_dwords[0] == gcn_code[0]);
    assert(out_rec.constant_slice_count == 1u && out_rec.constant_slices[0].byte_count == 16u);
    api->binecap_decoded_destroy(dec_cap);
    api->capture_free_buffer(cap_bytes);

    // 4. BineTrace serialize -> deserialize roundtrip via C99 ABI.
    BineTraceSwitchDesc sw{"BB_UPSCALER", "fsr4"};
    BineTraceEnvDesc env{};
    env.struct_size = sizeof(env);
    env.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    env.vendor_id = 0x1002u;
    env.device_id = 0x747Eu;
    env.driver_version = 1u;
    env.switch_count = 1u;
    env.gpu_name = "AMD Radeon RX 7800 XT";
    env.bine_version = "0.8.0-pre";
    env.git_hash = "ebf4a707";
    env.switches = &sw;

    BineTraceFrameDesc fr{};
    fr.struct_size = sizeof(fr);
    fr.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    fr.frame_number = 42u;
    fr.fps_x100 = 12000u;
    fr.draws = 900u;
    fr.v2_draws = 900u;

    const uint8_t ref_px[16] = {255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255};
    BineTraceRefImageDesc ref_im{};
    ref_im.struct_size = sizeof(ref_im);
    ref_im.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    ref_im.name = "tile0";
    ref_im.width = 2u;
    ref_im.height = 2u;
    ref_im.format = 0u;
    ref_im.pixel_hash = api->btrace_pixel_hash(ref_px, sizeof(ref_px));
    ref_im.pixels = ref_px;
    ref_im.pixel_byte_count = sizeof(ref_px);

    BineTraceFileDesc tf{};
    tf.struct_size = sizeof(tf);
    tf.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    tf.environment = &env;
    tf.frame = &fr;
    tf.shader_record_count = 1u;
    tf.shader_records = &rec;
    tf.image_count = 1u;
    tf.images = &ref_im;

    uint8_t* tr_bytes = nullptr;
    uint64_t tr_size = 0;
    assert(api->btrace_serialize(&tf, &tr_bytes, &tr_size, err, sizeof(err)) == 1);
    assert(tr_bytes != nullptr && tr_size > 48);

    BineTraceDecodedHandle dec_tr = api->btrace_deserialize(tr_bytes, tr_size, err, sizeof(err));
    assert(dec_tr != nullptr);
    BineTraceFileDesc out_tf{};
    out_tf.struct_size = sizeof(out_tf);
    out_tf.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    assert(api->btrace_decoded_get_view(dec_tr, &out_tf) == 1);
    assert(out_tf.environment != nullptr && out_tf.environment->vendor_id == 0x1002u);
    assert(out_tf.frame != nullptr && out_tf.frame->frame_number == 42u);
    assert(out_tf.shader_record_count == 1u);
    assert(out_tf.image_count == 1u && out_tf.images[0].width == 2u);
    api->btrace_decoded_destroy(dec_tr);
    api->capture_free_buffer(tr_bytes);

    std::printf("test_gpu_upscale_abi: ALL C99 & C++20 ABI checks passed\n");
    return 0;
}
