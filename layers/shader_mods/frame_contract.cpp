// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: the frame contract builder (frame_contract.h).

#include "frame_contract.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "shader_json.h"
#include "implicit_profile.h"
#include "shader_roles.h"
#include "synthesized_upscale.h"

namespace BineShaderMods::FramePipeline {

namespace {

using Frames::FrameImage;
using Frames::FrameInterceptInput;

/// Translator metadata (BINE_FRAME_CAMERA_META=file): a small key=value file, one key per line.
/// Only values a translator really knows raise a channel/METADATA quality to EXACT.
struct Meta {
    bool present = false;
    bool dt_set = false;
    bool jitter_set = false;
    bool prev_jitter_set = false;
    bool mv_scale_set = false;
    bool near_set = false;
    bool far_set = false;
    bool pre_exposure_set = false;
    bool matrices = false;
    bool view_set = false;
    bool proj_set = false;
    bool inv_view_proj_set = false;
    bool prev_view_proj_set = false;
    float dt = 0.0f;
    float jitter[2] = {0.0f, 0.0f};
    float prev_jitter[2] = {0.0f, 0.0f};
    float mv_scale[2] = {1.0f, 1.0f};
    float near_plane = 0.0f;
    float far_plane = 0.0f;
    float pre_exposure = 1.0f;
    float view[16] = {0.0f};
    float proj[16] = {0.0f};
    float inv_view_proj[16] = {0.0f};
    float prev_view_proj[16] = {0.0f};
    uint32_t flags = 0;
};

std::string Trim(const std::string& text) {
    size_t begin = 0;
    size_t end = text.size();
    while (begin < end && (text[begin] == ' ' || text[begin] == '\t' || text[begin] == '\r')) {
        ++begin;
    }
    while (end > begin && (text[end - 1] == ' ' || text[end - 1] == '\t' || text[end - 1] == '\r')) {
        --end;
    }
    return text.substr(begin, end - begin);
}

bool ParseFloats(const char* text, float* out, size_t count) {
    // Parse into a local buffer: a half-written matrix must not replace the previous value or a
    // default, and the corresponding *_set flag stays false.
    float parsed[16];
    const char* cursor = text;
    if (count > sizeof(parsed) / sizeof(parsed[0])) {
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        char* end = nullptr;
        const float value = std::strtof(cursor, &end);
        if (end == cursor) {
            return false;
        }
        parsed[i] = value;
        cursor = end;
        while (*cursor == ',' || *cursor == ' ' || *cursor == '\t') {
            ++cursor;
        }
    }
    // A completed parse replaces the old value; a failed one leaves it untouched.
    for (size_t i = 0; i < count; ++i) {
        out[i] = parsed[i];
    }
    return true;
}

void ParseMetaLine(Meta* meta, const std::string& key, const std::string& value) {
    if (key == "dt") {
        meta->dt_set = ParseFloats(value.c_str(), &meta->dt, 1);
    } else if (key == "jitter") {
        meta->jitter_set = ParseFloats(value.c_str(), meta->jitter, 2);
    } else if (key == "prev_jitter") {
        meta->prev_jitter_set = ParseFloats(value.c_str(), meta->prev_jitter, 2);
    } else if (key == "mv_scale") {
        meta->mv_scale_set = ParseFloats(value.c_str(), meta->mv_scale, 2);
    } else if (key == "near") {
        meta->near_set = ParseFloats(value.c_str(), &meta->near_plane, 1);
    } else if (key == "far") {
        meta->far_set = ParseFloats(value.c_str(), &meta->far_plane, 1);
    } else if (key == "pre_exposure") {
        meta->pre_exposure_set = ParseFloats(value.c_str(), &meta->pre_exposure, 1);
    } else if (key == "view") {
        meta->view_set = ParseFloats(value.c_str(), meta->view, 16) || meta->view_set;
    } else if (key == "proj") {
        meta->proj_set = ParseFloats(value.c_str(), meta->proj, 16) || meta->proj_set;
    } else if (key == "inv_view_proj") {
        meta->inv_view_proj_set =
            ParseFloats(value.c_str(), meta->inv_view_proj, 16) || meta->inv_view_proj_set;
    } else if (key == "prev_view_proj") {
        meta->prev_view_proj_set =
            ParseFloats(value.c_str(), meta->prev_view_proj, 16) || meta->prev_view_proj_set;
    } else if (key == "flags") {
        size_t begin = 0;
        while (begin <= value.size()) {
            const size_t comma = value.find(',', begin);
            const std::string flag =
                Trim(value.substr(begin, comma == std::string::npos ? std::string::npos
                                                                     : comma - begin));
            if (flag == "reversed_z") {
                meta->flags |= BINE_FRAME_FLAG_REVERSED_Z;
            } else if (flag == "hdr") {
                meta->flags |= BINE_FRAME_FLAG_HDR;
            } else if (flag == "jitter_ndc") {
                meta->flags |= BINE_FRAME_FLAG_JITTER_IN_NDC;
            } else if (flag == "mv_pixel") {
                meta->flags |= BINE_FRAME_FLAG_MV_IS_PIXEL_SPACE;
            } else if (flag == "mv_3d") {
                meta->flags |= BINE_FRAME_FLAG_MV_IS_3D;
            } else if (flag == "camera_cut") {
                meta->flags |= BINE_FRAME_FLAG_CAMERA_CUT;
            }
            if (comma == std::string::npos) {
                break;
            }
            begin = comma + 1;
        }
    }
}

const Meta& EnvMeta() {
    static const Meta meta = [] {
        Meta result;
        const char* path = ImplicitProfile::Lookup("BINE_FRAME_CAMERA_META", "camera_meta");
        if (path == nullptr || path[0] == '\0') {
            return result;
        }
        std::ifstream file(path);
        if (!file) {
            return result; // a bad path must not masquerade as translator metadata
        }
        std::string line;
        while (std::getline(file, line)) {
            const size_t equals = line.find('=');
            if (equals == std::string::npos) {
                continue;
            }
            ParseMetaLine(&result, Trim(line.substr(0, equals)), Trim(line.substr(equals + 1)));
        }
        result.matrices = result.view_set && result.proj_set && result.inv_view_proj_set &&
                          result.prev_view_proj_set;
        // A readable but empty/garbage file has no translator facts: do not claim the
        // TRANSLATOR_AUGMENTED scenario or exact metadata for it.
        result.present = result.dt_set || result.jitter_set || result.prev_jitter_set ||
                         result.mv_scale_set || result.near_set || result.far_set ||
                         result.pre_exposure_set || result.view_set || result.proj_set ||
                         result.inv_view_proj_set || result.prev_view_proj_set ||
                         result.flags != 0u;
        return result;
    }();
    return meta;
}

void Identity(float matrix[16]) {
    for (uint32_t i = 0; i < 16; ++i) {
        matrix[i] = i % 5 == 0 ? 1.0f : 0.0f;
    }
}

uint32_t FormatChannels(VkFormat format) {
    switch (format) {
    case VK_FORMAT_R8_UNORM:
    case VK_FORMAT_R8_SNORM:
    case VK_FORMAT_R8_UINT:
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_SNORM:
    case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R32_SFLOAT:
        return 1;
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8G8_SNORM:
    case VK_FORMAT_R8G8_UINT:
    case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32_SFLOAT:
        return 2;
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    case VK_FORMAT_R16G16B16A16_UNORM:
    case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
        return 4;
    default:
        return 0;
    }
}

void SetSlot(bine_frame_contract_t* contract, bine_frame_channel_t channel,
             const FrameImage& image, bine_channel_quality_t quality, uint32_t flags) {
    bine_frame_image_slot_t* slot = bine_frame_contract_channel(contract, channel);
    if (slot == nullptr || image.image == VK_NULL_HANDLE || image.view == VK_NULL_HANDLE) {
        return;
    }
    slot->image = image.image;
    slot->view = image.view;
    slot->format = image.format;
    slot->width = image.width;
    slot->height = image.height;
    slot->layout_before = image.layout;
    slot->layout_after = image.layout;
    slot->quality = quality;
    slot->slot_flags = flags;
    if (IsDepthFormat(static_cast<uint32_t>(image.format))) {
        slot->slot_flags |= BINE_FRAME_SLOT_DEPTH;
    }
    if (IsHdrFormat(static_cast<uint32_t>(image.format))) {
        slot->slot_flags |= BINE_FRAME_SLOT_HDR;
    }
}

const FrameImage* FindDepth(const FrameInterceptInput& input) {
    for (const FrameImage& image : input.sampled) {
        if (IsDepthFormat(static_cast<uint32_t>(image.format))) {
            return &image;
        }
    }
    return nullptr;
}

void MapChannels(const FrameInterceptInput& input, const char* role, BuiltContract* built) {
    bine_frame_contract_t& contract = built->contract;
    const bool denoiser = std::strcmp(role, "denoiser") == 0;
    const bool taa = std::strcmp(role, "taa") == 0;
    const bool upscaler = std::strcmp(role, "compute_upscaler") == 0 ||
                          std::strcmp(role, "upscaler") == 0;
    const bool gbuffer = std::strcmp(role, "gbuffer") == 0;
    const bool ui = std::strcmp(role, "ui_2d") == 0;

    // Attachments: what the pass actually writes in this frame.
    if (!input.colors.empty()) {
        if (ui) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_UI_OVERLAY, input.colors[0],
                    BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_WRITE);
            SetSlot(&contract, BINE_FRAME_CHANNEL_OUTPUT_COLOR, input.colors[0],
                    BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_WRITE);
        } else if (gbuffer || input.colors.size() >= 3) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_COLOR_UNRESOLVED, input.colors[0],
                    BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_WRITE);
            if (input.colors.size() >= 2) {
                SetSlot(&contract, BINE_FRAME_CHANNEL_NORMALS_ROUGHNESS, input.colors[1],
                        BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_WRITE);
            }
            if (input.colors.size() >= 4) {
                SetSlot(&contract, BINE_FRAME_CHANNEL_MOTION_VECTORS, input.colors[3],
                        BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_WRITE);
            } else if (input.colors.size() == 3) {
                SetSlot(&contract, BINE_FRAME_CHANNEL_MOTION_VECTORS, input.colors[2],
                        BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_WRITE);
            }
        } else {
            SetSlot(&contract, BINE_FRAME_CHANNEL_OUTPUT_COLOR, input.colors[0],
                    BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_WRITE);
        }
    }
    if (input.has_depth) {
        SetSlot(&contract, BINE_FRAME_CHANNEL_DEPTH, input.depth, BINE_CHANNEL_EXACT,
                BINE_FRAME_SLOT_WRITE);
    }
    const FrameImage* sampled_depth = FindDepth(input);
    if (sampled_depth != nullptr) {
        SetSlot(&contract, BINE_FRAME_CHANNEL_DEPTH, *sampled_depth, BINE_CHANNEL_EXACT,
                BINE_FRAME_SLOT_READ);
    }

    // Descriptor-bound inputs, classified by format width only: the layer cannot see the game's
    // semantic names, so the order of the bindings must carry the convention (depth, normals,
    // auxiliaries, noisy colour, history). Every such slot is still EXACT: the image is the one
    // the pass reads, not an invention.
    std::vector<const FrameImage*> single;
    std::vector<const FrameImage*> dual;
    std::vector<const FrameImage*> quad;
    for (const FrameImage& image : input.sampled) {
        if (IsDepthFormat(static_cast<uint32_t>(image.format))) {
            continue;
        }
        switch (FormatChannels(image.format)) {
        case 1:
            single.push_back(&image);
            break;
        case 2:
            dual.push_back(&image);
            break;
        case 4:
            quad.push_back(&image);
            break;
        default:
            break;
        }
    }

    if (denoiser) {
        if (!quad.empty()) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_NORMALS_ROUGHNESS, *quad[0],
                    BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_READ);
        }
        if (quad.size() > 1) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_NOISY_DIFFUSE, *quad[1], BINE_CHANNEL_EXACT,
                    BINE_FRAME_SLOT_READ);
        }
        if (!dual.empty()) {
            // A denoiser reprojects history with screen-space motion: the only 2-channel input of
            // the pass is the motion vector buffer (the same convention upscalers use).
            SetSlot(&contract, BINE_FRAME_CHANNEL_MOTION_VECTORS, *dual[0], BINE_CHANNEL_EXACT,
                    BINE_FRAME_SLOT_READ);
        }
        if (quad.size() > 2) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_NOISY_SPECULAR, *quad[2], BINE_CHANNEL_EXACT,
                    BINE_FRAME_SLOT_READ);
        }
        if (quad.size() > 3) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_HISTORY_COLOR, *quad[3], BINE_CHANNEL_EXACT,
                    BINE_FRAME_SLOT_READ | BINE_FRAME_SLOT_HISTORY);
        }
        if (!single.empty()) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_SPECULAR_HIT_DISTANCE, *single[0],
                    BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_READ);
        }
        if (single.size() > 1) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_DIFFUSE_HIT_DISTANCE, *single[1],
                    BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_READ);
        }
        if (single.size() > 2) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_PENUMBRA_SHADOW, *single[2], BINE_CHANNEL_EXACT,
                    BINE_FRAME_SLOT_READ);
        }
        if (!input.storage.empty()) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_DENOISED_OUTPUT, input.storage[0],
                    BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_WRITE);
        } else if (!input.colors.empty()) {
            // A fragment denoiser writes its result into the colour attachment.
            SetSlot(&contract, BINE_FRAME_CHANNEL_DENOISED_OUTPUT, input.colors[0],
                    BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_WRITE);
        }
    } else if (taa || upscaler) {
        if (!quad.empty()) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_COLOR_UNRESOLVED, *quad[0], BINE_CHANNEL_EXACT,
                    BINE_FRAME_SLOT_READ);
        }
        if (!dual.empty()) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_MOTION_VECTORS, *dual[0], BINE_CHANNEL_EXACT,
                    BINE_FRAME_SLOT_READ);
        }
        if (quad.size() > 1) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_HISTORY_COLOR, *quad[1], BINE_CHANNEL_EXACT,
                    BINE_FRAME_SLOT_READ | BINE_FRAME_SLOT_HISTORY);
        }
        if (!input.storage.empty()) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_OUTPUT_COLOR, input.storage[0],
                    BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_WRITE);
        }
    } else {
        // Do not replace a colour attachment already recorded above with a sampled texture: the
        // pass writes that target, and a read binding is not the unresolved colour of this pass.
        if (!quad.empty() &&
            !bine_frame_contract_has_channel(&contract, BINE_FRAME_CHANNEL_COLOR_UNRESOLVED)) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_COLOR_UNRESOLVED, *quad[0], BINE_CHANNEL_EXACT,
                    BINE_FRAME_SLOT_READ);
        }
        if (!input.storage.empty()) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_OUTPUT_COLOR, input.storage[0],
                    BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_WRITE);
        }
    }

    // Scenario 4 composite pass: the game samples its scene through a bindless descriptor the
    // layer cannot always resolve, and a deferred graphics composite has no depth attachment.
    // The previous scene pass is an exact observation of the same images, so it fills only the
    // channels the descriptor tracking did not expose.
    if (Synthesized::Active() && upscaler) {
        if (!bine_frame_contract_has_channel(&contract, BINE_FRAME_CHANNEL_COLOR_UNRESOLVED) &&
            input.has_scene_color) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_COLOR_UNRESOLVED, input.scene_color,
                    BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_READ);
        }
        if (!bine_frame_contract_has_channel(&contract, BINE_FRAME_CHANNEL_DEPTH) &&
            input.has_scene_depth) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_DEPTH, input.scene_depth, BINE_CHANNEL_EXACT,
                    BINE_FRAME_SLOT_READ);
        }
        if (!bine_frame_contract_has_channel(&contract, BINE_FRAME_CHANNEL_MOTION_VECTORS) &&
            input.has_scene_motion) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_MOTION_VECTORS, input.scene_motion,
                    BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_READ);
            if (input.scene_motion_is_object_override) {
                contract.flags |= BINE_FRAME_FLAG_MV_OBJECT_OVERRIDE;
            }
        }
        if (!bine_frame_contract_has_channel(&contract,
                                             BINE_FRAME_CHANNEL_TRANSPARENCY_COMPOSE_MASK) &&
            input.has_scene_transparency_compose) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_TRANSPARENCY_COMPOSE_MASK,
                    input.scene_transparency_compose, BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_READ);
        }
        if (!bine_frame_contract_has_channel(&contract, BINE_FRAME_CHANNEL_REACTIVE_MASK) &&
            input.has_scene_reactive) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_REACTIVE_MASK, input.scene_reactive,
                    BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_READ);
        }
        if (!bine_frame_contract_has_channel(&contract, BINE_FRAME_CHANNEL_NORMALS_ROUGHNESS) &&
            input.has_scene_normals && input.scene_normals.image != VK_NULL_HANDLE &&
            input.scene_normals.view != VK_NULL_HANDLE) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_NORMALS_ROUGHNESS, input.scene_normals,
                    BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_READ);
        }
        if (!bine_frame_contract_has_channel(&contract, BINE_FRAME_CHANNEL_OUTPUT_COLOR) &&
            !input.colors.empty()) {
            SetSlot(&contract, BINE_FRAME_CHANNEL_OUTPUT_COLOR, input.colors[0],
                    BINE_CHANNEL_EXACT, BINE_FRAME_SLOT_WRITE);
        }
    }

    // A missing history buffer is the classic case the layer can approximate: start from the
    // current colour (ESTIMATED, not EXACT) instead of leaving temporal accumulation to a
    // plugin that could not run. Only a *read* colour may play history: a written render target
    // of this pass is not the previous frame.
    const bine_frame_image_slot_t* color =
        bine_frame_contract_channel_const(&contract, BINE_FRAME_CHANNEL_COLOR_UNRESOLVED);
    if (!bine_frame_contract_has_channel(&contract, BINE_FRAME_CHANNEL_HISTORY_COLOR) &&
        color != nullptr && (color->slot_flags & BINE_FRAME_SLOT_READ) != 0u) {
        FrameImage image;
        image.image = color->image;
        image.view = color->view;
        image.format = color->format;
        image.width = color->width;
        image.height = color->height;
        image.layout = color->layout_before;
        SetSlot(&contract, BINE_FRAME_CHANNEL_HISTORY_COLOR, image, BINE_CHANNEL_ESTIMATED,
                BINE_FRAME_SLOT_READ | BINE_FRAME_SLOT_HISTORY);
    }
}

void CountChannels(BuiltContract* built) {
    for (uint32_t channel = 0; channel < BINE_FRAME_CHANNEL_IMAGE_COUNT; ++channel) {
        const bine_frame_channel_t value = static_cast<bine_frame_channel_t>(channel);
        const bine_channel_quality_t quality =
            bine_frame_contract_quality(&built->contract, value);
        switch (quality) {
        case BINE_CHANNEL_EXACT:
            ++built->exact;
            break;
        case BINE_CHANNEL_ESTIMATED:
            ++built->estimated;
            break;
        default:
            ++built->missing;
            break;
        }
        if (quality != BINE_CHANNEL_MISSING) {
            built->channels.push_back(ChannelQuality{ChannelName(value), quality});
        }
    }
}

const char* QualityName(bine_channel_quality_t quality) {
    switch (quality) {
    case BINE_CHANNEL_EXACT:
        return "exact";
    case BINE_CHANNEL_ESTIMATED:
        return "estimated";
    default:
        return "missing";
    }
}

} // namespace

bine_frame_scenario_t ScenarioFromEnv() {
    static const bine_frame_scenario_t scenario = [] {
        const char* hint = ImplicitProfile::Lookup("BINE_FRAME_SCENARIO_HINT", "scenario");
        if (hint == nullptr) {
            return BINE_FRAME_SCENARIO_UNKNOWN;
        }
        if (std::strcmp(hint, "translator") == 0 ||
            std::strcmp(hint, "translator_augmented") == 0) {
            return BINE_FRAME_SCENARIO_TRANSLATOR_AUGMENTED;
        }
        if (std::strcmp(hint, "upscaler") == 0 || std::strcmp(hint, "game_upscaler") == 0) {
            return BINE_FRAME_SCENARIO_GAME_UPSCALER;
        }
        if (std::strcmp(hint, "taa") == 0 || std::strcmp(hint, "game_taa") == 0) {
            return BINE_FRAME_SCENARIO_GAME_TAA;
        }
        if (std::strcmp(hint, "synthesized") == 0 ||
            std::strcmp(hint, "synthesized_layer") == 0) {
            return BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER;
        }
        return BINE_FRAME_SCENARIO_UNKNOWN;
    }();
    return scenario;
}

bool TranslatorMetadata() { return EnvMeta().present; }

bine_frame_role_bits_t RoleBit(const std::string& role) {
    if (role == "denoiser") {
        return BINE_FRAME_ROLE_DENOISER;
    }
    if (role == "taa") {
        return BINE_FRAME_ROLE_TAA;
    }
    if (role == "frame_gen") {
        return BINE_FRAME_ROLE_FRAME_GEN;
    }
    if (role == "compute_upscaler" || role == "upscaler") {
        return BINE_FRAME_ROLE_UPSCALER;
    }
    return BINE_FRAME_ROLE_NONE;
}

const char* RoleName(bine_frame_role_bits_t role) {
    switch (role) {
    case BINE_FRAME_ROLE_UPSCALER:
        return "upscaler";
    case BINE_FRAME_ROLE_FRAME_GEN:
        return "frame_gen";
    case BINE_FRAME_ROLE_DENOISER:
        return "denoiser";
    case BINE_FRAME_ROLE_TAA:
        return "taa";
    default:
        return "none";
    }
}

const char* ScenarioName(bine_frame_scenario_t scenario) {
    switch (scenario) {
    case BINE_FRAME_SCENARIO_GAME_UPSCALER:
        return "game_upscaler";
    case BINE_FRAME_SCENARIO_GAME_TAA:
        return "game_taa";
    case BINE_FRAME_SCENARIO_TRANSLATOR_AUGMENTED:
        return "translator_augmented";
    case BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER:
        return "synthesized_layer";
    default:
        return "unknown";
    }
}

const char* ChannelName(bine_frame_channel_t channel) {
    switch (channel) {
    case BINE_FRAME_CHANNEL_COLOR_UNRESOLVED:
        return "color_unresolved";
    case BINE_FRAME_CHANNEL_DEPTH:
        return "depth";
    case BINE_FRAME_CHANNEL_MOTION_VECTORS:
        return "motion_vectors";
    case BINE_FRAME_CHANNEL_EXPOSURE:
        return "exposure";
    case BINE_FRAME_CHANNEL_REACTIVE_MASK:
        return "reactive_mask";
    case BINE_FRAME_CHANNEL_TRANSPARENCY_COMPOSE_MASK:
        return "transparency_compose_mask";
    case BINE_FRAME_CHANNEL_HISTORY_COLOR:
        return "history_color";
    case BINE_FRAME_CHANNEL_OUTPUT_COLOR:
        return "output_color";
    case BINE_FRAME_CHANNEL_HUDLESS_COLOR:
        return "hudless_color";
    case BINE_FRAME_CHANNEL_UI_OVERLAY:
        return "ui_overlay";
    case BINE_FRAME_CHANNEL_OPTICAL_FLOW_HINT:
        return "optical_flow_hint";
    case BINE_FRAME_CHANNEL_FG_OUTPUT:
        return "fg_output";
    case BINE_FRAME_CHANNEL_DIFFUSE_ALBEDO:
        return "diffuse_albedo";
    case BINE_FRAME_CHANNEL_SPECULAR_ALBEDO:
        return "specular_albedo";
    case BINE_FRAME_CHANNEL_NORMALS_ROUGHNESS:
        return "normals_roughness";
    case BINE_FRAME_CHANNEL_NOISY_DIFFUSE:
        return "noisy_diffuse";
    case BINE_FRAME_CHANNEL_NOISY_SPECULAR:
        return "noisy_specular";
    case BINE_FRAME_CHANNEL_SPECULAR_HIT_DISTANCE:
        return "specular_hit_distance";
    case BINE_FRAME_CHANNEL_DIFFUSE_HIT_DISTANCE:
        return "diffuse_hit_distance";
    case BINE_FRAME_CHANNEL_PENUMBRA_SHADOW:
        return "penumbra_shadow";
    case BINE_FRAME_CHANNEL_NOISY_GI:
        return "noisy_gi";
    case BINE_FRAME_CHANNEL_DENOISED_OUTPUT:
        return "denoised_output";
    case BINE_FRAME_CHANNEL_METADATA_JITTER:
        return "metadata_jitter";
    case BINE_FRAME_CHANNEL_METADATA_CAMERA:
        return "metadata_camera";
    default:
        return "unknown";
    }
}

BuiltContract Build(const FrameInterceptInput& input, const char* active_role,
                    bine_frame_scenario_t scenario) {
    BuiltContract built;
    bine_frame_contract_t& contract = built.contract;
    bine_frame_contract_init(&contract);
    const Meta& meta = EnvMeta();

    contract.frame_index = input.frame;
    contract.scenario = scenario;
    contract.active_role = RoleBit(active_role != nullptr ? active_role : "");
    contract.target_pass_index = input.is_dispatch ? input.after_pass : input.pass;
    contract.flags = meta.flags;
    if (!input.is_dispatch && !input.deferred) {
        // evaluate() for a draw runs inside the game's render pass; a plugin must not record
        // dispatch/clear/layout-transition commands there. A deferred graphics composite runs
        // after EndRenderPass(2)/EndRendering in its own secondary command buffer.
        contract.flags |= BINE_FRAME_CONTRACT_IN_RENDER_PASS;
    }
    const bool synthesized = Synthesized::Active();
    Synthesized::Extents extents{};
    if (synthesized && input.has_scene_snapshot && input.snapshot_render_width != 0 &&
        input.snapshot_render_height != 0 && input.snapshot_display_width != 0 &&
        input.snapshot_display_height != 0) {
        extents.render_width = input.snapshot_render_width;
        extents.render_height = input.snapshot_render_height;
        extents.display_width = input.snapshot_display_width;
        extents.display_height = input.snapshot_display_height;
        extents.split = extents.render_width < extents.display_width ||
                        extents.render_height < extents.display_height;
    } else if (synthesized) {
        extents = Synthesized::ResolveExtents(input);
    }
    const bool explicit_native_aa =
        synthesized && input.scene_is_native_aa && extents.render_width != 0 &&
        extents.render_width == extents.display_width &&
        extents.render_height == extents.display_height;
    const bool temporal_target = synthesized && (extents.split || explicit_native_aa);
    if (meta.dt_set) {
        contract.dt_seconds = meta.dt;
    } else if (temporal_target) {
        static std::chrono::steady_clock::time_point s_last_frame_tp{};
        static uint64_t s_last_frame_idx = 0;
        const auto now = std::chrono::steady_clock::now();
        float dt_s = 1.0f / 60.0f;
        if (s_last_frame_idx != 0 && input.frame > s_last_frame_idx) {
            const float elapsed =
                std::chrono::duration<float>(now - s_last_frame_tp).count();
            dt_s = std::clamp(elapsed, 0.0005f, 0.25f);
        }
        if (input.frame != 0 && input.frame != s_last_frame_idx) {
            s_last_frame_idx = input.frame;
            s_last_frame_tp = now;
        }
        contract.dt_seconds = dt_s;
    } else {
        contract.dt_seconds = 1.0f / 60.0f;
    }
    if (temporal_target) {
        // Scenario 4: the pass that reads a low-res colour writes at display size; the contract
        // must name both, not the pass extent twice.
        contract.render_width = extents.render_width;
        contract.render_height = extents.render_height;
        contract.display_width = extents.display_width;
        contract.display_height = extents.display_height;
        contract.flags |= Synthesized::HintFlags();
        // A compute dispatch owns its whole storage target; it has no composite viewport. Only a
        // deferred graphics composite writes into a sub-rectangle of the display target.
        const Synthesized::OutputRegion region =
            input.is_dispatch ? Synthesized::OutputRegion{}
                              : Synthesized::ResolveOutputRegion(input, extents);
        if (region.valid) {
            contract.output_region_x = region.x;
            contract.output_region_y = region.y;
            contract.output_region_width = region.width;
            contract.output_region_height = region.height;
            contract.flags |= BINE_FRAME_FLAG_OUTPUT_REGION;
        }
    } else if (synthesized && extents.render_width != 0 && extents.display_width != 0 &&
               Synthesized::GetScaleMode() == Synthesized::ScaleMode::kDrsViewport) {
        contract.render_width = extents.render_width;
        contract.render_height = extents.render_height;
        contract.display_width = extents.display_width;
        contract.display_height = extents.display_height;
    } else {
        contract.render_width = input.width;
        contract.render_height = input.height;
        contract.display_width = input.swapchain_width != 0 ? input.swapchain_width : input.width;
        contract.display_height =
            input.swapchain_height != 0 ? input.swapchain_height : input.height;
    }
    contract.near_plane = meta.near_set ? meta.near_plane : 0.1f;
    contract.far_plane = meta.far_set ? meta.far_plane : 1000.0f;
    contract.pre_exposure = meta.pre_exposure_set ? meta.pre_exposure : 1.0f;
    contract.jitter_px[0] = meta.jitter_set ? meta.jitter[0] : 0.0f;
    contract.jitter_px[1] = meta.jitter_set ? meta.jitter[1] : 0.0f;
    contract.prev_jitter_px[0] = meta.prev_jitter_set ? meta.prev_jitter[0] : contract.jitter_px[0];
    contract.prev_jitter_px[1] = meta.prev_jitter_set ? meta.prev_jitter[1] : contract.jitter_px[1];
    if (input.duplicate_scene_frame) {
        contract.flags |= BINE_FRAME_FLAG_DUPLICATE_FRAME;
    }
    if (input.scene_force_history_reset) {
        contract.flags |= BINE_FRAME_FLAG_CAMERA_CUT;
    }
    bool injected_jitter = false;
    if (!meta.jitter_set && synthesized) {
        if (input.has_applied_jitter) {
            if (input.jitter_was_applied) {
                injected_jitter = true;
                contract.jitter_px[0] = input.applied_jitter_px[0];
                contract.jitter_px[1] = input.applied_jitter_px[1];
                contract.prev_jitter_px[0] = input.applied_prev_jitter_px[0];
                contract.prev_jitter_px[1] = input.applied_prev_jitter_px[1];
                contract.flags &= ~static_cast<uint32_t>(BINE_FRAME_FLAG_JITTER_IN_NDC);
            } else {
                contract.jitter_px[0] = 0.0f;
                contract.jitter_px[1] = 0.0f;
                contract.prev_jitter_px[0] = 0.0f;
                contract.prev_jitter_px[1] = 0.0f;
            }
        } else if (temporal_target && Synthesized::JitterInjection()) {
            injected_jitter = true;
            const uint32_t jitter_phases =
                Synthesized::JitterPhases(extents.render_width, extents.display_width);
            const uint64_t jitter_idx = input.has_jitter_frame ? input.jitter_frame : input.frame;
            Synthesized::JitterPixels(jitter_idx, jitter_phases, contract.jitter_px,
                                      contract.prev_jitter_px);
            // The layer shifts rendered geometry by +j in framebuffer pixels (both VS push-data
            // jitter and CBV P/VP patch add +2*jx/rw, ±2*jy/rh in NDC). FSR3's jitterOffset is
            // the subpixel offset applied to the rendered image (fSrcUnjitteredPos = p - Jitter()),
            // so report +j directly.
            contract.flags &= ~static_cast<uint32_t>(BINE_FRAME_FLAG_JITTER_IN_NDC);
        }
    }
    contract.mv_scale[0] = meta.mv_scale_set ? meta.mv_scale[0] : 1.0f;
    contract.mv_scale[1] = meta.mv_scale_set ? meta.mv_scale[1] : 1.0f;
    Identity(contract.camera_view);
    Identity(contract.camera_proj);
    Identity(contract.inv_view_proj);
    Identity(contract.prev_view_proj);
    if (meta.view_set) {
        std::memcpy(contract.camera_view, meta.view, sizeof(meta.view));
    }
    if (meta.proj_set) {
        std::memcpy(contract.camera_proj, meta.proj, sizeof(meta.proj));
    }
    if (meta.inv_view_proj_set) {
        std::memcpy(contract.inv_view_proj, meta.inv_view_proj, sizeof(meta.inv_view_proj));
    }
    if (meta.prev_view_proj_set) {
        std::memcpy(contract.prev_view_proj, meta.prev_view_proj,
                    sizeof(meta.prev_view_proj));
    }
    bool synthesized_camera = false;
    if (synthesized && !meta.matrices) {
        const Synthesized::Camera camera = Synthesized::CameraFor(input);
        if (camera.valid) {
            std::memcpy(contract.camera_view, camera.view, sizeof(camera.view));
            std::memcpy(contract.camera_proj, camera.proj, sizeof(camera.proj));
            std::memcpy(contract.inv_view_proj, camera.inv_view_proj,
                        sizeof(camera.inv_view_proj));
            if (input.duplicate_scene_frame && camera.has_current_vp) {
                std::memcpy(contract.prev_view_proj, camera.current_vp,
                            sizeof(camera.current_vp));
            } else {
                std::memcpy(contract.prev_view_proj, camera.prev_view_proj,
                            sizeof(camera.prev_view_proj));
                if (camera.cut) {
                    contract.flags |= BINE_FRAME_FLAG_CAMERA_CUT;
                }
            }
            contract.near_plane = camera.near_plane;
            contract.far_plane = camera.far_plane;
            if (camera.reversed_z) {
                contract.flags |= BINE_FRAME_FLAG_REVERSED_Z;
            }
            synthesized_camera = true;
            built.camera = static_cast<bine_channel_quality_t>(camera.quality);
        }
    }

    for (const FrameImage& image : input.colors) {
        if (IsHdrFormat(static_cast<uint32_t>(image.format))) {
            contract.flags |= BINE_FRAME_FLAG_HDR;
            break;
        }
    }
    for (const FrameImage& image : input.sampled) {
        if (IsHdrFormat(static_cast<uint32_t>(image.format))) {
            contract.flags |= BINE_FRAME_FLAG_HDR;
            break;
        }
    }
    for (const FrameImage& image : input.storage) {
        if (IsHdrFormat(static_cast<uint32_t>(image.format))) {
            contract.flags |= BINE_FRAME_FLAG_HDR;
            break;
        }
    }

    // Without translator metadata jitter/camera are layer estimates (identity matrices, zero
    // jitter). Scenario 4 reports a Halton sequence but cannot modify the game's projection or
    // viewport, so `jitter_mode=viewport` is still a passthrough estimate, and `off` provides no
    // jitter at all (MISSING). Only `BINE_FRAME_CAMERA_META` makes jitter exact; a camera recovered
    // from a bound UBO is an exact observation.
    if (meta.jitter_set) {
        built.jitter = BINE_CHANNEL_EXACT;
    } else if (synthesized && !injected_jitter) {
        // No jitter is reported at all, split or not: MISSING, not an estimate that is not there.
        built.jitter = BINE_CHANNEL_MISSING;
    } else {
        built.jitter = BINE_CHANNEL_ESTIMATED;
    }
    if (!synthesized_camera) {
        if (synthesized && !meta.matrices) {
            // Scenario 4 asked for a camera and no UBO was found: the matrices are identity, so
            // the contract must say MISSING, not blame the game for an estimate that does not exist.
            built.camera = BINE_CHANNEL_MISSING;
        } else {
            built.camera = meta.matrices ? BINE_CHANNEL_EXACT : BINE_CHANNEL_ESTIMATED;
        }
    }
    contract.jitter_quality = built.jitter;
    contract.camera_quality = built.camera;

    MapChannels(input, active_role != nullptr ? active_role : "", &built);
    CountChannels(&built);
    return built;
}

std::string ContractJson(const BuiltContract& built, const FrameInterceptInput& input,
                         const char* active_role, const char* mode, const char* plugin,
                         const char* status, bool replace) {
    std::string out;
    out.reserve(1024);
    out.push_back('{');
    bool first = true;
    AppendJsonKey(out, first, "type");
    AppendJsonString(out, "frame_contract");
    AppendJsonKey(out, first, "frame");
    out += std::to_string(input.frame);
    AppendJsonKey(out, first, "pass");
    out += std::to_string(input.is_dispatch ? input.after_pass : input.pass);
    AppendJsonKey(out, first, "passes");
    out += std::to_string(input.passes);
    AppendJsonKey(out, first, "kind");
    AppendJsonString(out, input.is_dispatch ? "compute" : "graphics");
    AppendJsonKey(out, first, "role");
    AppendJsonString(out, active_role != nullptr ? active_role : "");
    AppendJsonKey(out, first, "active_role");
    out += std::to_string(built.contract.active_role);
    AppendJsonKey(out, first, "roles");
    out.push_back('[');
    bool first_role = true;
    for (const RoleVerdict& role : input.roles) {
        if (!first_role) {
            out.push_back(',');
        }
        first_role = false;
        out.push_back('{');
        bool first_field = true;
        AppendJsonKey(out, first_field, "role");
        AppendJsonString(out, role.role);
        AppendJsonKey(out, first_field, "confidence");
        char number[32];
        std::snprintf(number, sizeof(number), "%.3f", static_cast<double>(role.confidence));
        out += number;
        out.push_back('}');
    }
    out.push_back(']');
    AppendJsonKey(out, first, "scenario");
    AppendJsonString(out, ScenarioName(static_cast<bine_frame_scenario_t>(built.contract.scenario)));
    AppendJsonKey(out, first, "flags");
    out += std::to_string(built.contract.flags);
    AppendJsonKey(out, first, "render_extent");
    out += "[" + std::to_string(built.contract.render_width) + "," +
           std::to_string(built.contract.render_height) + "]";
    AppendJsonKey(out, first, "display_extent");
    out += "[" + std::to_string(built.contract.display_width) + "," +
           std::to_string(built.contract.display_height) + "]";
    AppendJsonKey(out, first, "output_region");
    out += "[" + std::to_string(built.contract.output_region_x) + "," +
           std::to_string(built.contract.output_region_y) + "," +
           std::to_string(built.contract.output_region_width) + "," +
           std::to_string(built.contract.output_region_height) + "]";
    AppendJsonKey(out, first, "mode");
    AppendJsonString(out, mode != nullptr ? mode : "off");
    AppendJsonKey(out, first, "plugin");
    AppendJsonString(out, plugin != nullptr ? plugin : "");
    AppendJsonKey(out, first, "plugin_status");
    AppendJsonString(out, status != nullptr ? status : "off");
    AppendJsonKey(out, first, "replace");
    out += replace ? "true" : "false";
    AppendJsonKey(out, first, "channels");
    out += "{\"exact\":" + std::to_string(built.exact) + ",\"estimated\":" +
           std::to_string(built.estimated) + ",\"missing\":" + std::to_string(built.missing) + "}";
    AppendJsonKey(out, first, "channel_quality");
    out.push_back('{');
    bool first_channel = true;
    for (const ChannelQuality& channel : built.channels) {
        AppendJsonKey(out, first_channel, channel.name != nullptr ? channel.name : "unknown");
        AppendJsonString(out, QualityName(channel.quality));
    }
    out.push_back('}');
    AppendJsonKey(out, first, "jitter_quality");
    AppendJsonString(
        out, QualityName(static_cast<bine_channel_quality_t>(built.contract.jitter_quality)));
    if (built.contract.jitter_quality != BINE_CHANNEL_MISSING) {
        char jbuf[96];
        AppendJsonKey(out, first, "jitter_px");
        std::snprintf(jbuf, sizeof(jbuf), "[%.6f,%.6f]",
                      static_cast<double>(built.contract.jitter_px[0]),
                      static_cast<double>(built.contract.jitter_px[1]));
        out += jbuf;
        AppendJsonKey(out, first, "prev_jitter_px");
        std::snprintf(jbuf, sizeof(jbuf), "[%.6f,%.6f]",
                      static_cast<double>(built.contract.prev_jitter_px[0]),
                      static_cast<double>(built.contract.prev_jitter_px[1]));
        out += jbuf;
    }
    AppendJsonKey(out, first, "camera_quality");
    AppendJsonString(
        out, QualityName(static_cast<bine_channel_quality_t>(built.contract.camera_quality)));
    if (Synthesized::Active()) {
        const Synthesized::ScaleMode sm = Synthesized::GetScaleMode();
        AppendJsonKey(out, first, "scale_mode");
        AppendJsonString(out, Synthesized::ScaleModeName(sm));
        if (sm == Synthesized::ScaleMode::kDrsViewport) {
            const bool post_upscale =
                Synthesized::IsDrsUpscaledInFrame(input.frame, input.device.device);
            const bool pre_ui = Synthesized::IsDrsPreUiInsertion();
            const bool is_split = built.contract.render_width < built.contract.display_width ||
                                  built.contract.render_height < built.contract.display_height;
            AppendJsonKey(out, first, "drs_active");
            out += ((!post_upscale && (is_split || input.scene_is_native_aa)) || pre_ui)
                       ? "true"
                       : "false";
            AppendJsonKey(out, first, "drs_patched_shaders");
            out += std::to_string(Synthesized::DrsPatchedShaders());
            AppendJsonKey(out, first, "drs_passes");
            out += std::to_string(Synthesized::DrsPassesInFrame(input.device.device));
            if (pre_ui) {
                AppendJsonKey(out, first, "drs_insertion");
                AppendJsonString(out, "before_ui_2d");
            }
        }
    }
    out.push_back('}');
    return out;
}

} // namespace BineShaderMods::FramePipeline
