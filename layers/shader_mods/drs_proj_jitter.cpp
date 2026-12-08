// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT

#include "drs_proj_jitter.h"
#include "drs_perf_flags.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "drs_heap.h"
#include "drs_profile.h"
#include "layer_state.h"
#include "synthesized_upscale.h"

namespace BineShaderMods::DrsProjJitter {
namespace {

constexpr size_t kMaxSliceScanBytes = 4096;

struct PipeBindingKey {
    uint64_t pipeline = 0;
    uint32_t set = 0;
    uint32_t binding = 0;

    bool operator==(const PipeBindingKey& o) const {
        return pipeline == o.pipeline && set == o.set && binding == o.binding;
    }
};

struct PipeBindingKeyHash {
    size_t operator()(const PipeBindingKey& k) const noexcept {
        size_t h = std::hash<uint64_t>{}(k.pipeline);
        h ^= std::hash<uint32_t>{}(k.set) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(k.binding) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

enum class SlotKind : uint8_t {
    kViewProj = 0,
    kProj = 1,
    kInvProj = 2,
    kView = 3,
};

struct MatrixSlot {
    uint32_t byte_offset = 0;
    SlotKind kind = SlotKind::kViewProj;
    bool transposed = false;
};

struct CachedBindingLayout {
    bool scanned = false;
    std::vector<MatrixSlot> slots;
};

/// What the layer last wrote into one matrix slot. A constant buffer the game does not re-upload
/// (static camera) keeps the layer's previous write; the patch must start from the original then,
/// or the jitter accumulates frame after frame.
struct SavedSlot {
    float original[16];
    float written[16];
};

struct DeviceCache {
    std::mutex mutex;
    std::unordered_map<PipeBindingKey, CachedBindingLayout, PipeBindingKeyHash> layouts;
    std::unordered_map<uint64_t, SavedSlot> saved;
    std::unordered_map<uint64_t, ObjectMvLayout> obj_mv_layouts;
    std::unordered_map<uint64_t, uint32_t> obj_mv_probe_counts;
    std::mutex scratch_mutex;
    std::vector<uint8_t> sc_resolve;
    std::vector<size_t> sc_heap_indices;
    std::vector<DrsHeap::HeapUboDescriptorQuery> sc_heap_queries;
    std::vector<size_t> sc_push_indices;
    std::vector<uint64_t> sc_push_addrs;
    std::vector<DrsHeap::ResolvedWritableHeapUbo> sc_resolved;
    std::vector<DrsHeap::ResolvedWritableHeapUbo> sc_heap_res;
    std::vector<DrsHeap::ResolvedWritableHeapUbo> sc_push_res;
};

uint64_t SavedSlotKey(VkBuffer buffer, VkDeviceSize offset, uint32_t byte_offset) {
    return (reinterpret_cast<uint64_t>(buffer) * 0x9E3779B97F4A7C15ull) ^
           (static_cast<uint64_t>(offset) + byte_offset);
}

/// Returns the unpatched matrix: the game's current data, or the saved original when the slot
/// still holds exactly what the layer wrote last time.
void OriginalOf(DeviceCache& cache, uint64_t key, float m[16]) {
    const auto it = cache.saved.find(key);
    if (it != cache.saved.end() && std::memcmp(it->second.written, m, 64) == 0) {
        std::memcpy(m, it->second.original, 64);
    }
}

void RememberWrite(DeviceCache& cache, uint64_t key, const float original[16],
                   const float written[16]) {
    if (cache.saved.size() > 4096) {
        cache.saved.clear();
    }
    SavedSlot& s = cache.saved[key];
    std::memcpy(s.original, original, 64);
    std::memcpy(s.written, written, 64);
}

std::mutex g_devices_mutex;
std::unordered_map<VkDevice, std::unique_ptr<DeviceCache>> g_devices;

DeviceCache* CacheFor(VkDevice device, bool create_if_missing) {
    if (device == VK_NULL_HANDLE) {
        return nullptr;
    }
    std::scoped_lock guard{g_devices_mutex};
    const auto it = g_devices.find(device);
    if (it != g_devices.end()) {
        return it->second.get();
    }
    if (!create_if_missing) {
        return nullptr;
    }
    auto dc = std::make_unique<DeviceCache>();
    DeviceCache* ptr = dc.get();
    g_devices.emplace(device, std::move(dc));
    return ptr;
}

void Transpose4x4(const float in[16], float out[16]) {
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            out[c * 4 + r] = in[r * 4 + c];
        }
    }
}

void Multiply4x4(const float a[16], const float b[16], float out[16]) {
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += a[k * 4 + r] * b[c * 4 + k];
            }
            out[c * 4 + r] = sum;
        }
    }
}

bool IsFinitePlausible(const float m[16]) {
    float max_abs = 0.0f;
    for (int i = 0; i < 16; ++i) {
        if (!std::isfinite(m[i])) {
            return false;
        }
        max_abs = std::max(max_abs, std::fabs(m[i]));
    }
    return max_abs > 1e-6f && max_abs < 1e7f;
}

bool IsIdentity4x4(const float m[16]) {
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            const float expected = (c == r) ? 1.0f : 0.0f;
            if (std::fabs(m[c * 4 + r] - expected) > 1e-5f) {
                return false;
            }
        }
    }
    return true;
}

bool IsApproxInverse(const float a[16], const float b[16]) {
    float prod[16];
    Multiply4x4(a, b, prod);
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            const float expected = (c == r) ? 1.0f : 0.0f;
            if (!std::isfinite(prod[c * 4 + r]) ||
                std::fabs(prod[c * 4 + r] - expected) > 1e-2f) {
                return false;
            }
        }
    }
    return true;
}

bool LooksProjection(const float m[16]) {
    if (std::fabs(m[15]) > 0.01f) {
        return false;
    }
    if (std::fabs(std::fabs(m[11]) - 1.0f) > 0.01f) {
        return false;
    }
    if (std::fabs(m[10]) < 1e-6f && std::fabs(m[14]) < 1e-6f) {
        return false;
    }
    if (std::fabs(m[0]) < 1e-6f || std::fabs(m[5]) < 1e-6f) {
        return false;
    }
    if (std::fabs(m[3]) > 0.1f || std::fabs(m[7]) > 0.1f) {
        return false;
    }
    if (std::fabs(m[12]) > 0.5f || std::fabs(m[13]) > 0.5f) {
        return false;
    }
    return true;
}

bool LooksView(const float m[16]) {
    if (std::fabs(m[3]) > 1e-3f || std::fabs(m[7]) > 1e-3f || std::fabs(m[11]) > 1e-3f ||
        std::fabs(m[15] - 1.0f) > 1e-3f) {
        return false;
    }
    const float columns[3] = {m[0] * m[0] + m[1] * m[1] + m[2] * m[2],
                              m[4] * m[4] + m[5] * m[5] + m[6] * m[6],
                              m[8] * m[8] + m[9] * m[9] + m[10] * m[10]};
    for (const float length : columns) {
        if (std::fabs(length - 1.0f) > 0.05f) {
            return false;
        }
    }
    const float dot01 = m[0] * m[4] + m[1] * m[5] + m[2] * m[6];
    const float dot02 = m[0] * m[8] + m[1] * m[9] + m[2] * m[10];
    const float dot12 = m[4] * m[8] + m[5] * m[9] + m[6] * m[10];
    return std::fabs(dot01) < 0.05f && std::fabs(dot02) < 0.05f && std::fabs(dot12) < 0.05f;
}

bool LooksViewProj(const float m[16]) {
    const float r3_len2 = m[3] * m[3] + m[7] * m[7] + m[11] * m[11];
    if (std::fabs(r3_len2 - 1.0f) > 0.05f) {
        return false;
    }
    const float r0_len2 = m[0] * m[0] + m[4] * m[4] + m[8] * m[8];
    const float r1_len2 = m[1] * m[1] + m[5] * m[5] + m[9] * m[9];
    const float r2_len2 = m[2] * m[2] + m[6] * m[6] + m[10] * m[10];
    if (r0_len2 < 1e-6f || r1_len2 < 1e-6f ||
        (r2_len2 < 1e-6f && std::fabs(m[14]) < 1e-6f)) {
        return false;
    }
    const float r0_len = std::sqrt(r0_len2);
    const float r1_len = std::sqrt(r1_len2);
    const float aspect_ratio = r0_len / r1_len;
    if (aspect_ratio < 0.2f || aspect_ratio > 5.0f) {
        return false;
    }
    const float r3_len = std::sqrt(r3_len2);
    const float dot01 = (m[0] * m[1] + m[4] * m[5] + m[8] * m[9]) / (r0_len * r1_len);
    const float dot03 = (m[0] * m[3] + m[4] * m[7] + m[8] * m[11]) / (r0_len * r3_len);
    const float dot13 = (m[1] * m[3] + m[5] * m[7] + m[9] * m[11]) / (r1_len * r3_len);
    return std::fabs(dot01) <= 0.1f && std::fabs(dot03) <= 0.15f && std::fabs(dot13) <= 0.15f;
}

bool RangeOverlapsClaimed(uint32_t off, const std::vector<uint32_t>& claimed) {
    for (const uint32_t c : claimed) {
        if (off < c + 64u && c < off + 64u) {
            return true;
        }
    }
    return false;
}

bool ScanSliceForPerspectiveMatrices(const uint8_t* data, size_t bytes,
                                     std::vector<MatrixSlot>* out_slots, bool* out_has_nonzero) {
    out_slots->clear();
    *out_has_nonzero = false;
    const size_t scan_bytes = std::min(bytes, kMaxSliceScanBytes);
    if (scan_bytes < 64) {
        return false;
    }

    for (size_t off = 0; off + 4 <= scan_bytes; off += 4) {
        float v = 0.0f;
        std::memcpy(&v, data + off, sizeof(float));
        if (std::isfinite(v) && std::fabs(v) > 1e-6f) {
            *out_has_nonzero = true;
            break;
        }
    }
    if (!*out_has_nonzero) {
        return false;
    }

    std::vector<uint32_t> claimed;
    struct FoundProj {
        uint32_t off = 0;
        std::array<float, 16> cm{};
    };
    std::vector<FoundProj> projs;

    // Pass 1: P (highest specificity; prevents overlapping 16-byte-shifted VP artefacts).
    for (size_t off = 0; off + 64 <= scan_bytes; off += 16) {
        float raw[16];
        std::memcpy(raw, data + off, 64);
        if (!IsFinitePlausible(raw)) {
            continue;
        }
        float row[16];
        Transpose4x4(raw, row);
        bool is_inv_of_found = false;
        for (const FoundProj& fp : projs) {
            if (IsApproxInverse(row, fp.cm.data()) || IsApproxInverse(raw, fp.cm.data())) {
                is_inv_of_found = true;
                break;
            }
        }
        if (is_inv_of_found) {
            continue;
        }
        if (LooksProjection(row)) {
            const uint32_t uoff = static_cast<uint32_t>(off);
            claimed.push_back(uoff);
            out_slots->push_back(MatrixSlot{uoff, SlotKind::kProj, true});
            FoundProj fp;
            fp.off = uoff;
            std::memcpy(fp.cm.data(), row, 64);
            projs.push_back(fp);
        } else if (LooksProjection(raw)) {
            const uint32_t uoff = static_cast<uint32_t>(off);
            claimed.push_back(uoff);
            out_slots->push_back(MatrixSlot{uoff, SlotKind::kProj, false});
            FoundProj fp;
            fp.off = uoff;
            std::memcpy(fp.cm.data(), raw, 64);
            projs.push_back(fp);
        }
    }

    // Pass 2: V (non-identity orthonormal view; prevents overlapping VP across adjacent V matrices).
    for (size_t off = 0; off + 64 <= scan_bytes; off += 16) {
        const uint32_t uoff = static_cast<uint32_t>(off);
        if (RangeOverlapsClaimed(uoff, claimed)) {
            continue;
        }
        float raw[16];
        std::memcpy(raw, data + off, 64);
        if (!IsFinitePlausible(raw)) {
            continue;
        }
        float row[16];
        Transpose4x4(raw, row);
        if (LooksView(row) && !IsIdentity4x4(row)) {
            claimed.push_back(uoff);
            out_slots->push_back(MatrixSlot{uoff, SlotKind::kView, true});
        } else if (LooksView(raw) && !IsIdentity4x4(raw)) {
            claimed.push_back(uoff);
            out_slots->push_back(MatrixSlot{uoff, SlotKind::kView, false});
        }
    }

    // Pass 3: invP (inverse of any P in this slice; must not be patched as VP).
    if (!projs.empty()) {
        for (size_t off = 0; off + 64 <= scan_bytes; off += 16) {
            const uint32_t uoff = static_cast<uint32_t>(off);
            if (RangeOverlapsClaimed(uoff, claimed)) {
                continue;
            }
            float raw[16];
            std::memcpy(raw, data + off, 64);
            if (!IsFinitePlausible(raw)) {
                continue;
            }
            float row[16];
            Transpose4x4(raw, row);
            bool is_inv = false;
            bool inv_transposed = false;
            for (const FoundProj& fp : projs) {
                if (IsApproxInverse(row, fp.cm.data())) {
                    is_inv = true;
                    inv_transposed = true;
                    break;
                }
                if (IsApproxInverse(raw, fp.cm.data())) {
                    is_inv = true;
                    inv_transposed = false;
                    break;
                }
            }
            if (is_inv) {
                claimed.push_back(uoff);
                out_slots->push_back(MatrixSlot{uoff, SlotKind::kInvProj, inv_transposed});
            }
        }
    }

    // Pass 4: VP (ViewProj / World*ViewProj, current and previous-frame copies).
    for (size_t off = 0; off + 64 <= scan_bytes; off += 16) {
        const uint32_t uoff = static_cast<uint32_t>(off);
        if (RangeOverlapsClaimed(uoff, claimed)) {
            continue;
        }
        float raw[16];
        std::memcpy(raw, data + off, 64);
        if (!IsFinitePlausible(raw)) {
            continue;
        }
        float row[16];
        Transpose4x4(raw, row);
        if (LooksViewProj(row)) {
            claimed.push_back(uoff);
            out_slots->push_back(MatrixSlot{uoff, SlotKind::kViewProj, true});
        } else if (LooksViewProj(raw)) {
            claimed.push_back(uoff);
            out_slots->push_back(MatrixSlot{uoff, SlotKind::kViewProj, false});
        }
    }

    return true;
}

bool RevalidatePerspectiveSlot(const float m[16], bool is_proj) {
    if (!std::isfinite(m[0]) || !std::isfinite(m[1]) || !std::isfinite(m[3]) ||
        !std::isfinite(m[4]) || !std::isfinite(m[5]) || !std::isfinite(m[7]) ||
        !std::isfinite(m[11]) || !std::isfinite(m[15])) {
        return false;
    }
    if (is_proj) {
        return std::fabs(m[3]) <= 0.1f && std::fabs(m[7]) <= 0.1f &&
               std::fabs(std::fabs(m[11]) - 1.0f) <= 0.05f && std::fabs(m[15]) <= 0.05f &&
               std::fabs(m[0]) > 1e-6f && std::fabs(m[5]) > 1e-6f;
    }
    const float r3_len2 = m[3] * m[3] + m[7] * m[7] + m[11] * m[11];
    return r3_len2 >= 0.5f && r3_len2 <= 1.5f;
}

bool HasNonZeroTranslation(const float m[16]) {
    return std::fabs(m[12]) + std::fabs(m[13]) + std::fabs(m[14]) > 1e-3f;
}

bool RefMatchesCameraKey(const DrawUboRef& ref, const SharedCameraKey& key) {
    return key.valid && reinterpret_cast<uint64_t>(ref.pipeline) == key.pipeline &&
           ref.set == key.set && ref.binding == key.binding;
}

void ExtractSharedCameraSnapshot(DeviceCache& cache, const DrawUboRef& ref,
                                 const DrsHeap::ResolvedWritableHeapUbo& ubo,
                                 const std::vector<MatrixSlot>& slots, VkDeviceSize avail_bytes,
                                 SharedCameraSnapshot* out) {
    if (out == nullptr || out->valid) {
        return;
    }
    bool has_proj = false;
    bool has_view = false;
    bool has_vp = false;
    bool has_vp_trans = false;
    uint32_t view_off = 0;
    uint32_t vp_off = 0;
    float proj[16] = {};
    float view[16] = {};
    float vp[16] = {};
    for (const MatrixSlot& slot : slots) {
        if (static_cast<VkDeviceSize>(slot.byte_offset) + 64 > avail_bytes ||
            slot.kind == SlotKind::kInvProj) {
            continue;
        }
        alignas(16) float local_m[16];
        std::memcpy(local_m, ubo.mapped_ptr + slot.byte_offset, 64);
        const uint64_t saved_key = SavedSlotKey(ubo.buffer, ubo.offset, slot.byte_offset);
        OriginalOf(cache, saved_key, local_m);
        alignas(16) float trans_m[16];
        Transpose4x4(local_m, trans_m);
        if (slot.kind == SlotKind::kProj && !has_proj) {
            if (LooksProjection(local_m)) {
                std::memcpy(proj, local_m, 64);
                has_proj = true;
            } else if (LooksProjection(trans_m)) {
                std::memcpy(proj, trans_m, 64);
                has_proj = true;
            }
        } else if (slot.kind == SlotKind::kView && !has_view) {
            if (LooksView(local_m) && !IsIdentity4x4(local_m)) {
                std::memcpy(view, local_m, 64);
                view_off = slot.byte_offset;
                has_view = true;
            } else if (LooksView(trans_m) && !IsIdentity4x4(trans_m)) {
                std::memcpy(view, trans_m, 64);
                view_off = slot.byte_offset;
                has_view = true;
            }
        } else if (slot.kind == SlotKind::kViewProj && !has_vp_trans) {
            const float* matched = nullptr;
            if (LooksViewProj(local_m)) {
                matched = local_m;
            } else if (LooksViewProj(trans_m)) {
                matched = trans_m;
            }
            if (matched != nullptr) {
                const bool has_trans = HasNonZeroTranslation(matched);
                if (!has_vp || has_trans) {
                    std::memcpy(vp, matched, 64);
                    vp_off = slot.byte_offset;
                    has_vp = true;
                    has_vp_trans = has_trans;
                }
            }
        }
    }
    if (!has_proj || (!has_view && !has_vp)) {
        return;
    }
    if (has_view) {
        Multiply4x4(proj, view, vp);
    }
    out->valid = true;
    out->has_view = has_view;
    out->has_proj = true;
    out->pipeline = reinterpret_cast<uint64_t>(ref.pipeline);
    out->set = ref.set;
    out->binding = ref.binding;
    out->buffer = reinterpret_cast<uint64_t>(ubo.buffer);
    out->offset = static_cast<uint64_t>(ubo.offset) + (has_view ? view_off : vp_off);
    std::memcpy(out->proj, proj, 64);
    if (has_view) {
        std::memcpy(out->view, view, 64);
    }
    std::memcpy(out->vp, vp, 64);
}

} // namespace

CameraProbeHint MakeCameraProbeHint(const FramePatchState& state, uint64_t frame) {
    CameraProbeHint hint;
    hint.key = state.camera_key;
    hint.key_fresh = state.camera_key.valid && state.camera_frame != 0 &&
                     state.camera_frame + 1 >= frame;
    hint.found_this_frame = state.camera_found && state.frame == frame;
    return hint;
}

void SubmitAndPatch(VkDevice device, uint64_t frame, const std::vector<DrawUboRef>& refs,
                    bool cmd_y_flipped, FramePatchState* frame_state,
                    bool shared_camera_only, bool apply_patch,
                    SharedCameraSnapshot* out_shared_cam,
                    std::vector<ObjMvStateUpdate>* out_obj_mv_updates) {
    if (device == VK_NULL_HANDLE || refs.empty() || frame_state == nullptr ||
        DrsProfile::ForceOff() || (!apply_patch && out_shared_cam == nullptr)) {
        return;
    }
    if (apply_patch && !FramePipeline::Synthesized::ProjectionJitterInjection()) {
        apply_patch = false;
        if (out_shared_cam == nullptr) {
            return;
        }
    }
    DeviceCache* cache = CacheFor(device, true);
    if (cache == nullptr) {
        return;
    }

    if (frame_state->frame != frame) {
        frame_state->frame = frame;
        frame_state->patched_slices.clear();
        frame_state->camera_probes = 0;
        frame_state->camera_found = false;
        // A key that produced no camera for a whole frame is stale (the game moved the camera CBV):
        // drop it so this frame falls back to a bounded broad scan instead of matching old
        // references forever.
        if (frame_state->camera_key.valid && frame_state->camera_frame != 0 &&
            frame_state->camera_frame + 1 < frame) {
            frame_state->camera_key = SharedCameraKey{};
        }
    }

    const bool camera_probe = shared_camera_only && out_shared_cam != nullptr;
    // Camera-only modes: nothing else needs these references, so once the shared camera is known
    // for this frame later command buffers must not read any heap descriptor.
    if (camera_probe && !apply_patch && frame_state->camera_found) {
        return;
    }
    if (camera_probe && !apply_patch && !frame_state->camera_key.valid &&
        frame_state->camera_probes >= kMaxCameraProbeRefs) {
        return;
    }

    // Which references are worth resolving. Camera-only modes need one camera slice per frame;
    // patching modes must keep covering every slice they patch, so the first frame of projection
    // jitter (no key yet) still resolves everything.
    std::unique_lock<std::mutex> sc_guard(cache->scratch_mutex, std::try_to_lock);
    const bool use_cache_sc = DrsPerf::PipeFast() && sc_guard.owns_lock();
    std::vector<uint8_t> loc_resolve;
    std::vector<size_t> loc_heap_indices;
    std::vector<DrsHeap::HeapUboDescriptorQuery> loc_heap_queries;
    std::vector<size_t> loc_push_indices;
    std::vector<uint64_t> loc_push_addrs;
    std::vector<DrsHeap::ResolvedWritableHeapUbo> loc_resolved;
    std::vector<DrsHeap::ResolvedWritableHeapUbo> loc_heap_res;
    std::vector<DrsHeap::ResolvedWritableHeapUbo> loc_push_res;
    auto& resolve = use_cache_sc ? cache->sc_resolve : loc_resolve;
    resolve.clear();
    if (camera_probe) {
        bool key_matched = false;
        resolve.assign(refs.size(), 0);
        if (frame_state->camera_key.valid) {
            for (size_t i = 0; i < refs.size(); ++i) {
                if (RefMatchesCameraKey(refs[i], frame_state->camera_key)) {
                    resolve[i] = 1;
                    key_matched = true;
                }
            }
        }
        if (key_matched) {
            if (!apply_patch) {
                uint32_t left = kMaxCameraProbeRefs > frame_state->camera_probes
                                    ? kMaxCameraProbeRefs - frame_state->camera_probes
                                    : 0;
                for (size_t i = 0; i < refs.size(); ++i) {
                    if (resolve[i] == 0) {
                        continue;
                    }
                    if (left == 0) {
                        resolve[i] = 0;
                        continue;
                    }
                    --left;
                    ++frame_state->camera_probes;
                }
            }
        } else if (apply_patch) {
            std::fill(resolve.begin(), resolve.end(), 1);
        } else {
            uint32_t left = kMaxCameraProbeRefs > frame_state->camera_probes
                                ? kMaxCameraProbeRefs - frame_state->camera_probes
                                : 0;
            for (size_t i = 0; i < refs.size() && left > 0; ++i) {
                resolve[i] = 1;
                --left;
                ++frame_state->camera_probes;
            }
        }
    }

    auto& heap_indices = use_cache_sc ? cache->sc_heap_indices : loc_heap_indices;
    auto& heap_queries = use_cache_sc ? cache->sc_heap_queries : loc_heap_queries;
    auto& push_indices = use_cache_sc ? cache->sc_push_indices : loc_push_indices;
    auto& push_addrs = use_cache_sc ? cache->sc_push_addrs : loc_push_addrs;
    heap_indices.clear();
    heap_queries.clear();
    push_indices.clear();
    push_addrs.clear();

    for (size_t i = 0; i < refs.size(); ++i) {
        if (camera_probe && resolve[i] == 0 && !refs[i].for_object_mv_probe) {
            continue;
        }
        if (refs[i].is_heap_push) {
            heap_indices.push_back(i);
            heap_queries.push_back(
                DrsHeap::HeapUboDescriptorQuery{refs[i].heap_base, refs[i].heap_byte_offset});
        } else if (refs[i].push_addr != 0) {
            push_indices.push_back(i);
            push_addrs.push_back(refs[i].push_addr);
        }
    }

    auto& resolved = use_cache_sc ? cache->sc_resolved : loc_resolved;
    resolved.assign(refs.size(), DrsHeap::ResolvedWritableHeapUbo{});
    if (!heap_queries.empty()) {
        auto& heap_res = use_cache_sc ? cache->sc_heap_res : loc_heap_res;
        heap_res.resize(heap_queries.size());
        DrsHeap::ResolveAndMapHeapUboDescriptors(device, heap_queries.data(), heap_queries.size(),
                                                 heap_res.data());
        for (size_t k = 0; k < heap_indices.size(); ++k) {
            resolved[heap_indices[k]] = heap_res[k];
        }
    }
    if (!push_addrs.empty()) {
        auto& push_res = use_cache_sc ? cache->sc_push_res : loc_push_res;
        push_res.resize(push_addrs.size());
        DrsHeap::ResolveAndMapBufferAddresses(device, push_addrs.data(), push_addrs.size(),
                                              push_res.data());
        for (size_t k = 0; k < push_indices.size(); ++k) {
            resolved[push_indices[k]] = push_res[k];
        }
    }

    uint32_t cached_rw = 0;
    uint32_t cached_rh = 0;
    uint32_t cached_dw = 0;
    bool cached_y_flipped = false;
    float cached_jx_ndc = 0.0f;
    float cached_jy_ndc = 0.0f;

    {
    std::scoped_lock cache_guard{cache->mutex};
    for (size_t i = 0; i < refs.size(); ++i) {
        const DrawUboRef& ref = refs[i];
        const DrsHeap::ResolvedWritableHeapUbo& ubo = resolved[i];
        if (ubo.buffer == VK_NULL_HANDLE || ubo.mapped_ptr == nullptr || ubo.range < 64 ||
            (apply_patch && ubo.writable_bytes < 64)) {
            continue;
        }
        if (apply_patch) {
            if (ref.render_w == 0 || ref.render_h == 0 || ref.display_w == 0) {
                continue;
            }
            const bool eff_y_flipped = ref.y_flipped || cmd_y_flipped;
            if (ref.render_w != cached_rw || ref.render_h != cached_rh ||
                ref.display_w != cached_dw || eff_y_flipped != cached_y_flipped) {
                cached_rw = ref.render_w;
                cached_rh = ref.render_h;
                cached_dw = ref.display_w;
                cached_y_flipped = eff_y_flipped;
                const uint32_t phases =
                    FramePipeline::Synthesized::JitterPhases(cached_rw, cached_dw);
                float jitter[2] = {0.0f, 0.0f};
                float prev_jitter[2] = {0.0f, 0.0f};
                FramePipeline::Synthesized::JitterPixels(frame, phases, jitter, prev_jitter);
                cached_jx_ndc = 2.0f * jitter[0] / static_cast<float>(cached_rw);
                cached_jy_ndc = (cached_y_flipped ? -2.0f : 2.0f) * jitter[1] /
                                static_cast<float>(cached_rh);
            }
        }

        const PipeBindingKey key{reinterpret_cast<uint64_t>(ref.pipeline), ref.set, ref.binding};
        CachedBindingLayout& layout = cache->layouts[key];
        const VkDeviceSize avail_bytes =
            apply_patch ? std::min(ubo.range, ubo.writable_bytes) : ubo.range;
        if (!layout.scanned) {
            bool has_nonzero = false;
            ScanSliceForPerspectiveMatrices(ubo.mapped_ptr, static_cast<size_t>(avail_bytes),
                                            &layout.slots, &has_nonzero);
            if (has_nonzero || !layout.slots.empty()) {
                layout.scanned = true;
            }
        }
        if (layout.slots.empty()) {
            continue;
        }
        bool has_proj = false;
        bool has_inv_proj = false;
        for (const MatrixSlot& slot : layout.slots) {
            if (slot.kind == SlotKind::kProj) {
                has_proj = true;
            } else if (slot.kind == SlotKind::kInvProj) {
                has_inv_proj = true;
            }
        }
        if (out_shared_cam != nullptr && !out_shared_cam->valid && has_proj) {
            ExtractSharedCameraSnapshot(*cache, ref, ubo, layout.slots, avail_bytes,
                                        out_shared_cam);
        }
        if (ref.for_object_mv_probe) {
            const uint64_t phandle = reinterpret_cast<uint64_t>(ref.pipeline);
            auto oit = cache->obj_mv_layouts.find(phandle);
            if (oit == cache->obj_mv_layouts.end() || !oit->second.valid) {
                const uint32_t tries = ++cache->obj_mv_probe_counts[phandle];
                const MatrixSlot* vp0 = nullptr;
                const MatrixSlot* vp1 = nullptr;
                for (const MatrixSlot& slot : layout.slots) {
                    const bool is_vp = slot.kind == SlotKind::kViewProj ||
                                       (!has_inv_proj && slot.kind == SlotKind::kProj);
                    if (!is_vp ||
                        static_cast<VkDeviceSize>(slot.byte_offset) + 64 > avail_bytes) {
                        continue;
                    }
                    if (vp0 == nullptr) {
                        vp0 = &slot;
                    } else if (slot.transposed == vp0->transposed) {
                        vp1 = &slot;
                        break;
                    }
                }
                if (vp0 != nullptr && vp1 != nullptr) {
                    ObjectMvLayout omv;
                    omv.valid = true;
                    omv.set = ref.set;
                    omv.binding = ref.binding;
                    omv.cur_byte_offset = vp0->byte_offset;
                    omv.prev_byte_offset = vp1->byte_offset;
                    omv.transposed = vp0->transposed;
                    cache->obj_mv_layouts[phandle] = omv;
                    if (out_obj_mv_updates != nullptr) {
                        out_obj_mv_updates->push_back(ObjMvStateUpdate{ref.pipeline, 2u});
                    }
                    Log("bine-shader-mods: obj_mv: learned pipe=0x%llx s%u:b%u cur=0x%x prev=0x%x trans=%d\n",
                        static_cast<unsigned long long>(phandle), omv.set, omv.binding,
                        omv.cur_byte_offset, omv.prev_byte_offset, omv.transposed ? 1 : 0);
                } else if (tries >= 4u && out_obj_mv_updates != nullptr) {
                    out_obj_mv_updates->push_back(ObjMvStateUpdate{ref.pipeline, 1u});
                }
            }
            if (!apply_patch || (shared_camera_only && !has_proj)) {
                continue;
            }
        }
        if (!apply_patch) {
            if (out_shared_cam != nullptr && out_shared_cam->valid) {
                break;
            }
            continue;
        }
        if (cached_jx_ndc == 0.0f && cached_jy_ndc == 0.0f) {
            continue;
        }
        if (shared_camera_only && !has_proj) {
            continue;
        }

        const SliceKey skey{reinterpret_cast<uint64_t>(ubo.buffer), static_cast<uint64_t>(ubo.offset)};
        if (!frame_state->patched_slices.insert(skey).second) {
            continue;
        }

        // The slice's unpatched projection, to validate its inverse before patching that.
        alignas(16) float slice_p[16] = {};
        bool have_slice_p = false;
        for (const MatrixSlot& slot : layout.slots) {
            if (slot.kind == SlotKind::kProj &&
                static_cast<VkDeviceSize>(slot.byte_offset) + 64 <= avail_bytes) {
                std::memcpy(slice_p, ubo.mapped_ptr + slot.byte_offset, 64);
                OriginalOf(*cache, SavedSlotKey(ubo.buffer, ubo.offset, slot.byte_offset), slice_p);
                have_slice_p = true;
                break;
            }
        }
        for (const MatrixSlot& slot : layout.slots) {
            if (slot.kind == SlotKind::kView ||
                static_cast<VkDeviceSize>(slot.byte_offset) + 64 > avail_bytes) {
                continue;
            }
            alignas(16) float local_m[16];
            std::memcpy(local_m, ubo.mapped_ptr + slot.byte_offset, 64);
            const uint64_t saved_key = SavedSlotKey(ubo.buffer, ubo.offset, slot.byte_offset);
            OriginalOf(*cache, saved_key, local_m);
            alignas(16) float out_m[16];
            std::memcpy(out_m, local_m, 64);
            if (slot.kind == SlotKind::kInvProj) {
                // invP' = T^-1 . invP (row-vector convention): row3 -= jx*row0 + jy*row1. Memory may
                // hold it transposed; pick the form whose w-structure matches, never guess.
                if (!have_slice_p || std::fabs(local_m[0] * slice_p[0] - 1.0f) > 0.02f ||
                    std::fabs(local_m[5] * slice_p[5] - 1.0f) > 0.02f) {
                    continue;
                }
                if (std::fabs(std::fabs(local_m[14]) - 1.0f) <= 0.05f) {
                    for (int j = 0; j < 4; ++j) {
                        out_m[12 + j] = local_m[12 + j] - cached_jx_ndc * local_m[j] -
                                        cached_jy_ndc * local_m[4 + j];
                    }
                } else if (std::fabs(std::fabs(local_m[11]) - 1.0f) <= 0.05f) {
                    for (int j = 0; j < 4; ++j) {
                        out_m[j * 4 + 3] = local_m[j * 4 + 3] - cached_jx_ndc * local_m[j * 4 + 0] -
                                           cached_jy_ndc * local_m[j * 4 + 1];
                    }
                } else {
                    continue;
                }
            } else if (slot.transposed) {
                alignas(16) float cm[16];
                Transpose4x4(local_m, cm);
                if (!RevalidatePerspectiveSlot(cm, slot.kind == SlotKind::kProj)) {
                    continue;
                }
                for (int col = 0; col < 4; ++col) {
                    const float w = local_m[12 + col];
                    if (w != 0.0f) {
                        out_m[0 + col] = local_m[0 + col] + w * cached_jx_ndc;
                        out_m[4 + col] = local_m[4 + col] + w * cached_jy_ndc;
                    }
                }
            } else {
                if (!RevalidatePerspectiveSlot(local_m, slot.kind == SlotKind::kProj)) {
                    continue;
                }
                for (int row = 0; row < 4; ++row) {
                    const float w = local_m[row * 4 + 3];
                    if (w != 0.0f) {
                        out_m[row * 4 + 0] = local_m[row * 4 + 0] + w * cached_jx_ndc;
                        out_m[row * 4 + 1] = local_m[row * 4 + 1] + w * cached_jy_ndc;
                    }
                }
            }
            std::memcpy(ubo.mapped_ptr + slot.byte_offset, out_m, 64);
            RememberWrite(*cache, saved_key, local_m, out_m);
        }
    }
    } // unlock cache->mutex

    if (out_shared_cam != nullptr && out_shared_cam->valid) {
        frame_state->camera_key = SharedCameraKey{out_shared_cam->pipeline, out_shared_cam->set,
                                                  out_shared_cam->binding, true};
        frame_state->camera_frame = frame;
        frame_state->camera_found = true;
    }
}

bool GetObjectMvLayout(VkDevice device, VkPipeline pipeline, ObjectMvLayout* out) {
    if (pipeline == VK_NULL_HANDLE || out == nullptr) {
        return false;
    }
    DeviceCache* cache = CacheFor(device, false);
    if (cache == nullptr) {
        return false;
    }
    std::scoped_lock guard{cache->mutex};
    const auto it = cache->obj_mv_layouts.find(reinterpret_cast<uint64_t>(pipeline));
    if (it == cache->obj_mv_layouts.end() || !it->second.valid) {
        return false;
    }
    *out = it->second;
    return true;
}

bool IsObjectMvProbed(VkDevice device, VkPipeline pipeline) {
    if (pipeline == VK_NULL_HANDLE) {
        return true;
    }
    DeviceCache* cache = CacheFor(device, false);
    if (cache == nullptr) {
        return false;
    }
    const uint64_t handle = reinterpret_cast<uint64_t>(pipeline);
    std::scoped_lock guard{cache->mutex};
    const auto it = cache->obj_mv_layouts.find(handle);
    if (it != cache->obj_mv_layouts.end() && it->second.valid) {
        return true;
    }
    const auto cit = cache->obj_mv_probe_counts.find(handle);
    return cit != cache->obj_mv_probe_counts.end() && cit->second >= 4u;
}

void ForgetPipeline(VkDevice device, VkPipeline pipeline) {
    if (pipeline == VK_NULL_HANDLE) {
        return;
    }
    DeviceCache* cache = CacheFor(device, false);
    if (cache == nullptr) {
        return;
    }
    const uint64_t handle = reinterpret_cast<uint64_t>(pipeline);
    std::scoped_lock guard{cache->mutex};
    for (auto it = cache->layouts.begin(); it != cache->layouts.end();) {
        if (it->first.pipeline == handle) {
            it = cache->layouts.erase(it);
        } else {
            ++it;
        }
    }
    cache->obj_mv_layouts.erase(handle);
    cache->obj_mv_probe_counts.erase(handle);
}

void ForgetDevice(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    std::scoped_lock guard{g_devices_mutex};
    g_devices.erase(device);
}

} // namespace BineShaderMods::DrsProjJitter
