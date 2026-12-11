// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT

#include "drs_proj_jitter.h"
#include "drs_perf_flags.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>

#include "drs_heap.h"
#include "drs_profile.h"
#include "implicit_profile.h"
#include "layer_state.h"
#include "synthesized_upscale.h"

namespace BineShaderMods::DrsProjJitter {
namespace {

constexpr size_t kMaxSliceScanBytes = 4096;

template <typename H>
constexpr uint64_t HandleToU64(H h) noexcept {
    if constexpr (std::is_pointer_v<H>) {
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h));
    } else {
        return static_cast<uint64_t>(h);
    }
}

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
    bool has_proj = false;
    bool has_inv_proj = false;
    bool has_cached_cam = false;
    bool cached_proj_trans = false;
    bool cached_comp_is_view = false;
    bool cached_comp_trans = false;
    uint32_t cached_proj_off = 0;
    uint32_t cached_comp_off = 0;
    std::vector<MatrixSlot> slots;

    void RefreshSummary() noexcept {
        has_proj = false;
        has_inv_proj = false;
        for (const MatrixSlot& slot : slots) {
            if (slot.kind == SlotKind::kProj) {
                has_proj = true;
            } else if (slot.kind == SlotKind::kInvProj) {
                has_inv_proj = true;
            }
        }
    }
};

/// What the layer last wrote into one matrix slot. A constant buffer the game does not re-upload
/// (static camera) keeps the layer's previous write; the patch must start from the original then,
/// or the jitter accumulates frame after frame.
struct SavedSlot {
    float original[16];
    float written[16];
};

struct CandidateMatrixSample {
    uint32_t byte_offset = 0;
    bool transposed = false;
    float m[16]{};
};

struct ObjectMvBindingHistory {
    uint64_t last_frame = 0;
    std::vector<CandidateMatrixSample> samples;
};

struct KinematicDrawSample {
    uint32_t byte_offset = 0;
    bool transposed = false;
    float cm[16]{};
    std::vector<float> bones_cm_vec4;
    uint32_t bone_count = 0;
};

struct KinematicBindingTimeline {
    uint64_t prev_frame = 0;
    std::vector<KinematicDrawSample> prev_draws;
    uint64_t cur_frame = 0;
    std::vector<KinematicDrawSample> cur_draws;
};

struct DeviceCache {
    std::mutex mutex;
    std::unordered_map<PipeBindingKey, CachedBindingLayout, PipeBindingKeyHash> layouts;
    std::unordered_map<uint64_t, SavedSlot> saved;
    std::unordered_map<uint64_t, PipelineSemanticsHint> pipe_hints;
    std::unordered_map<uint64_t, ObjectMvLayout> obj_mv_layouts;
    std::unordered_map<uint64_t, uint32_t> obj_mv_probe_counts;
    std::unordered_map<uint64_t, uint64_t> obj_mv_last_probe_frame;
    std::unordered_map<PipeBindingKey, ObjectMvBindingHistory, PipeBindingKeyHash> obj_mv_history;
    std::unordered_map<PipeBindingKey, KinematicBindingTimeline, PipeBindingKeyHash> kin_timelines;
    uint64_t kin_table_frame = 0;
    std::vector<DrsHeap::KinematicHistoryEntry> kin_frame_entries;
    std::vector<float> kin_frame_bones;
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

float RelativeFrobeniusDiff4x4(const float a[16], const float b[16]) {
    float diff2 = 0.0f;
    float norm2 = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const float d = a[i] - b[i];
        diff2 += d * d;
        norm2 += a[i] * a[i];
    }
    return std::sqrt(diff2) / std::max(std::sqrt(norm2), 1e-4f);
}

bool ApproxEqualMatrix4x4(const float a[16], const float b[16], float rel_eps = 2e-3f,
                          float abs_eps = 1e-4f) {
    float max_mag = 1.0f;
    for (int i = 0; i < 16; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return false;
        }
        max_mag = std::max(max_mag, std::max(std::fabs(a[i]), std::fabs(b[i])));
    }
    const float tol = std::max(abs_eps, max_mag * rel_eps);
    for (int i = 0; i < 16; ++i) {
        if (std::fabs(a[i] - b[i]) > tol) {
            return false;
        }
    }
    return true;
}

uint64_t SavedSlotKey(VkBuffer buffer, VkDeviceSize offset, uint32_t byte_offset) {
    return (HandleToU64(buffer) * 0x9E3779B97F4A7C15ull) ^
           (static_cast<uint64_t>(offset) + byte_offset);
}

/// Returns the unpatched matrix: the game's current data, or the saved original when the slot
/// still holds exactly what the layer wrote last time.
void OriginalOf(DeviceCache& cache, uint64_t key, float m[16]) {
    if (cache.saved.empty()) {
        return;
    }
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
std::atomic<uint64_t> g_state_epoch{1};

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

bool ScanSliceForPerspectiveMatrices(const uint8_t* raw_data, size_t bytes,
                                     std::vector<MatrixSlot>* out_slots, bool* out_has_nonzero) {
    out_slots->clear();
    *out_has_nonzero = false;
    const size_t scan_bytes = std::min(bytes, kMaxSliceScanBytes);
    if (scan_bytes < 64) {
        return false;
    }

    // Copy once into an aligned stack buffer so 4 scan passes never re-read Write-Combined VRAM.
    alignas(64) uint8_t local_slice[kMaxSliceScanBytes];
    std::memcpy(local_slice, raw_data, scan_bytes);
    const uint8_t* const data = local_slice;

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
    return key.valid && HandleToU64(ref.pipeline) == key.pipeline &&
           ref.set == key.set && ref.binding == key.binding;
}

bool ResolveSingleUboRef(VkDevice device, const DrawUboRef& ref,
                         DrsHeap::ResolvedWritableHeapUbo* out) {
    *out = DrsHeap::ResolvedWritableHeapUbo{};
    if (ref.is_heap_push) {
        const DrsHeap::HeapUboDescriptorQuery q{ref.heap_base, ref.heap_byte_offset};
        DrsHeap::ResolveAndMapHeapUboDescriptors(device, &q, 1, out);
    } else if (ref.push_addr != 0) {
        DrsHeap::ResolveAndMapBufferAddresses(device, &ref.push_addr, 1, out);
    } else {
        return false;
    }
    return out->buffer != VK_NULL_HANDLE && out->mapped_ptr != nullptr && out->range >= 64;
}

void ExtractSharedCameraSnapshot(DeviceCache& cache, const DrawUboRef& ref,
                                 const DrsHeap::ResolvedWritableHeapUbo& ubo,
                                 CachedBindingLayout& layout, VkDeviceSize avail_bytes,
                                 SharedCameraSnapshot* out) {
    if (out == nullptr || out->valid) {
        return;
    }
    const bool fast_r4 = DrsPerf::ProjJitterFastR4();
    if (fast_r4 && layout.has_cached_cam &&
        static_cast<VkDeviceSize>(layout.cached_proj_off) + 64 <= avail_bytes &&
        static_cast<VkDeviceSize>(layout.cached_comp_off) + 64 <= avail_bytes) {
        alignas(16) float raw_p[16];
        std::memcpy(raw_p, ubo.mapped_ptr + layout.cached_proj_off, 64);
        if (!cache.saved.empty()) {
            OriginalOf(cache, SavedSlotKey(ubo.buffer, ubo.offset, layout.cached_proj_off), raw_p);
        }
        alignas(16) float tr_p[16];
        const float* pick_p = raw_p;
        if (layout.cached_proj_trans) {
            Transpose4x4(raw_p, tr_p);
            pick_p = tr_p;
        }
        if (LooksProjection(pick_p)) {
            alignas(16) float raw_c[16];
            std::memcpy(raw_c, ubo.mapped_ptr + layout.cached_comp_off, 64);
            if (!cache.saved.empty()) {
                OriginalOf(cache, SavedSlotKey(ubo.buffer, ubo.offset, layout.cached_comp_off),
                           raw_c);
            }
            alignas(16) float tr_c[16];
            const float* pick_c = raw_c;
            if (layout.cached_comp_trans) {
                Transpose4x4(raw_c, tr_c);
                pick_c = tr_c;
            }
            if (layout.cached_comp_is_view) {
                if (LooksView(pick_c) && !IsIdentity4x4(pick_c)) {
                    out->valid = true;
                    out->has_view = true;
                    out->has_proj = true;
                    out->pipeline = HandleToU64(ref.pipeline);
                    out->set = ref.set;
                    out->binding = ref.binding;
                    out->buffer = HandleToU64(ubo.buffer);
                    out->offset = static_cast<uint64_t>(ubo.offset) + layout.cached_comp_off;
                    out->scene_frame = ref.scene_frame;
                    std::memcpy(out->proj, pick_p, 64);
                    std::memcpy(out->view, pick_c, 64);
                    Multiply4x4(out->proj, out->view, out->vp);
                    return;
                }
            } else if (LooksViewProj(pick_c)) {
                out->valid = true;
                out->has_view = false;
                out->has_proj = true;
                out->pipeline = HandleToU64(ref.pipeline);
                out->set = ref.set;
                out->binding = ref.binding;
                out->buffer = HandleToU64(ubo.buffer);
                out->offset = static_cast<uint64_t>(ubo.offset) + layout.cached_comp_off;
                out->scene_frame = ref.scene_frame;
                std::memcpy(out->proj, pick_p, 64);
                std::memcpy(out->vp, pick_c, 64);
                return;
            }
        }
        layout.has_cached_cam = false;
    }

    const auto hint_it = cache.pipe_hints.find(HandleToU64(ref.pipeline));
    if (hint_it != cache.pipe_hints.end() && hint_it->second.is_ui2d) {
        return;
    }

    for (int attempt = 0; attempt < (fast_r4 ? 2 : 1); ++attempt) {
        bool has_proj = false;
        bool has_view = false;
        bool has_vp = false;
        bool has_vp_trans = false;
        bool proj_trans = false;
        bool view_trans = false;
        bool vp_trans = false;
        uint32_t proj_off = 0;
        uint32_t view_off = 0;
        uint32_t vp_off = 0;
        float proj[16] = {};
        float view[16] = {};
        float vp[16] = {};
        if (hint_it != cache.pipe_hints.end()) {
            const PipelineSemanticsHint& hint = hint_it->second;
            if (hint.has_projection && hint.projection_set == ref.set &&
                hint.projection_binding == ref.binding &&
                static_cast<VkDeviceSize>(hint.projection_byte_offset) + 64 <= avail_bytes) {
                alignas(16) float raw_p[16];
                std::memcpy(raw_p, ubo.mapped_ptr + hint.projection_byte_offset, 64);
                OriginalOf(cache, SavedSlotKey(ubo.buffer, ubo.offset, hint.projection_byte_offset),
                           raw_p);
                alignas(16) float tr_p[16];
                Transpose4x4(raw_p, tr_p);
                if (LooksProjection(raw_p)) {
                    std::memcpy(proj, raw_p, 64);
                    proj_off = hint.projection_byte_offset;
                    proj_trans = false;
                    has_proj = true;
                } else if (LooksProjection(tr_p)) {
                    std::memcpy(proj, tr_p, 64);
                    proj_off = hint.projection_byte_offset;
                    proj_trans = true;
                    has_proj = true;
                }
            }
            if (hint.has_camera && hint.camera_set == ref.set &&
                hint.camera_binding == ref.binding &&
                static_cast<VkDeviceSize>(hint.camera_byte_offset) + 64 <= avail_bytes) {
                alignas(16) float raw_c[16];
                std::memcpy(raw_c, ubo.mapped_ptr + hint.camera_byte_offset, 64);
                OriginalOf(cache, SavedSlotKey(ubo.buffer, ubo.offset, hint.camera_byte_offset),
                           raw_c);
                alignas(16) float tr_c[16];
                Transpose4x4(raw_c, tr_c);
                const float* pick = hint.camera_row_major ? tr_c : raw_c;
                if (LooksViewProj(pick)) {
                    std::memcpy(vp, pick, 64);
                    vp_off = hint.camera_byte_offset;
                    vp_trans = hint.camera_row_major;
                    has_vp = true;
                    has_vp_trans = HasNonZeroTranslation(pick);
                } else if (LooksProjection(pick) && !has_proj) {
                    std::memcpy(proj, pick, 64);
                    proj_off = hint.camera_byte_offset;
                    proj_trans = hint.camera_row_major;
                    has_proj = true;
                }
            }
        }
        for (const MatrixSlot& slot : layout.slots) {
            if (has_proj && has_view) {
                break;
            }
            if (static_cast<VkDeviceSize>(slot.byte_offset) + 64 > avail_bytes ||
                slot.kind == SlotKind::kInvProj) {
                continue;
            }
            if ((slot.kind == SlotKind::kProj && has_proj) ||
                (slot.kind == SlotKind::kView && has_view) ||
                (slot.kind == SlotKind::kViewProj && (has_view || has_vp_trans))) {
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
                    proj_off = slot.byte_offset;
                    proj_trans = false;
                    has_proj = true;
                } else if (LooksProjection(trans_m)) {
                    std::memcpy(proj, trans_m, 64);
                    proj_off = slot.byte_offset;
                    proj_trans = true;
                    has_proj = true;
                }
            } else if (slot.kind == SlotKind::kView && !has_view) {
                if (LooksView(local_m) && !IsIdentity4x4(local_m)) {
                    std::memcpy(view, local_m, 64);
                    view_off = slot.byte_offset;
                    view_trans = false;
                    has_view = true;
                } else if (LooksView(trans_m) && !IsIdentity4x4(trans_m)) {
                    std::memcpy(view, trans_m, 64);
                    view_off = slot.byte_offset;
                    view_trans = true;
                    has_view = true;
                }
            } else if (slot.kind == SlotKind::kViewProj && !has_vp_trans) {
                const float* matched = nullptr;
                bool matched_tr = false;
                if (LooksViewProj(local_m)) {
                    matched = local_m;
                } else if (LooksViewProj(trans_m)) {
                    matched = trans_m;
                    matched_tr = true;
                }
                if (matched != nullptr) {
                    const bool has_trans = HasNonZeroTranslation(matched);
                    if (!has_vp || has_trans) {
                        std::memcpy(vp, matched, 64);
                        vp_off = slot.byte_offset;
                        vp_trans = matched_tr;
                        has_vp = true;
                        has_vp_trans = has_trans;
                    }
                }
            }
        }
        if (has_proj && (has_view || has_vp)) {
            if (has_view) {
                Multiply4x4(proj, view, vp);
            }
            if (fast_r4) {
                layout.has_cached_cam = true;
                layout.cached_proj_off = proj_off;
                layout.cached_proj_trans = proj_trans;
                layout.cached_comp_is_view = has_view;
                layout.cached_comp_off = has_view ? view_off : vp_off;
                layout.cached_comp_trans = has_view ? view_trans : vp_trans;
            }
            out->valid = true;
            out->has_view = has_view;
            out->has_proj = true;
            out->pipeline = HandleToU64(ref.pipeline);
            out->set = ref.set;
            out->binding = ref.binding;
            out->buffer = HandleToU64(ubo.buffer);
            out->offset = static_cast<uint64_t>(ubo.offset) + (has_view ? view_off : vp_off);
            out->scene_frame = ref.scene_frame;
            std::memcpy(out->proj, proj, 64);
            if (has_view) {
                std::memcpy(out->view, view, 64);
            }
            std::memcpy(out->vp, vp, 64);
            return;
        }
        if (attempt == 0 && fast_r4 && avail_bytes >= 64) {
            bool has_nonzero = false;
            const size_t scan_len = ubo.is_host_cached
                                        ? static_cast<size_t>(avail_bytes)
                                        : std::min<size_t>(static_cast<size_t>(avail_bytes), 512u);
            std::vector<MatrixSlot> rescanned;
            ScanSliceForPerspectiveMatrices(ubo.mapped_ptr, scan_len, &rescanned, &has_nonzero);
            if (rescanned.empty()) {
                return;
            }
            layout.slots = std::move(rescanned);
            layout.RefreshSummary();
        }
    }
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
                    bool cmd_y_flipped, FramePatchState* frame_state, bool shared_camera_only,
                    bool apply_patch, SharedCameraSnapshot* out_shared_cam) {
    FramePatchState local_frame_state;
    if (frame_state == nullptr) {
        frame_state = &local_frame_state;
    }
    if (device == VK_NULL_HANDLE || refs.empty() ||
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
    bool any_obj_mv_ref = false;
    for (const DrawUboRef& r : refs) {
        if (r.for_object_mv_probe) {
            any_obj_mv_ref = true;
            break;
        }
    }
    // A satisfied camera probe must still resolve references collected for object motion.
    bool skip_camera = camera_probe && !apply_patch &&
        (frame_state->camera_found ||
         (!frame_state->camera_key.valid && frame_state->camera_probes >= kMaxCameraProbeRefs));
    if (skip_camera && !any_obj_mv_ref) {
        return;
    }

    // Perf Round 4: lazy 1-by-1 BAR descriptor resolution for camera-only extraction (!apply_patch).
    // Resolves 1 candidate UBO descriptor at a time in priority order (exact camera_key -> matching
    // set/binding or SPIR-V hint -> remaining non-UI2D refs) and stops immediately on the first
    // valid SharedCameraSnapshot instead of batch-reading 64 descriptors over PCIe BAR.
    if (DrsPerf::ProjJitterFastR4() && !apply_patch && camera_probe && !skip_camera) {
        const size_t ref_count = refs.size();
        constexpr size_t kMaxCand = 64;
        std::array<size_t, kMaxCand> cand_idx{};
        size_t cand_n = 0;
        bool had_tier0 = false;
        uint32_t left = kMaxCameraProbeRefs > frame_state->camera_probes
                            ? kMaxCameraProbeRefs - frame_state->camera_probes
                            : 0;
        if (left > 0) {
            std::scoped_lock hguard{cache->mutex};
            auto can_have_cam = [&](size_t i) -> bool {
                const uint64_t ph = HandleToU64(refs[i].pipeline);
                const auto hit = cache->pipe_hints.find(ph);
                if (hit != cache->pipe_hints.end() && hit->second.is_ui2d) {
                    return false;
                }
                const auto lit = cache->layouts.find(PipeBindingKey{ph, refs[i].set, refs[i].binding});
                if (lit != cache->layouts.end() && lit->second.scanned && !lit->second.has_proj) {
                    return false;
                }
                return true;
            };
            std::array<uint8_t, kMaxCand> picked{};
            std::vector<uint8_t> picked_vec;
            uint8_t* picked_ptr = picked.data();
            if (ref_count > kMaxCand) {
                picked_vec.assign(ref_count, 0);
                picked_ptr = picked_vec.data();
            }
            if (frame_state->camera_key.valid) {
                for (size_t i = 0; i < ref_count && cand_n < kMaxCand; ++i) {
                    if (RefMatchesCameraKey(refs[i], frame_state->camera_key)) {
                        had_tier0 = true;
                        if (can_have_cam(i)) {
                            picked_ptr[i] = 1;
                            cand_idx[cand_n++] = i;
                        }
                    }
                }
            }
            for (size_t i = 0; i < ref_count && cand_n < kMaxCand; ++i) {
                if (picked_ptr[i] != 0 || !can_have_cam(i)) {
                    continue;
                }
                const uint64_t ph = HandleToU64(refs[i].pipeline);
                bool tier1 = frame_state->camera_key.valid &&
                             refs[i].set == frame_state->camera_key.set &&
                             refs[i].binding == frame_state->camera_key.binding;
                if (!tier1) {
                    const auto hit = cache->pipe_hints.find(ph);
                    if (hit != cache->pipe_hints.end()) {
                        const bool match_proj = hit->second.has_projection &&
                                                hit->second.projection_set == refs[i].set &&
                                                hit->second.projection_binding == refs[i].binding;
                        const bool match_cam = hit->second.has_camera &&
                                               hit->second.camera_set == refs[i].set &&
                                               hit->second.camera_binding == refs[i].binding;
                        tier1 = match_proj || match_cam;
                    }
                }
                if (!tier1) {
                    const auto lit =
                        cache->layouts.find(PipeBindingKey{ph, refs[i].set, refs[i].binding});
                    tier1 = (lit != cache->layouts.end() && lit->second.has_proj);
                }
                if (tier1) {
                    picked_ptr[i] = 1;
                    cand_idx[cand_n++] = i;
                }
            }
            for (size_t i = 0; i < ref_count && cand_n < kMaxCand; ++i) {
                if (picked_ptr[i] == 0 && can_have_cam(i)) {
                    picked_ptr[i] = 1;
                    cand_idx[cand_n++] = i;
                }
            }
        }
        for (size_t ci = 0; ci < cand_n && left > 0; ++ci) {
            --left;
            ++frame_state->camera_probes;
            const DrawUboRef& ref = refs[cand_idx[ci]];
            DrsHeap::ResolvedWritableHeapUbo ubo{};
            if (!ResolveSingleUboRef(device, ref, &ubo)) {
                continue;
            }
            std::scoped_lock cguard{cache->mutex};
            const PipeBindingKey key{HandleToU64(ref.pipeline), ref.set, ref.binding};
            CachedBindingLayout& layout = cache->layouts[key];
            if (!layout.scanned) {
                bool has_nonzero = false;
                const size_t scan_len =
                    ubo.is_host_cached
                        ? static_cast<size_t>(ubo.range)
                        : std::min<size_t>(static_cast<size_t>(ubo.range), 512u);
                ScanSliceForPerspectiveMatrices(ubo.mapped_ptr, scan_len, &layout.slots,
                                                &has_nonzero);
                layout.RefreshSummary();
                if (has_nonzero || !layout.slots.empty()) {
                    layout.scanned = true;
                }
            }
            if (layout.has_proj) {
                ExtractSharedCameraSnapshot(*cache, ref, ubo, layout, ubo.range, out_shared_cam);
                if (out_shared_cam->valid) {
                    break;
                }
            }
        }
        if (out_shared_cam->valid) {
            if (out_shared_cam->scene_frame == 0) {
                out_shared_cam->scene_frame = frame;
            }
            frame_state->camera_key = SharedCameraKey{
                out_shared_cam->pipeline, out_shared_cam->set, out_shared_cam->binding, true};
            frame_state->camera_frame = frame;
            frame_state->camera_found = true;
        } else if (had_tier0) {
            frame_state->camera_key = SharedCameraKey{};
        }
        skip_camera = true;
        if (!any_obj_mv_ref) {
            return;
        }
    }

    constexpr size_t kStackRefs = 64;
    const size_t ref_count = refs.size();
    std::unique_lock<std::mutex> sc_guard(cache->scratch_mutex, std::defer_lock);
    const bool use_cache_sc =
        ref_count > kStackRefs && DrsPerf::PipeFast() && sc_guard.try_lock();
    std::array<uint8_t, kStackRefs> resolve_stack{};
    std::vector<uint8_t> resolve_vec;
    uint8_t* resolve = resolve_stack.data();
    if (ref_count > kStackRefs) {
        auto& rv = use_cache_sc ? cache->sc_resolve : resolve_vec;
        rv.assign(ref_count, 0);
        resolve = rv.data();
    }
    if (!skip_camera && camera_probe) {
        bool key_matched = false;
        if (frame_state->camera_key.valid) {
            for (size_t i = 0; i < ref_count; ++i) {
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
                for (size_t i = 0; i < ref_count; ++i) {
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
            std::fill(resolve, resolve + ref_count, uint8_t{1});
        } else {
            uint32_t left = kMaxCameraProbeRefs > frame_state->camera_probes
                                ? kMaxCameraProbeRefs - frame_state->camera_probes
                                : 0;
            {
                std::scoped_lock hguard{cache->mutex};
                for (size_t i = 0; i < ref_count && left > 0; ++i) {
                    const auto hit =
                        cache->pipe_hints.find(HandleToU64(refs[i].pipeline));
                    if (hit == cache->pipe_hints.end() || hit->second.is_ui2d) {
                        continue;
                    }
                    const bool match_proj = hit->second.has_projection &&
                                            hit->second.projection_set == refs[i].set &&
                                            hit->second.projection_binding == refs[i].binding;
                    const bool match_cam = hit->second.has_camera &&
                                           hit->second.camera_set == refs[i].set &&
                                           hit->second.camera_binding == refs[i].binding;
                    if (match_proj || match_cam) {
                        resolve[i] = 1;
                        --left;
                        ++frame_state->camera_probes;
                    }
                }
                for (size_t i = 0; i < ref_count && left > 0; ++i) {
                    if (resolve[i] != 0) {
                        continue;
                    }
                    const auto hit =
                        cache->pipe_hints.find(HandleToU64(refs[i].pipeline));
                    if (hit != cache->pipe_hints.end() && hit->second.is_ui2d) {
                        continue;
                    }
                    resolve[i] = 1;
                    --left;
                    ++frame_state->camera_probes;
                }
            }
        }
    }

    std::array<size_t, kStackRefs> heap_indices_stack{};
    std::array<DrsHeap::HeapUboDescriptorQuery, kStackRefs> heap_queries_stack{};
    std::array<size_t, kStackRefs> push_indices_stack{};
    std::array<uint64_t, kStackRefs> push_addrs_stack{};
    std::vector<size_t> heap_indices_vec;
    std::vector<DrsHeap::HeapUboDescriptorQuery> heap_queries_vec;
    std::vector<size_t> push_indices_vec;
    std::vector<uint64_t> push_addrs_vec;
    size_t* heap_indices_ptr = heap_indices_stack.data();
    DrsHeap::HeapUboDescriptorQuery* heap_queries_ptr = heap_queries_stack.data();
    size_t* push_indices_ptr = push_indices_stack.data();
    uint64_t* push_addrs_ptr = push_addrs_stack.data();
    if (ref_count > kStackRefs) {
        auto& hi = use_cache_sc ? cache->sc_heap_indices : heap_indices_vec;
        auto& hq = use_cache_sc ? cache->sc_heap_queries : heap_queries_vec;
        auto& pi = use_cache_sc ? cache->sc_push_indices : push_indices_vec;
        auto& pa = use_cache_sc ? cache->sc_push_addrs : push_addrs_vec;
        hi.resize(ref_count);
        hq.resize(ref_count);
        pi.resize(ref_count);
        pa.resize(ref_count);
        heap_indices_ptr = hi.data();
        heap_queries_ptr = hq.data();
        push_indices_ptr = pi.data();
        push_addrs_ptr = pa.data();
    }
    size_t heap_n = 0;
    size_t push_n = 0;

    if (DrsPerf::ProjJitterFastR4() && apply_patch) {
        if (!camera_probe) {
            std::fill(resolve, resolve + ref_count, uint8_t{1});
        }
        std::scoped_lock lguard{cache->mutex};
        for (size_t i = 0; i < ref_count; ++i) {
            if (resolve[i] == 0 || refs[i].for_object_mv_probe) {
                continue;
            }
            const PipeBindingKey lkey{HandleToU64(refs[i].pipeline), refs[i].set, refs[i].binding};
            const auto lit = cache->layouts.find(lkey);
            if (lit != cache->layouts.end() && lit->second.scanned &&
                (lit->second.slots.empty() || (shared_camera_only && !lit->second.has_proj))) {
                resolve[i] = 0;
            }
        }
    }

    for (size_t i = 0; i < ref_count; ++i) {
        if ((camera_probe || (DrsPerf::ProjJitterFastR4() && apply_patch)) &&
            resolve[i] == 0 && !refs[i].for_object_mv_probe) {
            continue;
        }
        if (refs[i].is_heap_push) {
            heap_indices_ptr[heap_n] = i;
            heap_queries_ptr[heap_n] =
                DrsHeap::HeapUboDescriptorQuery{refs[i].heap_base, refs[i].heap_byte_offset};
            ++heap_n;
        } else if (refs[i].push_addr != 0) {
            push_indices_ptr[push_n] = i;
            push_addrs_ptr[push_n] = refs[i].push_addr;
            ++push_n;
        }
    }

    std::array<DrsHeap::ResolvedWritableHeapUbo, kStackRefs> resolved_stack{};
    std::vector<DrsHeap::ResolvedWritableHeapUbo> resolved_vec;
    DrsHeap::ResolvedWritableHeapUbo* resolved = resolved_stack.data();
    if (ref_count > kStackRefs) {
        auto& rv = use_cache_sc ? cache->sc_resolved : resolved_vec;
        rv.assign(ref_count, DrsHeap::ResolvedWritableHeapUbo{});
        resolved = rv.data();
    }
    if (heap_n > 0) {
        std::array<DrsHeap::ResolvedWritableHeapUbo, kStackRefs> heap_res_stack{};
        std::vector<DrsHeap::ResolvedWritableHeapUbo> heap_res_vec;
        DrsHeap::ResolvedWritableHeapUbo* heap_res = heap_res_stack.data();
        if (heap_n > kStackRefs) {
            auto& hr = use_cache_sc ? cache->sc_heap_res : heap_res_vec;
            hr.resize(heap_n);
            heap_res = hr.data();
        }
        DrsHeap::ResolveAndMapHeapUboDescriptors(device, heap_queries_ptr, heap_n, heap_res);
        for (size_t k = 0; k < heap_n; ++k) {
            resolved[heap_indices_ptr[k]] = heap_res[k];
        }
    }
    if (push_n > 0) {
        std::array<DrsHeap::ResolvedWritableHeapUbo, kStackRefs> push_res_stack{};
        std::vector<DrsHeap::ResolvedWritableHeapUbo> push_res_vec;
        DrsHeap::ResolvedWritableHeapUbo* push_res = push_res_stack.data();
        if (push_n > kStackRefs) {
            auto& pr = use_cache_sc ? cache->sc_push_res : push_res_vec;
            pr.resize(push_n);
            push_res = pr.data();
        }
        DrsHeap::ResolveAndMapBufferAddresses(device, push_addrs_ptr, push_n, push_res);
        for (size_t k = 0; k < push_n; ++k) {
            resolved[push_indices_ptr[k]] = push_res[k];
        }
    }

    uint32_t cached_rw = 0;
    uint32_t cached_rh = 0;
    uint32_t cached_dw = 0;
    bool cached_y_flipped = false;
    float cached_jx_ndc = 0.0f;
    float cached_jy_ndc = 0.0f;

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

        const PipeBindingKey key{HandleToU64(ref.pipeline), ref.set, ref.binding};
        CachedBindingLayout& layout = cache->layouts[key];
        const VkDeviceSize avail_bytes =
            apply_patch ? std::min(ubo.range, ubo.writable_bytes) : ubo.range;
        if (ref.for_object_mv_probe && frame > 0) {
            const uint64_t phandle = HandleToU64(ref.pipeline);
            auto oit_cnt = cache->obj_mv_layouts.find(phandle);
            if (oit_cnt == cache->obj_mv_layouts.end() || !oit_cnt->second.valid) {
                uint64_t& last_pf = cache->obj_mv_last_probe_frame[phandle];
                if (last_pf != frame) {
                    last_pf = frame;
                    if (++cache->obj_mv_probe_counts[phandle] == kMaxObjectMvProbeFrames) {
                        g_state_epoch.fetch_add(1, std::memory_order_release);
                    }
                }
            }
        }
        if (!layout.scanned) {
            bool has_nonzero = false;
            const size_t scan_len = ubo.is_host_cached
                                        ? static_cast<size_t>(avail_bytes)
                                        : std::min<size_t>(static_cast<size_t>(avail_bytes), 512u);
            ScanSliceForPerspectiveMatrices(ubo.mapped_ptr, scan_len, &layout.slots, &has_nonzero);
            layout.RefreshSummary();
            if (has_nonzero || !layout.slots.empty()) {
                layout.scanned = true;
            }
        }
        if (layout.slots.empty()) {
            continue;
        }
        const bool has_proj = layout.has_proj;
        const bool has_inv_proj = layout.has_inv_proj;
        if (out_shared_cam != nullptr && !out_shared_cam->valid && has_proj) {
            ExtractSharedCameraSnapshot(*cache, ref, ubo, layout, avail_bytes, out_shared_cam);
        }
        if (ref.for_object_mv_probe && frame > 0) {
            const uint64_t phandle = HandleToU64(ref.pipeline);
            auto oit = cache->obj_mv_layouts.find(phandle);
            if (oit == cache->obj_mv_layouts.end() || !oit->second.valid) {
                std::vector<CandidateMatrixSample> now_samples;
                for (const MatrixSlot& slot : layout.slots) {
                    const bool is_vp = slot.kind == SlotKind::kViewProj ||
                                       (!has_inv_proj && slot.kind == SlotKind::kProj);
                    if (!is_vp ||
                        static_cast<VkDeviceSize>(slot.byte_offset) + 64 > avail_bytes) {
                        continue;
                    }
                    CandidateMatrixSample samp{};
                    samp.byte_offset = slot.byte_offset;
                    samp.transposed = slot.transposed;
                    std::memcpy(samp.m, ubo.mapped_ptr + slot.byte_offset, 64);
                    OriginalOf(*cache, SavedSlotKey(ubo.buffer, ubo.offset, slot.byte_offset),
                               samp.m);
                    if (IsFinitePlausible(samp.m) && !IsIdentity4x4(samp.m)) {
                        now_samples.push_back(samp);
                    }
                }
                if (now_samples.size() >= 2) {
                    ObjectMvBindingHistory& hist = cache->obj_mv_history[key];
                    if (!hist.samples.empty() && frame > hist.last_frame) {
                        // Cross-frame temporal continuity check: slot `b` on frame `t` must match
                        // slot `a` from frame `t-1` (`prev[t] == cur[t-1]`), while `cur[t]` has
                        // actually changed (`cur[t] != cur[t-1]`), proving both role and order.
                        int matched_cur = -1;
                        int matched_prev = -1;
                        for (size_t a = 0; a < now_samples.size() && matched_cur < 0; ++a) {
                            const CandidateMatrixSample* prev_a = nullptr;
                            for (const auto& ps : hist.samples) {
                                if (ps.byte_offset == now_samples[a].byte_offset &&
                                    ps.transposed == now_samples[a].transposed) {
                                    prev_a = &ps;
                                    break;
                                }
                            }
                            if (prev_a == nullptr ||
                                ApproxEqualMatrix4x4(now_samples[a].m, prev_a->m, 1e-5f, 1e-6f)) {
                                continue;
                            }
                            for (size_t b = 0; b < now_samples.size(); ++b) {
                                if (a == b ||
                                    now_samples[b].transposed != now_samples[a].transposed) {
                                    continue;
                                }
                                if (ApproxEqualMatrix4x4(now_samples[b].m, prev_a->m)) {
                                    matched_cur = static_cast<int>(a);
                                    matched_prev = static_cast<int>(b);
                                    break;
                                }
                            }
                        }
                        if (matched_cur >= 0 && matched_prev >= 0) {
                            ObjectMvLayout omv;
                            omv.valid = true;
                            omv.set = ref.set;
                            omv.binding = ref.binding;
                            omv.cur_byte_offset =
                                now_samples[static_cast<size_t>(matched_cur)].byte_offset;
                            omv.prev_byte_offset =
                                now_samples[static_cast<size_t>(matched_prev)].byte_offset;
                            omv.transposed =
                                now_samples[static_cast<size_t>(matched_cur)].transposed;
                            cache->obj_mv_layouts[phandle] = omv;
                            g_state_epoch.fetch_add(1, std::memory_order_release);
                            Log("bine-shader-mods: obj_mv: verified cross-frame pipe=0x%llx s%u:b%u cur=0x%x prev=0x%x trans=%d\n",
                                static_cast<unsigned long long>(phandle), omv.set, omv.binding,
                                omv.cur_byte_offset, omv.prev_byte_offset, omv.transposed ? 1 : 0);
                        }
                    }
                    if (frame != hist.last_frame) {
                        hist.last_frame = frame;
                        hist.samples = std::move(now_samples);
                    }
                }
            }
            // Cross-frame BDA kinematic history fallback for single-MVP & bone-palette shaders
            // that do not carry a previous-frame matrix inside the UBO (Item 13).
            oit = cache->obj_mv_layouts.find(phandle);
            const auto hint_it = cache->pipe_hints.find(phandle);
            const bool skip_omv = hint_it != cache->pipe_hints.end() &&
                                  (hint_it->second.is_skybox || hint_it->second.is_ui2d);
            const bool is_kinematic_active =
                oit != cache->obj_mv_layouts.end() && oit->second.valid &&
                oit->second.use_kinematic_bda && oit->second.set == ref.set &&
                oit->second.binding == ref.binding;
            const bool can_try_kinematic =
                KinematicHistoryEnabled() && ubo.is_host_cached && !skip_omv &&
                (is_kinematic_active || oit == cache->obj_mv_layouts.end() || !oit->second.valid);
            if (can_try_kinematic) {
                uint32_t pick_off = UINT32_MAX;
                bool pick_trans = false;
                if (is_kinematic_active) {
                    pick_off = oit->second.cur_byte_offset;
                    pick_trans = oit->second.transposed;
                } else if (hint_it != cache->pipe_hints.end() && hint_it->second.has_camera &&
                           hint_it->second.camera_set == ref.set &&
                           hint_it->second.camera_binding == ref.binding) {
                    pick_off = hint_it->second.camera_byte_offset;
                    pick_trans = hint_it->second.camera_row_major;
                } else {
                    for (const MatrixSlot& slot : layout.slots) {
                        if (slot.kind == SlotKind::kViewProj) {
                            pick_off = slot.byte_offset;
                            pick_trans = slot.transposed;
                            break;
                        }
                    }
                }
                if (pick_off != UINT32_MAX &&
                    static_cast<VkDeviceSize>(pick_off) + 64 <= avail_bytes) {
                    alignas(16) float raw_cur[16];
                    std::memcpy(raw_cur, ubo.mapped_ptr + pick_off, 64);
                    alignas(16) float orig_cur[16];
                    std::memcpy(orig_cur, raw_cur, 64);
                    OriginalOf(*cache, SavedSlotKey(ubo.buffer, ubo.offset, pick_off), orig_cur);
                    alignas(16) float cm_cur[16];
                    if (pick_trans) {
                        Transpose4x4(orig_cur, cm_cur);
                    } else {
                        std::memcpy(cm_cur, orig_cur, 64);
                    }
                    if (IsFinitePlausible(cm_cur) && !IsIdentity4x4(cm_cur)) {
                        if (cache->kin_table_frame != frame) {
                            cache->kin_table_frame = frame;
                            cache->kin_frame_entries.clear();
                            cache->kin_frame_bones.clear();
                        }
                        KinematicBindingTimeline& tl = cache->kin_timelines[key];
                        if (tl.cur_frame != frame) {
                            if (tl.cur_frame != 0 && tl.cur_frame < frame) {
                                tl.prev_frame = tl.cur_frame;
                                tl.prev_draws = std::move(tl.cur_draws);
                            }
                            tl.cur_frame = frame;
                            tl.cur_draws.clear();
                        }
                        KinematicDrawSample cur_ds{};
                        cur_ds.byte_offset = pick_off;
                        cur_ds.transposed = pick_trans;
                        std::memcpy(cur_ds.cm, cm_cur, 64);

                        // Capture companion bone-palette UBO slice if bound on this pipeline.
                        if (hint_it != cache->pipe_hints.end() &&
                            hint_it->second.has_bone_palette &&
                            !hint_it->second.bone_is_buffer_srv &&
                            hint_it->second.bone_stride >= 64) {
                            for (size_t bi = 0; bi < refs.size(); ++bi) {
                                if (refs[bi].pipeline != ref.pipeline ||
                                    refs[bi].set != hint_it->second.bone_set ||
                                    refs[bi].binding != hint_it->second.bone_binding) {
                                    continue;
                                }
                                const auto& bubo = resolved[bi];
                                if (bubo.buffer == VK_NULL_HANDLE || bubo.mapped_ptr == nullptr ||
                                    !bubo.is_host_cached ||
                                    bubo.range <= hint_it->second.bone_byte_offset + 64) {
                                    continue;
                                }
                                const VkDeviceSize bone_avail =
                                    bubo.range - hint_it->second.bone_byte_offset;
                                const uint32_t max_bones = std::min<uint32_t>(
                                    static_cast<uint32_t>(bone_avail / hint_it->second.bone_stride),
                                    128u);
                                cur_ds.bone_count = max_bones;
                                cur_ds.bones_cm_vec4.resize(static_cast<size_t>(max_bones) * 16u);
                                for (uint32_t b = 0; b < max_bones; ++b) {
                                    const uint8_t* src_b =
                                        bubo.mapped_ptr + hint_it->second.bone_byte_offset +
                                        static_cast<size_t>(b) * hint_it->second.bone_stride;
                                    float raw_bm[16];
                                    std::memcpy(raw_bm, src_b, 64);
                                    if (pick_trans) {
                                        Transpose4x4(raw_bm,
                                                     &cur_ds.bones_cm_vec4[static_cast<size_t>(b) * 16u]);
                                    } else {
                                        std::memcpy(&cur_ds.bones_cm_vec4[static_cast<size_t>(b) * 16u],
                                                    raw_bm, 64);
                                    }
                                }
                                break;
                            }
                        }

                        if (!tl.prev_draws.empty() && tl.prev_frame + 1 == frame) {
                            float best_dist = 0.35f;
                            const KinematicDrawSample* best_prev = nullptr;
                            for (const KinematicDrawSample& pds : tl.prev_draws) {
                                if (pds.byte_offset != pick_off || pds.transposed != pick_trans) {
                                    continue;
                                }
                                const float dist = RelativeFrobeniusDiff4x4(cm_cur, pds.cm);
                                if (dist < best_dist) {
                                    best_dist = dist;
                                    best_prev = &pds;
                                }
                            }
                            if (best_prev != nullptr) {
                                if (!is_kinematic_active &&
                                    (oit == cache->obj_mv_layouts.end() || !oit->second.valid) &&
                                    best_dist > 1e-5f) {
                                    ObjectMvLayout komv{};
                                    komv.valid = true;
                                    komv.use_kinematic_bda = true;
                                    komv.set = ref.set;
                                    komv.binding = ref.binding;
                                    komv.cur_byte_offset = pick_off;
                                    komv.transposed = pick_trans;
                                    if (hint_it != cache->pipe_hints.end() &&
                                        hint_it->second.has_bone_palette &&
                                        !hint_it->second.bone_is_buffer_srv) {
                                        komv.has_bone_palette = true;
                                        komv.bone_set = hint_it->second.bone_set;
                                        komv.bone_binding = hint_it->second.bone_binding;
                                        komv.bone_byte_offset = hint_it->second.bone_byte_offset;
                                        komv.bone_stride = hint_it->second.bone_stride;
                                    }
                                    cache->obj_mv_layouts[phandle] = komv;
                                    g_state_epoch.fetch_add(1, std::memory_order_release);
                                }
                                if (cache->kin_frame_entries.size() < DrsHeap::kMaxKinematicEntries) {
                                    const uint64_t h64 = DrsHeap::HashDescriptorWords64(
                                        reinterpret_cast<const uint32_t*>(ubo.mapped_ptr + pick_off),
                                        16u);
                                    const uint32_t h_lo = static_cast<uint32_t>(h64 & 0xffffffffull);
                                    const uint32_t h_hi = static_cast<uint32_t>(h64 >> 32);
                                    bool dup = false;
                                    for (const auto& ex : cache->kin_frame_entries) {
                                        if (ex.hash_lo == h_lo && ex.hash_hi == h_hi) {
                                            dup = true;
                                            break;
                                        }
                                    }
                                    if (!dup) {
                                        DrsHeap::KinematicHistoryEntry kent{};
                                        kent.hash_lo = h_lo;
                                        kent.hash_hi = h_hi;
                                        std::memcpy(kent.prev_m, best_prev->cm, 64);
                                        if (apply_patch &&
                                            (cached_jx_ndc != 0.0f || cached_jy_ndc != 0.0f)) {
                                            for (int col = 0; col < 4; ++col) {
                                                const float w = kent.prev_m[col * 4 + 3];
                                                if (w != 0.0f) {
                                                    kent.prev_m[col * 4 + 0] += w * cached_jx_ndc;
                                                    kent.prev_m[col * 4 + 1] += w * cached_jy_ndc;
                                                }
                                            }
                                        }
                                        if (best_prev->bone_count > 0 &&
                                            (cache->kin_frame_bones.size() / 4u) +
                                                    best_prev->bone_count * 4u <=
                                                DrsHeap::kMaxKinematicBoneVec4s) {
                                            kent.bone_vec4_offset = static_cast<uint32_t>(
                                                cache->kin_frame_bones.size() / 4u);
                                            kent.bone_count = best_prev->bone_count;
                                            cache->kin_frame_bones.insert(
                                                cache->kin_frame_bones.end(),
                                                best_prev->bones_cm_vec4.begin(),
                                                best_prev->bones_cm_vec4.end());
                                        }
                                        cache->kin_frame_entries.push_back(kent);
                                    }
                                }
                            }
                        }
                        if (tl.cur_draws.size() < 64u) {
                            tl.cur_draws.push_back(std::move(cur_ds));
                        }
                    }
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

        const SliceKey skey{HandleToU64(ubo.buffer), static_cast<uint64_t>(ubo.offset)};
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
            const uint64_t pre_h64 = DrsHeap::HashDescriptorWords64(
                reinterpret_cast<const uint32_t*>(ubo.mapped_ptr + slot.byte_offset), 16u);
            std::memcpy(ubo.mapped_ptr + slot.byte_offset, out_m, 64);
            RememberWrite(*cache, saved_key, local_m, out_m);
            if (cache->kin_table_frame == frame && !cache->kin_frame_entries.empty()) {
                const uint32_t pre_lo = static_cast<uint32_t>(pre_h64 & 0xffffffffull);
                const uint32_t pre_hi = static_cast<uint32_t>(pre_h64 >> 32);
                const uint64_t post_h64 = DrsHeap::HashDescriptorWords64(
                    reinterpret_cast<const uint32_t*>(out_m), 16u);
                for (auto& ke : cache->kin_frame_entries) {
                    if (ke.hash_lo == pre_lo && ke.hash_hi == pre_hi) {
                        ke.hash_lo = static_cast<uint32_t>(post_h64 & 0xffffffffull);
                        ke.hash_hi = static_cast<uint32_t>(post_h64 >> 32);
                    }
                }
            }
        }
    }

    if (cache->kin_table_frame == frame && !cache->kin_frame_entries.empty()) {
        DrsHeap::WriteKinematicHistory(
            device, cache->kin_frame_entries.data(),
            static_cast<uint32_t>(cache->kin_frame_entries.size()),
            cache->kin_frame_bones.empty() ? nullptr : cache->kin_frame_bones.data(),
            static_cast<uint32_t>(cache->kin_frame_bones.size() / 4u));
    }

    if (out_shared_cam != nullptr && out_shared_cam->valid) {
        if (out_shared_cam->scene_frame == 0) {
            out_shared_cam->scene_frame = frame;
        }
        frame_state->camera_key = SharedCameraKey{out_shared_cam->pipeline, out_shared_cam->set,
                                                  out_shared_cam->binding, true};
        frame_state->camera_frame = frame;
        frame_state->camera_found = true;
    }
}

void RegisterPipelineSemantics(VkDevice device, VkPipeline pipeline,
                               const PipelineSemanticsHint& hint) {
    if (device == VK_NULL_HANDLE || pipeline == VK_NULL_HANDLE) {
        return;
    }
    DeviceCache* cache = CacheFor(device, true);
    if (cache == nullptr) {
        return;
    }
    const uint64_t handle = HandleToU64(pipeline);
    std::scoped_lock guard{cache->mutex};
    cache->pipe_hints[handle] = hint;
    if (hint.is_skybox || hint.is_ui2d) {
        cache->obj_mv_probe_counts[handle] = kMaxObjectMvProbeFrames;
        g_state_epoch.fetch_add(1, std::memory_order_release);
        return;
    }
    if (hint.has_camera && hint.has_prev_camera &&
        hint.camera_set == hint.prev_camera_set &&
        hint.camera_binding == hint.prev_camera_binding &&
        hint.camera_byte_offset != hint.prev_camera_byte_offset) {
        ObjectMvLayout omv{};
        omv.valid = true;
        omv.use_kinematic_bda = false;
        omv.set = hint.camera_set;
        omv.binding = hint.camera_binding;
        omv.cur_byte_offset = hint.camera_byte_offset;
        omv.prev_byte_offset = hint.prev_camera_byte_offset;
        omv.transposed = hint.camera_row_major;
        cache->obj_mv_layouts[handle] = omv;
    }
    g_state_epoch.fetch_add(1, std::memory_order_release);
}

uint64_t StateEpoch() noexcept {
    return g_state_epoch.load(std::memory_order_acquire);
}

void QueryPipelineFastObjMv(VkDevice device, VkPipeline pipeline, PipelineFastObjMvInfo* out) {
    if (out == nullptr) {
        return;
    }
    *out = PipelineFastObjMvInfo{};
    out->epoch = g_state_epoch.load(std::memory_order_acquire);
    if (pipeline == VK_NULL_HANDLE) {
        out->is_probed = true;
        return;
    }
    DeviceCache* cache = CacheFor(device, false);
    if (cache == nullptr) {
        return;
    }
    const uint64_t handle = HandleToU64(pipeline);
    const bool kin_enabled = KinematicHistoryEnabled();
    std::scoped_lock guard{cache->mutex};
    out->epoch = g_state_epoch.load(std::memory_order_acquire);
    const auto it = cache->obj_mv_layouts.find(handle);
    if (it != cache->obj_mv_layouts.end() && it->second.valid) {
        out->has_valid_layout = true;
        out->layout = it->second;
        out->is_probed = true;
        out->needs_kinematic_feed = kin_enabled && it->second.use_kinematic_bda;
        return;
    }
    const auto hit = cache->pipe_hints.find(handle);
    if (hit != cache->pipe_hints.end() && (hit->second.is_skybox || hit->second.is_ui2d)) {
        out->is_probed = true;
        return;
    }
    const auto cit = cache->obj_mv_probe_counts.find(handle);
    out->is_probed = (cit != cache->obj_mv_probe_counts.end() &&
                      cit->second >= kMaxObjectMvProbeFrames);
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
    const auto it = cache->obj_mv_layouts.find(HandleToU64(pipeline));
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
    const uint64_t handle = HandleToU64(pipeline);
    std::scoped_lock guard{cache->mutex};
    const auto it = cache->obj_mv_layouts.find(handle);
    if (it != cache->obj_mv_layouts.end() && it->second.valid) {
        return true;
    }
    const auto hit = cache->pipe_hints.find(handle);
    if (hit != cache->pipe_hints.end() && (hit->second.is_skybox || hit->second.is_ui2d)) {
        return true;
    }
    const auto cit = cache->obj_mv_probe_counts.find(handle);
    return cit != cache->obj_mv_probe_counts.end() && cit->second >= kMaxObjectMvProbeFrames;
}

bool KinematicHistoryEnabled() {
    static const bool enabled = [] {
        const char* val =
            ImplicitProfile::Lookup("BINE_DRS_KINEMATIC_HISTORY", "drs_kinematic_history");
        return val != nullptr && std::strcmp(val, "1") == 0;
    }();
    return enabled;
}

bool NeedsKinematicHistoryFeed(VkDevice device, VkPipeline pipeline) {
    if (!KinematicHistoryEnabled() || pipeline == VK_NULL_HANDLE) {
        return false;
    }
    DeviceCache* cache = CacheFor(device, false);
    if (cache == nullptr) {
        return false;
    }
    const uint64_t handle = HandleToU64(pipeline);
    std::scoped_lock guard{cache->mutex};
    const auto it = cache->obj_mv_layouts.find(handle);
    return it != cache->obj_mv_layouts.end() && it->second.valid && it->second.use_kinematic_bda;
}

void ForgetPipeline(VkDevice device, VkPipeline pipeline) {
    if (pipeline == VK_NULL_HANDLE) {
        return;
    }
    DeviceCache* cache = CacheFor(device, false);
    if (cache == nullptr) {
        return;
    }
    const uint64_t handle = HandleToU64(pipeline);
    std::scoped_lock guard{cache->mutex};
    for (auto it = cache->layouts.begin(); it != cache->layouts.end();) {
        if (it->first.pipeline == handle) {
            it = cache->layouts.erase(it);
        } else {
            ++it;
        }
    }
    for (auto hit = cache->obj_mv_history.begin(); hit != cache->obj_mv_history.end();) {
        if (hit->first.pipeline == handle) {
            hit = cache->obj_mv_history.erase(hit);
        } else {
            ++hit;
        }
    }
    for (auto kit = cache->kin_timelines.begin(); kit != cache->kin_timelines.end();) {
        if (kit->first.pipeline == handle) {
            kit = cache->kin_timelines.erase(kit);
        } else {
            ++kit;
        }
    }
    cache->pipe_hints.erase(handle);
    cache->obj_mv_layouts.erase(handle);
    cache->obj_mv_probe_counts.erase(handle);
    cache->obj_mv_last_probe_frame.erase(handle);
    g_state_epoch.fetch_add(1, std::memory_order_release);
}

void ForgetDevice(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    std::scoped_lock guard{g_devices_mutex};
    g_devices.erase(device);
    g_state_epoch.fetch_add(1, std::memory_order_release);
}

} // namespace BineShaderMods::DrsProjJitter
