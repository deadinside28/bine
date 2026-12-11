// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT

#include "drs_cbv_census.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "drs_heap.h"
#include "drs_profile.h"
#include "layer_state.h"
#include "synthesized_upscale.h"

namespace BineShaderMods::DrsCbvCensus {
namespace {

constexpr VkDeviceSize kMaxSliceReadBytes = 16384;

struct SliceKey {
    uint64_t buffer = 0;
    uint64_t offset = 0;
    bool operator==(const SliceKey& o) const { return buffer == o.buffer && offset == o.offset; }
};

struct SliceKeyHash {
    size_t operator()(const SliceKey& k) const noexcept {
        size_t h = std::hash<uint64_t>{}(k.buffer);
        h ^= std::hash<uint64_t>{}(k.offset) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct ResolvedRef {
    uint32_t set = 0;
    uint32_t binding = 0;
    uint32_t slice_id = UINT32_MAX;
    bool resolved = false;
};

struct SubmittedPass {
    bool is_compute = false;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth_z = 1;
    uint32_t flags = 0;
    uint32_t draws = 0;
    uint64_t first_fs_hash = 0;
    std::vector<ResolvedRef> refs;
};

struct SliceData {
    uint32_t id = 0;
    uint64_t buffer = 0;
    uint64_t offset = 0;
    uint64_t range = 0;
    bool read_ok = false;
    std::vector<uint8_t> bytes;
    std::vector<uint32_t> pass_indices;
    uint32_t ref_count = 0;
};

struct CensusSession {
    std::mutex mutex;
    bool active = false;
    VkDevice device = VK_NULL_HANDLE;
    uint64_t target_frame = 0;
    uint32_t total_refs = 0;
    std::vector<SubmittedPass> passes;
    std::vector<SliceData> slices;
    std::unordered_map<SliceKey, uint32_t, SliceKeyHash> slice_map;
    std::vector<std::array<float, 16>> prev_census_matrices;
};

// Published in detail::detail::g_active.
std::atomic<uint64_t> g_target_frame{0};
std::atomic<uint64_t> g_last_poll_ns{0};

CensusSession& Session() {
    static CensusSession s;
    return s;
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

bool MatricesEqual(const float a[16], const float b[16]) {
    for (int i = 0; i < 16; ++i) {
        if (std::fabs(a[i] - b[i]) > 1e-5f) {
            return false;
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

enum class MatClass : uint8_t {
    kNone = 0,
    kProj,
    kViewProj,
    kView,
    kInvProj,
    kInvViewProj,
    kInvView,
};

struct FoundMatrix {
    uint32_t offset = 0;
    bool row_major = false;
    MatClass cls = MatClass::kNone;
    bool prev_frame = false;
    bool matches_cam = false;
    std::array<float, 16> cm{};
};

struct FoundScreenVec {
    uint32_t offset = 0;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};

struct SliceAnalysis {
    std::vector<FoundMatrix> matrices;
    std::vector<FoundScreenVec> screen_vecs;
};

const char* ClassName(MatClass c) {
    switch (c) {
        case MatClass::kProj:
            return "P";
        case MatClass::kViewProj:
            return "VP";
        case MatClass::kView:
            return "V";
        case MatClass::kInvProj:
            return "invP";
        case MatClass::kInvViewProj:
            return "invVP";
        case MatClass::kInvView:
            return "invV";
        default:
            return "?";
    }
}

std::string OutputFilePath(uint64_t frame) {
    char filename[64];
    std::snprintf(filename, sizeof(filename), "cbv_census_%llu.txt",
                  static_cast<unsigned long long>(frame));
    const char* log_env = std::getenv("BINE_SHADER_MODS_LOG");
    if (log_env != nullptr && log_env[0] != '\0') {
        std::string log_path{log_env};
        const size_t slash = log_path.find_last_of('/');
        if (slash != std::string::npos) {
            return log_path.substr(0, slash + 1) + filename;
        }
        return filename;
    }
    return DrsProfile::RuntimeFilePath(filename);
}

std::string FormatFlags(uint32_t flags) {
    std::string out;
    auto add = [&](uint32_t bit, const char* name) {
        if ((flags & bit) == 0) {
            return;
        }
        if (!out.empty()) {
            out += ',';
        }
        out += name;
    };
    add(kFlagDrs, "drs");
    add(kFlagScene, "scene");
    add(kFlagMrt, "mrt");
    add(kFlagDepth, "depth");
    add(kFlagSwap, "swap");
    add(kFlagHdr, "hdr");
    add(kFlagUiSplit, "ui_split");
    return out;
}

} // namespace

void PollTrigger(VkDevice device, uint64_t target_frame) {
    if (device == VK_NULL_HANDLE || detail::g_active.load(std::memory_order_relaxed)) {
        return;
    }
    const uint64_t now = DrsProfile::NowNs();
    const uint64_t last = g_last_poll_ns.load(std::memory_order_relaxed);
    if (last != 0 && now - last < 250000000ull) {
        return;
    }
    g_last_poll_ns.store(now, std::memory_order_relaxed);
    static const std::string path = DrsProfile::RuntimeFilePath("cbv_census");
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) {
        return;
    }
    (void)::unlink(path.c_str());

    CensusSession& s = Session();
    std::scoped_lock guard{s.mutex};
    if (s.active) {
        return;
    }
    s.active = true;
    s.device = device;
    s.target_frame = target_frame;
    s.total_refs = 0;
    s.passes.clear();
    s.slices.clear();
    s.slice_map.clear();
    g_target_frame.store(target_frame, std::memory_order_release);
    detail::g_active.store(true, std::memory_order_release);
    Log("bine-shader-mods: cbv_census: armed for frame %llu\n",
        static_cast<unsigned long long>(target_frame));
}

namespace detail {
std::atomic<bool> g_active{false};

bool IsCapturingSlow(VkDevice device, uint64_t frame) {
    if (device == VK_NULL_HANDLE || !g_active.load(std::memory_order_acquire) ||
        g_target_frame.load(std::memory_order_relaxed) != frame) {
        return false;
    }
    CensusSession& s = Session();
    std::scoped_lock guard{s.mutex};
    return s.active && s.device == device && s.target_frame == frame;
}
} // namespace detail

void AddUniqueUboRef(PassCapture* pass, uint32_t* total_refs, const UboRefCapture& ref) {
    if (pass == nullptr || total_refs == nullptr || *total_refs >= kMaxCensusUboRefs) {
        return;
    }
    for (const UboRefCapture& e : pass->ubo_refs) {
        if (e.set == ref.set && e.binding == ref.binding && e.is_heap_push == ref.is_heap_push &&
            e.heap_base == ref.heap_base && e.heap_byte_offset == ref.heap_byte_offset &&
            e.push_addr == ref.push_addr) {
            return;
        }
    }
    pass->ubo_refs.push_back(ref);
    ++(*total_refs);
}

void SubmitCommandBuffer(VkDevice device, uint64_t frame, const std::vector<PassCapture>& passes) {
    if (passes.empty() || !detail::g_active.load(std::memory_order_acquire)) {
        return;
    }
    CensusSession& s = Session();
    std::scoped_lock guard{s.mutex};
    if (!s.active || s.device != device || s.target_frame != frame) {
        return;
    }

    for (const PassCapture& p : passes) {
        if (s.total_refs >= kMaxCensusUboRefs && p.ubo_refs.empty()) {
            // Still record pass structure even if ref cap reached.
        }
        const uint32_t pass_idx = static_cast<uint32_t>(s.passes.size()) + 1u;
        SubmittedPass sp;
        sp.is_compute = p.is_compute;
        sp.width = p.width;
        sp.height = p.height;
        sp.depth_z = p.depth_z;
        sp.flags = p.flags;
        sp.draws = p.draws;
        sp.first_fs_hash = p.first_fs_hash;

        std::vector<size_t> heap_indices;
        std::vector<DrsHeap::HeapUboDescriptorQuery> heap_queries;
        std::vector<size_t> push_indices;
        std::vector<uint64_t> push_addrs;

        const size_t n_refs = p.ubo_refs.size();
        sp.refs.resize(n_refs);
        for (size_t i = 0; i < n_refs; ++i) {
            sp.refs[i].set = p.ubo_refs[i].set;
            sp.refs[i].binding = p.ubo_refs[i].binding;
            if (p.ubo_refs[i].is_heap_push) {
                heap_indices.push_back(i);
                heap_queries.push_back(DrsHeap::HeapUboDescriptorQuery{
                    p.ubo_refs[i].heap_base, p.ubo_refs[i].heap_byte_offset});
            } else {
                push_indices.push_back(i);
                push_addrs.push_back(p.ubo_refs[i].push_addr);
            }
        }

        auto attach_slice = [&](size_t ref_idx, VkBuffer buf, VkDeviceSize off, VkDeviceSize rng) {
            if (buf == VK_NULL_HANDLE || rng == 0) {
                return;
            }
            const SliceKey key{reinterpret_cast<uint64_t>(buf), static_cast<uint64_t>(off)};
            uint32_t sid = 0;
            const auto it = s.slice_map.find(key);
            if (it == s.slice_map.end()) {
                if (s.total_refs >= kMaxCensusUboRefs) {
                    return;
                }
                sid = static_cast<uint32_t>(s.slices.size());
                SliceData sd;
                sd.id = sid;
                sd.buffer = key.buffer;
                sd.offset = key.offset;
                sd.range = static_cast<uint64_t>(rng);
                const VkDeviceSize read_cap = std::min<VkDeviceSize>(rng, kMaxSliceReadBytes);
                sd.read_ok = DrsHeap::ReadMappedBufferBytes(device, buf, off, read_cap, &sd.bytes);
                sd.pass_indices.push_back(pass_idx);
                sd.ref_count = 1;
                s.slices.push_back(std::move(sd));
                s.slice_map.emplace(key, sid);
                ++s.total_refs;
            } else {
                sid = it->second;
                SliceData& sd = s.slices[sid];
                ++sd.ref_count;
                if (sd.pass_indices.empty() || sd.pass_indices.back() != pass_idx) {
                    sd.pass_indices.push_back(pass_idx);
                }
            }
            sp.refs[ref_idx].slice_id = sid;
            sp.refs[ref_idx].resolved = true;
        };

        for (size_t off = 0; off < heap_queries.size(); off += 32) {
            const size_t batch = std::min<size_t>(32, heap_queries.size() - off);
            std::array<DrsHeap::ResolvedHeapUbo, 32> resolved{};
            DrsHeap::ResolveHeapUboDescriptors(device, heap_queries.data() + off, batch,
                                               resolved.data());
            for (size_t j = 0; j < batch; ++j) {
                attach_slice(heap_indices[off + j], resolved[j].buffer, resolved[j].offset,
                             resolved[j].range);
            }
        }

        if (!push_addrs.empty()) {
            std::vector<DrsHeap::ResolvedBufferAddress> resolved(push_addrs.size());
            DrsHeap::ResolveBufferAddresses(device, push_addrs.data(), push_addrs.size(),
                                            resolved.data());
            for (size_t j = 0; j < push_addrs.size(); ++j) {
                if (resolved[j].buffer != VK_NULL_HANDLE &&
                    resolved[j].offset < resolved[j].buffer_size) {
                    const VkDeviceSize rng =
                        std::min<VkDeviceSize>(resolved[j].buffer_size - resolved[j].offset, 65536);
                    attach_slice(push_indices[j], resolved[j].buffer, resolved[j].offset, rng);
                }
            }
        }

        s.passes.push_back(std::move(sp));
    }
}

void FinishFrameAndDump(VkDevice device, uint64_t presented_frame, uint32_t display_w,
                        uint32_t display_h, uint32_t render_w, uint32_t render_h) {
    if (!detail::g_active.load(std::memory_order_acquire) ||
        g_target_frame.load(std::memory_order_relaxed) != presented_frame) {
        return;
    }

    std::vector<SubmittedPass> passes;
    std::vector<SliceData> slices;
    std::vector<std::array<float, 16>> prev_matrices;
    uint32_t total_refs = 0;
    {
        CensusSession& s = Session();
        std::scoped_lock guard{s.mutex};
        if (!s.active || s.device != device || s.target_frame != presented_frame) {
            return;
        }
        passes = std::move(s.passes);
        slices = std::move(s.slices);
        prev_matrices = s.prev_census_matrices;
        total_refs = s.total_refs;
        s.active = false;
        s.device = VK_NULL_HANDLE;
        s.target_frame = 0;
        s.slice_map.clear();
        detail::g_active.store(false, std::memory_order_release);
        g_target_frame.store(0, std::memory_order_release);
    }

    float cam_vp[16]{};
    float cam_prev_vp[16]{};
    bool has_cam_prev = false;
    const bool has_cam_vp =
        FramePipeline::Synthesized::LastCameraViewProj(cam_vp, &has_cam_prev, cam_prev_vp);

    // Pass 1: find P, VP, V in each slice.
    std::vector<SliceAnalysis> analyses(slices.size());
    std::vector<std::pair<MatClass, std::array<float, 16>>> primary_matrices;
    std::vector<std::array<float, 16>> new_prev_matrices;

    for (size_t si = 0; si < slices.size(); ++si) {
        const SliceData& sd = slices[si];
        if (!sd.read_ok || sd.bytes.size() < 64) {
            continue;
        }
        const size_t floats = sd.bytes.size() / sizeof(float);
        const auto* fptr = reinterpret_cast<const float*>(sd.bytes.data());

        for (size_t off = 0; off + 16 <= floats; off += 4) {
            float col[16];
            std::memcpy(col, fptr + off, sizeof(col));
            if (!IsFinitePlausible(col) || IsIdentity4x4(col)) {
                continue;
            }
            float row[16];
            Transpose4x4(col, row);

            auto try_primary = [&](const float cm[16], bool is_row) -> bool {
                MatClass cls = MatClass::kNone;
                if (LooksProjection(cm)) {
                    cls = MatClass::kProj;
                } else if (LooksView(cm)) {
                    cls = MatClass::kView;
                } else if (LooksViewProj(cm)) {
                    cls = MatClass::kViewProj;
                }
                if (cls == MatClass::kNone) {
                    return false;
                }
                FoundMatrix fm;
                fm.offset = static_cast<uint32_t>(off * sizeof(float));
                fm.row_major = is_row;
                fm.cls = cls;
                std::memcpy(fm.cm.data(), cm, sizeof(col));
                if (has_cam_vp && MatricesEqual(cm, cam_vp)) {
                    fm.matches_cam = true;
                }
                for (const auto& pm : prev_matrices) {
                    if (MatricesEqual(cm, pm.data())) {
                        fm.prev_frame = true;
                        break;
                    }
                }
                if (!fm.prev_frame && has_cam_prev && MatricesEqual(cm, cam_prev_vp)) {
                    fm.prev_frame = true;
                }
                analyses[si].matrices.push_back(fm);
                primary_matrices.emplace_back(cls, fm.cm);
                new_prev_matrices.push_back(fm.cm);
                return true;
            };

            if (!try_primary(col, false)) {
                (void)try_primary(row, true);
            }
        }

        // Optional screen-size / texel-size vector scan.
        if (display_w > 0 && display_h > 0) {
            auto matches_dim = [&](float w, float h) {
                return (std::fabs(w - static_cast<float>(display_w)) < 0.5f &&
                        std::fabs(h - static_cast<float>(display_h)) < 0.5f) ||
                       (render_w > 0 && render_h > 0 &&
                        std::fabs(w - static_cast<float>(render_w)) < 0.5f &&
                        std::fabs(h - static_cast<float>(render_h)) < 0.5f);
            };
            for (size_t off = 0; off + 4 <= floats; off += 4) {
                const float x = fptr[off];
                const float y = fptr[off + 1];
                const float z = fptr[off + 2];
                const float w = fptr[off + 3];
                if (std::isfinite(x) && std::isfinite(y) && matches_dim(x, y)) {
                    analyses[si].screen_vecs.push_back(
                        FoundScreenVec{static_cast<uint32_t>(off * sizeof(float)), x, y,
                                       std::isfinite(z) ? z : 0.0f, std::isfinite(w) ? w : 0.0f});
                }
            }
        }
    }

    // Pass 2: classify inverses of found P / VP / V matrices.
    for (size_t si = 0; si < slices.size(); ++si) {
        const SliceData& sd = slices[si];
        if (!sd.read_ok || sd.bytes.size() < 64) {
            continue;
        }
        const size_t floats = sd.bytes.size() / sizeof(float);
        const auto* fptr = reinterpret_cast<const float*>(sd.bytes.data());

        for (size_t off = 0; off + 16 <= floats; off += 4) {
            const uint32_t byte_off = static_cast<uint32_t>(off * sizeof(float));
            bool already = false;
            for (const FoundMatrix& fm : analyses[si].matrices) {
                if (fm.offset == byte_off) {
                    already = true;
                    break;
                }
            }
            if (already) {
                continue;
            }
            float col[16];
            std::memcpy(col, fptr + off, sizeof(col));
            if (!IsFinitePlausible(col) || IsIdentity4x4(col)) {
                continue;
            }
            float row[16];
            Transpose4x4(col, row);

            auto try_inv = [&](const float cm[16], bool is_row) -> bool {
                for (const auto& [p_cls, p_mat] : primary_matrices) {
                    if (!IsApproxInverse(cm, p_mat.data())) {
                        continue;
                    }
                    FoundMatrix fm;
                    fm.offset = byte_off;
                    fm.row_major = is_row;
                    fm.cls = (p_cls == MatClass::kProj)
                                 ? MatClass::kInvProj
                                 : (p_cls == MatClass::kViewProj ? MatClass::kInvViewProj
                                                                 : MatClass::kInvView);
                    std::memcpy(fm.cm.data(), cm, sizeof(col));
                    for (const auto& pm : prev_matrices) {
                        if (MatricesEqual(cm, pm.data())) {
                            fm.prev_frame = true;
                            break;
                        }
                    }
                    analyses[si].matrices.push_back(fm);
                    new_prev_matrices.push_back(fm.cm);
                    return true;
                }
                return false;
            };

            if (!try_inv(col, false)) {
                (void)try_inv(row, true);
            }
        }
    }

    {
        CensusSession& s = Session();
        std::scoped_lock guard{s.mutex};
        s.prev_census_matrices = std::move(new_prev_matrices);
    }

    // Summary counts.
    uint32_t p_slices = 0, vp_slices = 0, inv_p_slices = 0, inv_vp_slices = 0, v_slices = 0;
    bool shared_across_passes = false;
    bool per_draw_copies = false;
    std::vector<uint32_t> cam_slice_ids;

    for (size_t si = 0; si < slices.size(); ++si) {
        bool has_p = false, has_vp = false, has_inv_p = false, has_inv_vp = false, has_v = false;
        for (const FoundMatrix& fm : analyses[si].matrices) {
            switch (fm.cls) {
                case MatClass::kProj:
                    has_p = true;
                    break;
                case MatClass::kViewProj:
                    has_vp = true;
                    break;
                case MatClass::kInvProj:
                    has_inv_p = true;
                    break;
                case MatClass::kInvViewProj:
                    has_inv_vp = true;
                    break;
                case MatClass::kView:
                    has_v = true;
                    break;
                default:
                    break;
            }
        }
        p_slices += has_p ? 1 : 0;
        vp_slices += has_vp ? 1 : 0;
        inv_p_slices += has_inv_p ? 1 : 0;
        inv_vp_slices += has_inv_vp ? 1 : 0;
        v_slices += has_v ? 1 : 0;
        if (has_p || has_vp || has_inv_p || has_inv_vp) {
            cam_slice_ids.push_back(static_cast<uint32_t>(si));
            if (slices[si].pass_indices.size() >= 2) {
                shared_across_passes = true;
            }
        }
    }
    for (const SubmittedPass& p : passes) {
        std::unordered_set<uint32_t> cam_slices_in_pass;
        for (const ResolvedRef& r : p.refs) {
            if (!r.resolved || r.slice_id >= analyses.size()) {
                continue;
            }
            for (const FoundMatrix& fm : analyses[r.slice_id].matrices) {
                if (fm.cls == MatClass::kProj || fm.cls == MatClass::kViewProj ||
                    fm.cls == MatClass::kInvProj || fm.cls == MatClass::kInvViewProj) {
                    cam_slices_in_pass.insert(r.slice_id);
                    break;
                }
            }
        }
        if (cam_slices_in_pass.size() > 1) {
            per_draw_copies = true;
        }
    }
    if (!shared_across_passes && (p_slices > 1 || vp_slices > 1)) {
        per_draw_copies = true;
    }

    const std::string out_path = OutputFilePath(presented_frame);
    std::FILE* f = std::fopen(out_path.c_str(), "w");
    if (f == nullptr) {
        Log("bine-shader-mods: cbv_census: failed to open %s for writing\n", out_path.c_str());
        return;
    }

    std::fprintf(f,
                 "# cbv_census frame=%llu display=%ux%u render=%ux%u ubo_refs=%u/%u "
                 "distinct_slices=%zu\n",
                 static_cast<unsigned long long>(presented_frame), display_w, display_h, render_w,
                 render_h, total_refs, kMaxCensusUboRefs, slices.size());
    std::fprintf(f,
                 "# summary: P_slices=%u VP_slices=%u invP_slices=%u invVP_slices=%u V_slices=%u "
                 "shared_across_passes=%d per_draw_copies=%d\n",
                 p_slices, vp_slices, inv_p_slices, inv_vp_slices, v_slices,
                 shared_across_passes ? 1 : 0, per_draw_copies ? 1 : 0);

    for (uint32_t sid : cam_slice_ids) {
        const SliceData& sd = slices[sid];
        std::string pass_list;
        for (size_t i = 0; i < sd.pass_indices.size(); ++i) {
            if (i > 0) {
                pass_list += ',';
            }
            pass_list += std::to_string(sd.pass_indices[i]);
        }
        std::string cls_list;
        for (const FoundMatrix& fm : analyses[sid].matrices) {
            if (!cls_list.empty()) {
                cls_list += ',';
            }
            cls_list += ClassName(fm.cls);
        }
        std::fprintf(f,
                     "# slice_sharing: slice=%u buf=0x%llx off=0x%llx range=%llu passes=[%s] "
                     "classes=[%s]\n",
                     sid, static_cast<unsigned long long>(sd.buffer),
                     static_cast<unsigned long long>(sd.offset),
                     static_cast<unsigned long long>(sd.range), pass_list.c_str(),
                     cls_list.c_str());
    }

    for (size_t pi = 0; pi < passes.size(); ++pi) {
        const SubmittedPass& p = passes[pi];
        const std::string flags_str = FormatFlags(p.flags);
        if (p.is_compute) {
            std::fprintf(f, "PASS %zu comp %ux%ux%u flags=[%s] dispatches=%u cs=%016llx\n",
                         pi + 1, p.width, p.height, p.depth_z, flags_str.c_str(), p.draws,
                         static_cast<unsigned long long>(p.first_fs_hash));
        } else {
            std::fprintf(f, "PASS %zu gfx %ux%u flags=[%s] draws=%u fs=%016llx\n", pi + 1,
                         p.width, p.height, flags_str.c_str(), p.draws,
                         static_cast<unsigned long long>(p.first_fs_hash));
        }

        for (const ResolvedRef& r : p.refs) {
            if (!r.resolved || r.slice_id >= slices.size()) {
                std::fprintf(f, "  UBO s%u:b%u unresolved\n", r.set, r.binding);
                continue;
            }
            const SliceData& sd = slices[r.slice_id];
            const bool is_shared = sd.pass_indices.size() > 1;
            std::fprintf(f,
                         "  UBO s%u:b%u slice=%u buf=0x%llx off=0x%llx range=%llu %s%s\n",
                         r.set, r.binding, sd.id, static_cast<unsigned long long>(sd.buffer),
                         static_cast<unsigned long long>(sd.offset),
                         static_cast<unsigned long long>(sd.range),
                         is_shared ? "shared" : "unique", sd.read_ok ? "" : " unreadable");
            for (const FoundMatrix& fm : analyses[r.slice_id].matrices) {
                std::fprintf(f,
                             "    +0x%04x %s %s%s%s row0=(%.5g, %.5g, %.5g, %.5g)\n",
                             fm.offset, fm.row_major ? "row" : "col", ClassName(fm.cls),
                             fm.prev_frame ? "+prev" : "", fm.matches_cam ? "+cam" : "",
                             fm.cm[0], fm.cm[4], fm.cm[8], fm.cm[12]);
            }
            for (const FoundScreenVec& sv : analyses[r.slice_id].screen_vecs) {
                std::fprintf(f, "    +0x%04x screen_vec=(%.5g, %.5g, %.5g, %.5g)\n",
                             sv.offset, sv.x, sv.y, sv.z, sv.w);
            }
        }
    }

    std::fclose(f);
    Log("bine-shader-mods: cbv_census: wrote %s (passes=%zu slices=%zu P=%u VP=%u invP=%u "
        "invVP=%u)\n",
        out_path.c_str(), passes.size(), slices.size(), p_slices, vp_slices, inv_p_slices,
        inv_vp_slices);
}

void ForgetDevice(VkDevice device) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    CensusSession& s = Session();
    std::scoped_lock guard{s.mutex};
    if (s.device == device) {
        s.active = false;
        s.device = VK_NULL_HANDLE;
        s.target_frame = 0;
        s.passes.clear();
        s.slices.clear();
        s.slice_map.clear();
        detail::g_active.store(false, std::memory_order_release);
        g_target_frame.store(0, std::memory_order_release);
    }
}

} // namespace BineShaderMods::DrsCbvCensus
