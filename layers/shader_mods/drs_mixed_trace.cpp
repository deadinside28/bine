// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: mixed-resolution frame detection and the frame event trace for
// `scale_mode=drs_viewport`.
//
// A frame whose 3D scene is only partly rendered through the compressed viewport mixes
// full-resolution and render-size content: a DRS pass that samples a full-resolution input with
// pixel coordinates reads its top-left 1/scale corner, and the pre-UI upscale then stretches that
// corner over the screen. Such frames are detected here, kept out of the upscaler and vetoed. The
// trace records what every command buffer did per frame so the log shows why a frame mixed.

#include "drs_viewport_internal.h"

#include "drs_profile.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>

namespace BineShaderMods::DrsViewport {
namespace {

struct TraceRecord {
    uint64_t t_us = 0;
    uint64_t cmd = 0;
    uint64_t rec_frame = 0;
    uint64_t cur_frame = 0;
    uint32_t w = 0;
    uint32_t h = 0;
    int32_t fmt = 0;
    uint32_t flags = 0;
    uint32_t arg = 0;
    uint64_t image = 0;
    uint16_t kind = 0;
    uint32_t draws = 0;
    uint32_t depth_test_off = 0;
    uint32_t depth_write_off = 0;
    uint32_t blend0_on = 0;
    uint32_t ui_draws = 0;
    uint32_t role_ui2d_draws = 0;
    uint32_t distinct_pipelines = 0;
    uint32_t first_ui_draw_idx = UINT32_MAX;
    uint64_t first_ui_vs_hash = 0;
    uint64_t first_ui_fs_hash = 0;
    uint64_t first_ui_cat_id = 0;
    static constexpr size_t kMaxTopFs = 12;
    std::array<std::pair<uint64_t, uint32_t>, kMaxTopFs> top_fs{};
    uint8_t top_fs_count = 0;
};

constexpr size_t kTraceCapacity = 2048;
constexpr uint32_t kMaxDumps = 80;
constexpr uint64_t kMinDumpIntervalUs = 1000000;
constexpr size_t kMaxDumpLines = 360;
constexpr size_t kMaxManualDumpLines = 1024;

struct TraceStore {
    std::mutex mutex;
    std::array<TraceRecord, kTraceCapacity> ring{};
    uint64_t count = 0;
    uint64_t last_dump_us = 0;
    uint32_t dumps = 0;
};

TraceStore& Trace() {
    static TraceStore store;
    return store;
}

uint64_t NowUs() {
    static const auto start = std::chrono::steady_clock::now();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                     std::chrono::steady_clock::now() - start)
                                     .count());
}

std::atomic<uint32_t> g_mixed_frames{0};
std::atomic<uint32_t> g_rollovers{0};

const char* KindName(uint16_t kind) {
    switch (kind) {
    case kTraceBeginCb:
        return "BEGIN_CB";
    case kTracePass:
        return "PASS";
    case kTraceDispatch:
        return "DISPATCH";
    case kTraceRollover:
        return "ROLLOVER";
    case kTraceUpscale:
        return "UPSCALE";
    case kTraceUpscaleSkip:
        return "UPSCALE_SKIP";
    case kTraceSubmit:
        return "SUBMIT";
    case kTracePresent:
        return "PRESENT";
    case kTraceMixed:
        return "MIXED";
    case kTraceSample:
        return "SAMPLE";
    case kTraceAdopt:
        return "ADOPT";
    case kTracePassEnd:
        return "PASS_END";
    case kTraceTableDel:
        return "TBL_DEL";
    default:
        return "?";
    }
}

void FormatFlags(uint32_t flags, char* out, size_t size) {
    static constexpr struct {
        uint32_t bit;
        const char* name;
    } kNames[] = {
        {kTfDrs, "drs"},           {kTfDepth, "depth"},         {kTfSwap, "swap"},
        {kTfHdr, "hdr"},           {kTfUiBoundary, "ui"},       {kTfMrt, "mrt"},
        {kTfAlreadyUpscaled, "ups"}, {kTfHadDrsScene, "scene"}, {kTfVetoed, "veto"},
        {kTfFullSceneColor, "fsc"}, {kTfTargetsEligible, "elig"}, {kTfFullSceneDepth, "fsd"},
        {kTfAttachFullres, "att_full"}, {kTfLoadPreserve, "load"}, {kTfMixed, "MIXED"},
        {kTfTouchesDrs, "drs_img"}, {kTfOtherFrame, "other_frame"},
        {kTfPipeUi, "pipe_ui"}, {kTfRpUi, "rp_ui"},
        {kTfOffscreenSdr, "off_sdr"}, {kTfMaySampleLastDrs, "may_drs"},
        {kTfUiNative, "ui_native"},
    };
    size_t pos = 0;
    out[0] = '\0';
    for (const auto& n : kNames) {
        if ((flags & n.bit) == 0) {
            continue;
        }
        const int k = std::snprintf(out + pos, size - pos, "%s%s", pos != 0 ? "," : "", n.name);
        if (k <= 0 || static_cast<size_t>(k) >= size - pos) {
            break;
        }
        pos += static_cast<size_t>(k);
    }
}

} // namespace

const char* MixedKindName(uint8_t kind) {
    switch (kind) {
    case kMixedOverwrite:
        return "overwrite";
    case kMixedAttach:
        return "attach";
    case kMixedSample:
        return "sample";
    case kMixedStorage:
        return "storage";
    case kMixedPersistent:
        return "persistent";
    default:
        return "none";
    }
}

bool MixedGuardEnabled() {
    static const bool enabled = [] {
        const char* value = ImplicitProfile::Lookup("BINE_DRS_MIXED_GUARD", "drs_mixed_guard");
        return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

void NoteMixedLocked(CommandState& cs, DeviceFrameState* ds, VkCommandBuffer cmd, uint8_t kind,
                     uint32_t w, uint32_t h, VkFormat fmt) {
    const bool first = !cs.mixed_res && (ds == nullptr || !ds->mixed_in_frame);
    cs.mixed_res = true;
    if (cs.mixed_kind == kMixedNone) {
        cs.mixed_kind = kind;
    }
    if (ds != nullptr) {
        ds->mixed_in_frame = true;
        if (ds->mixed_kind == kMixedNone) {
            ds->mixed_kind = kind;
        }
    }
    if (!TraceEnabled()) {
        return;
    }
    TraceEvent(kTraceMixed, cmd, cs.recorded_frame, ds != nullptr ? ds->current_frame : 0, w, h,
               fmt, 0, kind);
    if (first) {
        DumpTrace(MixedKindName(kind), cs.recorded_frame);
    }
}

void CheckDrsDrawSamplesFullres(VkCommandBuffer cmd) {
    std::vector<Frames::FrameImage> sampled;
    std::vector<Frames::FrameImage> storage;
    Frames::QueryBoundResources(cmd, false, &sampled, &storage, nullptr, nullptr, nullptr);
    if (sampled.empty()) {
        return;
    }
    GlobalState& state = State();
    std::scoped_lock guard{state.mutex};
    std::unique_lock<std::mutex> cmd_guard;
    CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
    if (cs == nullptr || !cs->in_drs_pass || cs->mixed_res || cs->device == VK_NULL_HANDLE) {
        return;
    }
    DeviceFrameState& ds = FrameStateForLocked(state, cs->device);
    if (cs->recorded_frame != 0 && cs->recorded_frame != ds.current_frame) {
        return;
    }
    for (const Frames::FrameImage& img : sampled) {
        if (ds.fullres_images.count(img.image) != 0) {
            NoteMixedLocked(*cs, &ds, cmd, kMixedSample, img.width, img.height, img.format);
            return;
        }
    }
}

void PassivePersistentCheck(VkCommandBuffer cmd) {
    std::vector<Frames::FrameImage> sampled;
    std::vector<Frames::FrameImage> storage;
    Frames::QueryBoundResources(cmd, false, &sampled, &storage, nullptr, nullptr, nullptr);
    if (sampled.empty()) {
        return;
    }
    VkDevice device = VK_NULL_HANDLE;
    VkImage hit = VK_NULL_HANDLE;
    {
        GlobalState& state = State();
        std::scoped_lock guard{state.mutex};
        std::unique_lock<std::mutex> cmd_guard;
        CommandState* cs = LockCommandState(state, cmd, &cmd_guard, false);
        if (cs == nullptr || cs->device == VK_NULL_HANDLE) {
            return;
        }
        device = cs->device;
        const DeviceFrameState& ds = FrameStateForLocked(state, device);
        for (const Frames::FrameImage& img : sampled) {
            if (ds.persistent_images.count(img.image) != 0) {
                hit = img.image;
                break;
            }
        }
    }
    if (hit != VK_NULL_HANDLE) {
        Verdict::NoteMixedPersistentSeen(device);
    }
}

void MergePendingPersistentLocked(CommandState& cs, DeviceFrameState& ds) {
    if (cs.pending_persistent_image == VK_NULL_HANDLE) {
        return;
    }
    // Bounded: a game that keeps creating such images must not grow the set without limit.
    if (ds.persistent_images.size() >= 32) {
        ds.persistent_images.clear();
    }
    ds.persistent_images.insert(cs.pending_persistent_image);
    cs.pending_persistent_image = VK_NULL_HANDLE;
}

void AdoptCurrentFrameLocked(CommandState& cs, DeviceFrameState& ds) {
    // Only a command buffer begun after the frame's swapchain pass (so it cannot hold that
    // frame's scene) and without scene work of its own is the next frame's: DXVK records the next
    // frame's shadow maps into it before a scene pass in another command buffer rolls the frame
    // over. Left on the old number, its later scene passes mix two frames' DRS state.
    if (!cs.began_after_swapchain || cs.recorded_frame == 0 ||
        cs.recorded_frame >= ds.current_frame || cs.had_drs_scene || cs.had_temporal_scene ||
        cs.upscaled_in_cmd || cs.saw_swapchain_pass || cs.drs_passes != 0 || cs.mixed_res) {
        return;
    }
    const uint64_t old_frame = cs.recorded_frame;
    cs.recorded_frame = ds.current_frame;
    if (!cs.had_temporal_scene) {
        cs.recorded_jitter_frame = ds.scene_jitter_index;
    }
    if ((ds.had_drs_scene_in_frame || ds.had_temporal_scene_in_frame) &&
        !ds.upscaled_in_current_frame) {
        cs.had_drs_scene = ds.had_drs_scene_in_frame;
        cs.ds_had_drs_scene_cached = ds.had_drs_scene_in_frame;
        cs.had_temporal_scene = ds.had_temporal_scene_in_frame;
        cs.ds_had_temporal_scene_cached = ds.had_temporal_scene_in_frame;
        cs.scene_snapshot = ds.active_scene_snapshot;
        cs.had_hdr = ds.had_hdr_in_frame;
        cs.drs_passes = ds.drs_passes_in_frame;
        cs.scene_display_w = ds.scene_display_w_in_frame;
        cs.scene_display_h = ds.scene_display_h_in_frame;
        cs.drs_scaled_images = ds.drs_scaled_images;
        cs.last_drs_color = ds.last_drs_color;
        cs.last_drs_any_color = ds.last_drs_any_color;
        cs.last_drs_depth = ds.last_drs_depth;
        cs.last_scene_uniforms = ds.last_scene_uniforms;
        cs.best_scene_uniforms_draws = ds.best_scene_uniforms_draws;
        cs.best_scene_uniforms_mrt = ds.best_scene_uniforms_mrt;
        cs.viewport_y_flipped = ds.viewport_y_flipped_in_frame;
        cs.viewport_y_known = ds.viewport_y_known_in_frame;
        cs.last_scene_pass_mrt = ds.last_scene_pass_mrt_in_frame;
    } else {
        cs.drs_scaled_images.clear();
    }
    ++cs.descriptor_generation;
    cs.mask_cache_valid = false;
    TraceEvent(kTraceAdopt, VK_NULL_HANDLE, old_frame, ds.current_frame, 0, 0,
               VK_FORMAT_UNDEFINED, 0, 0);
}



void TraceEvent(uint16_t kind, VkCommandBuffer cmd, uint64_t rec_frame, uint64_t cur_frame,
                uint32_t w, uint32_t h, VkFormat fmt, uint32_t flags, uint32_t arg,
                VkImage image) {
    if (!TraceEnabled()) {
        return;
    }
    TraceRecord rec;
    rec.t_us = NowUs();
    rec.cmd = reinterpret_cast<uint64_t>(cmd);
    rec.rec_frame = rec_frame;
    rec.cur_frame = cur_frame;
    rec.w = w;
    rec.h = h;
    rec.fmt = static_cast<int32_t>(fmt);
    rec.flags = flags;
    rec.arg = arg;
    rec.kind = kind;
    rec.image = reinterpret_cast<uint64_t>(image);
    TraceStore& store = Trace();
    std::scoped_lock guard{store.mutex};
    store.ring[store.count % kTraceCapacity] = rec;
    ++store.count;
}

void TracePassEnd(VkCommandBuffer cmd, const CommandState& cs) {
    if (!TraceEnabled()) {
        return;
    }
    TraceRecord rec;
    rec.t_us = NowUs();
    rec.cmd = reinterpret_cast<uint64_t>(cmd);
    rec.rec_frame = cs.recorded_frame;
    rec.w = cs.pass_display_w;
    rec.h = cs.pass_display_h;
    rec.flags = (cs.in_drs_pass ? kTfDrs : 0u) | (cs.pass_is_3d_scene ? kTfHadDrsScene : 0u) |
                (cs.current_pass_is_mrt ? kTfMrt : 0u);
    rec.image = cs.current_pass_attachments.empty()
                    ? 0
                    : reinterpret_cast<uint64_t>(cs.current_pass_attachments[0]);
    rec.kind = kTracePassEnd;
    rec.draws = cs.pass_diag.draws;
    rec.depth_test_off = cs.pass_diag.depth_test_off;
    rec.depth_write_off = cs.pass_diag.depth_write_off;
    rec.blend0_on = cs.pass_diag.blend0_on;
    rec.ui_draws = cs.pass_diag.ui_draws;
    rec.role_ui2d_draws = cs.pass_diag.role_ui2d_draws;
    rec.distinct_pipelines = static_cast<uint32_t>(cs.pass_diag.seen_pipelines.size());
    rec.first_ui_draw_idx = cs.pass_diag.first_ui_draw_idx;
    rec.first_ui_vs_hash = cs.pass_diag.first_ui_vs_hash;
    rec.first_ui_fs_hash = cs.pass_diag.first_ui_fs_hash;
    rec.first_ui_cat_id = cs.pass_diag.first_ui_cat_id;
    if (!cs.pass_diag.fs_counts.empty()) {
        std::vector<std::pair<uint64_t, uint32_t>> sorted = cs.pass_diag.fs_counts;
        std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
            if (a.second != b.second) {
                return a.second > b.second;
            }
            return a.first < b.first;
        });
        const size_t n = std::min(sorted.size(), TraceRecord::kMaxTopFs);
        rec.top_fs_count = static_cast<uint8_t>(n);
        for (size_t i = 0; i < n; ++i) {
            rec.top_fs[i] = sorted[i];
        }
    }
    TraceStore& store = Trace();
    std::scoped_lock guard{store.mutex};
    store.ring[store.count % kTraceCapacity] = rec;
    ++store.count;
}

void DumpTrace(const char* why, uint64_t frame, bool force) {
    if (!TraceEnabled()) {
        return;
    }
    std::vector<TraceRecord> events;
    {
        TraceStore& store = Trace();
        std::scoped_lock guard{store.mutex};
        const uint64_t now = NowUs();
        if (!force &&
            (store.dumps >= kMaxDumps ||
             (store.dumps != 0 && now - store.last_dump_us < kMinDumpIntervalUs))) {
            return;
        }
        if (!force) {
            ++store.dumps;
            store.last_dump_us = now;
        }
        const uint64_t available = std::min<uint64_t>(store.count, kTraceCapacity);
        // Start after the third-newest present: the dump covers the frame being recorded plus the
        // two presented before it.
        uint64_t first = store.count - available;
        uint32_t presents = 0;
        for (uint64_t i = store.count; i > store.count - available; --i) {
            if (store.ring[(i - 1) % kTraceCapacity].kind == kTracePresent && ++presents == 3) {
                first = i;
                break;
            }
        }
        const size_t max_lines = force ? kMaxManualDumpLines : kMaxDumpLines;
        if (store.count - first > max_lines) {
            first = store.count - max_lines;
        }
        events.reserve(store.count - first);
        for (uint64_t i = first; i < store.count; ++i) {
            events.push_back(store.ring[i % kTraceCapacity]);
        }
    }
    if (events.empty()) {
        return;
    }
    const uint64_t t0 = events.front().t_us;
    Log("bine-shader-mods: drs_viewport: trace begin why=%s frame=%llu t=%.3f events=%zu\n", why,
        static_cast<unsigned long long>(frame), static_cast<double>(t0) / 1e6, events.size());
    for (const TraceRecord& e : events) {
        char flags[160];
        FormatFlags(e.flags, flags, sizeof(flags));
        if (e.kind == kTracePassEnd) {
            char first_ui[128];
            first_ui[0] = '\0';
            if (e.first_ui_draw_idx != UINT32_MAX) {
                std::snprintf(first_ui, sizeof(first_ui),
                              " first_ui=%u vs=%016llx fs=%016llx cat=%llu", e.first_ui_draw_idx,
                              static_cast<unsigned long long>(e.first_ui_vs_hash),
                              static_cast<unsigned long long>(e.first_ui_fs_hash),
                              static_cast<unsigned long long>(e.first_ui_cat_id));
            }
            char fs_list[512];
            size_t fs_pos = 0;
            fs_list[0] = '\0';
            for (uint8_t i = 0; i < e.top_fs_count; ++i) {
                const int k = std::snprintf(fs_list + fs_pos, sizeof(fs_list) - fs_pos,
                                            " fs=%016llx:%u",
                                            static_cast<unsigned long long>(e.top_fs[i].first),
                                            e.top_fs[i].second);
                if (k <= 0 || static_cast<size_t>(k) >= sizeof(fs_list) - fs_pos) {
                    break;
                }
                fs_pos += static_cast<size_t>(k);
            }
            Log("bine-shader-mods: drs_viewport: trace +%8.3fms %-12s cb=%04llx rec=%llu "
                "cur=%llu %ux%u fmt=%d img=%05llx [%s] draws=%u dt_off=%u dw_off=%u blend0=%u "
                "ui=%u ui2d=%u pipes=%u%s%s\n",
                static_cast<double>(e.t_us - t0) / 1000.0, KindName(e.kind),
                static_cast<unsigned long long>((e.cmd >> 4) & 0xffffu),
                static_cast<unsigned long long>(e.rec_frame),
                static_cast<unsigned long long>(e.cur_frame), e.w, e.h, e.fmt,
                static_cast<unsigned long long>((e.image >> 4) & 0xfffffu), flags, e.draws,
                e.depth_test_off, e.depth_write_off, e.blend0_on, e.ui_draws, e.role_ui2d_draws, e.distinct_pipelines,
                first_ui, fs_list);
            continue;
        }
        const char* arg_name = "";
        char arg_buf[32];
        arg_buf[0] = '\0';
        if (e.kind == kTraceMixed || e.kind == kTraceUpscaleSkip) {
            arg_name = e.kind == kTraceMixed ? MixedKindName(static_cast<uint8_t>(e.arg)) : "";
            if (e.kind == kTraceUpscaleSkip) {
                std::snprintf(arg_buf, sizeof(arg_buf), "reason=%u", e.arg);
                arg_name = arg_buf;
            }
        } else if (e.arg != 0) {
            std::snprintf(arg_buf, sizeof(arg_buf), "n=%u", e.arg);
            arg_name = arg_buf;
        }
        Log("bine-shader-mods: drs_viewport: trace +%8.3fms %-12s cb=%04llx rec=%llu cur=%llu "
            "%ux%u fmt=%d img=%05llx [%s] %s\n",
            static_cast<double>(e.t_us - t0) / 1000.0, KindName(e.kind),
            static_cast<unsigned long long>((e.cmd >> 4) & 0xffffu),
            static_cast<unsigned long long>(e.rec_frame),
            static_cast<unsigned long long>(e.cur_frame), e.w, e.h, e.fmt,
            static_cast<unsigned long long>((e.image >> 4) & 0xfffffu), flags, arg_name);
    }
    Log("bine-shader-mods: drs_viewport: trace end\n");
}

void PollTraceDump(uint64_t frame) {
    static std::atomic<uint64_t> last_poll_ns{0};
    static std::atomic<bool> dump_seen{false};
    const uint64_t now = DrsProfile::NowNs();
    const uint64_t last = last_poll_ns.load(std::memory_order_relaxed);
    if (last != 0 && now - last < 250000000ull) {
        return;
    }
    last_poll_ns.store(now, std::memory_order_relaxed);
    static const std::string path = DrsProfile::RuntimeFilePath("trace_dump");
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) {
        dump_seen.store(false, std::memory_order_relaxed);
        return;
    }
    if (dump_seen.exchange(true, std::memory_order_relaxed)) {
        return;
    }
    if (::unlink(path.c_str()) == 0) {
        dump_seen.store(false, std::memory_order_relaxed);
    }
    if (!TraceEnabled()) {
        Log("bine-shader-mods: drs_viewport: trace_dump ignored (diagnostics=0)\n");
        return;
    }
    DumpTrace("manual", frame, true);
}

namespace {

uint32_t PassBucket(uint32_t passes) {
    if (passes == 0) {
        return 0;
    }
    if (passes <= 5) {
        return 1;
    }
    if (passes <= 15) {
        return 2;
    }
    return 3;
}

} // namespace

void OnPresentDiagLocked(DeviceFrameState& ds, bool upscaled, uint32_t drs_passes, bool mixed,
                         bool early) {
    NoteFrameDiag(mixed, ds.rollovers_since_present);
    ds.rollovers_since_present = 0;
    const uint32_t prev = ds.last_presented_drs_passes;
    ds.last_presented_drs_passes = drs_passes;
    if (!TraceEnabled()) {
        return;
    }
    TraceEvent(kTracePresent, VK_NULL_HANDLE, ds.presented_frames, ds.current_frame, 0, 0,
               VK_FORMAT_UNDEFINED,
               (upscaled ? kTfAlreadyUpscaled : 0u) | (mixed ? kTfMixed : 0u) |
                   (early ? kTfOtherFrame : 0u),
               drs_passes);
    if (prev != UINT32_MAX && PassBucket(prev) != PassBucket(drs_passes)) {
        char why[64];
        std::snprintf(why, sizeof(why), "regime_%u_to_%u", prev, drs_passes);
        DumpTrace(why, ds.presented_frames);
        return;
    }
    // An upscale built on very few DRS passes is the zoomed-corner symptom; sample it now and then.
    static uint32_t few_passes_frames = 0;
    if (upscaled && drs_passes > 0 && drs_passes <= 5 && (few_passes_frames++ % 1200) == 0) {
        DumpTrace("few_drs_passes", ds.presented_frames);
    }
}

void NoteFrameDiag(bool mixed, uint32_t rollovers) {
    if (mixed) {
        g_mixed_frames.fetch_add(1, std::memory_order_relaxed);
    }
    g_rollovers.fetch_add(rollovers, std::memory_order_relaxed);
}

void TakeFrameDiagCounters(uint32_t* mixed_frames, uint32_t* rollovers, double* seconds) {
    *mixed_frames = g_mixed_frames.exchange(0, std::memory_order_relaxed);
    *rollovers = g_rollovers.exchange(0, std::memory_order_relaxed);
    *seconds = static_cast<double>(NowUs()) / 1e6;
}

} // namespace BineShaderMods::DrsViewport
