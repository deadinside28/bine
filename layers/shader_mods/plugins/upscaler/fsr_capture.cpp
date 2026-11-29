// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: MIT

#include "fsr_capture.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace BineUpscalerCapture {

namespace {

constexpr uint64_t kDoneMagic = 0x42494E4543415031ULL; // "BINECAP1"

void LogMsg(const VulkanFns& fns, const char* msg) {
    if (fns.log_fn != nullptr) {
        fns.log_fn(fns.log_user_data, 0, msg);
    }
}

bool CreateDirRecursive(const std::string& path) {
    if (path.empty()) {
        return false;
    }
    std::string cur;
    cur.reserve(path.size());
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' || i + 1 == path.size()) {
            if (cur == "/") {
                continue;
            }
            if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                return false;
            }
        }
    }
    return true;
}

uint32_t FormatBpp(VkFormat fmt) {
    switch (fmt) {
    case VK_FORMAT_R8_UNORM:
    case VK_FORMAT_R8_SNORM:
    case VK_FORMAT_R8_UINT:
        return 1;
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8G8_SNORM:
        return 2;
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_X8_D24_UNORM_PACK32:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return 4;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R32G32_SFLOAT:
        return 8;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        return 16;
    default:
        return 4;
    }
}

const char* FormatName(VkFormat fmt) {
    switch (fmt) {
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        return "R16G16B16A16_SFLOAT";
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        return "R32G32B32A32_SFLOAT";
    case VK_FORMAT_R8G8B8A8_UNORM:
        return "R8G8B8A8_UNORM";
    case VK_FORMAT_R8G8B8A8_SRGB:
        return "R8G8B8A8_SRGB";
    case VK_FORMAT_B8G8R8A8_UNORM:
        return "B8G8R8A8_UNORM";
    case VK_FORMAT_B8G8R8A8_SRGB:
        return "B8G8R8A8_SRGB";
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        return "A2B10G10R10_UNORM_PACK32";
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
        return "A2R10G10B10_UNORM_PACK32";
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        return "B10G11R11_UFLOAT_PACK32";
    case VK_FORMAT_D32_SFLOAT:
        return "D32_SFLOAT";
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return "D32_SFLOAT_S8_UINT";
    case VK_FORMAT_D24_UNORM_S8_UINT:
        return "D24_UNORM_S8_UINT";
    case VK_FORMAT_X8_D24_UNORM_PACK32:
        return "X8_D24_UNORM_PACK32";
    case VK_FORMAT_D16_UNORM:
        return "D16_UNORM";
    case VK_FORMAT_R16G16_SFLOAT:
        return "R16G16_SFLOAT";
    case VK_FORMAT_R16G16_SNORM:
        return "R16G16_SNORM";
    case VK_FORMAT_R32G32_SFLOAT:
        return "R32G32_SFLOAT";
    case VK_FORMAT_R8_UNORM:
        return "R8_UNORM";
    case VK_FORMAT_R16_UNORM:
        return "R16_UNORM";
    case VK_FORMAT_R16_SFLOAT:
        return "R16_SFLOAT";
    default:
        return "UNKNOWN";
    }
}

uint32_t FindHostMemoryType(const VulkanFns& fns, uint32_t bits) {
    VkPhysicalDeviceMemoryProperties props{};
    fns.get_mem_props(fns.physical_device, &props);
    const VkMemoryPropertyFlags wanted =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0u && (props.memoryTypes[i].propertyFlags & wanted) == wanted) {
            return i;
        }
    }
    return UINT32_MAX;
}

VkDeviceSize AlignUp16(VkDeviceSize v) {
    return (v + 15ull) & ~15ull;
}

bool WriteBinaryFile(const std::string& path, const void* data, size_t size) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        return false;
    }
    const size_t written = size > 0 ? std::fwrite(data, 1, size, f) : 0;
    std::fclose(f);
    return written == size;
}

void WriteMat4(FILE* f, const char* name, const float m[16]) {
    std::fprintf(f, "  \"%s\": [", name);
    for (int i = 0; i < 16; ++i) {
        std::fprintf(f, "%s%.9g", i > 0 ? ", " : "", static_cast<double>(m[i]));
    }
    std::fprintf(f, "]");
}

void WritePlaneJson(FILE* f, const char* name, const PlaneSpec& p) {
    std::fprintf(f,
                 "  \"%s\": {\"vk_format\": %d, \"format\": \"%s\", \"width\": %u, "
                 "\"height\": %u, \"bpp\": %u, \"bytes\": %llu}",
                 name, static_cast<int>(p.format), FormatName(p.format), p.width, p.height,
                 p.bpp, static_cast<unsigned long long>(p.size));
}

float EnvSignVal(const char* name, float fallback) {
    const char* val = std::getenv(name);
    if (val == nullptr || val[0] == '\0') {
        return fallback;
    }
    return std::strtof(val, nullptr) < 0.0f ? -1.0f : 1.0f;
}

std::string ResolveTriggerPath() {
    const char* xdg = std::getenv("XDG_RUNTIME_DIR");
    if (xdg != nullptr && xdg[0] != '\0') {
        return std::string(xdg) + "/bine/fsr_capture";
    }
    return "/tmp/bine/fsr_capture";
}

std::string ResolveOutputRoot() {
    if (const char* override_dir = std::getenv("BINE_FSR_CAPTURE_DIR");
        override_dir != nullptr && override_dir[0] != '\0') {
        return std::string(override_dir);
    }
    if (const char* xdg_cache = std::getenv("XDG_CACHE_HOME");
        xdg_cache != nullptr && xdg_cache[0] != '\0') {
        return std::string(xdg_cache) + "/bine/captures";
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        return std::string(home) + "/.cache/bine/captures";
    }
    return "/tmp/bine/captures";
}

} // namespace

void CaptureState::SetMeta(float vs_ndc_x, float vs_ndc_y, float vs_px_x, float vs_px_y,
                           const char* jitter_mode, const char* camera_source,
                           uint32_t y_flipped) {
    std::scoped_lock lock(mutex_);
    meta_.vs_jitter_ndc[0] = vs_ndc_x;
    meta_.vs_jitter_ndc[1] = vs_ndc_y;
    meta_.vs_jitter_px[0] = vs_px_x;
    meta_.vs_jitter_px[1] = vs_px_y;
    meta_.y_flipped = y_flipped != 0u;
    meta_.jitter_mode = jitter_mode != nullptr ? jitter_mode : "off";
    meta_.camera_source = camera_source != nullptr ? camera_source : "missing";
}

void CaptureState::PollTrigger(const VulkanFns& fns) {
    if (remaining_ > 0) {
        return;
    }
    if (!env_checked_) {
        env_checked_ = true;
        if (const char* env_n = std::getenv("BINE_FSR_CAPTURE");
            env_n != nullptr && env_n[0] != '\0') {
            long val = std::strtol(env_n, nullptr, 10);
            if (val <= 0) {
                val = 48;
            }
            remaining_ = static_cast<uint32_t>(std::clamp<long>(val, 1, 256));
            out_root_ = ResolveOutputRoot();
            CreateDirRecursive(out_root_);
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "bine_upscaler: fsr_capture armed via env for %u frames -> %s",
                          remaining_, out_root_.c_str());
            LogMsg(fns, msg);
            return;
        }
    }
    const std::string trigger_path = ResolveTriggerPath();
    struct stat st{};
    if (::stat(trigger_path.c_str(), &st) != 0) {
        return;
    }
    long count = 48;
    if (FILE* f = std::fopen(trigger_path.c_str(), "rb")) {
        char buf[64]{};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        if (n > 0) {
            char* end = nullptr;
            const long parsed = std::strtol(buf, &end, 10);
            if (end != buf && parsed > 0) {
                count = parsed;
            }
        }
    }
    ::unlink(trigger_path.c_str());
    remaining_ = static_cast<uint32_t>(std::clamp<long>(count, 1, 256));
    out_root_ = ResolveOutputRoot();
    CreateDirRecursive(out_root_);
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "bine_upscaler: fsr_capture armed for %u frames -> %s", remaining_,
                  out_root_.c_str());
    LogMsg(fns, msg);
}

bool CaptureState::EnsureSlotStaging(const VulkanFns& fns, CaptureSlot& slot,
                                     VkDeviceSize needed) {
    if (slot.staging_buf != VK_NULL_HANDLE && slot.staging_size >= needed &&
        slot.staging_mapped != nullptr) {
        return true;
    }
    DestroySlot(fns, slot);
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = needed;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (fns.create_buffer(fns.device, &bci, nullptr, &slot.staging_buf) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements req{};
    fns.get_buffer_memory_requirements(fns.device, slot.staging_buf, &req);
    const uint32_t mem_type = FindHostMemoryType(fns, req.memoryTypeBits);
    if (mem_type == UINT32_MAX) {
        DestroySlot(fns, slot);
        return false;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mem_type;
    if (fns.allocate_memory(fns.device, &ai, nullptr, &slot.staging_mem) != VK_SUCCESS ||
        fns.bind_buffer_memory(fns.device, slot.staging_buf, slot.staging_mem, 0) != VK_SUCCESS ||
        fns.map_memory(fns.device, slot.staging_mem, 0, VK_WHOLE_SIZE, 0,
                       &slot.staging_mapped) != VK_SUCCESS) {
        DestroySlot(fns, slot);
        return false;
    }
    slot.staging_size = needed;
    return true;
}

void CaptureState::DestroySlot(const VulkanFns& fns, CaptureSlot& slot) {
    if (slot.staging_mapped != nullptr && slot.staging_mem != VK_NULL_HANDLE &&
        fns.unmap_memory != nullptr) {
        fns.unmap_memory(fns.device, slot.staging_mem);
    }
    slot.staging_mapped = nullptr;
    if (slot.staging_buf != VK_NULL_HANDLE && fns.destroy_buffer != nullptr) {
        fns.destroy_buffer(fns.device, slot.staging_buf, nullptr);
    }
    slot.staging_buf = VK_NULL_HANDLE;
    if (slot.staging_mem != VK_NULL_HANDLE && fns.free_memory != nullptr) {
        fns.free_memory(fns.device, slot.staging_mem, nullptr);
    }
    slot.staging_mem = VK_NULL_HANDLE;
    slot.staging_size = 0;
    slot.marker_offset = 0;
}

bool CaptureState::IsSlotGpuDoneLocked(const CaptureSlot& slot) const {
    if (slot.state != SlotState::kRecorded || slot.staging_mapped == nullptr ||
        slot.marker_offset + 16 > slot.staging_size) {
        return false;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const auto* marker = reinterpret_cast<const volatile uint64_t*>(
        static_cast<const uint8_t*>(slot.staging_mapped) + slot.marker_offset);
    return marker[0] == kDoneMagic && marker[1] == slot.pending.frame_index;
}

void CaptureState::EnqueueCompletedLocked(size_t slot_idx) {
    CaptureSlot& slot = slots_[slot_idx];
    slot.state = SlotState::kWriting;
    if (!writer_started_) {
        stop_writer_ = false;
        writer_started_ = true;
        writer_thread_ = std::thread(&CaptureState::WriterLoop, this);
    }
    write_queue_.push_back(slot_idx);
    cv_.notify_one();
}

void CaptureState::WriterLoop() {
    while (true) {
        size_t slot_idx = 0;
        {
            std::unique_lock lock(mutex_);
            cv_.wait(lock, [this] { return !write_queue_.empty() || stop_writer_; });
            if (write_queue_.empty() && stop_writer_) {
                return;
            }
            slot_idx = write_queue_.front();
            write_queue_.pop_front();
        }
        WriteSlotToDisk(slots_[slot_idx]);
        {
            std::scoped_lock lock(mutex_);
            slots_[slot_idx].pending = PendingFrame{};
            slots_[slot_idx].state = SlotState::kFree;
        }
        cv_.notify_all();
    }
}

void CaptureState::RecordIfArmed(const VulkanFns& fns, VkCommandBuffer cmd, uint64_t frame_index,
                                 const BineUpscalerInputs& inputs,
                                 const bine_upscaler_dispatch_t& dispatch, bool use_game_motion,
                                 bool has_transparency) {
    if (fns.cmd_copy_image_to_buffer == nullptr || fns.cmd_pipeline_barrier == nullptr ||
        fns.cmd_update_buffer == nullptr) {
        return;
    }

    size_t chosen = kRingSlots;
    Meta local_meta{};
    std::string local_root;
    {
        std::unique_lock lock(mutex_);
        PollTrigger(fns);
        if (remaining_ == 0) {
            return;
        }
        auto find_or_flush = [&]() -> size_t {
            for (size_t i = 0; i < kRingSlots; ++i) {
                const size_t idx = (next_slot_ + i) % kRingSlots;
                if (slots_[idx].state == SlotState::kRecorded && IsSlotGpuDoneLocked(slots_[idx])) {
                    EnqueueCompletedLocked(idx);
                }
            }
            for (size_t i = 0; i < kRingSlots; ++i) {
                const size_t idx = (next_slot_ + i) % kRingSlots;
                if (slots_[idx].state == SlotState::kFree) {
                    return idx;
                }
            }
            return kRingSlots;
        };
        chosen = find_or_flush();
        if (chosen == kRingSlots) {
            bool any_writing = false;
            for (const CaptureSlot& s : slots_) {
                if (s.state == SlotState::kWriting) {
                    any_writing = true;
                    break;
                }
            }
            if (any_writing) {
                cv_.wait(lock, [&] {
                    if (stop_writer_) {
                        return true;
                    }
                    chosen = find_or_flush();
                    return chosen != kRingSlots;
                });
            }
        }
        if (chosen == kRingSlots) {
            return;
        }
        slots_[chosen].state = SlotState::kRecording;
        next_slot_ = (chosen + 1) % kRingSlots;
        local_meta = meta_;
        local_root = out_root_;
    }

    CaptureSlot& slot = slots_[chosen];

    auto make_plane = [](const bine_upscaler_image_t& img, bool is_depth) -> PlaneSpec {
        PlaneSpec p{};
        p.image = img.image;
        p.format = img.format;
        p.width = img.width;
        p.height = img.height;
        p.is_depth = is_depth;
        p.bpp = FormatBpp(img.format);
        p.size = static_cast<VkDeviceSize>(img.width) * img.height * p.bpp;
        return p;
    };

    PendingFrame next{};
    next.active = true;
    next.frame_index = frame_index;
    next.dispatch_frame_index = bine_upscaler_dispatch_frame_index(&dispatch);
    next.render_width = dispatch.render_width;
    next.render_height = dispatch.render_height;
    next.display_width = dispatch.display_width;
    next.display_height = dispatch.display_height;
    next.output_x = dispatch.output_x;
    next.output_y = dispatch.output_y;
    next.output_width = dispatch.output_width;
    next.output_height = dispatch.output_height;

    next.color = make_plane(dispatch.color, false);
    next.depth = make_plane(dispatch.depth, true);
    next.motion = make_plane(dispatch.motion, false);
    next.reactive = make_plane(dispatch.reactive, false);
    if (has_transparency && bine_upscaler_image_usable(&dispatch.transparency_compose)) {
        next.transparency = make_plane(dispatch.transparency_compose, false);
    }
    next.output = make_plane(dispatch.output, false);

    VkDeviceSize cursor = 0;
    auto assign_offset = [&](PlaneSpec& p) {
        if (p.image == VK_NULL_HANDLE || p.size == 0) {
            return;
        }
        cursor = AlignUp16(cursor);
        p.offset = cursor;
        cursor += p.size;
    };
    assign_offset(next.color);
    assign_offset(next.depth);
    assign_offset(next.motion);
    assign_offset(next.reactive);
    assign_offset(next.transparency);
    assign_offset(next.output);

    const VkDeviceSize marker_offset = AlignUp16(cursor);
    const VkDeviceSize total_needed = marker_offset + 16ull;

    if (cursor == 0 || !EnsureSlotStaging(fns, slot, total_needed)) {
        LogMsg(fns, "bine_upscaler: fsr_capture staging allocation failed");
        std::scoped_lock lock(mutex_);
        slot.state = SlotState::kFree;
        return;
    }

    std::memset(static_cast<uint8_t*>(slot.staging_mapped) + marker_offset, 0, 16);
    std::atomic_thread_fence(std::memory_order_release);

    std::vector<PlaneSpec*> planes = {&next.color, &next.depth, &next.motion, &next.reactive};
    if (next.transparency.image != VK_NULL_HANDLE) {
        planes.push_back(&next.transparency);
    }
    planes.push_back(&next.output);

    std::vector<VkImageMemoryBarrier> pre;
    std::vector<VkImageMemoryBarrier> post;
    pre.reserve(planes.size());
    post.reserve(planes.size());
    for (const PlaneSpec* p : planes) {
        if (p->image == VK_NULL_HANDLE) {
            continue;
        }
        const VkImageAspectFlags aspect =
            p->is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b.image = p->image;
        b.subresourceRange = {aspect, 0, 1, 0, 1};
        pre.push_back(b);

        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        post.push_back(b);
    }

    fns.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                             static_cast<uint32_t>(pre.size()), pre.data());

    for (const PlaneSpec* p : planes) {
        if (p->image == VK_NULL_HANDLE || p->size == 0) {
            continue;
        }
        VkBufferImageCopy region{};
        region.bufferOffset = p->offset;
        region.imageSubresource = {
            p->is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {p->width, p->height, 1};
        fns.cmd_copy_image_to_buffer(cmd, p->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                     slot.staging_buf, 1, &region);
    }

    VkBufferMemoryBarrier copy_to_marker{};
    copy_to_marker.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    copy_to_marker.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    copy_to_marker.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    copy_to_marker.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    copy_to_marker.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    copy_to_marker.buffer = slot.staging_buf;
    copy_to_marker.offset = 0;
    copy_to_marker.size = cursor;
    fns.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &copy_to_marker,
                             static_cast<uint32_t>(post.size()), post.data());

    const uint64_t marker_data[2] = {kDoneMagic, frame_index};
    fns.cmd_update_buffer(cmd, slot.staging_buf, marker_offset, sizeof(marker_data), marker_data);

    VkBufferMemoryBarrier host_vis{};
    host_vis.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    host_vis.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    host_vis.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    host_vis.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    host_vis.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    host_vis.buffer = slot.staging_buf;
    host_vis.offset = 0;
    host_vis.size = total_needed;
    fns.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                             0, nullptr, 1, &host_vis, 0, nullptr);

    next.vs_jitter_ndc[0] = local_meta.vs_jitter_ndc[0];
    next.vs_jitter_ndc[1] = local_meta.vs_jitter_ndc[1];
    next.vs_jitter_px[0] = local_meta.vs_jitter_px[0];
    next.vs_jitter_px[1] = local_meta.vs_jitter_px[1];
    next.y_flipped = local_meta.y_flipped;
    next.jitter_mode = local_meta.jitter_mode;
    next.contract_jitter_px[0] = dispatch.jitter_px[0];
    next.contract_jitter_px[1] = dispatch.jitter_px[1];
    next.contract_prev_jitter_px[0] = dispatch.prev_jitter_px[0];
    next.contract_prev_jitter_px[1] = dispatch.prev_jitter_px[1];
    next.jitter_in_ndc = (dispatch.flags & BINE_UPSCALER_FLAG_JITTER_IN_NDC) != 0u;
    const float j_sign = EnvSignVal("BINE_FSR3_JITTER_SIGN", 1.0f);
    float fjx = dispatch.jitter_px[0];
    float fjy = dispatch.jitter_px[1];
    if (next.jitter_in_ndc) {
        fjx = fjx * 0.5f * static_cast<float>(dispatch.render_width);
        fjy = -fjy * 0.5f * static_cast<float>(dispatch.render_height);
    }
    next.fsr_jitter_offset[0] = j_sign * fjx;
    next.fsr_jitter_offset[1] = j_sign * fjy;
    next.mv_scale[0] = dispatch.mv_scale[0];
    next.mv_scale[1] = dispatch.mv_scale[1];
    next.mv_is_pixel_space = (dispatch.flags & BINE_UPSCALER_FLAG_MV_IS_PIXEL_SPACE) != 0u;
    next.use_game_motion = use_game_motion;
    next.fsr_mv_sign = EnvSignVal("BINE_FSR3_MV_SIGN", -1.0f);
    next.reversed_z = (dispatch.flags & BINE_UPSCALER_FLAG_REVERSED_Z) != 0u;
    next.depth_infinite =
        (dispatch.backend_flags & BINE_UPSCALER_BACKEND_FLAG_DEPTH_INFINITE) != 0u;
    next.hdr = (dispatch.flags & BINE_UPSCALER_FLAG_HDR) != 0u;
    next.duplicate = (dispatch.flags & BINE_UPSCALER_FLAG_DUPLICATE_FRAME) != 0u;
    next.reset = dispatch.reset != 0u;
    next.camera_near = dispatch.camera_near;
    next.camera_far = dispatch.camera_far;
    next.camera_fov_v_rad = dispatch.camera_fov_v_rad;
    next.frame_time_ms = dispatch.frame_time_ms;
    next.pre_exposure = dispatch.pre_exposure;
    next.sharpness = dispatch.sharpness;
    next.camera_source = local_meta.camera_source;
    next.camera_quality = inputs.camera_quality;
    std::memcpy(next.camera_view, inputs.camera_view, sizeof(next.camera_view));
    std::memcpy(next.camera_proj, inputs.camera_proj, sizeof(next.camera_proj));
    std::memcpy(next.inv_view_proj, inputs.inv_view_proj, sizeof(next.inv_view_proj));
    std::memcpy(next.prev_view_proj, inputs.prev_view_proj, sizeof(next.prev_view_proj));

    {
        std::scoped_lock lock(mutex_);
        slot.pending = std::move(next);
        slot.marker_offset = marker_offset;
        slot.state = SlotState::kRecorded;
        if (remaining_ > 0) {
            --remaining_;
        }
    }
}

void CaptureState::WriteSlotToDisk(CaptureSlot& slot) {
    const PendingFrame& p = slot.pending;
    if (!p.active || slot.staging_mapped == nullptr) {
        return;
    }
    std::string root;
    {
        std::scoped_lock lock(mutex_);
        root = out_root_;
    }

    char frame_dir_buf[512];
    std::snprintf(frame_dir_buf, sizeof(frame_dir_buf), "%s/fsr_%06llu", root.c_str(),
                  static_cast<unsigned long long>(p.frame_index));
    const std::string dir(frame_dir_buf);
    if (CreateDirRecursive(dir)) {
        const auto* base = static_cast<const uint8_t*>(slot.staging_mapped);
        WriteBinaryFile(dir + "/color.raw", base + p.color.offset, p.color.size);
        WriteBinaryFile(dir + "/depth.raw", base + p.depth.offset, p.depth.size);
        WriteBinaryFile(dir + "/motion.raw", base + p.motion.offset, p.motion.size);
        WriteBinaryFile(dir + "/reactive.raw", base + p.reactive.offset, p.reactive.size);
        if (p.transparency.image != VK_NULL_HANDLE && p.transparency.size > 0) {
            WriteBinaryFile(dir + "/transparency.raw", base + p.transparency.offset,
                            p.transparency.size);
        }
        WriteBinaryFile(dir + "/output.raw", base + p.output.offset, p.output.size);

        if (FILE* jf = std::fopen((dir + "/meta.json").c_str(), "wb")) {
            float current_vp[16]{};
            for (int col = 0; col < 4; ++col) {
                for (int row = 0; row < 4; ++row) {
                    float sum = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        sum += p.camera_proj[k * 4 + row] * p.camera_view[col * 4 + k];
                    }
                    current_vp[col * 4 + row] = sum;
                }
            }
            if (p.y_flipped && p.camera_proj[5] > 0.0f) {
                current_vp[1] = -current_vp[1];
                current_vp[5] = -current_vp[5];
                current_vp[9] = -current_vp[9];
                current_vp[13] = -current_vp[13];
            }
            std::fprintf(jf, "{\n");
            std::fprintf(jf, "  \"frame_index\": %llu,\n",
                         static_cast<unsigned long long>(p.frame_index));
            std::fprintf(jf, "  \"dispatch_frame_index\": %llu,\n",
                         static_cast<unsigned long long>(p.dispatch_frame_index));
            std::fprintf(jf, "  \"render_width\": %u,\n", p.render_width);
            std::fprintf(jf, "  \"render_height\": %u,\n", p.render_height);
            std::fprintf(jf, "  \"display_width\": %u,\n", p.display_width);
            std::fprintf(jf, "  \"display_height\": %u,\n", p.display_height);
            std::fprintf(jf, "  \"output_region\": [%u, %u, %u, %u],\n", p.output_x, p.output_y,
                         p.output_width, p.output_height);
            std::fprintf(jf, "  \"jitter_mode\": \"%s\",\n", p.jitter_mode.c_str());
            std::fprintf(jf, "  \"y_flipped\": %s,\n", p.y_flipped ? "true" : "false");
            std::fprintf(jf, "  \"vs_jitter_ndc\": [%.9g, %.9g],\n",
                         static_cast<double>(p.vs_jitter_ndc[0]),
                         static_cast<double>(p.vs_jitter_ndc[1]));
            std::fprintf(jf, "  \"vs_jitter_px\": [%.9g, %.9g],\n",
                         static_cast<double>(p.vs_jitter_px[0]),
                         static_cast<double>(p.vs_jitter_px[1]));
            std::fprintf(jf, "  \"contract_jitter_px\": [%.9g, %.9g],\n",
                         static_cast<double>(p.contract_jitter_px[0]),
                         static_cast<double>(p.contract_jitter_px[1]));
            std::fprintf(jf, "  \"contract_prev_jitter_px\": [%.9g, %.9g],\n",
                         static_cast<double>(p.contract_prev_jitter_px[0]),
                         static_cast<double>(p.contract_prev_jitter_px[1]));
            std::fprintf(jf, "  \"jitter_in_ndc\": %s,\n", p.jitter_in_ndc ? "true" : "false");
            std::fprintf(jf, "  \"fsr_jitter_offset\": [%.9g, %.9g],\n",
                         static_cast<double>(p.fsr_jitter_offset[0]),
                         static_cast<double>(p.fsr_jitter_offset[1]));
            std::fprintf(jf, "  \"mv_scale\": [%.9g, %.9g],\n",
                         static_cast<double>(p.mv_scale[0]), static_cast<double>(p.mv_scale[1]));
            std::fprintf(jf, "  \"mv_is_pixel_space\": %s,\n",
                         p.mv_is_pixel_space ? "true" : "false");
            std::fprintf(jf, "  \"use_game_motion\": %s,\n", p.use_game_motion ? "true" : "false");
            std::fprintf(jf, "  \"fsr_mv_sign\": %.9g,\n", static_cast<double>(p.fsr_mv_sign));
            std::fprintf(jf, "  \"reversed_z\": %s,\n", p.reversed_z ? "true" : "false");
            std::fprintf(jf, "  \"depth_infinite\": %s,\n", p.depth_infinite ? "true" : "false");
            std::fprintf(jf, "  \"hdr\": %s,\n", p.hdr ? "true" : "false");
            std::fprintf(jf, "  \"duplicate\": %s,\n", p.duplicate ? "true" : "false");
            std::fprintf(jf, "  \"reset\": %s,\n", p.reset ? "true" : "false");
            std::fprintf(jf, "  \"camera_near\": %.9g,\n", static_cast<double>(p.camera_near));
            std::fprintf(jf, "  \"camera_far\": %.9g,\n", static_cast<double>(p.camera_far));
            std::fprintf(jf, "  \"camera_fov_v_rad\": %.9g,\n",
                         static_cast<double>(p.camera_fov_v_rad));
            std::fprintf(jf, "  \"frame_time_ms\": %.9g,\n", static_cast<double>(p.frame_time_ms));
            std::fprintf(jf, "  \"pre_exposure\": %.9g,\n", static_cast<double>(p.pre_exposure));
            std::fprintf(jf, "  \"sharpness\": %.9g,\n", static_cast<double>(p.sharpness));
            std::fprintf(jf, "  \"camera_source\": \"%s\",\n", p.camera_source.c_str());
            std::fprintf(jf, "  \"camera_quality\": %u,\n", p.camera_quality);
            WriteMat4(jf, "camera_view", p.camera_view);
            std::fprintf(jf, ",\n");
            WriteMat4(jf, "camera_proj", p.camera_proj);
            std::fprintf(jf, ",\n");
            WriteMat4(jf, "current_vp", current_vp);
            std::fprintf(jf, ",\n");
            WriteMat4(jf, "inv_view_proj", p.inv_view_proj);
            std::fprintf(jf, ",\n");
            WriteMat4(jf, "prev_view_proj", p.prev_view_proj);
            std::fprintf(jf, ",\n");
            WritePlaneJson(jf, "color_plane", p.color);
            std::fprintf(jf, ",\n");
            WritePlaneJson(jf, "depth_plane", p.depth);
            std::fprintf(jf, ",\n");
            WritePlaneJson(jf, "motion_plane", p.motion);
            std::fprintf(jf, ",\n");
            WritePlaneJson(jf, "reactive_plane", p.reactive);
            if (p.transparency.image != VK_NULL_HANDLE) {
                std::fprintf(jf, ",\n");
                WritePlaneJson(jf, "transparency_plane", p.transparency);
            }
            std::fprintf(jf, ",\n");
            WritePlaneJson(jf, "output_plane", p.output);
            std::fprintf(jf, "\n}\n");
            std::fclose(jf);
        }
    }
}

void CaptureState::FlushPending(const VulkanFns& fns) {
    bool any_recorded = false;
    {
        std::scoped_lock lock(mutex_);
        for (const CaptureSlot& s : slots_) {
            if (s.state == SlotState::kRecorded) {
                any_recorded = true;
                break;
            }
        }
    }
    if (!any_recorded) {
        return;
    }

    if (fns.queue != VK_NULL_HANDLE && fns.queue_wait_idle != nullptr) {
        fns.queue_wait_idle(fns.queue);
    } else if (fns.device != VK_NULL_HANDLE && fns.device_wait_idle != nullptr) {
        fns.device_wait_idle(fns.device);
    }

    bool completed_batch = false;
    uint64_t last_idx = 0;
    std::string root;
    {
        std::scoped_lock lock(mutex_);
        for (size_t i = 0; i < kRingSlots; ++i) {
            if (slots_[i].state == SlotState::kRecorded && IsSlotGpuDoneLocked(slots_[i])) {
                last_idx = slots_[i].pending.frame_index;
                EnqueueCompletedLocked(i);
            }
        }
        if (remaining_ == 0) {
            bool any_pending = false;
            for (const CaptureSlot& s : slots_) {
                if (s.state == SlotState::kRecorded || s.state == SlotState::kRecording) {
                    any_pending = true;
                    break;
                }
            }
            if (!any_pending && last_idx > 0) {
                completed_batch = true;
                root = out_root_;
            }
        }
    }
    if (completed_batch) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "bine_upscaler: fsr_capture completed (last frame %llu -> %s)",
                      static_cast<unsigned long long>(last_idx), root.c_str());
        LogMsg(fns, msg);
    }
}

void CaptureState::Destroy(const VulkanFns& fns) {
    FlushPending(fns);
    {
        std::unique_lock lock(mutex_);
        if (writer_started_) {
            stop_writer_ = true;
            cv_.notify_all();
            lock.unlock();
            if (writer_thread_.joinable()) {
                writer_thread_.join();
            }
            lock.lock();
            writer_started_ = false;
        }
        for (size_t i = 0; i < kRingSlots; ++i) {
            DestroySlot(fns, slots_[i]);
            slots_[i].state = SlotState::kFree;
            slots_[i].pending = PendingFrame{};
        }
    }
}

} // namespace BineUpscalerCapture
