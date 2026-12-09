// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// bine gpu resources: C99 ABI implementation exported from `BineCore` (`libbine_core.so`).
#include "resources/gpu_resources_c_abi.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>

#include "buffers/buffer.h"
#include "buffers/fault_buffer.h"
#include "memory/coherence.h"
#include "textures/blitter_tiler.h"
#include "textures/format_class.h"
#include "textures/host_image.h"
#include "textures/image_view_sampler.h"
#include "textures/texture_replace.h"
#include "textures/view_trace.h"
#include "vulkan/instance.h"

namespace {

using BineCore::Vulkan::Instance;
using namespace BineCore::Memory;
using namespace BineCore::Buffers;
using namespace BineCore::Textures;

inline Instance* Unwrap(BineVkInstanceHandle h) noexcept {
    return reinterpret_cast<Instance*>(h);
}
inline PageWatchEngine* Unwrap(BineGpuPageWatchHandle h) noexcept {
    return reinterpret_cast<PageWatchEngine*>(h);
}
inline DirtyTrackerEngine* Unwrap(BineGpuDirtyTrackerHandle h) noexcept {
    return reinterpret_cast<DirtyTrackerEngine*>(h);
}
inline WriteTicksEngine* Unwrap(BineGpuWriteTicksHandle h) noexcept {
    return reinterpret_cast<WriteTicksEngine*>(h);
}
inline CoreBuffer* Unwrap(BineGpuBufferHandle h) noexcept {
    return reinterpret_cast<CoreBuffer*>(h);
}
inline CoreStreamBuffer* Unwrap(BineGpuStreamBufferHandle h) noexcept {
    return reinterpret_cast<CoreStreamBuffer*>(h);
}
inline CoreFaultBuffer* Unwrap(BineGpuFaultBufferHandle h) noexcept {
    return reinterpret_cast<CoreFaultBuffer*>(h);
}
inline CoreHostImage* Unwrap(BineGpuHostImageHandle h) noexcept {
    return reinterpret_cast<CoreHostImage*>(h);
}
inline ImageLayoutTracker* Unwrap(BineGpuImageLayoutHandle h) noexcept {
    return reinterpret_cast<ImageLayoutTracker*>(h);
}
inline CoreImageView* Unwrap(BineGpuImageViewHandle h) noexcept {
    return reinterpret_cast<CoreImageView*>(h);
}
inline CoreSampler* Unwrap(BineGpuSamplerHandle h) noexcept {
    return reinterpret_cast<CoreSampler*>(h);
}
inline CoreImageBlitter* Unwrap(BineGpuBlitterHandle h) noexcept {
    return reinterpret_cast<CoreImageBlitter*>(h);
}
inline CoreComputeTiler* Unwrap(BineGpuComputeTilerHandle h) noexcept {
    return reinterpret_cast<CoreComputeTiler*>(h);
}

template <typename T>
[[nodiscard]] bool CopyAbiStruct(const T* src, T& dst, void (*init_fn)(T*)) noexcept {
    if (src == nullptr || src->struct_size < 8u ||
        src->abi_version != BINE_GPU_RESOURCES_ABI_VERSION) {
        return false;
    }
    init_fn(&dst);
    std::memcpy(&dst, src, std::min<std::size_t>(sizeof(dst), src->struct_size));
    dst.struct_size = static_cast<uint32_t>(sizeof(dst));
    return true;
}

template <typename T>
[[nodiscard]] bool WriteAbiStruct(const T& src, T* dst) noexcept {
    if (dst == nullptr) {
        return false;
    }
    if (dst->struct_size == 0u && dst->abi_version == 0u) {
        std::memcpy(dst, &src, sizeof(T));
        return true;
    }
    if (dst->struct_size < 8u || dst->abi_version != BINE_GPU_RESOURCES_ABI_VERSION) {
        return false;
    }
    const uint32_t caller_size = dst->struct_size;
    const std::size_t copy_bytes = std::min<std::size_t>(sizeof(T), caller_size);
    std::memcpy(dst, &src, copy_bytes);
    dst->struct_size = static_cast<uint32_t>(copy_bytes);
    dst->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
    return true;
}

} // namespace

extern "C" {

/* --- 1. Memory Coherence ---------------------------------------------------------------------- */

static int32_t AbiChunkEpochInit(const BineGpuChunkEpochConfig* config,
                                 const BineGpuChunkEpochOps* ops,
                                 BineGpuChunkEpochSharedState** out_shared) {
    try {
        BineGpuChunkEpochConfig effective_cfg{};
        bine_gpu_chunk_epoch_config_init(&effective_cfg);
        if (config != nullptr &&
            !CopyAbiStruct(config, effective_cfg, bine_gpu_chunk_epoch_config_init)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        BineGpuChunkEpochOps effective_ops{};
        bine_gpu_chunk_epoch_ops_init(&effective_ops);
        const BineGpuChunkEpochOps* ops_ptr = nullptr;
        if (ops != nullptr) {
            if (!CopyAbiStruct(ops, effective_ops, bine_gpu_chunk_epoch_ops_init)) {
                return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
            }
            ops_ptr = &effective_ops;
        }
        const int32_t rc = ChunkEpochCore::Instance().Init(effective_cfg, ops_ptr);
        if (rc == 0 && out_shared != nullptr) {
            *out_shared = ChunkEpochCore::Instance().SharedState();
        }
        return rc;
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static BineGpuChunkEpochSharedState* AbiChunkEpochGetShared() {
    try {
        return ChunkEpochCore::Instance().SharedState();
    } catch (...) {
        return nullptr;
    }
}

static void AbiChunkEpochBump(uint64_t address, uint64_t size) {
    try {
        ChunkEpochCore::Instance().Bump(address, size);
    } catch (...) {
    }
}

static int32_t AbiChunkEpochIsTrapped(uint64_t address, uint64_t size) {
    try {
        return ChunkEpochCore::Instance().IsTrapped(address, size) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiChunkEpochBeginTrapChange() {
    try {
        ChunkEpochCore::Instance().BeginTrapChange();
    } catch (...) {
    }
}

static void AbiChunkEpochEndTrapChange() {
    try {
        ChunkEpochCore::Instance().EndTrapChange();
    } catch (...) {
    }
}

static int32_t AbiPageWatchCreate(const BineGpuPageWatchConfig* config,
                                  const BineGpuPageWatchOps* ops,
                                  BineGpuPageWatchHandle* out_watch) {
    try {
        if (out_watch == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        BineGpuPageWatchConfig effective_cfg{};
        bine_gpu_page_watch_config_init(&effective_cfg);
        if (config != nullptr &&
            !CopyAbiStruct(config, effective_cfg, bine_gpu_page_watch_config_init)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        BineGpuPageWatchOps effective_ops{};
        bine_gpu_page_watch_ops_init(&effective_ops);
        if (ops != nullptr &&
            !CopyAbiStruct(ops, effective_ops, bine_gpu_page_watch_ops_init)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        auto created = std::make_unique<PageWatchEngine>(effective_cfg, effective_ops);
        *out_watch = reinterpret_cast<BineGpuPageWatchHandle>(created.release());
        return static_cast<int32_t>(VK_SUCCESS);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static void AbiPageWatchDestroy(BineGpuPageWatchHandle watch) {
    try {
        delete Unwrap(watch);
    } catch (...) {
    }
}

static void AbiPageWatchImage(BineGpuPageWatchHandle watch, uint64_t address, uint64_t size,
                              int32_t enable) {
    try {
        if (PageWatchEngine* w = Unwrap(watch)) {
            w->WatchImage(address, size, enable != 0);
        }
    } catch (...) {
    }
}

static void AbiPageWatchRegion(BineGpuPageWatchHandle watch, uint64_t region_base,
                               const uint64_t* mask_words_16, int32_t enable, int32_t for_reads) {
    try {
        PageWatchEngine* w = Unwrap(watch);
        if (w == nullptr || mask_words_16 == nullptr) {
            return;
        }
        const RegionPages mask{mask_words_16};
        w->WatchRegion(region_base, mask, enable != 0, for_reads != 0);
    } catch (...) {
    }
}

static uint32_t AbiPageWatchQueryPage(BineGpuPageWatchHandle watch, uint64_t address) {
    try {
        const PageWatchEngine* w = Unwrap(watch);
        return w != nullptr ? w->QueryPageWatchers(address) : 0u;
    } catch (...) {
        return 0u;
    }
}

static int32_t AbiDirtyTrackerCreate(BineGpuPageWatchHandle watch,
                                     const BineGpuDirtyTrackerConfig* config,
                                     BineGpuDirtyTrackerHandle* out_tracker) {
    try {
        if (out_tracker == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        BineGpuDirtyTrackerConfig effective{};
        bine_gpu_dirty_tracker_config_init(&effective);
        if (config != nullptr &&
            !CopyAbiStruct(config, effective, bine_gpu_dirty_tracker_config_init)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        auto created = std::make_unique<DirtyTrackerEngine>(Unwrap(watch), effective);
        *out_tracker = reinterpret_cast<BineGpuDirtyTrackerHandle>(created.release());
        return static_cast<int32_t>(VK_SUCCESS);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static void AbiDirtyTrackerDestroy(BineGpuDirtyTrackerHandle tracker) {
    try {
        delete Unwrap(tracker);
    } catch (...) {
    }
}

static void AbiDirtyTrackerUpdateConfig(BineGpuDirtyTrackerHandle tracker,
                                        const BineGpuDirtyTrackerConfig* config) {
    try {
        DirtyTrackerEngine* t = Unwrap(tracker);
        if (t == nullptr || config == nullptr) {
            return;
        }
        BineGpuDirtyTrackerConfig effective{};
        if (!CopyAbiStruct(config, effective, bine_gpu_dirty_tracker_config_init)) {
            return;
        }
        t->UpdateConfig(effective);
    } catch (...) {
    }
}

static int32_t AbiDirtyTrackerIsModified(BineGpuDirtyTrackerHandle tracker, uint64_t address,
                                         uint64_t size, int32_t gpu_side) {
    try {
        DirtyTrackerEngine* t = Unwrap(tracker);
        return (t != nullptr && t->IsModified(address, size, gpu_side != 0)) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiDirtyTrackerChange(BineGpuDirtyTrackerHandle tracker, uint64_t address,
                                  uint64_t size, int32_t gpu_side, int32_t set_modified) {
    try {
        if (DirtyTrackerEngine* t = Unwrap(tracker)) {
            t->Change(address, size, gpu_side != 0, set_modified != 0);
        }
    } catch (...) {
    }
}

static void AbiDirtyTrackerExtendWriteFault(BineGpuDirtyTrackerHandle tracker,
                                            uint64_t window_addr, uint64_t size) {
    try {
        if (DirtyTrackerEngine* t = Unwrap(tracker)) {
            t->ExtendWriteFault(window_addr, size);
        }
    } catch (...) {
    }
}

static void AbiDirtyTrackerInvalidate(BineGpuDirtyTrackerHandle tracker, uint64_t address,
                                      uint64_t size, BineGpuActionFn on_flush, void* user_data) {
    try {
        if (DirtyTrackerEngine* t = Unwrap(tracker)) {
            t->Invalidate(address, size, on_flush, user_data);
        }
    } catch (...) {
    }
}

static void AbiDirtyTrackerForEachUpload(BineGpuDirtyTrackerHandle tracker, uint64_t address,
                                         uint64_t size, int32_t is_written,
                                         BineGpuRangeVisitorFn on_range, BineGpuActionFn on_upload,
                                         void* user_data) {
    try {
        if (DirtyTrackerEngine* t = Unwrap(tracker)) {
            t->ForEachUpload(address, size, is_written != 0, on_range, on_upload, user_data);
        }
    } catch (...) {
    }
}

static void AbiDirtyTrackerForEachDownload(BineGpuDirtyTrackerHandle tracker, uint64_t address,
                                           uint64_t size, int32_t clear_modified,
                                           BineGpuRangeVisitorFn on_range, void* user_data) {
    try {
        if (DirtyTrackerEngine* t = Unwrap(tracker)) {
            t->ForEachDownload(address, size, clear_modified != 0, on_range, user_data);
        }
    } catch (...) {
    }
}

static int32_t AbiWriteTicksCreate(int32_t precise_granules, BineGpuWriteTicksHandle* out_ticks) {
    try {
        if (out_ticks == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        auto created = std::make_unique<WriteTicksEngine>(precise_granules != 0);
        *out_ticks = reinterpret_cast<BineGpuWriteTicksHandle>(created.release());
        return static_cast<int32_t>(VK_SUCCESS);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static void AbiWriteTicksDestroy(BineGpuWriteTicksHandle ticks) {
    try {
        delete Unwrap(ticks);
    } catch (...) {
    }
}

static void AbiWriteTicksNote(BineGpuWriteTicksHandle ticks, uint64_t address, uint64_t size,
                              uint64_t tick) {
    try {
        if (WriteTicksEngine* t = Unwrap(ticks)) {
            t->Note(address, size, tick);
        }
    } catch (...) {
    }
}

static uint64_t AbiWriteTicksNewest(BineGpuWriteTicksHandle ticks, uint64_t address,
                                    uint64_t size) {
    try {
        const WriteTicksEngine* t = Unwrap(ticks);
        return t != nullptr ? t->Newest(address, size) : 0ull;
    } catch (...) {
        return 0ull;
    }
}

/* --- 2. GPU Buffers --------------------------------------------------------------------------- */

static void AbiDrainHostWriteCombine() {
    try {
        DrainHostWriteCombine();
    } catch (...) {
    }
}

static int32_t AbiBufferCreate(BineVkInstanceHandle instance, const BineGpuBufferConfig* config,
                               BineGpuBufferHandle* out_buffer, BineGpuBufferState* out_state) {
    try {
        const Instance* inst = Unwrap(instance);
        if (inst == nullptr || config == nullptr || out_buffer == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        BineGpuBufferConfig effective{};
        if (!CopyAbiStruct(config, effective, bine_gpu_buffer_config_init)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        auto created = CoreBuffer::Create(*inst, effective);
        if (!created) {
            return static_cast<int32_t>(VK_ERROR_OUT_OF_DEVICE_MEMORY);
        }
        if (out_state != nullptr && !WriteAbiStruct(created->State(), out_state)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        *out_buffer = reinterpret_cast<BineGpuBufferHandle>(created.release());
        return static_cast<int32_t>(VK_SUCCESS);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static int32_t AbiBufferCreateExternal(BineVkInstanceHandle instance,
                                       const BineGpuExternalBufferConfig* config,
                                       BineGpuBufferHandle* out_buffer,
                                       BineGpuBufferState* out_state) {
    try {
        const Instance* inst = Unwrap(instance);
        if (inst == nullptr || config == nullptr || out_buffer == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        BineGpuExternalBufferConfig effective{};
        if (!CopyAbiStruct(config, effective, bine_gpu_external_buffer_config_init)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        auto created = CoreBuffer::CreateExternal(*inst, effective);
        if (!created || !created->Valid()) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        if (out_state != nullptr && !WriteAbiStruct(created->State(), out_state)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        *out_buffer = reinterpret_cast<BineGpuBufferHandle>(created.release());
        return static_cast<int32_t>(VK_SUCCESS);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static void AbiBufferDestroy(BineGpuBufferHandle buffer) {
    try {
        delete Unwrap(buffer);
    } catch (...) {
    }
}

static int32_t AbiBufferGetState(BineGpuBufferHandle buffer, BineGpuBufferState* out_state) {
    try {
        const CoreBuffer* b = Unwrap(buffer);
        if (b == nullptr || out_state == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        return WriteAbiStruct(b->State(), out_state)
                   ? static_cast<int32_t>(VK_SUCCESS)
                   : static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static void AbiBufferFlush(BineGpuBufferHandle buffer, uint64_t offset, uint64_t size) {
    try {
        if (CoreBuffer* b = Unwrap(buffer)) {
            b->Flush(offset, size);
        }
    } catch (...) {
    }
}

static void AbiBufferInvalidate(BineGpuBufferHandle buffer, uint64_t offset, uint64_t size) {
    try {
        if (CoreBuffer* b = Unwrap(buffer)) {
            b->Invalidate(offset, size);
        }
    } catch (...) {
    }
}

static int32_t AbiStreamBufferCreate(BineVkInstanceHandle instance,
                                     const BineGpuStreamBufferConfig* config,
                                     BineGpuStreamBufferHandle* out_stream,
                                     BineGpuBufferState* out_state) {
    try {
        const Instance* inst = Unwrap(instance);
        if (inst == nullptr || config == nullptr || out_stream == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        BineGpuStreamBufferConfig effective{};
        if (!CopyAbiStruct(config, effective, bine_gpu_stream_buffer_config_init)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        if (effective.tick_ops.struct_size < 8u ||
            effective.tick_ops.abi_version != BINE_GPU_RESOURCES_ABI_VERSION) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        auto created = CoreStreamBuffer::Create(*inst, effective);
        if (!created) {
            return static_cast<int32_t>(VK_ERROR_OUT_OF_DEVICE_MEMORY);
        }
        if (out_state != nullptr && !WriteAbiStruct(created->State(), out_state)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        *out_stream = reinterpret_cast<BineGpuStreamBufferHandle>(created.release());
        return static_cast<int32_t>(VK_SUCCESS);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static void AbiStreamBufferDestroy(BineGpuStreamBufferHandle stream) {
    try {
        delete Unwrap(stream);
    } catch (...) {
    }
}

static int32_t AbiStreamBufferMap(BineGpuStreamBufferHandle stream, uint64_t size,
                                  uint64_t alignment, int32_t allow_wait,
                                  BineGpuStreamMapResult* out_map) {
    try {
        CoreStreamBuffer* s = Unwrap(stream);
        if (s == nullptr || out_map == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        BineGpuStreamMapResult res{};
        bine_gpu_stream_map_result_init(&res);
        if (!s->Map(size, alignment, allow_wait != 0, res)) {
            return static_cast<int32_t>(VK_NOT_READY);
        }
        return WriteAbiStruct(res, out_map)
                   ? static_cast<int32_t>(VK_SUCCESS)
                   : static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static void AbiStreamBufferCommit(BineGpuStreamBufferHandle stream) {
    try {
        if (CoreStreamBuffer* s = Unwrap(stream)) {
            s->Commit();
        }
    } catch (...) {
    }
}

static int32_t AbiStreamBufferReserve(BineGpuStreamBufferHandle stream, uint64_t size,
                                      uint64_t alignment, int32_t allow_wait,
                                      BineGpuStreamMapResult* out_map) {
    try {
        CoreStreamBuffer* s = Unwrap(stream);
        if (s == nullptr || out_map == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        BineGpuStreamMapResult res{};
        bine_gpu_stream_map_result_init(&res);
        if (!s->Reserve(size, alignment, allow_wait != 0, res)) {
            return static_cast<int32_t>(VK_NOT_READY);
        }
        return WriteAbiStruct(res, out_map)
                   ? static_cast<int32_t>(VK_SUCCESS)
                   : static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static int32_t AbiStreamBufferTouch(BineGpuStreamBufferHandle stream, uint64_t offset,
                                    uint64_t size, uint64_t expected_lap, uint64_t tick) {
    try {
        CoreStreamBuffer* s = Unwrap(stream);
        return (s != nullptr && s->Touch(offset, size, expected_lap, tick)) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiStreamBufferGetCursors(BineGpuStreamBufferHandle stream, uint64_t* out_last_tick,
                                      uint64_t* out_lap) {
    try {
        if (const CoreStreamBuffer* s = Unwrap(stream)) {
            s->GetCursors(out_last_tick, out_lap);
        }
    } catch (...) {
    }
}

static void AbiStreamBufferFlush(BineGpuStreamBufferHandle stream, uint64_t offset, uint64_t size) {
    try {
        if (CoreStreamBuffer* s = Unwrap(stream)) {
            s->Flush(offset, size);
        }
    } catch (...) {
    }
}

static void AbiStreamBufferInvalidate(BineGpuStreamBufferHandle stream, uint64_t offset,
                                      uint64_t size) {
    try {
        if (CoreStreamBuffer* s = Unwrap(stream)) {
            s->Invalidate(offset, size);
        }
    } catch (...) {
    }
}

static int32_t AbiFaultBufferCreate(BineVkInstanceHandle instance,
                                    const BineGpuFaultBufferConfig* config,
                                    BineGpuFaultBufferHandle* out_fault,
                                    BineGpuBufferState* out_bits_state) {
    try {
        const Instance* inst = Unwrap(instance);
        if (inst == nullptr || config == nullptr || out_fault == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        BineGpuFaultBufferConfig effective{};
        if (!CopyAbiStruct(config, effective, bine_gpu_fault_buffer_config_init)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        auto created = CoreFaultBuffer::Create(*inst, effective);
        if (!created) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        if (out_bits_state != nullptr && !WriteAbiStruct(created->BitsState(), out_bits_state)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        *out_fault = reinterpret_cast<BineGpuFaultBufferHandle>(created.release());
        return static_cast<int32_t>(VK_SUCCESS);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static void AbiFaultBufferDestroy(BineGpuFaultBufferHandle fault) {
    try {
        delete Unwrap(fault);
    } catch (...) {
    }
}

static int32_t AbiFaultBufferBeginScan(BineGpuFaultBufferHandle fault, BineGpuVkCommandBuffer cmd,
                                       uint64_t current_tick, uint32_t* out_slot,
                                       uint64_t* out_prior_tick) {
    try {
        CoreFaultBuffer* f = Unwrap(fault);
        if (f == nullptr || cmd == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        return f->BeginScan(vk::CommandBuffer{static_cast<VkCommandBuffer>(cmd)}, current_tick,
                            out_slot, out_prior_tick);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static void AbiFaultBufferCollectSlot(BineGpuFaultBufferHandle fault, uint32_t slot,
                                      BineGpuRangeVisitorFn on_range, void* user_data) {
    try {
        if (CoreFaultBuffer* f = Unwrap(fault)) {
            f->CollectSlot(slot, on_range, user_data);
        }
    } catch (...) {
    }
}

/* --- 3. GPU Textures -------------------------------------------------------------------------- */

static void AbiImageSetPolicy(const BineGpuImagePolicyConfig* policy) {
    try {
        if (policy == nullptr) {
            return;
        }
        BineGpuImagePolicyConfig effective{};
        if (CopyAbiStruct(policy, effective, bine_gpu_image_policy_config_init)) {
            SetImagePolicy(effective);
        }
    } catch (...) {
    }
}

static void AbiImageTrimRecycled(uint64_t keep_bytes) {
    try {
        TrimRecycledImages(keep_bytes);
    } catch (...) {
    }
}

static int32_t AbiImageSparesStart(BineVkInstanceHandle instance,
                                   const BineGpuImageSparesConfig* config) {
    try {
        const Instance* inst = Unwrap(instance);
        if (config == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        BineGpuImageSparesConfig effective{};
        if (!CopyAbiStruct(config, effective, bine_gpu_image_spares_config_init)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        const vk::Device dev = (inst != nullptr)
                                   ? inst->GetDevice()
                                   : vk::Device{static_cast<VkDevice>(effective.explicit_device)};
        const VmaAllocator alloc =
            (inst != nullptr) ? inst->GetAllocator()
                              : reinterpret_cast<VmaAllocator>(effective.explicit_allocator);
        return StartImageSpares(dev, alloc, effective);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static void AbiImageSparesStop() {
    try {
        StopImageSpares();
    } catch (...) {
    }
}

static void AbiImageSparesTrim(uint64_t keep_bytes) {
    try {
        TrimImageSpares(keep_bytes);
    } catch (...) {
    }
}

static int32_t AbiHostImageCreate(BineVkInstanceHandle instance,
                                  const BineGpuHostImageConfig* config,
                                  BineGpuHostImageHandle* out_image,
                                  BineGpuHostImageState* out_state) {
    try {
        const Instance* inst = Unwrap(instance);
        if (config == nullptr || out_image == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        BineGpuHostImageConfig effective{};
        if (!CopyAbiStruct(config, effective, bine_gpu_host_image_config_init)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        if (inst == nullptr &&
            (effective.explicit_device == nullptr || effective.explicit_allocator == nullptr)) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        auto created = CoreHostImage::Create(inst, effective);
        if (!created) {
            return static_cast<int32_t>(VK_ERROR_OUT_OF_DEVICE_MEMORY);
        }
        if (out_state != nullptr && !WriteAbiStruct(created->State(), out_state)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        *out_image = reinterpret_cast<BineGpuHostImageHandle>(created.release());
        return static_cast<int32_t>(VK_SUCCESS);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static void AbiHostImageDestroy(BineGpuHostImageHandle image) {
    try {
        delete Unwrap(image);
    } catch (...) {
    }
}

static int32_t AbiHostImageGetState(BineGpuHostImageHandle image,
                                    BineGpuHostImageState* out_state) {
    try {
        const CoreHostImage* img = Unwrap(image);
        if (img == nullptr || out_state == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        return WriteAbiStruct(img->State(), out_state)
                   ? static_cast<int32_t>(VK_SUCCESS)
                   : static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static int32_t AbiComputeImageSetup(const BineGpuImageSetupQuery* query,
                                    BineGpuImageSetupResult* out_setup) {
    try {
        if (query == nullptr || out_setup == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        BineGpuImageSetupQuery effective{};
        if (!CopyAbiStruct(query, effective, bine_gpu_image_setup_query_init)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        BineGpuImageSetupResult res{};
        ComputeImageSetup(effective, res);
        return WriteAbiStruct(res, out_setup)
                   ? static_cast<int32_t>(VK_SUCCESS)
                   : static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static int32_t AbiIsFormatCompatible(uint32_t format_a, uint32_t format_b) {
    try {
        return IsVulkanFormatCompatible(static_cast<vk::Format>(format_a),
                                        static_cast<vk::Format>(format_b))
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiImageLayoutCreate(const BineGpuImageLayoutConfig* config,
                                    BineGpuImageLayoutHandle* out_layout) {
    try {
        if (config == nullptr || out_layout == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        BineGpuImageLayoutConfig effective{};
        if (!CopyAbiStruct(config, effective, bine_gpu_image_layout_config_init)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        auto created = std::make_unique<ImageLayoutTracker>(effective);
        *out_layout = reinterpret_cast<BineGpuImageLayoutHandle>(created.release());
        return static_cast<int32_t>(VK_SUCCESS);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static int32_t AbiImageLayoutClone(BineGpuImageLayoutHandle src,
                                   BineGpuImageLayoutHandle* out_clone) {
    try {
        const ImageLayoutTracker* s = Unwrap(src);
        if (s == nullptr || out_clone == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        auto cloned = std::make_unique<ImageLayoutTracker>(*s);
        *out_clone = reinterpret_cast<BineGpuImageLayoutHandle>(cloned.release());
        return static_cast<int32_t>(VK_SUCCESS);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static void AbiImageLayoutDestroy(BineGpuImageLayoutHandle layout) {
    try {
        delete Unwrap(layout);
    } catch (...) {
    }
}

static int32_t AbiImageLayoutWholeInState(BineGpuImageLayoutHandle layout, int32_t expected_layout,
                                          uint64_t expected_access, uint64_t expected_stage) {
    try {
        const ImageLayoutTracker* l = Unwrap(layout);
        if (l == nullptr) {
            return 0;
        }
        return l->WholeInState(static_cast<vk::ImageLayout>(expected_layout),
                               vk::AccessFlags2{expected_access},
                               vk::PipelineStageFlags2{expected_stage})
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

static uint32_t AbiImageLayoutTransition(BineGpuImageLayoutHandle layout, BineGpuVkImage vk_image,
                                         int32_t dst_layout, uint64_t dst_access,
                                         uint64_t dst_stage,
                                         const BineGpuSubresourceRange* optional_range,
                                         int32_t dcc_barrier_fix,
                                         BineGpuImageBarrier* out_barriers,
                                         uint32_t max_barriers) {
    try {
        ImageLayoutTracker* l = Unwrap(layout);
        if (l == nullptr) {
            return 0u;
        }
        return l->Transition(vk::Image{static_cast<VkImage>(vk_image)},
                             static_cast<vk::ImageLayout>(dst_layout),
                             vk::AccessFlags2{dst_access}, vk::PipelineStageFlags2{dst_stage},
                             optional_range, dcc_barrier_fix != 0, out_barriers, max_barriers);
    } catch (...) {
        return 0u;
    }
}

static int32_t AbiImageViewCreate(BineVkInstanceHandle instance,
                                  const BineGpuImageViewConfig* config,
                                  BineGpuImageViewHandle* out_view,
                                  BineGpuImageViewState* out_state) {
    try {
        const Instance* inst = Unwrap(instance);
        if (inst == nullptr || config == nullptr || out_view == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        BineGpuImageViewConfig effective{};
        if (!CopyAbiStruct(config, effective, bine_gpu_image_view_config_init)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        auto created = CoreImageView::Create(*inst, effective);
        if (!created) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        if (out_state != nullptr && !WriteAbiStruct(created->State(), out_state)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        *out_view = reinterpret_cast<BineGpuImageViewHandle>(created.release());
        return static_cast<int32_t>(VK_SUCCESS);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static void AbiImageViewDestroy(BineGpuImageViewHandle view) {
    try {
        delete Unwrap(view);
    } catch (...) {
    }
}

static int32_t AbiSamplerCreate(BineVkInstanceHandle instance, const BineGpuSamplerConfig* config,
                                BineGpuSamplerHandle* out_sampler,
                                BineGpuVkSampler* out_vk_sampler) {
    try {
        const Instance* inst = Unwrap(instance);
        if (inst == nullptr || config == nullptr || out_sampler == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        BineGpuSamplerConfig effective{};
        if (!CopyAbiStruct(config, effective, bine_gpu_sampler_config_init)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        auto created = CoreSampler::Create(*inst, effective);
        if (!created) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        if (out_vk_sampler != nullptr) {
            *out_vk_sampler = created->Handle();
        }
        *out_sampler = reinterpret_cast<BineGpuSamplerHandle>(created.release());
        return static_cast<int32_t>(VK_SUCCESS);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static void AbiSamplerDestroy(BineGpuSamplerHandle sampler) {
    try {
        delete Unwrap(sampler);
    } catch (...) {
    }
}

static int32_t AbiBlitterCreate(BineVkInstanceHandle instance, BineGpuBlitterHandle* out_blitter) {
    try {
        const Instance* inst = Unwrap(instance);
        if (inst == nullptr || out_blitter == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        auto created = CoreImageBlitter::Create(*inst);
        if (!created) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        *out_blitter = reinterpret_cast<BineGpuBlitterHandle>(created.release());
        return static_cast<int32_t>(VK_SUCCESS);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static void AbiBlitterDestroy(BineGpuBlitterHandle blitter) {
    try {
        delete Unwrap(blitter);
    } catch (...) {
    }
}

static int32_t AbiBlitterCreateTempView(BineGpuBlitterHandle blitter, BineGpuVkImage image,
                                        uint32_t format, uint32_t aspect_mask, uint32_t usage_mask,
                                        BineGpuVkImageView* out_view) {
    try {
        CoreImageBlitter* b = Unwrap(blitter);
        if (b == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        return b->CreateTempView(vk::Image{static_cast<VkImage>(image)},
                                 static_cast<vk::Format>(format),
                                 vk::ImageAspectFlags{aspect_mask},
                                 vk::ImageUsageFlags{usage_mask}, out_view);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static void AbiBlitterDestroyTempView(BineGpuBlitterHandle blitter, BineGpuVkImageView view) {
    try {
        if (CoreImageBlitter* b = Unwrap(blitter)) {
            b->DestroyTempView(view);
        }
    } catch (...) {
    }
}

static int32_t AbiBlitterRecordDraw(BineGpuBlitterHandle blitter, BineGpuVkCommandBuffer cmd,
                                    uint32_t blit_kind, uint32_t num_samples,
                                    uint32_t target_format, BineGpuVkImageView src_view,
                                    uint32_t width, uint32_t height) {
    try {
        CoreImageBlitter* b = Unwrap(blitter);
        if (b == nullptr || cmd == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        return b->RecordDraw(vk::CommandBuffer{static_cast<VkCommandBuffer>(cmd)}, blit_kind,
                             num_samples, static_cast<vk::Format>(target_format),
                             vk::ImageView{static_cast<VkImageView>(src_view)}, width, height);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static int32_t AbiComputeTilerCreate(BineVkInstanceHandle instance,
                                     BineGpuComputeTilerHandle* out_tiler) {
    try {
        const Instance* inst = Unwrap(instance);
        if (inst == nullptr || out_tiler == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        auto created = CoreComputeTiler::Create(*inst);
        if (!created) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        *out_tiler = reinterpret_cast<BineGpuComputeTilerHandle>(created.release());
        return static_cast<int32_t>(VK_SUCCESS);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static void AbiComputeTilerDestroy(BineGpuComputeTilerHandle tiler) {
    try {
        delete Unwrap(tiler);
    } catch (...) {
    }
}

static int32_t AbiComputeTilerRecord(BineGpuComputeTilerHandle tiler, BineGpuVkCommandBuffer cmd,
                                     const BineGpuComputeTilerDispatch* dispatch) {
    try {
        CoreComputeTiler* t = Unwrap(tiler);
        if (t == nullptr || cmd == nullptr || dispatch == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        BineGpuComputeTilerDispatch effective{};
        if (!CopyAbiStruct(dispatch, effective, bine_gpu_compute_tiler_dispatch_init)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        return t->RecordDispatch(vk::CommandBuffer{static_cast<VkCommandBuffer>(cmd)}, effective);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static void AbiViewTraceSetEnabled(int32_t enabled) {
    try {
        ViewTraceRegistry::Instance().SetEnabled(enabled != 0);
    } catch (...) {
    }
}

static int32_t AbiViewTraceIsEnabled() {
    try {
        return ViewTraceRegistry::Instance().IsEnabled() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static uint32_t AbiViewTraceCurrentPass() {
    try {
        return ViewTraceRegistry::Instance().CurrentPass();
    } catch (...) {
        return 0u;
    }
}

static void AbiViewTraceNextPass() {
    try {
        ViewTraceRegistry::Instance().NextPass();
    } catch (...) {
    }
}

static void AbiViewTraceRegister(const BineGpuViewTraceInfo* info) {
    try {
        if (info == nullptr) {
            return;
        }
        BineGpuViewTraceInfo effective{};
        if (CopyAbiStruct(info, effective, bine_gpu_view_trace_info_init)) {
            ViewTraceRegistry::Instance().Register(effective);
        }
    } catch (...) {
    }
}

static void AbiViewTraceUnregister(uint64_t view_handle) {
    try {
        ViewTraceRegistry::Instance().Unregister(view_handle);
    } catch (...) {
    }
}

static int32_t AbiViewTraceLookup(uint64_t view_handle, BineGpuViewTraceLookup* out_lookup) {
    try {
        if (out_lookup == nullptr) {
            return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        BineGpuViewTraceLookup res{};
        ViewTraceRegistry::Instance().Lookup(view_handle, res);
        return WriteAbiStruct(res, out_lookup)
                   ? static_cast<int32_t>(VK_SUCCESS)
                   : static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static int32_t AbiTexReplaceInit(const BineGpuTexReplaceConfig* config) {
    try {
        BineGpuTexReplaceConfig effective{};
        bine_gpu_tex_replace_config_init(&effective);
        if (config != nullptr &&
            !CopyAbiStruct(config, effective, bine_gpu_tex_replace_config_init)) {
            return static_cast<int32_t>(VK_ERROR_INCOMPATIBLE_DRIVER);
        }
        return TexReplaceEngine::Instance().Configure(effective);
    } catch (...) {
        return static_cast<int32_t>(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

static int32_t AbiTexReplaceIsEnabled() {
    try {
        return TexReplaceEngine::Instance().IsEnabled() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiTexReplaceIsDumpEnabled() {
    try {
        return TexReplaceEngine::Instance().IsDumpEnabled() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static uint64_t AbiTexReplaceGeneration() {
    try {
        return TexReplaceEngine::Instance().Generation();
    } catch (...) {
        return 0ull;
    }
}

static void AbiTexReplaceMakeKey(uint32_t format, uint32_t width, uint32_t height,
                                 const uint8_t* level0_bytes, uint64_t level0_size,
                                 BineGpuTexReplaceKey* out_key) {
    try {
        if (out_key == nullptr) {
            return;
        }
        BineGpuTexReplaceKey key{};
        TexReplaceEngine::MakeKey(format, width, height, level0_bytes, level0_size, key);
        (void)WriteAbiStruct(key, out_key);
    } catch (...) {
    }
}

static uint32_t AbiTexReplaceFormatStem(const BineGpuTexReplaceKey* key, char* out_buf,
                                        uint32_t buf_capacity) {
    try {
        if (key == nullptr) {
            return 0u;
        }
        BineGpuTexReplaceKey effective{};
        if (!CopyAbiStruct(key, effective, bine_gpu_tex_replace_key_init)) {
            return 0u;
        }
        const std::string stem = TexReplaceEngine::FormatStem(effective);
        if (out_buf != nullptr && buf_capacity > 0u) {
            const std::size_t n = std::min<std::size_t>(stem.size(), buf_capacity - 1u);
            std::memcpy(out_buf, stem.data(), n);
            out_buf[n] = '\0';
        }
        return static_cast<uint32_t>(stem.size());
    } catch (...) {
        return 0u;
    }
}

static int32_t AbiTexReplaceLookup(const BineGpuTexReplaceKey* key,
                                   BineGpuReplacedTextureView* out_view) {
    try {
        if (key == nullptr || out_view == nullptr) {
            return 0;
        }
        BineGpuTexReplaceKey effective{};
        if (!CopyAbiStruct(key, effective, bine_gpu_tex_replace_key_init)) {
            return 0;
        }
        BineGpuReplacedTextureView view{};
        if (!TexReplaceEngine::Instance().Lookup(effective, view)) {
            return 0;
        }
        if (!WriteAbiStruct(view, out_view)) {
            TexReplaceEngine::Instance().ReleaseView(view.handle);
            return 0;
        }
        return 1;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiTexReplaceLoadFile(const char* file_path, BineGpuReplacedTextureView* out_view) {
    try {
        if (file_path == nullptr || out_view == nullptr) {
            return 0;
        }
        BineGpuReplacedTextureView view{};
        if (!TexReplaceEngine::Instance().LoadFile(file_path, view)) {
            return 0;
        }
        if (!WriteAbiStruct(view, out_view)) {
            TexReplaceEngine::Instance().ReleaseView(view.handle);
            return 0;
        }
        return 1;
    } catch (...) {
        return 0;
    }
}

static void AbiTexReplaceReleaseView(const void* view_handle) {
    try {
        TexReplaceEngine::Instance().ReleaseView(view_handle);
    } catch (...) {
    }
}

static void AbiTexReplacePoll(double now_seconds) {
    try {
        TexReplaceEngine::Instance().Poll(now_seconds);
    } catch (...) {
    }
}

static int32_t AbiTexReplaceShouldDump(const char* stem) {
    try {
        return TexReplaceEngine::Instance().ShouldDump(stem) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

static void AbiTexReplaceNoteRejected(const BineGpuTexReplaceKey* key, const char* why) {
    try {
        if (key == nullptr) {
            return;
        }
        BineGpuTexReplaceKey effective{};
        if (CopyAbiStruct(key, effective, bine_gpu_tex_replace_key_init)) {
            TexReplaceEngine::Instance().NoteRejected(effective, why);
        }
    } catch (...) {
    }
}

static int32_t AbiTexReplaceIsDdsDumpable(uint32_t format, uint32_t width, uint32_t height,
                                          uint32_t* out_level0_bytes) {
    try {
        return TexReplaceEngine::IsDdsDumpable(static_cast<vk::Format>(format), width, height,
                                               out_level0_bytes)
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

static int32_t AbiTexReplaceWriteDds(const char* out_path, uint32_t format, uint32_t width,
                                     uint32_t height, const uint8_t* pixels, uint32_t byte_len) {
    try {
        return TexReplaceEngine::WriteDdsFile(out_path, static_cast<vk::Format>(format), width,
                                              height, pixels, byte_len)
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

BINE_API_EXPORT const BineGpuResourcesApi* bine_gpu_resources_get_api(void) {
    try {
        static const BineGpuResourcesApi kApi = [] {
            BineGpuResourcesApi api{};
            bine_gpu_resources_api_init(&api);

            api.chunk_epoch_init = AbiChunkEpochInit;
            api.chunk_epoch_get_shared = AbiChunkEpochGetShared;
            api.chunk_epoch_bump = AbiChunkEpochBump;
            api.chunk_epoch_is_trapped = AbiChunkEpochIsTrapped;
            api.chunk_epoch_begin_trap_change = AbiChunkEpochBeginTrapChange;
            api.chunk_epoch_end_trap_change = AbiChunkEpochEndTrapChange;

            api.page_watch_create = AbiPageWatchCreate;
            api.page_watch_destroy = AbiPageWatchDestroy;
            api.page_watch_image = AbiPageWatchImage;
            api.page_watch_region = AbiPageWatchRegion;
            api.page_watch_query_page = AbiPageWatchQueryPage;

            api.dirty_tracker_create = AbiDirtyTrackerCreate;
            api.dirty_tracker_destroy = AbiDirtyTrackerDestroy;
            api.dirty_tracker_update_config = AbiDirtyTrackerUpdateConfig;
            api.dirty_tracker_is_modified = AbiDirtyTrackerIsModified;
            api.dirty_tracker_change = AbiDirtyTrackerChange;
            api.dirty_tracker_extend_write_fault = AbiDirtyTrackerExtendWriteFault;
            api.dirty_tracker_invalidate = AbiDirtyTrackerInvalidate;
            api.dirty_tracker_for_each_upload = AbiDirtyTrackerForEachUpload;
            api.dirty_tracker_for_each_download = AbiDirtyTrackerForEachDownload;

            api.write_ticks_create = AbiWriteTicksCreate;
            api.write_ticks_destroy = AbiWriteTicksDestroy;
            api.write_ticks_note = AbiWriteTicksNote;
            api.write_ticks_newest = AbiWriteTicksNewest;

            api.drain_host_write_combine = AbiDrainHostWriteCombine;
            api.buffer_create = AbiBufferCreate;
            api.buffer_create_external = AbiBufferCreateExternal;
            api.buffer_destroy = AbiBufferDestroy;
            api.buffer_get_state = AbiBufferGetState;
            api.buffer_flush = AbiBufferFlush;
            api.buffer_invalidate = AbiBufferInvalidate;

            api.stream_buffer_create = AbiStreamBufferCreate;
            api.stream_buffer_destroy = AbiStreamBufferDestroy;
            api.stream_buffer_map = AbiStreamBufferMap;
            api.stream_buffer_commit = AbiStreamBufferCommit;
            api.stream_buffer_reserve = AbiStreamBufferReserve;
            api.stream_buffer_touch = AbiStreamBufferTouch;
            api.stream_buffer_get_cursors = AbiStreamBufferGetCursors;
            api.stream_buffer_flush = AbiStreamBufferFlush;
            api.stream_buffer_invalidate = AbiStreamBufferInvalidate;

            api.fault_buffer_create = AbiFaultBufferCreate;
            api.fault_buffer_destroy = AbiFaultBufferDestroy;
            api.fault_buffer_begin_scan = AbiFaultBufferBeginScan;
            api.fault_buffer_collect_slot = AbiFaultBufferCollectSlot;

            api.image_set_policy = AbiImageSetPolicy;
            api.image_trim_recycled = AbiImageTrimRecycled;
            api.image_spares_start = AbiImageSparesStart;
            api.image_spares_stop = AbiImageSparesStop;
            api.image_spares_trim = AbiImageSparesTrim;

            api.host_image_create = AbiHostImageCreate;
            api.host_image_destroy = AbiHostImageDestroy;
            api.host_image_get_state = AbiHostImageGetState;

            api.compute_image_setup = AbiComputeImageSetup;
            api.is_format_compatible = AbiIsFormatCompatible;

            api.image_layout_create = AbiImageLayoutCreate;
            api.image_layout_clone = AbiImageLayoutClone;
            api.image_layout_destroy = AbiImageLayoutDestroy;
            api.image_layout_whole_in_state = AbiImageLayoutWholeInState;
            api.image_layout_transition = AbiImageLayoutTransition;

            api.image_view_create = AbiImageViewCreate;
            api.image_view_destroy = AbiImageViewDestroy;

            api.sampler_create = AbiSamplerCreate;
            api.sampler_destroy = AbiSamplerDestroy;

            api.blitter_create = AbiBlitterCreate;
            api.blitter_destroy = AbiBlitterDestroy;
            api.blitter_create_temp_view = AbiBlitterCreateTempView;
            api.blitter_destroy_temp_view = AbiBlitterDestroyTempView;
            api.blitter_record_draw = AbiBlitterRecordDraw;

            api.compute_tiler_create = AbiComputeTilerCreate;
            api.compute_tiler_destroy = AbiComputeTilerDestroy;
            api.compute_tiler_record = AbiComputeTilerRecord;

            api.view_trace_set_enabled = AbiViewTraceSetEnabled;
            api.view_trace_is_enabled = AbiViewTraceIsEnabled;
            api.view_trace_current_pass = AbiViewTraceCurrentPass;
            api.view_trace_next_pass = AbiViewTraceNextPass;
            api.view_trace_register = AbiViewTraceRegister;
            api.view_trace_unregister = AbiViewTraceUnregister;
            api.view_trace_lookup = AbiViewTraceLookup;

            api.tex_replace_init = AbiTexReplaceInit;
            api.tex_replace_is_enabled = AbiTexReplaceIsEnabled;
            api.tex_replace_is_dump_enabled = AbiTexReplaceIsDumpEnabled;
            api.tex_replace_generation = AbiTexReplaceGeneration;
            api.tex_replace_make_key = AbiTexReplaceMakeKey;
            api.tex_replace_format_stem = AbiTexReplaceFormatStem;
            api.tex_replace_lookup = AbiTexReplaceLookup;
            api.tex_replace_load_file = AbiTexReplaceLoadFile;
            api.tex_replace_release_view = AbiTexReplaceReleaseView;
            api.tex_replace_poll = AbiTexReplacePoll;
            api.tex_replace_should_dump = AbiTexReplaceShouldDump;
            api.tex_replace_note_rejected = AbiTexReplaceNoteRejected;
            api.tex_replace_is_dds_dumpable = AbiTexReplaceIsDdsDumpable;
            api.tex_replace_write_dds = AbiTexReplaceWriteDds;

            return api;
        }();
        return &kApi;
    } catch (...) {
        return nullptr;
    }
}

} // extern "C"
