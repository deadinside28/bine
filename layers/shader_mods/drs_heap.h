// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// bine shader mods: per-device VK_EXT_descriptor_heap state and GPU-readable DRS descriptor table.
//
// One-frame transition caveat:
// The DRS table is a single HOST_VISIBLE|HOST_COHERENT buffer per VkDevice updated by the CPU on
// command recording / submit / present only when the set of currently-DRS-scaled images, upscale
// sources, or scale state changes (NoteDrsRenderTargets / NoteNonDrsImageWrites /
// NoteUpscaledSource). During a transition frame (e.g. DRS turning on/off, a new render target
// entering the set, or a target being rewritten at full resolution), an in-flight frame N on the
// GPU may observe frame N+1's table update for one frame. In steady state, no rebuild occurs.

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <unordered_set>
#include <vector>

#include <vulkan/vulkan.h>

namespace BineShaderMods::DrsHeap {

constexpr uint32_t kMaxTableEntries = 64;
constexpr uint32_t kTableRingSlots = 4;
constexpr uint32_t kLayerJitterPushOffset = 248;

struct InlineHeapCmdState {
    static constexpr uint32_t kInlinePushBytes = 256;
    uint64_t resource_heap_address = 0;
    uint64_t resource_heap_size = 0;
    uint32_t max_push_data_size = 0;
    uint32_t push_min = UINT32_MAX;
    uint32_t push_max = 0;
    uint32_t push_size = 0;
    uint32_t push_seq = 1;
    bool has_resource_heap = false;
    bool has_push_data = false;
    bool using_heap_vec = false;
    bool layer_jitter_pushed = false;
    bool layer_jitter_active = false;
    uint8_t inline_pad[3]{};
    float layer_jitter_ndc[2] = {0.0f, 0.0f};
    std::array<uint8_t, kInlinePushBytes> push_inline{};
};

struct TableHeader {
    uint32_t count;
    uint32_t generation;
    uint32_t pad0;
    uint32_t pad1;
};

struct TableEntry {
    uint64_t hash;
    float scale_x;
    float scale_y;
};

struct TableEntry32 {
    uint32_t hash;
    float scale_x;
    float scale_y;
    uint32_t flags;
};

struct TableBuffer {
    TableHeader header;
    TableEntry entries[kMaxTableEntries];
};

static_assert(sizeof(TableHeader) == 16);
static_assert(sizeof(TableEntry) == 16);
static_assert(sizeof(TableEntry32) == 16);
static_assert(sizeof(TableBuffer) == 16 + kMaxTableEntries * 16);

constexpr uint32_t kMaxKinematicEntries = 64;
constexpr uint32_t kMaxKinematicBoneVec4s = 2048;
constexpr uint32_t kSceneInfoRingSlots = 63;
constexpr uint32_t kSceneInfoSlotOffsetMask = 0x3F0u;

struct SceneObjectMvInfoSlot {
    uint32_t generation;
    uint32_t active_byte_offset;
    uint32_t stride;
    uint32_t packed_h;
};
static_assert(sizeof(SceneObjectMvInfoSlot) == 16);

struct KinematicTableHeader {
    uint32_t count;
    uint32_t generation;
    uint32_t pad0;
    uint32_t pad1;
};

struct KinematicHistoryEntry {
    uint32_t hash_lo;
    uint32_t hash_hi;
    uint32_t bone_vec4_offset;
    uint32_t bone_count;
    float prev_m[16];
};

struct KinematicHistoryBuffer {
    KinematicTableHeader header;
    KinematicHistoryEntry entries[kMaxKinematicEntries];
    float prev_bones_vec4[kMaxKinematicBoneVec4s * 4];
};

static_assert(sizeof(KinematicTableHeader) == 16);
static_assert(sizeof(KinematicHistoryEntry) == 80);
static_assert(sizeof(KinematicHistoryBuffer) ==
              16 + kMaxKinematicEntries * 80 + kMaxKinematicBoneVec4s * 16);

// Contract accessors (consumed by stage 2 SPIR-V rewrite).
// post_upscale=false returns the PRE table (all DRS render targets);
// post_upscale=true returns the POST table (PRE minus pre-UI upscale sources).
uint64_t TableAddress(VkDevice device, bool post_upscale = false);
/// BDA of immutable ring slot `ring_index % kTableRingSlots` for multi-frame transition isolation.
uint64_t TableRingAddress(VkDevice device, uint32_t ring_index, bool post_upscale = false);
/// Advances the active table ring slot on frame rollover so in-flight GPU frames read stable snapshots.
uint32_t AdvanceTableRingSlot(VkDevice device);
/// BDA of the per-device 32-bit float mip LOD bias slot (0.0 when DRS/mip-bias is off).
uint64_t MipBiasAddress(VkDevice device);
void SetMipLodBias(VkDevice device, float bias);
/// BDA of the cross-frame single-MVP & bone-palette kinematic history table (canonical slot [0]).
uint64_t KinematicTableAddress(VkDevice device);
uint64_t KinematicRingAddress(VkDevice device, uint32_t ring_index);
void WriteKinematicHistory(VkDevice device, const KinematicHistoryEntry* entries,
                           uint32_t entry_count, const float* bone_vec4_data,
                           uint32_t bone_vec4_count);
uint32_t DescriptorWords(VkDevice device, VkDescriptorType type);
bool HeapMode(VkDevice device);
bool UseHash64(VkDevice device);

/// 32-bit FNV-1a over 32-bit little-endian words of descriptor bytes (fallback when shaderInt64 is absent).
uint32_t HashDescriptorWords(const uint32_t* words, uint32_t word_count);
/// 64-bit FNV-1a over 32-bit little-endian words of descriptor bytes.
uint64_t HashDescriptorWords64(const uint32_t* words, uint32_t word_count);

void NoteDevice(VkDevice device, VkPhysicalDevice physical, VkInstance instance,
                PFN_vkGetInstanceProcAddr next_gipa,
                PFN_vkCreateBuffer create_buffer, PFN_vkDestroyBuffer destroy_buffer,
                PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements,
                PFN_vkAllocateMemory allocate_memory, PFN_vkFreeMemory free_memory,
                PFN_vkBindBufferMemory bind_buffer_memory,
                PFN_vkMapMemory map_memory, PFN_vkUnmapMemory unmap_memory,
                PFN_vkGetBufferDeviceAddress get_buffer_device_address,
                bool shader_int64 = true);

void ForgetDevice(VkDevice device);

void NoteWrittenResourceDescriptors(VkDevice device, uint32_t resource_count,
                                    const VkResourceDescriptorInfoEXT* resources,
                                    const VkHostAddressRangeEXT* descriptors);

/// Classifies a vkCreateImage image for the descriptor-hash prefilter. `can_be_drs_target` is
/// false only for images the DRS viewport can never put into its target set (no colour/depth/
/// storage/input-attachment/fragment-shading-rate/fragment-density usage, multisampled, transient
/// attachment, or no TRANSFER_SRC); their descriptor writes then skip hashing. Unknown images
/// (swapchain/external) are never classified and stay hashed, so a missing classification can
/// only cost time, not correctness.
void NoteImage(VkDevice device, VkImage image, bool can_be_drs_target);

void ForgetImage(VkDevice device, VkImage image);

void NoteDrsRenderTargets(VkDevice device, const std::unordered_set<VkImage>& images,
                          float scale_x, float scale_y);

/// Removes images written at full resolution by a non-DRS pass or unscaled dispatch from both
/// PRE and POST tables (change-only: no rebuild if none of `images` is currently tracked).
void NoteNonDrsImageWrites(VkDevice device, const VkImage* images, size_t count);
void NoteNonDrsImageWrites(VkDevice device, const std::vector<VkImage>& images);

/// Records an image that TryRunSynthesizedUpscalerBeforeUi upscaled in place so the POST table
/// excludes it while keeping other DRS images scaled for the rest of the frame.
void NoteUpscaledSource(VkDevice device, VkImage image);
/// True when the image is a DRS target that this frame's upscale already brought to full size.
bool IsUpscaledSource(VkDevice device, VkImage image);

uint64_t TableMutationEpoch();

namespace detail {
extern std::atomic<uint64_t> g_table_rebuild_seq;
} // namespace detail

inline uint64_t TableRebuildSeq() noexcept {
    return detail::g_table_rebuild_seq.load(std::memory_order_acquire);
}

#ifdef VK_EXT_descriptor_heap
void NoteBindResourceHeap(VkCommandBuffer cmd, const VkBindHeapInfoEXT* bind_info);
void NoteBindResourceHeapFast(VkDevice device, VkCommandBuffer cmd,
                              const VkBindHeapInfoEXT* bind_info);
void NoteBindSamplerHeap(VkCommandBuffer cmd, const VkBindHeapInfoEXT* bind_info);
void NoteBindSamplerHeapFast(VkDevice device, VkCommandBuffer cmd,
                             const VkBindHeapInfoEXT* bind_info);
void NotePushData(VkCommandBuffer cmd, const VkPushDataInfoEXT* push_data_info);
void NotePushDataFast(VkDevice device, PFN_vkCmdPushDataEXT next_push, VkCommandBuffer cmd,
                      const VkPushDataInfoEXT* push_data_info);
#endif

// Buffer device address interval map and heap UBO descriptor resolution in heap mode.
void NoteBuffer(VkDevice device, VkBuffer buffer, VkDeviceSize size);
void ForgetBuffer(VkDevice device, VkBuffer buffer);
void NoteBufferAddress(VkDevice device, VkBuffer buffer, VkDeviceAddress address);
void NoteBufferMemory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory,
                      VkDeviceSize memory_offset);
void NoteMemoryAllocation(VkDevice device, VkDeviceMemory memory, uint32_t memory_type_index,
                          VkPhysicalDevice physical, VkInstance instance,
                          PFN_vkGetInstanceProcAddr next_gipa);
void ForgetMemoryAllocation(VkDevice device, VkDeviceMemory memory);
void NoteMemoryMap(VkDevice device, VkDeviceMemory memory, void* pointer, VkDeviceSize offset,
                   VkDeviceSize size);
void ForgetMemoryMap(VkDevice device, VkDeviceMemory memory);

struct ResolvedBufferAddress {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize buffer_size = 0;
};
void ResolveBufferAddresses(VkDevice device, const uint64_t* addresses, size_t count,
                            ResolvedBufferAddress* out);
InlineHeapCmdState* TryBindInlineHeapCmd(VkDevice device, VkCommandBuffer cmd) noexcept;
void ReadPushAddresses(VkCommandBuffer cmd, const uint32_t* push_offsets, size_t count,
                       uint64_t* out_addresses);
void ReadPushAddressesKnown(const InlineHeapCmdState* known_chs, VkCommandBuffer cmd,
                            const uint32_t* push_offsets, size_t count,
                            uint64_t* out_addresses) noexcept;

struct HeapUboDescriptorQuery {
    uint64_t heap_base = 0;
    uint64_t heap_byte_offset = 0;
};
struct ResolvedHeapUbo {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize range = 0;
};
struct ResolvedWritableHeapUbo {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize range = 0;
    uint8_t* mapped_ptr = nullptr;
    VkDeviceSize writable_bytes = 0;
    bool is_host_cached = false;
};
void ReadHeapPushOffsets(VkCommandBuffer cmd, const uint32_t* push_offsets, size_t count,
                         uint64_t* out_heap_base, uint64_t* out_heap_size,
                         uint32_t* out_push_indices);
void ReadHeapPushOffsetsKnown(const InlineHeapCmdState* known_chs, VkCommandBuffer cmd,
                              const uint32_t* push_offsets, size_t count,
                              uint64_t* out_heap_base, uint64_t* out_heap_size,
                              uint32_t* out_push_indices) noexcept;
uint32_t GetCommandPushSeq(VkCommandBuffer cmd);
void ResolveHeapUboDescriptors(VkDevice device, const HeapUboDescriptorQuery* queries,
                               size_t count, ResolvedHeapUbo* out);
void ResolveAndMapHeapUboDescriptors(VkDevice device, const HeapUboDescriptorQuery* queries,
                                     size_t count, ResolvedWritableHeapUbo* out);
void ResolveAndMapBufferAddresses(VkDevice device, const uint64_t* addresses, size_t count,
                                  ResolvedWritableHeapUbo* out);
bool ReadMappedBufferBytes(VkDevice device, VkBuffer buffer, VkDeviceSize offset,
                           VkDeviceSize max_bytes, std::vector<uint8_t>* out);

void BeginCommandBuffer(VkCommandBuffer cmd);
void ResetCommandBuffer(VkCommandBuffer cmd);
void NoteCommandBuffers(VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers);
void ReleaseCommandBuffers(VkCommandPool pool, uint32_t count, const VkCommandBuffer* buffers);
void ResetCommandPool(VkCommandPool pool);
void ForgetCommandPool(VkCommandPool pool);

/// Restores the application's descriptor-heap state (resource & sampler heaps, shadowed push data,
/// currently chosen graphics/compute pipelines, and viewport/scissor) on `cmd` after the layer
/// recorded its own commands (e.g. classic descriptor sets / push constants / pipelines) into `cmd`.
void RestoreAppHeapState(VkCommandBuffer cmd);

bool SupportsLayerJitterPush(VkDevice device);
void SetLayerJitterPush(VkCommandBuffer cmd, bool active, float jx_ndc, float jy_ndc,
                        bool ensure_valid = false);
bool GetCommandLayerJitterPush(VkCommandBuffer cmd, bool* out_active, float* out_jx_ndc,
                               float* out_jy_ndc);

/// Per-device 1-bit-per-pixel transparent draw mask buffer (lazy-allocated when a
/// `blend0_on && depth_write_off` pipeline is patched).
uint64_t TransparentMaskAddress(VkDevice device);
VkBuffer TransparentMaskBuffer(VkDevice device);
VkDeviceSize TransparentMaskSize(VkDevice device);
void SetTransparentMaskStride(VkDevice device, uint32_t stride_px);

/// Per-device packed RG16F (`uint32_t` via `packHalf2x16`) per-object motion vector buffer
/// (lazy-allocated when an object-MV pipeline variant is compiled).
constexpr uint32_t kObjectMvMaxPixels = 4u * 1024u * 1024u;
uint64_t ObjectMvAddress(VkDevice device);
VkBuffer ObjectMvBuffer(VkDevice device);
VkDeviceSize ObjectMvSize(VkDevice device);
uint64_t ObjectMvInfoAddress(VkDevice device);
void SetObjectMvInfo(VkDevice device, uint32_t render_w, uint32_t render_h, bool y_flipped);
void WriteSceneObjectMvInfo(VkDevice device, uint64_t scene_id, uint32_t render_w,
                            uint32_t render_h, bool y_flipped);
void BindSceneObjectMvInfoCmd(VkCommandBuffer cmd, VkDevice device, uint64_t scene_id,
                              PFN_vkCmdUpdateBuffer cmd_update_buffer,
                              PFN_vkCmdPipelineBarrier cmd_pipeline_barrier);
bool ReadSceneObjectMvInfo(VkDevice device, uint64_t scene_id, uint32_t* out_stride,
                           uint32_t* out_render_h, bool* out_y_flipped);

/// Per-device byte-per-pixel reactive-mask buffer (a `uint32_t` per pixel, unpacked to R8_UNORM),
/// written by the patched transparent/additive fragment shaders. Lazy-allocated when a reactive
/// pipeline variant is compiled.
constexpr uint32_t kReactiveMaxPixels = 4u * 1024u * 1024u;
uint64_t ReactiveMaskAddress(VkDevice device);
VkBuffer ReactiveMaskBuffer(VkDevice device);
VkDeviceSize ReactiveMaskSize(VkDevice device);

/// GPU-ordered synchronization of PRE/POST tables into canonical [0]/[1] via vkCmdUpdateBuffer
/// so CPU table rebuilds never race with already-recorded GPU commands. Must be called outside
/// render passes.
void SyncTablesToCmd(VkCommandBuffer cmd, VkDevice device,
                     PFN_vkCmdUpdateBuffer cmd_update_buffer,
                     PFN_vkCmdPipelineBarrier cmd_pipeline_barrier);
void QueryPostTableDiag(VkDevice device, VkImage image, uint64_t* out_hash, float* out_scale_x,
                        float* out_scale_y);

} // namespace BineShaderMods::DrsHeap
