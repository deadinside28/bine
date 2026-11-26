// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// VKD3D-Proton descriptor paths of the bine layer:
//   * the sorted binding list (descriptor_bindings.h) under a 16k bindless array: binary-search
//     updates, bounded contract sampling that still reaches the last element;
//   * DescriptorBufferTracker (descriptor_buffer_tracker.h) with a fake mapping: BDA -> buffer,
//     host map, XXH3-64 of the opaque descriptor bytes and VkGetDescriptorSetLayoutBindingOffsetEXT
//     offsets resolve back to VkImageView;
//   * optionally, the same tracker against a real VK_EXT_descriptor_buffer device (lavapipe/RADV).
//
// The headless update-template path through the real layer is in test_descriptor_advanced.sh
// (BINE_TEST_UPDATE_TEMPLATE=1 of test_frame_pipeline_sdk.cpp).

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <vulkan/vulkan.h>

#include "descriptor_bindings.h"
#include "descriptor_buffer_tracker.h"

namespace {

#define CHECK(condition)                                                                         \
    do {                                                                                         \
        if (!(condition)) {                                                                      \
            std::fprintf(stderr, "test_descriptor_advanced: %s:%d: %s\n", __FILE__, __LINE__,     \
                         #condition);                                                            \
            return 1;                                                                            \
        }                                                                                        \
    } while (0)

template <typename T>
T Handle(uintptr_t value) {
    return reinterpret_cast<T>(value);
}

VkDeviceAddress Address(uint64_t value) {
    return static_cast<VkDeviceAddress>(value);
}

int TestBindings() {
    using namespace BineShaderMods::Frames;
    const uint32_t elements = 16384;
    std::vector<DescriptorBinding> bindings;
    const auto start = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < elements; ++i) {
        UpsertDescriptorBinding(&bindings,
                                DescriptorBinding{0, i, Handle<VkImageView>(0x100000 + i),
                                                  VK_IMAGE_LAYOUT_GENERAL, false});
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    CHECK(bindings.size() == elements);
    CHECK(bindings.front().array_element == 0 && bindings.back().array_element == elements - 1);
    CHECK(std::is_sorted(bindings.begin(), bindings.end(), DescriptorBindingLess));

    // Replace in place, then a range removal: the vector stays sorted and the replacement is not
    // appended after a later binding.
    UpsertDescriptorBinding(&bindings, DescriptorBinding{0, 5000, Handle<VkImageView>(0xDEAD),
                                                         VK_IMAGE_LAYOUT_GENERAL, true});
    CHECK(bindings.size() == elements);
    CHECK(bindings[5000].view == Handle<VkImageView>(0xDEAD) && bindings[5000].storage);
    UpsertDescriptorBinding(&bindings, DescriptorBinding{2, 7, Handle<VkImageView>(0xBEEF),
                                                         VK_IMAGE_LAYOUT_GENERAL, false});
    CHECK(bindings.back().binding == 2 && bindings.back().array_element == 7);
    RemoveDescriptorBindingRange(&bindings, 0, 100, 100);
    CHECK(bindings.size() == elements - 100 + 1);
    const auto hundred = std::lower_bound(bindings.begin(), bindings.end(),
                                          DescriptorBinding{0, 100, VK_NULL_HANDLE,
                                                            VK_IMAGE_LAYOUT_UNDEFINED, false},
                                          DescriptorBindingLess);
    CHECK(hundred == bindings.end() || hundred->array_element != 100);
    RemoveDescriptorBindingRange(&bindings, 2, 7, 1);

    // The contract reader samples the 16k array instead of walking it: at most 64 entries, first
    // and last included, and the list is never scanned beyond the cap.
    size_t visits = 0;
    uint32_t first = UINT32_MAX;
    uint32_t last = 0;
    const auto visit = [&](const DescriptorBinding& binding) {
        ++visits;
        first = std::min(first, binding.array_element);
        last = std::max(last, binding.array_element);
    };
    VisitDescriptorBindings(bindings, 64, 256, visit);
    CHECK(visits == 64);
    CHECK(first == 0 && last == elements - 1);

    // A total cap also bounds several bindings.
    std::vector<DescriptorBinding> many;
    for (uint32_t binding = 0; binding < 8; ++binding) {
        for (uint32_t element = 0; element < 100; ++element) {
            many.push_back(DescriptorBinding{binding, element, Handle<VkImageView>(0x200000),
                                             VK_IMAGE_LAYOUT_GENERAL, false});
        }
    }
    visits = 0;
    VisitDescriptorBindings(many, 64, 256, visit);
    CHECK(visits == 256);

    const double microseconds =
        std::chrono::duration<double, std::micro>(elapsed).count();
    std::printf("bindings: %u upserts in %.0f us, sampled %zu views (bounded)\n", elements,
                microseconds, visits);
    return 0;
}

int TestTrackerUnit() {
    using namespace BineShaderMods::Descriptors;
    Reset();
    VkPhysicalDeviceDescriptorBufferPropertiesEXT properties{};
    properties.sampledImageDescriptorSize = 16;
    properties.storageImageDescriptorSize = 16;
    NoteDescriptorSizes(properties);

    const VkDevice device = Handle<VkDevice>(1);
    const VkBuffer buffer = Handle<VkBuffer>(0x1000);
    const VkDeviceMemory memory = Handle<VkDeviceMemory>(0x77);
    const VkDescriptorSetLayout set_layout = Handle<VkDescriptorSetLayout>(0x2000);
    const VkPipelineLayout pipeline_layout = Handle<VkPipelineLayout>(0x3000);
    const VkCommandBuffer command_buffer = Handle<VkCommandBuffer>(0x5000);
    const VkImageView sampled_view = Handle<VkImageView>(0x4000);
    const VkImageView storage_view = Handle<VkImageView>(0x5000);

    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = 65536;
    buffer_info.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT;
    NoteBuffer(device, buffer, &buffer_info);
    NoteBufferAddress(buffer, Address(0xdead0000));
    NoteBufferMemory(buffer, memory, 0x100);
    std::vector<unsigned char> mapped(0x20000, 0);
    NoteMemoryMap(memory, mapped.data(), 0, mapped.size());

    const VkDescriptorSetLayoutBinding bindings[2] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1024, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    layout_info.bindingCount = 2;
    layout_info.pBindings = bindings;
    NoteDescriptorSetLayout(device, set_layout, &layout_info);

    VkPipelineLayoutCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeline_info.setLayoutCount = 1;
    pipeline_info.pSetLayouts = &set_layout;
    NotePipelineLayout(device, pipeline_layout, &pipeline_info);

    const size_t descriptor_size = DescriptorSize(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
    CHECK(descriptor_size == 16);
    NoteSetLayoutBindingOffset(set_layout, 1, 1024 * descriptor_size);
    // The layer only knows a view when vkGetDescriptorEXT built the same opaque bytes; element 0
    // and the last element (the sampled positions of a bounded 1024-element array) are marked.
    // Distinct byte patterns per slot: in a real run the driver writes different opaque bytes.
    unsigned char* base = mapped.data() + 0x100;
    base[0] = 0x11;
    base[1023 * descriptor_size] = 0x22;
    base[1024 * descriptor_size + 2 * descriptor_size] = 0x33;
    NoteDescriptor(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, base, descriptor_size, sampled_view,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    NoteDescriptor(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, base + 1023 * descriptor_size,
                   descriptor_size, Handle<VkImageView>(0x4001), VK_IMAGE_LAYOUT_GENERAL);
    NoteDescriptor(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                   base + 1024 * descriptor_size + 2 * descriptor_size, descriptor_size,
                   storage_view, VK_IMAGE_LAYOUT_GENERAL);

    const VkDescriptorBufferBindingInfoEXT binding_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT, nullptr, Address(0xdead0000),
        VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT};
    const uint32_t buffer_index = 0;
    const VkDeviceSize set_offset = 0;
    BindDescriptorBuffers(command_buffer, 1, &binding_info);
    SetDescriptorBufferOffsets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            pipeline_layout, 0, 1, &buffer_index, &set_offset);
    std::vector<BoundImage> images;
    DescriptorBufferImages(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                           &images);
    CHECK(images.size() == 3);
    const auto has = [&](VkImageView view, VkImageLayout layout, bool storage) {
        return std::any_of(images.begin(), images.end(), [&](const BoundImage& image) {
            return image.view == view && image.layout == layout && image.storage == storage;
        });
    };
    CHECK(has(sampled_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false));
    CHECK(has(Handle<VkImageView>(0x4001), VK_IMAGE_LAYOUT_GENERAL, false));
    CHECK(has(storage_view, VK_IMAGE_LAYOUT_GENERAL, true));

    // Buffer offset is part of the address: binding 1 starts at the set layout size of binding 0
    // in a real layout; here NoteDescriptorSetLayoutBindingOffset is not called (offset 0), so the
    // storage descriptor was placed right after the sampled array and resolves by its bytes.
    ForgetCommandBuffer(command_buffer);
    std::vector<BoundImage> forgotten;
    DescriptorBufferImages(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                           &forgotten);
    CHECK(forgotten.empty());

    // A sub-allocated descriptor heap: vkd3d-proton binds buffer.address + heap_offset, so an
    // exact address_buffers lookup would miss every binding of the heap.
    const VkDeviceAddress sub_address = Address(0xdead0000 + 0x8000);
    unsigned char* sub_descriptor = mapped.data() + 0x100 + 0x8000 + 0x40;
    std::memset(sub_descriptor, 0xA5, descriptor_size);
    const VkImageView sub_view = Handle<VkImageView>(0x4100);
    NoteDescriptor(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, sub_descriptor, descriptor_size, sub_view,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    const VkCommandBuffer sub_buffer = Handle<VkCommandBuffer>(0x5001);
    const VkDescriptorBufferBindingInfoEXT sub_binding = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT, nullptr, sub_address,
        VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT};
    const VkDeviceSize sub_offset = 0x40;
    BindDescriptorBuffers(sub_buffer, 1, &sub_binding);
    SetDescriptorBufferOffsets(sub_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1,
                               &buffer_index, &sub_offset);
    std::vector<BoundImage> sub_images;
    DescriptorBufferImages(sub_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                           &sub_images);
    CHECK(sub_images.size() == 1);
    CHECK(sub_images[0].view == sub_view);

    // The same descriptor bytes without the sub-allocation wrap: proves the check above failed
    // for the missing address, not for a wrong hash.
    unsigned char* low_descriptor = mapped.data() + 0x100 + 0x40;
    std::memset(low_descriptor, 0x5A, descriptor_size);
    const VkImageView wrapped_view = Handle<VkImageView>(0x4101);
    NoteDescriptor(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, low_descriptor, descriptor_size,
                   wrapped_view, VK_IMAGE_LAYOUT_GENERAL);
    const VkCommandBuffer plain_buffer = Handle<VkCommandBuffer>(0x5002);
    const VkDescriptorBufferBindingInfoEXT plain_binding = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT, nullptr, Address(0xdead0000),
        VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT};
    BindDescriptorBuffers(plain_buffer, 1, &plain_binding);
    SetDescriptorBufferOffsets(plain_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0,
                               1, &buffer_index, &sub_offset);
    std::vector<BoundImage> plain_images;
    DescriptorBufferImages(plain_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                           &plain_images);
    CHECK(plain_images.size() == 1 && plain_images[0].view == wrapped_view);

    // A set offset that wraps uint64_t would pass `offset > host_size` and read out of bounds:
    // base (0x8000) + 0xFFFFFFFFFFFF8040 wraps to 0x40 where wrapped_view lives.
    const VkCommandBuffer wrap_buffer = Handle<VkCommandBuffer>(0x5003);
    const VkDeviceSize wrap_offset = static_cast<VkDeviceSize>(0xFFFFFFFFFFFF8040ull);
    BindDescriptorBuffers(wrap_buffer, 1, &sub_binding);
    SetDescriptorBufferOffsets(wrap_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0,
                               1, &buffer_index, &wrap_offset);
    std::vector<BoundImage> wrap_images;
    DescriptorBufferImages(wrap_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                           &wrap_images);
    CHECK(wrap_images.empty());

    // vkGetDescriptorEXT's dataSize is a capacity and may exceed *DescriptorSize; the cache key
    // must use the canonical descriptor size, not the capacity.
    std::vector<unsigned char> oversized(descriptor_size + 16, 0x3C);
    const VkImageView oversized_view = Handle<VkImageView>(0x4102);
    NoteDescriptor(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, oversized.data(), oversized.size(),
                   oversized_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    VkImageView resolved_view = VK_NULL_HANDLE;
    VkImageLayout resolved_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    CHECK(ResolveDescriptor(oversized.data(), descriptor_size, &resolved_view, &resolved_layout));
    CHECK(resolved_view == oversized_view);
    CHECK(resolved_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    CHECK(!ResolveDescriptor(oversized.data(), oversized.size(), &resolved_view,
                             &resolved_layout));

    ForgetDevice(device);
    Reset();
    std::printf("descriptor buffer tracker: BDA/map/hash/offsets resolve 3/3 views\n");
    return 0;
}

int TestMutableDescriptors() {
    using namespace BineShaderMods::Descriptors;
    Reset();
    VkPhysicalDeviceDescriptorBufferPropertiesEXT properties{};
    properties.sampledImageDescriptorSize = 16;
    properties.storageImageDescriptorSize = 24;
    properties.combinedImageSamplerDescriptorSize = 32;
    properties.uniformBufferDescriptorSize = 48;
    NoteDescriptorSizes(properties);

    const VkDevice device = Handle<VkDevice>(1);
    const VkBuffer buffer = Handle<VkBuffer>(0x1100);
    const VkDeviceMemory memory = Handle<VkDeviceMemory>(0x78);
    const VkDescriptorSetLayout set_layout = Handle<VkDescriptorSetLayout>(0x2100);
    const VkPipelineLayout pipeline_layout = Handle<VkPipelineLayout>(0x3100);
    const VkCommandBuffer command_buffer = Handle<VkCommandBuffer>(0x5100);

    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = 0x10000;
    buffer_info.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT;
    NoteBuffer(device, buffer, &buffer_info);
    NoteBufferAddress(buffer, Address(0xbeef0000));
    NoteBufferMemory(buffer, memory, 0);
    std::vector<unsigned char> mapped(0x10000, 0);
    NoteMemoryMap(memory, mapped.data(), 0, mapped.size());

    // A mutable binding whose list allows a 48-byte uniform buffer: the array elements are spaced
    // by the largest allowed descriptor (48), not by the 16/24-byte image descriptors. Both image
    // types of the list and the standard image bindings around it must resolve.
    const VkDescriptorSetLayoutBinding bindings[3] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 4, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    const VkDescriptorType mutable_types[] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                              VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    const VkMutableDescriptorTypeListEXT mutable_lists[3] = {
        {0, nullptr},
        {3, mutable_types},
        {0, nullptr},
    };
    VkMutableDescriptorTypeCreateInfoEXT mutable_info{};
    mutable_info.sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT;
    mutable_info.mutableDescriptorTypeListCount = 3;
    mutable_info.pMutableDescriptorTypeLists = mutable_lists;
    VkDescriptorSetLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    layout_info.pNext = &mutable_info;
    layout_info.bindingCount = 3;
    layout_info.pBindings = bindings;
    NoteDescriptorSetLayout(device, set_layout, &layout_info);

    VkPipelineLayoutCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeline_info.setLayoutCount = 1;
    pipeline_info.pSetLayouts = &set_layout;
    NotePipelineLayout(device, pipeline_layout, &pipeline_info);

    const VkDeviceSize mutable_offset = 48;
    const VkDeviceSize storage_offset = mutable_offset + 4 * 48;
    NoteSetLayoutBindingOffset(set_layout, 0, 0);
    NoteSetLayoutBindingOffset(set_layout, 1, mutable_offset);
    NoteSetLayoutBindingOffset(set_layout, 2, storage_offset);

    const VkImageView plain_view = Handle<VkImageView>(0x6000);
    const VkImageView mutable_sampled_view = Handle<VkImageView>(0x6001);
    const VkImageView mutable_storage_view = Handle<VkImageView>(0x6002);
    const VkImageView plain_storage_view = Handle<VkImageView>(0x6003);
    unsigned char* base = mapped.data();
    base[0] = 0x11;
    unsigned char* mutable_sampled = base + mutable_offset + 1 * 48;
    mutable_sampled[0] = 0x22;
    unsigned char* mutable_storage = base + mutable_offset + 3 * 48;
    mutable_storage[0] = 0x33;
    unsigned char* plain_storage = base + storage_offset;
    plain_storage[0] = 0x44;
    NoteDescriptor(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, base, properties.sampledImageDescriptorSize,
                   plain_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    NoteDescriptor(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, mutable_sampled,
                   properties.sampledImageDescriptorSize, mutable_sampled_view,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    NoteDescriptor(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, mutable_storage,
                   properties.storageImageDescriptorSize, mutable_storage_view,
                   VK_IMAGE_LAYOUT_GENERAL);
    NoteDescriptor(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, plain_storage,
                   properties.storageImageDescriptorSize, plain_storage_view,
                   VK_IMAGE_LAYOUT_GENERAL);

    const VkDescriptorBufferBindingInfoEXT binding_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT, nullptr, Address(0xbeef0000),
        VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT};
    const uint32_t buffer_index = 0;
    const VkDeviceSize set_offset = 0;
    BindDescriptorBuffers(command_buffer, 1, &binding_info);
    SetDescriptorBufferOffsets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0,
                               1, &buffer_index, &set_offset);
    std::vector<BoundImage> images;
    DescriptorBufferImages(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                           &images);
    CHECK(images.size() == 4);
    const auto has = [&](VkImageView view, VkImageLayout layout, bool storage) {
        return std::any_of(images.begin(), images.end(), [&](const BoundImage& image) {
            return image.view == view && image.layout == layout && image.storage == storage;
        });
    };
    CHECK(has(plain_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false));
    CHECK(has(mutable_sampled_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false));
    CHECK(has(mutable_storage_view, VK_IMAGE_LAYOUT_GENERAL, true));
    CHECK(has(plain_storage_view, VK_IMAGE_LAYOUT_GENERAL, true));

    ForgetDevice(device);
    Reset();
    std::printf("descriptor buffer tracker: mutable layout (stride 48) resolves 4/4 image views\n");
    return 0;
}

int TestMutableWithoutList() {
    using namespace BineShaderMods::Descriptors;
    Reset();
    VkPhysicalDeviceDescriptorBufferPropertiesEXT properties{};
    properties.sampledImageDescriptorSize = 16;
    properties.storageImageDescriptorSize = 24;
    properties.uniformBufferDescriptorSize = 48;
    NoteDescriptorSizes(properties);

    const VkDevice device = Handle<VkDevice>(1);
    const VkBuffer buffer = Handle<VkBuffer>(0x1150);
    const VkDeviceMemory memory = Handle<VkDeviceMemory>(0x7a);
    const VkDescriptorSetLayout set_layout = Handle<VkDescriptorSetLayout>(0x2150);
    const VkPipelineLayout pipeline_layout = Handle<VkPipelineLayout>(0x3150);
    const VkCommandBuffer command_buffer = Handle<VkCommandBuffer>(0x5150);

    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = 0x10000;
    buffer_info.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT;
    NoteBuffer(device, buffer, &buffer_info);
    NoteBufferAddress(buffer, Address(0xbef00000));
    NoteBufferMemory(buffer, memory, 0);
    std::vector<unsigned char> mapped(0x10000, 0);
    NoteMemoryMap(memory, mapped.data(), 0, mapped.size());

    // No VkMutableDescriptorTypeCreateInfoEXT at all and a list that allows no image type: the
    // conservative fallback must resolve sampled+storage for the first binding (stride is the
    // largest image descriptor) and skip the buffer-only binding.
    const VkDescriptorSetLayoutBinding bindings[2] = {
        {0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 2, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 2, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    const VkDescriptorType buffer_types[] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER};
    const VkMutableDescriptorTypeListEXT lists[2] = {{0, nullptr}, {1, buffer_types}};
    VkMutableDescriptorTypeCreateInfoEXT mutable_info{};
    mutable_info.sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT;
    mutable_info.mutableDescriptorTypeListCount = 2;
    mutable_info.pMutableDescriptorTypeLists = lists;
    VkDescriptorSetLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    layout_info.pNext = &mutable_info;
    layout_info.bindingCount = 2;
    layout_info.pBindings = bindings;
    NoteDescriptorSetLayout(device, set_layout, &layout_info);

    VkPipelineLayoutCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeline_info.setLayoutCount = 1;
    pipeline_info.pSetLayouts = &set_layout;
    NotePipelineLayout(device, pipeline_layout, &pipeline_info);

    NoteSetLayoutBindingOffset(set_layout, 0, 0);
    NoteSetLayoutBindingOffset(set_layout, 1, 2 * 24);

    const VkImageView sampled_view = Handle<VkImageView>(0x6100);
    const VkImageView storage_view = Handle<VkImageView>(0x6101);
    unsigned char* sampled = mapped.data();
    sampled[0] = 0x51;
    unsigned char* storage = mapped.data() + 24;
    storage[0] = 0x52;
    NoteDescriptor(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, sampled, properties.sampledImageDescriptorSize,
                   sampled_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    NoteDescriptor(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, storage, properties.storageImageDescriptorSize,
                   storage_view, VK_IMAGE_LAYOUT_GENERAL);

    const VkDescriptorBufferBindingInfoEXT binding_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT, nullptr, Address(0xbef00000),
        VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT};
    const uint32_t buffer_index = 0;
    const VkDeviceSize set_offset = 0;
    BindDescriptorBuffers(command_buffer, 1, &binding_info);
    SetDescriptorBufferOffsets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0,
                               1, &buffer_index, &set_offset);
    std::vector<BoundImage> images;
    DescriptorBufferImages(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                           &images);
    CHECK(images.size() == 2);
    CHECK(images[0].view == sampled_view && !images[0].storage);
    CHECK(images[1].view == storage_view && images[1].storage);

    ForgetDevice(device);
    Reset();
    std::printf("descriptor buffer tracker: mutable list absent/buffer-only fallback OK\n");
    return 0;
}

int TestPushConstantBindless() {
    using namespace BineShaderMods::Descriptors;
    Reset();
    VkPhysicalDeviceDescriptorBufferPropertiesEXT properties{};
    properties.sampledImageDescriptorSize = 16;
    properties.storageImageDescriptorSize = 16;
    NoteDescriptorSizes(properties);

    constexpr uint32_t kCount = 65536;
    constexpr size_t kDescriptorSize = 16;
    constexpr uint32_t kSampledIndex = 1234;
    constexpr uint32_t kStorageIndex = 4321;
    constexpr uint32_t kUnpushedIndex = 5000;
    constexpr uint32_t kTailIndex = 6000;
    constexpr uint32_t kOverflowIndex = 7000;
    constexpr size_t kStorageBase = static_cast<size_t>(kCount) * kDescriptorSize;

    const VkDevice device = Handle<VkDevice>(1);
    const VkBuffer buffer = Handle<VkBuffer>(0x1200);
    const VkDeviceMemory memory = Handle<VkDeviceMemory>(0x79);
    const VkDescriptorSetLayout set_layout = Handle<VkDescriptorSetLayout>(0x2200);
    const VkPipelineLayout pipeline_layout = Handle<VkPipelineLayout>(0x3200);
    const VkCommandBuffer command_buffer = Handle<VkCommandBuffer>(0x5200);

    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = 2 * kStorageBase;
    buffer_info.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT;
    NoteBuffer(device, buffer, &buffer_info);
    NoteBufferAddress(buffer, Address(0xcafe0000));
    NoteBufferMemory(buffer, memory, 0);
    std::vector<unsigned char> mapped(2 * kStorageBase, 0);
    NoteMemoryMap(memory, mapped.data(), 0, mapped.size());

    const VkDescriptorSetLayoutBinding bindings[2] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kCount, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kCount, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    layout_info.bindingCount = 2;
    layout_info.pBindings = bindings;
    NoteDescriptorSetLayout(device, set_layout, &layout_info);

    VkPipelineLayoutCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeline_info.setLayoutCount = 1;
    pipeline_info.pSetLayouts = &set_layout;
    NotePipelineLayout(device, pipeline_layout, &pipeline_info);

    NoteSetLayoutBindingOffset(set_layout, 0, 0);
    NoteSetLayoutBindingOffset(set_layout, 1, kStorageBase);

    const VkImageView sampled_view = Handle<VkImageView>(0x7000);
    const VkImageView sampled_last_view = Handle<VkImageView>(0x7001);
    const VkImageView storage_view = Handle<VkImageView>(0x7002);
    const VkImageView storage_last_view = Handle<VkImageView>(0x7003);
    const VkImageView unpushed_view = Handle<VkImageView>(0x7004);
    const VkImageView tail_view = Handle<VkImageView>(0x7005);
    const VkImageView overflow_view = Handle<VkImageView>(0x7006);
    unsigned char* sampled_slot = mapped.data() + kSampledIndex * kDescriptorSize;
    sampled_slot[0] = 0xB1;
    unsigned char* sampled_last = mapped.data() + (kCount - 1) * kDescriptorSize;
    sampled_last[0] = 0xB2;
    unsigned char* storage_slot = mapped.data() + kStorageBase + kStorageIndex * kDescriptorSize;
    storage_slot[0] = 0xB3;
    unsigned char* storage_last =
        mapped.data() + kStorageBase + (kCount - 1) * kDescriptorSize;
    storage_last[0] = 0xB4;
    // A live view at an index that is neither pushed nor one of the sampled positions: it must
    // stay unresolved, otherwise the test would not tell push-constant indexing from sampling.
    unsigned char* unpushed = mapped.data() + kUnpushedIndex * kDescriptorSize;
    unpushed[0] = 0xB5;
    unsigned char* tail_slot = mapped.data() + kTailIndex * kDescriptorSize;
    tail_slot[0] = 0xB6;
    unsigned char* overflow_slot = mapped.data() + kOverflowIndex * kDescriptorSize;
    overflow_slot[0] = 0xB7;
    NoteDescriptor(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, sampled_slot, kDescriptorSize, sampled_view,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    NoteDescriptor(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, sampled_last, kDescriptorSize,
                   sampled_last_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    NoteDescriptor(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, storage_slot, kDescriptorSize, storage_view,
                   VK_IMAGE_LAYOUT_GENERAL);
    NoteDescriptor(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, storage_last, kDescriptorSize,
                   storage_last_view, VK_IMAGE_LAYOUT_GENERAL);
    NoteDescriptor(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, unpushed, kDescriptorSize, unpushed_view,
                   VK_IMAGE_LAYOUT_GENERAL);
    NoteDescriptor(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, tail_slot, kDescriptorSize, tail_view,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    NoteDescriptor(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, overflow_slot, kDescriptorSize,
                   overflow_view, VK_IMAGE_LAYOUT_GENERAL);

    // vkd3d-proton passes bindless heap indices in root constants; offset 4 exercises the byte
    // placement into the snapshot, offset 252 its last readable dword and offset 256 is beyond the
    // 256-byte snapshot and must be ignored.
    NotePushConstants(command_buffer, 0, sizeof(uint32_t), &kSampledIndex);
    NotePushConstants(command_buffer, 4, sizeof(uint32_t), &kStorageIndex);
    NotePushConstants(command_buffer, 252, sizeof(uint32_t), &kTailIndex);
    NotePushConstants(command_buffer, 256, sizeof(uint32_t), &kOverflowIndex);

    const VkDescriptorBufferBindingInfoEXT binding_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT, nullptr, Address(0xcafe0000),
        VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT};
    const uint32_t buffer_index = 0;
    const VkDeviceSize set_offset = 0;
    BindDescriptorBuffers(command_buffer, 1, &binding_info);
    SetDescriptorBufferOffsets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0,
                               1, &buffer_index, &set_offset);
    std::vector<BoundImage> images;
    DescriptorBufferImages(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                           &images);
    const auto has = [&](VkImageView view, bool storage) {
        return std::any_of(images.begin(), images.end(), [&](const BoundImage& image) {
            return image.view == view && image.storage == storage;
        });
    };
    CHECK(images.size() == 5);
    CHECK(has(sampled_view, false));
    CHECK(has(sampled_last_view, false));
    CHECK(has(storage_view, true));
    CHECK(has(storage_last_view, true));
    CHECK(has(tail_view, false));
    CHECK(!has(unpushed_view, false));
    CHECK(!has(overflow_view, false));

    ForgetDevice(device);
    Reset();
    std::printf("descriptor buffer tracker: 64k arrays resolve push-constant indices 1234/4321\n");
    return 0;
}

// --- live VK_EXT_descriptor_buffer run ------------------------------------------------------
uint32_t FindMemoryType(VkPhysicalDevice physical, uint32_t bits, VkMemoryPropertyFlags flags) {
    VkPhysicalDeviceMemoryProperties properties{};
    vkGetPhysicalDeviceMemoryProperties(physical, &properties);
    for (uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0 &&
            (properties.memoryTypes[i].propertyFlags & flags) == flags) {
            return i;
        }
    }
    return UINT32_MAX;
}

int TestTrackerLive() {
    using namespace BineShaderMods::Descriptors;
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&instance_info, nullptr, &instance) != VK_SUCCESS) {
        std::printf("descriptor buffer live: skipped (no Vulkan instance)\n");
        return 0;
    }
    uint32_t physical_count = 0;
    vkEnumeratePhysicalDevices(instance, &physical_count, nullptr);
    std::vector<VkPhysicalDevice> physicals(physical_count);
    vkEnumeratePhysicalDevices(instance, &physical_count, physicals.data());
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    for (VkPhysicalDevice candidate : physicals) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(candidate, &properties);
        if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            physical = candidate;
            break;
        }
    }
    if (physical == VK_NULL_HANDLE && !physicals.empty()) {
        physical = physicals.front();
    }
    bool supported = false;
    uint32_t extension_count = 0;
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &extension_count, nullptr);
    std::vector<VkExtensionProperties> extensions(extension_count);
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &extension_count, extensions.data());
    for (const VkExtensionProperties& extension : extensions) {
        if (std::strcmp(extension.extensionName, VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME) == 0) {
            supported = true;
        }
    }
    if (!supported) {
        vkDestroyInstance(instance, nullptr);
        std::printf("descriptor buffer live: skipped (VK_EXT_descriptor_buffer unsupported)\n");
        return 0;
    }

    uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, families.data());
    uint32_t family = UINT32_MAX;
    for (uint32_t i = 0; i < family_count; ++i) {
        if ((families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
            family = i;
            break;
        }
    }
    VkPhysicalDeviceDescriptorBufferFeaturesEXT descriptor_features{};
    descriptor_features.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT;
    VkPhysicalDeviceVulkan12Features features12{};
    features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    features12.pNext = &descriptor_features;
    VkPhysicalDeviceFeatures2 features{};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features.pNext = &features12;
    vkGetPhysicalDeviceFeatures2(physical, &features);
    if (descriptor_features.descriptorBuffer == VK_FALSE) {
        vkDestroyInstance(instance, nullptr);
        std::printf("descriptor buffer live: skipped (feature false)\n");
        return 0;
    }
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.pNext = &features12;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    const char* device_extensions[] = {VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,
                                       VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME};
    device_info.enabledExtensionCount = 2;
    device_info.ppEnabledExtensionNames = device_extensions;
    VkDevice device = VK_NULL_HANDLE;
    CHECK(vkCreateDevice(physical, &device_info, nullptr, &device) == VK_SUCCESS);

    const auto get = [&](const char* name) { return vkGetDeviceProcAddr(device, name); };
    const auto get_layout_size =
        reinterpret_cast<PFN_vkGetDescriptorSetLayoutSizeEXT>(
            get("vkGetDescriptorSetLayoutSizeEXT"));
    const auto get_binding_offset =
        reinterpret_cast<PFN_vkGetDescriptorSetLayoutBindingOffsetEXT>(
            get("vkGetDescriptorSetLayoutBindingOffsetEXT"));
    const auto get_descriptor =
        reinterpret_cast<PFN_vkGetDescriptorEXT>(get("vkGetDescriptorEXT"));
    CHECK(get_layout_size != nullptr && get_binding_offset != nullptr &&
          get_descriptor != nullptr);

    VkPhysicalDeviceDescriptorBufferPropertiesEXT properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 base{};
    base.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    base.pNext = &properties;
    vkGetPhysicalDeviceProperties2(physical, &base);
    CHECK(properties.sampledImageDescriptorSize != 0);

    VkImageCreateInfo image_info{};
    image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_info.imageType = VK_IMAGE_TYPE_2D;
    image_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    image_info.extent = {4, 4, 1};
    image_info.mipLevels = 1;
    image_info.arrayLayers = 1;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImage image = VK_NULL_HANDLE;
    CHECK(vkCreateImage(device, &image_info, nullptr, &image) == VK_SUCCESS);
    VkMemoryRequirements image_requirements{};
    vkGetImageMemoryRequirements(device, image, &image_requirements);
    VkMemoryAllocateInfo image_allocate{};
    image_allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    image_allocate.allocationSize = image_requirements.size;
    image_allocate.memoryTypeIndex =
        FindMemoryType(physical, image_requirements.memoryTypeBits, 0);
    VkDeviceMemory image_memory = VK_NULL_HANDLE;
    CHECK(vkAllocateMemory(device, &image_allocate, nullptr, &image_memory) == VK_SUCCESS);
    CHECK(vkBindImageMemory(device, image, image_memory, 0) == VK_SUCCESS);
    VkImageViewCreateInfo view_info{};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageView view = VK_NULL_HANDLE;
    CHECK(vkCreateImageView(device, &view_info, nullptr, &view) == VK_SUCCESS);

    const VkDescriptorSetLayoutBinding binding = {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1,
                                                  VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo set_layout_info{};
    set_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    set_layout_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    set_layout_info.bindingCount = 1;
    set_layout_info.pBindings = &binding;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    CHECK(vkCreateDescriptorSetLayout(device, &set_layout_info, nullptr, &set_layout) ==
          VK_SUCCESS);
    VkDeviceSize layout_size = 0;
    get_layout_size(device, set_layout, &layout_size);
    VkDeviceSize binding_offset = 0;
    get_binding_offset(device, set_layout, 0, &binding_offset);
    CHECK(layout_size >= binding_offset + properties.sampledImageDescriptorSize);

    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = layout_size;
    buffer_info.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBuffer buffer = VK_NULL_HANDLE;
    CHECK(vkCreateBuffer(device, &buffer_info, nullptr, &buffer) == VK_SUCCESS);
    VkMemoryRequirements buffer_requirements{};
    vkGetBufferMemoryRequirements(device, buffer, &buffer_requirements);
    VkMemoryAllocateFlagsInfo allocate_flags{};
    allocate_flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    allocate_flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo buffer_allocate{};
    buffer_allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    buffer_allocate.pNext = &allocate_flags;
    buffer_allocate.allocationSize = buffer_requirements.size;
    buffer_allocate.memoryTypeIndex = FindMemoryType(
        physical, buffer_requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    CHECK(buffer_allocate.memoryTypeIndex != UINT32_MAX);
    VkDeviceMemory buffer_memory = VK_NULL_HANDLE;
    CHECK(vkAllocateMemory(device, &buffer_allocate, nullptr, &buffer_memory) == VK_SUCCESS);
    CHECK(vkBindBufferMemory(device, buffer, buffer_memory, 0) == VK_SUCCESS);
    void* mapped = nullptr;
    CHECK(vkMapMemory(device, buffer_memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS);
    VkBufferDeviceAddressInfo address_info{};
    address_info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    address_info.buffer = buffer;
    const VkDeviceAddress address = vkGetBufferDeviceAddress(device, &address_info);
    CHECK(address != 0);

    VkDescriptorImageInfo descriptor_image{};
    descriptor_image.imageView = view;
    descriptor_image.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkDescriptorGetInfoEXT get_info{};
    get_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
    get_info.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    get_info.data.pSampledImage = &descriptor_image;
    get_descriptor(device, &get_info, properties.sampledImageDescriptorSize, mapped);

    VkPipelineLayoutCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeline_info.setLayoutCount = 1;
    pipeline_info.pSetLayouts = &set_layout;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    CHECK(vkCreatePipelineLayout(device, &pipeline_info, nullptr, &pipeline_layout) ==
          VK_SUCCESS);
    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.queueFamilyIndex = family;
    VkCommandPool pool = VK_NULL_HANDLE;
    CHECK(vkCreateCommandPool(device, &pool_info, nullptr, &pool) == VK_SUCCESS);
    VkCommandBufferAllocateInfo command_allocate{};
    command_allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    command_allocate.commandPool = pool;
    command_allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_allocate.commandBufferCount = 1;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    CHECK(vkAllocateCommandBuffers(device, &command_allocate, &command_buffer) == VK_SUCCESS);
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    CHECK(vkBeginCommandBuffer(command_buffer, &begin) == VK_SUCCESS);
    const auto cmd_bind = reinterpret_cast<PFN_vkCmdBindDescriptorBuffersEXT>(
        get("vkCmdBindDescriptorBuffersEXT"));
    const auto cmd_offsets = reinterpret_cast<PFN_vkCmdSetDescriptorBufferOffsetsEXT>(
        get("vkCmdSetDescriptorBufferOffsetsEXT"));
    CHECK(cmd_bind != nullptr && cmd_offsets != nullptr);
    const VkDescriptorBufferBindingInfoEXT binding_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT, nullptr, address,
        VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT};
    const uint32_t buffer_index = 0;
    const VkDeviceSize set_offset = 0;
    cmd_bind(command_buffer, 1, &binding_info);
    cmd_offsets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1,
                &buffer_index, &set_offset);
    CHECK(vkEndCommandBuffer(command_buffer) == VK_SUCCESS);

    // Feed the tracker exactly as the layer wrappers do, then resolve the bound set.
    Reset();
    SetDispatch(device, Dispatch{get_layout_size, get_binding_offset, get_descriptor});
    NoteDescriptorSizes(properties);
    NoteBuffer(device, buffer, &buffer_info);
    NoteBufferAddress(buffer, address);
    NoteBufferMemory(buffer, buffer_memory, 0);
    NoteMemoryMap(buffer_memory, mapped, 0, VK_WHOLE_SIZE);
    NoteDescriptorSetLayout(device, set_layout, &set_layout_info);
    NotePipelineLayout(device, pipeline_layout, &pipeline_info);
    NoteDescriptor(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, mapped,
                   properties.sampledImageDescriptorSize, view,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    BindDescriptorBuffers(command_buffer, 1, &binding_info);
    SetDescriptorBufferOffsets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0,
                               1, &buffer_index, &set_offset);
    std::vector<BoundImage> images;
    DescriptorBufferImages(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                           &images);
    CHECK(images.size() == 1 && images[0].view == view &&
          images[0].layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL && !images[0].storage);

    ForgetDevice(device);
    vkUnmapMemory(device, buffer_memory);
    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
    vkDestroyBuffer(device, buffer, nullptr);
    vkFreeMemory(device, buffer_memory, nullptr);
    vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
    vkDestroyImageView(device, view, nullptr);
    vkDestroyImage(device, image, nullptr);
    vkFreeMemory(device, image_memory, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    std::printf("descriptor buffer live: vkGetDescriptorEXT -> bound bytes -> VkImageView OK\n");
    return 0;
}

int TestBindlessMapStress() {
    using namespace BineShaderMods::Frames;
    constexpr uint32_t kInserts = 100000;
    constexpr uint32_t kCopies = 10000;
    DescriptorBindingMap map;
    uint32_t min_elem = UINT32_MAX;
    uint32_t max_elem = 0;

    const auto start = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < kInserts; ++i) {
        // Odd multiplier mod 2^20 is a bijection: every element is distinct and non-monotonic.
        const uint32_t elem = static_cast<uint32_t>((uint64_t{i} * 2654435761ull) & 0xFFFFFull);
        min_elem = std::min(min_elem, elem);
        max_elem = std::max(max_elem, elem);
        UpsertDescriptorBinding(&map,
                                DescriptorBinding{0, elem, Handle<VkImageView>(0x300000 + elem),
                                                  VK_IMAGE_LAYOUT_GENERAL, false});
    }
    CHECK(map.count(0) == 1 && map[0].size() == kInserts);

    for (uint32_t i = 0; i < kCopies; ++i) {
        const uint32_t src_elem =
            static_cast<uint32_t>((uint64_t{i} * 2654435761ull) & 0xFFFFFull);
        // Same-map copy (src == dst) to another binding and within the destination binding.
        CopyDescriptorBindingRange(&map, 0, src_elem, 1, &map, 1, i);
    }
    CHECK(map.count(1) == 1 && map[1].size() == kCopies);
    CopyDescriptorBindingRange(&map, 1, 0, 500, &map, 1, 20000);
    CHECK(map[1].size() == kCopies + 500);

    size_t visits = 0;
    uint32_t first = UINT32_MAX;
    uint32_t last = 0;
    DescriptorBindingMap single_binding;
    single_binding[0] = map[0];
    VisitDescriptorBindings(single_binding, 64, 256, [&](const DescriptorBinding& entry) {
        ++visits;
        first = std::min(first, entry.array_element);
        last = std::max(last, entry.array_element);
    });
    CHECK(visits == 64);
    CHECK(first == min_elem && last == max_elem);

    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                              start)
            .count();
    CHECK(elapsed_ms < 2000);
    std::printf("bindless map stress: %u inserts + %u copies in %lld ms (OK)\n", kInserts,
                kCopies, static_cast<long long>(elapsed_ms));
    return 0;
}

int TestForgetImageViewAndGplAndUniforms() {
    using namespace BineShaderMods::Descriptors;
    Reset();
    VkPhysicalDeviceDescriptorBufferPropertiesEXT properties{};
    properties.sampledImageDescriptorSize = 16;
    properties.uniformBufferDescriptorSize = 16;
    NoteDescriptorSizes(properties);

    const VkDevice device = Handle<VkDevice>(1);
    const VkBuffer desc_buf = Handle<VkBuffer>(0x9100);
    const VkBuffer ubo_buf = Handle<VkBuffer>(0x9200);
    const VkDeviceMemory memory = Handle<VkDeviceMemory>(0x9300);
    const VkDescriptorSetLayout set_layout0 = Handle<VkDescriptorSetLayout>(0x9400);
    const VkDescriptorSetLayout set_layout1 = Handle<VkDescriptorSetLayout>(0x9401);
    const VkPipelineLayout pipe_layout0 = Handle<VkPipelineLayout>(0x9500);
    const VkPipelineLayout pipe_layout1 = Handle<VkPipelineLayout>(0x9501);
    const VkCommandBuffer cmd = Handle<VkCommandBuffer>(0x9600);
    const VkImageView view_a = Handle<VkImageView>(0x9700);
    const VkImageView view_b = Handle<VkImageView>(0x9701);

    VkBufferCreateInfo desc_ci{};
    desc_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    desc_ci.size = 4096;
    desc_ci.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT;
    NoteBuffer(device, desc_buf, &desc_ci);
    NoteBufferAddress(desc_buf, Address(0x100000));
    NoteBufferMemory(desc_buf, memory, 0);

    VkBufferCreateInfo ubo_ci{};
    ubo_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    ubo_ci.size = 1024;
    ubo_ci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    NoteBuffer(device, ubo_buf, &ubo_ci);
    NoteBufferAddress(ubo_buf, Address(0x200000));

    std::vector<unsigned char> mapped(4096, 0);
    NoteMemoryMap(memory, mapped.data(), 0, mapped.size());

    // 1. ForgetImageView invalidates only the destroyed view's descriptor hash.
    mapped[0] = 0xAA;
    mapped[16] = 0xBB;
    NoteDescriptor(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, mapped.data(), 16, view_a,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    NoteDescriptor(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, mapped.data() + 16, 16, view_b,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    VkImageView resolved_view = VK_NULL_HANDLE;
    VkImageLayout resolved_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    CHECK(ResolveDescriptor(mapped.data(), 16, &resolved_view, &resolved_layout) &&
          resolved_view == view_a);
    ForgetImageView(device, view_a);
    CHECK(!ResolveDescriptor(mapped.data(), 16, &resolved_view, &resolved_layout));
    CHECK(ResolveDescriptor(mapped.data() + 16, 16, &resolved_view, &resolved_layout) &&
          resolved_view == view_b);

    // 2. GPL multi-layout: binding set 0 with pipe_layout0 and set 1 with pipe_layout1 keeps set 0.
    //    Also test uniform buffer descriptor resolution at set 1, binding 0.
    const VkDescriptorSetLayoutBinding b0{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1,
                                           VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    const VkDescriptorSetLayoutBinding b1{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                                           VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo lci0{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                         nullptr,
                                         VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
                                         1, &b0};
    VkDescriptorSetLayoutCreateInfo lci1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                         nullptr,
                                         VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
                                         1, &b1};
    NoteDescriptorSetLayout(device, set_layout0, &lci0);
    NoteDescriptorSetLayout(device, set_layout1, &lci1);
    NoteSetLayoutBindingOffset(set_layout0, 0, 0);
    NoteSetLayoutBindingOffset(set_layout1, 0, 0);

    const VkDescriptorSetLayout layouts0[1] = {set_layout0};
    const VkDescriptorSetLayout layouts1[2] = {set_layout0, set_layout1};
    VkPipelineLayoutCreateInfo pci0{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr,
                                    VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT, 1,
                                    layouts0, 0, nullptr};
    VkPipelineLayoutCreateInfo pci1{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr,
                                    VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT, 2,
                                    layouts1, 0, nullptr};
    NotePipelineLayout(device, pipe_layout0, &pci0);
    NotePipelineLayout(device, pipe_layout1, &pci1);

    mapped[32] = 0xCC;
    NoteUniformDescriptor(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, mapped.data() + 32, 16,
                          Address(0x200100), 256);

    BeginCommandBuffer(cmd);
    const VkDescriptorBufferBindingInfoEXT buf_bind{
        VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT, nullptr, Address(0x100000),
        VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT};
    BindDescriptorBuffers(cmd, 1, &buf_bind);
    const uint32_t buf_idx = 0;
    const VkDeviceSize off0 = 16; // view_b
    const VkDeviceSize off1 = 32; // uniform
    SetDescriptorBufferOffsets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout0, 0, 1, &buf_idx,
                               &off0);
    SetDescriptorBufferOffsets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout1, 1, 1, &buf_idx,
                               &off1);

    std::vector<BoundImage> imgs;
    DescriptorBufferImages(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout1, &imgs);
    CHECK(imgs.size() == 1 && imgs[0].view == view_b && imgs[0].set == 0);

    std::vector<BoundUniform> ubo_out;
    DescriptorBufferUniforms(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout1, &ubo_out);
    CHECK(ubo_out.size() == 1 && ubo_out[0].buffer == ubo_buf && ubo_out[0].offset == 0x100 &&
          ubo_out[0].range == 256 && ubo_out[0].set == 1 && ubo_out[0].binding == 0);

    Reset();
    std::printf("descriptor_buffer ForgetImageView + GPL + UBO: OK\n");
    return 0;
}

} // namespace

int main() {
    if (const int result = TestBindings(); result != 0) {
        return result;
    }
    if (const int result = TestBindlessMapStress(); result != 0) {
        return result;
    }
    if (const int result = TestTrackerUnit(); result != 0) {
        return result;
    }
    if (const int result = TestMutableDescriptors(); result != 0) {
        return result;
    }
    if (const int result = TestMutableWithoutList(); result != 0) {
        return result;
    }
    if (const int result = TestPushConstantBindless(); result != 0) {
        return result;
    }
    if (const int result = TestForgetImageViewAndGplAndUniforms(); result != 0) {
        return result;
    }
    if (const int result = TestTrackerLive(); result != 0) {
        return result;
    }
    std::printf("test_descriptor_advanced: OK\n");
    return 0;
}
