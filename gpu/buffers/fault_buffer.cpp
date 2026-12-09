// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "buffers/fault_buffer.h"

#include <algorithm>
#include <cstring>
#include <span>

#include "buffers/shaders/fault_scan_spv.h"
#include "common/div_ceil.h"
#include "vulkan/platform.h"
#include "vulkan/shader_module.h"

namespace BineCore::Buffers {

CoreFaultBuffer::CoreFaultBuffer(uint64_t page_size, uint64_t num_pages, uint32_t max_faults,
                                 std::unique_ptr<CoreBuffer> bits,
                                 std::unique_ptr<CoreBuffer> readback) noexcept
    : page_size_{page_size},
      num_pages_{num_pages},
      max_faults_{max_faults},
      area_bytes_{static_cast<uint64_t>(max_faults) * sizeof(uint64_t)},
      bits_bytes_{num_pages / 8ull},
      bits_{std::move(bits)},
      readback_{std::move(readback)} {}

std::unique_ptr<CoreFaultBuffer> CoreFaultBuffer::Create(const Vulkan::Instance& instance,
                                                         const BineGpuFaultBufferConfig& config) {
    if (config.num_pages < 8ull || config.page_bits >= 64u) {
        return nullptr;
    }
    const uint32_t max_faults = std::max<uint32_t>(config.max_faults, 16u);
    const uint64_t page_size = uint64_t{1} << config.page_bits;
    const uint64_t bits_bytes = config.num_pages / 8ull;
    const uint64_t area_bytes = static_cast<uint64_t>(max_faults) * sizeof(uint64_t);

    BineGpuBufferConfig bits_cfg{};
    bine_gpu_buffer_config_init(&bits_cfg);
    bits_cfg.size_bytes = bits_bytes;
    bits_cfg.memory_type = BINE_GPU_MEM_DEVICE_LOCAL;
    bits_cfg.debug_name = "Fault Buffer";
    auto bits_buf = CoreBuffer::Create(instance, bits_cfg);
    if (!bits_buf || !bits_buf->Valid()) {
        return nullptr;
    }

    BineGpuBufferConfig rb_cfg{};
    bine_gpu_buffer_config_init(&rb_cfg);
    rb_cfg.size_bytes = static_cast<uint64_t>(kMaxPendingReads) * area_bytes;
    rb_cfg.memory_type = BINE_GPU_MEM_HOST_CACHED;
    rb_cfg.debug_name = "Fault Readback";
    auto rb_buf = CoreBuffer::Create(instance, rb_cfg);
    if (!rb_buf || !rb_buf->Valid() || rb_buf->State().mapped_data == nullptr) {
        return nullptr;
    }

    const vk::Device dev = instance.GetDevice();
    auto out = std::unique_ptr<CoreFaultBuffer>(
        new CoreFaultBuffer(page_size, config.num_pages, max_faults, std::move(bits_buf),
                            std::move(rb_buf)));

    const std::array<vk::DescriptorSetLayoutBinding, 2> bindings = {{
        {0u, vk::DescriptorType::eStorageBuffer, 1u, vk::ShaderStageFlagBits::eCompute},
        {1u, vk::DescriptorType::eStorageBuffer, 1u, vk::ShaderStageFlagBits::eCompute},
    }};
    vk::DescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
    dsl_ci.bindingCount = static_cast<uint32_t>(bindings.size());
    dsl_ci.pBindings = bindings.data();
    auto [dsl_res, dsl] = dev.createDescriptorSetLayoutUnique(dsl_ci);
    if (dsl_res != vk::Result::eSuccess) {
        return nullptr;
    }
    out->set_layout_ = std::move(dsl);

    const vk::DescriptorSetLayout raw_dsl = *out->set_layout_;
    vk::PipelineLayoutCreateInfo pl_ci{};
    pl_ci.setLayoutCount = 1u;
    pl_ci.pSetLayouts = &raw_dsl;
    auto [pl_res, pl] = dev.createPipelineLayoutUnique(pl_ci);
    if (pl_res != vk::Result::eSuccess) {
        return nullptr;
    }
    out->pipeline_layout_ = std::move(pl);

    vk::ShaderModule shader_mod{};
    if (Vulkan::TryCompileSPV(std::span<const uint32_t>{Shaders::kFaultScanSpv}, dev,
                              &shader_mod) != vk::Result::eSuccess) {
        return nullptr;
    }

    const std::array<uint32_t, 2> spec_vals = {config.page_bits, max_faults};
    const std::array<vk::SpecializationMapEntry, 2> spec_map = {{
        {0u, 0u, sizeof(uint32_t)},
        {1u, sizeof(uint32_t), sizeof(uint32_t)},
    }};
    vk::SpecializationInfo spec_info{};
    spec_info.mapEntryCount = static_cast<uint32_t>(spec_map.size());
    spec_info.pMapEntries = spec_map.data();
    spec_info.dataSize = sizeof(spec_vals);
    spec_info.pData = spec_vals.data();

    vk::ComputePipelineCreateInfo cp_ci{};
    cp_ci.stage.stage = vk::ShaderStageFlagBits::eCompute;
    cp_ci.stage.module = shader_mod;
    cp_ci.stage.pName = "main";
    cp_ci.stage.pSpecializationInfo = &spec_info;
    cp_ci.layout = *out->pipeline_layout_;
    auto [cp_res, cp] = dev.createComputePipelineUnique(VK_NULL_HANDLE, cp_ci);
    dev.destroyShaderModule(shader_mod);
    if (cp_res != vk::Result::eSuccess) {
        return nullptr;
    }
    out->pipeline_ = std::move(cp);
    return out;
}

int32_t CoreFaultBuffer::BeginScan(vk::CommandBuffer cmd, uint64_t current_tick,
                                   uint32_t* out_slot, uint64_t* out_prior_tick) {
    if (!cmd) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    const uint32_t slot = next_area_;
    const uint64_t prior = area_ticks_[slot];
    if (out_slot != nullptr) {
        *out_slot = slot;
    }
    if (out_prior_tick != nullptr) {
        *out_prior_tick = prior;
    }
    if (prior != 0ull) {
        /* Caller must wait for `prior` and collect `slot` before re-invoking BeginScan. */
        return static_cast<int32_t>(VK_NOT_READY);
    }

    const uint64_t rb_offset = static_cast<uint64_t>(slot) * area_bytes_;
    uint8_t* slot_ptr = readback_->State().mapped_data + rb_offset;
    std::memset(slot_ptr, 0, static_cast<std::size_t>(area_bytes_));
    readback_->Flush(rb_offset, sizeof(uint32_t));

    const auto make_barrier = [&](vk::PipelineStageFlags2 src_stage, vk::AccessFlags2 src_access,
                                  vk::PipelineStageFlags2 dst_stage, vk::AccessFlags2 dst_access) {
        vk::BufferMemoryBarrier2 b{};
        b.srcStageMask = src_stage;
        b.srcAccessMask = src_access;
        b.dstStageMask = dst_stage;
        b.dstAccessMask = dst_access;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.buffer = bits_->Handle();
        b.offset = 0ull;
        b.size = bits_bytes_;
        return b;
    };

    const vk::BufferMemoryBarrier2 before = make_barrier(
        vk::PipelineStageFlagBits2::eAllCommands, vk::AccessFlagBits2::eShaderWrite,
        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    const vk::BufferMemoryBarrier2 after = make_barrier(
        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
        vk::PipelineStageFlagBits2::eAllCommands, vk::AccessFlagBits2::eShaderWrite);

    const vk::DescriptorBufferInfo bits_desc{bits_->Handle(), 0ull, bits_bytes_};
    const vk::DescriptorBufferInfo rb_desc{readback_->Handle(), rb_offset, area_bytes_};
    std::array<vk::WriteDescriptorSet, 2> writes{};
    writes[0].dstBinding = 0u;
    writes[0].descriptorCount = 1u;
    writes[0].descriptorType = vk::DescriptorType::eStorageBuffer;
    writes[0].pBufferInfo = &bits_desc;
    writes[1].dstBinding = 1u;
    writes[1].descriptorCount = 1u;
    writes[1].descriptorType = vk::DescriptorType::eStorageBuffer;
    writes[1].pBufferInfo = &rb_desc;

    vk::DependencyInfo dep_before{};
    dep_before.dependencyFlags = vk::DependencyFlagBits::eByRegion;
    dep_before.bufferMemoryBarrierCount = 1u;
    dep_before.pBufferMemoryBarriers = &before;
    cmd.pipelineBarrier2(dep_before);

    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline_);
    cmd.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *pipeline_layout_, 0u, writes);
    const uint32_t words = static_cast<uint32_t>(num_pages_ / 32ull);
    cmd.dispatch(Common::DivCeil(words, 64u), 1u, 1u);

    vk::DependencyInfo dep_after{};
    dep_after.dependencyFlags = vk::DependencyFlagBits::eByRegion;
    dep_after.bufferMemoryBarrierCount = 1u;
    dep_after.pBufferMemoryBarriers = &after;
    cmd.pipelineBarrier2(dep_after);

    area_ticks_[slot] = current_tick;
    next_area_ = (slot + 1u) % kMaxPendingReads;
    return static_cast<int32_t>(VK_SUCCESS);
}

void CoreFaultBuffer::CollectSlot(uint32_t slot, BineGpuRangeVisitorFn on_range, void* user_data) {
    if (slot >= kMaxPendingReads) {
        return;
    }
    const uint64_t rb_offset = static_cast<uint64_t>(slot) * area_bytes_;
    readback_->Invalidate(rb_offset, area_bytes_);
    const auto* entries =
        reinterpret_cast<const uint64_t*>(readback_->State().mapped_data + rb_offset);
    const uint32_t count = static_cast<uint32_t>(entries[0]);

    faulted_ranges_.Clear();
    for (uint32_t i = 1u; i <= count && i < max_faults_; ++i) {
        faulted_ranges_.Add(entries[i], page_size_);
    }
    if (on_range != nullptr) {
        faulted_ranges_.ForEach([&](uint64_t start, uint64_t stop) {
            on_range(user_data, start, stop - start);
        });
    }
    area_ticks_[slot] = 0ull;
}

} // namespace BineCore::Buffers
