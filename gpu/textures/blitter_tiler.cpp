// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "textures/blitter_tiler.h"

#include <array>
#include <bit>
#include <span>

#include "textures/shaders/blitter_spv.h"
#include "vulkan/platform.h"
#include "vulkan/shader_module.h"

namespace BineCore::Textures {

namespace {

[[nodiscard]] vk::UniqueShaderModule CompileUniqueSpv(vk::Device dev,
                                                      std::span<const uint32_t> spv) {
    vk::ShaderModule mod{};
    if (Vulkan::TryCompileSPV(spv, dev, &mod) != vk::Result::eSuccess) {
        return {};
    }
    return vk::UniqueShaderModule{mod, dev};
}

[[nodiscard]] vk::UniquePipeline BuildBlitGraphicsPipeline(vk::Device dev,
                                                           vk::PipelineLayout layout,
                                                           vk::ShaderModule vs, vk::ShaderModule fs,
                                                           uint32_t samples, vk::Format format,
                                                           bool is_depth) {
    if (samples < 1u || samples > 16u || !std::has_single_bit(samples)) {
        return {};
    }
    const std::array<vk::PipelineShaderStageCreateInfo, 2> stages = {{
        {.stage = vk::ShaderStageFlagBits::eVertex, .module = vs, .pName = "main"},
        {.stage = vk::ShaderStageFlagBits::eFragment, .module = fs, .pName = "main"},
    }};

    vk::PipelineRenderingCreateInfo rendering{};
    if (is_depth) {
        rendering.depthAttachmentFormat = format;
    } else {
        rendering.colorAttachmentCount = 1u;
        rendering.pColorAttachmentFormats = &format;
    }

    const vk::PipelineVertexInputStateCreateInfo vertex_input{};
    vk::PipelineInputAssemblyStateCreateInfo assembly{};
    assembly.topology = vk::PrimitiveTopology::eTriangleList;
    const vk::PipelineViewportStateCreateInfo viewport{};
    vk::PipelineRasterizationStateCreateInfo raster{};
    raster.lineWidth = 1.0f;
    vk::PipelineMultisampleStateCreateInfo msaa{};
    msaa.rasterizationSamples = static_cast<vk::SampleCountFlagBits>(samples);

    vk::PipelineDepthStencilStateCreateInfo depth{};
    depth.depthTestEnable = is_depth ? VK_TRUE : VK_FALSE;
    depth.depthWriteEnable = is_depth ? VK_TRUE : VK_FALSE;
    depth.depthCompareOp = vk::CompareOp::eAlways;

    vk::PipelineColorBlendAttachmentState attach_blend{};
    attach_blend.colorWriteMask =
        vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
        vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
    vk::PipelineColorBlendStateCreateInfo blend{};
    if (!is_depth) {
        blend.attachmentCount = 1u;
        blend.pAttachments = &attach_blend;
    }

    const std::array<vk::DynamicState, 2> dyn_states = {
        vk::DynamicState::eViewportWithCount,
        vk::DynamicState::eScissorWithCount,
    };
    vk::PipelineDynamicStateCreateInfo dyn{};
    dyn.dynamicStateCount = static_cast<uint32_t>(dyn_states.size());
    dyn.pDynamicStates = dyn_states.data();

    vk::GraphicsPipelineCreateInfo gp_ci{};
    gp_ci.pNext = &rendering;
    gp_ci.stageCount = static_cast<uint32_t>(stages.size());
    gp_ci.pStages = stages.data();
    gp_ci.pVertexInputState = &vertex_input;
    gp_ci.pInputAssemblyState = &assembly;
    gp_ci.pViewportState = &viewport;
    gp_ci.pRasterizationState = &raster;
    gp_ci.pMultisampleState = &msaa;
    gp_ci.pDepthStencilState = &depth;
    gp_ci.pColorBlendState = &blend;
    gp_ci.pDynamicState = &dyn;
    gp_ci.layout = layout;

    auto [res, created] = dev.createGraphicsPipelineUnique(VK_NULL_HANDLE, gp_ci);
    if (res != vk::Result::eSuccess) {
        return {};
    }
    return std::move(created);
}

} // namespace

/* --- CoreImageBlitter ------------------------------------------------------------------------- */

std::unique_ptr<CoreImageBlitter> CoreImageBlitter::Create(const Vulkan::Instance& instance) {
    const vk::Device dev = instance.GetDevice();
    if (!dev) {
        return nullptr;
    }

    auto out = std::unique_ptr<CoreImageBlitter>(new CoreImageBlitter(dev));
    out->vs_mod_ = CompileUniqueSpv(dev, Shaders::kFullscreenVertSpv);
    out->depth_fs_mod_ = CompileUniqueSpv(dev, Shaders::kDepthFromColorFragSpv);
    out->copy_fs_mod_ = CompileUniqueSpv(dev, Shaders::kTexelCopyFragSpv);
    out->copy_msaa_fs_mod_ = CompileUniqueSpv(dev, Shaders::kTexelCopyMsaaFragSpv);
    if (!out->vs_mod_ || !out->depth_fs_mod_ || !out->copy_fs_mod_ || !out->copy_msaa_fs_mod_) {
        return nullptr;
    }

    vk::DescriptorSetLayoutBinding tex_bind{};
    tex_bind.binding = 0u;
    tex_bind.descriptorType = vk::DescriptorType::eSampledImage;
    tex_bind.descriptorCount = 1u;
    tex_bind.stageFlags = vk::ShaderStageFlagBits::eFragment;

    vk::DescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
    dsl_ci.bindingCount = 1u;
    dsl_ci.pBindings = &tex_bind;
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
    (void)Vulkan::SetObjectNameRaw(
        dev, vk::ObjectType::ePipelineLayout,
        static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(static_cast<VkPipelineLayout>(*out->pipeline_layout_))),
        "blitter layout");
    return out;
}

int32_t CoreImageBlitter::CreateTempView(vk::Image image, vk::Format format,
                                         vk::ImageAspectFlags aspect, vk::ImageUsageFlags usage,
                                         BineGpuVkImageView* out_view) {
    if (!device_ || !image || out_view == nullptr) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    vk::ImageViewUsageCreateInfo usage_ext{};
    usage_ext.usage = usage;
    vk::ImageViewCreateInfo ci{};
    ci.pNext = &usage_ext;
    ci.image = image;
    ci.viewType = vk::ImageViewType::e2D;
    ci.format = format;
    ci.subresourceRange = vk::ImageSubresourceRange{aspect, 0u, 1u, 0u, 1u};
    const auto [res, created] = device_.createImageView(ci);
    if (res != vk::Result::eSuccess) {
        return static_cast<int32_t>(res);
    }
    *out_view = static_cast<BineGpuVkImageView>(static_cast<VkImageView>(created));
    return static_cast<int32_t>(VK_SUCCESS);
}

void CoreImageBlitter::DestroyTempView(BineGpuVkImageView view) noexcept {
    if (device_ && view != 0) {
        device_.destroyImageView(vk::ImageView{static_cast<VkImageView>(view)});
    }
}

vk::Pipeline CoreImageBlitter::GetOrBuildPipeline(uint32_t blit_kind, uint32_t num_samples,
                                                  vk::Format target_format) {
    std::scoped_lock lk{mutex_};
    for (const auto& entry : pipelines_) {
        if (entry.kind == blit_kind && entry.samples == num_samples &&
            entry.format == target_format) {
            return *entry.pipeline;
        }
    }
    const bool depth_mode = (blit_kind == BINE_GPU_BLIT_DEPTH_FROM_COLOR);
    const vk::ShaderModule fs = depth_mode ? *depth_fs_mod_
                                           : (blit_kind == BINE_GPU_BLIT_COPY_MSAA
                                                  ? *copy_msaa_fs_mod_
                                                  : *copy_fs_mod_);
    auto built = BuildBlitGraphicsPipeline(device_, *pipeline_layout_, *vs_mod_, fs, num_samples,
                                           target_format, depth_mode);
    if (!built) {
        return {};
    }
    const vk::Pipeline raw = *built;
    pipelines_.push_back(CachedPipeline{blit_kind, num_samples, target_format, std::move(built)});
    return raw;
}

int32_t CoreImageBlitter::RecordDraw(vk::CommandBuffer cmd, uint32_t blit_kind,
                                     uint32_t num_samples, vk::Format target_format,
                                     vk::ImageView src_view, uint32_t width, uint32_t height) {
    if (!cmd || !src_view) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    const vk::Pipeline pipe = GetOrBuildPipeline(blit_kind, num_samples, target_format);
    if (!pipe) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }

    const vk::DescriptorImageInfo img_info{{}, src_view, vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::WriteDescriptorSet write{};
    write.dstBinding = 0u;
    write.descriptorCount = 1u;
    write.descriptorType = vk::DescriptorType::eSampledImage;
    write.pImageInfo = &img_info;
    cmd.pushDescriptorSetKHR(vk::PipelineBindPoint::eGraphics, *pipeline_layout_, 0u, write);

    const vk::Viewport vp{0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f,
                          1.0f};
    const vk::Rect2D sc{{0, 0}, {width, height}};
    cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, pipe);
    cmd.setViewportWithCount(vp);
    cmd.setScissorWithCount(sc);
    cmd.draw(3u, 1u, 0u, 0u);
    return static_cast<int32_t>(VK_SUCCESS);
}

/* --- CoreComputeTiler ------------------------------------------------------------------------- */

std::unique_ptr<CoreComputeTiler> CoreComputeTiler::Create(const Vulkan::Instance& instance) {
    const vk::Device dev = instance.GetDevice();
    if (!dev) {
        return nullptr;
    }

    auto out = std::unique_ptr<CoreComputeTiler>(new CoreComputeTiler(dev));
    const std::array<vk::DescriptorSetLayoutBinding, 3> bindings = {{
        {.binding = 0u, .descriptorType = vk::DescriptorType::eStorageBuffer, .descriptorCount = 1u, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        {.binding = 1u, .descriptorType = vk::DescriptorType::eStorageBuffer, .descriptorCount = 1u, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        {.binding = 2u, .descriptorType = vk::DescriptorType::eUniformBuffer, .descriptorCount = 1u, .stageFlags = vk::ShaderStageFlagBits::eCompute},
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
    return out;
}

vk::Pipeline CoreComputeTiler::GetOrBuildPipeline(const BineGpuComputeTilerDispatch& dispatch) {
    std::scoped_lock lk{mutex_};
    if (const auto it = pipelines_.find(dispatch.pipeline_key); it != pipelines_.end()) {
        return *it->second;
    }
    if (dispatch.spv_words == nullptr || dispatch.spv_word_count == 0ull) {
        return {};
    }

    vk::ShaderModule shader_mod{};
    if (Vulkan::TryCompileSPV(
            std::span<const uint32_t>{dispatch.spv_words,
                                      static_cast<std::size_t>(dispatch.spv_word_count)},
            device_, &shader_mod) != vk::Result::eSuccess) {
        return {};
    }
    if (dispatch.debug_name != nullptr && dispatch.debug_name[0] != '\0') {
        (void)Vulkan::SetObjectNameRaw(
            device_, vk::ObjectType::eShaderModule,
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(static_cast<VkShaderModule>(shader_mod))),
            dispatch.debug_name);
    }

    std::vector<vk::SpecializationMapEntry> map_entries(dispatch.spec_constant_count);
    for (uint32_t i = 0u; i < dispatch.spec_constant_count; ++i) {
        map_entries[i].constantID = i;
        map_entries[i].offset = i * static_cast<uint32_t>(sizeof(uint32_t));
        map_entries[i].size = sizeof(uint32_t);
    }
    vk::SpecializationInfo spec_info{};
    if (dispatch.spec_constant_count > 0u && dispatch.spec_constants != nullptr) {
        spec_info.mapEntryCount = dispatch.spec_constant_count;
        spec_info.pMapEntries = map_entries.data();
        spec_info.dataSize = dispatch.spec_constant_count * sizeof(uint32_t);
        spec_info.pData = dispatch.spec_constants;
    }

    vk::ComputePipelineCreateInfo cp_ci{};
    cp_ci.stage.stage = vk::ShaderStageFlagBits::eCompute;
    cp_ci.stage.module = shader_mod;
    cp_ci.stage.pName = "main";
    if (spec_info.mapEntryCount > 0u) {
        cp_ci.stage.pSpecializationInfo = &spec_info;
    }
    cp_ci.layout = *pipeline_layout_;

    auto [res, created] = device_.createComputePipelineUnique(VK_NULL_HANDLE, cp_ci);
    device_.destroyShaderModule(shader_mod);
    if (res != vk::Result::eSuccess) {
        return {};
    }
    const vk::Pipeline raw = *created;
    pipelines_.emplace(dispatch.pipeline_key, std::move(created));
    return raw;
}

int32_t CoreComputeTiler::RecordDispatch(vk::CommandBuffer cmd,
                                         const BineGpuComputeTilerDispatch& dispatch) {
    if (!cmd) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }
    const vk::Pipeline pipe = GetOrBuildPipeline(dispatch);
    if (!pipe) {
        return static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
    }

    const vk::DescriptorBufferInfo tiled_desc{
        vk::Buffer{static_cast<VkBuffer>(dispatch.tiled_buffer)}, dispatch.tiled_offset,
        dispatch.tiled_range};
    const vk::DescriptorBufferInfo linear_desc{
        vk::Buffer{static_cast<VkBuffer>(dispatch.linear_buffer)}, dispatch.linear_offset,
        dispatch.linear_range};
    const vk::DescriptorBufferInfo levels_desc{
        vk::Buffer{static_cast<VkBuffer>(dispatch.levels_ubo_buffer)}, dispatch.levels_ubo_offset,
        dispatch.levels_ubo_range};

    std::array<vk::WriteDescriptorSet, 3> writes{};
    writes[0].dstBinding = 0u;
    writes[0].descriptorCount = 1u;
    writes[0].descriptorType = vk::DescriptorType::eStorageBuffer;
    writes[0].pBufferInfo = &tiled_desc;

    writes[1].dstBinding = 1u;
    writes[1].descriptorCount = 1u;
    writes[1].descriptorType = vk::DescriptorType::eStorageBuffer;
    writes[1].pBufferInfo = &linear_desc;

    writes[2].dstBinding = 2u;
    writes[2].descriptorCount = 1u;
    writes[2].descriptorType = vk::DescriptorType::eUniformBuffer;
    writes[2].pBufferInfo = &levels_desc;

    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, pipe);
    cmd.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *pipeline_layout_, 0u, writes);
    cmd.dispatch(dispatch.group_count_x, 1u, 1u);
    return static_cast<int32_t>(VK_SUCCESS);
}

} // namespace BineCore::Textures
