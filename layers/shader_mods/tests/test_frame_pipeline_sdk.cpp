// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// test_frame_pipeline_sdk: headless Vulkan client for the frame pipeline SDK. It records one of
// four game-frame shapes through the real VK_LAYER_BINE_shader_mods and prints the readback of the
// marker images, so the shell test can prove both the contract log and the plugin suppression:
//
//   upscaler  G-buffer -> denoiser_ray.comp -> upscale.comp -> tonemap_lut.frag -> UI
//   taa       G-buffer -> taa.comp -> tonemap_lut.frag -> UI
//   legacy    fullscreen+flat -> UI (no TAA, no upscaler, no denoiser)
//
// The denoiser shader writes 7.0 into its output; the dummy plugin clears the same image to 42 and
// the layer must suppress the original dispatch. On FALLBACK_NATIVE the native 7.0 survives.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <map>
#include <vector>

#include <vulkan/vulkan.h>

namespace {

int Fail(const char* what, VkResult result) {
    std::fprintf(stderr, "test_frame_pipeline_sdk: %s -> %d\n", what,
                 static_cast<int>(result));
    return 1;
}

std::vector<uint32_t> ReadSpirv(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return {};
    }
    const std::streamsize bytes = file.tellg();
    if (bytes <= 0 || bytes % 4 != 0) {
        return {};
    }
    std::vector<uint32_t> words(static_cast<size_t>(bytes) / 4);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(words.data()), bytes);
    return words;
}

VkShaderModule CreateModule(VkDevice device, const std::vector<uint32_t>& code) {
    if (code.empty()) {
        return VK_NULL_HANDLE;
    }
    const VkShaderModuleCreateInfo info{
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size() * 4, code.data()};
    VkShaderModule module = VK_NULL_HANDLE;
    return vkCreateShaderModule(device, &info, nullptr, &module) == VK_SUCCESS ? module
                                                                             : VK_NULL_HANDLE;
}

VkPipelineShaderStageCreateInfo Stage(VkShaderStageFlagBits stage, VkShaderModule module) {
    VkPipelineShaderStageCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage = stage;
    info.module = module;
    info.pName = "main";
    return info;
}

uint32_t MemoryType(VkPhysicalDevice physical, uint32_t bits, VkMemoryPropertyFlags properties) {
    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(physical, &memory);
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0 &&
            (memory.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    return UINT32_MAX;
}

struct TestImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

TestImage CreateImage(VkDevice device, VkPhysicalDevice physical, VkImageType type,
                      VkImageViewType view_type, VkFormat format, VkExtent3D extent,
                      VkImageUsageFlags usage, bool depth) {
    TestImage result;
    VkImageCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.imageType = type;
    info.format = format;
    info.extent = extent;
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device, &info, nullptr, &result.image) != VK_SUCCESS) {
        return TestImage{};
    }
    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(device, result.image, &requirements);
    uint32_t mem_type = MemoryType(physical, requirements.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_type == UINT32_MAX) {
        mem_type = MemoryType(physical, requirements.memoryTypeBits, 0);
    }
    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = requirements.size;
    alloc.memoryTypeIndex = mem_type;
    if (vkAllocateMemory(device, &alloc, nullptr, &result.memory) != VK_SUCCESS ||
        vkBindImageMemory(device, result.image, result.memory, 0) != VK_SUCCESS) {
        return TestImage{};
    }
    VkImageViewCreateInfo view_info{};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = result.image;
    view_info.viewType = view_type;
    view_info.format = format;
    view_info.components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                            VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
    view_info.subresourceRange = {depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                  1, 0, 1};
    if (vkCreateImageView(device, &view_info, nullptr, &result.view) != VK_SUCCESS) {
        return TestImage{};
    }
    return result;
}

void DestroyImage(VkDevice device, TestImage* image) {
    if (image->view != VK_NULL_HANDLE) {
        vkDestroyImageView(device, image->view, nullptr);
    }
    if (image->image != VK_NULL_HANDLE) {
        vkDestroyImage(device, image->image, nullptr);
    }
    if (image->memory != VK_NULL_HANDLE) {
        vkFreeMemory(device, image->memory, nullptr);
    }
    *image = TestImage{};
}

struct TestBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
};

TestBuffer CreateBuffer(VkDevice device, VkPhysicalDevice physical, VkDeviceSize size,
                        VkBufferUsageFlags usage, const void* initial_data) {
    TestBuffer result;
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &info, nullptr, &result.buffer) != VK_SUCCESS) {
        return TestBuffer{};
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, result.buffer, &req);
    const uint32_t mem_type =
        MemoryType(physical, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mem_type == UINT32_MAX) {
        return TestBuffer{};
    }
    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = mem_type;
    if (vkAllocateMemory(device, &alloc, nullptr, &result.memory) != VK_SUCCESS ||
        vkBindBufferMemory(device, result.buffer, result.memory, 0) != VK_SUCCESS) {
        return TestBuffer{};
    }
    if (initial_data != nullptr) {
        void* mapped = nullptr;
        if (vkMapMemory(device, result.memory, 0, size, 0, &mapped) != VK_SUCCESS) {
            return TestBuffer{};
        }
        std::memcpy(mapped, initial_data, static_cast<size_t>(size));
        vkUnmapMemory(device, result.memory);
    }
    return result;
}

void DestroyBuffer(VkDevice device, TestBuffer* buffer) {
    if (buffer->buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(device, buffer->buffer, nullptr);
    }
    if (buffer->memory != VK_NULL_HANDLE) {
        vkFreeMemory(device, buffer->memory, nullptr);
    }
    *buffer = TestBuffer{};
}

VkRenderPass CreateRenderPass(VkDevice device, const std::vector<VkFormat>& color_formats,
                              VkFormat depth_format) {
    std::vector<VkAttachmentDescription> attachments;
    std::vector<VkAttachmentReference> color_refs;
    for (const VkFormat format : color_formats) {
        VkAttachmentDescription attachment{};
        attachment.format = format;
        attachment.samples = VK_SAMPLE_COUNT_1_BIT;
        attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        attachment.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkAttachmentReference ref{};
        ref.attachment = static_cast<uint32_t>(attachments.size());
        ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_refs.push_back(ref);
        attachments.push_back(attachment);
    }
    VkAttachmentReference depth_ref{};
    if (depth_format != VK_FORMAT_UNDEFINED) {
        VkAttachmentDescription attachment{};
        attachment.format = depth_format;
        attachment.samples = VK_SAMPLE_COUNT_1_BIT;
        attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        attachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depth_ref.attachment = static_cast<uint32_t>(attachments.size());
        depth_ref.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        attachments.push_back(attachment);
    }
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = static_cast<uint32_t>(color_refs.size());
    subpass.pColorAttachments = color_refs.empty() ? nullptr : color_refs.data();
    subpass.pDepthStencilAttachment =
        depth_format != VK_FORMAT_UNDEFINED ? &depth_ref : nullptr;
    VkRenderPassCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    info.attachmentCount = static_cast<uint32_t>(attachments.size());
    info.pAttachments = attachments.data();
    info.subpassCount = 1;
    info.pSubpasses = &subpass;
    VkRenderPass pass = VK_NULL_HANDLE;
    return vkCreateRenderPass(device, &info, nullptr, &pass) == VK_SUCCESS ? pass : VK_NULL_HANDLE;
}

VkFramebuffer CreateFramebuffer(VkDevice device, VkRenderPass pass,
                                const std::vector<VkImageView>& views, uint32_t width,
                                uint32_t height) {
    VkFramebufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    info.renderPass = pass;
    info.attachmentCount = static_cast<uint32_t>(views.size());
    info.pAttachments = views.data();
    info.width = width;
    info.height = height;
    info.layers = 1;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    return vkCreateFramebuffer(device, &info, nullptr, &framebuffer) == VK_SUCCESS ? framebuffer
                                                                                   : VK_NULL_HANDLE;
}

VkDescriptorSetLayout CreateSetLayout(
    VkDevice device, const std::vector<VkDescriptorSetLayoutBinding>& bindings) {
    VkDescriptorSetLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    info.bindingCount = static_cast<uint32_t>(bindings.size());
    info.pBindings = bindings.data();
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    return vkCreateDescriptorSetLayout(device, &info, nullptr, &layout) == VK_SUCCESS
               ? layout
               : VK_NULL_HANDLE;
}

VkPipelineLayout CreatePipelineLayout(VkDevice device, VkDescriptorSetLayout set_layout,
                                      uint32_t push_bytes, VkShaderStageFlags push_stages) {
    VkPushConstantRange push{};
    push.stageFlags = push_stages;
    push.size = push_bytes;
    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = set_layout != VK_NULL_HANDLE ? 1u : 0u;
    info.pSetLayouts = set_layout != VK_NULL_HANDLE ? &set_layout : nullptr;
    info.pushConstantRangeCount = push_bytes != 0 ? 1u : 0u;
    info.pPushConstantRanges = push_bytes != 0 ? &push : nullptr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    return vkCreatePipelineLayout(device, &info, nullptr, &layout) == VK_SUCCESS ? layout
                                                                                 : VK_NULL_HANDLE;
}

VkPipeline CreateGraphics(VkDevice device, VkPipelineLayout layout, VkRenderPass render_pass,
                          std::vector<VkPipelineShaderStageCreateInfo> stages,
                          uint32_t color_count, uint32_t width, uint32_t height, bool depth,
                          bool blend, bool ui_vertex_input) {
    const VkVertexInputBindingDescription ui_binding{0, 32, VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription ui_attrs[3] = {
        {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32_SFLOAT, 8},
        {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
    };
    VkPipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertex_input.vertexBindingDescriptionCount = ui_vertex_input ? 1u : 0u;
    vertex_input.pVertexBindingDescriptions = ui_vertex_input ? &ui_binding : nullptr;
    vertex_input.vertexAttributeDescriptionCount = ui_vertex_input ? 3u : 0u;
    vertex_input.pVertexAttributeDescriptions = ui_vertex_input ? ui_attrs : nullptr;
    VkPipelineInputAssemblyStateCreateInfo input_assembly{};
    input_assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    const VkViewport viewport{0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height),
                              0.0f, 1.0f};
    const VkRect2D scissor{{0, 0}, {width, height}};
    VkPipelineViewportStateCreateInfo viewport_state{};
    viewport_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport_state.viewportCount = 1;
    viewport_state.pViewports = &viewport;
    viewport_state.scissorCount = 1;
    viewport_state.pScissors = &scissor;
    VkPipelineRasterizationStateCreateInfo rasterization{};
    rasterization.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterization.polygonMode = VK_POLYGON_MODE_FILL;
    rasterization.cullMode = VK_CULL_MODE_NONE;
    rasterization.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterization.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    std::vector<VkPipelineColorBlendAttachmentState> blends(color_count);
    for (auto& item : blends) {
        item.blendEnable = blend ? VK_TRUE : VK_FALSE;
        item.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        item.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        item.colorBlendOp = VK_BLEND_OP_ADD;
        item.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        item.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        item.alphaBlendOp = VK_BLEND_OP_ADD;
        item.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                              VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    }
    VkPipelineColorBlendStateCreateInfo blend_state{};
    blend_state.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend_state.attachmentCount = color_count;
    blend_state.pAttachments = color_count != 0 ? blends.data() : nullptr;
    VkPipelineDepthStencilStateCreateInfo depth_state{};
    depth_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depth_state.depthTestEnable = depth ? VK_TRUE : VK_FALSE;
    depth_state.depthWriteEnable = depth ? VK_TRUE : VK_FALSE;
    depth_state.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.stageCount = static_cast<uint32_t>(stages.size());
    info.pStages = stages.data();
    info.pVertexInputState = &vertex_input;
    info.pInputAssemblyState = &input_assembly;
    info.pViewportState = &viewport_state;
    info.pRasterizationState = &rasterization;
    info.pMultisampleState = &multisample;
    info.pDepthStencilState = depth ? &depth_state : nullptr;
    info.pColorBlendState = color_count != 0 ? &blend_state : nullptr;
    info.layout = layout;
    info.renderPass = render_pass;
    info.subpass = 0;
    info.basePipelineIndex = -1;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult result =
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
    if (result != VK_SUCCESS) {
        std::fprintf(stderr, "test_frame_pipeline_sdk: graphics pipeline -> %d\n",
                     static_cast<int>(result));
        return VK_NULL_HANDLE;
    }
    return pipeline;
}

VkPipeline CreateCompute(VkDevice device, VkPipelineLayout layout,
                         VkPipelineShaderStageCreateInfo stage) {
    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage = stage;
    info.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult result =
        vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
    if (result != VK_SUCCESS) {
        std::fprintf(stderr, "test_frame_pipeline_sdk: compute pipeline -> %d\n",
                     static_cast<int>(result));
        return VK_NULL_HANDLE;
    }
    return pipeline;
}

float HalfToFloat(uint16_t value) {
    const uint32_t sign = (value >> 15) & 1u;
    const uint32_t exponent = (value >> 10) & 0x1fu;
    const uint32_t mantissa = value & 0x3ffu;
    float result = 0.0f;
    if (exponent == 0) {
        result = mantissa != 0 ? std::ldexp(static_cast<float>(mantissa), -24) : 0.0f;
    } else if (exponent == 0x1f) {
        result = mantissa != 0 ? 0.0f : 1.0f;
    } else {
        result = std::ldexp(static_cast<float>(mantissa + 1024), static_cast<int>(exponent) - 25);
    }
    return sign != 0 ? -result : result;
}

float ReadbackRed(VkDevice device, VkPhysicalDevice physical, VkCommandPool pool, VkQueue queue,
                  const TestImage& image) {
    TestBuffer staging = CreateBuffer(device, physical, 16,
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT, nullptr);
    if (staging.buffer == VK_NULL_HANDLE) {
        return -1.0f;
    }
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc.commandPool = pool;
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount = 1;
    vkAllocateCommandBuffers(device, &alloc, &command_buffer);
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(command_buffer, &begin);
    VkImageMemoryBarrier to_copy{};
    to_copy.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    to_copy.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    to_copy.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    to_copy.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    to_copy.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    to_copy.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_copy.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_copy.image = image.image;
    to_copy.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                         &to_copy);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {1, 1, 1};
    vkCmdCopyImageToBuffer(command_buffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           staging.buffer, 1, &copy);
    vkEndCommandBuffer(command_buffer);
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command_buffer;
    vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);
    void* mapped = nullptr;
    float value = -1.0f;
    if (vkMapMemory(device, staging.memory, 0, 16, 0, &mapped) == VK_SUCCESS) {
        uint16_t half[4] = {0, 0, 0, 0};
        std::memcpy(half, mapped, sizeof(half));
        value = HalfToFloat(half[0]);
        vkUnmapMemory(device, staging.memory);
    }
    vkFreeCommandBuffers(device, pool, 1, &command_buffer);
    DestroyBuffer(device, &staging);
    return value;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr,
                     "usage: %s upscaler|taa|legacy <shaders...>\n", argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    const bool upscaler_mode = mode == "upscaler";
    const bool taa_mode = mode == "taa";
    const bool legacy_mode = mode == "legacy";
    if (!upscaler_mode && !taa_mode && !legacy_mode) {
        std::fprintf(stderr, "test_frame_pipeline_sdk: unknown mode %s\n", mode.c_str());
        return 2;
    }
    const int expected_argc = upscaler_mode ? 9 : taa_mode ? 8 : 6;
    if (argc != expected_argc) {
        std::fprintf(stderr, "test_frame_pipeline_sdk: %s needs %d arguments\n",
                     mode.c_str(), expected_argc - 1);
        return 2;
    }

    std::vector<uint32_t> fs_vert_code = ReadSpirv(argv[2]);
    std::vector<uint32_t> gb_frag_code;
    std::vector<uint32_t> denoiser_code;
    std::vector<uint32_t> upscale_code;
    std::vector<uint32_t> taa_code;
    std::vector<uint32_t> tm_frag_code;
    std::vector<uint32_t> flat_frag_code;
    std::vector<uint32_t> ui_vert_code;
    std::vector<uint32_t> ui_frag_code;
    if (upscaler_mode) {
        gb_frag_code = ReadSpirv(argv[3]);
        denoiser_code = ReadSpirv(argv[4]);
        upscale_code = ReadSpirv(argv[5]);
        tm_frag_code = ReadSpirv(argv[6]);
        ui_vert_code = ReadSpirv(argv[7]);
        ui_frag_code = ReadSpirv(argv[8]);
    } else if (taa_mode) {
        gb_frag_code = ReadSpirv(argv[3]);
        taa_code = ReadSpirv(argv[4]);
        tm_frag_code = ReadSpirv(argv[5]);
        ui_vert_code = ReadSpirv(argv[6]);
        ui_frag_code = ReadSpirv(argv[7]);
    } else {
        flat_frag_code = ReadSpirv(argv[3]);
        ui_vert_code = ReadSpirv(argv[4]);
        ui_frag_code = ReadSpirv(argv[5]);
    }

    const VkApplicationInfo app{};
    VkApplicationInfo app_info = app;
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.apiVersion = VK_API_VERSION_1_3;
    const char* layers[] = {"VK_LAYER_BINE_shader_mods"};
    // "implicit" means the layer is enabled by VkLayer_bine_implicit.json through the loader, not
    // by the application; an empty value runs without any explicitly enabled layer.
    const char* layer_setting = std::getenv("BINE_TEST_LAYER");
    const std::string layer_name =
        layer_setting != nullptr ? std::string{layer_setting}
                                 : std::string{"VK_LAYER_BINE_shader_mods"};
    const char* check_present_sharpness_env = std::getenv("BINE_TEST_CHECK_PRESENT_SHARPNESS");
    const bool check_present_sharpness =
        check_present_sharpness_env != nullptr && std::strcmp(check_present_sharpness_env, "1") == 0;
    const char* inst_exts[] = {VK_KHR_SURFACE_EXTENSION_NAME, "VK_EXT_headless_surface"};
    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app_info;
    if (layer_name == "VK_LAYER_BINE_shader_mods") {
        instance_info.enabledLayerCount = 1;
        instance_info.ppEnabledLayerNames = layers;
    }
    if (check_present_sharpness) {
        instance_info.enabledExtensionCount = 2;
        instance_info.ppEnabledExtensionNames = inst_exts;
    }
    VkInstance instance = VK_NULL_HANDLE;
    VkResult result = vkCreateInstance(&instance_info, nullptr, &instance);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateInstance", result);
    }
    if (const char* check_inst_proc = std::getenv("BINE_TEST_CHECK_INSTANCE_PROC");
        check_inst_proc != nullptr && check_inst_proc[0] != '\0') {
        const PFN_vkVoidFunction fn = vkGetInstanceProcAddr(instance, check_inst_proc);
        std::printf("instance_proc=%s present=%d\n", check_inst_proc, fn != nullptr ? 1 : 0);
        if (fn == nullptr) {
            vkDestroyInstance(instance, nullptr);
            return 1;
        }
    }
    uint32_t phys_count = 0;
    vkEnumeratePhysicalDevices(instance, &phys_count, nullptr);
    if (phys_count == 0) {
        return Fail("vkEnumeratePhysicalDevices", VK_ERROR_INITIALIZATION_FAILED);
    }
    std::vector<VkPhysicalDevice> phys(phys_count);
    vkEnumeratePhysicalDevices(instance, &phys_count, phys.data());
    VkPhysicalDevice physical = phys[0];
    for (VkPhysicalDevice candidate : phys) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(candidate, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            physical = candidate;
            break;
        }
    }
    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &qf_count, qfs.data());
    uint32_t qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if ((qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            qf = i;
            break;
        }
    }
    if (qf == UINT32_MAX) {
        return Fail("no graphics+compute queue", VK_ERROR_INITIALIZATION_FAILED);
    }
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = qf;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    const char* dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    if (check_present_sharpness) {
        device_info.enabledExtensionCount = 1;
        device_info.ppEnabledExtensionNames = dev_exts;
    }
    VkDevice device = VK_NULL_HANDLE;
    result = vkCreateDevice(physical, &device_info, nullptr, &device);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateDevice", result);
    }
    if (const char* check_proc = std::getenv("BINE_TEST_CHECK_DEVICE_PROC");
        check_proc != nullptr && check_proc[0] != '\0') {
        const PFN_vkVoidFunction fn = vkGetDeviceProcAddr(device, check_proc);
        std::printf("device_proc=%s present=%d\n", check_proc, fn != nullptr ? 1 : 0);
        if (fn == nullptr) {
            vkDestroyDevice(device, nullptr);
            vkDestroyInstance(instance, nullptr);
            return 1;
        }
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, qf, 0, &queue);

    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = qf;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &pool_info, nullptr, &command_pool);
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo command_alloc{};
    command_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    command_alloc.commandPool = command_pool;
    command_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_alloc.commandBufferCount = 1;
    vkAllocateCommandBuffers(device, &command_alloc, &command_buffer);

    const VkSamplerCreateInfo sampler_info{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .compareOp = VK_COMPARE_OP_NEVER,
        .borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
        .unnormalizedCoordinates = VK_FALSE,
    };
    VkSampler sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &sampler_info, nullptr, &sampler);

    // Resources common to every mode.
    TestImage gb_color[4] = {
        CreateImage(device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                    VK_FORMAT_R16G16B16A16_SFLOAT, {960, 540, 1},
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, false),
        CreateImage(device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                    VK_FORMAT_R16G16B16A16_SFLOAT, {960, 540, 1},
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, false),
        CreateImage(device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                    VK_FORMAT_R16G16B16A16_SFLOAT, {960, 540, 1},
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, false),
        CreateImage(device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                    VK_FORMAT_R16G16B16A16_SFLOAT, {960, 540, 1},
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, false),
    };
    TestImage gb_depth =
        CreateImage(device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                    VK_FORMAT_D32_SFLOAT, {960, 540, 1},
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    true);
    TestImage motion = CreateImage(device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                                   VK_FORMAT_R16G16_SFLOAT, {960, 540, 1},
                                   VK_IMAGE_USAGE_SAMPLED_BIT, false);
    TestImage history = CreateImage(device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                                    VK_FORMAT_R16G16B16A16_SFLOAT, {960, 540, 1},
                                    VK_IMAGE_USAGE_SAMPLED_BIT, false);
    TestImage lut =
        CreateImage(device, physical, VK_IMAGE_TYPE_3D, VK_IMAGE_VIEW_TYPE_3D,
                    VK_FORMAT_R16G16B16A16_SFLOAT, {4, 4, 4}, VK_IMAGE_USAGE_SAMPLED_BIT, false);
    TestImage tm_image =
        CreateImage(device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                    VK_FORMAT_B8G8R8A8_SRGB, {1920, 1080, 1},
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, false);
    TestImage ui_image =
        CreateImage(device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                    VK_FORMAT_B8G8R8A8_UNORM, {1920, 1080, 1},
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, false);
    TestImage denoise_diff = CreateImage(
        device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
        VK_FORMAT_R16G16B16A16_SFLOAT, {960, 540, 1},
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        false);
    TestImage denoise_spec = CreateImage(
        device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
        VK_FORMAT_R16G16B16A16_SFLOAT, {960, 540, 1},
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        false);
    TestImage up_out = CreateImage(
        device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
        VK_FORMAT_R16G16B16A16_SFLOAT, {1920, 1088, 1},
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        false);
    TestImage taa_out = CreateImage(
        device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
        VK_FORMAT_R16G16B16A16_SFLOAT, {960, 544, 1},
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        false);
    TestImage taa_history = CreateImage(
        device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
        VK_FORMAT_R16G16B16A16_SFLOAT, {960, 544, 1},
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        false);
    TestImage noisy_diff = CreateImage(device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                                       VK_FORMAT_R16G16B16A16_SFLOAT, {960, 540, 1},
                                       VK_IMAGE_USAGE_SAMPLED_BIT, false);
    TestImage noisy_spec = CreateImage(device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                                       VK_FORMAT_R16G16B16A16_SFLOAT, {960, 540, 1},
                                       VK_IMAGE_USAGE_SAMPLED_BIT, false);
    TestImage hit_spec = CreateImage(device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                                     VK_FORMAT_R16_SFLOAT, {960, 540, 1},
                                     VK_IMAGE_USAGE_SAMPLED_BIT, false);
    TestImage hit_diff = CreateImage(device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                                     VK_FORMAT_R16_SFLOAT, {960, 540, 1},
                                     VK_IMAGE_USAGE_SAMPLED_BIT, false);
    TestImage penumbra = CreateImage(device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                                     VK_FORMAT_R16_SFLOAT, {960, 540, 1},
                                     VK_IMAGE_USAGE_SAMPLED_BIT, false);

    VkShaderModule fs_vert = CreateModule(device, fs_vert_code);
    VkShaderModule gb_frag = CreateModule(device, gb_frag_code);
    VkShaderModule denoiser_module = CreateModule(device, denoiser_code);
    VkShaderModule upscale_module = CreateModule(device, upscale_code);
    VkShaderModule taa_module = CreateModule(device, taa_code);
    VkShaderModule tm_frag = CreateModule(device, tm_frag_code);
    VkShaderModule flat_frag = CreateModule(device, flat_frag_code);
    VkShaderModule ui_vert = CreateModule(device, ui_vert_code);
    VkShaderModule ui_frag = CreateModule(device, ui_frag_code);

    // The G-buffer pass (upscaler and TAA modes).
    const VkRenderPass gb_pass = CreateRenderPass(
        device,
        {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
         VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT},
        VK_FORMAT_D32_SFLOAT);
    const VkFramebuffer gb_framebuffer = CreateFramebuffer(
        device, gb_pass,
        {gb_color[0].view, gb_color[1].view, gb_color[2].view, gb_color[3].view, gb_depth.view},
        960, 540);
    const VkDescriptorSetLayout gb_set_layout = CreateSetLayout(device, {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    });
    const VkPipelineLayout gb_layout = CreatePipelineLayout(device, gb_set_layout, 0, 0);
    const VkPipeline gb_pipeline =
        legacy_mode ? VK_NULL_HANDLE
                    : CreateGraphics(device, gb_layout, gb_pass,
                                     {Stage(VK_SHADER_STAGE_VERTEX_BIT, fs_vert),
                                      Stage(VK_SHADER_STAGE_FRAGMENT_BIT, gb_frag)},
                                     4, 960, 540, true, false, false);

    // Tonemap and UI passes.
    const VkRenderPass tm_pass =
        CreateRenderPass(device, {VK_FORMAT_B8G8R8A8_SRGB}, VK_FORMAT_UNDEFINED);
    const VkFramebuffer tm_framebuffer =
        CreateFramebuffer(device, tm_pass, {tm_image.view}, 1920, 1080);
    const VkDescriptorSetLayout tm_set_layout = CreateSetLayout(device, {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    });
    const VkPipelineLayout tm_layout = CreatePipelineLayout(device, tm_set_layout, 0, 0);
    const VkPipeline tm_pipeline =
        legacy_mode ? VK_NULL_HANDLE
                    : CreateGraphics(device, tm_layout, tm_pass,
                                     {Stage(VK_SHADER_STAGE_VERTEX_BIT, fs_vert),
                                      Stage(VK_SHADER_STAGE_FRAGMENT_BIT, tm_frag)},
                                     1, 1920, 1080, false, false, false);

    const VkRenderPass ui_pass =
        CreateRenderPass(device, {VK_FORMAT_B8G8R8A8_UNORM}, VK_FORMAT_UNDEFINED);
    const VkFramebuffer ui_framebuffer =
        CreateFramebuffer(device, ui_pass, {ui_image.view}, 1920, 1080);
    const VkDescriptorSetLayout ui_set_layout = CreateSetLayout(device, {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    });
    const VkPipelineLayout ui_layout = CreatePipelineLayout(device, ui_set_layout, 0, 0);
    const VkPipeline ui_pipeline = CreateGraphics(
        device, ui_layout, ui_pass,
        {Stage(VK_SHADER_STAGE_VERTEX_BIT, ui_vert),
         Stage(VK_SHADER_STAGE_FRAGMENT_BIT, ui_frag)},
        1, 1920, 1080, false, true, true);

    // The denoiser and upscaler pipelines (upscaler mode) or the TAA pipeline (TAA mode).
    const VkDescriptorSetLayout denoiser_set_layout = CreateSetLayout(device, {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {9, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    });
    const VkPipelineLayout denoiser_layout =
        CreatePipelineLayout(device, denoiser_set_layout, 32, VK_SHADER_STAGE_COMPUTE_BIT);
    const VkPipeline denoiser_pipeline =
        upscaler_mode
            ? CreateCompute(device, denoiser_layout,
                            Stage(VK_SHADER_STAGE_COMPUTE_BIT, denoiser_module))
            : VK_NULL_HANDLE;

    const VkDescriptorSetLayout up_set_layout = CreateSetLayout(device, {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    });
    const VkPipelineLayout up_layout =
        CreatePipelineLayout(device, up_set_layout, 32, VK_SHADER_STAGE_COMPUTE_BIT);
    const VkPipeline up_pipeline =
        upscaler_mode
            ? CreateCompute(device, up_layout, Stage(VK_SHADER_STAGE_COMPUTE_BIT, upscale_module))
            : VK_NULL_HANDLE;

    const VkDescriptorSetLayout taa_set_layout = CreateSetLayout(device, {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    });
    const VkPipelineLayout taa_layout = CreatePipelineLayout(device, taa_set_layout, 0, 0);
    const VkPipeline taa_pipeline =
        taa_mode ? CreateCompute(device, taa_layout,
                                 Stage(VK_SHADER_STAGE_COMPUTE_BIT, taa_module))
                 : VK_NULL_HANDLE;

    // Legacy pass: fullscreen + flat fragment.
    const VkRenderPass legacy_pass =
        CreateRenderPass(device, {VK_FORMAT_B8G8R8A8_UNORM}, VK_FORMAT_UNDEFINED);
    TestImage legacy_image =
        CreateImage(device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                    VK_FORMAT_B8G8R8A8_UNORM, {1920, 1080, 1},
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, false);
    const VkFramebuffer legacy_framebuffer =
        CreateFramebuffer(device, legacy_pass, {legacy_image.view}, 1920, 1080);
    const VkPipelineLayout legacy_layout = CreatePipelineLayout(device, VK_NULL_HANDLE, 0, 0);
    const VkPipeline legacy_pipeline =
        legacy_mode ? CreateGraphics(device, legacy_layout, legacy_pass,
                                     {Stage(VK_SHADER_STAGE_VERTEX_BIT, fs_vert),
                                      Stage(VK_SHADER_STAGE_FRAGMENT_BIT, flat_frag)},
                                     1, 1920, 1080, false, false, false)
                    : VK_NULL_HANDLE;

    const bool pipelines_ok =
        legacy_mode ? legacy_pipeline != VK_NULL_HANDLE
                    : gb_pipeline != VK_NULL_HANDLE && tm_pipeline != VK_NULL_HANDLE &&
                          ui_pipeline != VK_NULL_HANDLE &&
                          (upscaler_mode ? denoiser_pipeline != VK_NULL_HANDLE &&
                                               up_pipeline != VK_NULL_HANDLE
                                         : taa_pipeline != VK_NULL_HANDLE);
    if (!pipelines_ok) {
        std::fprintf(stderr, "test_frame_pipeline_sdk: failed creating pipelines\n");
        return 1;
    }

    // Descriptor pool and sets.
    const VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 32},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 8},
    };
    VkDescriptorPoolCreateInfo descriptor_pool_info{};
    descriptor_pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    descriptor_pool_info.maxSets = 8;
    descriptor_pool_info.poolSizeCount = 2;
    descriptor_pool_info.pPoolSizes = pool_sizes;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &descriptor_pool_info, nullptr, &descriptor_pool);
    const VkDescriptorSetLayout layouts[5] = {gb_set_layout, denoiser_set_layout,
                                              up_set_layout, taa_set_layout, tm_set_layout};
    VkDescriptorSet sets[5]{};
    VkDescriptorSetAllocateInfo set_alloc{};
    set_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    set_alloc.descriptorPool = descriptor_pool;
    set_alloc.descriptorSetCount = 5;
    set_alloc.pSetLayouts = layouts;
    VkDescriptorSet ui_set = VK_NULL_HANDLE;

    const VkDescriptorImageInfo albedo_info{sampler, noisy_diff.view,
                                            VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo depth_info{sampler, gb_depth.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo normals_info{sampler, gb_color[1].view,
                                             VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo hit_spec_info{sampler, hit_spec.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo hit_diff_info{sampler, hit_diff.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo noisy_diff_info{sampler, noisy_diff.view,
                                                VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo noisy_spec_info{sampler, noisy_spec.view,
                                                VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo penumbra_info{sampler, penumbra.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo history_info{sampler, history.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo denoise_diff_info{VK_NULL_HANDLE, denoise_diff.view,
                                                  VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo denoise_spec_info{VK_NULL_HANDLE, denoise_spec.view,
                                                  VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo up_color_info{sampler, gb_color[0].view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo up_motion_info{sampler, motion.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo up_out_info{VK_NULL_HANDLE, up_out.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo taa_out_info{VK_NULL_HANDLE, taa_out.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo taa_history_info{VK_NULL_HANDLE, taa_history.view,
                                                 VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo lut_info{sampler, lut.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo tm_scene_info{sampler,
                                              upscaler_mode ? up_out.view : taa_out.view,
                                              VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo ui_font_info{sampler, penumbra.view, VK_IMAGE_LAYOUT_GENERAL};

    // Allocate the sets and fill them in one place: the reset-pools test repeats this after
    // vkResetDescriptorPool, because a reset frees every set allocated from the pool.
    auto update_descriptors = [&]() {
        vkAllocateDescriptorSets(device, &set_alloc, sets);
        VkDescriptorSetAllocateInfo ui_alloc = set_alloc;
        ui_alloc.descriptorSetCount = 1;
        ui_alloc.pSetLayouts = &ui_set_layout;
        vkAllocateDescriptorSets(device, &ui_alloc, &ui_set);

        std::vector<VkWriteDescriptorSet> writes;
        auto write_image = [&](VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                               const VkDescriptorImageInfo* info) {
            VkWriteDescriptorSet write{};
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = set;
            write.dstBinding = binding;
            write.descriptorCount = 1;
            write.descriptorType = type;
            write.pImageInfo = info;
            writes.push_back(write);
        };
        write_image(sets[0], 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &albedo_info);
        const VkDescriptorImageInfo* denoiser_inputs[8] = {
            &depth_info, &normals_info, &hit_spec_info, &hit_diff_info,
            &noisy_diff_info, &noisy_spec_info, &penumbra_info, &history_info};
        for (uint32_t i = 0; i < 8; ++i) {
            write_image(sets[1], i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        denoiser_inputs[i]);
        }
        write_image(sets[1], 8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &denoise_diff_info);
        write_image(sets[1], 9, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &denoise_spec_info);
        const VkDescriptorImageInfo* up_inputs[4] = {&up_color_info, &depth_info, &up_motion_info,
                                                     &history_info};
        for (uint32_t i = 0; i < 4; ++i) {
            write_image(sets[2], i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, up_inputs[i]);
        }
        write_image(sets[2], 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &up_out_info);
        const VkDescriptorImageInfo* taa_inputs[4] = {&up_color_info, &depth_info, &up_motion_info,
                                                      &history_info};
        for (uint32_t i = 0; i < 4; ++i) {
            write_image(sets[3], i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, taa_inputs[i]);
        }
        write_image(sets[3], 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &taa_out_info);
        write_image(sets[3], 5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &taa_history_info);
        write_image(sets[4], 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &tm_scene_info);
        write_image(sets[4], 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lut_info);
        write_image(ui_set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ui_font_info);
        // vkd3d-proton updates most D3D12 sets through VkDescriptorUpdateTemplate, not
        // vkUpdateDescriptorSets. BINE_TEST_UPDATE_TEMPLATE=1 rewrites the same image infos into
        // template data buffers and lets the layer read them back.
        static const bool use_update_template = [] {
            const char* value = std::getenv("BINE_TEST_UPDATE_TEMPLATE");
            return value != nullptr && value[0] == '1';
        }();
        if (use_update_template) {
            const auto create_template =
                reinterpret_cast<PFN_vkCreateDescriptorUpdateTemplate>(
                    vkGetDeviceProcAddr(device, "vkCreateDescriptorUpdateTemplate"));
            const auto create_template_khr =
                reinterpret_cast<PFN_vkCreateDescriptorUpdateTemplateKHR>(
                    vkGetDeviceProcAddr(device, "vkCreateDescriptorUpdateTemplateKHR"));
            const auto update_template =
                reinterpret_cast<PFN_vkUpdateDescriptorSetWithTemplate>(
                    vkGetDeviceProcAddr(device, "vkUpdateDescriptorSetWithTemplate"));
            const auto update_template_khr =
                reinterpret_cast<PFN_vkUpdateDescriptorSetWithTemplateKHR>(
                    vkGetDeviceProcAddr(device, "vkUpdateDescriptorSetWithTemplateKHR"));
            auto destroy_template = reinterpret_cast<PFN_vkDestroyDescriptorUpdateTemplate>(
                vkGetDeviceProcAddr(device, "vkDestroyDescriptorUpdateTemplate"));
            if (destroy_template == nullptr) {
                destroy_template = reinterpret_cast<PFN_vkDestroyDescriptorUpdateTemplate>(
                    vkGetDeviceProcAddr(device, "vkDestroyDescriptorUpdateTemplateKHR"));
            }
            if (create_template == nullptr && create_template_khr == nullptr) {
                Fail("vkCreateDescriptorUpdateTemplate", VK_ERROR_EXTENSION_NOT_PRESENT);
                return;
            }
            if (update_template == nullptr && update_template_khr == nullptr) {
                Fail("vkUpdateDescriptorSetWithTemplate", VK_ERROR_EXTENSION_NOT_PRESENT);
                return;
            }
            std::vector<VkDescriptorImageInfo> data;
            std::vector<VkDescriptorUpdateTemplateEntry> entries;
            const auto apply = [&](const std::vector<size_t>& group) {
                data.clear();
                entries.clear();
                for (const size_t index : group) {
                    data.push_back(*writes[index].pImageInfo);
                    entries.push_back(VkDescriptorUpdateTemplateEntry{
                        writes[index].dstBinding, 0, 1, writes[index].descriptorType,
                        entries.size() * sizeof(VkDescriptorImageInfo),
                        sizeof(VkDescriptorImageInfo)});
                }
                VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
                const VkDescriptorSet dst = writes[group.front()].dstSet;
                const VkDescriptorSet known_sets[5] = {sets[0], sets[1], sets[2], sets[3],
                                                       sets[4]};
                const VkDescriptorSetLayout known_layouts[5] = {
                    gb_set_layout, denoiser_set_layout, up_set_layout, taa_set_layout,
                    tm_set_layout};
                for (int i = 0; i < 5; ++i) {
                    if (dst == known_sets[i]) {
                        set_layout = known_layouts[i];
                    }
                }
                if (dst == ui_set) {
                    set_layout = ui_set_layout;
                }
                if (set_layout == VK_NULL_HANDLE) {
                    return;
                }
                VkDescriptorUpdateTemplateCreateInfo info{};
                info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO;
                info.descriptorUpdateEntryCount = static_cast<uint32_t>(entries.size());
                info.pDescriptorUpdateEntries = entries.data();
                info.templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
                info.descriptorSetLayout = set_layout;
                VkDescriptorUpdateTemplate descriptor_template = VK_NULL_HANDLE;
                if (create_template != nullptr) {
                    if (create_template(device, &info, nullptr, &descriptor_template) !=
                        VK_SUCCESS) {
                        return;
                    }
                } else if (create_template_khr(device, &info, nullptr, &descriptor_template) !=
                           VK_SUCCESS) {
                    return;
                }
                if (update_template != nullptr) {
                    update_template(device, dst, descriptor_template, data.data());
                } else {
                    update_template_khr(device, dst, descriptor_template, data.data());
                }
                if (destroy_template != nullptr) {
                    destroy_template(device, descriptor_template, nullptr);
                }
            };
            std::map<VkDescriptorSet, std::vector<size_t>> groups;
            for (size_t i = 0; i < writes.size(); ++i) {
                groups[writes[i].dstSet].push_back(i);
            }
            for (const auto& group : groups) {
                apply(group.second);
            }
        } else {
            vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0,
                                   nullptr);
        }
    };
    update_descriptors();

    // UI geometry.
    struct UiVertex {
        float pos[2];
        float uv[2];
        float color[4];
    };
    const UiVertex ui_vertices[4] = {
        {{-0.5f, -0.5f}, {0.0f, 0.0f}, {1.0f, 1.0f, 1.0f, 1.0f}},
        {{0.5f, -0.5f}, {1.0f, 0.0f}, {1.0f, 1.0f, 1.0f, 1.0f}},
        {{-0.5f, 0.5f}, {0.0f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}},
        {{0.5f, 0.5f}, {1.0f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}},
    };
    const uint16_t ui_indices[6] = {0, 1, 2, 2, 1, 3};
    TestBuffer vertex_buffer = CreateBuffer(device, physical, sizeof(ui_vertices),
                                            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, ui_vertices);
    TestBuffer index_buffer = CreateBuffer(device, physical, sizeof(ui_indices),
                                           VK_BUFFER_USAGE_INDEX_BUFFER_BIT, ui_indices);

    // BINE_TEST_FRAMES=N records and submits the same frame N times in one process: a frame
    // plugin is called on every frame, not only on the first one. Every pass starts from
    // VK_IMAGE_LAYOUT_UNDEFINED, so re-recording the same images is legal.
    uint32_t frames = 1;
    if (const char* value = std::getenv("BINE_TEST_FRAMES");
        value != nullptr && value[0] != '\0') {
        const unsigned long parsed = std::strtoul(value, nullptr, 10);
        if (parsed > 0) {
            frames = static_cast<uint32_t>(parsed);
        }
    }
    // BINE_TEST_RESET_POOLS=1 resets the command and descriptor pools between frames, then
    // re-allocates the descriptor sets. It exercises the layer's vkResetCommandPool/
    // vkResetDescriptorPool bookkeeping with frames still in flight (the queue is idle first).
    bool reset_pools = false;
    if (const char* value = std::getenv("BINE_TEST_RESET_POOLS");
        value != nullptr && value[0] == '1') {
        reset_pools = true;
    }
    // BINE_TEST_BIND_SETS_FIRST=1 records the legal Vulkan order
    // vkCmdBindDescriptorSets(layoutB) -> vkCmdBindPipeline(pipeB) for the upscaler pass. The
    // sets bound for layoutB must survive the pipeline bind and stay EXACT in the contract.
    bool bind_sets_first = false;
    if (const char* value = std::getenv("BINE_TEST_BIND_SETS_FIRST");
        value != nullptr && value[0] == '1') {
        bind_sets_first = true;
    }
    for (uint32_t frame_index = 0; frame_index < frames; ++frame_index) {
        if (reset_pools && frame_index > 0) {
            vkResetCommandPool(device, command_pool, 0);
            vkResetDescriptorPool(device, descriptor_pool, 0);
            update_descriptors();
        }
        VkCommandBufferBeginInfo begin_info{};
        begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(command_buffer, &begin_info);

        // Everything that is sampled from a never-written image starts in GENERAL; G-buffer targets
        // are moved from their attachment layouts after the pass.
        std::vector<VkImageMemoryBarrier> init_barriers;
        auto add_init = [&](VkImage image) {
            VkImageMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            barrier.srcAccessMask = 0;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = image;
            barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            init_barriers.push_back(barrier);
        };
        for (TestImage* image : {&motion, &history, &lut, &denoise_diff, &denoise_spec, &up_out,
                                 &taa_out, &taa_history, &noisy_diff, &noisy_spec, &hit_spec,
                                 &hit_diff, &penumbra}) {
            add_init(image->image);
        }
        if (!init_barriers.empty()) {
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr,
                                 static_cast<uint32_t>(init_barriers.size()),
                                 init_barriers.data());
        }

        VkClearValue clears[5]{};
        clears[4].depthStencil = {1.0f, 0};

        if (upscaler_mode || taa_mode) {
            VkRenderPassBeginInfo gb_begin{};
            gb_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            gb_begin.renderPass = gb_pass;
            gb_begin.framebuffer = gb_framebuffer;
            gb_begin.renderArea = {{0, 0}, {960, 540}};
            gb_begin.clearValueCount = 5;
            gb_begin.pClearValues = clears;
            vkCmdBeginRenderPass(command_buffer, &gb_begin, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, gb_pipeline);
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, gb_layout, 0, 1,
                                    &sets[0], 0, nullptr);
            vkCmdDraw(command_buffer, 3, 1, 0, 0);
            vkCmdEndRenderPass(command_buffer);

            // The G-buffer colour/depth become sampled inputs of the next compute pass.
            VkImageMemoryBarrier to_read[2]{};
            for (VkImageMemoryBarrier* barrier : {&to_read[0], &to_read[1]}) {
                barrier->sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                barrier->srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                barrier->dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                barrier->oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                barrier->newLayout = VK_IMAGE_LAYOUT_GENERAL;
                barrier->srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier->dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier->subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            }
            to_read[0].image = gb_color[0].image;
            to_read[1].image = gb_color[1].image;
            VkImageMemoryBarrier depth_to_read{};
            depth_to_read.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            depth_to_read.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            depth_to_read.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            depth_to_read.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            depth_to_read.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            depth_to_read.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            depth_to_read.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            depth_to_read.image = gb_depth.image;
            depth_to_read.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                                     VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 2, to_read);
            vkCmdPipelineBarrier(command_buffer,
                                 VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                                 &depth_to_read);

            const float push[8] = {1.0f, 0.0f, 0.0f, 0.0f, 0.3f, 0.05f, 4.0f, 1.0f};
            if (upscaler_mode) {
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  denoiser_pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        denoiser_layout, 0, 1, &sets[1], 0, nullptr);
                vkCmdPushConstants(command_buffer, denoiser_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   32, push);
                vkCmdDispatch(command_buffer, 120, 68, 1);

                if (bind_sets_first) {
                    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            up_layout, 0, 1, &sets[2], 0, nullptr);
                }
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, up_pipeline);
                if (!bind_sets_first) {
                    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            up_layout, 0, 1, &sets[2], 0, nullptr);
                }
                vkCmdPushConstants(command_buffer, up_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32,
                                   push);
                vkCmdDispatch(command_buffer, 120, 68, 1);
            } else {
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, taa_pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, taa_layout, 0,
                                        1, &sets[3], 0, nullptr);
                vkCmdDispatch(command_buffer, 120, 68, 1);
            }
        }

        VkImageMemoryBarrier scene_to_fragment{};
        scene_to_fragment.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        scene_to_fragment.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        scene_to_fragment.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        scene_to_fragment.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        scene_to_fragment.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        scene_to_fragment.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        scene_to_fragment.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        scene_to_fragment.image = upscaler_mode ? up_out.image : taa_mode ? taa_out.image
                                                                         : legacy_image.image;
        scene_to_fragment.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        if (!legacy_mode) {
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                                 &scene_to_fragment);
            VkRenderPassBeginInfo tm_begin{};
            tm_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            tm_begin.renderPass = tm_pass;
            tm_begin.framebuffer = tm_framebuffer;
            tm_begin.renderArea = {{0, 0}, {1920, 1080}};
            tm_begin.clearValueCount = 1;
            tm_begin.pClearValues = clears;
            vkCmdBeginRenderPass(command_buffer, &tm_begin, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, tm_pipeline);
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, tm_layout, 0, 1,
                                    &sets[4], 0, nullptr);
            vkCmdDraw(command_buffer, 3, 1, 0, 0);
            vkCmdEndRenderPass(command_buffer);
        } else {
            VkRenderPassBeginInfo legacy_begin{};
            legacy_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            legacy_begin.renderPass = legacy_pass;
            legacy_begin.framebuffer = legacy_framebuffer;
            legacy_begin.renderArea = {{0, 0}, {1920, 1080}};
            legacy_begin.clearValueCount = 1;
            legacy_begin.pClearValues = clears;
            vkCmdBeginRenderPass(command_buffer, &legacy_begin, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, legacy_pipeline);
            vkCmdDraw(command_buffer, 3, 1, 0, 0);
            vkCmdEndRenderPass(command_buffer);
        }

        VkRenderPassBeginInfo ui_begin{};
        ui_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        ui_begin.renderPass = ui_pass;
        ui_begin.framebuffer = ui_framebuffer;
        ui_begin.renderArea = {{0, 0}, {1920, 1080}};
        ui_begin.clearValueCount = 1;
        ui_begin.pClearValues = clears;
        vkCmdBeginRenderPass(command_buffer, &ui_begin, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipeline);
        vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_layout, 0, 1,
                                &ui_set, 0, nullptr);
        const VkDeviceSize vertex_offset = 0;
        vkCmdBindVertexBuffers(command_buffer, 0, 1, &vertex_buffer.buffer, &vertex_offset);
        vkCmdBindIndexBuffer(command_buffer, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT16);
        for (int i = 0; i < 8; ++i) {
            vkCmdDrawIndexed(command_buffer, 6, 1, 0, 0, 0);
        }
        vkCmdEndRenderPass(command_buffer);
        vkEndCommandBuffer(command_buffer);

        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command_buffer;
        result = vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
        if (result != VK_SUCCESS) {
            return Fail("vkQueueSubmit", result);
        }
        vkQueueWaitIdle(queue);
    }

    if (upscaler_mode) {
        const float denoised = ReadbackRed(device, physical, command_pool, queue, denoise_diff);
        const float upscaled = ReadbackRed(device, physical, command_pool, queue, up_out);
        std::printf("mode=upscaler denoiser_output=%.1f upscaler_output=%.1f\n",
                    static_cast<double>(denoised), static_cast<double>(upscaled));
    } else if (taa_mode) {
        std::printf("mode=taa taa_dispatched=1\n");
    } else {
        std::printf("mode=legacy passes=2\n");
    }

    if (check_present_sharpness) {
        auto create_headless = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(
            vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT"));
        if (create_headless == nullptr) {
            return Fail("vkCreateHeadlessSurfaceEXT", VK_ERROR_EXTENSION_NOT_PRESENT);
        }
        VkHeadlessSurfaceCreateInfoEXT surface_info{};
        surface_info.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;
        VkSurfaceKHR surface = VK_NULL_HANDLE;
        result = create_headless(instance, &surface_info, nullptr, &surface);
        if (result != VK_SUCCESS) {
            return Fail("vkCreateHeadlessSurfaceEXT", result);
        }
        VkBool32 supported = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(physical, qf, surface, &supported);
        if (supported != VK_TRUE) {
            return Fail("surface not supported", VK_ERROR_INITIALIZATION_FAILED);
        }
        constexpr uint32_t kSwWidth = 64;
        constexpr uint32_t kSwHeight = 64;
        VkSwapchainCreateInfoKHR sw_info{};
        sw_info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
        sw_info.surface = surface;
        sw_info.minImageCount = 2;
        sw_info.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
        sw_info.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        sw_info.imageExtent = {kSwWidth, kSwHeight};
        sw_info.imageArrayLayers = 1;
        sw_info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                             VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        sw_info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        sw_info.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
        sw_info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        sw_info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
        sw_info.clipped = VK_TRUE;
        VkSwapchainKHR swapchain = VK_NULL_HANDLE;
        result = vkCreateSwapchainKHR(device, &sw_info, nullptr, &swapchain);
        if (result != VK_SUCCESS) {
            return Fail("vkCreateSwapchainKHR", result);
        }
        uint32_t sw_count = 0;
        vkGetSwapchainImagesKHR(device, swapchain, &sw_count, nullptr);
        std::vector<VkImage> sw_images(sw_count);
        vkGetSwapchainImagesKHR(device, swapchain, &sw_count, sw_images.data());

        VkSemaphoreCreateInfo sem_info{};
        sem_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VkSemaphore acq_sem = VK_NULL_HANDLE;
        VkSemaphore ren_sem = VK_NULL_HANDLE;
        vkCreateSemaphore(device, &sem_info, nullptr, &acq_sem);
        vkCreateSemaphore(device, &sem_info, nullptr, &ren_sem);

        uint32_t img_idx = 0;
        result = vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE,
                                       &img_idx);
        if (result != VK_SUCCESS) {
            return Fail("vkAcquireNextImageKHR", result);
        }

        const size_t bytes = static_cast<size_t>(kSwWidth) * kSwHeight * 4;
        std::vector<uint8_t> pattern(bytes);
        const auto clamp_byte = [](double v) {
            return static_cast<uint8_t>(v < 0.0 ? 0.0 : (v > 255.0 ? 255.0 : v));
        };
        for (uint32_t y = 0; y < kSwHeight; ++y) {
            for (uint32_t x = 0; x < kSwWidth; ++x) {
                const bool white = ((x / 8) ^ (y / 8)) & 1;
                uint8_t* px = &pattern[(static_cast<size_t>(y) * kSwWidth + x) * 4];
                const double sx = std::sin(static_cast<double>(x) * 0.11) * 90.0;
                const double sy = std::sin(static_cast<double>(y) * 0.13) * 90.0;
                px[0] = clamp_byte(128.0 + sx);
                px[1] = clamp_byte(128.0 + sy);
                px[2] = clamp_byte(white ? 128.0 + (sx + sy) * 0.5 : 0.0);
                px[3] = 255;
            }
        }
        TestBuffer upload_buf =
            CreateBuffer(device, physical, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, pattern.data());
        TestBuffer readback_buf =
            CreateBuffer(device, physical, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, nullptr);

        VkCommandBufferBeginInfo cbegin{};
        cbegin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbegin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkResetCommandBuffer(command_buffer, 0);
        vkBeginCommandBuffer(command_buffer, &cbegin);
        VkImageMemoryBarrier to_dst{};
        to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.image = sw_images[img_idx];
        to_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {kSwWidth, kSwHeight, 1};
        vkCmdCopyBufferToImage(command_buffer, upload_buf.buffer, sw_images[img_idx],
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        VkImageMemoryBarrier to_present{};
        to_present.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_present.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_present.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_present.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        to_present.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_present.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_present.image = sw_images[img_idx];
        to_present.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1,
                             &to_present);
        vkEndCommandBuffer(command_buffer);

        const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkSubmitInfo psub{};
        psub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        psub.waitSemaphoreCount = 1;
        psub.pWaitSemaphores = &acq_sem;
        psub.pWaitDstStageMask = &wait_stage;
        psub.commandBufferCount = 1;
        psub.pCommandBuffers = &command_buffer;
        psub.signalSemaphoreCount = 1;
        psub.pSignalSemaphores = &ren_sem;
        result = vkQueueSubmit(queue, 1, &psub, VK_NULL_HANDLE);
        if (result != VK_SUCCESS) {
            return Fail("vkQueueSubmit(present)", result);
        }
        VkPresentInfoKHR present{};
        present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        present.waitSemaphoreCount = 1;
        present.pWaitSemaphores = &ren_sem;
        present.swapchainCount = 1;
        present.pSwapchains = &swapchain;
        present.pImageIndices = &img_idx;
        result = vkQueuePresentKHR(queue, &present);
        if (result != VK_SUCCESS) {
            return Fail("vkQueuePresentKHR", result);
        }
        vkQueueWaitIdle(queue);

        vkResetCommandBuffer(command_buffer, 0);
        vkBeginCommandBuffer(command_buffer, &cbegin);
        VkImageMemoryBarrier to_src{};
        to_src.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_src.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        to_src.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        to_src.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_src.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_src.image = sw_images[img_idx];
        to_src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_src);
        vkCmdCopyImageToBuffer(command_buffer, sw_images[img_idx],
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_buf.buffer, 1,
                               &region);
        vkEndCommandBuffer(command_buffer);
        VkSubmitInfo rsub{};
        rsub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        rsub.commandBufferCount = 1;
        rsub.pCommandBuffers = &command_buffer;
        vkQueueSubmit(queue, 1, &rsub, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);

        void* mapped = nullptr;
        vkMapMemory(device, readback_buf.memory, 0, bytes, 0, &mapped);
        const bool changed = std::memcmp(mapped, pattern.data(), bytes) != 0;
        vkUnmapMemory(device, readback_buf.memory);
        std::printf("present_rcas_applied=%d\n", changed ? 1 : 0);

        DestroyBuffer(device, &readback_buf);
        DestroyBuffer(device, &upload_buf);
        vkDestroySemaphore(device, ren_sem, nullptr);
        vkDestroySemaphore(device, acq_sem, nullptr);
        vkDestroySwapchainKHR(device, swapchain, nullptr);
        vkDestroySurfaceKHR(instance, surface, nullptr);
    }

    vkDestroyCommandPool(device, command_pool, nullptr);
    vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
    DestroyBuffer(device, &index_buffer);
    DestroyBuffer(device, &vertex_buffer);
    vkDestroySampler(device, sampler, nullptr);
    DestroyImage(device, &legacy_image);
    vkDestroyFramebuffer(device, legacy_framebuffer, nullptr);
    vkDestroyRenderPass(device, legacy_pass, nullptr);
    vkDestroyPipeline(device, legacy_pipeline, nullptr);
    vkDestroyPipelineLayout(device, legacy_layout, nullptr);
    vkDestroyPipeline(device, taa_pipeline, nullptr);
    vkDestroyPipelineLayout(device, taa_layout, nullptr);
    vkDestroyDescriptorSetLayout(device, taa_set_layout, nullptr);
    vkDestroyPipeline(device, up_pipeline, nullptr);
    vkDestroyPipelineLayout(device, up_layout, nullptr);
    vkDestroyDescriptorSetLayout(device, up_set_layout, nullptr);
    vkDestroyPipeline(device, denoiser_pipeline, nullptr);
    vkDestroyPipelineLayout(device, denoiser_layout, nullptr);
    vkDestroyDescriptorSetLayout(device, denoiser_set_layout, nullptr);
    vkDestroyPipeline(device, ui_pipeline, nullptr);
    vkDestroyPipelineLayout(device, ui_layout, nullptr);
    vkDestroyDescriptorSetLayout(device, ui_set_layout, nullptr);
    vkDestroyFramebuffer(device, ui_framebuffer, nullptr);
    vkDestroyPipeline(device, tm_pipeline, nullptr);
    vkDestroyPipelineLayout(device, tm_layout, nullptr);
    vkDestroyDescriptorSetLayout(device, tm_set_layout, nullptr);
    vkDestroyFramebuffer(device, tm_framebuffer, nullptr);
    vkDestroyPipeline(device, gb_pipeline, nullptr);
    vkDestroyPipelineLayout(device, gb_layout, nullptr);
    vkDestroyDescriptorSetLayout(device, gb_set_layout, nullptr);
    vkDestroyFramebuffer(device, gb_framebuffer, nullptr);
    vkDestroyRenderPass(device, ui_pass, nullptr);
    vkDestroyRenderPass(device, tm_pass, nullptr);
    vkDestroyRenderPass(device, gb_pass, nullptr);
    DestroyImage(device, &penumbra);
    DestroyImage(device, &hit_diff);
    DestroyImage(device, &hit_spec);
    DestroyImage(device, &noisy_spec);
    DestroyImage(device, &noisy_diff);
    DestroyImage(device, &taa_history);
    DestroyImage(device, &taa_out);
    DestroyImage(device, &up_out);
    DestroyImage(device, &denoise_spec);
    DestroyImage(device, &denoise_diff);
    DestroyImage(device, &ui_image);
    DestroyImage(device, &tm_image);
    DestroyImage(device, &lut);
    DestroyImage(device, &history);
    DestroyImage(device, &motion);
    DestroyImage(device, &gb_depth);
    for (TestImage& image : gb_color) {
        DestroyImage(device, &image);
    }
    vkDestroyShaderModule(device, ui_frag, nullptr);
    vkDestroyShaderModule(device, ui_vert, nullptr);
    vkDestroyShaderModule(device, flat_frag, nullptr);
    vkDestroyShaderModule(device, tm_frag, nullptr);
    vkDestroyShaderModule(device, taa_module, nullptr);
    vkDestroyShaderModule(device, upscale_module, nullptr);
    vkDestroyShaderModule(device, denoiser_module, nullptr);
    vkDestroyShaderModule(device, gb_frag, nullptr);
    vkDestroyShaderModule(device, fs_vert, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}
