// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// test_semantic_frame: headless Vulkan client modeling a realistic game frame
// (half-res HDR G-buffer -> compute upscaler dispatch -> fullscreen HDR->SDR 3D-LUT tonemap ->
// final blended 2D UI quad batch) through VK_LAYER_BINE_shader_mods.
//
// argv: fullscreen.vert.spv gbuffer.frag.spv upscale.comp.spv tonemap_lut.frag.spv
//       ui.vert.spv ui.frag.spv

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include <vulkan/vulkan.h>

namespace {

int Fail(const char* what, VkResult result) {
    std::fprintf(stderr, "test_semantic_frame: %s -> %d\n", what, static_cast<int>(result));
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
    const VkShaderModuleCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .codeSize = code.size() * 4,
        .pCode = code.data(),
    };
    VkShaderModule module = VK_NULL_HANDLE;
    return vkCreateShaderModule(device, &info, nullptr, &module) == VK_SUCCESS ? module
                                                                             : VK_NULL_HANDLE;
}

VkPipelineShaderStageCreateInfo Stage(VkShaderStageFlagBits stage, VkShaderModule module) {
    return VkPipelineShaderStageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = stage,
        .module = module,
        .pName = "main",
    };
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
    const VkImageCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = type,
        .format = format,
        .extent = extent,
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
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
    const VkMemoryAllocateInfo alloc{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = nullptr,
        .allocationSize = requirements.size,
        .memoryTypeIndex = mem_type,
    };
    if (vkAllocateMemory(device, &alloc, nullptr, &result.memory) != VK_SUCCESS ||
        vkBindImageMemory(device, result.image, result.memory, 0) != VK_SUCCESS) {
        return TestImage{};
    }
    const VkImageViewCreateInfo view_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .image = result.image,
        .viewType = view_type,
        .format = format,
        .components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                       VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
        .subresourceRange = {depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0,
                             1, 0, 1},
    };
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
    const VkBufferCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    if (vkCreateBuffer(device, &info, nullptr, &result.buffer) != VK_SUCCESS) {
        return TestBuffer{};
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, result.buffer, &req);
    const uint32_t mem_type = MemoryType(
        physical, req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mem_type == UINT32_MAX) {
        return TestBuffer{};
    }
    const VkMemoryAllocateInfo alloc{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = nullptr,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_type,
    };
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

void DestroyBuffer(VkDevice device, TestBuffer* buf) {
    if (buf->buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(device, buf->buffer, nullptr);
    }
    if (buf->memory != VK_NULL_HANDLE) {
        vkFreeMemory(device, buf->memory, nullptr);
    }
    *buf = TestBuffer{};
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
        color_refs.push_back(VkAttachmentReference{
            static_cast<uint32_t>(attachments.size()),
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL});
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
    const VkSubpassDescription subpass{
        .flags = 0,
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .inputAttachmentCount = 0,
        .pInputAttachments = nullptr,
        .colorAttachmentCount = static_cast<uint32_t>(color_refs.size()),
        .pColorAttachments = color_refs.empty() ? nullptr : color_refs.data(),
        .pResolveAttachments = nullptr,
        .pDepthStencilAttachment = depth_format != VK_FORMAT_UNDEFINED ? &depth_ref : nullptr,
        .preserveAttachmentCount = 0,
        .pPreserveAttachments = nullptr,
    };
    const VkRenderPassCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .attachmentCount = static_cast<uint32_t>(attachments.size()),
        .pAttachments = attachments.data(),
        .subpassCount = 1,
        .pSubpasses = &subpass,
        .dependencyCount = 0,
        .pDependencies = nullptr,
    };
    VkRenderPass pass = VK_NULL_HANDLE;
    return vkCreateRenderPass(device, &info, nullptr, &pass) == VK_SUCCESS ? pass : VK_NULL_HANDLE;
}

VkFramebuffer CreateFramebuffer(VkDevice device, VkRenderPass pass,
                                const std::vector<VkImageView>& views, uint32_t width,
                                uint32_t height) {
    const VkFramebufferCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .renderPass = pass,
        .attachmentCount = static_cast<uint32_t>(views.size()),
        .pAttachments = views.data(),
        .width = width,
        .height = height,
        .layers = 1,
    };
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    return vkCreateFramebuffer(device, &info, nullptr, &framebuffer) == VK_SUCCESS ? framebuffer
                                                                                   : VK_NULL_HANDLE;
}

VkDescriptorSetLayout CreateSetLayout(
    VkDevice device, const std::vector<VkDescriptorSetLayoutBinding>& bindings) {
    const VkDescriptorSetLayoutCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .bindingCount = static_cast<uint32_t>(bindings.size()),
        .pBindings = bindings.data(),
    };
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    return vkCreateDescriptorSetLayout(device, &info, nullptr, &layout) == VK_SUCCESS
               ? layout
               : VK_NULL_HANDLE;
}

VkPipelineLayout CreatePipelineLayout(VkDevice device, VkDescriptorSetLayout set_layout,
                                      uint32_t push_bytes, VkShaderStageFlags push_stages) {
    const VkPushConstantRange push{push_stages, 0, push_bytes};
    const VkPipelineLayoutCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = set_layout != VK_NULL_HANDLE ? 1u : 0u,
        .pSetLayouts = set_layout != VK_NULL_HANDLE ? &set_layout : nullptr,
        .pushConstantRangeCount = push_bytes != 0 ? 1u : 0u,
        .pPushConstantRanges = push_bytes != 0 ? &push : nullptr,
    };
    VkPipelineLayout layout = VK_NULL_HANDLE;
    return vkCreatePipelineLayout(device, &info, nullptr, &layout) == VK_SUCCESS
               ? layout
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
    const VkPipelineVertexInputStateCreateInfo vertex_input{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = ui_vertex_input ? 1u : 0u,
        .pVertexBindingDescriptions = ui_vertex_input ? &ui_binding : nullptr,
        .vertexAttributeDescriptionCount = ui_vertex_input ? 3u : 0u,
        .pVertexAttributeDescriptions = ui_vertex_input ? ui_attrs : nullptr,
    };
    const VkPipelineInputAssemblyStateCreateInfo input_assembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    const VkViewport viewport{0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height),
                              0.0f, 1.0f};
    const VkRect2D scissor{{0, 0}, {width, height}};
    const VkPipelineViewportStateCreateInfo viewport_state{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .pViewports = &viewport,
        .scissorCount = 1,
        .pScissors = &scissor,
    };
    const VkPipelineRasterizationStateCreateInfo rasterization{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    const VkPipelineMultisampleStateCreateInfo multisample{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    std::vector<VkPipelineColorBlendAttachmentState> blends(color_count);
    for (auto& b : blends) {
        b.blendEnable = blend ? VK_TRUE : VK_FALSE;
        b.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        b.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        b.colorBlendOp = VK_BLEND_OP_ADD;
        b.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        b.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        b.alphaBlendOp = VK_BLEND_OP_ADD;
        b.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    }
    const VkPipelineColorBlendStateCreateInfo blend_state{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = color_count,
        .pAttachments = color_count != 0 ? blends.data() : nullptr,
    };
    const VkPipelineDepthStencilStateCreateInfo depth_state{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = depth ? VK_TRUE : VK_FALSE,
        .depthWriteEnable = depth ? VK_TRUE : VK_FALSE,
        .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
    };
    const VkGraphicsPipelineCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .stageCount = static_cast<uint32_t>(stages.size()),
        .pStages = stages.data(),
        .pVertexInputState = &vertex_input,
        .pInputAssemblyState = &input_assembly,
        .pTessellationState = nullptr,
        .pViewportState = &viewport_state,
        .pRasterizationState = &rasterization,
        .pMultisampleState = &multisample,
        .pDepthStencilState = depth ? &depth_state : nullptr,
        .pColorBlendState = color_count != 0 ? &blend_state : nullptr,
        .pDynamicState = nullptr,
        .layout = layout,
        .renderPass = render_pass,
        .subpass = 0,
        .basePipelineHandle = VK_NULL_HANDLE,
        .basePipelineIndex = -1,
    };
    VkPipeline pipeline = VK_NULL_HANDLE;
    return vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline) ==
                   VK_SUCCESS
               ? pipeline
               : VK_NULL_HANDLE;
}

VkPipeline CreateCompute(VkDevice device, VkPipelineLayout layout,
                         VkPipelineShaderStageCreateInfo stage) {
    const VkComputePipelineCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = stage,
        .layout = layout,
    };
    VkPipeline pipeline = VK_NULL_HANDLE;
    return vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline) ==
                   VK_SUCCESS
               ? pipeline
               : VK_NULL_HANDLE;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 7) {
        std::fprintf(stderr,
                     "usage: %s fullscreen.vert.spv gbuffer.frag.spv upscale.comp.spv "
                     "tonemap_lut.frag.spv ui.vert.spv ui.frag.spv\n",
                     argv[0]);
        return 2;
    }
    const std::vector<uint32_t> fs_vert_code = ReadSpirv(argv[1]);
    const std::vector<uint32_t> gb_frag_code = ReadSpirv(argv[2]);
    const std::vector<uint32_t> up_comp_code = ReadSpirv(argv[3]);
    const std::vector<uint32_t> tm_frag_code = ReadSpirv(argv[4]);
    const std::vector<uint32_t> ui_vert_code = ReadSpirv(argv[5]);
    const std::vector<uint32_t> ui_frag_code = ReadSpirv(argv[6]);
    if (fs_vert_code.empty() || gb_frag_code.empty() || up_comp_code.empty() ||
        tm_frag_code.empty() || ui_vert_code.empty() || ui_frag_code.empty()) {
        std::fprintf(stderr, "test_semantic_frame: cannot read SPIR-V inputs\n");
        return 2;
    }

    const VkApplicationInfo app{
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion = VK_API_VERSION_1_3,
    };
    const char* layers[] = {"VK_LAYER_BINE_shader_mods"};
    const VkInstanceCreateInfo instance_info{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
        .enabledLayerCount = 1,
        .ppEnabledLayerNames = layers,
    };
    VkInstance instance = VK_NULL_HANDLE;
    VkResult result = vkCreateInstance(&instance_info, nullptr, &instance);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateInstance", result);
    }

    uint32_t phys_count = 0;
    result = vkEnumeratePhysicalDevices(instance, &phys_count, nullptr);
    if (result != VK_SUCCESS || phys_count == 0) {
        return Fail("vkEnumeratePhysicalDevices", result);
    }
    std::vector<VkPhysicalDevice> phys(phys_count);
    vkEnumeratePhysicalDevices(instance, &phys_count, phys.data());

    // Prefer software rasterizer (lavapipe) so headless verification never relies on hardware GPU.
    VkPhysicalDevice physical = phys[0];
    for (VkPhysicalDevice cand : phys) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(cand, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            physical = cand;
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
        return Fail("no graphics+compute queue family", VK_ERROR_INITIALIZATION_FAILED);
    }
    const float prio = 1.0f;
    const VkDeviceQueueCreateInfo queue_info{
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = qf,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    const VkDeviceCreateInfo dev_info{
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queue_info,
    };
    VkDevice device = VK_NULL_HANDLE;
    result = vkCreateDevice(physical, &dev_info, nullptr, &device);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateDevice", result);
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, qf, 0, &queue);

    const VkShaderModule fs_vert = CreateModule(device, fs_vert_code);
    const VkShaderModule gb_frag = CreateModule(device, gb_frag_code);
    const VkShaderModule up_comp = CreateModule(device, up_comp_code);
    const VkShaderModule tm_frag = CreateModule(device, tm_frag_code);
    const VkShaderModule ui_vert = CreateModule(device, ui_vert_code);
    const VkShaderModule ui_frag = CreateModule(device, ui_frag_code);
    if (!fs_vert || !gb_frag || !up_comp || !tm_frag || !ui_vert || !ui_frag) {
        std::fprintf(stderr, "test_semantic_frame: failed creating shader modules\n");
        return 1;
    }

    const VkDescriptorSetLayout gb_set_layout = CreateSetLayout(device, {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    });
    const VkDescriptorSetLayout up_set_layout = CreateSetLayout(device, {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    });
    const VkDescriptorSetLayout tm_set_layout = CreateSetLayout(device, {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    });
    const VkDescriptorSetLayout ui_set_layout = CreateSetLayout(device, {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    });

    const VkPipelineLayout gb_pipe_layout = CreatePipelineLayout(device, gb_set_layout, 0, 0);
    const VkPipelineLayout up_pipe_layout =
        CreatePipelineLayout(device, up_set_layout, 32, VK_SHADER_STAGE_COMPUTE_BIT);
    const VkPipelineLayout tm_pipe_layout = CreatePipelineLayout(device, tm_set_layout, 0, 0);
    const VkPipelineLayout ui_pipe_layout = CreatePipelineLayout(device, ui_set_layout, 0, 0);

    const VkRenderPass gb_pass = CreateRenderPass(
        device,
        {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
         VK_FORMAT_R16G16B16A16_SFLOAT},
        VK_FORMAT_D32_SFLOAT);
    const VkRenderPass tm_pass =
        CreateRenderPass(device, {VK_FORMAT_B8G8R8A8_SRGB}, VK_FORMAT_UNDEFINED);
    const VkRenderPass ui_pass =
        CreateRenderPass(device, {VK_FORMAT_B8G8R8A8_UNORM}, VK_FORMAT_UNDEFINED);

    const VkPipeline gb_pipeline = CreateGraphics(
        device, gb_pipe_layout, gb_pass,
        {Stage(VK_SHADER_STAGE_VERTEX_BIT, fs_vert), Stage(VK_SHADER_STAGE_FRAGMENT_BIT, gb_frag)},
        3, 960, 540, true, false, false);
    const VkPipeline up_pipeline =
        CreateCompute(device, up_pipe_layout, Stage(VK_SHADER_STAGE_COMPUTE_BIT, up_comp));
    const VkPipeline tm_pipeline = CreateGraphics(
        device, tm_pipe_layout, tm_pass,
        {Stage(VK_SHADER_STAGE_VERTEX_BIT, fs_vert), Stage(VK_SHADER_STAGE_FRAGMENT_BIT, tm_frag)},
        1, 1920, 1080, false, false, false);
    const VkPipeline ui_pipeline = CreateGraphics(
        device, ui_pipe_layout, ui_pass,
        {Stage(VK_SHADER_STAGE_VERTEX_BIT, ui_vert), Stage(VK_SHADER_STAGE_FRAGMENT_BIT, ui_frag)},
        1, 1920, 1080, false, true, true);
    if (!gb_pipeline || !up_pipeline || !tm_pipeline || !ui_pipeline) {
        std::fprintf(stderr, "test_semantic_frame: failed creating pipelines\n");
        return 1;
    }

    TestImage tex2d = CreateImage(
        device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
        {4, 4, 1}, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, false);
    TestImage tex3d = CreateImage(
        device, physical, VK_IMAGE_TYPE_3D, VK_IMAGE_VIEW_TYPE_3D, VK_FORMAT_R16G16B16A16_SFLOAT,
        {4, 4, 4}, VK_IMAGE_USAGE_SAMPLED_BIT, false);
    TestImage storage_out = CreateImage(
        device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
        {1920, 1088, 1}, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, false);
    TestImage gb_images[3] = {
        CreateImage(device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                    VK_FORMAT_R16G16B16A16_SFLOAT, {960, 540, 1},
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, false),
        CreateImage(device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                    VK_FORMAT_R16G16B16A16_SFLOAT, {960, 540, 1},
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, false),
        CreateImage(device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                    VK_FORMAT_R16G16B16A16_SFLOAT, {960, 540, 1},
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, false),
    };
    TestImage gb_depth = CreateImage(
        device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT,
        {960, 540, 1}, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, true);
    TestImage tm_image = CreateImage(
        device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_B8G8R8A8_SRGB,
        {1920, 1080, 1}, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, false);
    TestImage ui_image = CreateImage(
        device, physical, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_B8G8R8A8_UNORM,
        {1920, 1080, 1}, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, false);

    const VkFramebuffer gb_fb = CreateFramebuffer(
        device, gb_pass, {gb_images[0].view, gb_images[1].view, gb_images[2].view, gb_depth.view},
        960, 540);
    const VkFramebuffer tm_fb = CreateFramebuffer(device, tm_pass, {tm_image.view}, 1920, 1080);
    const VkFramebuffer ui_fb = CreateFramebuffer(device, ui_pass, {ui_image.view}, 1920, 1080);

    const VkSamplerCreateInfo sampler_info{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    };
    VkSampler sampler = VK_NULL_HANDLE;
    vkCreateSampler(device, &sampler_info, nullptr, &sampler);

    struct UiVertex {
        float pos[2];
        float uv[2];
        float color[4];
    };
    const UiVertex ui_verts[4] = {
        {{-0.5f, -0.5f}, {0.0f, 0.0f}, {1.0f, 1.0f, 1.0f, 1.0f}},
        {{ 0.5f, -0.5f}, {1.0f, 0.0f}, {1.0f, 1.0f, 1.0f, 1.0f}},
        {{-0.5f,  0.5f}, {0.0f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}},
        {{ 0.5f,  0.5f}, {1.0f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}},
    };
    const uint16_t ui_indices[6] = {0, 1, 2, 2, 1, 3};
    TestBuffer vbuf = CreateBuffer(device, physical, sizeof(ui_verts),
                                   VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, ui_verts);
    TestBuffer ibuf = CreateBuffer(device, physical, sizeof(ui_indices),
                                   VK_BUFFER_USAGE_INDEX_BUFFER_BIT, ui_indices);

    const VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
    };
    const VkDescriptorPoolCreateInfo pool_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 4,
        .poolSizeCount = 2,
        .pPoolSizes = pool_sizes,
    };
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device, &pool_info, nullptr, &desc_pool);

    const VkDescriptorSetLayout layouts[4] = {gb_set_layout, up_set_layout, tm_set_layout,
                                              ui_set_layout};
    VkDescriptorSet sets[4]{};
    const VkDescriptorSetAllocateInfo set_alloc{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = desc_pool,
        .descriptorSetCount = 4,
        .pSetLayouts = layouts,
    };
    vkAllocateDescriptorSets(device, &set_alloc, sets);

    const VkDescriptorImageInfo img2d_info{sampler, tex2d.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo img3d_info{sampler, tex3d.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo stor_info{VK_NULL_HANDLE, storage_out.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkWriteDescriptorSet writes[9] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[0], 0, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img2d_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[1], 0, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img2d_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[1], 1, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img2d_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[1], 2, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img2d_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[1], 3, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img2d_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[1], 4, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &stor_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[2], 0, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img2d_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[2], 1, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img3d_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[3], 0, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &img2d_info, nullptr, nullptr},
    };
    vkUpdateDescriptorSets(device, 9, writes, 0, nullptr);

    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    const VkCommandPoolCreateInfo cp_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = qf,
    };
    vkCreateCommandPool(device, &cp_info, nullptr, &cmd_pool);
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    const VkCommandBufferAllocateInfo cb_alloc{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    vkAllocateCommandBuffers(device, &cb_alloc, &cmd);

    const VkCommandBufferBeginInfo begin_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    };
    vkBeginCommandBuffer(cmd, &begin_info);

    const VkImageMemoryBarrier init_barriers[3] = {
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0,
         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, tex2d.image,
         {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0,
         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, tex3d.image,
         {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0,
         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
         storage_out.image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 3, init_barriers);

    VkClearValue clears[4]{};
    clears[3].depthStencil = {1.0f, 0};

    // Pass 1: half-res HDR G-buffer (960x540).
    const VkRenderPassBeginInfo gb_begin{
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = gb_pass,
        .framebuffer = gb_fb,
        .renderArea = {{0, 0}, {960, 540}},
        .clearValueCount = 4,
        .pClearValues = clears,
    };
    vkCmdBeginRenderPass(cmd, &gb_begin, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gb_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gb_pipe_layout, 0, 1, &sets[0],
                            0, nullptr);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);

    // Compute Dispatch after pass 1: upscaler 960x540 -> 1920x1088.
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, up_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, up_pipe_layout, 0, 1, &sets[1],
                            0, nullptr);
    const float pc[8] = {0.25f, -0.25f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f};
    vkCmdPushConstants(cmd, up_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(cmd, 120, 68, 1);

    const VkImageMemoryBarrier comp_to_frag{
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, storage_out.image,
        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                         &comp_to_frag);

    // Pass 2: fullscreen HDR -> SDR 3D-LUT tonemap (1920x1080).
    const VkRenderPassBeginInfo tm_begin{
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = tm_pass,
        .framebuffer = tm_fb,
        .renderArea = {{0, 0}, {1920, 1080}},
        .clearValueCount = 1,
        .pClearValues = clears,
    };
    vkCmdBeginRenderPass(cmd, &tm_begin, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, tm_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, tm_pipe_layout, 0, 1, &sets[2],
                            0, nullptr);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);

    // Pass 3: final blended 2D UI quad batch (1920x1080, 8 indexed quads).
    const VkRenderPassBeginInfo ui_begin{
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = ui_pass,
        .framebuffer = ui_fb,
        .renderArea = {{0, 0}, {1920, 1080}},
        .clearValueCount = 1,
        .pClearValues = clears,
    };
    vkCmdBeginRenderPass(cmd, &ui_begin, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ui_pipe_layout, 0, 1, &sets[3],
                            0, nullptr);
    const VkDeviceSize vb_offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vbuf.buffer, &vb_offset);
    vkCmdBindIndexBuffer(cmd, ibuf.buffer, 0, VK_INDEX_TYPE_UINT16);
    for (int i = 0; i < 8; ++i) {
        vkCmdDrawIndexed(cmd, 6, 1, 0, 0, 0);
    }
    vkCmdEndRenderPass(cmd);
    vkEndCommandBuffer(cmd);

    const VkSubmitInfo submit{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
    };
    result = vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
    if (result != VK_SUCCESS) {
        return Fail("vkQueueSubmit", result);
    }
    vkQueueWaitIdle(queue);

    vkDestroyCommandPool(device, cmd_pool, nullptr);
    vkDestroyDescriptorPool(device, desc_pool, nullptr);
    DestroyBuffer(device, &ibuf);
    DestroyBuffer(device, &vbuf);
    vkDestroySampler(device, sampler, nullptr);
    vkDestroyFramebuffer(device, ui_fb, nullptr);
    vkDestroyFramebuffer(device, tm_fb, nullptr);
    vkDestroyFramebuffer(device, gb_fb, nullptr);
    DestroyImage(device, &ui_image);
    DestroyImage(device, &tm_image);
    DestroyImage(device, &gb_depth);
    for (TestImage& img : gb_images) {
        DestroyImage(device, &img);
    }
    DestroyImage(device, &storage_out);
    DestroyImage(device, &tex3d);
    DestroyImage(device, &tex2d);
    vkDestroyPipeline(device, ui_pipeline, nullptr);
    vkDestroyPipeline(device, tm_pipeline, nullptr);
    vkDestroyPipeline(device, up_pipeline, nullptr);
    vkDestroyPipeline(device, gb_pipeline, nullptr);
    vkDestroyRenderPass(device, ui_pass, nullptr);
    vkDestroyRenderPass(device, tm_pass, nullptr);
    vkDestroyRenderPass(device, gb_pass, nullptr);
    vkDestroyPipelineLayout(device, ui_pipe_layout, nullptr);
    vkDestroyPipelineLayout(device, tm_pipe_layout, nullptr);
    vkDestroyPipelineLayout(device, up_pipe_layout, nullptr);
    vkDestroyPipelineLayout(device, gb_pipe_layout, nullptr);
    vkDestroyDescriptorSetLayout(device, ui_set_layout, nullptr);
    vkDestroyDescriptorSetLayout(device, tm_set_layout, nullptr);
    vkDestroyDescriptorSetLayout(device, up_set_layout, nullptr);
    vkDestroyDescriptorSetLayout(device, gb_set_layout, nullptr);
    vkDestroyShaderModule(device, ui_frag, nullptr);
    vkDestroyShaderModule(device, ui_vert, nullptr);
    vkDestroyShaderModule(device, tm_frag, nullptr);
    vkDestroyShaderModule(device, up_comp, nullptr);
    vkDestroyShaderModule(device, gb_frag, nullptr);
    vkDestroyShaderModule(device, fs_vert, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}
