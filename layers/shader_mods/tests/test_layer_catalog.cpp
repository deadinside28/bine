// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// test_layer_catalog: a headless Vulkan client for VK_LAYER_BINE_shader_mods. It creates real
// render passes, shader modules, graphics pipelines (colour+depth, depth-only, 4x HDR, dynamic
// rendering) and a compute pipeline, so the layer's BINE_SHADER_CATALOG pipeline path runs outside
// a game. The shell wrapper compiles it and checks the resulting JSONL.
//
// argv: fullscreen.vert.spv depth.frag.spv gbuffer.frag.spv blur.comp.spv

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

namespace {

int Fail(const char* what, VkResult result) {
    std::fprintf(stderr, "test_layer_catalog: %s -> %d\n", what, static_cast<int>(result));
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
    if (vkCreateShaderModule(device, &info, nullptr, &module) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return module;
}

VkPipelineLayout CreateLayout(VkDevice device, uint32_t set_bindings, bool storage,
                              uint32_t push_bytes) {
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    if (set_bindings != 0) {
        bindings.push_back(VkDescriptorSetLayoutBinding{
            0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
            set_bindings > 1 ? VK_SHADER_STAGE_COMPUTE_BIT : VK_SHADER_STAGE_FRAGMENT_BIT, nullptr});
        if (storage) {
            bindings.push_back(VkDescriptorSetLayoutBinding{
                1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        }
    }
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    if (!bindings.empty()) {
        const VkDescriptorSetLayoutCreateInfo set_info{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .bindingCount = static_cast<uint32_t>(bindings.size()),
            .pBindings = bindings.data(),
        };
        if (vkCreateDescriptorSetLayout(device, &set_info, nullptr, &set_layout) != VK_SUCCESS) {
            return VK_NULL_HANDLE;
        }
    }
    const VkPushConstantRange push{
        VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes,
    };
    const VkPipelineLayoutCreateInfo layout_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = set_layout != VK_NULL_HANDLE ? 1u : 0u,
        .pSetLayouts = set_layout != VK_NULL_HANDLE ? &set_layout : nullptr,
        .pushConstantRangeCount = push_bytes != 0 ? 1u : 0u,
        .pPushConstantRanges = push_bytes != 0 ? &push : nullptr,
    };
    VkPipelineLayout layout = VK_NULL_HANDLE;
    const VkResult result = vkCreatePipelineLayout(device, &layout_info, nullptr, &layout);
    if (set_layout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
    }
    return result == VK_SUCCESS ? layout : VK_NULL_HANDLE;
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

VkPipeline CreateGraphics(VkDevice device, VkPipelineLayout layout, VkRenderPass render_pass,
                          std::vector<VkPipelineShaderStageCreateInfo> stages,
                          uint32_t color_count, bool depth, bool blend, bool dynamic,
                          const std::vector<VkFormat>& color_formats) {
    const VkPipelineVertexInputStateCreateInfo vertex_input{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    const VkPipelineInputAssemblyStateCreateInfo input_assembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    const VkViewport viewport{0.0f, 0.0f, 16.0f, 16.0f, 0.0f, 1.0f};
    const VkRect2D scissor{{0, 0}, {16, 16}};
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
    for (auto& blend_state : blends) {
        blend_state.blendEnable = blend ? VK_TRUE : VK_FALSE;
        blend_state.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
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
        .depthBoundsTestEnable = VK_FALSE,
        .stencilTestEnable = VK_FALSE,
    };
    VkPipelineRenderingCreateInfo rendering{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .pNext = nullptr,
        .viewMask = 0,
        .colorAttachmentCount = static_cast<uint32_t>(color_formats.size()),
        .pColorAttachmentFormats = color_formats.data(),
        .depthAttachmentFormat = depth ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_UNDEFINED,
        .stencilAttachmentFormat = VK_FORMAT_UNDEFINED,
    };
    const VkGraphicsPipelineCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = dynamic ? &rendering : nullptr,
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
        .renderPass = dynamic ? VK_NULL_HANDLE : render_pass,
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

VkPipelineShaderStageCreateInfo Stage(VkShaderStageFlagBits stage, VkShaderModule module) {
    return VkPipelineShaderStageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = stage,
        .module = module,
        .pName = "main",
    };
}

struct TestImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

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

TestImage CreateImage(VkDevice device, VkPhysicalDevice physical, VkFormat format,
                      uint32_t width, uint32_t height, VkImageUsageFlags usage, bool depth) {
    TestImage result;
    const VkImageCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = {width, height, 1},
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
    uint32_t type = MemoryType(physical, requirements.memoryTypeBits,
                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type == UINT32_MAX) {
        type = MemoryType(physical, requirements.memoryTypeBits, 0);
    }
    const VkMemoryAllocateInfo allocation{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = nullptr,
        .allocationSize = requirements.size,
        .memoryTypeIndex = type,
    };
    if (vkAllocateMemory(device, &allocation, nullptr, &result.memory) != VK_SUCCESS ||
        vkBindImageMemory(device, result.image, result.memory, 0) != VK_SUCCESS) {
        return TestImage{};
    }
    const VkImageViewCreateInfo view_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .image = result.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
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

} // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: %s fullscreen.vert.spv depth.frag.spv gbuffer.frag.spv "
                             "blur.comp.spv flat.frag.spv\n",
                     argv[0]);
        return 2;
    }
    const std::vector<uint32_t> vertex_code = ReadSpirv(argv[1]);
    const std::vector<uint32_t> depth_code = ReadSpirv(argv[2]);
    const std::vector<uint32_t> gbuffer_code = ReadSpirv(argv[3]);
    const std::vector<uint32_t> compute_code = ReadSpirv(argv[4]);
    const std::vector<uint32_t> flat_code = ReadSpirv(argv[5]);
    if (vertex_code.empty() || depth_code.empty() || gbuffer_code.empty() ||
        compute_code.empty() || flat_code.empty()) {
        std::fprintf(stderr, "test_layer_catalog: cannot read SPIR-V inputs\n");
        return 2;
    }

    const VkApplicationInfo application{
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion = VK_API_VERSION_1_3,
    };
    const char* layers[] = {"VK_LAYER_BINE_shader_mods"};
    const VkInstanceCreateInfo instance_info{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &application,
        .enabledLayerCount = 1,
        .ppEnabledLayerNames = layers,
    };
    VkInstance instance = VK_NULL_HANDLE;
    VkResult result = vkCreateInstance(&instance_info, nullptr, &instance);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateInstance (is VK_LAYER_PATH set?)", result);
    }

    uint32_t physical_count = 0;
    result = vkEnumeratePhysicalDevices(instance, &physical_count, nullptr);
    if (result != VK_SUCCESS || physical_count == 0) {
        return Fail("vkEnumeratePhysicalDevices", result);
    }
    std::vector<VkPhysicalDevice> physical(physical_count);
    vkEnumeratePhysicalDevices(instance, &physical_count, physical.data());

    VkPhysicalDeviceDynamicRenderingFeatures dynamic_features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES,
        .dynamicRendering = VK_FALSE,
    };
    VkPhysicalDeviceFeatures2 features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &dynamic_features,
    };
    vkGetPhysicalDeviceFeatures2(physical[0], &features);
    dynamic_features.pNext = nullptr;
    uint32_t queue_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical[0], &queue_count, nullptr);
    std::vector<VkQueueFamilyProperties> queue_families(queue_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical[0], &queue_count, queue_families.data());
    uint32_t queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < queue_count; ++i) {
        if ((queue_families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0) {
            queue_family = i;
            break;
        }
    }
    if (queue_family == UINT32_MAX) {
        return Fail("no graphics queue family", VK_ERROR_INITIALIZATION_FAILED);
    }
    const float priority = 1.0f;
    const VkDeviceQueueCreateInfo queue_info{
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .queueFamilyIndex = queue_family,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };
    const VkDeviceCreateInfo device_info{
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &dynamic_features,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queue_info,
        .enabledLayerCount = 0,
        .ppEnabledLayerNames = nullptr,
        .enabledExtensionCount = 0,
        .ppEnabledExtensionNames = nullptr,
        .pEnabledFeatures = nullptr,
    };
    VkDevice device = VK_NULL_HANDLE;
    result = vkCreateDevice(physical[0], &device_info, nullptr, &device);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateDevice", result);
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, queue_family, 0, &queue);

    const VkShaderModule vertex = CreateModule(device, vertex_code);
    const VkShaderModule depth_fragment = CreateModule(device, depth_code);
    const VkShaderModule gbuffer_fragment = CreateModule(device, gbuffer_code);
    const VkShaderModule compute_shader = CreateModule(device, compute_code);
    const VkShaderModule flat_fragment = CreateModule(device, flat_code);
    if (vertex == VK_NULL_HANDLE || depth_fragment == VK_NULL_HANDLE ||
        gbuffer_fragment == VK_NULL_HANDLE || compute_shader == VK_NULL_HANDLE ||
        flat_fragment == VK_NULL_HANDLE) {
        std::fprintf(stderr, "test_layer_catalog: cannot create shader modules\n");
        return 1;
    }

    const VkPipelineLayout empty_layout = CreateLayout(device, 0, false, 0);
    const VkPipelineLayout gbuffer_layout = CreateLayout(device, 1, false, 0);
    const VkPipelineLayout compute_layout = CreateLayout(device, 2, true, 0);
    const VkRenderPass color_depth =
        CreateRenderPass(device, {VK_FORMAT_R8G8B8A8_UNORM}, VK_FORMAT_D32_SFLOAT);
    const VkRenderPass shadow = CreateRenderPass(device, {}, VK_FORMAT_D32_SFLOAT);
    const VkRenderPass hdr = CreateRenderPass(
        device, {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
                 VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT},
        VK_FORMAT_UNDEFINED);
    const VkRenderPass ui = CreateRenderPass(device, {VK_FORMAT_R8G8B8A8_UNORM},
                                             VK_FORMAT_UNDEFINED);
    const VkRenderPass gbuffer3 = CreateRenderPass(
        device, {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
                 VK_FORMAT_R16G16B16A16_SFLOAT},
        VK_FORMAT_UNDEFINED);
    const VkRenderPass final_hdr = CreateRenderPass(device, {VK_FORMAT_R16G16B16A16_SFLOAT},
                                                    VK_FORMAT_UNDEFINED);
    if (empty_layout == VK_NULL_HANDLE || gbuffer_layout == VK_NULL_HANDLE ||
        compute_layout == VK_NULL_HANDLE || color_depth == VK_NULL_HANDLE ||
        shadow == VK_NULL_HANDLE || hdr == VK_NULL_HANDLE || ui == VK_NULL_HANDLE ||
        gbuffer3 == VK_NULL_HANDLE || final_hdr == VK_NULL_HANDLE) {
        std::fprintf(stderr, "test_layer_catalog: cannot create layouts or render passes\n");
        return 1;
    }

    const std::vector<VkPipelineShaderStageCreateInfo> depth_stages{
        Stage(VK_SHADER_STAGE_VERTEX_BIT, vertex),
        Stage(VK_SHADER_STAGE_FRAGMENT_BIT, depth_fragment),
    };
    const std::vector<VkPipelineShaderStageCreateInfo> gbuffer_stages{
        Stage(VK_SHADER_STAGE_VERTEX_BIT, vertex),
        Stage(VK_SHADER_STAGE_FRAGMENT_BIT, gbuffer_fragment),
    };
    const std::vector<VkPipelineShaderStageCreateInfo> ui_stages{
        Stage(VK_SHADER_STAGE_VERTEX_BIT, vertex),
        Stage(VK_SHADER_STAGE_FRAGMENT_BIT, flat_fragment),
    };
    const VkPipeline depth_pipeline = CreateGraphics(
        device, empty_layout, color_depth, depth_stages, 1, true, false, false, {});
    const VkPipeline shadow_pipeline = CreateGraphics(
        device, empty_layout, shadow, depth_stages, 0, true, false, false, {});
    const VkPipeline hdr_pipeline = CreateGraphics(
        device, gbuffer_layout, hdr, gbuffer_stages, 4, false, false, false,
        {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
         VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT});
    const VkPipeline dynamic_pipeline =
        dynamic_features.dynamicRendering == VK_TRUE
            ? CreateGraphics(device, gbuffer_layout, VK_NULL_HANDLE, gbuffer_stages, 4, false,
                             false, true,
                             {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
                              VK_FORMAT_R16G16B16A16_SFLOAT,
                              VK_FORMAT_R16G16B16A16_SFLOAT})
            : VK_NULL_HANDLE;
    const VkPipeline ui_pipeline =
        CreateGraphics(device, empty_layout, ui, ui_stages, 1, false, true, false, {});
    const VkPipeline gbuffer3_pipeline = CreateGraphics(
        device, empty_layout, gbuffer3, depth_stages, 3, false, false, false,
        {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
         VK_FORMAT_R16G16B16A16_SFLOAT});
    const VkPipeline final_pipeline =
        CreateGraphics(device, empty_layout, final_hdr, ui_stages, 1, false, false, false,
                       {VK_FORMAT_R16G16B16A16_SFLOAT});
    const VkPipeline dynamic_final_pipeline =
        dynamic_features.dynamicRendering == VK_TRUE
            ? CreateGraphics(device, empty_layout, VK_NULL_HANDLE, ui_stages, 1, false, false,
                             true, {VK_FORMAT_R16G16B16A16_SFLOAT})
            : VK_NULL_HANDLE;
    const VkPipeline dynamic_depth_pipeline =
        dynamic_features.dynamicRendering == VK_TRUE
            ? CreateGraphics(device, empty_layout, VK_NULL_HANDLE, depth_stages, 0, true, false,
                             true, {})
            : VK_NULL_HANDLE;
    const VkPipeline compute_pipeline = CreateCompute(
        device, compute_layout, Stage(VK_SHADER_STAGE_COMPUTE_BIT, compute_shader));
    if (depth_pipeline == VK_NULL_HANDLE || shadow_pipeline == VK_NULL_HANDLE ||
        hdr_pipeline == VK_NULL_HANDLE || ui_pipeline == VK_NULL_HANDLE ||
        gbuffer3_pipeline == VK_NULL_HANDLE || final_pipeline == VK_NULL_HANDLE ||
        dynamic_final_pipeline == VK_NULL_HANDLE || dynamic_depth_pipeline == VK_NULL_HANDLE ||
        compute_pipeline == VK_NULL_HANDLE) {
        std::fprintf(stderr, "test_layer_catalog: cannot create pipelines\n");
        return 1;
    }

    // BINE_SHADER_FRAMES: one submitted command buffer with four passes (D32 shadow, 3xRGBA16F
    // G-buffer, depth-only dynamic shadow, full-screen HDR "swapchain") and a dispatch. The
    // shell wrapper sets
    // BINE_SHADER_FRAMES=1:1 and BINE_SHADER_FRAMES_SWAPCHAIN=last (no window/swapchain here).
    TestImage shadow_image = CreateImage(device, physical[0], VK_FORMAT_D32_SFLOAT, 1024, 1024,
                                         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, true);
    TestImage gbuffer_images[3] = {
        CreateImage(device, physical[0], VK_FORMAT_R16G16B16A16_SFLOAT, 960, 540,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, false),
        CreateImage(device, physical[0], VK_FORMAT_R16G16B16A16_SFLOAT, 960, 540,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, false),
        CreateImage(device, physical[0], VK_FORMAT_R16G16B16A16_SFLOAT, 960, 540,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, false),
    };
    TestImage final_image = CreateImage(device, physical[0], VK_FORMAT_R16G16B16A16_SFLOAT, 1920,
                                        1080, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, false);
    if (shadow_image.image == VK_NULL_HANDLE || gbuffer_images[0].image == VK_NULL_HANDLE ||
        gbuffer_images[1].image == VK_NULL_HANDLE || gbuffer_images[2].image == VK_NULL_HANDLE ||
        final_image.image == VK_NULL_HANDLE) {
        std::fprintf(stderr, "test_layer_catalog: cannot create frame images\n");
        return 1;
    }
    const VkFramebuffer shadow_framebuffer =
        CreateFramebuffer(device, shadow, {shadow_image.view}, 1024, 1024);
    const VkFramebuffer gbuffer_framebuffer =
        CreateFramebuffer(device, gbuffer3,
                          {gbuffer_images[0].view, gbuffer_images[1].view,
                           gbuffer_images[2].view},
                          960, 540);
    const VkFramebuffer final_framebuffer =
        CreateFramebuffer(device, final_hdr, {final_image.view}, 1920, 1080);
    VkCommandPool command_pool = VK_NULL_HANDLE;
    const VkCommandPoolCreateInfo pool_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = queue_family,
    };
    const bool pool_ok =
        vkCreateCommandPool(device, &pool_info, nullptr, &command_pool) == VK_SUCCESS;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    const VkCommandBufferAllocateInfo allocate_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .pNext = nullptr,
        .commandPool = command_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    const bool buffers_ok =
        shadow_framebuffer != VK_NULL_HANDLE && gbuffer_framebuffer != VK_NULL_HANDLE &&
        final_framebuffer != VK_NULL_HANDLE && pool_ok &&
        vkAllocateCommandBuffers(device, &allocate_info, &command_buffer) == VK_SUCCESS;
    if (buffers_ok) {
        const VkCommandBufferBeginInfo begin_info{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .pNext = nullptr,
            .flags = 0,
            .pInheritanceInfo = nullptr,
        };
        vkBeginCommandBuffer(command_buffer, &begin_info);
        VkClearValue clears[4]{};
        for (VkClearValue& clear : clears) {
            clear.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
            clear.depthStencil = {1.0f, 0};
        }
        const auto begin_pass = [&](VkRenderPass pass, VkFramebuffer framebuffer, uint32_t width,
                                    uint32_t height) {
            const VkRenderPassBeginInfo pass_info{
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .pNext = nullptr,
                .renderPass = pass,
                .framebuffer = framebuffer,
                .renderArea = {{0, 0}, {width, height}},
                .clearValueCount = 4,
                .pClearValues = clears,
            };
            vkCmdBeginRenderPass(command_buffer, &pass_info, VK_SUBPASS_CONTENTS_INLINE);
        };
        begin_pass(shadow, shadow_framebuffer, 1024, 1024);
        vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
        vkCmdDraw(command_buffer, 3, 1, 0, 0);
        // A compute bind point is separate: this draw still uses shadow_pipeline, and the layer
        // must not attribute it to the compute pipeline.
        vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, compute_pipeline);
        vkCmdDraw(command_buffer, 3, 1, 0, 0);
        vkCmdEndRenderPass(command_buffer);

        begin_pass(gbuffer3, gbuffer_framebuffer, 960, 540);
        vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, gbuffer3_pipeline);
        vkCmdDraw(command_buffer, 6, 1, 0, 0);
        vkCmdEndRenderPass(command_buffer);

        // A depth-only dynamic pass after a colour pass: the four-target pipeline is still bound
        // from before, but it is not a target of this pass; the formats must come from the depth
        // pipeline bound inside.
        const VkImageMemoryBarrier depth_barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = shadow_image.image,
            .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
        };
        vkCmdPipelineBarrier(command_buffer,
                             VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                 VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                             VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                 VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &depth_barrier);
        vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, dynamic_pipeline);
        const VkRenderingAttachmentInfo depth_attachment{
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .pNext = nullptr,
            .imageView = shadow_image.view,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .resolveMode = VK_RESOLVE_MODE_NONE,
            .resolveImageView = VK_NULL_HANDLE,
            .resolveImageLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = {.depthStencil = {1.0f, 0}},
        };
        const VkRenderingInfo depth_rendering{
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .pNext = nullptr,
            .flags = 0,
            .renderArea = {{0, 0}, {1024, 1024}},
            .layerCount = 1,
            .viewMask = 0,
            .colorAttachmentCount = 0,
            .pColorAttachments = nullptr,
            .pDepthAttachment = &depth_attachment,
            .pStencilAttachment = nullptr,
        };
        vkCmdBeginRendering(command_buffer, &depth_rendering);
        vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          dynamic_depth_pipeline);
        vkCmdDraw(command_buffer, 3, 1, 0, 0);
        vkCmdEndRendering(command_buffer);

        vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, compute_pipeline);
        vkCmdDispatch(command_buffer, 120, 68, 1);

        // Bind before BeginRendering is legal, but this is still the four-target pipeline from
        // the G-buffer: the formats prefilled at BeginRendering must be replaced when the real
        // one-target pipeline is bound inside the pass.
        vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, dynamic_pipeline);
        const VkImageMemoryBarrier final_barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = final_image.image,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &final_barrier);
        const VkRenderingAttachmentInfo attachment{
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .pNext = nullptr,
            .imageView = final_image.view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .resolveMode = VK_RESOLVE_MODE_NONE,
            .resolveImageView = VK_NULL_HANDLE,
            .resolveImageLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = clears[0],
        };
        const VkRenderingInfo rendering{
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .pNext = nullptr,
            .flags = 0,
            .renderArea = {{0, 0}, {1920, 1080}},
            .layerCount = 1,
            .viewMask = 0,
            .colorAttachmentCount = 1,
            .pColorAttachments = &attachment,
            .pDepthAttachment = nullptr,
            .pStencilAttachment = nullptr,
        };
        vkCmdBeginRendering(command_buffer, &rendering);
        vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          dynamic_final_pipeline);
        vkCmdDraw(command_buffer, 3, 1, 0, 0);
        vkCmdEndRendering(command_buffer);
        vkEndCommandBuffer(command_buffer);

        const VkSubmitInfo submit{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = nullptr,
            .waitSemaphoreCount = 0,
            .pWaitSemaphores = nullptr,
            .pWaitDstStageMask = nullptr,
            .commandBufferCount = 1,
            .pCommandBuffers = &command_buffer,
            .signalSemaphoreCount = 0,
            .pSignalSemaphores = nullptr,
        };
        result = vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
        if (result == VK_SUCCESS) {
            vkQueueWaitIdle(queue);
        }
    }
    if (!buffers_ok || result != VK_SUCCESS) {
        std::fprintf(stderr, "test_layer_catalog: cannot record or submit the command buffer\n");
        return 1;
    }

    vkDestroyCommandPool(device, command_pool, nullptr);
    vkDestroyFramebuffer(device, final_framebuffer, nullptr);
    vkDestroyFramebuffer(device, gbuffer_framebuffer, nullptr);
    vkDestroyFramebuffer(device, shadow_framebuffer, nullptr);
    DestroyImage(device, &final_image);
    for (TestImage& image : gbuffer_images) {
        DestroyImage(device, &image);
    }
    DestroyImage(device, &shadow_image);

    if (dynamic_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, dynamic_pipeline, nullptr);
    }
    vkDestroyPipeline(device, final_pipeline, nullptr);
    vkDestroyPipeline(device, dynamic_depth_pipeline, nullptr);
    vkDestroyPipeline(device, dynamic_final_pipeline, nullptr);
    vkDestroyPipeline(device, gbuffer3_pipeline, nullptr);
    vkDestroyPipeline(device, ui_pipeline, nullptr);
    vkDestroyPipeline(device, compute_pipeline, nullptr);
    vkDestroyPipeline(device, hdr_pipeline, nullptr);
    vkDestroyPipeline(device, shadow_pipeline, nullptr);
    vkDestroyPipeline(device, depth_pipeline, nullptr);
    vkDestroyRenderPass(device, final_hdr, nullptr);
    vkDestroyRenderPass(device, gbuffer3, nullptr);
    vkDestroyRenderPass(device, ui, nullptr);
    vkDestroyRenderPass(device, hdr, nullptr);
    vkDestroyRenderPass(device, shadow, nullptr);
    vkDestroyRenderPass(device, color_depth, nullptr);
    vkDestroyPipelineLayout(device, compute_layout, nullptr);
    vkDestroyPipelineLayout(device, gbuffer_layout, nullptr);
    vkDestroyPipelineLayout(device, empty_layout, nullptr);
    vkDestroyShaderModule(device, flat_fragment, nullptr);
    vkDestroyShaderModule(device, compute_shader, nullptr);
    vkDestroyShaderModule(device, gbuffer_fragment, nullptr);
    vkDestroyShaderModule(device, depth_fragment, nullptr);
    vkDestroyShaderModule(device, vertex, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    std::printf("test_layer_catalog: pipelines created\n");
    return 0;
}
