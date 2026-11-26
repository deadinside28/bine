// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MIT
//
// test_overlay_e2e: headless E2E for the Insert menu through the real Vulkan loader and
// VK_LAYER_KHRONOS_validation.
//
// The client never renders with a pipeline: it copies a high-contrast CPU pattern into each
// swapchain image and presents. That isolates the layer's own present pass:
//   1. menu closed, sharpness 0: every pixel of the presented image equals the pattern (the layer
//      is a strict no-op outside the menu);
//   2. `open` through the control file: the panel is drawn, pixels outside the 16-pixel margin are
//      untouched;
//   3. `preset=quality` / `preset=performance`: overlay.status reports render_scale 0.67 / 0.50;
//   4. menu closed + `sharpness=1.00`: the presented image changes on the checkerboard edges.
// The shell wrapper checks 0 VUID in stdout/stderr and the layer log.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>
#include <vulkan/vulkan.h>

namespace {

constexpr uint32_t kWidth = 320;
constexpr uint32_t kHeight = 180;
constexpr uint32_t kMargin = 16; // overlay_ui's margin at 320x180 (scale 1)

int Fail(const char* what, VkResult result) {
    std::fprintf(stderr, "test_overlay_e2e: %s -> %d\n", what, static_cast<int>(result));
    return 1;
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

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

Buffer CreateBuffer(VkDevice device, VkPhysicalDevice physical, VkDeviceSize size,
                    VkBufferUsageFlags usage, VkMemoryPropertyFlags properties) {
    Buffer result;
    result.size = size;
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &info, nullptr, &result.buffer) != VK_SUCCESS) {
        return Buffer{};
    }
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device, result.buffer, &requirements);
    const uint32_t type = MemoryType(physical, requirements.memoryTypeBits, properties);
    if (type == UINT32_MAX) {
        return Buffer{};
    }
    VkMemoryAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = type;
    if (vkAllocateMemory(device, &allocate, nullptr, &result.memory) != VK_SUCCESS ||
        vkBindBufferMemory(device, result.buffer, result.memory, 0) != VK_SUCCESS) {
        return Buffer{};
    }
    if ((properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) {
        if (vkMapMemory(device, result.memory, 0, size, 0, &result.mapped) != VK_SUCCESS) {
            return Buffer{};
        }
    }
    return result;
}

void DestroyBuffer(VkDevice device, Buffer* buffer) {
    if (buffer->mapped != nullptr) {
        vkUnmapMemory(device, buffer->memory);
        buffer->mapped = nullptr;
    }
    if (buffer->buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(device, buffer->buffer, nullptr);
    }
    if (buffer->memory != VK_NULL_HANDLE) {
        vkFreeMemory(device, buffer->memory, nullptr);
    }
    *buffer = Buffer{};
}

void WriteControl(const std::string& path, const std::string& command) {
    std::ofstream file{path, std::ios::trunc};
    file << command << '\n';
}

std::string ReadText(const std::string& path) {
    std::ifstream file{path};
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

void Barrier(VkCommandBuffer command, VkImage image, VkImageLayout old_layout,
             VkImageLayout new_layout, VkAccessFlags source, VkAccessFlags destination,
             VkPipelineStageFlags source_stage, VkPipelineStageFlags destination_stage) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = source;
    barrier.dstAccessMask = destination;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(command, source_stage, destination_stage, 0, 0, nullptr, 0, nullptr, 1,
                         &barrier);
}

std::vector<uint8_t> MakePattern() {
    std::vector<uint8_t> pattern(static_cast<size_t>(kWidth) * kHeight * 4);
    const auto clamp_byte = [](double value) {
        return static_cast<uint8_t>(value < 0.0 ? 0.0 : (value > 255.0 ? 255.0 : value));
    };
    for (uint32_t y = 0; y < kHeight; ++y) {
        for (uint32_t x = 0; x < kWidth; ++x) {
            const bool white = ((x / 8) ^ (y / 8)) & 1;
            uint8_t* pixel = &pattern[(static_cast<size_t>(y) * kWidth + x) * 4];
            // Sinusoids give the RCAS-like 5-tap pass real low-amplitude detail: saturated
            // checkerboard edges alone clamp back to 0/255 and would not change any pixel.
            const double sx = std::sin(static_cast<double>(x) * 0.11) * 90.0;
            const double sy = std::sin(static_cast<double>(y) * 0.13) * 90.0;
            pixel[0] = clamp_byte(128.0 + sx);           // B
            pixel[1] = clamp_byte(128.0 + sy);           // G
            pixel[2] = clamp_byte(white ? 128.0 + (sx + sy) * 0.5 : 0.0); // R
            pixel[3] = 255;
        }
    }
    return pattern;
}

struct Context {
    VkInstance instance = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_B8G8R8A8_UNORM;
    std::vector<VkImage> images;
    std::vector<VkImageLayout> layouts;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkSemaphore acquire = VK_NULL_HANDLE;
    VkSemaphore render = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    Buffer pattern;
    Buffer readback;
};

int CreateContext(Context* ctx) {
    const VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr,
                                     "bine-overlay-e2e", 1, nullptr, 0, VK_API_VERSION_1_3};
    const char* extensions[] = {VK_KHR_SURFACE_EXTENSION_NAME, "VK_EXT_headless_surface"};
    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app_info;
    instance_info.enabledExtensionCount = 2;
    instance_info.ppEnabledExtensionNames = extensions;
    const char* layers[] = {"VK_LAYER_KHRONOS_validation"};
    if (const char* enabled = std::getenv("BINE_ENABLE_VALIDATION");
        enabled != nullptr && std::strcmp(enabled, "1") == 0) {
        instance_info.enabledLayerCount = 1;
        instance_info.ppEnabledLayerNames = layers;
    }
    VkResult result = vkCreateInstance(&instance_info, nullptr, &ctx->instance);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateInstance", result);
    }
    auto create_headless = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(
        vkGetInstanceProcAddr(ctx->instance, "vkCreateHeadlessSurfaceEXT"));
    if (create_headless == nullptr) {
        return Fail("vkCreateHeadlessSurfaceEXT missing", VK_ERROR_EXTENSION_NOT_PRESENT);
    }
    VkHeadlessSurfaceCreateInfoEXT surface_info{};
    surface_info.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;
    result = create_headless(ctx->instance, &surface_info, nullptr, &ctx->surface);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateHeadlessSurfaceEXT", result);
    }

    uint32_t physical_count = 0;
    vkEnumeratePhysicalDevices(ctx->instance, &physical_count, nullptr);
    std::vector<VkPhysicalDevice> physicals(physical_count);
    vkEnumeratePhysicalDevices(ctx->instance, &physical_count, physicals.data());
    if (physicals.empty()) {
        return Fail("no physical device", VK_ERROR_INITIALIZATION_FAILED);
    }
    ctx->physical = physicals[0];
    for (VkPhysicalDevice candidate : physicals) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(candidate, &properties);
        if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            ctx->physical = candidate;
            break;
        }
    }

    uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->physical, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->physical, &family_count, families.data());
    ctx->family = UINT32_MAX;
    for (uint32_t i = 0; i < family_count; ++i) {
        VkBool32 present = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(ctx->physical, i, ctx->surface, &present);
        if ((families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0 && present == VK_TRUE) {
            ctx->family = i;
            break;
        }
    }
    if (ctx->family == UINT32_MAX) {
        return Fail("no graphics+present queue family", VK_ERROR_INITIALIZATION_FAILED);
    }
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = ctx->family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    const char* device_extensions[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    device_info.enabledExtensionCount = 1;
    device_info.ppEnabledExtensionNames = device_extensions;
    result = vkCreateDevice(ctx->physical, &device_info, nullptr, &ctx->device);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateDevice", result);
    }
    vkGetDeviceQueue(ctx->device, ctx->family, 0, &ctx->queue);

    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx->physical, ctx->surface, &caps);
    VkSwapchainCreateInfoKHR swapchain_info{};
    swapchain_info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    swapchain_info.surface = ctx->surface;
    swapchain_info.minImageCount =
        caps.minImageCount > 2 ? caps.minImageCount : 2;
    if (caps.maxImageCount != 0 && swapchain_info.minImageCount > caps.maxImageCount) {
        swapchain_info.minImageCount = caps.maxImageCount;
    }
    swapchain_info.imageFormat = ctx->format;
    swapchain_info.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    swapchain_info.imageExtent = {kWidth, kHeight};
    swapchain_info.imageArrayLayers = 1;
    swapchain_info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    swapchain_info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    swapchain_info.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    swapchain_info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    swapchain_info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    swapchain_info.clipped = VK_TRUE;
    result = vkCreateSwapchainKHR(ctx->device, &swapchain_info, nullptr, &ctx->swapchain);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateSwapchainKHR", result);
    }
    uint32_t image_count = 0;
    vkGetSwapchainImagesKHR(ctx->device, ctx->swapchain, &image_count, nullptr);
    ctx->images.resize(image_count);
    vkGetSwapchainImagesKHR(ctx->device, ctx->swapchain, &image_count, ctx->images.data());
    ctx->layouts.assign(image_count, VK_IMAGE_LAYOUT_UNDEFINED);

    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = ctx->family;
    result = vkCreateCommandPool(ctx->device, &pool_info, nullptr, &ctx->pool);
    if (result != VK_SUCCESS) {
        return Fail("vkCreateCommandPool", result);
    }
    VkCommandBufferAllocateInfo command_info{};
    command_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    command_info.commandPool = ctx->pool;
    command_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_info.commandBufferCount = 1;
    result = vkAllocateCommandBuffers(ctx->device, &command_info, &ctx->command);
    if (result != VK_SUCCESS) {
        return Fail("vkAllocateCommandBuffers", result);
    }
    VkSemaphoreCreateInfo semaphore_info{};
    semaphore_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vkCreateSemaphore(ctx->device, &semaphore_info, nullptr, &ctx->acquire);
    vkCreateSemaphore(ctx->device, &semaphore_info, nullptr, &ctx->render);
    vkCreateFence(ctx->device, &fence_info, nullptr, &ctx->fence);

    ctx->pattern = CreateBuffer(ctx->device, ctx->physical,
                                static_cast<VkDeviceSize>(kWidth) * kHeight * 4,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    ctx->readback = CreateBuffer(ctx->device, ctx->physical,
                                 static_cast<VkDeviceSize>(kWidth) * kHeight * 4,
                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (ctx->pattern.mapped == nullptr || ctx->readback.mapped == nullptr) {
        return Fail("buffer allocation", VK_ERROR_OUT_OF_DEVICE_MEMORY);
    }
    const std::vector<uint8_t> pattern = MakePattern();
    std::memcpy(ctx->pattern.mapped, pattern.data(), pattern.size());
    return 0;
}

int RecordCopy(Context* ctx, uint32_t index, bool to_image) {
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkResetCommandBuffer(ctx->command, 0);
    VkResult result = vkBeginCommandBuffer(ctx->command, &begin);
    if (result != VK_SUCCESS) {
        return Fail("vkBeginCommandBuffer", result);
    }
    VkImageLayout old_layout = ctx->layouts[index];
    if (old_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        // First use: drop the contents.
    }
    const VkImage image = ctx->images[index];
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kWidth, kHeight, 1};
    if (to_image) {
        Barrier(ctx->command, image, old_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT);
        vkCmdCopyBufferToImage(ctx->command, ctx->pattern.buffer, image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        Barrier(ctx->command, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_ACCESS_TRANSFER_WRITE_BIT, 0,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        ctx->layouts[index] = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    } else {
        Barrier(ctx->command, image, old_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 0,
                VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT);
        vkCmdCopyImageToBuffer(ctx->command, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               ctx->readback.buffer, 1, &region);
        Barrier(ctx->command, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_ACCESS_TRANSFER_READ_BIT, 0,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    }
    result = vkEndCommandBuffer(ctx->command);
    return result == VK_SUCCESS ? 0 : Fail("vkEndCommandBuffer", result);
}

int SubmitAndPresent(Context* ctx, uint32_t index) {
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &ctx->acquire;
    submit.pWaitDstStageMask = &wait_stage;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &ctx->command;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &ctx->render;
    VkResult result = vkQueueSubmit(ctx->queue, 1, &submit, ctx->fence);
    if (result != VK_SUCCESS) {
        return Fail("vkQueueSubmit", result);
    }
    VkPresentInfoKHR present{};
    present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &ctx->render;
    present.swapchainCount = 1;
    present.pSwapchains = &ctx->swapchain;
    present.pImageIndices = &index;
    result = vkQueuePresentKHR(ctx->queue, &present);
    if (result != VK_SUCCESS) {
        return Fail("vkQueuePresentKHR", result);
    }
    vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX);
    vkResetFences(ctx->device, 1, &ctx->fence);
    // Present has no fence; draining the queue makes the acquire/render semaphores reusable and
    // guarantees the layer's own submission is complete before the next acquire.
    vkQueueWaitIdle(ctx->queue);
    return 0;
}

int PresentFrame(Context* ctx, uint32_t* out_index = nullptr) {
    uint32_t index = 0;
    VkResult result =
        vkAcquireNextImageKHR(ctx->device, ctx->swapchain, UINT64_MAX, ctx->acquire,
                              VK_NULL_HANDLE, &index);
    if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
        return Fail("vkAcquireNextImageKHR", result);
    }
    if (out_index != nullptr) {
        *out_index = index;
    }
    if (RecordCopy(ctx, index, true) != 0) {
        return 1;
    }
    return SubmitAndPresent(ctx, index);
}

int ReadFrame(Context* ctx, std::vector<uint8_t>* pixels) {
    uint32_t index = 0;
    VkResult result =
        vkAcquireNextImageKHR(ctx->device, ctx->swapchain, UINT64_MAX, ctx->acquire,
                              VK_NULL_HANDLE, &index);
    if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
        return Fail("readback vkAcquireNextImageKHR", result);
    }
    if (RecordCopy(ctx, index, false) != 0) {
        return 1;
    }
    // Submit the readback and wait, then present to hand the image back. The layer's own pass may
    // draw on that later present; the bytes were already copied.
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &ctx->acquire;
    submit.pWaitDstStageMask = &wait_stage;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &ctx->command;
    result = vkQueueSubmit(ctx->queue, 1, &submit, ctx->fence);
    if (result != VK_SUCCESS) {
        return Fail("readback vkQueueSubmit", result);
    }
    vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX);
    vkResetFences(ctx->device, 1, &ctx->fence);
    pixels->resize(static_cast<size_t>(kWidth) * kHeight * 4);
    std::memcpy(pixels->data(), ctx->readback.mapped, pixels->size());
    VkPresentInfoKHR present{};
    present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    present.swapchainCount = 1;
    present.pSwapchains = &ctx->swapchain;
    present.pImageIndices = &index;
    result = vkQueuePresentKHR(ctx->queue, &present);
    if (result != VK_SUCCESS) {
        return Fail("readback vkQueuePresentKHR", result);
    }
    vkQueueWaitIdle(ctx->queue);
    return 0;
}

size_t CountDifferent(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b,
                      uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    size_t count = 0;
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = x0; x < x1; ++x) {
            const size_t offset = (static_cast<size_t>(y) * kWidth + x) * 4;
            if (std::memcmp(&a[offset], &b[offset], 4) != 0) {
                ++count;
            }
        }
    }
    return count;
}

/// `vkAcquireNextImageKHR` does not walk the image ring in order (FIFO reused 0/3/0/1/0 in one
/// run), and every later readback takes one arbitrary image: present until each swapchain image
/// has been through a present under the current settings.
int PresentAllImages(Context* ctx) {
    std::vector<bool> drawn(ctx->images.size(), false);
    size_t marked = 0;
    for (size_t i = 0; i < ctx->images.size() * 16 && marked < ctx->images.size(); ++i) {
        uint32_t index = 0;
        if (PresentFrame(ctx, &index) != 0) {
            return 1;
        }
        if (index < drawn.size() && !drawn[index]) {
            drawn[index] = true;
            ++marked;
        }
    }
    if (marked < ctx->images.size()) {
        std::fprintf(stderr, "presents covered only %zu of %zu swapchain image(s)\n", marked,
                     ctx->images.size());
        return 1;
    }
    return 0;
}

/// The layer polls the control file at 10 Hz and rewrites overlay.status at most every 250 ms,
/// both on presents. One present applies the command, the next (>250 ms later) republishes it.
int ApplySetting(Context* ctx, const std::string& control, const char* command) {
    WriteControl(control, command);
    usleep(300000);
    if (PresentFrame(ctx) != 0) {
        return 1;
    }
    usleep(300000);
    return PresentFrame(ctx);
}

} // namespace

int main() {
    const char* control_env = std::getenv("BINE_OVERLAY_CTL");
    const char* status_env = std::getenv("BINE_OVERLAY_STATUS");
    if (control_env == nullptr || status_env == nullptr) {
        std::fprintf(stderr, "BINE_OVERLAY_CTL/BINE_OVERLAY_STATUS are not set\n");
        return 2;
    }
    const std::string control = control_env;
    const std::string status_path = status_env;
    WriteControl(control, "close");

    Context ctx;
    if (CreateContext(&ctx) != 0) {
        return 1;
    }
    const std::vector<uint8_t> pattern = MakePattern();

    const size_t frames = ctx.images.size() + 1;
    for (size_t i = 0; i < frames; ++i) {
        if (PresentFrame(&ctx) != 0) {
            return 1;
        }
    }
    std::vector<uint8_t> baseline;
    if (ReadFrame(&ctx, &baseline) != 0) {
        return 1;
    }
    const size_t changed_closed = CountDifferent(baseline, pattern, 0, 0, kWidth, kHeight);
    if (changed_closed != 0) {
        const size_t first = [&] {
            for (size_t i = 0; i < baseline.size(); ++i) {
                if (baseline[i] != pattern[i]) {
                    return i;
                }
            }
            return baseline.size();
        }();
        std::fprintf(stderr,
                     "menu closed altered %zu pixel(s); first byte %zu: got %u expected %u\n",
                     changed_closed, first,
                     first < baseline.size() ? static_cast<unsigned>(baseline[first]) : 0u,
                     first < pattern.size() ? static_cast<unsigned>(pattern[first]) : 0u);
        std::fprintf(stderr, "images=%zu; got[0..7]=", ctx.images.size());
        for (int i = 0; i < 8 && static_cast<size_t>(i) < baseline.size(); ++i) {
            std::fprintf(stderr, "%u ", static_cast<unsigned>(baseline[i]));
        }
        std::fprintf(stderr, "expected[0..7]=");
        for (int i = 0; i < 8; ++i) {
            std::fprintf(stderr, "%u ", static_cast<unsigned>(pattern[i]));
        }
        std::fprintf(stderr, "\n");
        return 1;
    }
    std::printf("overlay e2e: closed menu leaves the frame byte-identical\n");

    WriteControl(control, "open");
    // PollControlFile throttles to 100 ms and skips the very first sighting of the file.
    usleep(300000);
    if (PresentAllImages(&ctx) != 0) {
        return 1;
    }
    std::vector<uint8_t> menu;
    if (ReadFrame(&ctx, &menu) != 0) {
        return 1;
    }
    const size_t menu_pixels =
        CountDifferent(menu, baseline, kMargin, kMargin, kWidth - kMargin, kHeight - kMargin);
    const size_t outside_pixels =
        CountDifferent(menu, baseline, 0, 0, kWidth, kMargin) +
        CountDifferent(menu, baseline, 0, kHeight - kMargin, kWidth, kHeight) +
        CountDifferent(menu, baseline, 0, kMargin, kMargin, kHeight - kMargin) +
        CountDifferent(menu, baseline, kWidth - kMargin, kMargin, kWidth, kHeight - kMargin);
    if (menu_pixels < 2000) {
        std::fprintf(stderr, "menu drew only %zu panel pixel(s)\n", menu_pixels);
        return 1;
    }
    if (outside_pixels != 0) {
        std::fprintf(stderr, "menu changed %zu pixel(s) outside its margin\n", outside_pixels);
        return 1;
    }
    std::printf("overlay e2e: Insert menu draws inside its panel, outer frame untouched\n");

    if (ApplySetting(&ctx, control, "preset=quality") != 0) {
        return 1;
    }
    std::string status = ReadText(status_path);
    if (status.find("render_scale=0.67") == std::string::npos ||
        status.find("Quality 0.67") == std::string::npos) {
        std::fprintf(stderr, "quality preset not reflected in overlay.status:\n%s\n",
                     status.c_str());
        return 1;
    }
    if (ApplySetting(&ctx, control, "preset=performance") != 0) {
        return 1;
    }
    status = ReadText(status_path);
    if (status.find("render_scale=0.50") == std::string::npos) {
        std::fprintf(stderr, "performance preset not reflected in overlay.status:\n%s\n",
                     status.c_str());
        return 1;
    }
    std::printf("overlay e2e: presets change render_scale live (0.67 / 0.50)\n");

    if (ApplySetting(&ctx, control, "close") != 0 ||
        ApplySetting(&ctx, control, "sharpness=1.00") != 0) {
        return 1;
    }
    if (PresentAllImages(&ctx) != 0) {
        return 1;
    }
    std::vector<uint8_t> sharpened;
    if (ReadFrame(&ctx, &sharpened) != 0) {
        return 1;
    }
    const size_t sharpened_pixels =
        CountDifferent(sharpened, baseline, 0, 0, kWidth, kHeight);
    if (sharpened_pixels < 1000) {
        std::fprintf(stderr, "sharpness changed only %zu pixel(s)\n", sharpened_pixels);
        return 1;
    }
    status = ReadText(status_path);
    if (status.find("sharpness=1.00") == std::string::npos ||
        status.find("open=0") == std::string::npos) {
        std::fprintf(stderr, "sharpness not reflected in overlay.status:\n%s\n",
                     status.c_str());
        return 1;
    }
    std::printf("overlay e2e: sharpness 1.00 changes %zu pixel(s) and is reported live\n",
                sharpened_pixels);

    // A control command that arrives between presents must not leak into the next present's
    // status: the final status names the profile and the layer's own FPS.
    if (status.find("plugin_status=") == std::string::npos ||
        status.find("fps=") == std::string::npos ||
        status.find("scale_mode=") == std::string::npos) {
        std::fprintf(stderr, "overlay.status is incomplete:\n%s\n", status.c_str());
        return 1;
    }

    vkDeviceWaitIdle(ctx.device);
    DestroyBuffer(ctx.device, &ctx.readback);
    DestroyBuffer(ctx.device, &ctx.pattern);
    vkDestroyFence(ctx.device, ctx.fence, nullptr);
    vkDestroySemaphore(ctx.device, ctx.render, nullptr);
    vkDestroySemaphore(ctx.device, ctx.acquire, nullptr);
    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroySwapchainKHR(ctx.device, ctx.swapchain, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroySurfaceKHR(ctx.instance, ctx.surface, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    std::printf("test_overlay_e2e: OK\n");
    return 0;
}
